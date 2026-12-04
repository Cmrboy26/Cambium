# Creating an agent

An agent defines the policy/value network; a trainer such as PPO chooses actions
and updates its weights. Put new agent modules in this folder. From
`gpu-sim-minecraft`, the examples are:

- [example_actor_critic.py](example_actor_critic.py): resident-capable
  `spatial_voxel` agent and an optional non-PPO trainer.
- [deep_voxel_agent.py](deep_voxel_agent.py): `deep_voxel`, with the same
  spatial encoder and three dense hidden layers by default, usable with PPO.
- [placement_voxel_agent.py](placement_voxel_agent.py): `placement_voxel`,
  with one signed voxel channel and a simulator-computed placement target.
- [example_voxel_agent.py](example_voxel_agent.py): `example_voxel_cnn`
  agent for the host-staged collector (including CUDA models).

The existing Bridge network is still in [fast_rl_model.py](../../../backend/fast_rl_model.py);
these examples do not replace it.

To select the deep example, set the plan's `model` name to `deep_voxel`,
`model_version` to `1`, and optionally set `channels`, `hidden_dim`, and
`hidden_layers` (2-8) in `options`. Trust
`simulator.training.agents.deep_voxel_agent` in each process. Its architecture
and checkpoints differ from the original Bridge network.

For the placement agent, use the canonical version-5 descriptor from
[bridge_observation_descriptors.json](../../../contracts/bridge_observation_descriptors.json)
and set `model.name` to `placement_voxel`, `model_version` to `1`, with
optional `channels` and `hidden_dim` options. Trust
`simulator.training.agents.placement_voxel_agent` in each process. Use a
fresh checkpoint and a native library built with placement voxel support.
PPO supports both host and CUDA-resident collection. Version-3/4 checkpoints
and their opponent adapters are not compatible with this observation.
See the [Bridge observation contract](../../../docs/bridge_mode_v1.md) for
the target semantics and limitations.

## Write and register a model

For example, save this scalar-only agent as
`simulator/training/agents/my_agent.py`. It ignores other observation fields,
if present, and supplies the logits and value PPO requires:

```python
from dataclasses import dataclass, field
from torch import nn
from simulator.training.agent_api import Agent, Capabilities, ModelOutput, register_agent

@dataclass(frozen=True)
class Options:
    hidden_dim: int = field(default=64, metadata={"min": 1, "max": 4096})

class MyAgent(Agent):
    def __init__(self, *, observation_spec, action_spec, options):
        super().__init__(observation_spec, action_spec)
        scalar = next((item for item in observation_spec.fields if item.name == "scalar"), None)
        if scalar is None or len(scalar.shape) != 1:
            raise ValueError("MyAgent requires a vector scalar observation")
        self.encoder = nn.Sequential(nn.Linear(scalar.shape[0], options.hidden_dim), nn.ReLU())
        self.heads = nn.ModuleDict({head.name: nn.Linear(options.hidden_dim, len(head.choices))
                                    for head in action_spec.heads})
        self.value = nn.Linear(options.hidden_dim, 1)

    def forward(self, obs):
        features = self.encoder(obs.scalar)
        return ModelOutput({name: head(features) for name, head in self.heads.items()},
                           self.value(features).squeeze(-1))

register_agent("my_agent", 1, MyAgent, options_type=Options,
               capabilities=Capabilities(host=True, resident=True))
```

Add a model descriptor to a compatible training plan:

```json
"model": {"format": "minecraft_sim_model", "version": 1, "name": "my_agent",
          "model_version": 1, "options": {"hidden_dim": 64}}
```

The model name/version and resolved options are saved in checkpoints. Use a
new version when changing an incompatible architecture or options contract.
For other observations or actions, inspect the supplied specs and follow the
voxel example; the policy JSON defines which features and action choices exist.

## Train and validate

With the [native simulator and Python dependencies](../README.md#setup) installed,
run a short host smoke test from `gpu-sim-minecraft`, using your edited plan:

```sh
python -B -m simulator.training.train --plan path/to/plan.json \
  --trusted-model-module simulator.training.agents.my_agent \
  --trainer ppo --device cpu --envs 4 --updates 1 --rollout-steps 8
```

For a compatible CUDA setup, use `--device cuda --rollout-backend cuda-resident`
and add `--trainer-options '{"sample_style":"resident"}'`. Resident support
requires compatible native capabilities, plan, agent and trainer; `auto`
reports a host fallback, while `cuda-resident` rejects unsupported combinations.
PPO is reusable; a different trainer is optional.

Trust is explicit **per process**: pass the appropriate
`--trusted-model-module` when training, resuming, evaluating or serving. Only
trust code you control; importing `agents` alone does not register its modules.
Older example-module import paths remain supported.

Test observations and action shapes, host training, checkpoint resume and
serving. For resident support, also test CUDA batching and resets: do not copy
to the host, read GPU scalars or synchronize per decision, and copy any native
buffers retained past their lifetime. The capability flag is a promise, not
proof. See the [trainer runtime](../TRAINER_ADAPTER_WIRING.md) for RNG,
checkpoint, event, trainer-authoring and resident contracts.
