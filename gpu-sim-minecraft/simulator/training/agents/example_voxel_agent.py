"""Example registered voxel agent; importing this module executes trusted code.

Opt in per process with ``--trusted-model-module
simulator.training.agents.example_voxel_agent``. Select model identity
``example_voxel_cnn``, version 1, with JSON options such as
``{"channels": 12, "hidden_dim": 64}``. The model consumes the existing
scalar, match and categorical voxel fields and emits categorical logits and a
value suitable for PPO. Its two convolutional layers differ from the built-in
Bridge network. Options are independent of the legacy learner hidden width.

``create_model(..., policy=resolved_policy)`` returns a compatibility adapter;
save ``model_identity(model)`` as the complete model descriptor and
``model.state_dict()`` as weights. Alternatively resolve defaults first with
``resolve_model_descriptor``. The descriptor uses the existing
``minecraft_sim_model`` v1 envelope and stores fully resolved options. Existing
PPO checkpoints and ``minecraft_sim_agent_training``/``minecraft_sim_agent_policy``
v1 records embed it as ``metadata.model`` together with the full semantic policy
and Bridge descriptor; adapter weights have ``agent.`` state-dict prefixes.
New records require exact tensor keys, shapes and dtypes. A training record's
model, policy and Bridge identity must also match its embedded resolved plan.
Inference never creates the trainer and reloads the agent only if this module
was explicitly trusted. For example, serve an already created checkpoint using
``python -m simulator.training.serve CHECKPOINT
--bridge-protocol --trusted-model-module
simulator.training.agents.example_voxel_agent``. Training and checkpoint orchestration
are supplied separately; this example is not an end-to-end training command or
in-game validation.

The standalone checkpoint evaluator accepts retained snapshots or a run's
``latest.pt`` agent training record, including structured Bridge candidates.
For each evaluation process pass the same explicit ``--trusted-model-module``
to its ``run`` command. Bundle preparation reads metadata but imports no plugin.

The legacy PPO-facing adapter requires both logits and a value and rejects an
overridden ``Agent.act``: its PPO sampler cannot reproduce arbitrary acting
logic. Services and host checkpoint opponents instead invoke ``Agent.act``.
For structured opponents they call it once per actor to preserve the existing
per-actor checkpointed RNG streams. The default agent sampler's draws do not
reproduce the legacy PPO or legacy opponent samplers.
"""

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from simulator.training.agent_api import Agent, ModelOutput, register_agent


@dataclass
class VoxelOptions:
    channels: int = field(default=8, metadata={"min": 1, "max": 64})
    hidden_dim: int = field(default=64, metadata={"min": 1, "max": 1024})


class VoxelAgent(Agent):
    def __init__(self, observation_spec, action_spec, options):
        super().__init__(observation_spec, action_spec)
        fields = {item.name: item for item in observation_spec.fields}
        if (set(fields) != {"scalar", "match", "voxels"}
                or fields["voxels"].shape != (5, 9, 9)
                or fields["voxels"].categories != (0, 1, 2, 3, 4)):
            raise ValueError("Example voxel agent requires supported Bridge observations")
        self.conv = nn.Sequential(
            nn.Conv3d(5, options.channels, 3, padding=1), nn.ReLU(),
            nn.Conv3d(options.channels, options.channels, 3, stride=2, padding=1),
            nn.ReLU(), nn.AdaptiveAvgPool3d(1), nn.Flatten())
        width = fields["scalar"].shape[0] + fields["match"].shape[0] + options.channels
        self.features = nn.Sequential(nn.Linear(width, options.hidden_dim), nn.Tanh())
        self.heads = nn.ModuleDict({head.name: nn.Linear(options.hidden_dim, len(head.choices))
                                    for head in action_spec.heads})
        self.value = nn.Linear(options.hidden_dim, 1)

    def forward(self, obs):
        voxels = F.one_hot(obs.voxels.long(), num_classes=5).permute(0, 4, 1, 2, 3).float()
        features = self.features(torch.cat((obs.scalar, obs.match, self.conv(voxels)), dim=-1))
        return ModelOutput({name: head(features) for name, head in self.heads.items()},
                           self.value(features).squeeze(-1))


def make_agent(*, observation_spec, action_spec, options):
    return VoxelAgent(observation_spec, action_spec, options)


register_agent("example_voxel_cnn", 1, make_agent, options_type=VoxelOptions)
