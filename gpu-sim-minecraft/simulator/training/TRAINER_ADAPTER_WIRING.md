# Registered agent and trainer runtime

The research trainer supports registered agents and trainers on the native
host-staged collector and, when explicitly supported, the CUDA-resident
collector. Ordinary legacy PPO runs still use their original path and
`minecraft_sim_ppo` checkpoints. A registered agent defaults to registered
`ppo`; the plan's `algorithm` descriptor or `--trainer NAME
[--trainer-version N] [--trainer-options JSON]` selects another trainer,
including on legacy models. Plugin modules must be explicitly
trusted in every process with `--trusted-model-module MODULE` and/or
`--trusted-trainer-module MODULE`; checkpoint and snapshot contents never
authorize imports. Registered trainers do not support periodic collection
profiling. Compatible checkpoints can initialize weights for a new run.
`cuda-resident` rejects unsupported configurations; `auto` reports its reason
when falling back to host. The default backend remains `host`.

The built-in example module registers `spatial_voxel` version 1 and
`one_step_actor_critic` version 1. Its different voxel CNN requires a Bridge
observation descriptor with float32 scalar/match and five-category uint8
`voxels[5,9,9]`. Add this model descriptor to a compatible Bridge plan:

```json
"model": {"format":"minecraft_sim_model","version":1,"name":"spatial_voxel",
          "model_version":1,"options":{"channels":8,"hidden_dim":64}},
"algorithm": {"format":"minecraft_sim_algorithm","version":1,
              "name":"one_step_actor_critic","algorithm_version":1,
              "options":{"lr":0.0003}}
```

Train that plan with `--trusted-model-module
simulator.training.agents.example_actor_critic`. The model
module also registers this trainer; separately defined trainers require
`--trusted-trainer-module`. The example computes differentiable on-policy
TD(0) policy/value losses, not PPO, and saves its Adam state and counters. PPO
uses the existing `compute_gae` and `optimize`; its options default to resolved
plan learner settings, with explicit trainer options taking precedence.
`LegacyAgent` preserves the wrapped model's original state-dict keys and
implements explicit host multinomial or resident Gumbel sampling. It wraps the
existing scalar and Bridge networks rather than replacing their architectures.
The old `simulator.training.example_actor_critic` and
`simulator.training.example_voxel_agent` module paths remain compatibility
imports; the implementations live in [agents/](agents/). Importing the package
alone does not register agents.

### Authoring a resident agent

1. Implement `Agent.forward` for the supplied `ObservationSpec` and `ActionSpec`.
   Return a `ModelOutput` containing one logits tensor `[B, choices]` per head
   and a value tensor `[B]` to reuse PPO; override `Agent.act` for other
   inference policies. Parameters and inference preprocessing state belong on
   the agent so snapshots and serving preserve them.
2. Register a typed options factory with `register_agent(...,
   capabilities=Capabilities(host=True, resident=True))`. Add its descriptor
   under `model` in the plan and pass its module through
   `--trusted-model-module`. The example module above is a runnable reference.
3. Use registered PPO or implement and register a `Trainer` with its own
   resident capability. The trainer declares `CollectionRequirements`, acts on
   batches, updates from `[T,B]` trajectories, and saves/restores its own
   optimizer and counters. Use v2 `post_step` for derived pre-reset data.
4. For PPO, remove the example's `algorithm` descriptor or select `ppo` and
   pass `--trainer-options '{"sample_style":"resident"}' --device cuda
   --rollout-backend cuda-resident`. Test on host and CUDA, including reset,
   checkpoint continuation and inference. Registration is a promise; it does
   not prove the plugin avoids transfers or synchronization.

To select registered PPO with the existing model on the resident backend, pass
`--trainer ppo --trainer-options '{"sample_style":"resident"}' --device cuda
--rollout-backend cuda-resident`. The sample style is an explicit opt-in;
the registered PPO default remains `host`. Other legacy model factories do
not declare resident capability; use a registered resident-capable agent for
custom models.

Omitting `algorithm` retains the old PPO path and does not add a default to the
plan identity. An agent uses registered PPO by default. Trainer CLI name and
version override the plan identity; changing either starts from that trainer's
defaults rather than reusing another trainer's options. CLI trainer options
override plan options for the selected identity. Registered PPO also starts
from the resolved learner settings before applying its algorithm options.
Resume restores the saved trainer selection/options; explicit conflicting
overrides fail.

The version-1 submission snapshot contains the resolved model descriptor and
the fully resolved algorithm descriptor in `trainer` (or `null` for ordinary
legacy PPO). It is revalidated against the plan, explicit flags and explicitly
trusted schemas before construction. Research applies the resolved model
before hashing, building and comparing checkpoints; it does not insert an
implicit algorithm into the plan. Resume requires the same model and trainer
identity/options and starts fresh episodes.
The Rosie launchers forward snapshots, trainer arguments and trust flags using
argument arrays; shared-GPU plugin trials remain unsupported.

## Collection and checkpoint semantics

Both collectors provide separate terminated/truncated masks, action extras,
rewards, episode starts, stable actor/seat IDs and ordered actions. Version 1
trajectories retain actual post-step, **pre-reset** next observations. On the
resident collector, version 2 can instead request derived outputs through
`Trainer.post_step`, optionally retaining only selected next-observation
fields. Resident PPO uses this to
store `ppo_next_value` before reset without duplicating next-voxel rollouts.
Both trainers bootstrap truncations and mask terminations. Fixed controls are
held across a PPO rollout, excluded from its log probability and entropy, and
recorded as per-transition masks for TD(0).

Trainers can request event fields with, for example,
`CollectionRequirements(events=frozenset({"bridge_scored", "bridge_opponent_scored"}))`.
Only requested fields are placed in `trajectory.events`; each is a `[T,B]`
tensor on the training device. The host collector supports:

| World | Event fields | Type and perspective |
|---|---|---|
| Bridge | `bridge_scored`, `bridge_died`, `bridge_respawn`, `bridge_placed`, `bridge_broke` | bool, learner seat |
| Bridge | `bridge_opponent_scored`, `bridge_opponent_died`, `bridge_opponent_respawn`, `bridge_opponent_placed`, `bridge_opponent_broke` | bool, other seat |
| Bridge | `bridge_round_reset` | bool, whole-world round reset |
| Duel | `duel_wind_self_launch` | float32, learner's per-tick upward wind launch contribution |
| Duel | `duel_mace_smash`, `duel_on_ground` | bool, learner's per-tick smash and post-step grounded state |

Events reflect the native completed step before any episode reset or seat
reassignment. Bridge respawn and round-reset flags are false when the match
ends or is truncated, as reported by the native Bridge state API. Unknown names,
events for the wrong world type, and unavailable native APIs fail explicitly.
The host collector does not query optional duel events when none are requested;
Bridge state may still be needed for structured observations or terminal
outcomes. The resident collector supports all listed Bridge events when the native library
advertises `cuda_resident_bridge_events_version: 1`; `bridge_scored` and
`bridge_opponent_scored` also work with older resident Bridge libraries. Duel
events require `cuda_resident_behavior_version: 1`. Extended event buffers are
registered only when requested. Unsupported requested events cause a strict
error or an `auto` fallback.

Host collection assigns a checkpointed `ActorRng` to each world/seat and
dispatches rows separately, isolating draws from other actors and sub-batch
ordering. Resident plugins opt in with `Capabilities(resident=True)` on both
agent and trainer registrations and receive a shared checkpointed batched RNG
stream; batch order affects draws. Checkpoints record this mode as
`resident-batched-v1`. The resident sampler is not equivalent to host sampling
and cross-device RNG equivalence is not guaranteed. Resume restores streams and
global optimizer RNG but starts fresh episodes.

Resident plugins must process complete CUDA batches on the current stream
without per-decision host transfers, device-scalar reads or waits. Native observation
and output tensors can alias reusable buffers: consume them before reset and
copy retained data. Plugins using other streams must arrange their own ordering
and buffer lifetime. A capability declaration is an opt-in contract, not proof
that a plugin satisfies it.

For compatible built-in scalar or Bridge models, an existing resident legacy PPO
run can be explicitly converted with `--resume OLD_CHECKPOINT --output NEW_DIR
--migrate-legacy-ppo --trainer ppo --trainer-options
'{"sample_style":"resident"}' --device cuda --rollout-backend cuda-resident`.
The original checkpoint is not overwritten. The model, learner settings,
optimizer, resident RNG and rollout settings must be compatible; the output
records migration provenance. Host-backend migration is rejected; use
`--initialize` for a new weights-only run instead.

An unindexed `cuda` actor RNG is bound to the current CUDA device when it is
created, and new checkpoints record that explicit index. Older unindexed
`cuda` RNG states lack the original index and are restored onto the selected
target CUDA device; explicitly indexed states must match it. CPU and CUDA
states are not interchangeable.

Registered trainer checkpoints use `minecraft_sim_agent_training` v1 and
include resolved model/trainer identity, model weights, optimizer/trainer state,
actor/global RNG and existing plan/pool/counter state. Policy-only snapshots use
`minecraft_sim_agent_policy` v1. Research evaluation, current/frozen self-play
and checkpoint opponents invoke the agent; checkpoint opponents validate
contracts and hashes and use only already trusted registrations. The
model-runtime integration also serves these formats and evaluates them
standalone without importing the trainer.
Periodic episode/update replays and dashboard replay requests are supported.
Replay uses `Agent.act`, including the default logits-based implementation.
For agents inheriting the default implementation, a validated, RNG-neutral
probe of a copy determines at each step whether logits are available; only
when logits are absent does replay use the trainer's acting policy. Invalid
outputs and errors are reported rather than silently falling back. It applies the
stage's fixed controls and supports scripted, current/frozen self-play, and
compatible checkpoint opponents. Self-play and checkpoint opponents must have
an inference-capable `Agent.act`; trainer-only acting cannot control them.
Trainer-only agents without logits also need their own `Agent.act` for serving
and evaluation; disable evaluation when only the trainer can select actions.
Plugin replay deep-copies model and agent, probes a copy of the agent, and,
when needed, deep-copies trainer state; uncopyable plugins fail explicitly
rather than mutating the live run. Per-step probing may be costly for large
models. Replay uses a dedicated
`ActorRng` seeded from the plan and replay/update counter, isolated from the
training actor and opponent streams. Python, NumPy and PyTorch global RNG
states are saved and restored around replay. The replay header records
`replay_seed` and `replay_actor` (`agent`, `trainer`, or `mixed`).
Same-seed replay reproducibility still
requires plugins not to use external mutable state or other-device RNGs.
Dashboard analytics and collection profiling remain unsupported for
registered trainers.

CUDA tensor validation uses `torch._assert_async`; a failed assertion can
poison its context and must be treated as fatal to that worker, not caught for
in-process recovery.

## Focused checks

From `gpu-sim-minecraft/`, with a built CPU native library:

```sh
MCSIM_TEST_CPU_LIBRARY="$PWD/simulator/build/minecraft_sim_training.so" \
  python -B -m unittest simulator.training.test_agent_integration simulator.training.test_agent_events \
  simulator.training.test_trainer_adapters
python -B -m simulator.training.example_trainer_demo --device cpu --updates 2
```

The native tests exercise Bridge collection, updates, fixed controls,
snapshot/resume, loopback serving and checkpoint opponents. The toy demo is
additional API coverage.
