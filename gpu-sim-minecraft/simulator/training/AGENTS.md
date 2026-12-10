# Simulator Training: Development And Reference

Follow the [root](../../AGENTS.md) and [native simulator](../AGENTS.md) guidance.
Keep human-facing startup commands in [README.md](README.md).

## Training Architecture

Standalone training reuses backend `ActorCritic`/PPO loss without FastAPI,
Minecraft, RCON or legacy timers. Each world has one learner and one independently
selected scripted/checkpoint/self-play opponent; worlds are independent. Both decisions
use the same pre-tick observation before ordered
physics updates. Hold weights fixed through a rollout, then synchronously update
PPO minibatches. Only learner decisions enter PPO. Distributed/multi-GPU
optimization is not implemented. Historical shared-self-play code is isolated in
[compatibility_training.py](compatibility_training.py) for regression fixtures;
it is not the public training entry point. Common PPO/GAE lives in [ppo.py](ppo.py).

## Experimental Bridge Batches

`Environment(..., bridge=configuration)` opts into a direct, host-staged
Bridge experiment. The research collector also accepts the fixed, static
[authored Bridge plan](../setups/curricula/bridge/static-lane.json). CPU and CUDA batches use the shared
Bridge tick and own match state independently per world. CUDA transfers controls,
player state, match state and compact ordered terrain edit events through the
host in host-staged mode; it does not transfer a terrain grid per tick. The opt-in
resident path also supports structured Bridge as described below. Normal duel batches are unchanged.

Authored Bridge environments place this configuration in their `bridge` field;
the resolved scenario retains it separately from the native scene. The supported
research subset supports weighted arenas per stage, fixed Bridge kits and fixed or sampled
spawns/loadouts, with existing scalar policy features or the opt-in local voxel model.
Generic combat and shaping reward
weights are supported; `won_duel` is rejected.
Supported opponents are stationary targets, fixed-lane runners, compatible
structured Bridge checkpoints, and current or frozen self-play. The fixed-lane runner follows its initial north/south heading;
it is not a general navigation controller. Its optional boolean `jump` and
`sneak` settings hold those controls for the entire episode (default false).
Enabled controls require the corresponding action head and true choice.
The optional `place_blocks: true` and explicit integer `block_slot` select that
slot, hold `use_item`, and turn the pitch toward 90 degrees down while following
the lane. Both kits must contain blocks in that slot, building must be enabled,
and the policy must expose pitch and the required action choices. This simple
runner does not plan placement or navigate around obstacles. Opponent mixture
weights select a controller independently at each episode reset, so
their proportions are expected probabilities, not exact per-batch quotas. The [building/items plan](../setups/curricula/bridge/building-voxel-selfplay.json)
uses the experimental kit, building and local-voxel subsets.
Bridge `task_rewards` provide score, win, loss and optional draw signals; match-clock endings
are terminal, while an external limit truncates and bootstraps the final
observation. Training logs match outcomes and learner-only shared reward breakdowns.
Environment `task.rewards` and stage/evaluation `task_override.rewards` set the
shared weights; the override replaces the entire shared map and omitted terms are
zero. These are additive with `bridge.task_rewards`. Damage and attack events are
captured before respawn; `death` pays for each Bridge death, including void deaths.
`win_speed` pays the winner once, scaled by the remaining fraction of the Bridge
match clock. `episode_timeout` and `no_damage_penalty` pay both players at the
Bridge match-clock limit or external truncation, not on a goal-limit finish; a
clock-expiry draw receives both the draw reward and any timeout reward.
No-damage state spans the whole
match, including round resets. Shaping uses the external `max_ticks` as its budget
and does not pay on terminal, truncation, respawn or goal-reset ticks.
The per-rollout `bridge_goals_for`, `bridge_goals_against`, `bridge_wins`,
`bridge_losses` and `bridge_draws` counters are relative to the learner's seat.
Fixed-scenario evaluation and version-4 website replay are supported. Stages
and evaluations may use different fixed Bridge configurations, including task
rewards and match rules. A changed Bridge scenario recreates worlds at the stage
boundary; evaluation uses its own batch. Replay
export runs a separate sampled match; it is not a recording of an in-progress
training world. Bridge `task_override.max_ticks` remains unsupported.
Fabric has experimental absolute Bridge replay; input replay and live
Bridge matches remain unsupported. Weighted resident Bridge groups worlds by arena
and gathers/scatters tensors in logical world order on the GPU. Replay provenance
identifies the selected arena. Bridge checkpoints preserve reset counters
and resume with fresh episodes; checkpoints missing those counters cannot be resumed.
Structured opponent sampling retains independent checkpointed per-actor RNG streams,
but its batched categorical sampler produces different action sequences from the
older per-head multinomial sampler, including after resuming an older checkpoint.

The optional `opponent_score`, `toward` and `away` task reward fields and the
version-2 structured observation are specified in
[Bridge mode](../../docs/bridge_mode_v1.md). `toward` and `away` are nonnegative
independent weights; zero disables either term. The version-2 input requires
`actor_task_state_version: 1` and uses new, incompatible model weights. The
portable version-3 descriptor retains the version-2 feature layout but has a
distinct checkpoint identity and supports host and resident sampling. The
version-4 descriptor appends own respawn age, clipped at 100 ticks, with its
own checkpoint identity and the lifecycle specified in Bridge mode. Its
18-feature model weights are incompatible with versions 1–3. The global lane
tensor is deferred. The shared [descriptor registry](../../contracts/bridge_observation_descriptors.json)
owns the exact published descriptors; regenerate Java fingerprints with
`python -B scripts/generate-contract.py` and explicitly implement or reject
each live layout. A registry entry does not automatically imply live support.
The native item tick and actor-state/geometry encoders can be reused by other task
implementations, but ordinary authored duel plans do not yet enable those item
mechanics or append the new features to their policy contract.

A version-3 Bridge plan can explicitly set `"observation_adapter":
"bridge_v2_on_v3"` on a checkpoint opponent to use a legacy version-2
`bridge_voxel` policy with the shared 17-feature layout. The original checkpoint
and descriptor remain unchanged; opponent provenance records both the source
and input descriptors and the adapter. Other descriptor pairs and registered
agent checkpoints are rejected. This is inference-only, not a learner
checkpoint migration or exact RNG/CPU-CUDA continuation. Resident inputs may
differ numerically from host inputs. Omit the adapter for strict descriptor
equality. Original checkpoint paths and hashes must remain available.

The [spatial](../setups/curricula/colten/bridge-spatial-voxel-resident.json)
and [deep](../setups/curricula/colten/bridge-deep-voxel-resident.json) resident
comparison plans preserve the generated-progressive-objectives curriculum and
adapt its BDuel2/BDuel3 opponents. Both use registered PPO with resident
sampling; only the model architecture differs. On a CUDA compute node, for
example:

```sh
python -B -m simulator.training.train \
  --plan simulator/setups/curricula/colten/bridge-spatial-voxel-resident.json \
  --device cuda --rollout-backend cuda-resident --envs 256 --rollout-steps 64 \
  --updates 200 --trusted-model-module simulator.training.agents.example_actor_critic \
  --library /path/to/minecraft_sim_training.so --output simulator/training/runs/bridge-spatial-resident
```

For the deep run, select `bridge-deep-voxel-resident.json`, trust
`simulator.training.agents.deep_voxel_agent`, and use a separate output
directory. Both plans require the original BDuel2/BDuel3 snapshots named in
the plan. These are fresh experiments, not resumes of the version-2 host runs.
Changing world count changes the number of transitions per update and therefore
the experience between evaluation and curriculum checks; compare the two new
runs at matching world counts and transition budgets.

The [HBridge1.2 spatial](../setups/curricula/colten/hbridge1.2-spatial-voxel.json)
and [deep](../setups/curricula/colten/hbridge1.2-deep-voxel.json) plans instead
preserve the HBridge1.2 arena, opponents, rewards, evaluations and completion
criteria while selecting these agents and resident PPO. For a matched fresh
comparison, use `--envs 8192 --rollout-steps 128 --minibatch-size 4096 --lr
0.0003` for both. The original completion gate can end either run at or after
600 updates, even when a higher `--updates` maximum is supplied.

For isolated inference integration, `python -m simulator.training.serve
<checkpoint> --bridge-protocol --port 8766` opts into loopback protocol 2.
`/info` exposes the scalar contract, exact structured descriptor and both hashes.
`/act` requires those hashes, a session, tick, unique player-seat indices and
`observations` with scalar, match and `[player,5,9,9]` categorical voxel arrays.
One or two seats are supported. The service validates the checkpoint's concrete
Bridge rules against its arena before serving and preserves the separate match
clock and external training cutoff. It reuses the structured checkpoint
controller and rejects malformed shapes, categories and incompatible checkpoints.
The ordinary `Policy` and duel configuration paths still reject Bridge. The
Java structured client and pure encoders support descriptor
versions 1, 2, 3 and 4. The experimental Minecraft world controller is wired but
not validated in-game; `minecraft_bridge_supported` remains false.
`Environment.item_progress()` exposes the actor's current eating and mining
fractions in any host-staged batch; `actor_task_state()` exposes pose, countdown,
mining progress and item delays for `actor_task_observations()` with task-chosen
targets. In ordinary duels the item actions are not enabled, so mining is zero.

For a bounded CPU plumbing check, choose a new output directory and run:

```sh
python -B -m simulator.training.train --plan simulator/setups/curricula/bridge/static-lane.json --device cpu --rollout-backend host --envs 2 --updates 1 --rollout-steps 16 --max-ticks 16 --threads 1 --replay-every 0 --library /path/to/minecraft_sim_training.so --output /path/to/new-run
```

The configuration is a JSON-compatible object with exactly these fields:

```json
{
  "mode": {"name": "bridge", "version": 1},
  "goals": [
    {"min": [0, 1, 2.4], "max": [1, 3, 2.9]},
    {"min": [0, 1, -1.1], "max": [1, 3, -0.8]}
  ],
  "void_y": -2,
  "match": {"goals_to_win": 2, "max_ticks": 100, "cage_ticks": 0,
            "persist_blocks_on_goal": true, "arrow_refill_ticks": 0},
  "task_rewards": {"score": 2.0, "win": 5.0, "loss": -3.0}
}
```

These goal boxes fit `simulator/tests/reset_environment.json`; other arenas
must supply their own valid boxes and safe spawns. A positive
`arrow_refill_ticks` requires a bow in both scene loadouts; zero disables
refill. Once the last arrow is fired, the timer starts on the next match tick
and restores one arrow at the end of the configured number of empty ticks.
`bridge_state()` returns scores, clock, cage, outcomes and the last tick's
score/death/reset/place/break events. `step()`
returns configured Bridge task rewards plus any enabled shared reward weights.
The Bridge match clock produces `terminated`; the constructor's separate
`max_ticks` is an external `truncated` cutoff, retaining the final observation.
`reset(mask)` resets only selected matches. `configure_bridge(configuration)`
also enables the mode on an existing batch and resets all worlds.

Optional `kits` is a two-element array, one per player, whose objects contain
`slots`, `blocks`, `golden_apples` and optional `pickaxe_material`. Slot names are `empty`, `sword`, `bow`,
`pickaxe`, `blocks` or `golden_apple`; nonempty names are unique. Counts are
integers from 0 to 64 and require the corresponding slot when positive. A kit
must match the scene loadout exactly: sword and bow slots contain the matching
weapon, while all other kit slots contain `minecraft:air` placeholders. The
scene loadout still owns the initial selected slot and initial arrow count.
Pickaxe material is `wooden`, `stone`, `copper`, `golden`, `iron`, `diamond`,
or `netherite`; omission means `diamond` for legacy kits. An explicit material
requires a pickaxe slot.
For example, the following kit corresponds to scene weapons
`["minecraft:diamond_sword", "minecraft:bow", "minecraft:air", "minecraft:air", "minecraft:air"]`:

```json
{"slots": ["sword", "bow", "pickaxe", "blocks", "golden_apple"],
 "blocks": 64, "golden_apples": 2}
```

`bridge_kits(player)` is privileged diagnostic state for one player index,
including item counts, selected slot and refill progress; it is not a policy
observation. Death restores only that player's kit, a nonwinning goal restores
both, and a full reset restores selected matches. Without the optional building
configuration block placement and mining are disabled; pickaxe melee remains
available. Holding use with a
golden apple selected consumes one after 32 ticks; release, slot change, death
or cage filtering cancels use. The experimental subset grants four absorption
points and regeneration for 100 ticks, with absorption lasting up to 2400 ticks.
Death, goal and match resets clear the affected players' transient effects.
General effects and structured score observations remain unimplemented.
For reserved non-weapon slots, the adapter rejects legacy equipment observations
and weapon-slot features for those slots rather than reporting their
`minecraft:air` placeholders as the actual kit items. The native adapter exposes
selected-item attack charge, damage and speed from the actual held item.

Optional `building` requires explicit kits and takes one to eight half-open
build zones, `block_range`, `entity_range`, `hardness`, `mining_speed` and
`correct_tool`. For example:

```json
{"zones": [{"min": [-3, 0, -3], "max": [4, 4, 4]}],
 "block_range": 4.5, "entity_range": 3.0,
 "hardness": 0.8, "mining_speed": 1.0, "correct_tool": true}
```

Zones must lie inside the arena. Only ordinary full cubes are targeted; base
blocks are protected and only placed overlays can be broken. Placement consumes
one block only on success and checks player occupancy and the zone. Mining uses
the explicitly supplied hardness/speed/tool values and the grounded/airborne
multiplier; it does not implement tool materials, effects, fluids, enchantment,
durability or drops. Pickaxe entity attacks use material-derived vanilla combat
attributes and the shared attack cooldown; block targets use held mining. Held use
repeats after four ticks; mining cancels on release, target change or a different
held item, but identical items in different slots retain progress.
This is an experimental subset, not a claim of captured vanilla or Hypixel parity.
Configure building before registering CUDA observation buffers.

Golden-apple state changes the native `PlayerState` layout. Rebuild all native
consumers together; older raw native captures are not compatible and must be
recaptured with the matching build.

Concrete episode descriptions include `experimental_bridge` and are rejected
by the ordinary scene loader; the research collector configures Bridge through
the dedicated API instead. Aggregate duel reward totals and duel behavior metrics
reject Bridge; per-step shared reward totals are supported. The additive native calls include
`mcsim_configure_bridge`, `mcsim_bridge_state`, `mcsim_bridge_kits` and
`mcsim_bridge_local_voxels`; `Environment.bridge_local_voxels()` returns a
`uint8` array shaped `[world, 2, 5, 9, 9]` from the current host state.
`mcsim_build_info` advertises
`bridge_host_batch_version: 3` for mutable building and
`bridge_local_voxels_version: 1` for the grid, and `bridge_shared_reward_version: 1`
for shared rewards. `bridge_pickaxe_mechanics_version: 1` is required for kits
with a pickaxe; rebuild older libraries. Older libraries reject nonzero Bridge shared weights. Focused CPU and T4 checks
cover the experimental host batch; see the [Phase 1 tracker](../../docs/BRIDGE_PHASE1_CHECKLIST.md)

The public JSON-based training ABI remains 5. The internal Bridge rules and
mining-state layouts changed; rebuild CPU and CUDA together and do not restore
raw resident diagnostics from a different native source hash.
for evidence and remaining integration and conformance gates.

The native library exposes a small C ABI through `ctypes`, without pybind11 or
Python development headers. CPU worlds use OpenMP when available, sequential
execution otherwise. Host collection stages CUDA controls/state through host
memory; the opt-in resident path keeps supported duel rollouts on CUDA. Do not present physics benchmark
rates as full PPO rates. Research collection covers rollout setup, decisions,
physics, rewards, episode resets and GAE; replay is timed separately.

`Environment.observe_base_cuda()` is a diagnostic returning a CUDA float32
tensor `[worlds, 2, 22]` with raw base features, not the configured policy
projection. It requires the batch's CUDA device to be current and synchronizes
the device before and after observation; it is not graph-capture compatible,
used by PPO or a throughput optimization. Set `MCSIM_TEST_CUDA_LIBRARY` to the freshly built CUDA training
library when running `python -B -m unittest simulator.training.test_cuda_observation -v`
on a GPU. The CUDA cases are skipped without that explicit library selection.

`Environment.register_cuda_observations(output=None)` registers a reusable
contiguous CUDA float32 tensor `[worlds, 2, observation_dim]` for the configured
policy. Registration validates shape, dtype, device and storage and may block;
the environment retains the tensor. `observe_cuda_async()` writes the same
tensor on PyTorch's current stream without a device-wide synchronization or a
host transfer in that call. It supports legacy and descriptive policy layouts,
including clipping and one-hot projection. Do not resize, move or change the
registered tensor; register a replacement instead. All environment calls after
registration, including close, must occur on the registration thread.

Same-stream consumers are ordered automatically. A different consumer stream
must wait for the producer stream, record the tensor on the consumer stream for
allocator lifetime, and complete before another observation overwrites the
buffer. Closing waits for pending native observation work, not arbitrary
downstream consumer operations. `wait_cuda_observations()` waits for the latest
native observation and reports errors without a device-wide synchronization.
CUDA graph capture is rejected. Normal training remains host-staged by default;
the resident path described below explicitly opts into the additional APIs.

After registering observations, `Environment.register_cuda_actions()` accepts
or allocates a contiguous int32 CUDA tensor `[worlds, 2, action_heads]` on the
same device. Fill it on the stream used by `decode_cuda_actions_async()` or
explicitly order the producer stream first. The tensor is retained and cannot
be resized or moved while registered. `wait_cuda_actions()` checks the sticky
invalid-action status; after handling an error, call
clear_cuda_action_status()` before reuse. These methods alone only validate and
decode actions.

`Environment.register_cuda_resident()` registers rewards, termination,
truncation, losses, contribution and reset-mask tensors after registering
observations and actions. Bridge additionally requires the portable version-3 or version-4
descriptor and registers match, voxel, score and task-reward tensors.
For duels, `register_cuda_resident(behavior_events=True)` additionally registers
the raw per-player wind impulse, mace-smash and grounded events used by evaluation.
This requires `cuda_resident_behavior_version: 1`; behavior buffers cannot be
re-registered without recreating the environment.
For Bridge, `register_cuda_resident(descriptor, bridge_events=True)` optionally
adds the raw death, respawn, placement, break and round-reset flags; it requires
`cuda_resident_bridge_events_version: 1`. Score events remain in the existing
score buffer. Registered trainers request named events through their collection
requirements; only then does the collector register the additional buffer.
`step_cuda_resident_async()` advances one tick and
returns the registered observations and outputs; `reset_cuda_resident_async()`
resets the worlds selected by the uint8 mask and overwrites observations.
Outputs are reusable aliases: consume or copy final observations and rewards
before stepping or resetting again. All buffers must remain unchanged, on the
registered device and alive until the environment closes; same-stream ordering
and cross-stream consumer obligations are the same as for observations.
The reset snapshots the initial per-world spawn/loadout and does not resample.
Once activated, host state-dependent operations are rejected. The sticky status
also reports finished-world, invalid-reset-mask, observation-encoding and
reset-counter-overflow errors via
`wait_cuda_actions()`. Check errors before using a rollout; setup, boundary
checks, and close may synchronize. Graph capture is not supported.

Use `--rollout-backend cuda-resident` with `--device cuda` for the opt-in PPO
path. Duels require one arena per stage and fixed or world-sampled spawns/loadouts;
Bridge supports weighted arenas with fixed spawns and loadouts.
Duel and portable structured Bridge stages support `stationary_target`,
current-policy `self_play`, compatible checkpoint opponents and frozen self-play.
Bridge stages also support `bridge_fixed_lane`. Other opponents, weighted duel stages,
and per-episode spawn/equipment sampling remain on the host path. `--rollout-backend auto` selects the resident
path only when supported and otherwise logs and records its fallback reason;
`host` is the default. Eligibility is checked before activation, not as a
mid-rollout recovery mechanism. Rollouts retain final observations for timeout
bootstrap, or registered PPO's pre-reset values, and materialize
episode/reward summaries at update boundaries.
Seat and opponent selection use deterministic per-world episode counters;
learner and self-play sampling use separate checkpointed PyTorch generators.
Sequences are reproducible for a given backend and seed but differ from the host
sampler. Checkpoints record the effective backend and cannot resume under another
backend; `--initialize` starts a new run instead. Resume starts fresh episodes.
Native per-world reset counters are saved and restored at checkpoint boundaries
so those fresh episodes use the next device-side physics seeds.
Resident collection profiles do not include host-native physics breakdowns.
No throughput improvement is implied without a matched benchmark.
Registered PPO can opt in to this path with `--trainer ppo --trainer-options
'{"sample_style":"resident"}'`. The wrapper uses the existing model unchanged;
custom registered agents and trainers must declare resident capability. For
checkpoint migration, RNG differences, event support and plugin contracts, see
[registered trainer runtime](TRAINER_ADAPTER_WIRING.md).

Host-staged Bridge supports world and episode spawn/equipment sampling with
`BridgeEpisodeSampler`, separate per-world spawn and equipment RNG streams and
versioned, scenario-bound checkpoint state. The 256-attempt/corner-fallback
policy fails explicitly when it cannot find a valid pair, but does not prove
that the region contains no valid interior pair. Every returned sample is
checked against the Bridge rules, including potential generated terrain and
both kits. All equipment choices must be kit-compatible for both players.
Resident training and evaluation require fixed Bridge spawns and equipment;
`auto` reports a host fallback. Sampled players are assigned through selective
episode reset and retained across death and goal resets. Sampler state and
native reset counters are checkpointed together; resume starts fresh episodes.

## Learner Configuration

The plan's `learner` object owns all effective PPO settings. The compiler fills
omitted values; CLI overrides take precedence for new experiments. CLI names
replace underscores with hyphens (for example `--gae-lambda` and `--ent-coef`).

| Field | Default | Valid Values |
| --- | --- | --- |
| `hidden_dim` | 256 | Positive integer; trainer maximum 4096 |
| `lr` | 0.0003 | Finite, positive |
| `epochs` | 4 | Positive integer |
| `minibatch_size` | 1024 | Positive integer |
| `gamma` | 0.99 | Finite, 0 through 1 inclusive |
| `gae_lambda` | 0.95 | Finite, 0 through 1 inclusive |
| `clip_eps` | 0.2 | Finite, strictly between 0 and 1 |
| `vf_coef` | 0.5 | Finite, nonnegative |
| `ent_coef` | 0.01 | Finite, nonnegative; zero disables entropy regularization |
| `max_grad_norm` | 0.5 | Finite, positive |

`clip_eps` controls both policy-ratio and value clipping, preserving the original
PPO behavior. Positive `ent_coef` encourages stochastic exploration, not faster
deterministic convergence. GAE and optimization consume the resolved settings
directly. No hot reload is supported.

The resolved experiment and `config.json` options record every effective value.
Run metadata, `latest.pt` and retained policy snapshots additionally include
`metadata.learner_config`; `metadata.learner` remains the controller-mode label.
The resolved plan hash includes learner settings. Resume rejects changed values;
use `--initialize` for a new experiment with compatible weights and a new optimizer.
Older checkpoints may omit the newly configurable fields: resume verifies the
original hash and applies the established defaults before comparison. Historical
manual edits to unrecorded class constants cannot be reconstructed automatically.

Rosie submission exposes the same settings, including single-variable sweeps.
Keep training/evaluation conditions fixed across trials and compare several seeds
at equal transition budgets where possible; changing worlds/rollout changes the
experience represented by an update. Sweep support does not automatically create
a grid or change the plan's seed.

## Collection Profiling

Profiling is opt-in and does not change the experiment/checkpoint contract.
From the project root, use `--profile-every N` with the Python trainer, or:

```sh
bash rosie/submit.sh --profile-every 10
python -B -m simulator.training.analyze_metrics simulator/training/runs/<run-name> --timings
python -B -m simulator.training.analyze_metrics simulator/training/runs/<run-name> --timings --stage <stage-name> --json
```

For diagnosing an update that does not finish, set `MCSIM_TRACE_PROGRESS=1` in
the trainer environment. Flushed `TRACE` lines identify update, rollout-step,
environment-step, reset, GAE and optimization boundaries. Unlike completed-update
profiles, these lines remain visible if the trainer stops mid-update. Tracing
adds output and may change timings; leave it unset for normal training.
Set `MCSIM_TRACE_NATIVE=1` as well to print flushed native upload, kernel,
synchronization and download boundaries. Use it with `--profile-every 1` so
CUDA physics synchronizes explicitly; without profiling, the download is the
next synchronization boundary. Native tracing also reports CPU physics.

For a one-batch diagnostic, set `MCSIM_CAPTURE_STEP` to a positive 1-based
native step and `MCSIM_CAPTURE_PATH` to a new persistent file. For GPU steps
after the first, the trainer downloads the complete state after the preceding
step, incorporates any intervening resets and target controls on the host,
and writes the preserved pre-step buffers after launching the target kernel
but before synchronizing. Step 1 downloads immediately before its launch. The
header records source identity, terrain and buffer sizes; the remaining bytes
are native struct buffers, including projectile pools and RNG state. This is
an ABI-specific diagnostic, not a portable checkpoint. Capturing synchronizes
the device, writes a potentially large file and can change timing. The counter
is per native batch, and multi-arena runs are not supported by this single-path
diagnostic.

Build `minecraft_sim_capture_replay` in a matching native build to replay one
captured tick for a contiguous world range. For example, on Linux:

```sh
cmake --build simulator/build-research --target minecraft_sim_capture_replay
timeout --kill-after=2s 10s simulator/build-research/minecraft_sim_capture_replay <capture.bin> cpu <first-world> <world-count>
```

The `cuda` mode requires a CUDA-enabled build and a GPU allocation; always bound
diagnostic runs because the replay can hang. The reader checks recorded struct
sizes but cannot prove ABI compatibility: preserve the captured source hash,
compiler and platform. CPU and CUDA replays, different batch sizes and added
instrumentation can produce different timing or code generation.
The `cuda-observe` mode additionally samples world and player tick counters on
a nonblocking CUDA stream. These samples race the kernel and can be stale,
inconsistent or unavailable; a matching tick does not prove a world finished.

Zero (the default) disables profiling. Positive intervals select global update
multiples, including after resume; profiling settings are invocation options,
not inherited checkpoint constraints. Direct batch jobs use `SIM_PROFILE_EVERY`.
The batch launcher rebuilds the native library; direct Python runs must rebuild
`minecraft_sim_training` first. Older libraries still work with profiling off;
requesting profiles without the additive native API fails explicitly.

Sampled metric rows carry `collection_profile`, version 1:

- `seconds`: cumulative wall seconds for setup, observation/action transfers,
  learner/opponent inference, native step, reward breakdown, next-value pass,
  rollout storage, episode bookkeeping, environment/opponent resets and GAE.
  Dot-named reset children split sampling, payload assembly, JSON encoding,
  native application, output copies and unchanged-group observations. Children
  are included in their parent, not additional collection time.
- `native_seconds`: summed across arena batches, splitting action decoding,
  controls upload, physics, state download, rewards, step observations, reset
  JSON parsing/validation/application/observations, and explicit observation
  calls. These are included in Python/native-call wall timings, not additive.
- `cuda_stream_seconds`: CUDA-event spans on PyTorch's current stream for
  transfers, inference, storage and GAE. Spans may include host submission gaps;
  they are not pure kernel-time or GPU-utilization measurements. Native timings
  use wall clocks, with a CUDA wait after physics and reset kernels only while
  profiling. The Python timer also synchronizes once at collection end.
- `counts`: worlds, rollout steps, reset calls/worlds, spawn rejection attempts,
  corner fallbacks and native arena batches. Spawn counts cover collection
  resets only, not initial construction, evaluation or curriculum boundaries.
- `total_seconds`, `synchronize_seconds`, `unaccounted_seconds`: collection
  profiler duration, final CUDA wait, and residual outside top-level phases.

The timing report excludes the first five recorded updates by default
(`--skip-updates N`), separates profiled/unprofiled weighted training throughput,
and groups rates by stage. `--stage NAME` also filters phase averages. Use
unprofiled updates for performance comparisons: sampled updates include event,
clock, serialization and synchronization overhead. Compare matching stages and
similar reset counts with the same plan, seed, world/rollout/model sizes, CPU
allocation/thread count and replay/evaluation cadence. Keep each job's config,
metrics and Slurm log as its baseline provenance. Timing instrumentation itself
does not draw RNG or alter the order of sampling, policy actions or updates.

Research runs expose a dashboard one-shot profile request. The dashboard writes
an atomic request record in the run directory; the trainer consumes it at an
update boundary, profiles collection and PPO optimization, and stores both in
the request record and that update's metrics row. `profile` in the request and
`collection_profile` in metrics remain the collection data; the optional
`optimization_profile` is present in both for newer trainers. Older trainers
can return only collection data, and already-running trainers must be restarted
to pick up the new instrumentation. Periodic `--profile-every` remains
collection-only.

The optimization profile reports cumulative host wall timings for setup,
shuffling, policy evaluation (including fixed-action checks and minibatch
indexing), loss calculation, finite-loss check, backward, gradient clipping,
Adam, statistics and results. Its counts include samples, epochs and
minibatches. On CUDA, event spans cover only the first 16 minibatches, or all
if fewer, with the actual sample count recorded as `cuda_profiled_minibatches`.
They are stream elapsed spans, not pure kernel time, and can include host
submission gaps. Host phase timings can include waits on earlier GPU work;
neither timing type independently attributes exact GPU compute time. Setup,
shuffle and results have host timings but no CUDA spans. The final profiler
synchronization is separate, and instrumentation intentionally slows the
sampled update; compare unprofiled updates for throughput. A request remains
pending until training reaches another update; runs started without the
request-support marker cannot service it.

## Standalone Baseline Diagnostics

`python -B -m simulator.training.evaluate_checkpoints prepare --output NEW_BUNDLE`
freezes retained checkpoints/configs from `am-v2-s20/s40/s60` at the latest exact
common update, stage and transition budget. `run NEW_BUNDLE` evaluates the
shared scripted/frozen-checkpoint roster without training. Every fixed batch
has the same sampler seed and predetermined episode IDs/seats; completed worlds
are retired from scoring, not replaced. Retired worlds still receive maintenance
resets required by the native adapter; they never contribute extra episodes.
Defaults are 256 episodes per matchup, split evenly
across learner seats. Results distinguish death, mutual loss and timeout, retain
episode lengths/assignments, and state the independent-Bernoulli assumption
behind Wilson win intervals. Training opponent weights are not evaluation
conditions. Changed policy/scenario/controls/rewards/limits fail compatibility.
Use a fresh bundle for another run; smoke overrides are not benchmark evidence.

`python -B -m simulator.training.benchmark_ppo --checkpoint FULL_CHECKPOINT
--output NEW_OUTPUT --device cuda --library LIBRARY` captures one real rollout
and optimizes identical cloned data/model/Adam state for each minibatch size.
Defaults compare 1024/4096/8192/16384 with two epochs; timings synchronize CUDA
before and after optimization and exclude setup. Optional `--profile-trace`
traces only a few minibatches of the smallest baseline size, separate from
unprofiled repeats. `--smoke --device cpu` is explicitly synthetic. Neural
opponent RNG restoration requires the checkpoint's device type; do not relabel
CUDA RNG state as CPU state. Larger minibatches change learning dynamics; this
benchmark does not establish policy quality. See the
[Rosie diagnostic launcher](../../rosie/diagnostics.sbatch) for isolated GPU jobs.

## Sweep Metrics And PNG Comparisons

The [shared-GPU runner](../../rosie/AGENTS.md#shared-gpu-sweeps) starts independent
trainers from frozen compiled experiments. Normal trainer CLI/checkpoint formats
are retained. `sweep.prepare` uses the compiler and trainer option validation;
trial names include normalized values and equivalent numeric values are rejected.
The supervisor uses bounded asynchronous subprocesses rather than Python threads
for training, with separate RNG/CUDA contexts, stdout/stderr and output folders.
Default concurrency is all trials; the optional cap is not a hardware predictor.

New metric rows include `elapsed_seconds`: cumulative time from entry to training,
including initialization and prior iteration checkpoint/stage work. It excludes
interpreter import, queue/build time and the current row's subsequent checkpoint;
supervisor trial durations additionally include process startup/final checkpoint.
Checkpoints preserve elapsed time across resume; legacy checkpoints start a new
elapsed segment. This clock is separate from iteration_seconds and is included
in the dashboard's sanitized metric fields.

`plot_sweep.series` reads the exact trial paths through `analyze_metrics.read_run`;
explicit run selection must not choose the newest sibling. Readers ignore an
incomplete trailing JSONL record. Cached evaluations are deduplicated by suite
and snapshot_update and anchored to the matching training row. Missing/pending
trials contribute no points, not zeros. Old metrics estimate elapsed time by
summing iteration_seconds and display a warning. Charts share one metric/x-axis
and never mix reward scales or pretend updates are equal experience budgets.
Matplotlib uses the Agg canvas directly, without a display/server, and atomically
replaces the PNG. Rendering is separate from training and can run at any time.

### Performance Metrics

[metrics.py](metrics.py) owns chart IDs, labels, units, source fields and scales.
The dashboard receives this catalog with each run; the PNG CLI uses the same
catalog for `--metric`. Rates are logged as fractions and displayed as percentages
exactly once. `--opponent ID` selects a training opponent; `--suite NAME` selects
an evaluation. Training metrics default to `--aggregation rollout`; `recent`
selects the rolling 1,000-episode window. All metrics support
`--x elapsed_seconds|samples|update`:

```sh
python -B -m simulator.training.plot_sweep simulator/training/sweeps/<name>/sweep.json --metric training_win_rate --opponent past --x samples --output training-wins.png
python -B -m simulator.training.plot_sweep simulator/training/sweeps/<name>/sweep.json --metric training_return --x elapsed_seconds --output training-returns.png
python -B -m simulator.training.plot_sweep simulator/training/sweeps/<name>/sweep.json --metric training_win_rate --aggregation recent --output recent-training-wins.png
```

The dashboard's Benchmark / Training toggle switches performance panels, headline
scores and suite/opponent controls without changing axes or hiding PPO/runtime
diagnostics. Training always shows full-rollout summaries; bounded recent history
remains available internally and through the PNG CLI, not a dashboard selector.
Benchmark charts default to all recorded suites, with independent snapshot-aligned
lines and legend visibility; selecting a suite restores its individual headline
metrics. Multiple suites are not averaged because their conditions can differ.
Opponent details remain collapsed by default and live refresh preserves the mode.
The smoothing slider maps positions 0..1000 to rounded `500 ** (position / 1000)`
EMA spans: 1 is Off, the midpoint is 22, and the maximum is 500. It updates charts
on input, displays the actual span, and exposes that value through aria-valuetext.
Chart windows offer Latest, Range, Stage and All modes. Latest uses an exponential
slider from one to all currently recorded rows, retaining the chosen row count as
new updates arrive. All follows the entire growing run. Range has paired sliders
and exact inclusive PPO-update inputs; its endpoints stay fixed on live refresh.
Stage lists configured and recorded stages, defaults to the latest recorded stage
on first selection, and follows new rows within the selected stage. Stage/range
selections reset when changing runs; mode and smoothing remain selected. Every
performance/diagnostic chart shares the chosen window on any horizontal axis.
Benchmark filtering uses the evaluated snapshot's update/stage, not the row
carrying a cached result. EMA retains earlier context within the same stage before
cropping; the window never changes its span or bridges stage boundaries. Headline
cards and curriculum milestone panels remain live run summaries, not windowed.

`training_rollout` contains a summary of every learner episode completed during
that rollout, plus `training_opponents` summaries with their own episode counts.
Counters and sums reset at collection entry; partial return/tick totals persist
across rollouts. Episodes that started earlier contribute their entire return and
length when completed. No unfinished episode enters a mean. Existing root-level
`training_*` fields retain their rolling 1,000-completion semantics for compatibility;
the two aggregations are never silently substituted. Four recorded outcome rates
sum to one. Both players losing is a draw; timeout is a nonterminal time-limit ending.
Winning/losing lengths are absent when that outcome has no completions.

Completed history is checkpointed. Resume starts fresh worlds and fresh unfinished
totals, while retaining completed history; stage changes clear both. Native
`mcsim_losses` reads loss flags independently of reward weights. Older libraries
fall back to terminal snapshots (correct but slower); rebuild the library and
restart/resume trainers for the fast path and new metric logging. Full-rollout
bookkeeping adds counters/sums and a small JSON block, not extra simulation,
inference or evaluation calls; H100 overhead has not been measured.

RunStore recovers aggregate historical outcomes in memory only for opponent-pool
research logs with matching stage identity, known finite nonzero win/death weights,
integer reward-derived event counts and counts that reconcile with terminal endings.
Existing recorded rollout data always wins. `source: recorded|recovered_rewards`
distinguishes provenance. Recovered death events cannot separate losses from double-loss
draws, so only `training_loss_or_draw_rate` is exposed alongside win/timeout rates.
Original files are never rewritten. Historical episode returns, lengths and opponent
splits remain unavailable, not fabricated from rollout reward or cached benchmarks.

Benchmark curves deduplicate cached snapshot results and show their actual update,
episode count and freshness. Moving self-play references and saturated benchmarks
are identified in the dashboard. Training reward is reward per learner tick, not
episode return or a universal strength score. Reward breakdowns are weighted reward
contributions, not raw HP damage; raw combat counters remain a separate extension.
Stage markers identify changed tasks; training lines/EMA do not bridge boundaries.
Untimed historical points are omitted on elapsed axes, never placed at zero.

## Research Training Plans

Pass `--plan simulator/setups/curricula/shield-axe-curriculum.json` (PowerShell
`-Plan`), also the default for new runs. Plans are
`minecraft_sim_training_plan`, version 2; unknown fields, capabilities, controls,
rewards and items fail rather than silently defaulting. Version-1 authoring plans
must be rewritten; historical checkpoint inference/replay remains supported.
Paths inside authoring files are relative to the containing file's directory.
`--updates` is the maximum additional updates for this invocation; stage
budgets may complete the curriculum sooner. The plan's seed owns sampling and
learner initialization. The removed `--schema`, `--environment` and `--seed`
training flags have no implicit migration aliases.

### Plan And Episode Contracts

- Authoring lives centrally in [setups](../setups/), separating
  [arenas](../setups/arenas/) (bounds/blocks/rules),
  [environments](../setups/environments/) (initialization/distributions/task),
  [policies](../setups/policies/) (observation/action descriptors) and
  [curricula](../setups/curricula/) (learner/controllers/mixtures/stages/evaluation).
  The compiler produces one `minecraft_sim_experiment`, version 1, with no
  unresolved authoring references. Config uses `experiment`, not an authored plan
  copied alongside repeated environment defaults.
- All files under `simulator/setups/` are editable experiment data, not test
  fixtures. Do not read those arenas, environments, policies or curricula in
  automated tests, including implicitly through the trainer's default plan.
  Use inline test-owned definitions or the dedicated JSON fixtures under
  `simulator/tests/setups/`; `_test_plans.py` owns shared test-plan references.
  Temporary fake checkouts may create their own setup trees to test discovery
  and submission. Changing or emptying the real setups directory must not break
  automated tests; avoid per-preset assertions.
  For an explicit one-time check, run
  `python -m simulator.training.validate_plans [file-or-folder ...]` from the
  project root. With no paths, it recursively checks the curricula directory;
  an empty selection succeeds. It uses the compiler to validate JSON, references
  and semantics, reports each file and exits nonzero if any fail. It does not
  train, load a native library, submit jobs or enforce preset-specific settings,
  and is deliberately separate from the automated suite.
- All stages share one immutable policy layout. The equipment policy fixes 78 named catalogue
  features and eight heads with a stable weapon-slot count across all stages
  and evaluation scenes; later catalogue additions do not change it. Explicit
  descriptors permit smaller research layouts. It includes own slot contents,
  but only visible selected-weapon/shield/armor information for the opponent,
  not hidden inventory or the legacy opponent slot index.
- Arenas contain geometry only. Environment arena selection resolves to a
  weighted set of concrete episode templates internally. Environments are embedded
  into the resolved experiment/checkpoint; edited/deleted source files do not alter
  implicit resumes. Arena assignment is sampled once per world. Worlds sharing
  a scene use one native batch and immutable terrain. Changing only player
  state/loadouts never rebuilds or uploads terrain.
- Environment spawn sampling: `sample: world|episode`, optional `region` with `min/max`
  XYZ, `minimum_separation` (at least 0.6), `yaw` and `pitch`. Sampling uses
  256 independent rejection attempts for collision-free positions in the
  supported air/stone scene. On exhaustion, choose a random collision-free,
  separated region-corner pair and randomize player assignment; this fallback
  is not a uniform interior draw. If no valid corner pair exists either, fail
  explicitly with world, region and separation diagnostics. Normal successful
  draws and checkpointed component RNG ownership are unchanged. Without a
  region, preserve positions.
- Environment equipment sampling: `sample: world|episode`, `players: independent`, and
  `loadout`. Specified loadout fields replace the base field; unspecified ones
  inherit it. Weapon slots never shift; the compiler pads missing slots with air
  to preserve the nine-slot policy interface. Air means an empty hand/absent shield
  or armor. Each slot can be literal or a weighted choice. Duplicate non-air
  weapon IDs across slots are rejected; repeated air is valid.
  Armor can vary independently by slot using the same choice syntax.
- Weighted choices use `{"choices":[{"value":"minecraft:shield","weight":1},
  {"value":"minecraft:air","weight":1}]}`. Look values also accept
  `{"uniform":[-180,180]}`. Literal values do not draw RNG. Separate persistent
  streams own arena selection, spawns, equipment, opponent selection and player
  side selection. World samples cache across resets; changing a component's
  stage configuration invalidates only that component's cache.

An episode resolves concrete players/loadouts before native reset. ABI2 additive
`mcsim_reset_players` validates the entire selected batch before mutation,
retains per-world slots, and reuses terrain. `mcsim_scenario_for` returns the
actual initial scenario, not a sampling distribution. Ordinary native reset
restores the world's most recently assigned players. Initial scene templates
are validated when the sampler is constructed or reconfigured, not per episode;
sampled players still undergo loadout normalization and finite-value checks.
Item whitelists are immutable and built once at module import. `resolve_players`
defensively copies the input players once, then creates fresh weapons/armor
containers without deep-copying each loadout again. Returned values must remain
isolated from caller inputs, sampler templates and cached equipment; cached
samples still undergo the same validation on every reset.
The reset hot path draws both candidate positions in one NumPy call and uses
scalar separation checks, retaining six uniform draws per rejection attempt,
the 256-attempt limit and the existing corner fallback. Player assembly copies
only mutable loadout containers before the final validating deep copy; returned
players cannot alias scene templates or cached equipment/spawns. Regression
checks compare seeded samples and checkpoint RNG state with the previous draw
pattern, including fallback and selective-reset behavior. Reset optimizations
do not require a native rebuild; already-running trainers must restart/resume
to load updated Python code. CPU reset microbenchmarks are not CUDA throughput
measurements.
Sampled resets reuse the observations returned by `mcsim_reset_players` rather
than immediately recomputing them; untouched arena groups are observed normally.
Initial scene templates
and live world state have distinct ownership: future block edits must be
per-world, restore on reset, and distinguish initial/protected blocks from
placed blocks. Placement/breaking are not implemented; do not accept settings
that pretend to enable them or allocate mutable terrain for unchanged worlds.

### Controllers And Constraints

`opponents` maps IDs to supported controller definitions:

```json
{
  "target": {"type":"scripted","controller":"stationary_target"},
  "fighter": {"type":"scripted","controller":"basic_melee","options":{"strafe":true}},
  "frozen": {"type":"checkpoint","path":"simulator/training/runs/baseline/latest.pt"},
  "policy": {"type":"self_play"},
  "past": {"type":"frozen_self_play","every_updates":100}
}
```

Checkpoint files are trusted input, loaded with `weights_only=True`; matching
semantic contracts and finite parameters are required. Their SHA256 identities
are embedded in the plan; changed opponents reject resume. Different legacy or
custom layouts require explicit adapters and are not implicitly remapped.
Checkpoints do not import their optimizer or curriculum into the opponent.

For host-staged structured Bridge plans, a completed
`snapshots/bridge-baseline.pt` can be used as a `checkpoint` opponent by setting
its `path` in the opponent definition. The learner plan must use the same scalar
policy and Bridge observation descriptor. Checkpoint weights and saved fixed
controls remain frozen; `deterministic: true` selects argmax actions. Use the
completed snapshot rather than a changing `latest.pt`; replacing the file
invalidates the recorded hash and prevents resume. Scalar Bridge and live
serving do not accept these structured checkpoint opponents.

Self-play binds to the current learner model, with weights fixed during each
rollout and following subsequent PPO updates, including episodes spanning updates.
It acts from the opposing player's own observations and honors the current
stage/evaluation fixed controls. Only the designated learner's transitions enter
PPO. Sampling uses a separate, checkpointed RNG; the learner weights are saved
once, not duplicated in controller state. Optional `deterministic: true` selects
argmax actions; default inference samples actions. Evaluation and replay pools
bind to the same learner without changing training-pool RNG state.

`frozen_self_play` uses an independent frozen copy of the learner, initially at
update zero (after `--initialize` if supplied). Required `every_updates` counts
global completed PPO updates, not stage-local updates. After each matching update,
capture the new weights and the current stage's fixed controls. New episodes use
the latest snapshot; episodes already running keep their assigned version and
controls until reset. Inference has a separate checkpointed sampling RNG and
accepts the same optional `deterministic` flag as self-play/checkpoint opponents.
Only the latest snapshot and versions still assigned to episodes are retained;
obsolete versions are discarded, not accumulated into an opponent history.
The resume checkpoint embeds their weights, controls, assignments and RNG state.
Resuming still starts fresh episodes, all assigned the latest saved snapshot;
it does not recapture the resumed learner or reset the global capture schedule.
Evaluation uses the latest training snapshot with isolated RNG, even in suites
pinned to another stage. Replay uses the snapshot assigned to the sampled world;
its opponent provenance includes `snapshot_update`. Neither captures the learner
implicitly. No extra checkpoint files are written for these rolling opponents.

Use [controllers.py](controllers.py)'s `register_controller`, or an explicit
trusted `package.module:factory` controller name. Factories receive `contract`,
`count`, `seed`, `options`; see existing builtins for their exact signature.
Implement `act(observations, indices=None)`, `reset(mask)`, `state_dict`,
`load_state_dict`, and `describe`/`provenance` properties. Inputs are `[N,F]`,
actions `[N,H]`; indices address persistent slots within the full world count.
Reset masks always span the full count. State must be `weights_only`-safe.
Controllers use contract feature scales and semantic choices, not preset indices.
Observation offsets count expanded columns via `contract.observation_width`, not
descriptor indices. Builtins undo nonzero scale and decode one-hot categories;
required features with an all-zero unknown encoding raise rather than guess.
Clipped scalar features remain clipped; controllers cannot recover discarded
values. Custom controllers must follow the same expanded layout.
Module factories execute local Python: only configure trusted code.

Each world's opponent and learner side are sampled per episode and held fixed
until it ends. Only learner transitions reach PPO. Frozen controllers use local
sampling generators rather than consuming the learner's RNG. The built-in
fighter requires target distance/yaw/pitch-error features; shielding and explicit
axe/sword switching are opt-in options with validated prerequisites.

Additional scripted controllers:

- `random_walk` uses `self.yaw_fraction` and all eight `arena.ray_world_*`
  features (50-block normalized distances) to choose among all eight non-neutral
  movement choices. `change_interval` defaults to 20 ticks (integer 1..1,000,000);
  `wall_margin` defaults to 1.25 blocks (finite, strictly between 0 and 10), and
  `sneak` defaults to false. Sneaking requires the policy's boolean `sneak` head;
  when that head exists, false must be an available choice.
  Resample when the interval expires or a wall blocks the current direction;
  if every direction is obstructed, choose the greatest reported clearance.
  It never attacks, jumps, sprints or uses a shield; those heads require a
  false choice when present. Each actor owns a `SeedSequence([seed, actor])`
  generator. Checkpoints save generator state, direction and remaining ticks.
  Selective reset clears direction/timer without rewinding any actor's RNG;
  sub-batch order does not change an actor's random sequence.
- `stationary_melee` uses the basic fighter's aiming, attack timing and optional
  shields/weapon selection, but always selects neutral movement. Its only
  options are `attack_interval`, `melee_distance`, `shield`, `axe_slot` and
  `sword_slot` with the same defaults/prerequisites as `basic_melee`.
- `tactical_melee` accepts the basic fighter's options plus `style` (default
  `evasive`). `evasive` retreats below `melee_distance - 0.3`, circles within
  0.8 blocks beyond melee distance and approaches beyond that. `aggressive`
  presses forward even in melee range, sprints when enabled and pulses jump
  on nearby attack intervals if the policy allows it. `patient` requires
  `self.attack_charge`, retreats below 95% charge and approaches/circles when
  charged; it suppresses uncharged attacks. Evasive/patient need backward,
  left and right choices. They reuse the base fighter's checkpointed timers.

These controllers are also available in independent live duels. Controller
requirements remain contract-dependent: required observations and action choices
must exist in the selected policy layout or the duel is rejected before startup.

Stage `controls.fixed` maps head names to semantic values, e.g.
`{"attack":false,"movement":"neutral","weapon":0}`. Omitted heads remain learned.
Fixed heads bypass sampling and contribute neither log probability nor entropy;
optimization evaluates the same constrained distribution. Constraints are saved
with the rollout, checkpoint and replay; HTTP and checkpoint inference honor
them. Do not overwrite unconstrained samples after sampling.

### Stages, Evaluation And Checkpoints

Stages have unique names, an environment reference, a named opponent mixture,
optional controls, typed environment/task patches and advancement criteria.
Stage configuration resolves independently from the declared environment,
not the previous stage. Arrays replace, null disables optional sampling,
and partial spawn patches need not repeat an entire environment.
Environment task rewards are explicit: unspecified terms are zero. A stage's
task reward patch replaces the reward map, avoiding accidental inherited
no-damage/timeout penalties. Supported reward mechanics/units
remain those documented above/below; adding weights does not implement mechanics.

Advancement supports `{"updates":300}`, `{"episodes":1000}`,
`{"transitions":100000}`, or
`{"evaluation":{"suite":"held","metric":"win_rate","at_least":0.75}}`.
Compose with explicit `any`/`all` lists. Updates count completed PPO updates
within the stage; transitions count learner decisions, not opponent decisions.
Budgets are checked after a complete rollout/update, so episode/transition
budgets can overshoot by one rollout. Transitions reset active episodes without
combat losses and record `curriculum_boundary` in metrics. Completed plans stop;
extending them is a new experiment, not an incompatible resume.

Evaluations remain synchronous: after scheduled PPO updates, run separate seeded
worlds in model eval mode and isolated RNG. They never contribute training
transitions. Each suite requires `every_updates`, `episodes` and `seed`;
optional `worlds` selects parallel worlds, capped at its episode count. Omission
preserves the historical maximum of 16 worlds. Behavior evaluations require a
native library advertising `behavior_events_version: 1`.

When the effective rollout backend is `cuda-resident`, each suite is checked
independently for resident evaluation. Supported Bridge suites use a portable version-3 or version-4 descriptor and the resident Bridge opponents; supported duel suites use
stationary, current-policy, compatible checkpoint or frozen self-play opponents
and require `cuda_resident_behavior_version: 1`.
Duel suites require one arena and no per-episode spawn/equipment sampling;
Bridge suites support weighted arenas with fixed spawns and equipment. Unsupported suites use host evaluation and
record `resident_fallback_reason`; each result records its effective `backend`.
Resident evaluation keeps episode bookkeeping on the GPU and checks completion
and native status every 32 ticks. It retains exact episode counts, Bridge seat
balance and existing result fields, but its sampler produces different stochastic
trajectories from the host backend. Results near advancement thresholds can
therefore differ. Evaluation still uses the configured `worlds`; increasing it
may improve utilization but also changes seeded sampling and should be measured.

Each episode contributes at most one success to each behavior rate.
`self_launch_rate` requires one own wind explosion adding at least 0.2 blocks/tick
upward velocity. `mace_smash_rate` requires an accepted mace hit with the native
smash fall-distance condition. `launch_smash_rate` requires both for the same
learner, with the smash during the resulting uninterrupted airborne period and
within 80 ticks of the launch. Landing after becoming airborne, expiry or reset
breaks the link; another player's impulse does not qualify. A launch in the same
tick as a smash is not retroactively credited. These are behavioral proxies, not
proof of intent or vanilla parity; another force may also affect the flight.

Stage-local `evaluations` run only while their stage is active. Intervals count
completed updates within that stage, including updates restored on resume.
Suites inherit the stage's fully resolved environment, opponents, controls,
sampling, rewards and episode limit. For example, inside an aim stage:

```json
"evaluations": {
  "aim_accuracy": {
    "every_updates": 25, "worlds": 64, "episodes": 64, "seed": 1729
  }
},
"advance": {
  "evaluation": {"suite": "aim_accuracy", "metric": "reward_mean", "at_least": 6}
}
```

Top-level suites use global update intervals. A `stage` reference pins their
conditions to that named stage, regardless of which stage is currently training:

```json
"evaluations": {
  "shield_axe_combat": {
    "stage": "shield_axe_combat",
    "every_updates": 50, "worlds": 64, "episodes": 64, "seed": 1729,
    "overrides": {"opponents": "shield_axe"}
  }
}
```

For a held-out opponent panel, reserve distinct opponent IDs/mixtures exclusively
for evaluation and do not reference their results in advancement criteria.
Separate suites produce separate win rates; fixed stage conditions/seeds make
curves comparable across curriculum changes. Global suites also run during early
stages, providing a baseline, while their pinned controls remain independent of
the learner's current constraints. Synchronous evaluation consumes wall time but
never PPO samples; do not interpret scripted-style success as human-play parity.
Use test-owned plans to verify separation and RNG isolation, not assertions over
editable curricula. The authored advanced example is opt-in validation input.

Inherited suites accept condition changes only inside `overrides`: `environment`,
`opponents`, `controls`, `task_override`, `spawns` and `equipment`. Controls merge
by head; `{"controls":{"fixed":{"attack":null}}}` releases one inherited
head, and `{"controls":{"fixed":null}}` releases all. A supplied task reward
map replaces all inherited weights; omitted terms are zero. Task fields and
sampling patches otherwise retain unspecified values; arrays replace and null
disables optional sampling. An environment override replaces scene/player and
sampling defaults with the new environment, but retains the inherited task,
controls and opponents unless separately overridden. Paths remain relative to
the training-plan file. Policy layout is never overridden by a suite.

Existing top-level suites with an explicit `environment`, opponent mixture and
direct condition fields remain supported, with default unrestricted controls;
they do not inherit a stage. Do not mix those direct fields with inherited
`stage`/`overrides` syntax. Suite names must be unique across the plan. Advancement
may reference a global suite or one belonging to the current stage, never a
different stage's local suite. Conditions are compiled into portable experiments;
resuming needs no authoring files. Existing resolved plans retain their hashes.

Suites report exact episode count, mean episode return and wins/episodes. Wins
require opponent death/exit with the learner still alive/in bounds; timeouts count
as non-wins. Evaluation `reward_mean` is per-episode return, unlike training's
per-decision `reward_mean`. Results retain `worlds`, `seconds`, `snapshot_update`
and training `stage`/`stage_index`, including when reused on later metric rows.
Advancement is checked after evaluation and before collecting the next rollout;
stage changes clear prior advancement results.

Metrics separate `collection_seconds`, optimization-only `update_seconds`,
`evaluation_seconds`, `evaluation_episodes` completed this update, and
`replay_seconds`. `iteration_seconds` includes all these phases and bookkeeping,
but excludes stage-boundary resets, logging and checkpoint writes. Training-only
`player_transitions_per_second` uses this inclusive duration; evaluation samples
never inflate the numerator. CUDA runs additionally report per-update PyTorch
allocator peaks, `cuda_peak_allocated_bytes` and `cuda_peak_reserved_bytes`;
these do not include the native simulator's allocations or total device memory.

Replay cadence counts completed training episodes.
Samples are separate complete duels using a concrete sampled scene, real pool
opponent, learner side and stage constraints, with semantic replay controls.
Evaluation/replay must leave learner RNG and subsequent training unchanged.

Legacy research checkpoints retain the PPO envelope; registered trainers use
the agent training envelope. Both embed the resolved experiment, stage/budget
progress, sampler caches/streams, pool/controller state, and opponent identities.
Resume without `--plan` restores the embedded plan. World count, rollout length,
episode-limit override and architecture must match. Resume starts fresh episodes,
not exact mid-episode trajectories: native world state is not serialized.
`--initialize CHECKPOINT --plan NEW_PLAN` transfers compatible learner weights
only, starting new optimizer/schedule/sampling state. Research checkpoints serve
through the same descriptor-based HTTP/mod bridge as existing policies.

Run `python -B -m unittest simulator.training.test_controllers
simulator.training.test_experiments simulator.training.test_research
simulator.training.test_deployment -v` after building the native library; Training
and All launcher/CI scopes include these checks. CUDA and JDK25/live gates remain
separate. For new primitives, follow the extension recipes below, including
independent native/live encoders and fixtures; do not add preset-specific PPO
branches.

## Shield/Axe Curriculum Preset

[shield-axe-curriculum.json](../setups/curricula/shield-axe-curriculum.json) is a 1,500-update
experiment: aiming 100, attack timing 200, pursuit 200, equipment combat 1,000.
Budgets are fixed updates, not evaluation thresholds. The run needs an invocation
cap of at least 1,500 updates to finish in one invocation.
Each stage sets `task_override.max_ticks` to cap individual episodes: aiming 100,
attack timing 300, pursuit 600, equipment combat 1,200 ticks. Evaluation retains
the environment's 1,200-tick cap. An explicit CLI `--max-ticks` overrides stage caps.
The preset owns its H100-oriented learner settings: hidden width 512, two PPO
epochs and minibatches of 16,384. General compiler defaults are 256/4/1,024;
explicit CLI overrides are saved into the resolved experiment.

All stages use the same flat enclosed arena, no armor, iron sword in slot 0,
and slot 1 containing an iron axe with probability 0.75 or air otherwise.
An offhand shield is present with probability 0.75. Both players independently
sample equipment once per world; ordinary resets and stage changes preserve it.
Spawns and look directions resample each episode. The attack stage samples
separations 2.0..approximately 2.61 blocks, but leaves movement learned so
knockback cannot permanently put the target out of reach. It fixes sprint,
jump, shield and weapon selection. The pursuit stage introduces moving/attacking
sword opponents; the final stage releases all constraints.

Final training opponent probabilities are 50% current learner policy, 5% sword
fighter, 15% shield fighter, 15% axe-switching fighter and 15% shield-and-axe
fighter. The first three stages remain scripted-only. These describe controller
behaviors, not guaranteed gear: absent-axe fighters fall back to their sword;
absent-shield fighters do not request shield use. Optional gear observations
gate builtin equipment choices; older contracts without those features retain
their existing behavior. Fixed-seed held-out combat evaluation runs 64 episodes
every 50 global updates with unrestricted learner controls and the original
scripted-only 10%/30%/30%/30% mix. It monitors progress without advancing stages
early, so its win rate does not include self-play wins.

[axe-shield-fighting.json](../setups/curricula/axe-shield-fighting.json) trains
one unrestricted 1,500-update combat stage, also with 50% current-policy
opponents. Its remaining episodes preserve the scripted shield/axe/combined
fighter ratio of 1:1:2, and its held-out evaluation remains scripted-only.
Opponent selection is sampled per episode, so these are probabilities rather
than exact per-rollout quotas. Resuming an older checkpoint preserves its
embedded mixtures; use a new run or `--initialize` with the edited plan to adopt
self-play instead of changing a resumed experiment.

This is a starting research budget, not a convergence claim or measured H100
runtime. No block edits, procedural terrain or checkpoint opponents are used.

## Pursuit/Melee Learning-Rate Comparison

[pursuit-melee-lr-comparison.json](../setups/curricula/v2/pursuit-melee-lr-comparison.json)
is a longer, scripted-only comparison with seed 42. Pursuit trains for 300
updates against stationary targets with at least four blocks of spawn
separation and a 600-tick episode cap. Melee then trains for 1,200 updates
against the sprinting/strafe-enabled sword fighter with a 1,200-tick cap.
Both stages keep movement, sprint, attack and look learned; jump is disabled,
weapon slot 0 is fixed, shields are disabled, and equipment sampling is removed.
Both players use the environment's fixed iron sword and no armor/offhand shield.
Reward weights inherit the environment unchanged; this is not a sparse-reward
or self-play experiment.

`melee_benchmark` pins the final stage's conditions across the whole run and
executes every 10 global updates (seed 1729). `pursuit_benchmark` executes every
10 pursuit updates (seed 2718). Each uses 128 episodes across 64 worlds and
reports win rate and mean episode return. Fixed update budgets never advance
early based on score; the global benchmark remains comparable across the stage
boundary even though training opponent/spawn/episode conditions change.

Select `v2/pursuit-melee-lr-comparison.json` in `bash rosie/submit.sh`, use a fresh
name such as `pursuit-lr`, and enter `multiple` for learning rate with `.0001`,
`.0003`, `.0006`, then an empty line. Keep world count, rollout length and other
settings identical. The wizard derives a 1,500-update invocation cap. Defaults
are hidden width 512, two PPO epochs and minibatches of 16,384. Runtime and
convergence are unmeasured; this first seed comparison does not establish a
statistically reliable best rate. Do not submit jobs from automated checks.

## Setup

From the repository root, with Python 3.10+ and a configured
[C++20 build](../AGENTS.md#windows-build):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r simulator/training/requirements.txt
cmake --build simulator/build --target minecraft_sim_training --config Release --parallel
```

Use the configured build tree if different. Recreate venv/build caches per
machine; they are not portable. MinGW stages dependencies beside the DLL.
Linux: `python3 -m venv .venv`, then
`.venv/bin/python -m pip install -r simulator/training/requirements.txt`.
Discovery searches `simulator/build*`, including VS Release/Debug; `--library`
avoids ambiguity.

## CPU Mode

```powershell
.\.venv\Scripts\python.exe -B -m simulator.training.train --device cpu --updates 100
```

Defaults: 16 worlds, CPU physics/policy, four CPU/OpenMP threads. A short check:
`--updates 1 --rollout-steps 16 --envs 4`; `--threads` controls parallelism.

## CUDA Mode

Install CUDA-enabled PyTorch using the
[official selector](https://pytorch.org/get-started/locally/) appropriate to the
driver. A CPU wheel cannot train CUDA policies. Simulator compilation also needs
a C++20 CUDA Toolkit and supported host compiler.

```powershell
.\scripts\run-gpu.ps1
.\.venv\Scripts\python.exe -B -m simulator.training.train --device cuda --envs 8192 `
  --library simulator/build-cuda/Release/minecraft_sim_training.dll
```

Default is 8192 worlds and CUDA physics/inference/PPO. Validate with
`--envs 256 --updates 1` before scaling. Never silently fall back to CPU.

Linux/A100, after venv/NumPy/CUDA PyTorch setup:

```sh
cmake -S simulator -B simulator/build-cuda -DMCSIM_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release
cmake --build simulator/build-cuda --parallel
ctest --test-dir simulator/build-cuda --output-on-failure
python -B -m simulator.training.train --device cuda --envs 8192 \
  --library simulator/build-cuda/minecraft_sim_training.so
```

## Task And Controls

Custom experiments use [the contract](../../docs/simulation_contract.md) and
the reusable authoring files linked above. Separate policy
descriptors select/order named observations/categorical controls; per-player
`loadout` defines supported Minecraft-ID weapons, armor/shields. Dimensions derive
from descriptors, not new preset IDs. Replay/live consume the resolved contract.

The environment selects geometry and task settings; `--plan` selects the
experiment. Parse/cache during setup. Resets reuse immutable terrain; CUDA
terrain stays resident. Stage timeout changes update the native task limit
without rebuilding geometry. Future block edits must use separate mutable state.

Historical low-level presets below describe compatibility fixtures, not the
public authoring API:

- One decision advances one physics tick; never real-time sleeps.
- Historical V1: movement(9), jump(2), sprint(2), attack(2), yaw(9), pitch(5).
  Movement order: neutral, forward, forward-right, right, backward-right,
  backward, backward-left, left, forward-left. Not legacy movement indices.
- Yaw deltas: `[-20,-10,-5,-2,0,2,5,10,20]`; pitch: `[-5,-2,0,2,5]` degrees.
  Attack is one tick's press; sneak=false; no v1 item/hotbar controls.
- The 22 observations retain old encoder feature groups, not stale caches.
  Eight horizontal world-yaw rays (0,45,...315) start at pose eyes and normalize
  to 50 blocks. Opponent offsets/aim use feet-relative positions. `SCHEMA` in
  [environment.py](environment.py) is the full versioned layout.
- Death, X/Z arena exit or falling below `bounds.min.y - 4` terminates. Exit is
  a task loss, not physics damage.
- Top-level environment `max_ticks` supplies episode length; `--max-ticks`
  overrides. Fallback 300 ticks=15 simulated seconds. Timeout is truncation:
  bootstrap final observation in GAE without carrying trace into reset.
- V1 returns observations `[worlds,2,22]`, rewards `[worlds,2]`, separate
  termination/truncation `[worlds]`. `reset(mask)` resets complete selected
  worlds, not single players. Return finals before reset; stepping finished
  worlds is an error. Rollout boundaries are not episode ends.

### Reward Semantics

Authored environment `task.rewards` maps explicitly define enabled rewards;
omitted terms are zero. Compiler output carries every supported weight.
The low-level concrete fixture adapter still reads historical
[reward_weights.json](reward_weights.json) defaults when no explicit weights are
supplied; this is not the authoring contract. Record resolved settings and
`reward_semantics` in checkpoint metadata.
Changed weights or semantics require a new run, not incompatible resume.
Rebuild older native libraries for reward ABI 5; ABI 1 through 4 are rejected explicitly.
The optional combat-event, win-speed and arrow-progress weights default to zero.
The expanded layout has ten base inputs, two event inputs, thirteen base totals
(including shield blocks), five shaping inputs/totals and eighteen per-player
step contributions.

- Damage rewards are `doing_damage * health_removed / 20` for attackers and
  `taking_damage * health_removed / 20` for targets. Weights specify points per
  full 20-HP health bar, not per hit. Use actual health removed after armor,
  absorption and damage immunity, capped by health remaining before the hit.
  Misses, blocks and absorption-only hits earn no damage reward and do not
  satisfy the episode's damage requirement. Critical/sweep mechanics remain,
  but have no separate reward multiplier: their actual damage is counted once.
  Self-inflicted projectile damage pays only `taking_damage`; it earns no
  `doing_damage` credit and does not satisfy the damage requirement.
- `blocked_with_shield` rewards actual non-axe blocks only. Axe hits,
  including disables, earn no block bonus. Held shields alone earn nothing;
  blocked hits earn neither damage reward nor damage penalty.
- `missed_attack` pays its signed weight per attempted swing with no player
  target, including block hits. Normally use a small negative weight. Player
  contact rejected by immunity, absorption-only hits and shield blocks are not
  misses. Suppressed inputs (miss cooldown, using a shield, dead actors) do not
  count as attempted swings. There is no per-episode cap.
- `missed_attack_ready_time` uses the same miss predicate, but pays its signed
  weight multiplied by `1 / attack_speed` seconds. It is separate from the
  flat miss term and is normally negative.
- `wind_self_launch` pays its weight times the positive vertical velocity
  increment in blocks/tick from the player's own wind-charge explosion. Other
  players' explosions, downward impulses and later movement are not credited.
  Contributions are per explosion, not per tick or an episode budget.
- `shield_disabled` pays its weight to the attacker once per actual disable of
  an active shield. It is not paid for weapon selection, ordinary axe hits,
  hitting an already-disabled shield or ticks of remaining shield cooldown.
  A later successful disable can pay again; there is no per-episode cap.
- `win_speed` pays once on a win, in addition to `won_duel`, as
  `weight * clamp(1 - elapsed_ticks / max_ticks, 0, 1)`. Use the completed tick
  count and current episode limit, including stage/CLI overrides. Losses,
  simultaneous losses and timeouts pay zero. A win on the final tick has zero
  speed bonus. Reset restarts elapsed time; no per-tick time penalty is added.
- Apply terminal win/loss and timeout/no-damage penalties once. Simultaneous
  losers both lose, not win. Shaping uses `good_aim`, `proximity`, `pitch_control`,
  `aim_hold` and `extreme_pitch_penalty` as per-player episode budgets, not
  per-tick rewards. Pay `weight * score / max_ticks` per tick, with scores 0..1.
  `aim_hold: 2` pays at most +2 over a full episode, whether its limit is 100 or
  1000 ticks. Negative weights bound total penalties. Early termination leaves
  the remainder unpaid. CLI episode-limit overrides use the same normalization.
  Event rewards are not divided by episode length; only `win_speed` scales its
  one-time win bonus by the remaining fraction of the episode limit.
- `arrow_progress` pays once per arrow, to its owner, on first enemy contact or
  terrain landing. Enemy contact scores 1. A terrain landing scores
  `clamp(1 - distance(impact, target hitbox) / launch_distance, 0, 1)`; resting
  arrows never pay again. This event is not divided by episode length.
  With a selected bow and ordinary ammo, `good_aim` and `aim_hold` use a full-draw
  intercept estimate with air drag/gravity, constant target velocity and inherited
  shooter velocity, rather than straight eye-to-eye pitch. The visibility gate
  remains eye-to-eye; this is a shaping heuristic, not a collision/hit guarantee.

Authored task example, with other rewards disabled:

```json
{
  "task": {
    "max_ticks": 300,
    "rewards": {"aim_hold": 2.0}
  }
}
```

### Historical Sword/Axe/Shield V2

This is the historical fixed-layout artifact contract; new authoring uses
separate semantic policies rather than a public preset selector.
`minecraft_sim_duel_31_v2` preserves first 22 observations/six heads, appending
`weapon` (0=diamond sword,1=diamond axe) and `shield` (0=release,1=hold use).
Players start unarmored, sword selected, offhand shield. Existing arenas work;
cached definition records `unarmored_sword_axe_shield`. No durability/inventory/
enchantments are added.

| Index | Feature |
| --- | --- |
| 22,23 | Own/opponent weapon is axe |
| 24,25 | Own/opponent using shield, including raise delay |
| 26 | Own shield disabled by axe |
| 27 | Opponent disabled, inferred from observed axe-disable event/countdown |
| 28 | Own disable cooldown / 100, clamped to 1 |
| 29 | Own attack charge, clamped 0..1 |
| 30 | Own raise progress / 5, clamped to 1; zero when not using |

Shapes: observations `[worlds,2,31]`, actions `[worlds,2,8]`. Never expose exact
opponent cooldown/charge/raise progress. Lowered is not disabled. Disable lasts
100 ticks; first post-hit observation is 99 after normal decrement. Same weapon
preserves charge, switching resets. Attack/use are independent: no auto-lowering
or bypass. Both heads execute in shared physics.

V1/V2 meanings remain unchanged for old artifact readers; they are not interchangeable.
Older libraries must fail with a rebuild message, not accept incorrect strides.
V2 supports periodic replays/live duels: store semantic controls, not head indices.
`/info` advertises descriptors/fingerprint for v1/v2/custom layouts.

## Checkpoints

Timestamped `simulator/training/runs/` directories contain `config.json`,
`metrics.jsonl`, rolling `latest.pt`. `--output` overrides. Save every ten updates
and normal completion; `--save-every` changes cadence. Nonempty output requires
`--resume`. Wrapper: `./scripts/train.ps1 -Resume latest -Updates 100`.

Resume restores policy, optimizer, counters and PyTorch RNG, but starts fresh
episodes, not an exact simulator snapshot. `--updates` means additional updates.
Match the resolved experiment, world count, rollout length and smoke episode-limit
override; device may change. Without `--plan`, recover the embedded experiment
even if source moved/changed. Explicit incompatible overrides fail.
Reject legacy eight-movement-head checkpoints; existing backend callers
still default to eight movement categories and otherwise remain unchanged.

### Retained Policy Snapshots

Plans and stages optionally declare `snapshots`, a list of named save rules.
Omission (or an empty list) writes no retained snapshots; normal rolling
`latest.pt` saves and frozen-opponent resume state are unaffected. For example,
these fields belong at the plan root:

```json
{
  "snapshots": [{"name":"curriculum-final","on_completion":true}]
}
```

Inside an individual stage, use:

```json
{
  "snapshots": [
    {"name":"combat-100","at_updates":100},
    {"name":"combat-final","on_completion":true}
  ]
}
```

Each rule requires `name` and exactly one trigger: positive integer `at_updates`
or literal `on_completion: true`. Updates are stage-local inside a stage and
global at the plan root. Completion means reaching the stage's advancement rule,
or completing the entire curriculum at the root, not exhausting CLI `--updates`.
A stage that advances before an update trigger does not produce that save.
Names must be unique across the whole plan, begin with an ASCII letter/digit,
and otherwise contain only letters, digits, underscores or hyphens.

Triggered policies are atomically saved as `snapshots/<name>.pt` in the run
directory. They use the existing standalone PPO policy envelope and retain
resolved layout, actual scenario, capture-stage controls, global update and
stage-local update provenance. Capture happens after optimization and before
changing stages, including a rule that fires on the stage's final update.
Metrics list paths under `snapshots` only on updates that write them.
These are policy-only saves, not optimizer/training-resume checkpoints: use
`--initialize` to start a new run from one, or `type: checkpoint` plus its path
to reuse it as a frozen opponent. They are not automatically added to mixtures.
Use `latest.pt` for resume; its embedded plan restores pending save rules without
requiring the authored JSON. Resuming from an older checkpoint can replace a
same-named save when its trigger is reached again.

### Fresh bduel5 Opponents

The [bootstrap plan](../setups/curricula/colten/bduel5-bootstrap.json) has no
checkpoint opponents. Its building stage saves three unrestricted-control
policies at stage updates 20, 40 and 60. Before that, a guided gap-5 stage holds
the block slot and use action while the policy learns movement and aim. The
guided environment starts both players looking downward and limits placements
to the gap at bridge height. Its unassisted evaluation releases those controls
and restores the original spawn and building rules; the following gap-5 stage
also requires unrestricted success from both seats. For example, on a CUDA node
with a current training library, run from the project root:

```sh
.venv-rosie/bin/python -B -m simulator.training.train \
  --plan simulator/setups/curricula/colten/bduel5-bootstrap.json \
  --device cuda --rollout-backend cuda-resident --start-stage building-generated \
  --envs 256 --rollout-steps 16 --updates 60 --threads 4 --replay-every 0 \
  --library /path/to/minecraft_sim_training.so \
  --output simulator/training/runs/bduel5-fresh-bootstrap-gap-guided
```

The [fresh curriculum](../setups/curricula/colten/bduel5-fresh.json) resolves
all three snapshots from that output and adds the same guided gap-5 stage to
bduel5's stage mixtures and evaluation panels. Generate the snapshots before validating or submitting it;
the compiler hashes every checkpoint during plan resolution. Do not reuse a
nonempty output directory. Skipping to the building stage trains from random
initial weights; use the earlier bootstrap stages when desired. These snapshots
do not establish opponent strength or comparability with the historical panels.
The portable descriptor requires fresh compatible checkpoints. T4 functional
checks have passed; H100 tracing and matched performance validation remain open.

## Training Dashboard

Launcher `./scripts/serve-dashboard.ps1`; direct
`python -B -m simulator.training.dashboard`. Loopback-only default
`http://127.0.0.1:8767`, Python 3.10+ only, no torch/native imports/legacy backend.
Bundled Chart.js 4.5.1/MIT supports offline use.

- The header theme button switches light and dark mode. The browser's system
  preference is used initially; a manual choice persists in localStorage for
  this origin, without changing training artifacts.
- The Run library searches names, notes, group, tags, environment/policy/model,
  seed, width, learning rate and latest recorded rollout stage. It groups runs
  into expandable, consistently colored sections. Each entry can be moved by
  choosing an existing group or typing a new one; blank means ungrouped. Group
  edits preserve other shared fields and use the same revision conflict checks.
  Search does not change the selected run. Sort by last activity (default) or display name; dates are
  file modification times, not inferred start times. Configuration summaries
  are cached by modification time/size; the latest-stage summary reads at most
  the last 256 KiB of metrics and may be unavailable for an oversized or invalid
  final record. Polling preserves selection, search, group state and unsaved edits.
- Configuration edits save name, notes, one group and tags to the separate
  `.dashboard-run.json` inside the run, without modifying training files. Its
  versioned record carries a revision; writes use an exclusive
  `.dashboard-run.lock`, a same-directory temporary file and atomic replacement.
  Stale edits and simultaneous writers report conflicts rather than overwrite.
  If a dashboard crashes while writing, check that no writer is active before
  manually removing a leftover lock. The shared filesystem must support atomic
  exclusive creation and replacement across the dashboard hosts.
  Permission and malformed-file errors are shown, not replaced with defaults.
  The label write endpoint accepts only same-origin localhost requests and uses
  the dashboard process's filesystem permissions.
- The library previews and optionally imports older browser-local names and
  notes keyed by full run path, only when no shared record exists; it leaves the
  local data intact. Browser storage is isolated by origin, including port, so
  reconnect to the original address to see labels saved there. Training may
  start before/after the server, with no trainer flags.
- `--runs-dir` selects a parent; repeat `--run` for individual extra directories.
  Use `--port` if occupied; Ctrl+C stops server.
- The overview leads with experiment identity and a centered curriculum-stage
  browser, then seed/compute/policy/PPO settings, headline metrics and timing.
  Its model summary shows the recorded model identity, resolved options, actual
  parameter count, trainer and effective rollout backend. New research runs save
  these values in `config.json`; missing historical values remain unrecorded.
  Arrows or stage buttons browse conditions without changing training/global charts;
  left/right and Home/End keys also navigate. Current and selected stages are
  separate. Browsing survives refresh; changing runs resets to the current stage.
  Stage details group advancement/progress, environment, opponents and controls.
  Reward rows show the selected stage's configured signed weights, not observed
  returns. Active terms lead; explicit zeros are collapsed separately and absent
  maps stay unknown. Use resolved stage weights, then explicit task overrides,
  then recorded per-arena maps; never borrow deployment/global defaults.
  Reward swatches match the charts; signed magnitude bars normalize within each
  map. Opponent bars show mixture probabilities, not measured episode shares.
  Simple recorded budgets get a progress bar; composed/unknown budgets do not.
  Saved experiments, not current authoring files, describe a run. Boundaries
  select the next stage but retain the just-finished rollout's progress only
  under its own stage. Runs without stages retain the historical summary.
- Selected milestones graph each advancement condition, including nested ANY/ALL,
  over that stage's complete recorded history with a dashed threshold line.
  Each condition has its own scale; evaluation `reward_mean` is episode return,
  not training's per-step mean, and win rates use percentages. Missing samples
  remain pending, not zero. Stage-local updates label the horizontal axis;
  historical rows missing stage counters use explicitly labeled PPO updates.
  Snapshot updates deduplicate carried evaluation results and exclude other
  stages. Historical results without snapshot metadata use saved suite cadence,
  or consecutive-result changes when cadence is unavailable (identical later
  measurements cannot then be distinguished). Budget metrics use recorded
  stage progress. These raw charts are independent of global window/EMA controls;
  browsing/refresh preserves selection, reuses live charts and releases old ones.
- The left sidebar switches the main content between Overview (including
  curriculum/evaluations), Results (including recent updates), Replays and
  Configuration. The run picker stays above the workspace. Hash links and
  browser back/forward select the matching view; switching views resizes charts
  and stops hidden replay playback without losing chart/window/stage selections.
  Narrow screens use a compact four-item navigation row. Charts group outcomes,
  optimization and runtime. Stage details/timeline and full configuration start collapsed;
  held-out evaluation results remain visible. The run path, loadouts, resolved
  reward weights and experiment JSON live in the configuration section.
- Resolved experiments show stage budgets, environment/arena identity, opponent
  mixtures, fixed controls and held-out evaluations. Boundary rows distinguish
  the just-finished stage from the upcoming stage; completion is explicit.
  The timeline and resolved JSON are read-only, not a configuration editor.
- Charts: mean reward/player step, total/update, stacked reward types, separate
  policy loss, value/total losses, entropy, player-transition throughput,
  terminated/timeouts and collection/optimization/evaluation/replay duration. Each chart has a
  value/derivative mode. Derivatives are differences of EMA-smoothed values
  divided by update-number differences, computed before windowing; missing
  values break the series. Reward derivatives retain signed stacking.
  Multi-series legends retain normal left-click toggles. Right-clicking an entry
  hides every other series; right-clicking that sole visible entry shows all.
  Right-clicking a different entry switches the solo. This also covers stacked
  rewards and milestone value/threshold legends; context menus outside legend
  hitboxes and single-series charts are unchanged. Visibility survives refresh.
  Isolated line samples remain visible as points, including across missing data
  and stage boundaries; a single x value gets a padded axis range.
  Window/EMA/pause controls are local. Counts use all updates, not chart window.
  Connected means readable, not training.
- Time estimates use the last 20 timed updates' mean `iteration_seconds`, falling
  back to collection + optimization for historical rows, multiplied by remaining
  updates, independent of chart window/EMA. Evaluation and replay time are included
  for new rows. Recorded training time sums these durations for the current session,
  not wall time/checkpoint overhead. New `config.json` records `training.start_update`
  and `training.target_update`; these do not change checkpoint metadata.
  Legacy fresh runs use `options.updates`; legacy resumed runs with unknown
  session boundaries leave remaining time and session duration unavailable.
- Read only `config.json` and newline-complete `metrics.jsonl`; never load, alter,
  save or serve checkpoints. Wait for partial final lines, warn on malformed
  records, replace superseded logged updates after older-checkpoint resume.
- Old runs estimate total from mean*sample count when consecutive counters
  permit. Updated trainer logs exact totals/types: damage dealt/taken, wins,
  deaths, timeouts, no-damage, shields, good aim, proximity, pitch control,
  aim hold, extreme pitch. Sweep/crit scale damage, not independent events.
- Missing historical type data stays blank, not zero. Otherwise-compatible old
  libraries log total reward with a missing-breakdown notice. To enable future
  breakdowns, rebuild `minecraft_sim_training`, then restart/resume updated
  trainer. Stop training before rebuilding a loaded Windows DLL. Use the actual
  CUDA build directory for CUDA runs.
- Counters exclude replay evaluation and include per-update contributions from
  episodes crossing update boundaries. Training rewards are not a win rate;
  separately logged held-out suites report episode returns and wins/episodes.
- Opponent-pool `reward_types` contains only learner contributions, selected
  before episode resets/side changes through `mcsim_step_reward_totals`. Their
  sum matches learner `reward_total` within floating-point rounding. Older
  libraries emit an explicit rebuild notice rather than fabricated breakdowns.
  Rebuild native code and restart/resume the trainer to enable this logging;
  historical rows without per-type data cannot be reconstructed from totals.
- Tests: `python -B -m unittest simulator.training.test_dashboard -v`, also in
  `scripts/check.ps1`. Chart math, run ordering and timing checks use Node.js
  when installed; HTTP/store checks need only Python's standard library.

## Periodic Minecraft Replays

`--replay-every N` counts completed training duels in any world, including
timeouts, not updates/ticks. At each threshold the current policy plays a complete
separate sample on selected CPU/CUDA. Stochastic like training, excluded from PPO
experience, preserving training RNG. No export before N completions; multiple
crossings in one batch step each export.

```powershell
.\scripts\train.ps1 -Plan simulator/setups/curricula/shield-axe-curriculum.json `
  -ReplayEvery 100 -ReplayToMinecraft
```

Choose game folder via explicit directory, environment variable or unambiguous
detection ([selection rules](../../scripts/AGENTS.md#minecraft-folder)). Other
destinations: wrapper `-ReplayDirectory`, direct `--replay-dir`; fallback run's
`replays`. Omit interval/set zero to disable. Sample export uses isolated worlds
and RNG so it cannot perturb subsequent training. Larger N limits added
wall time/disk cost with many worlds.

Unique envelope-3 JSONL includes arena/frame zero, every transition through
death/exit/timeout, resolved equipment and semantic controls independent of head
order. Header records completed-round threshold and already-completed updates.
Publish complete files only, never intentionally overwrite. Limits: 100000
transitions, 64 MiB. Round counters persist in checkpoints; old ones start at zero.

The loopback dashboard's **Request replay** button is available for runs started
with dashboard replay-request support. It asks the trainer to export one sample
after the next completed training duel, regardless of the periodic replay
interval. The sample uses the current policy and selected scenario; it is not a
frame-by-frame recording of the just-finished PPO experience. The button polls
request status and loads the resulting replay when ready. Older trainers cannot
fulfill requests; start a new run with the updated trainer. Requests are stored
atomically in the run directory and survive a trainer restart until fulfilled.

Viewer: `/simreplay load` (newest), then `/simreplay restart`. Both input/absolute
modes work; quoted absolute paths load files elsewhere.

## Live Minecraft Inference

V1/v2/custom checkpoint contracts supply dimensions/loadouts and frozen-food/no-
regeneration conditions in arena/world modes. Install updated
[mod](../../cambiummod/AGENTS.md#live-policy-duels) and serve a trusted standalone
checkpoint on the same machine:

```powershell
.\scripts\serve-policy.ps1 -List
.\scripts\serve-policy.ps1
```

Weights load once into evaluation-only policy. Default CPU works for CPU/GPU-
trained weights without native library. Optional CUDA needs supported PyTorch.
Default sampling stochastic; `-Deterministic` per-head argmax, `-Seed` sampling.
Loopback-only port 8766; `-Port` overrides. Direct Python flags use lowercase
`--device`, `--deterministic`, `--seed`, `--port`. Restart for newer checkpoints;
legacy formats fail explicitly.

In private singleplayer `/simduel arena` reconstructs embedded arena. Or mark
`pos1`/`pos2` at feet positions/look (absolute coordinates allowed), then `world`
uses existing terrain. Minecraft computes observations/applies actions; no native
stepping/PPO. Mod owns pause/resume/reset/status/stop and round resets. This is a
bounded server-player adapter, not arbitrary-terrain transfer/network-client parity.

### Independent Local Duels

`python -m simulator.training.serve --duel <file.json>` serves two independent
fighters using the existing protocol-1 `/info` and `/act` routes. The JSON format
is `minecraft_sim_duel`, version 1, with `policy` (resolved semantic descriptor),
`environment` (concrete v1 scene), and exactly two `fighters`. A trusted optional
`reference` checkpoint can supply the policy/environment instead. Unknown keys,
incompatible checkpoint layouts, unsupported controllers and invalid scripted
options fail before the service starts.

Each fighter is `{"type":"checkpoint","path":"...","name":"..."}` or
`{"type":"scripted","controller":"...","options":{},"name":"..."}`.
Built-in scripts are `stationary_target`, `basic_melee`, `stationary_melee`,
`tactical_melee` and `random_walk`; options follow each controller's definition
above. Checkpoint paths are relative to the duel file unless absolute. Each
controller sees only its own observation row; scripted state resets when the
request session changes. Controllers keep independent fixed controls/RNG, and
`/info.fighters` carries readable provenance. Live configs do not run self-play
pools, curricula or arbitrary Python factories.
Legacy positional-checkpoint serving remains unchanged; choose it or `--duel`,
not both. Optional `max_ticks` overrides round length (integer 1..1,000,000);
it does not modify the cached environment or a checkpoint.

Rosie `sync` additionally caches safe `snapshots/*.pt` artifacts and writes game
`sim-rosie-cache/library.json`. It indexes checkpoint scenes and resolved stage
arena templates, preserving aliases by ID and entries from other runs. The mod's
[native panel](../../cambiummod/AGENTS.md#native-panel-and-local-library) writes
the local duel config. Rosie action `local --duel <file> --offline` starts CPU
inference on a free loopback port without constructing a Rosie client, reading
SSH configuration or requiring a native library. This still needs the local
training Python dependencies; GPU-trained checkpoint tensors load on CPU.
Sync defaults to `--scope policy` (latest/named policies and config); `latest`
adds the newest replay, `all` adds all replays/metrics. `--workers 1..4` defaults
to three concurrent transfers. Serialized progress events report aggregate
bytes/files/cache hits and active filenames, followed by library indexing.
Local run/per-version display aliases survive resync.

Local-service startup emits import/loading stages and total elapsed time. It can
optionally expose authenticated POST `/reload` for the same configured duel file;
no caller-supplied path is accepted. New controllers validate before an atomic
service swap; failed reload leaves the old service usable. The mod reuses this
process when replacing local duels, avoiding repeated interpreter/PyTorch startup,
but still ends it on Stop/disconnect. Legacy services do not expose reload.

## Verification And Limits

Default `./scripts/check.ps1 -Build` runs native and Python checks. Add `-Mod`
for the mod build/checks. The root CI workflow also runs the Java/Python bridge;
CUDA and live-world behavior are not covered by hosted CPU CI.

```powershell
.\.venv\Scripts\python.exe -B -m unittest simulator.training.test_training -v
```

GPU: build both backends (a CUDA library also supports CPU), then:

```powershell
$env:MCSIM_TEST_CUDA = '1'
.\.venv\Scripts\python.exe -B -m unittest simulator.training.test_training -v
Remove-Item Env:MCSIM_TEST_CUDA
```

CPU tests: isolation/selective reset, invalid controls, cached maps, terminal/
timeout rewards, exits, GAE, actual parameter updates/resume. Replay: complete
episodes, thresholds/cadence, unchanged experience/RNG. Inference: contracts,
finite observations, action ranges, fingerprints, loopback HTTP. Custom: head
order/count, three slots, armor, portable resume/equipped replay. CUDA opt-in
compares observations/rewards/resets; run on every target GPU.

Real Java/Python/native integration: set `MCSIM_LIVE_JAVA_CHECK=1` and Java 25
`JAVA_HOME` before Python suite. Gradle `check` also tests Java action/observation
ordering/stale response rejection. Live in-game behavior is not automated. A CPU
pass does not exercise CUDA; successful training does not prove combat fidelity.
Real-game conformance captures remain required.

## Extension Recipes

Use the [contribution playbook](../../CONTRIBUTING.md) for the cross-component
file/symbol lookup, source-derived mechanics, controller additions and state
lifecycle. The recipes below remain the local contract reference.

Start with configuration: existing feature names, head choices/order, terrain,
loadouts and weights need experiment JSON, not another preset or mod code.
Keep architecture and supported-slice decisions in the
[contract specification](../../docs/simulation_contract.md#catalogue-and-fixtures).

### New Observation

1. Define what is observable, its sampling phase, normalization and bounds.
  Avoid privileged opponent state; inspect the controlling Minecraft source.
2. Append its name to the shared catalogue and regenerate tables. Existing
  native feature indices and legacy preset prefixes must not change order.
3. Implement native encoding in `apps/observation.hpp` (base math) or the
  equipment catalogue assembly in `apps/training.cpp`; implement live state
  extraction in `LivePolicy` and pure math in `ObservationEncoder`.
4. Extend shared fixtures with independently calculated expected values and
  edge cases. Shared base math has native/Java consumers; descriptor projection
  and rejection cases also run in Python. Add native/live equipment-specific
  tests when needed; a new name alone is not an implementation.
5. Run Policy and Mod scopes, then rebuild/install the mod for live checks.
  A changed input layout needs a new policy/run unless explicitly migrated.

### New Action Or Equipment

1. If it is an existing primitive/slot, change JSON only. For a new primitive,
  define held versus one-shot behavior, neutral choice and application phase.
2. Update catalogue/value kind, regenerate, then implement `PolicyLayout::decode`
  and `SimulationContract.decode`; implement actual mechanics in native core
  and the real Minecraft adapter, never in the network or observation encoder.
3. Keep replay controls semantic. Extend serialization/readers together if
  replay needs a new control; do not record categorical head indices.
4. Test reordered heads, invalid choices, loadout bounds, CPU/CUDA and live
  application/reset. `ActorCritic` derives configured head sizes, so existing
  primitives do not need a fixed network rewrite.

### Reward Changes

1. Task rewards belong in environment authoring files; omitted terms are zero.
  `reward_weights.json` is historical low-level fixture configuration only.
  Define event versus per-episode-budget units and terminal/reset behavior.
2. Keep native evaluation/totals, Python ordering/counts and dashboard labels
  synchronized. Update the native buffer descriptor when counts change.
3. Test one event and episode budget, zero weights, partial health/absorption,
  terminal/timeout and selective reset as applicable.
4. Bump `REWARD_SEMANTICS` for changed meaning, not a weight-only override.
  Reject incompatible training resumes; do not break inference-only weights
  by rewriting legacy preset identities.

### Compatibility Checklist

- Preserve v1/v2 schema dictionaries and meanings; descriptor order/scales and
  choices are checkpoint inputs, not incidental formatting.
- Classify the change: experiment config, additive primitive, semantic change,
  raw C ABI/buffer change, replay envelope or HTTP protocol change. Change the
  relevant identity/version and rejection tests rather than silently defaulting.
- Keep native/Java decoders, reset phase and replay controls aligned. Update
  capabilities/rules and reject unsupported conditions before spawning/stepping.
- Native `mcsim_build_info` and `mcsim_batch_info` are startup diagnostics and
  buffer guards. Rebuild stale binaries. `native_build` in checkpoint metadata
  is provenance, excluded from resume compatibility; never require an old path.
- Inference `/info` exposes current `catalogue_hash` and optional `training_build`
  without loading a native library. Older checkpoints may lack provenance.

### Validation Matrix

Commands are from repository root, with an existing configured native build.

| Changed Slice | Focused Command | Additional Gate |
| --- | --- | --- |
| Native physics | `./scripts/check.ps1 -Scope Native -Build` | CUDA parity and source-derived/game captures |
| Python adapter/PPO/checkpoint | `./scripts/check.ps1 -Scope Training -Build` | GPU path if touched |
| Catalogue/observations/actions | `./scripts/check.ps1 -Scope Policy -Build -Mod` | HTTP bridge, then live play for adapter changes |
| Rewards | `./scripts/check.ps1 -Scope Rewards -Build` | Resume semantics; CUDA when relevant |
| Dashboard only | `./scripts/check.ps1 -Scope Dashboard` | Browser check for UI behavior |
| Mod only | `./scripts/check.ps1 -Scope Mod` | In-game replay/live checks |
| Cross-project/full PR | `./scripts/check.ps1 -Build -Mod` | Explicit bridge and target GPU gates |

For the HTTP bridge, set `MCSIM_LIVE_JAVA_CHECK=1` and JDK 25 `JAVA_HOME`, then
run `python -B -m unittest simulator.training.test_training.InferenceChecks.test_java_bridge -v`.
Use the selected venv interpreter on Windows. For CUDA, rebuild its native tree,
run `scripts/run-gpu.ps1` on that tree and set `MCSIM_TEST_CUDA=1` for Python
parity. Restore environment variables afterward. These are separate evidence
layers; shared fixtures do not validate Minecraft raycasts, equipment sampling,
world behavior or complete live parity.