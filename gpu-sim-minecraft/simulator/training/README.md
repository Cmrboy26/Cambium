# Batched Simulator PPO

Train a learner against scripted/checkpoint opponents using staged experiments.
No Minecraft, RCON or legacy backend server is needed for training.

## Setup

Requires Python 3.10+ and the [native simulator](../README.md). From
`gpu-sim-minecraft` on Windows, the quickest setup is:

```powershell
.\scripts\setup.ps1
```

For Linux or manual Python/library setup, see [AGENTS.md](AGENTS.md#setup).
CUDA needs a CUDA-built simulator and CUDA-enabled PyTorch; see
[CUDA setup](AGENTS.md#cuda-mode). Recreate `.venv` and builds on each machine.

### Linux CPU Smoke Test

After the [Linux native build](../README.md#linux-build), from `gpu-sim-minecraft`:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r simulator/training/requirements.txt
.venv/bin/python -B -m simulator.training.train --device cpu --envs 2 --updates 1 --rollout-steps 16
```

Add `--plan simulator/setups/curricula/<owner>/<plan>.json` to run your setup.

## Train

```powershell
.\scripts\train.ps1
.\scripts\train.ps1 -Device cuda -Environments 8192
.\scripts\train.ps1 -Plan simulator/setups/curricula/shield-axe-curriculum.json -Updates 1500
```

Default training uses CPU, 16 worlds and a 100-update invocation cap.
Configuration lives in [setups](../setups/): reusable [arenas](../setups/arenas/),
[environments](../setups/environments/), [policies](../setups/policies/) and
[curricula](../setups/curricula/); the trainer compiles them
into one resolved experiment. See the [experiment contract](../../docs/simulation_contract.md) and the
[training-plan reference](AGENTS.md#research-training-plans) for custom bots,
checkpoint pools, sampling frequencies and advancement rules.

Bridge evaluations expose `min_seat_win_rate`, the lower win rate across the two
learner seats. It can be used as an evaluation advancement metric, requires at
least two evaluation episodes, and counts a seat with no episodes as zero.
The [shield/axe curriculum](../setups/curricula/shield-axe-curriculum.json) trains aiming,
attack timing, pursuit and equipment combat for 150/250/350/750 updates.
Set `-Updates 1500` to allow the entire four-stage schedule to run.

Registered agents and trainers can use the host or compatible CUDA-resident
collector. See [creating an agent](agents/README.md) and [trainer runtime](TRAINER_ADAPTER_WIRING.md)
for trust flags, checkpoint formats, examples and current limitations.

For direct combat with guaranteed sword/axe/shield, use
[axe-shield-fighting.json](../setups/curricula/axe-shield-fighting.json) (`-Updates 1500`).

### CUDA Resident Rollouts

The Python trainer defaults to host-staged collection. For a compatible plan,
add `--device cuda --rollout-backend cuda-resident`; use `--rollout-backend auto`
to record a host fallback when the plan is unsupported. The resident path supports
one arena per stage and fixed/world-sampled spawns and loadouts. Structured Bridge
also supports fixed-lane runners, fresh checkpoints and frozen self-play with the
portable version-3 observation descriptor. See the
[resident interface and limits](AGENTS.md#training-architecture).

## Checkpoints

Runs under `simulator/training/runs` contain configuration, metrics, and the
rolling `latest.pt`. Full checkpoints are also retained in `checkpoints/` beside
`replays/`, every ten optimizer updates and on normal completion.

```powershell
.\scripts\train.ps1 -Resume latest -Updates 100
```

This adds up to 100 updates and starts fresh episodes; a completed curriculum
stops early. Research resumes restore the embedded plan, world assignments and
stage progress. `latest` means newest-modified, not strongest. Use `-Initialize`
with a new `-Plan` to transfer compatible weights without resuming the old task.
Resume must use the checkpoint's rollout backend; a backend change starts a new
experiment via initialization.

## Training Dashboard

In another terminal:

```powershell
.\scripts\serve-dashboard.ps1
```

Open **http://127.0.0.1:8767** for benchmarks, training outcomes and stage details.
Metric, opponent and axis selectors match the [PNG metric catalog](AGENTS.md#performance-metrics).
It needs only Python, not PyTorch or a native library; Ctrl+C stops it; use `-Port` if occupied.
New episode metrics need restarted/resumed training. Missing historical metrics stay blank.

In Results, the Opponents view compares completed training episodes across the selected
window or curriculum stage. The table weights rates, return and length by episode count;
the charts show per-rollout values and follow the axis and smoothing controls. Updates
without complete per-opponent data are flagged rather than estimated from overlapping
recent-history summaries. Length is in environment steps; Bridge uses one tick per step.
Training opponents, including changing self-play checkpoints, are not held-out benchmarks.

For a concise text or JSON summary of a saved or live run:

```powershell
python -B -m simulator.training.analyze_metrics
python -B -m simulator.training.analyze_metrics "simulator/training/runs/<run-id>" --windows 10 50
python -B -m simulator.training.analyze_metrics "simulator/training/runs/<run-id>" --json
```

The summary includes recent PPO trends, duel endings, timeouts and normalized
reward contributions. Shared self-play reward is not a win rate; use a fixed
opponent evaluation to compare policy strength.

## Evaluate In Minecraft

```powershell
.\scripts\train.ps1 -ReplayEvery 100 -ReplayToMinecraft
.\scripts\serve-policy.ps1
```

Replay intervals count completed duels, not updates; each export is a separate
policy sample. Without a destination, samples stay in the run's `replays` folder.
Follow the [mod guide](../../cambiummod/README.md) for installation, game-folder
selection, playback and live duels. Inference defaults to loopback port 8766.
The mod consumes resolved checkpoint conditions, not authoring files. Live duels
use the same served learner for both actors and fixed checkpoint equipment;
curriculum schedules and opponent pools run only in the trainer.

## Development

[AGENTS.md](AGENTS.md) holds observation/action schemas, reward semantics,
checkpoint compatibility, dashboard internals, replay contracts and test commands.
The default CUDA path stages observations/rewards through the host; physics
benchmarks are not full training throughput, and training success does not prove
game parity.