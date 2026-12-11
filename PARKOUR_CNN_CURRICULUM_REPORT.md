# Parkour Dual-Scale 3D CNN & Curriculum Learning Report

## 1. Executive Summary

The `parkour` branch combines a **Dual-Scale 3D Convolutional Neural Network (`DualScaleActorCritic` / `dual_scale_3d`)** with a **three-stage gated curriculum (`Parkour_Curriculum_CNN`)** inside the native C++/CUDA `gpu-sim-minecraft` simulator, trained with multi-discrete **Proximal Policy Optimization (PPO)** and showcased live in the standalone **Training & 3D Replay Dashboard** (`simulator/training/dashboard.py`).

Key files:
- Model implementation: [`gpu-sim-minecraft/backend/fast_rl_model.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/backend/fast_rl_model.py) (`DualScaleActorCritic`)
- Model registry & factory: [`gpu-sim-minecraft/simulator/training/models.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/models.py) (`dual_scale_3d`)
- Curriculum plan: [`gpu-sim-minecraft/simulator/setups/curricula/parkour/parkour-curriculum.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/curricula/parkour/parkour-curriculum.json)
- Stage arenas & environments:
  - [`parkour-stage1.json` (arena)](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/arenas/parkour/parkour-stage1.json) & [`parkour-stage1.json` (env)](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/environments/parkour/parkour-stage1.json)
  - [`parkour-stage2.json` (arena)](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/arenas/parkour/parkour-stage2.json) & [`parkour-stage2.json` (env)](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/environments/parkour/parkour-stage2.json)
  - [`parkour-stage3.json` (arena)](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/arenas/parkour/parkour-stage3.json) & [`parkour-stage3.json` (env)](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/environments/parkour/parkour-stage3.json)
- Native voxel & match observation encoder: [`gpu-sim-minecraft/simulator/include/minecraft_sim/bridge_observation.hpp`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/include/minecraft_sim/bridge_observation.hpp)
- Training loop & stage advancement: [`gpu-sim-minecraft/simulator/training/research.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/research.py), [`plans.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/plans.py), [`ppo.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/ppo.py)
- Specification & standalone prototypes: [`DUAL_SCALE_CNN_SPEC.md`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/DUAL_SCALE_CNN_SPEC.md), [`train_deep_learning_parkour.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/train_deep_learning_parkour.py), [`train_randomized_curriculum.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/train_randomized_curriculum.py)

---

## 2. How the Dual-Scale 3D CNN Works

### 2.1 Why a 3D CNN Instead of Raycasts or Dense MLPs
As documented in [`DUAL_SCALE_CNN_SPEC.md`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/DUAL_SCALE_CNN_SPEC.md), parkour requires perceiving exact block boundaries, 1–3 block gaps, and ±1 vertical elevation steps:
1. **1D raycasts miss block edges and drops below foot level** — a ray along eye height cannot evaluate landing pad footprints beneath the agent.
2. **Dense MLPs lack spatial translation equivariance** — flattening raw coordinates forces an MLP to re-learn what a gap edge looks like at every coordinate instead of sharing convolutional filters across space.

### 2.2 Structured Multi-Modal Input (`bridge_observation` v3)
At every simulation tick, the trainer supplies a dictionary of three tensors (`validate_bridge_observation_descriptor` v3):

| Tensor | Shape & Dtype | Source | Contents |
|---|---|---|---|
| `voxels` | `(B, 5, 9, 9)` `uint8` | `bridgeLocalVoxels` in [`bridge_observation.hpp`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/include/minecraft_sim/bridge_observation.hpp#L71-L129) | Ego-centric local block volume around the player's floored feet `(floor(x), floor(y), floor(z))`, rotated to the nearest 90° quarter-turn of `yaw`. Axes are `(up ∈ [-2,+2], right ∈ [-4,+4], forward ∈ [-4,+4])`. |
| `scalar` | `(B, 32)` `float32` | [`building-items.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/policies/bridge/building-items.json) | Self health, yaw/pitch fractions, velocity `(vx, vy, vz)`, `on_ground`, weapon/bow state, 8 horizontal world rays (`arena.ray_world_0..315`), relative position/velocity, and target metrics. |
| `match` | `(B, 17)` `float32` | `bridgeMatchFeaturesV2` & [`objectives.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/objectives.py) | Scores, ticks remaining, cage ticks, block/apple/arrow counts, item cooldowns, `objective_yaw_error / 180°`, `objective_pitch_error / 90°`, and `min(objective_distance / 50, 1)`. |

Each voxel in `voxels` takes one of 5 categorical IDs:
- `0`: Air / empty
- `1`: Base solid block (e.g., `minecraft:stone` platforms)
- `2`: Own placed block
- `3`: Opponent placed block
- `4`: Out-of-bounds

### 2.3 Dual-Scale Voxel Encoding & Air-Channel Dropping
Inside `DualScaleActorCritic.forward` ([`fast_rl_model.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/backend/fast_rl_model.py)):
1. **One-Hot Encoding & Implicit Air**:
   `voxels` is one-hot encoded into 5 channels `(B, 5, 5, 9, 9)` and channel `0` (Air) is dropped (`fine = one_hot[:, 1:, ...]`), producing `(B, 4, 5, 9, 9)`. Air is represented implicitly whenever all 4 active channels are zero.
2. **Fine Scale (`fine`)**:
   Preserves exact `1×1×1` block resolution across `(5, 9, 9)` so the agent sees exact takeoff edges and 1–3 block gaps.
3. **Coarse Scale (`coarse`)**:
   Applies horizontal `3×3` max-pooling with vertical stride `1`:
   ```python
   coarse_pooled = F.max_pool3d(fine, kernel_size=(1, 3, 3), stride=(1, 3, 3))  # (B, 4, 5, 3, 3)
   coarse = coarse_pooled.repeat_interleave(3, dim=-2).repeat_interleave(3, dim=-1)  # (B, 4, 5, 9, 9)
   ```
   Each voxel position thus receives both **exact local occupancy (`fine`)** and **regional `3×3` neighborhood occupancy (`coarse`)** while keeping all 5 vertical `Y` slices strictly separated.
4. **Channel Stacking**:
   `spatial = torch.cat((fine, coarse), dim=1)` -> **`(B, 8, 5, 9, 9)`**.

*(Note: The standalone Python-only prototype scripts [`train_deep_learning_parkour.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/train_deep_learning_parkour.py) and [`train_randomized_curriculum.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/train_randomized_curriculum.py) implement the larger `11×7×11` Grid A + `33×21×33` priority-pooled Grid B variant specified in `DUAL_SCALE_CNN_SPEC.md`, whereas `DualScaleActorCritic` adapts that exact dual-scale principle to the native simulator's `(5, 9, 9)` `bridge_observation` v3 contract.)*

### 2.4 Layer-by-Layer Architecture & Vertical Preservation

```text
Inputs: voxels (B, 5, 9, 9) uint8 | scalar (B, 32) float32 | match (B, 17) float32
  │
  ├─► One-Hot (drop Air) ─► fine (B, 4, 5, 9, 9) ──┐
  │                       └─► MaxPool(1,3,3) + up ─┼─► concat ─► (B, 8, 5, 9, 9)
  │                                                │
  ▼                                                ▼
[Conv3d(8 -> 16, k=3, p=1) + ReLU]          ==> (B, 16, 5, 9, 9)
  │
  ▼
[MaxPool3d(kernel=(1, 2, 2), stride=(1, 2, 2))]  ==> (B, 16, 5, 4, 4)  <-- Y=5 PRESERVED!
  │
  ▼
[Conv3d(16 -> 32, k=3, p=1) + ReLU]         ==> (B, 32, 5, 4, 4)
  │
  ▼
[Conv3d(32 -> 16, k=3, p=1) + ReLU]         ==> (B, 16, 5, 4, 4)
  │
  ▼
[Flatten (16 * 5 * 4 * 4 = 1280) -> Linear(1280, 128) + ReLU] ==> Spatial Emb (B, 128)
  │
  ├─── [cat(scalar, match): (B, 49) -> Linear(49, 32) + ReLU] ==> Aux Emb (B, 32)
  │
  ▼
[Concat (B, 160) -> Linear(160, hidden_dim=128) + Tanh] ==> Trunk Features (B, 128)
  │
  ├───────────────────────────────┐
  ▼                               ▼
[Multi-Discrete Actor Heads]  [Critic Head]
 movement(9), jump(2),         value_head(1)
 sprint(2), sneak(2),
 attack(2), yaw(9),
 pitch(7), weapon(5),
 use_item(2)
```

Key design choices:
1. **Vertical Preservation (`MaxPool3d((1, 2, 2))`)**: Horizontal axes (`Z, X`) are downsampled `9 -> 4`, while `Y=5` (`ΔY ∈ [-2, +2]`) is never pooled vertically so 1-block ascents/descents remain unambiguous.
2. **3-Layer Receptive Field**: Pre-pool `3×3` + two post-pool `3×3` convolutions (at stride-2 horizontal resolution) yield an effective horizontal receptive field of `3 + 2×2 + 2×2 = 11` blocks, covering the entire `9×9` local grid without excessive edge padding.
3. **Parkour Inductive Priors**:
   - Orthogonal weight initialization (`gain=0.01` on actor heads, `gain=1.0` on value head).
   - `pitch_head` center (`0°`) bias `+2.0` and `yaw_head` center (`0°`) bias `+2.0` to prevent erratic camera spinning at episode start.
   - `movement_head` forward index (`1` in 9-bin `building-items.json`) bias `+1.0` to establish forward momentum.
   - `jump_head` bias left at `[0.0, 0.0]` (unlike PvP models that bias against jumping), enabling natural takeoff exploration.

---

## 3. How Curriculum Learning Works

### 3.1 Plan Resolution & Environment Setup
[`compiler.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/compiler.py) and [`plans.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/plans.py) compile [`parkour-curriculum.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/curricula/parkour/parkour-curriculum.json) into a resolved multi-stage experiment (`seed=42`, `hidden_dim=128`, `lr=0.0003`, `epochs=2`, `minibatch_size=1024`).

All three stages share:
- **Arena Bounds**: `11 × 10 × 40` blocks (`min: [-5, -4, -20]`), with `void_y: -3` and `max_ticks: 1200`, `goals_to_win: 1`.
- **Single-Seat Training (`learner_seat: 1`)**: The learner spawns consistently at `[0.5, 1/2, 16.5]` (`yaw=180°`) facing `-Z` toward the opposite goal `[-2, 1, -19]..[2, 3, -18]` against `stationary_target` at `[0.5, 1, -17.5]`, so training, evaluations, and 3D replays all share one consistent traversal direction.
- **Per-Episode Procedural Courses (`terrain_generation.parkour`)**: Base arenas hold only the spawn (`Z=16..19`) and goal (`Z=-19..-16`) platforms. On every episode reset in C++/CUDA ([`bridge_terrain_generation.hpp`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/include/minecraft_sim/bridge_terrain_generation.hpp)), `generateParkourTerrain` samples a fresh sequence of stepping-stone platforms across `Z=-15..15` using the stage's gap, pad length, elevation (`max_dy`), and lateral (`max_dx`) limits, exporting the generated blocks via `initial_terrain` for the 3D replay viewer.
- **Fixed Action Masking**: `sneak: false`, `weapon: 0`, `use_item: false`, `attack: false` are locked via `fixed_indices` in [`policies.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/policies.py), restricting learned exploration to `movement`, `jump`, `sprint`, `yaw`, and `pitch`.

### 3.2 Stage-by-Stage Progression

| Stage | Arena & Challenge | Task Rewards (`score / opp / win / loss / toward / away`) | Evaluation Suite (every 20 updates, 32 episodes) | Advancement Gate (`advance.all`) | Snapshot |
|---|---|---|---|---|---|
| **1. `stage1-flat-gaps`** | Procedural flat `Y=0` pads (`1–2` block gaps, `1–2` block lengths across `Z=-15..15`) | `25 / -1 / 75 / -5 / 25 / 0` | `flat-crossing` (`seed=1729`) | `updates >= 40` **AND** `win_rate >= 0.5` | `stage1-complete` |
| **2. `stage2-elevation-changes`** | Procedural `1–2` block gaps with random `Y ∈ [0, 2]` (`max_dy=1`) | `30 / -1 / 80 / -5 / 20 / 0` | `elevation-crossing` (`seed=2718`) | `updates >= 80` **AND** `win_rate >= 0.5` | `stage2-complete` |
| **3. `stage3-diagonal-turns`** | Procedural `1–2` block gaps with `Y ∈ [0, 2]` & lateral `X ∈ [-2, +2]` (`max_dx=1`) | `35 / -1 / 90 / -5 / 15 / 0` | `diagonal-crossing` (`seed=3141`) | `updates >= 120` **AND** `win_rate >= 0.5` | `stage3-complete` |

Notice how `toward` reward (`progress.toward / 50.0 * settings.toward` in [`rewards.hpp`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/apps/rewards.hpp#L24-L31)) provides dense distance-to-goal shaping early (strongest in Stage 1 at `25`, gradually tapered to `20` in Stage 2 and `15` in Stage 3 as goal completion rewards scale from `score + win = 100` to `125`).

### 3.3 Stage Advancement, Weight Transfer & PPO Loop
At each PPO update in [`research.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/research.py#L1979-L2224):
1. **Rollout Collection**: `256` parallel worlds step forward (`rollout_steps=128`), recording `scalar`, `match`, `voxels`, actions, log-probabilities, values, rewards, `terminated`, and `truncated`.
2. **GAE & PPO Update ([`ppo.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/ppo.py))**:
   - `compute_gae` (`gamma=0.99`, `gae_lambda=0.95`) computes advantages across rollout steps, masking bootstrap on `terminated` and GAE propagation on `terminated | truncated`.
   - `optimize` normalizes advantages, shuffles minibatches (`minibatch_size=1024`, `epochs=2`), evaluates masked categorical distributions (`policy_actions`), optimizes clipped policy + clipped value loss (`clip_eps=0.2`, `vf_coef=0.5`, `ent_coef=0.01`), and clips gradients at `0.5`.
3. **Periodic Evaluation & Replays**:
   - Every `20` stage updates, `evaluate()` runs `32` held-out deterministic/seeded episodes (`worlds=32, episodes=32`) and updates `evaluations[suite]`.
   - Every `5` updates (`--replay-every-updates 5`), `export_replay()` records a full tick-by-tick trajectory (`replays/research-*.jsonl`) with block layouts, actor positions, yaw/pitch, and match state.
4. **Curriculum Gate Check (`reached(stage["advance"], progress, evaluations)`)**:
   - Stage advancement requires **both** the minimum update budget **and** `win_rate >= 0.5` on the stage's evaluation suite.
   - When satisfied:
     - A stage snapshot (`snapshots/stageN-complete.pt`) is saved.
     - `worlds` is reconstructed/reconfigured for the next stage's arena and reward weights (`requires_new_worlds` detects terrain changes).
     - `progress` resets (`updates=0, episodes=0, transitions=0`), `evaluations` clears, and a `curriculum_boundary` event is written to `metrics.jsonl`—while the **trained `DualScaleActorCritic` weights and Adam optimizer state carry directly into the next stage**.

---

## 4. Showcasing in the Frontend Dashboard

The training run writes metrics (`metrics.jsonl`), configuration (`config.json`), checkpoints (`latest.pt`, `checkpoints/`, `snapshots/`), and 3D episode recordings (`replays/*.jsonl`) into `gpu-sim-minecraft/simulator/training/runs/`.

The already-created frontend ([`gpu-sim-minecraft/simulator/training/dashboard.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/dashboard.py) & [`dashboard/index.html`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/dashboard/index.html)) showcases:
- **Overview**: Interactive **Curriculum Milestones** strip (`#milestone-browser`), current stage progress bar, advancement metric history, environment details, and stage reward weights.
- **Results**: Benchmark `win_rate` & episode return, training reward per tick, reward breakdown (`Bridge toward objective`, `Bridge score`), policy/value loss, entropy, and throughput.
- **Replays**: Interactive **Three.js 3D Arena Viewer** ([`arena.js`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/dashboard/arena.js)) rendering the stone stepping-stone platforms, goal wireframes, and interpolated 3D actor playback with play/pause, speed control, and orbit/pan camera controls.

To open it locally using the Rosie SSH port forward (`LocalForward 8767 127.0.0.1:8767`):
```bash
cd ~/Cambium-Colten/gpu-sim-minecraft
.venv-rosie/bin/python -B -m simulator.training.dashboard --port 8767
```
Then open **`http://localhost:8767`** in your browser and select the active `parkour-rosie-309163` run.
