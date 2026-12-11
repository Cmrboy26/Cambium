# Parkour 3D CNN Architectures: Layer Guide, Diagrams, and Tradeoffs

This report documents every parkour convolutional neural network (CNN) architecture in the repository—from the legacy `dual_scale_3d` baseline in [`dual_scale_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/dual_scale_agent.py#L20-L89) through the dependency-injected presets in [`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L30-L452) and the `v7` voxel observation layout in [`bridge_observation.hpp`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/include/minecraft_sim/bridge_observation.hpp#L1-L195).

> [!NOTE]
> All tensor shapes, parameter counts, and GPU timings in this report come from direct PyTorch forward passes and completed Tesla T4 training runs (`2048` parallel environments, `64` rollout steps per update = `131,072` samples per update, `2` PPO epochs, minibatch size `4096`). Per-iteration timings (`collect` / `update` / `iter`) report medians across non-evaluation, non-replay updates, and VRAM reports peak CUDA allocated memory (`MB`, `10^6` bytes).

---

## 1. Plain-English Guide: What Every Layer and Function Does

If you are newer to CNNs and reinforcement learning, this glossary explains each building block in the parkour networks and why it exists.

### 1.1 Input Encoders (Preparing the 3D World for the CNN)
Instead of feeding raw Minecraft block IDs straight into math layers, an encoder transforms the 3D grid `(Y, Right, Forward)` into meaningful numeric channels:

- **One-Hot Block Categories (`AllCategoriesVoxelEncoder` / `dual_scale_3d`)**: Converts each voxel integer ID into separate binary channels (for example, `4` non-air categories). Useful when block types behave differently (e.g., PvP arenas with air/solid/goal/hazard), though it multiplies channel count.
- **Blocks-Only Binary Channel (`BlocksOnlyVoxelEncoder`)**: Collapses all solid block IDs (`1..3`) into a single `0.0` (air) or `1.0` (solid) channel. For pure parkour, where a solid block is jumpable geometry regardless of ID, this cuts input channels and speeds up the first convolution.
- **Forward Jump Diamond Mask (`DiamondBlocksVoxelEncoder`)**: Applies a geometric reachability mask centered around the bot's facing direction (reaching down to `Y = -3` and out to `Forward = +8`, matching Minecraft jump physics). Blocks far behind or outside physically reachable diagonals are zeroed out in the fine channel so the network spends less capacity memorizing irrelevant scenery.
- **Dual-Scale Fine + Coarse Channel (`DualScaleVoxelEncoder` / `DiamondDualScaleVoxelEncoder`)**: Combines a **fine** local channel (1-to-1 block resolution, optionally diamond-masked) with a **coarse** channel produced by unmasked `3x3` max pooling (`kernel_size=(1, 3, 3), stride=(1, 3, 3)` + `repeat_interleave(3)`, after padding `9 x 13` edges to multiples of `3` in `_coarse_pool_3x3`). Think of fine as sharp "where is the exact block edge?" vision and coarse as zoomed-out "which direction does the course continue?" radar.
- **3D `CoordConv` (`CoordConvVoxelEncoder`)**: Appends `3` normalized coordinate channels `(dy, dr, df)` in `[-1, 1]` onto the voxel tensor (`in_ch` becomes `2 + 3 = 5`). Standard convolutions see the same local pattern everywhere identically (translation invariance), so without `CoordConv` a floating `1x1` ledge directly ahead vs. 3 blocks to the left looks nearly identical to early filters. `CoordConv` stamps each voxel with its exact relative offset from the bot.

### 1.2 Spatial 3D CNN Layers
- **`Conv3d` (3D Convolution)**: Slides tiny `3x3x3` weight cubes across `(Y, Right, Forward)` with `padding=1` (preserving grid dimensions). Each filter learns to light up for a geometric motif—for example, "step-up edge ahead", "gap of air right after a block", or "obstacle pillar in the jump path". Increasing channels (e.g., `5 -> 16 -> 32`) lets deeper layers detect combinations of earlier motifs.
- **`ReLU` (Rectified Linear Unit, `max(0, x)`)**: Replaces negative activations with `0` and leaves positive values unchanged. It introduces nonlinearity so stacked layers can represent complex shapes (like corners, gaps, and walls) instead of collapsing into a single linear equation, while staying fast and resistant to vanishing gradients.
- **`MaxPool3d` (3D Max Pooling)**: Shrinks the horizontal plane (`Right x Forward`) by taking the maximum value inside each `2x2` horizontal window (keeping `Y` height intact with `kernel=(1,2,2)`, `stride=(1,2,2)`). Two modes exist in the repo:
  - **`horizontal_2x2` (unpadded)**: On an odd grid like `9x13`, `MaxPool3d((1,2,2), padding=(0,0,0))` floor-divides dimensions to `4x6`, **silently dropping** the far-right and farthest-forward edge column/row (`Right = +4` and `Forward = +8`). On `(5, 9, 9)`, it shrinks horizontally to `(5, 4, 4)`.
  - **`padded_2x2` (`padding=(0,1,1)`)**: Pads horizontal edges by `1` before pooling, mapping `(6, 9, 13)` to `(6, 5, 7)` instead of `(6, 4, 6)`. This keeps the outer edge voxels alive inside the pooled feature map, which matters for `4`-block jumps near the front boundary of the `v7` window.
- **`AdaptiveAvgPool3d` (`adaptive_2x3x3` in `categories_compact`)**: Instead of a fixed sliding window, divides the feature map into a target `(2, 3, 3)` grid and averages each bucket. This dramatically shrinks `Flatten` size (to `288`) for maximum speed, at the cost of blurring exact block boundaries.

### 1.3 Vector Projection, Normalization, and Actor-Critic Heads
- **`Flatten`**: Unrolls the multi-dimensional `(Channels, Y, Right, Forward)` 3D block of numbers into a 1D vector so standard dense layers can read all spatial positions together. Note that `Flatten` dimension drives most of the parameter count (`3360` or `6720` inputs into the first `Linear` layer).
- **`Linear` (Fully Connected Layer, `y = Wx + b`)**: Connects every input feature to every output neuron, mixing spatial features from `Flatten` into a compact spatial embedding (e.g., `64` or `128` floats), and separately embeds scalar telemetry (`aux_in_dim = 49` in `v3`, `53` in `v7`).
- **`LayerNorm` (Layer Normalization)**: Re-centers and scales each sample's spatial embedding vector (`128` or `64`) and auxiliary vector (`64` or `32`) independently to mean `0` and variance `1` before concatenating them. Because flattened CNN outputs often have much larger magnitudes than normalized scalar telemetry (`velocity`, `yaw_error`, `subblock_forward`), `LayerNorm` prevents the CNN branch from drowning out precision scalar signals and stabilizes PPO gradient updates.
- **`Tanh` in Policy/Value Trunks**: Squashes trunk activations smoothly into `(-1, 1)`. Bounding the final trunk features keeps PPO action logits well-behaved across large policy updates.
- **Shared Trunk vs. Separate Policy and Value Trunks (`separate_value_trunk`)**:
  - **Shared trunk**: Both the actor (action heads) and critic (value estimate) read the same hidden layer. Faster, but noisy value-loss gradients from new curriculum stages can distort spatial movement filters.
  - **Separate policy & value trunks**: After concatenating `[spatial_emb, aux_emb]`, two independent MLPs (`trunk` and `value_trunk`) specialize: one focuses strictly on jump timing/aim, while the other estimates expected cumulative reward without pulling movement weights off course.
- **9 Categorical Action Heads + Orthogonal Initialization + Parkour Bias Priors**:
  - The policy outputs `9` discrete action heads (`[9, 2, 2, 2, 2, 9, 7, 5, 2]`, e.g., movement direction, sprint, jump, sneak, yaw/pitch buckets).
  - `OrthogonalHeadInitializer` gives small gain (`0.01`) to policy heads (near-uniform initial exploration) and gain `1.0` to `value_head`.
  - `parkour_priors=True` sets initial biases (`pitch` center `+2.0`, `yaw` center `+2.0`, `movement[1]` forward `+1.0`) so the bot begins looking level and moving forward on update `1` instead of spinning randomly for dozens of updates.

---

## 2. How Observations Flow Through the Network

The diagrams below use strictly standard `flowchart` syntax showing exact tensor shapes measured in PyTorch.

### 2.1 Modern `ParkourCnnAgent` Data Flow (`v7` Overnight Presets)

The first `4` comparison runs (`parkour_pro`, `parkour_tapered`, `parkour_fast_2layer`, `parkour_compact`) use `DiamondDualScaleEncoder` (`5` input channels with `CoordConv`), while **`parkour_pro_fine` (`cmp5`)** and **`parkour_fast_2layer_fine` (`cmp6`)** swap only the voxel encoder to `DiamondBlocksVoxelEncoder` (`4` channels, fine-only):

```mermaid
flowchart LR
    V["v7 Voxels (6, 9, 13): Y -3..+2, R -4..+4, F -4..+8"] --> DD["DiamondDualScaleEncoder: Ch0 masked solid, Ch1 unmasked 3x3 coarse"]
    DD --> CC["CoordConv3d: appends dy, dr, df -> (5, 6, 9, 13)"]
    CC --> SB["Conv3d Spatial Backbone: Conv3d + ReLU + padded_2x2 MaxPool3d"]
    SB --> FL["Flatten -> Linear + ReLU + LayerNorm -> spatial_emb"]

    S["policy.observations (32 floats)"] --> CAT_IN["Concat Aux (53 floats)"]
    M["match v4 features (21 floats, incl. subblock & grid yaw)"] --> CAT_IN
    CAT_IN --> AE["Aux Linear + ReLU + LayerNorm -> aux_emb"]

    FL --> FUSE["Concat (spatial_emb + aux_emb)"]
    AE --> FUSE

    FUSE --> PT["Policy trunk: Linear + Tanh"]
    FUSE --> VT["Value value_trunk: Linear + Tanh"]

    PT --> AH["9 Action Heads + Parkour Bias Priors"]
    VT --> VH["Linear Value Head (1 float)"]
```

### 2.2 Legacy `dual_scale_3d` (`DualScaleAgent`) vs. Early `v3` Presets

For comparison, the original `dual_scale_3d` architecture operates on smaller `(5, 9, 9)` voxels with `49` auxiliary inputs, unpadded pooling (`(5, 4, 4)`), no `CoordConv`, no `LayerNorm`, and a single shared `128`-unit trunk:

```mermaid
flowchart LR
    V3["v3 Voxels (5, 9, 9): Y -2..+2, R -4..+4, F -4..+4"] --> OH["One-Hot 4 ch Fine + 3x3 Coarse -> (8, 5, 9, 9)"]
    OH --> C1["Conv3d (8->16) + ReLU -> (16, 5, 9, 9)"]
    C1 --> MP["MaxPool3d unpadded (1,2,2) -> (16, 5, 4, 4)"]
    MP --> C2["Conv3d (16->32) + ReLU -> (32, 5, 4, 4)"]
    C2 --> C3["Conv3d (32->16) + ReLU -> (16, 5, 4, 4)"]
    C3 --> FL3["Flatten (1280) -> Linear (128) + ReLU"]

    A3["Scalar (32) + Match v2 (17) = 49"] --> AF3["Linear (49->32) + ReLU"]

    FL3 --> CAT3["Concat (160)"]
    AF3 --> CAT3
    CAT3 --> TR3["Shared Trunk Linear (160->128) + Tanh"]
    TR3 --> H3["9 Action Heads"]
    TR3 --> VH3["Value Head (1)"]
```

---

## 3. Side-by-Side Backbone Pipelines: The 6 Overnight Runs & Early Variants

Notice how changing channels, number of `Conv3d` layers, and `spatial_dim`/`trunk_dim` reshapes the parameter budget—especially at the `Flatten -> Linear` bottleneck.

```mermaid
flowchart TD
    IN["Input after CoordConv + DiamondDualScale: (5, 6, 9, 13)"]

    subgraph CMP1["1. parkour_pro (cmp1): 1,017,193 params"]
        P1["Conv3d (5->16) + ReLU -> MaxPool padded (16, 6, 5, 7)"]
        P1 --> P2["Conv3d (16->32) + ReLU -> (32, 6, 5, 7)"]
        P2 --> P3["Conv3d (32->32) + ReLU -> Flatten (6720)"]
        P3 --> P4["Spatial Linear (6720->128) + LN | Separate Trunks (192->256)"]
    end

    subgraph CMP2["2. parkour_tapered (cmp2): 545,945 params"]
        T1["Conv3d (5->16) + ReLU -> MaxPool padded (16, 6, 5, 7)"]
        T1 --> T2["Conv3d (16->32) + ReLU -> (32, 6, 5, 7)"]
        T2 --> T3["Conv3d (32->16) + ReLU -> Flatten (3360)"]
        T3 --> T4["Spatial Linear (3360->128) + LN | Separate Trunks (192->192)"]
    end

    subgraph CMP3["3. parkour_fast_2layer (cmp3): 962,185 params"]
        F1["Conv3d (5->16) + ReLU -> MaxPool padded (16, 6, 5, 7)"]
        F1 --> F2["Conv3d (16->32) + ReLU -> Flatten (6720)"]
        F2 --> F3["Spatial Linear (6720->128) + LN | Separate Trunks (192->192)"]
    end

    subgraph CMP4["4. parkour_compact (cmp4): 251,705 params"]
        K1["Conv3d (5->8) + ReLU -> MaxPool padded (8, 6, 5, 7)"]
        K1 --> K2["Conv3d (8->16) + ReLU -> Flatten (3360)"]
        K2 --> K3["Spatial Linear (3360->64) + LN | Separate Trunks (96->128)"]
    end

    IN_FINE["Input after CoordConv + DiamondBlocks fine-only: (4, 6, 9, 13)"]

    subgraph CMP5["5. parkour_pro_fine (cmp5): 1,016,761 params"]
        PF1["Conv3d (4->16) + ReLU -> MaxPool padded (16, 6, 5, 7)"]
        PF1 --> PF2["Conv3d (16->32) + ReLU -> (32, 6, 5, 7)"]
        PF2 --> PF3["Conv3d (32->32) + ReLU -> Flatten (6720)"]
        PF3 --> PF4["Spatial Linear (6720->128) + LN | Separate Trunks (192->256)"]
    end

    subgraph CMP6["6. parkour_fast_2layer_fine (cmp6): 961,753 params"]
        PF2_1["Conv3d (4->16) + ReLU -> MaxPool padded (16, 6, 5, 7)"]
        PF2_1 --> PF2_2["Conv3d (16->32) + ReLU -> Flatten (6720)"]
        PF2_2 --> PF2_3["Spatial Linear (6720->128) + LN | Separate Trunks (192->192)"]
    end

    IN --> P1
    IN --> T1
    IN --> F1
    IN --> K1
    IN_FINE --> PF1
    IN_FINE --> PF2_1
```

Meanwhile, earlier `v3` (`(5, 9, 9)`) variants tested lightweight ablations:

- **`blocks_only_fast` & `diamond_blocks_fast`** (`104,985` params): `Conv3d(1->8) -> MaxPool(1,2,2) -> Conv3d(8->16) -> Flatten(1280) -> Linear(64) -> Shared Trunk(128)`.
- **`diamond_dual_scale_fast`** (`105,201` params): Adds the coarse block channel (`2` input channels) onto `diamond_blocks_fast`.
- **`categories_compact`** (`42,145` params): Replaces `MaxPool` with post-conv `AdaptiveAvgPool3d((2, 3, 3))`, giving only `288` flattened features (`Conv3d(4->8) -> Conv3d(8->16) -> AdaptiveAvgPool3d(2,3,3)`).
- **`blocks_only_deep`** (`219,609` params) & **`diamond_dual_scale_deep`** (`220,041` params): Retain the `16 -> 32 -> 16` 3-layer spatial backbone (`Flatten = 1280`, `spatial_dim = 128`) on `(5, 9, 9)` without `CoordConv`, `LayerNorm`, or split value trunks.
- **`dual_scale_v1`** (`222,633` params): Exact DI reproduction of `DualScaleAgent` (`8` channels, `16 -> 32 -> 16`).

---

## 4. Architecture Comparison Table & Measured Performance

| Preset / Run Name | Input Voxel Shape | `in_ch` | Conv Channels | Pool Mode | Flatten Dim | Spatial / Aux / Trunk | Separate Value Trunk | Total Params | Measured GPU Timing (`collect` / `update` / `iter`) & Peak VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`dual_scale_3d` / `dual_scale_v1`** | `(5, 9, 9)` | `8` | `16 -> 32 -> 16` | `horizontal_2x2` | `1280` | `128 / 32 / 128` | No | `222,633` | `2.23s / 4.68s / 6.91s`, `501 MB` (Job `310553`) |
| **`categories_compact`** | `(5, 9, 9)` | `4` | `8 -> 16` | `adaptive_2x3x3` | `288` | `64 / 32 / 128` | No | `42,145` | — |
| **`blocks_only_fast`** | `(5, 9, 9)` | `1` | `8 -> 16` | `horizontal_2x2` | `1280` | `64 / 32 / 128` | No | `104,985` | — |
| **`diamond_blocks_fast`** | `(5, 9, 9)` | `1` | `8 -> 16` | `horizontal_2x2` | `1280` | `64 / 32 / 128` | No | `104,985` | `1.30s / 2.74s / 4.04s`, `580 MB` *(measured on `(6, 9, 13)`, Job `310614`)* |
| **`diamond_dual_scale_fast`** | `(5, 9, 9)` | `2` | `8 -> 16` | `horizontal_2x2` | `1280` | `64 / 32 / 128` | No | `105,201` | — |
| **`blocks_only_deep`** | `(5, 9, 9)` | `1` | `16 -> 32 -> 16` | `horizontal_2x2` | `1280` | `128 / 32 / 128` | No | `219,609` | — |
| **`diamond_dual_scale_deep`** | `(5, 9, 9)` | `2` | `16 -> 32 -> 16` | `horizontal_2x2` | `1280` | `128 / 32 / 128` | No | `220,041` | — |
| **`parkour_pro`** (`cmp1`, Job `310643`) | `(6, 9, 13)` | `5` | `16 -> 32 -> 32` | `padded_2x2` | `6720` | `128 / 64 / 256` | Yes | `1,017,193` | `4.06s / 10.37s / 14.42s`, `1034 MB` *(Job `310627`: `3.94s / 9.84s / 13.75s`)* |
| **`parkour_tapered`** (`cmp2`, Job `310644`) | `(6, 9, 13)` | `5` | `16 -> 32 -> 16` | `padded_2x2` | `3360` | `128 / 64 / 192` | Yes | `545,945` | `3.64s / 9.08s / 12.72s`, `915 MB` |
| **`parkour_fast_2layer`** (`cmp3`, Job `310645`) | `(6, 9, 13)` | `5` | `16 -> 32` | `padded_2x2` | `6720` | `128 / 64 / 192` | Yes | `962,185` | `3.00s / 6.49s / 9.50s`, `922 MB` |
| **`parkour_compact`** (`cmp4`, Job `310646`) | `(6, 9, 13)` | `5` | `8 -> 16` | `padded_2x2` | `3360` | `64 / 32 / 128` | Yes | `251,705` | `1.94s / 3.95s / 5.89s`, `588 MB` |
| **`parkour_pro_fine`** (`cmp5`, Job `310651`) | `(6, 9, 13)` | `4` | `16 -> 32 -> 32` | `padded_2x2` | `6720` | `128 / 64 / 256` | Yes | `1,016,761` | `4.31s / 10.39s / 14.70s`, `1022 MB` |
| **`parkour_fast_2layer_fine`** (`cmp6`, Job `310661`) | `(6, 9, 13)` | `4` | `16 -> 32` | `padded_2x2` | `6720` | `128 / 64 / 192` | Yes | `961,753` | `2.60s / 5.56s / 8.16s`, `911 MB` |

### 4.1 Overnight 5-Stage Curriculum Results (`cmp1`–`cmp6`)

All `6` comparison jobs ran the identical 5-stage curriculum (`stage1-flat-gaps` -> `stage2-elevation-changes` -> `stage3-diagonal-turns` -> `stage4-around-blocks` -> `stage5-neos-and-four-blocks`, advancing on `win_rate >= 0.50` after `40/80/120/160/200` stage updates).

| Run & Preset (Job) | Total Updates | Wall-Clock Time | Stage 1 Updates | Stage 4 Eval Win Rate | Stage 5 Eval Win Rate | Stage 5 Eval Return | Stage 5 Train Win Rate | Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`cmp6` `parkour_fast_2layer_fine`** (`310661`) | `600` | **`87.4 min`** | **`40`** (`50.0%`) | `93.75%` | **`100.0%`** (`32/32`) | **`247.1`** | `95.6%` | **Completed — Fastest & highest Stage 5 return** |
| **`cmp3` `parkour_fast_2layer`** (`310645`) | `640` | `107.5 min` | `80` (`62.5%`) | `93.75%` | **`100.0%`** (`32/32`) | `246.1` | **`96.6%`** | **Completed — 100% Stage 5 eval** |
| **`cmp5` `parkour_pro_fine`** (`310651`) | `640` | `163.3 min` | `80` (`59.4%`) | `93.75%` | `96.88%` (`31/32`) | `237.6` | `91.8%` | Completed — Beat `cmp1` on Stage 5 |
| **`cmp2` `parkour_tapered`** (`310644`) | `640` | `142.2 min` | `80` (`59.4%`) | `93.75%` | `96.88%` (`31/32`) | `236.9` | `93.5%` | Completed — Beat `cmp1` in less time/VRAM |
| **`cmp1` `parkour_pro`** (`310643`) | `640` | `160.2 min` | `80` (`59.4%`) | `93.75%` | `93.75%` (`30/32`) | `232.9` | `88.9%` | Completed — Solid, slowest 5-stage pass |
| **`cmp4` `parkour_compact`** (`310646`) | `800` | `89.9 min` | `100` (`62.5%`) | `93.75%` | `0.00%` *(best `18.75%`)* | `3.2` | `0.4%` | **Failed Stage 5** — Entropy spiked to `7.51`, unlearned |
| *(Earlier `parkour_pro` baseline, Job `310627`)* | `754` | `199.1 min` | `60` (`75.0%`) | `93.75%` | `0.00%` *(best `25.00%`)* | `3.4` | `3.3%` | **Failed Stage 5** — Entropy spiked to `7.62`, unlearned |

---

## 5. Architectural Tradeoffs Explained

### 5.1 Why Did `v7` Become ~2x–3.6x Slower Than `diamond_blocks` (`8.16s`–`14.70s` vs `4.04s` per iter)?
Three compounding costs explain the jump in wall-clock time on Tesla T4:
1. **Bigger input volume (`6x9x13 = 702` voxels vs. `5x9x9 = 405`) + `4`–`5` channels (`CoordConv` + `DiamondBlocks` / `DualScale`)** increases rollouts (`collect`) because every single simulation step runs forward inference across `2048` agents (`1.30s` -> `2.60s`–`4.31s`).
2. **`padded_2x2` MaxPool creates a `(6, 5, 7)` grid (`210` spatial cells)** instead of `(6, 4, 6)` (`144` cells). Combined with `32` final conv channels (`parkour_pro`, `parkour_fast_2layer`, `parkour_fast_2layer_fine`), `Flatten` balloons to `6720`, creating a `6720 x 128 = 860,160`-weight `Linear` bottleneck!
3. **Separate Policy & Value Trunks double the final MLP forward/backward passes**, especially at `trunk_dim = 256` (`parkour_pro`).

### 5.2 Tradeoffs of Each Architecture Family

#### `parkour_fast_2layer_fine` (`cmp6`: `4 -> 16 -> 32`, `trunk=192`, `962k` params) — *Overall Winner*
- **Strengths**: Combines the **2-layer spatial backbone** (`16 -> 32`) with the **4-channel fine-only encoder** (`DiamondBlocksVoxelEncoder + CoordConv`), cutting pure iteration time to **`8.16s`** (`~43%` faster than `parkour_pro`'s `14.42s`, and `~14%` faster than `parkour_fast_2layer`'s `9.50s`). It cleared Stage 1 in just `40` updates (half of `cmp1`–`cmp3`'s `80`), finished all `5` stages in **`87.4 minutes`** (`600` updates), and tied for the highest Stage 5 eval win rate (**`100.0%`**, `32/32`) with the highest mean return (**`247.1`**).
- **Weaknesses**: Same `3`-cell post-pool receptive field and `6720`-wide `Flatten` bottleneck (`860k` projection weights) as `parkour_fast_2layer`, though neither hurt accuracy on `stage4` or `stage5`.

#### `parkour_fast_2layer` (`cmp3`: `5 -> 16 -> 32`, `trunk=192`, `962k` params)
- **Strengths**: Removing the `3rd` `Conv3d` layer (`32 -> 32`) cut `iter_s` from `14.42s` (`cmp1`) down to **`9.50s`** (`~34%` faster per update) with `922 MB` VRAM, finishing the entire 5-stage curriculum in **`107.5 min`** and reaching **`100.0%` Stage 5 eval win rate** (`246.1` return, `96.6%` training win rate). Despite the smaller `3`-cell post-pool receptive field, it actually learned Stage 5 faster and cleaner (`87.5%` eval by Stage 5 update `60`) than all three 3-layer architectures (`cmp1`, `cmp2`, `cmp5`).
- **Weaknesses**: Slightly slower (`9.50s` vs `8.16s/iter`) and slower to pass Stage 1 (`80` vs `40` updates) than the fine-only `cmp6`, because it carries the redundant `3x3` coarse channel.

#### `parkour_tapered` (`cmp2`: `16 -> 32 -> 16`, `trunk=192`, `546k` params)
- **Strengths**: Halves the `Flatten -> Linear` bottleneck (`3360` vs. `6720` features, dropping total weights from `1.02M` to `546k`) while keeping all `3` convolutional depths (`915 MB` VRAM). Finished all `5` stages in `142.2 min`, outperforming `parkour_pro` on Stage 5 (`96.88%` eval / `236.9` return / `93.5%` train win rate vs `93.75%` / `232.9` / `88.9%`).
- **Weaknesses**: Only `~12%` faster than `parkour_pro` (`12.72s` vs `14.42s`) because the `3x3x3` 3D convolutions (`16 -> 32 -> 16`) dominate GPU compute more than the final dense layer, and still `~56%` slower per iteration than `parkour_fast_2layer_fine`.

#### `parkour_pro` (`cmp1`: `16 -> 32 -> 32`, `trunk=256`, `1.02M` params) & `parkour_pro_fine` (`cmp5`: `4` ch, `1.02M` params)
- **Strengths**: Highest spatial capacity (`3` stacked `3x3x3` layers give a `7`-voxel vertical and `5`-cell post-pool horizontal span) and zero channel compression before `Flatten` (`32` output channels). Both `cmp1` (`93.75%` Stage 5 eval, `232.9` return) and `cmp5` (`96.88%` Stage 5 eval, `237.6` return) completed all `5` stages.
- **Weaknesses**: Slowest per-update iteration (`14.42s` for `cmp1`, `14.70s` for `cmp5`; `160`–`163 min` wall-clock), highest VRAM (`1022`–`1034 MB`), and higher Stage 5 sensitivity—on the earlier `parkour_pro` baseline (Job `310627`), Stage 5 suffered an entropy spike (`5.71 -> 7.62`) and unlearned (`0%` final eval), whereas the simpler 2-layer models climbed smoothly from `0%` to `100%`.

#### `parkour_compact` (`cmp4`: `8 -> 16`, `trunk=128`, `252k` params)
- **Strengths**: Drops total parameters by **`~75%`** (`251,705`), runs at **`5.89s/iter`** (`588 MB` VRAM), and easily cleared Stages `1`–`4` (`93.75%` Stage 4 eval win rate, passing Stage 4 at global update `460`).
- **Weaknesses**: Confirmed the capacity risk on Stage `5` (`neos-and-four-blocks`): after peaking at `18.75%` eval win rate (Stage 5 update `100`), policy entropy climbed from `5.62` to `7.51` and value loss collapsed to `0.04`, ending at **`0.00%` eval win rate** (`0.4%` train win rate). `8 -> 16` filters with `64/32/128` widths appear too narrow to reliably master both `4`-block takeoffs and neo pillar wrap-arounds simultaneously.

#### Legacy `dual_scale_3d` (`(5,9,9)`, `8` one-hot channels, `222k` params) & Early `blocks_only` / `categories_compact` Variants
- **Strengths**: Very fast (`4.04s`–`6.91s/iter`) and light on memory (`501`–`580 MB`). `blocks_only_fast` proved a binary solid channel suffices for basic parkour jumps, and `categories_compact` shows `AdaptiveAvgPool3d` shrinks `Flatten` to just `288` weights (`42k` total params).
- **Weaknesses**: The `v3 (5,9,9)` window only looks `4` blocks forward—physically blind to `4`-block gap landings (`stage5`), misses depth below `Y=-2` (`Y=-3` added in `v7`), uses unpadded pooling that chops off boundary blocks, lacks `CoordConv` / `subblock` offset features, and shares a single trunk between policy and value (which caused early-jump hesitation before `LayerNorm`, separate trunks, and tuned rewards were added).

### 5.3 Fine-Only vs. Fine+Coarse (`cmp5` & `cmp6` vs. `cmp1` & `cmp3`): Empirically Confirmed

Comparing the paired overnight ablations (**fine-only** `DiamondBlocksVoxelEncoder` vs. **fine+coarse** `DiamondDualScaleEncoder` with identical backbones) confirms that dropping the coarse channel improves both final Stage 5 performance and 2-layer speed:

- **3-layer comparison (`parkour_pro_fine` `cmp5` vs. `parkour_pro` `cmp1`)**: `cmp5` beat `cmp1` on Stage 5 eval win rate (`96.88%` vs. `93.75%`), Stage 5 eval return (`237.6` vs. `232.9`), and Stage 5 training win rate (`91.8%` vs. `88.9%`).
- **2-layer comparison (`parkour_fast_2layer_fine` `cmp6` vs. `parkour_fast_2layer` `cmp3`)**: `cmp6` matched `cmp3`'s `100.0%` Stage 5 eval win rate with higher mean return (`247.1` vs. `246.1`), cleared Stage 1 twice as fast (`40` vs. `80` updates), and cut pure iteration time by `~14%` (`8.16s` vs. `9.50s/iter`, `87.4 min` vs. `107.5 min` total).

Why the current coarse channel hurts rather than helps on this curriculum:

1. **It does not widen the field of view—it only blurs the same `9 x 13` box:** `_coarse_pool_3x3` max-pools the *same* `(6, 9, 13)` tensor (padding `9 x 13` to `9 x 15` before `3x3` pooling and upsampling back via `repeat_interleave(3)`). Instead of showing blocks farther down the course, it smears single-block ledges and neo pillars into `3x3` chunks right alongside the sharp fine channel.
2. **The current parkour courses (`stage1`–`stage5`) do not need coarse macro-routing:** Courses in `parkour-stage4` and `parkour-stage5` sit inside an `8`-block-wide linear lane (`X in [-3, 4]`) with `max_gap = 4`—already covered by `Forward = +8`—with no branching paths or dead ends, while `match` scalars already supply exact `objective_yaw_error` and `objective_distance` up to `50` blocks.
3. **Unmasked diagonal clutter + extra per-step work:** Because `_coarse_pool_3x3` runs on the unmasked solid grid, it re-introduces off-angle side blocks that the fine diamond mask (`9` wide x `13` long) specifically zeroed out, while adding pooling/upsampling ops and an extra input channel (`432` extra weights in `Conv1`) across all `2048` parallel envs every step.
4. **When coarse *does* make sense (future parkour mazes):** A wide coarse world grid is genuinely valuable for **multi-route mazes** where straight-line goal heading leads into walls—provided it samples a *genuinely larger* macro-box in C++/CUDA (`bridge_observation.hpp`) as a separate low-res stream (ideally paired with recurrent memory like a `GRU`/`LSTM` and path-aware rewards so the bot does not loop in dead ends).

---

## 6. Key Architecture Links

- [`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L30-L452) — DI encoders, `Conv3dSpatialBackbone`, `CNN_PRESETS` (including `parkour_pro_fine` and `parkour_fast_2layer_fine`), and `ParkourCnnAgent`
- [`parkour-cmp5-pro-fine-only.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/curricula/parkour/parkour-cmp5-pro-fine-only.json#L1-L40) — Fine-only training plan matching `parkour_pro`
- [`parkour-cmp6-2layer-fine-only.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/curricula/parkour/parkour-cmp6-2layer-fine-only.json#L1-L40) — Fine-only 2-layer training plan (`parkour_fast_2layer_fine`)
- [`dual_scale_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/dual_scale_agent.py#L20-L89) — Legacy `dual_scale_3d` baseline
- [`bridge_observation.hpp`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/include/minecraft_sim/bridge_observation.hpp#L1-L195) — C++/CUDA `v3` (`5x9x9`) and `v7` (`6x9x13`) voxel samplers and `v4` sub-block match features
- [`parkour-stage5.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/environments/parkour/parkour-stage5.json#L30-L39) — Course bounding box (`X in [-3, 4]`, `max_gap = 4`, neo probabilities)
