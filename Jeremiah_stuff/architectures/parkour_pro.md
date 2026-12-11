# `parkour_pro` (`cmp1`)

Full-capacity 3-layer `v7` 3D CNN (`16 -> 32 -> 32`) using fine + coarse voxels (`DiamondDualScaleVoxelEncoder` + `CoordConv`), padded horizontal max pooling, `LayerNorm`, and separate `256`-unit policy/value trunks.

## Configuration & Parameter Budget

- **Preset**: `parkour_pro` ([`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L314))
- **Curriculum Plan**: [`parkour-cmp1-pro-3layer.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/curricula/parkour/parkour-cmp1-pro-3layer.json#L1-L40)
- **Voxel Input (`v7`)**: `(6, 9, 13)` (`Y in [-3, +2]`, `Right in [-4, +4]`, `Forward in [-4, +8]`)
- **Voxel Encoder**: `diamond_dual_scale` + `coord_conv=True` (`5` channels: masked fine solid, unmasked `3x3` coarse solid, `dy, dr, df`)
- **Spatial Backbone**: `conv_channels=[16, 32, 32]`, `pool_mode="padded_2x2"`, `activation="relu"`, `spatial_dim=128`, `layer_norm=True`
- **Aux / Trunks**: `aux_in_dim=53` (`32` scalar + `21` match v4) -> `aux_dim=64` (`LayerNorm`), `separate_value_trunk=True`, `hidden_dim=256` (`Tanh`), `parkour_priors=True`
- **Total Parameters**: **`1,017,193`** (`conv=43,712`, `proj=860,544`, `aux=3,584`, `trunk=49,408`, `value_trunk=49,408`, `heads=10,537`)

## Architecture Diagram

```mermaid
flowchart LR
    V["v7 Voxels (6, 9, 13)"] --> DD["DiamondDualScaleVoxelEncoder (2 ch fine + 3x3 coarse)"]
    DD --> CC["CoordConv3d -> (5, 6, 9, 13)"]
    CC --> C1["Conv3d (5->16, k=3, p=1) + ReLU -> (16, 6, 9, 13)"]
    C1 --> MP["MaxPool3d padded_2x2 -> (16, 6, 5, 7)"]
    MP --> C2["Conv3d (16->32, k=3, p=1) + ReLU -> (32, 6, 5, 7)"]
    C2 --> C3["Conv3d (32->32, k=3, p=1) + ReLU -> (32, 6, 5, 7)"]
    C3 --> FL["Flatten (6720) -> Linear (128) + ReLU + LayerNorm"]

    AUX["Scalar (32) + Match v4 (21) = 53"] --> AE["Linear (53->64) + ReLU + LayerNorm"]

    FL --> CAT["Concat (192)"]
    AE --> CAT

    CAT --> PT["Policy trunk: Linear (192->256) + Tanh"]
    CAT --> VT["Value value_trunk: Linear (192->256) + Tanh"]

    PT --> AH["9 Action Heads + Parkour Priors"]
    VT --> VH["Value Head (1)"]
```

## Measured Performance (Rosie Tesla T4, Jobs `310643` & `310627`)

- **Run `cmp1` (`310643`)**: `2048` envs, `64` rollout steps, `2` PPO epochs, minibatch `4096`
  - **Median Iteration Timing**: `4.06s` collect / `10.37s` update / `14.42s` pure iter
  - **Peak Allocated VRAM**: `1034 MB` (`986 MiB`)
  - **5-Stage Curriculum**: Completed in **`640` updates (`160.2 min`)** — Stage 1 `80` updates (`59.4%`), Stage 4 eval `93.75%`, **Stage 5 eval `93.75%` (`30/32`, mean return `232.9`)**, Stage 5 train win rate `88.9%`.
- **Earlier Baseline (`310627`)**: `3.94s / 9.84s / 13.75s`, `1034 MB` VRAM; cleared Stages 1–4 (`93.75%` Stage 4), then collapsed on Stage 5 (`25.0%` peak -> `0.00%` final, entropy `7.62`).

## Strengths & Weaknesses

- **Strengths**: Maximum spatial capacity (`3` stacked `3x3x3` layers, `32` final channels, `256`-unit separate trunks).
- **Weaknesses**: Slowest wall-clock speed (`14.42s/iter`, `160.2 min`), highest VRAM (`1034 MB`), `860k` weights concentrated in `Flatten (6720) -> Linear (128)`, and lower Stage 5 consistency/return than `parkour_fast_2layer_fine` (`cmp6`).
