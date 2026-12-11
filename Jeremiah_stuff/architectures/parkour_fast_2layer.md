# `parkour_fast_2layer` (`cmp3`)

2-layer `v7` 3D CNN using **fine + coarse** voxels (`DiamondDualScaleVoxelEncoder` + `CoordConv`), padded horizontal max pooling, `LayerNorm`, and separate policy/value trunks.

## Configuration & Parameter Budget

- **Preset**: `parkour_fast_2layer` ([`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L319))
- **Curriculum Plan**: [`parkour-cmp3-2layer-wide.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/curricula/parkour/parkour-cmp3-2layer-wide.json#L1-L40)
- **Voxel Input (`v7`)**: `(6, 9, 13)` (`Y in [-3, +2]`, `Right in [-4, +4]`, `Forward in [-4, +8]`)
- **Voxel Encoder**: `diamond_dual_scale` + `coord_conv=True` (`5` channels: masked fine solid, unmasked `3x3` coarse solid, `dy, dr, df`)
- **Spatial Backbone**: `conv_channels=[16, 32]`, `pool_mode="padded_2x2"`, `activation="relu"`, `spatial_dim=128`, `layer_norm=True`
- **Aux / Trunks**: `aux_in_dim=53` (`32` scalar + `21` match v4) -> `aux_dim=64` (`LayerNorm`), `separate_value_trunk=True`, `hidden_dim=192` (`Tanh`), `parkour_priors=True`
- **Total Parameters**: **`962,185`** (`conv=16,032`, `proj=860,544`, `aux=3,584`, `trunk=37,056`, `value_trunk=37,056`, `heads=7,913`)

## Architecture Diagram

```mermaid
flowchart LR
    V["v7 Voxels (6, 9, 13)"] --> DD["DiamondDualScaleVoxelEncoder (2 ch fine + 3x3 coarse)"]
    DD --> CC["CoordConv3d -> (5, 6, 9, 13)"]
    CC --> C1["Conv3d (5->16, k=3, p=1) + ReLU -> (16, 6, 9, 13)"]
    C1 --> MP["MaxPool3d padded_2x2 -> (16, 6, 5, 7)"]
    MP --> C2["Conv3d (16->32, k=3, p=1) + ReLU -> (32, 6, 5, 7)"]
    C2 --> FL["Flatten (6720) -> Linear (128) + ReLU + LayerNorm"]

    AUX["Scalar (32) + Match v4 (21) = 53"] --> AE["Linear (53->64) + ReLU + LayerNorm"]

    FL --> CAT["Concat (192)"]
    AE --> CAT

    CAT --> PT["Policy trunk: Linear (192->192) + Tanh"]
    CAT --> VT["Value value_trunk: Linear (192->192) + Tanh"]

    PT --> AH["9 Action Heads + Parkour Priors"]
    VT --> VH["Value Head (1)"]
```

## Measured Performance (Rosie Tesla T4, Job `310645`)

- **Run**: `parkour-cmp3-2layer-wide` (`2048` envs, `64` rollout steps, `2` PPO epochs, minibatch `4096`)
- **Median Iteration Timing**: `3.00s` collect / `6.49s` update / `9.50s` pure iter
- **Peak Allocated VRAM**: `922 MB` (`879 MiB`)
- **5-Stage Curriculum**: Completed in **`640` updates (`107.5 min`)** — Stage 1 `80` updates (`62.5%`), Stage 4 eval `93.75%`, **Stage 5 eval `100.0%` (`32/32`, mean return `246.1`)**, Stage 5 train win rate `96.6%`.

## Strengths & Weaknesses

- **Strengths**: Dropping the 3rd `Conv3d` layer cut per-iteration time by `~34%` vs. `parkour_pro` (`9.50s` vs. `14.42s`) while reaching `100.0%` Stage 5 evaluation win rate and `96.6%` training win rate.
- **Weaknesses**: Slower per step and slower to pass Stage 1 (`80` vs. `40` updates) than `parkour_fast_2layer_fine` (`cmp6`) due to the redundant unmasked `3x3` coarse channel; carries the `6720 -> 128` (`860k` weights) dense bottleneck.
