# `parkour_fast_2layer_fine` (`cmp6`)

2-layer `v7` 3D CNN using **fine-only** diamond-masked voxels (`DiamondBlocksVoxelEncoder` + `CoordConv`), padded horizontal max pooling, `LayerNorm`, and separate policy/value trunks.

## Configuration & Parameter Budget

- **Preset**: `parkour_fast_2layer_fine` ([`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L320-L322))
- **Curriculum Plan**: [`parkour-cmp6-2layer-fine-only.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/curricula/parkour/parkour-cmp6-2layer-fine-only.json#L1-L40)
- **Voxel Input (`v7`)**: `(6, 9, 13)` (`Y in [-3, +2]`, `Right in [-4, +4]`, `Forward in [-4, +8]`)
- **Voxel Encoder**: `diamond_blocks` + `coord_conv=True` (`4` channels: masked binary solid + `dy, dr, df`)
- **Spatial Backbone**: `conv_channels=[16, 32]`, `pool_mode="padded_2x2"`, `activation="relu"`, `spatial_dim=128`, `layer_norm=True`
- **Aux / Trunks**: `aux_in_dim=53` (`32` scalar + `21` match v4) -> `aux_dim=64` (`LayerNorm`), `separate_value_trunk=True`, `hidden_dim=192` (`Tanh`), `parkour_priors=True`
- **Total Parameters**: **`961,753`** (`conv=15,600`, `proj=860,544`, `aux=3,584`, `trunk=37,056`, `value_trunk=37,056`, `heads=7,913`)

## Architecture Diagram

```mermaid
flowchart LR
    V["v7 Voxels (6, 9, 13)"] --> DB["DiamondBlocksVoxelEncoder (1 ch masked solid)"]
    DB --> CC["CoordConv3d -> (4, 6, 9, 13)"]
    CC --> C1["Conv3d (4->16, k=3, p=1) + ReLU -> (16, 6, 9, 13)"]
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

## Measured Performance (Rosie Tesla T4, Job `310661`)

- **Run**: `parkour-cmp6-2layer-fine-only` (`2048` envs, `64` rollout steps, `2` PPO epochs, minibatch `4096`)
- **Median Iteration Timing**: `2.60s` collect / `5.56s` update / `8.16s` pure iter
- **Peak Allocated VRAM**: `911 MB` (`869 MiB`)
- **5-Stage Curriculum**: Completed in **`600` updates (`87.4 min`)** — cleared Stage 1 in `40` updates (`50.0%`), Stage 4 eval `93.75%`, **Stage 5 eval `100.0%` (`32/32`, mean return `247.1`)**, Stage 5 train win rate `95.6%`.

## Strengths & Weaknesses

- **Strengths**: Fastest successful `v7` architecture (`~43%` faster per iter than `parkour_pro`, `~14%` faster than `parkour_fast_2layer`), cleared Stage 1 in half the updates, and achieved the highest Stage 5 evaluation return (`247.1`) at `100%` win rate.
- **Weaknesses**: Uses a `3`-cell post-pool horizontal receptive field (instead of `5`-cell in 3-layer models) and retains the `6720 -> 128` (`860k` weights) dense bottleneck.
