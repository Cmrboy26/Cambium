# `parkour_compact` (`cmp4`)

Lightweight 2-layer `v7` 3D CNN (`8 -> 16`) with `64 / 32 / 128` widths, `DiamondDualScaleVoxelEncoder` + `CoordConv`, padded pooling, `LayerNorm`, and separate trunks.

## Configuration & Parameter Budget

- **Preset**: `parkour_compact` ([`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L323))
- **Curriculum Plan**: [`parkour-cmp4-compact-fast.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/curricula/parkour/parkour-cmp4-compact-fast.json#L1-L40)
- **Voxel Input (`v7`)**: `(6, 9, 13)` (`Y in [-3, +2]`, `Right in [-4, +4]`, `Forward in [-4, +8]`)
- **Voxel Encoder**: `diamond_dual_scale` + `coord_conv=True` (`5` channels: masked fine solid, unmasked `3x3` coarse solid, `dy, dr, df`)
- **Spatial Backbone**: `conv_channels=[8, 16]`, `pool_mode="padded_2x2"`, `activation="relu"`, `spatial_dim=64`, `layer_norm=True`
- **Aux / Trunks**: `aux_in_dim=53` (`32` scalar + `21` match v4) -> `aux_dim=32` (`LayerNorm`), `separate_value_trunk=True`, `hidden_dim=128` (`Tanh`), `parkour_priors=True`
- **Total Parameters**: **`251,705`** (`conv=4,560`, `proj=215,232`, `aux=1,792`, `trunk=12,416`, `value_trunk=12,416`, `heads=5,289`)

## Architecture Diagram

```mermaid
flowchart LR
    V["v7 Voxels (6, 9, 13)"] --> DD["DiamondDualScaleVoxelEncoder (2 ch fine + 3x3 coarse)"]
    DD --> CC["CoordConv3d -> (5, 6, 9, 13)"]
    CC --> C1["Conv3d (5->8, k=3, p=1) + ReLU -> (8, 6, 9, 13)"]
    C1 --> MP["MaxPool3d padded_2x2 -> (8, 6, 5, 7)"]
    MP --> C2["Conv3d (8->16, k=3, p=1) + ReLU -> (16, 6, 5, 7)"]
    C2 --> FL["Flatten (3360) -> Linear (64) + ReLU + LayerNorm"]

    AUX["Scalar (32) + Match v4 (21) = 53"] --> AE["Linear (53->32) + ReLU + LayerNorm"]

    FL --> CAT["Concat (96)"]
    AE --> CAT

    CAT --> PT["Policy trunk: Linear (96->128) + Tanh"]
    CAT --> VT["Value value_trunk: Linear (96->128) + Tanh"]

    PT --> AH["9 Action Heads + Parkour Priors"]
    VT --> VH["Value Head (1)"]
```

## Measured Performance (Rosie Tesla T4, Job `310646`)

- **Run**: `parkour-cmp4-compact-fast` (`2048` envs, `64` rollout steps, `2` PPO epochs, minibatch `4096`)
- **Median Iteration Timing**: `1.94s` collect / `3.95s` update / `5.89s` pure iter
- **Peak Allocated VRAM**: `588 MB` (`560 MiB`)
- **5-Stage Curriculum**: Ran `800` updates (`89.9 min`), cleared Stages 1–4 (`93.75%` Stage 4 eval), **failed Stage 5** (`18.75%` peak at update `540` -> `0.00%` final eval, entropy spiked from `5.62` to `7.51`, train win rate `0.4%`).

## Strengths & Weaknesses

- **Strengths**: Cuts parameters by `~75%` (`252k`), runs fastest among `v7` presets (`5.89s/iter`, `588 MB` VRAM), and solves Stages 1–4 reliably.
- **Weaknesses**: Insufficient spatial/trunk capacity (`8 -> 16`, `64 / 32 / 128`) to master Stage 5 (`neos-and-four-blocks`), collapsing under Stage 5 exploration.
