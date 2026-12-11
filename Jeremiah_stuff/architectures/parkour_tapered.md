# `parkour_tapered` (`cmp2`)

3-layer hourglass `v7` 3D CNN (`16 -> 32 -> 16`) using fine + coarse voxels (`DiamondDualScaleVoxelEncoder` + `CoordConv`), halving the `Flatten` width compared to `parkour_pro`.

## Configuration & Parameter Budget

- **Preset**: `parkour_tapered` ([`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L318))
- **Curriculum Plan**: [`parkour-cmp2-3layer-tapered.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/curricula/parkour/parkour-cmp2-3layer-tapered.json#L1-L40)
- **Voxel Input (`v7`)**: `(6, 9, 13)` (`Y in [-3, +2]`, `Right in [-4, +4]`, `Forward in [-4, +8]`)
- **Voxel Encoder**: `diamond_dual_scale` + `coord_conv=True` (`5` channels: masked fine solid, unmasked `3x3` coarse solid, `dy, dr, df`)
- **Spatial Backbone**: `conv_channels=[16, 32, 16]`, `pool_mode="padded_2x2"`, `activation="relu"`, `spatial_dim=128`, `layer_norm=True`
- **Aux / Trunks**: `aux_in_dim=53` (`32` scalar + `21` match v4) -> `aux_dim=64` (`LayerNorm`), `separate_value_trunk=True`, `hidden_dim=192` (`Tanh`), `parkour_priors=True`
- **Total Parameters**: **`545,945`** (`conv=29,872`, `proj=430,464`, `aux=3,584`, `trunk=37,056`, `value_trunk=37,056`, `heads=7,913`)

## Architecture Diagram

```mermaid
flowchart LR
    V["v7 Voxels (6, 9, 13)"] --> DD["DiamondDualScaleVoxelEncoder (2 ch fine + 3x3 coarse)"]
    DD --> CC["CoordConv3d -> (5, 6, 9, 13)"]
    CC --> C1["Conv3d (5->16, k=3, p=1) + ReLU -> (16, 6, 9, 13)"]
    C1 --> MP["MaxPool3d padded_2x2 -> (16, 6, 5, 7)"]
    MP --> C2["Conv3d (16->32, k=3, p=1) + ReLU -> (32, 6, 5, 7)"]
    C2 --> C3["Conv3d (32->16, k=3, p=1) + ReLU -> (16, 6, 5, 7)"]
    C3 --> FL["Flatten (3360) -> Linear (128) + ReLU + LayerNorm"]

    AUX["Scalar (32) + Match v4 (21) = 53"] --> AE["Linear (53->64) + ReLU + LayerNorm"]

    FL --> CAT["Concat (192)"]
    AE --> CAT

    CAT --> PT["Policy trunk: Linear (192->192) + Tanh"]
    CAT --> VT["Value value_trunk: Linear (192->192) + Tanh"]

    PT --> AH["9 Action Heads + Parkour Priors"]
    VT --> VH["Value Head (1)"]
```

## Measured Performance (Rosie Tesla T4, Job `310644`)

- **Run**: `parkour-cmp2-3layer-tapered` (`2048` envs, `64` rollout steps, `2` PPO epochs, minibatch `4096`)
- **Median Iteration Timing**: `3.64s` collect / `9.08s` update / `12.72s` pure iter
- **Peak Allocated VRAM**: `915 MB` (`873 MiB`)
- **5-Stage Curriculum**: Completed in **`640` updates (`142.2 min`)** — Stage 1 `80` updates (`59.4%`), Stage 4 eval `93.75%`, **Stage 5 eval `96.88%` (`31/32`, mean return `236.9`)**, Stage 5 train win rate `93.5%`.

## Strengths & Weaknesses

- **Strengths**: Halves `Flatten -> Linear` (`3360` vs. `6720`) and cuts total parameters nearly in half (`546k` vs. `1.02M`) while retaining all `3` conv layers and beating `parkour_pro` on Stage 5 (`96.88%` vs. `93.75%`).
- **Weaknesses**: Only `~12%` faster per iteration than `parkour_pro` (`12.72s` vs. `14.42s`) because the `3x3x3` 3D convolutions dominate GPU compute, leaving it `~56%` slower than `parkour_fast_2layer_fine`.
