# `parkour_pro_fine` (`cmp5`)

3-layer `v7` 3D CNN using **fine-only** diamond-masked voxels (`DiamondBlocksVoxelEncoder` + `CoordConv`), padded horizontal max pooling, `LayerNorm`, and separate `256`-unit policy/value trunks.

## Configuration & Parameter Budget

- **Preset**: `parkour_pro_fine` ([`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L315-L317))
- **Curriculum Plan**: [`parkour-cmp5-pro-fine-only.json`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/setups/curricula/parkour/parkour-cmp5-pro-fine-only.json#L1-L40)
- **Voxel Input (`v7`)**: `(6, 9, 13)` (`Y in [-3, +2]`, `Right in [-4, +4]`, `Forward in [-4, +8]`)
- **Voxel Encoder**: `diamond_blocks` + `coord_conv=True` (`4` channels: masked binary solid + `dy, dr, df`)
- **Spatial Backbone**: `conv_channels=[16, 32, 32]`, `pool_mode="padded_2x2"`, `activation="relu"`, `spatial_dim=128`, `layer_norm=True`
- **Aux / Trunks**: `aux_in_dim=53` (`32` scalar + `21` match v4) -> `aux_dim=64` (`LayerNorm`), `separate_value_trunk=True`, `hidden_dim=256` (`Tanh`), `parkour_priors=True`
- **Total Parameters**: **`1,016,761`** (`conv=43,280`, `proj=860,544`, `aux=3,584`, `trunk=49,408`, `value_trunk=49,408`, `heads=10,537`)

## Architecture Diagram

```mermaid
flowchart LR
    V["v7 Voxels (6, 9, 13)"] --> DB["DiamondBlocksVoxelEncoder (1 ch masked solid)"]
    DB --> CC["CoordConv3d -> (4, 6, 9, 13)"]
    CC --> C1["Conv3d (4->16, k=3, p=1) + ReLU -> (16, 6, 9, 13)"]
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

## Measured Performance (Rosie Tesla T4, Job `310651`)

- **Run**: `parkour-cmp5-pro-fine-only` (`2048` envs, `64` rollout steps, `2` PPO epochs, minibatch `4096`)
- **Median Iteration Timing**: `4.31s` collect / `10.39s` update / `14.70s` pure iter
- **Peak Allocated VRAM**: `1022 MB` (`975 MiB`)
- **5-Stage Curriculum**: Completed in **`640` updates (`163.3 min`)** — Stage 1 `80` updates (`59.4%`), Stage 4 eval `93.75%`, **Stage 5 eval `96.88%` (`31/32`, mean return `237.6`)**, Stage 5 train win rate `91.8%`.

## Strengths & Weaknesses

- **Strengths**: Largest spatial receptive field (`3` conv layers) without the blurry `3x3` coarse channel; outperformed `parkour_pro` (`cmp1`) on Stage 5 eval win rate (`96.88%` vs. `93.75%`), eval return (`237.6` vs. `232.9`), and training win rate (`91.8%` vs. `88.9%`).
- **Weaknesses**: Slowest overall runtime (`14.70s/iter`, `163.3 min`) and highest VRAM (`1022 MB`) alongside `parkour_pro`, while trailing the 2-layer models (`cmp3`, `cmp6`) in both speed and Stage 5 return.
