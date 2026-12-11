# `blocks_only_fast`

Lightweight 2-layer `v3` 3D CNN (`8 -> 16`) using an unmasked binary solid voxel channel (`BlocksOnlyVoxelEncoder`), unpadded `2x2` pooling, `spatial_dim=64`, and a shared `128`-unit trunk.

## Configuration & Parameter Budget

- **Preset**: `blocks_only_fast` ([`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L298-L301))
- **Voxel Input (`v3`)**: `(5, 9, 9)` (`Y in [-2, +2]`, `Right in [-4, +4]`, `Forward in [-4, +4]`)
- **Voxel Encoder**: `blocks_only` (`1` channel: binary solid `1.0` vs. air `0.0`; `coord_conv=False`)
- **Spatial Backbone**: `conv_channels=[8, 16]`, `pool_mode="horizontal_2x2"` (unpadded), `activation="relu"`, `spatial_dim=64`, `layer_norm=False`
- **Aux / Trunk**: `aux_in_dim=49` (`32` scalar + `17` match v2) -> `aux_dim=32`, shared `hidden_dim=128` (`Tanh`, `separate_value_trunk=False`), `parkour_priors=True`
- **Total Parameters**: **`104,985`** (`conv=3,696`, `proj=81,984`, `aux=1,600`, `trunk=12,416`, `heads=5,289`)

## Architecture Diagram

```mermaid
flowchart LR
    V3["v3 Voxels (5, 9, 9)"] --> BO["BlocksOnlyVoxelEncoder -> (1, 5, 9, 9)"]
    BO --> C1["Conv3d (1->8, k=3, p=1) + ReLU -> (8, 5, 9, 9)"]
    C1 --> MP["MaxPool3d unpadded (1,2,2) -> (8, 5, 4, 4)"]
    MP --> C2["Conv3d (8->16, k=3, p=1) + ReLU -> (16, 5, 4, 4)"]
    C2 --> FL["Flatten (1280) -> Linear (64) + ReLU"]

    A3["Scalar (32) + Match v2 (17) = 49"] --> AF["Linear (49->32) + ReLU"]

    FL --> CAT["Concat (96)"]
    AF --> CAT
    CAT --> TR["Shared Trunk Linear (96->128) + Tanh"]
    TR --> H["9 Action Heads + Parkour Priors"]
    TR --> VH["Value Head (1)"]
```

## Measured Performance

- No standalone full Rosie run logged for `blocks_only_fast`; proved binary solid occupancy is sufficient for basic parkour jumps before adding the forward diamond mask (`diamond_blocks_fast`).

## Strengths & Weaknesses

- **Strengths**: Small `104,985`-parameter footprint with single-channel binary input (`BlocksOnlyVoxelEncoder`).
- **Weaknesses**: Processes off-angle background blocks without a diamond mask, uses `v3 (5, 9, 9)` + unpadded pooling, and lacks `CoordConv`, `LayerNorm`, and separate policy/value trunks.
