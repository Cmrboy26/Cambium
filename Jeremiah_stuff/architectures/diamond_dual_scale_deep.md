# `diamond_dual_scale_deep`

3-layer `v3` 3D CNN (`16 -> 32 -> 16`) replacing one-hot categories with a `2`-channel `DiamondDualScaleVoxelEncoder` (masked binary fine + unmasked `3x3` coarse), unpadded pooling, and a shared `128`-unit trunk.

## Configuration & Parameter Budget

- **Preset**: `diamond_dual_scale_deep` ([`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L310-L313))
- **Voxel Input (`v3`)**: `(5, 9, 9)` (`Y in [-2, +2]`, `Right in [-4, +4]`, `Forward in [-4, +4]`)
- **Voxel Encoder**: `diamond_dual_scale` (`2` channels: diamond-masked binary solid + unmasked `3x3` coarse; `coord_conv=False`)
- **Spatial Backbone**: `conv_channels=[16, 32, 16]`, `pool_mode="horizontal_2x2"` (unpadded), `activation="relu"`, `spatial_dim=128`, `layer_norm=False`
- **Aux / Trunk**: `aux_in_dim=49` (`32` scalar + `17` match v2) -> `aux_dim=32`, shared `hidden_dim=128` (`Tanh`, `separate_value_trunk=False`), `parkour_priors=True`
- **Total Parameters**: **`220,041`** (`conv=28,576`, `proj=163,968`, `aux=1,600`, `trunk=20,608`, `heads=5,289`)

## Architecture Diagram

```mermaid
flowchart LR
    V3["v3 Voxels (5, 9, 9)"] --> DD["DiamondDualScaleVoxelEncoder -> (2, 5, 9, 9)"]
    DD --> C1["Conv3d (2->16, k=3, p=1) + ReLU -> (16, 5, 9, 9)"]
    C1 --> MP["MaxPool3d unpadded (1,2,2) -> (16, 5, 4, 4)"]
    MP --> C2["Conv3d (16->32, k=3, p=1) + ReLU -> (32, 5, 4, 4)"]
    C2 --> C3["Conv3d (32->16, k=3, p=1) + ReLU -> (16, 5, 4, 4)"]
    C3 --> FL["Flatten (1280) -> Linear (128) + ReLU"]

    A3["Scalar (32) + Match v2 (17) = 49"] --> AF["Linear (49->32) + ReLU"]

    FL --> CAT["Concat (160)"]
    AF --> CAT
    CAT --> TR["Shared Trunk Linear (160->128) + Tanh"]
    TR --> H["9 Action Heads + Parkour Priors"]
    TR --> VH["Value Head (1)"]
```

## Measured Performance

- No standalone full Rosie run logged for this `v3` preset; served as an intermediate ablation bridging `dual_scale_v1` to `v7` (`parkour_tapered`).

## Strengths & Weaknesses

- **Strengths**: Retains the `16 -> 32 -> 16` 3-layer spatial backbone (`220k` params) while cutting input channels from `8` (one-hot) down to `2`.
- **Weaknesses**: Uses the narrow `v3 (5, 9, 9)` grid, unpadded pooling, no `CoordConv`, no `LayerNorm`, and a shared policy/value trunk.
