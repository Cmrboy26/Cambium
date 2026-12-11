# `categories_compact`

Smallest 3D CNN preset in the repository (`42,145` params), combining `4`-channel one-hot block categories (`AllCategoriesVoxelEncoder`) with `2` unpooled `Conv3d` layers (`8 -> 16`) followed by post-conv `AdaptiveAvgPool3d((2, 3, 3))`.

## Configuration & Parameter Budget

- **Preset**: `categories_compact` ([`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L332-L335))
- **Voxel Input (`v3`)**: `(5, 9, 9)` (`Y in [-2, +2]`, `Right in [-4, +4]`, `Forward in [-4, +4]`)
- **Voxel Encoder**: `all_categories` (`4` one-hot non-air channels; `coord_conv=False`)
- **Spatial Backbone**: `conv_channels=[8, 16]`, `pool_mode="adaptive_2x3x3"`, `activation="relu"`, `spatial_dim=64`, `layer_norm=False`
- **Aux / Trunk**: `aux_in_dim=49` (`32` scalar + `17` match v2) -> `aux_dim=32`, shared `hidden_dim=128` (`Tanh`, `separate_value_trunk=False`), `parkour_priors=True`
- **Total Parameters**: **`42,145`** (`conv=4,344`, `proj=18,496`, `aux=1,600`, `trunk=12,416`, `heads=5,289`)

## Architecture Diagram

```mermaid
flowchart LR
    V3["v3 Voxels (5, 9, 9)"] --> AC["AllCategoriesVoxelEncoder (4 one-hot ch) -> (4, 5, 9, 9)"]
    AC --> C1["Conv3d (4->8, k=3, p=1) + ReLU -> (8, 5, 9, 9)"]
    C1 --> C2["Conv3d (8->16, k=3, p=1) + ReLU -> (16, 5, 9, 9)"]
    C2 --> AP["AdaptiveAvgPool3d (2, 3, 3) -> (16, 2, 3, 3)"]
    AP --> FL["Flatten (288) -> Linear (64) + ReLU"]

    A3["Scalar (32) + Match v2 (17) = 49"] --> AF["Linear (49->32) + ReLU"]

    FL --> CAT["Concat (96)"]
    AF --> CAT
    CAT --> TR["Shared Trunk Linear (96->128) + Tanh"]
    TR --> H["9 Action Heads + Parkour Priors"]
    TR --> VH["Value Head (1)"]
```

## Measured Performance

- No standalone full Rosie run logged for `categories_compact`.

## Strengths & Weaknesses

- **Strengths**: Ultra-small `Flatten` dimension (`288`) shrinks the dense projection from `81k–860k` weights down to `18,496` (`42,145` params total).
- **Weaknesses**: `AdaptiveAvgPool3d((2, 3, 3))` pools across both `Y` (`5 -> 2`) and horizontal blocks (`9 -> 3`), blurring exact block edges and step heights needed for precise jump timing.
