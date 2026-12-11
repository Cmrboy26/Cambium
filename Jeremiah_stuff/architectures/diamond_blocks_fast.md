# `diamond_blocks_fast`

Lightweight 2-layer `v3` 3D CNN (`8 -> 16`) using a `1`-channel forward-jump diamond mask (`DiamondBlocksVoxelEncoder`), unpadded `2x2` pooling, `spatial_dim=64`, and a shared `128`-unit trunk.

## Configuration & Parameter Budget

- **Preset**: `diamond_blocks_fast` ([`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L302-L305))
- **Voxel Input (`v3` default)**: `(5, 9, 9)` (`Y in [-2, +2]`, `Right in [-4, +4]`, `Forward in [-4, +4]`) *(also tested on `(6, 9, 13)` in Job `310614`)*
- **Voxel Encoder**: `diamond_blocks` (`1` channel: diamond-masked binary solid; `coord_conv=False`)
- **Spatial Backbone**: `conv_channels=[8, 16]`, `pool_mode="horizontal_2x2"` (unpadded), `activation="relu"`, `spatial_dim=64`, `layer_norm=False`
- **Aux / Trunk**: `aux_in_dim=49` (`32` scalar + `17` match v2 on `v3`) -> `aux_dim=32`, shared `hidden_dim=128` (`Tanh`, `separate_value_trunk=False`), `parkour_priors=True`
- **Total Parameters (`v3` `(5,9,9)`)**: **`104,985`** (`conv=3,696`, `proj=81,984`, `aux=1,600`, `trunk=12,416`, `heads=5,289`)

## Architecture Diagram (`v3` Preset Spec)

```mermaid
flowchart LR
    V3["v3 Voxels (5, 9, 9)"] --> DB["DiamondBlocksVoxelEncoder -> (1, 5, 9, 9)"]
    DB --> C1["Conv3d (1->8, k=3, p=1) + ReLU -> (8, 5, 9, 9)"]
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

## Measured Performance (Rosie Tesla T4, Job `310614` on `(6, 9, 13)`)

- **Run**: `parkour-rosie-310614` (`2048` envs, `64` rollout steps, minibatch `4096`, evaluated on `(6, 9, 13)` voxels)
- **Median Iteration Timing**: `1.30s` collect / `2.74s` update / `4.04s` pure iter
- **Peak Allocated VRAM**: `580 MB` (`553 MiB`)
- **Curriculum**: Cleared Stages 1–3 (`59.38%`, `65.62%`, `50.00%` eval win rates over `480` updates), then scored `0.00%` on `stage4-neos-and-four-blocks` (`120` updates).

## Strengths & Weaknesses

- **Strengths**: Fastest measured iteration time (`4.04s/iter`, `580 MB` VRAM) and zeroes out unreachable diagonal scenery via the forward diamond mask.
- **Weaknesses**: Narrow `8 -> 16` filters, unpadded pooling (drops edge columns/rows), no `CoordConv` or `LayerNorm`, and shared policy/value trunk could not clear neos/4-block jumps.
