# `dual_scale_3d` / `dual_scale_v1` (Legacy Baseline)

Original 3-layer `v3` 3D CNN (`16 -> 32 -> 16`) with one-hot `4`-channel block categories + unmasked `3x3` coarse channels (`8` input channels total), unpadded `2x2` pooling, and a single shared `128`-unit trunk. `dual_scale_v1` in `ParkourCnnAgent` is an exact DI reproduction of `DualScaleAgent`.

## Configuration & Parameter Budget

- **Implementations**: `DualScaleAgent` ([`dual_scale_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/dual_scale_agent.py#L20-L89)) & `dual_scale_v1` preset ([`parkour_cnn_agent.py`](file:///home/ad.msoe.edu/cojonkeddiej/Cambium-Colten/gpu-sim-minecraft/simulator/training/agents/parkour_cnn_agent.py#L328-L331))
- **Voxel Input (`v3`)**: `(5, 9, 9)` (`Y in [-2, +2]`, `Right in [-4, +4]`, `Forward in [-4, +4]`)
- **Voxel Encoder**: `dual_scale` (`4` one-hot non-air fine channels + `4` unmasked `3x3` max-pooled coarse channels = `8` channels; `coord_conv=False`)
- **Spatial Backbone**: `conv_channels=[16, 32, 16]`, `pool_mode="horizontal_2x2"` (unpadded), `activation="relu"`, `spatial_dim=128`, `layer_norm=False`
- **Aux / Trunk**: `aux_in_dim=49` (`32` scalar + `17` match v2) -> `aux_dim=32`, shared `hidden_dim=128` (`Tanh`, `separate_value_trunk=False`), `parkour_priors=True`
- **Total Parameters**: **`222,633`** (`conv=31,168`, `proj=163,968`, `aux=1,600`, `trunk=20,608`, `heads=5,289`)

## Architecture Diagram

```mermaid
flowchart LR
    V3["v3 Voxels (5, 9, 9): Y -2..+2, R -4..+4, F -4..+4"] --> OH["One-Hot 4 ch Fine + 3x3 Coarse -> (8, 5, 9, 9)"]
    OH --> C1["Conv3d (8->16, k=3, p=1) + ReLU -> (16, 5, 9, 9)"]
    C1 --> MP["MaxPool3d unpadded (1,2,2) -> (16, 5, 4, 4)"]
    MP --> C2["Conv3d (16->32, k=3, p=1) + ReLU -> (32, 5, 4, 4)"]
    C2 --> C3["Conv3d (32->16, k=3, p=1) + ReLU -> (16, 5, 4, 4)"]
    C3 --> FL3["Flatten (1280) -> Linear (128) + ReLU"]

    A3["Scalar (32) + Match v2 (17) = 49"] --> AF3["Linear (49->32) + ReLU"]

    FL3 --> CAT3["Concat (160)"]
    AF3 --> CAT3
    CAT3 --> TR3["Shared Trunk Linear (160->128) + Tanh"]
    TR3 --> H3["9 Action Heads + Parkour Priors"]
    TR3 --> VH3["Value Head (1)"]
```

## Measured Performance (Rosie Tesla T4, Job `310553`)

- **Run**: `parkour-rosie-310553` (`parkour-curriculum.json` 3-stage curriculum, `2048` envs, `64` rollout steps, minibatch `4096`)
- **Median Iteration Timing**: `2.23s` collect / `4.68s` update / `6.91s` pure iter
- **Peak Allocated VRAM**: `501 MB` (`477 MiB`)
- **3-Stage Curriculum**: Completed Stages 1–3 in `340` updates (`45.7 min`), reaching `78.12%` Stage 3 eval win rate (`67.7%` train win rate).

## Strengths & Weaknesses

- **Strengths**: Fast (`6.91s/iter`), light on VRAM (`501 MB`), and preserves vertical `Y` slices through `horizontal_2x2` pooling.
- **Weaknesses**: The `v3 (5, 9, 9)` window only sees `4` blocks forward (blind to `4`-block gap landings), stops at `Y=-2` instead of `Y=-3`, drops far edges via unpadded pooling, lacks `CoordConv` and sub-block match features, and shares a single trunk between actor and critic.
