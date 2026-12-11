# DualScale 3D Convolutional Neural Network Specification

## 1. Problem Formulation & Motivation

In Minecraft parkour, an agent must traverse discontinuous terrain consisting of variable gaps (1 to 4 blocks), elevation changes (+1/-1 levels, stairs, and pillars), and directional turns suspended over lethal hazards (lava or the void).

Standard reinforcement learning approaches in Minecraft typically fail for two reasons:
1. **Raycasting / Distance Sensors:** Raycasts are 1D lines that frequently miss thin block perimeters, cannot assess 3D volumetric landing stability, and fail to perceive elevation steps below the player's eye level.
2. **Dense Multilayer Perceptrons (MLPs):** Flat vectors lack **translation equivariance**. An MLP must independently learn what a platform looks like at $Z=2$, $Z=4$, and $Z=6$, resulting in poor sample efficiency and complete failure to generalize to unseen courses.

The **DualScale 3D CNN** architecture solves this by structuring environmental perception into a dual-resolution 3D voxel volume and applying spatial 3D convolutions (`Conv3d`) with explicit vertical preservation.

---

## 2. Dual-Scale ("Foveated") Voxel Representation

The sensory representation divides the world into two concentric 3D grids centered on the player's foot coordinates $(X_p, Y_p, Z_p)$:

```
                    ┌─────────────────────────────────────────┐
                    │               Grid B: Coarse            │
                    │        (33x21x33 blocks, 3x3x3 pooled)  │
                    │      ┌───────────────────────────┐      │
                    │      │       Grid A: Local       │      │
                    │      │    (11x7x11 blocks, 1x1x1)│      │
                    │      │         [Player]          │      │
                    │      │                           │      │
                    │      └───────────────────────────┘      │
                    │                                         │
                    └─────────────────────────────────────────┘
```

### Grid A: Local High-Resolution Grid (Near Field)
- **Dimensions:** $11 \times 7 \times 11 = 847$ voxels.
- **Voxel Resolution:** $1 \times 1 \times 1$ block per cell.
- **Spatial Coverage:** $\Delta X \in [-5, +5]$, $\Delta Y \in [-4, +2]$, $\Delta Z \in [-5, +5]$.
- **Role:** High-frequency, sub-block tactile perception. Captures edge boundaries of takeoff blocks, exact gap distances up to 4 blocks, and landing pad footholds.

### Grid B: Coarse Long-Range Grid (Far Horizon)
- **Dimensions:** $11 \times 7 \times 11 = 847$ voxels.
- **Voxel Resolution:** $3 \times 3 \times 3$ blocks per cell (spanning $33 \times 21 \times 33$ blocks in world coordinates).
- **Spatial Coverage:** $\Delta X \in [-16, +16]$, $\Delta Y \in [-12, +8]$, $\Delta Z \in [-16, +16]$.
- **Priority Pooling:** Each $3 \times 3 \times 3$ block window is pooled by functional priority:
  $$\text{Goal (3)} > \text{Solid (1)} > \text{Hazard (2)} > \text{Air (0)}$$
- **Role:** Low-frequency path planning. Detects approaching turns, elevation trends, and the final gold objective platform across the entire parkour course without increasing voxel count.

### Semantic Category Palette
Every voxel cell is categorized into a 5-class functional palette:
- `0`: Air / non-collidable
- `1`: Base Solid / Traversable (Stone, Clay, Wool)
- `2`: Hazard / Lethal (Lava pit, Fire, Void)
- `3`: Goal / Objective (Gold block, Beacon, Pressure plate)
- `4`: Boundary / Out-of-bounds marker

### Channel Encoding
Both grids are one-hot encoded into 5 categorical channels. Channel `0` (Air) is dropped because air is represented implicitly when all other active channels are 0.
- Grid A active channels: 4 (Solid, Hazard, Goal, Boundary)
- Grid B active channels: 4 (Solid, Hazard, Goal, Boundary)
- **Concatenated Spatial Input:** Stacked along channel dimension $\to (B, 8, 11, 7, 11)$.

---

## 3. Layer-by-Layer Architectural Analysis

```
Input: (B, 8, 11, 7, 11) [Local + Coarse One-Hot]
  │
  ▼
[Conv3d: 8 -> 16, k=3, p=1] + ReLU          ==> (B, 16, 11, 7, 11)
  │
  ▼
[MaxPool3d: k=(2, 1, 2), s=(2, 1, 2)]        ==> (B, 16, 5, 7, 5)  <-- Y=7 PRESERVED!
  │
  ▼
[Conv3d: 16 -> 32, k=3, p=1] + ReLU         ==> (B, 32, 5, 7, 5)
  │
  ▼
[Conv3d: 32 -> 16, k=3, p=1] + ReLU         ==> (B, 16, 5, 7, 5)
  │
  ▼
[Flatten: 16 * 5 * 7 * 5]                   ==> (B, 2800)
  │
  ▼
[Linear: 2800 -> 128] + ReLU                ==> (B, 128) [Spatial Embedding]
  │
  ├─────────────────────────────────────────┐
  │                                         │
  ▼                                         ▼
[Auxiliary Features: (B, aux_dim)]    [Spatial Embedding: (B, 128)]
  │                                         │
  ▼                                         │
[Linear: aux_dim -> 32] + ReLU              │
  │                                         │
  ▼                                         │
[Aux Embedding: (B, 32)]                    │
  │                                         │
  └───────────────────┬─────────────────────┘
                      │ Concatenate
                      ▼
             [Fused: (B, 160)]
                      │
                      ▼
          [Linear: 160 -> 256] + Tanh
                      │
                      ▼
          Trunk Features: (B, 256)
          ┌───────────┴───────────┐
          ▼                       ▼
    [Actor Heads]           [Critic Head]
   Movement (8/9)             V(s) (1)
   Jump (2), Sprint (2)
   Yaw (9), Pitch (5)
```

### Detailed Layer Breakdown

1. **`Conv3d(in_channels=8, out_channels=16, kernel_size=3, padding=1)` + `ReLU`**
   - **Input:** $(B, 8, 11, 7, 11)$
   - **Output:** $(B, 16, 11, 7, 11)$
   - **Function:** Extracts local 3D geometric primitives (block edges, surface normals, corner transitions) across both resolutions. Padding 1 maintains dimension symmetry.

2. **`MaxPool3d(kernel_size=(2, 1, 2), stride=(2, 1, 2))`**
   - **Input:** $(B, 16, 11, 7, 11)$
   - **Output:** $(B, 16, 5, 7, 5)$
   - **The Vertical Preservation Rule:**
     In Minecraft physics, vertical displacement is quantized and decisive:
     - 0.5 blocks: slab or jump apex
     - 1.0 block: standard block step
     - 1.25 blocks: fence hurdle limit
     - 1.5 blocks: maximum jump clearance height
     Downsampling $Y$ using standard $(2, 2, 2)$ pooling reduces height $7 \to 3$, completely destroying height perception. By configuring kernel $(2, 1, 2)$ and stride $(2, 1, 2)$, **the vertical dimension $Y=7$ is kept 100% intact**, while the horizontal plane $X$ and $Z$ is compressed from $11 \to 5$.

3. **`Conv3d(in_channels=16, out_channels=32, kernel_size=3, padding=1)` + `ReLU`**
   - **Input:** $(B, 16, 5, 7, 5)$
   - **Output:** $(B, 32, 5, 7, 5)$
   - **Function:** Operates on the pooled representation to capture cross-gap spatial relationships (correlating a takeoff foothold at $Z_1$ with a landing platform at $Z_2$).

4. **`Conv3d(in_channels=32, out_channels=16, kernel_size=3, padding=1)` + `ReLU`**
   - **Input:** $(B, 32, 5, 7, 5)$
   - **Output:** $(B, 16, 5, 7, 5)$
   - **Function:** Condenses channel capacity while synthesizing structural topology into compact spatial representations before flattening.

5. **Spatial Projection:**
   - **Input:** Flattened tensor of shape $(B, 16 \times 5 \times 7 \times 5) = (B, 2800)$.
   - `Linear(2800, 128) + ReLU`.
   - **Function:** Embeds 3D spatial features into a continuous 128-dimensional latent vector.

6. **Auxiliary Kinematic Fusion:**
   - **Input:** $(B, \text{aux\_dim})$, containing:
     - Sub-block offsets: $X - \lfloor X \rfloor, Y - \lfloor Y \rfloor, Z - \lfloor Z \rfloor \in [0.0, 1.0)$
     - Velocities: $v_x, v_y, v_z$
     - Orientation: $\sin(\text{yaw}), \cos(\text{yaw}), \text{pitch} / 90.0$
     - Contact state: `onGround`
     - Goal vector: $\text{relGoalX}, \text{relGoalY}, \text{relGoalZ}, \text{goalFound}$
   - `Linear(aux_dim, 32) + ReLU`.
   - **Trunk Fusion:** Concatenates spatial ($128$) + auxiliary ($32$) $\to 160$, passed through `Linear(160, 256) + Tanh`.

---

## 4. Why Exactly 3 Convolutional Layers?

The selection of **exactly three 3D convolutional layers** is mathematically derived from the receptive field requirements and operational constraints of the simulator:

### A. Receptive Field Analysis
- In the pooled spatial space of shape $(5, 7, 5)$:
  - **Conv Layer 1 (pre-pool):** Receptive field is $3 \times 3 \times 3$ in raw voxels.
  - **MaxPool3d (stride 2, 1, 2):** Each pooled step corresponds to 2 blocks in $X/Z$ and 1 block in $Y$.
  - **Conv Layer 2 (post-pool):** Receptive field expands by $(3 - 1) \times 2 = 4$ blocks horizontally $\to 7 \times 5 \times 7$ blocks.
  - **Conv Layer 3 (post-pool):** Receptive field expands by an additional $4$ blocks horizontally $\to 11 \times 7 \times 11$ blocks.
- **Coverage Result:** By the end of Layer 3, **every single activation in the feature map has an effective receptive field spanning the entire $11 \times 7 \times 11$ voxel volume**.
- **Why not 1 or 2 layers?** 1 or 2 layers cannot cover the full 11-block horizontal depth, meaning the network would be blind to landing blocks 3 or 4 blocks away while preparing for takeoff.
- **Why not 4+ layers?** Adding a 4th layer would cause the receptive field to exceed the $11 \times 7 \times 11$ boundary, causing edge padding artifacts, feature over-smoothing, and unnecessary computation.

### B. Throughput & Latency Budget
- Reinforcement learning in `gpu-sim-minecraft` targets 8,192 parallel environments and millions of samples per minute.
- A 3-layer 3D CNN maintains total model parameters under ~150k, keeping kernel executions inside GPU cache and ensuring fast gradient updates during PPO rollout epochs.

---

## 5. Inductive Biases & Action Priors

In parkour, random exploration often leads to immediate fatal falls into the hazard lake before any reward can be reached. The network initializes the policy heads with specific inductive priors:
1. **Jump Head:** Zeroed bias ($[0.0, 0.0]$), allowing natural exploration of jump takeoff timing (unlike PvP models which heavily bias against jumping).
2. **Yaw Head:** Centered bias ($+2.0$ on index $\lfloor N/2 \rfloor$), discouraging spinning and keeping the bot facing along the course trajectory.
3. **Pitch Head:** Centered bias ($+2.0$ on index $\lfloor N/2 \rfloor$), keeping line-of-sight level with the horizon.
4. **Movement Head:** Modest forward prior ($+1.0$ on forward index), establishing forward running momentum as the baseline action.

---

## 6. Dependency Injection Architecture

To ensure strict modularity and extensibility, the architecture relies on dependency injection across all key components:

1. **Submodule Injection:** Custom spatial 3D conv nets (`spatial_conv_net`), linear projections (`spatial_fc`, `aux_fc`), fusion trunks (`fusion_trunk`), and activation functions (`activation_fn`) can be injected directly into `DualScale3DFeatureExtractor` without modifying the core class.
2. **Policy Trunk Injection:** Custom actor-critic policy heads or action distributions can be injected into `DualScaleActorCritic`.
3. **Reward Strategy Injection:** Parkour rewards are decoupled into discrete `ParkourRewardComponent` implementations injected into `CompositeParkourRewardStrategy`, allowing strategies (dense shaping, sparse milestone, speedrun) to be swapped dynamically during curriculum stages.
