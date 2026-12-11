## `cmp1` (`parkour_pro`) — Solved in 160.2 min | 221,642 episodes | 640 updates (1,280 PPO epochs)

```mermaid
flowchart TD
    V["v7 Voxels\n(6, 9, 13)"] --> DD["DiamondDualScaleEncoder\nmasked fine + 3x3 coarse\n(2, 6, 9, 13)"]
    DD --> CC["CoordConv3d\n+ (dy, dr, df)\n(5, 6, 9, 13)"]
    CC --> C1["Conv3d (5->16, k=3, p=1)\n+ ReLU -> (16, 6, 9, 13)"]
    C1 --> MP["MaxPool3d padded_2x2\n(k=1x2x2, p=0x1x1)\n(16, 6, 5, 7)"]
    MP --> C2["Conv3d (16->32, k=3, p=1)\n+ ReLU -> (32, 6, 5, 7)"]
    C2 --> C3["Conv3d (32->32, k=3, p=1)\n+ ReLU -> (32, 6, 5, 7)"]
    C3 --> FL["Flatten (6720)\n-> Linear (6720->128)\n+ ReLU + LayerNorm -> spatial_emb"]
```

## `cmp2` (`parkour_tapered`) — Solved in 142.2 min | 224,272 episodes | 640 updates (1,280 PPO epochs)

```mermaid
flowchart TD
    V["v7 Voxels\n(6, 9, 13)"] --> DD["DiamondDualScaleEncoder\nmasked fine + 3x3 coarse\n(2, 6, 9, 13)"]
    DD --> CC["CoordConv3d\n+ (dy, dr, df)\n(5, 6, 9, 13)"]
    CC --> C1["Conv3d (5->16, k=3, p=1)\n+ ReLU -> (16, 6, 9, 13)"]
    C1 --> MP["MaxPool3d padded_2x2\n(k=1x2x2, p=0x1x1)\n(16, 6, 5, 7)"]
    MP --> C2["Conv3d (16->32, k=3, p=1)\n+ ReLU -> (32, 6, 5, 7)"]
    C2 --> C3["Conv3d (32->16, k=3, p=1)\n+ ReLU -> (16, 6, 5, 7)"]
    C3 --> FL["Flatten (3360)\n-> Linear (3360->128)\n+ ReLU + LayerNorm -> spatial_emb"]
```

## `cmp3` (`parkour_fast_2layer`) — Solved in 107.5 min | 233,753 episodes | 640 updates (1,280 PPO epochs)

```mermaid
flowchart TD
    V["v7 Voxels\n(6, 9, 13)"] --> DD["DiamondDualScaleEncoder\nmasked fine + 3x3 coarse\n(2, 6, 9, 13)"]
    DD --> CC["CoordConv3d\n+ (dy, dr, df)\n(5, 6, 9, 13)"]
    CC --> C1["Conv3d (5->16, k=3, p=1)\n+ ReLU -> (16, 6, 9, 13)"]
    C1 --> MP["MaxPool3d padded_2x2\n(k=1x2x2, p=0x1x1)\n(16, 6, 5, 7)"]
    MP --> C2["Conv3d (16->32, k=3, p=1)\n+ ReLU -> (32, 6, 5, 7)"]
    C2 --> FL["Flatten (6720)\n-> Linear (6720->128)\n+ ReLU + LayerNorm -> spatial_emb"]
```

## `cmp4` (`parkour_compact`) — Did not solve Stage 5 (89.9 min | 170,089 episodes | 800 updates / 1,600 PPO epochs)

```mermaid
flowchart TD
    V["v7 Voxels\n(6, 9, 13)"] --> DD["DiamondDualScaleEncoder\nmasked fine + 3x3 coarse\n(2, 6, 9, 13)"]
    DD --> CC["CoordConv3d\n+ (dy, dr, df)\n(5, 6, 9, 13)"]
    CC --> C1["Conv3d (5->8, k=3, p=1)\n+ ReLU -> (8, 6, 9, 13)"]
    C1 --> MP["MaxPool3d padded_2x2\n(k=1x2x2, p=0x1x1)\n(8, 6, 5, 7)"]
    MP --> C2["Conv3d (8->16, k=3, p=1)\n+ ReLU -> (16, 6, 5, 7)"]
    C2 --> FL["Flatten (3360)\n-> Linear (3360->64)\n+ ReLU + LayerNorm -> spatial_emb"]
```

## `cmp5` (`parkour_pro_fine`) — Solved in 163.3 min | 222,285 episodes | 640 updates (1,280 PPO epochs)

```mermaid
flowchart TD
    V["v7 Voxels\n(6, 9, 13)"] --> DB["DiamondBlocksVoxelEncoder\nmasked fine solid\n(1, 6, 9, 13)"]
    DB --> CC["CoordConv3d\n+ (dy, dr, df)\n(4, 6, 9, 13)"]
    CC --> C1["Conv3d (4->16, k=3, p=1)\n+ ReLU -> (16, 6, 9, 13)"]
    C1 --> MP["MaxPool3d padded_2x2\n(k=1x2x2, p=0x1x1)\n(16, 6, 5, 7)"]
    MP --> C2["Conv3d (16->32, k=3, p=1)\n+ ReLU -> (32, 6, 5, 7)"]
    C2 --> C3["Conv3d (32->32, k=3, p=1)\n+ ReLU -> (32, 6, 5, 7)"]
    C3 --> FL["Flatten (6720)\n-> Linear (6720->128)\n+ ReLU + LayerNorm -> spatial_emb"]
```

## `cmp6` (`parkour_fast_2layer_fine`) — Solved in 87.4 min | 182,121 episodes | 600 updates (1,200 PPO epochs)

```mermaid
flowchart TD
    V["v7 Voxels\n(6, 9, 13)"] --> DB["DiamondBlocksVoxelEncoder\nmasked fine solid\n(1, 6, 9, 13)"]
    DB --> CC["CoordConv3d\n+ (dy, dr, df)\n(4, 6, 9, 13)"]
    CC --> C1["Conv3d (4->16, k=3, p=1)\n+ ReLU -> (16, 6, 9, 13)"]
    C1 --> MP["MaxPool3d padded_2x2\n(k=1x2x2, p=0x1x1)\n(16, 6, 5, 7)"]
    MP --> C2["Conv3d (16->32, k=3, p=1)\n+ ReLU -> (32, 6, 5, 7)"]
    C2 --> FL["Flatten (6720)\n-> Linear (6720->128)\n+ ReLU + LayerNorm -> spatial_emb"]
```
