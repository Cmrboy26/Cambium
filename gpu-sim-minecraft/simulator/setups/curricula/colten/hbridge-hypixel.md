# HBridge-Hypixel

This is a fresh, from-scratch curriculum based on HBridge1. It samples Aquatica,
Fortress, Galaxy and Twilight with equal weights, assigning each world a map for
the lifetime of its stage. Their geometry comes from the shared source block-ID
sidecars, rotated 90 degrees to align with the fixed-lane controllers. Portal
blocks and identifiable cage glass and barriers are excluded during arena
generation. The cage bounds are estimates, especially on irregular sides.

| Map | Source portal centers | Source spawn candidates | Supported spawn Y |
| --- | --- | --- | --- |
| Aquatica | `(±33, 87, 0)` | `(±29, 102, 0)` | 97 |
| Fortress | `(±32, 90, 0)` | `(±31, 105, 0)` | 100 |
| Galaxy | `(±35, 88, 0)` | `(±32, 106, 0)` | 101 |
| Twilight | `(±34, 90, 0)` | `(±31, 104, 0)` | 98 |

To reproduce cage exclusions with `tools/bridge-maps/mca2arena.py`, use the
inclusive box `(x-3, y-2, -4)` to `(x+3, y+3, 4)` for each candidate and
the following block IDs. On the irregular sides, ID 20 is excluded only on the
floor at `y-1`. The converter excludes portal ID 119 by
default. Its unrotated output needs the block-cell rotation `(-z-1, y, x)` and
the Bridge layout applied to produce these authored arenas.

| Map | Negative-X cage IDs | Positive-X cage IDs |
| --- | --- | --- |
| Aquatica | 95, 166 | 95, 166 |
| Fortress | 95, 166, floor 20 | 95, 166 |
| Galaxy | 95, 166 | 95 |
| Twilight | 95, 166 | 95, 166, floor 20 |

The candidate heights are unsupported once their glass floors are removed, so
the spawns use the nearest supported, clear positions below those candidates.
They are approximations, not confirmed official spawns. The 21-block portals
use a clear central 3-by-5 scoring rectangle because Bridge supports one box per
goal; Twilight's full 5-by-5 portals use the entire footprint. Scoring-trigger
height is approximated as one block. Building is restricted to the central
bridge, not the bases. The source geometry is a simulator representation, not
a claim of exact Hypixel mechanics. Unlike HBridge1, this plan does not add
random obstacle terrain.

Both goal triggers scored on each map in a CPU probe. In separate 800-tick
probes from the supported spawns against stationary targets, the straight
runner did not score on Aquatica, and no scripted runner scored on Fortress.
All three runner variants scored from both seats on Galaxy and Twilight. These
are scripted baseline checks, not evidence that a learned policy can navigate
every map.

The shared building-items policy has 32 scalar observations, a 5x9x9 voxel
grid, 17 match features and nine action heads. Both players receive a diamond
sword, bow, pickaxe, 64 blocks and two golden apples. Matches use five goals,
a 3600-tick limit, a 40-tick cage and 80-tick arrow refill. Bridge rewards are
score +1, opponent score -1, win +5, loss -5, draw -8 and toward-goal 3;
shared rewards are win speed +0.1 and timeout -0.1, with damage +1 added
after the first stage.

1. **Crossing:** train against a stationary target with item use, sneaking and
   weapon switching fixed. Advance after at least 40 updates and a minimum
   per-seat win rate of 0.5.
2. **Runners:** train against equally weighted straight and jumping runners,
   using the same fixed controls. Advance after at least 80 updates and a
   minimum per-seat win rate of 0.5 against each runner and the target.
3. **Building:** unfix controls and mix frozen self-play with straight, jumping
   and building runners at weights 2:1:1:1. Advance after at least 600 updates
   and a minimum per-seat win rate of 0.5 against the target, straight runner
   and jumping runner. Building-runner and holdout evaluations are reported
   but do not gate advancement.

Evaluations use 64 worlds and 64 episodes, normally every 20 updates; the two
holdouts run every 100 updates. Every configured evaluation seed assigns worlds
to all four maps, but results and gates aggregate across maps rather than
requiring a separate pass on each one. The building runner is a scripted
baseline, not a competent learned builder.

From the project root on a GPU node, using the existing T4 build:

```sh
.venv-rosie/bin/python -B -m simulator.training.train \
  --plan simulator/setups/curricula/colten/hbridge-hypixel.json \
  --device cuda --rollout-backend cuda-resident --envs 64 --updates 10000 \
  --library "$PWD/simulator/build-copilot-weighted-bridge-t4/minecraft_sim_training.so" \
  --output "$PWD/simulator/training/runs/hbridge-hypixel-fresh"
```

Use a new output directory. The update limit is a cap, not a guarantee that
the evaluation gates will be met; resume the resulting checkpoint if needed.
