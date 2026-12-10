# HBridge-Hypixel

This curriculum samples 16 cached Hypixel maps equally, assigning each logical
world one map for the lifetime of a stage. The separate
`hbridge-hypixel-balanced.json` curriculum assigns half of the sampling weight
to four straight-walk maps and half to the four obstructed maps below.
Sampling is probabilistic, not an exact per-batch quota.

| Route from both spawns | Maps | Balanced pool |
| --- | --- | --- |
| Forward walking scores | Condo, Galaxy, Hyperfrost, Licorice, Stumped, Tundra, Twilight | Condo, Galaxy, Hyperfrost, Twilight |
| Centerline blocked; lateral route scores | Atlantis, Boo, Chronon, Fortress | All four |
| Forward walking alone did not score from both spawns; holding jump did | Aquatica, LightHouse, MisterCheesy, TreeHouse, Urban | Excluded |

These are CPU simulator probes against a stationary target, with no block
placement or mining. Forward, repeated-jump and sprint-jump runs were bounded to
800 ticks. The four obstructed maps also scored from both seats following
voxel-derived lateral routes. This is not a proof about every possible control
sequence or the original server's mechanics. The balanced pool excludes the
jump-dependent cases to keep the categories distinct.

All 17 cached maps have arena geometry. Flora has no portal markers in any
saved dimension, so its goals and spawns cannot be established from the source;
its geometry-only arena is excluded from both curricula. Hyperfrost and Tundra
use supported spawn estimates near their portal-marked bases. For the other
maps, spawns are approximated from the source's floating cage locations.

Identifiable cage volumes are removed, including their solid frames, and the
match's timed cage is disabled. The volume estimates can also remove adjacent
decorative blocks. The converter rotates the source geometry to align with the
fixed-lane controllers, excludes end portals from collision, and approximates
partial blocks as full cubes. Scoring boxes and their one-block trigger height
are approximations; they are not confirmed official spawns or goals. Building
is restricted to the central bridge. Unlike HBridge1, these plans do not add
random obstacle terrain. Generate missing arena files from the cached maps with
`tools/bridge-maps/hypixel_arenas.py`; the generator will not overwrite files.

The shared building-items policy has 32 scalar observations, a 5x9x9 voxel
grid, 17 match features and nine action heads. Both players receive a diamond
sword, bow, pickaxe, 64 blocks and two golden apples. Matches use five goals,
a 3600-tick limit, no timed cage and 80-tick arrow refill. Bridge rewards are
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
holdouts run every 100 updates. Results and gates aggregate across sampled maps
rather than requiring a separate pass on each one. The building runner is a
scripted baseline, not a competent learned builder.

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
