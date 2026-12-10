# Bridge map translator

Converts archived Hypixel Bridge maps (Anvil `.mca` region files) into
authored [simulator arenas](../../simulator/setups/arenas/) plus block-ID
sidecars.

Source maps: <https://github.com/5vl/BridgeMaps> (archived). Each map is a
zip whose root contains `region/` (overworld, where the bridge lives),
`DIM1/`, `DIM-1/`, `data/` and `level.dat`.

## Layout

| File | Purpose |
| --- | --- |
| `mca2arena.py` | CLI: decode a map's `region/` chunks, build the solid mask, pack it, write arena + sidecar. |
| `hypixel_arenas.py` | Generate rotated, cage-free Hypixel arenas and approximate Bridge layouts from cached maps. |
| `packer.py` | Pure multi-orientation greedy box packer (all three slice orientations, largest-first, merge to fixed point). |
| `validate_arena.py` | Standalone mirror of the repo compiler's authored-arena checks (format, bounds, fill cap, rules, capabilities). |
| `smoke_compiler.py` | Runs the real `compiler._Authoring.arena` checks with the torch-dependent siblings stubbed. |
| `cache/` | Downloaded maps (gitignored). |

## Usage

```powershell
# 1. Download every map zip from 5vl/BridgeMaps into cache/ and extract
#    (see the download loop in the shell history or use the raw URLs).

# 2. Convert a map's overworld region
python tools/bridge-maps/mca2arena.py Twilight `
    --region tools/bridge-maps/cache/Twilight/region `
    --out    tools/bridge-maps/out

# 3. Validate standalone and against the repo compiler
python tools/bridge-maps/validate_arena.py tools/bridge-maps/out/bridge-twilight.json
python tools/bridge-maps/smoke_compiler.py tools/bridge-maps/out/bridge-twilight.json
```

`--arena-name` overrides the default `bridge-<slug>`. `--source-path`
overrides the sidecar source path.

`--exclude-block-in-box ID MIN_X MIN_Y MIN_Z MAX_X MAX_Y MAX_Z` excludes a
legacy block ID from an inclusive box in source-map coordinates. Repeat it
for multiple materials or boxes. The sidecar retains the original blocks and
records the exclusions.

For Aquatica, the supplied cage coordinates can be applied before
rotation using the following exclusions. IDs 95 and 166 remove the cage glass
and barriers while preserving the surrounding base. End portals are excluded
by default so Bridge scoring regions can occupy their space.

```sh
python tools/bridge-maps/mca2arena.py Aquatica --region tools/bridge-maps/cache/Aquatica/region \
  --out tools/bridge-maps/out/aquatica-cageless \
  --exclude-block-in-box 95 26 100 -4 32 105 4 \
  --exclude-block-in-box 166 26 100 -4 32 105 4 \
  --exclude-block-in-box 95 -32 100 -4 -26 105 4 \
  --exclude-block-in-box 166 -32 100 -4 -26 105 4
```

The converter output is unrotated and has no Bridge layout. The curriculum's
Aquatica arena additionally rotates the geometry and supplies spawns and goals.
To generate a rotated arena with its approximate layout in a new directory:

```powershell
python tools/bridge-maps/hypixel_arenas.py Boo --out tools/bridge-maps/out/hypixel
```

This generator removes all blocks inside estimated cage volumes and refuses to
overwrite existing files. Flora has no portal markers, so it produces geometry
without a Bridge layout. See the [curriculum notes](../../simulator/setups/curricula/colten/hbridge-hypixel.md)
for spawn, goal and route limitations.

Dependencies: `pip install numpy nbtlib`.

## Output

- `<arena-name>.json` — `minecraft_sim_arena` v1, `minecraft: "26.3"`,
  stone-only geometry as box fills (last-write-wins, air-initialized).
- `<arena-name>-blockids.json` — `minecraft_sim_bridge_block_source` v1:
  every original `(id, meta)` block, the palette, and stats.

## Notes and limits

- Fill cap is **2048** box fills (the raised arena contract). The packer
  reconstructs the solid mask exactly and the tool aborts if reconstruction
  differs or the fill count exceeds the cap.
- Per-axis arena size must be 1..128 and the cell count at most 262,144.
- Geometry is stone/air only. Non-solid tallgrass (31), end portals (119) and
  carpet (171) are excluded from the stone mask but still recorded in the
  sidecar. Slabs, stairs, panes, fences and gates are approximated as full
  cubes and flagged `approx: "full_cube"`.
- Block names come from a best-effort `(id, meta)` table; unfamiliar pairs are
  emitted as `block <id>:<meta>` and reported as a warning. The raw values are
  always preserved, so the table can be extended later.
- Maps are pre-1.13 legacy chunks (`Blocks` + `Data`); a defensive modern
  `Palette`/`BlockStates` path exists for structural surprises.
- Use the overworld `region/` directory, not `DIM1/` (its chunks are empty).
