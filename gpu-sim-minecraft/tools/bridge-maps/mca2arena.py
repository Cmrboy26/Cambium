"""Convert a Hypixel Bridge map (Anvil region .mca files) into:

  1. a `minecraft_sim_arena` v1 JSON (stone geometry, box fills), and
  2. a block-ID sidecar preserving every original (id, meta) block.

Source maps come from https://github.com/5vl/BridgeMaps (archived). Each map
folder contains an Anvil world; the playable bridge lives in one of its
`region/` directories (usually the overworld `region/`, occasionally
`DIM1/region/`). Point --region at the directory holding the r.*.mca files.

Legacy pre-1.13 sections decode from Blocks (4096 id bytes) + Data (2048
metadata nibbles). Modern sections decode defensively and raise on structural
surprises.

Usage:
    python mca2arena.py MAP_NAME --region REGION_DIR [--out OUT_DIR]
                                 [--arena-name NAME] [--source-path PATH]

Examples:
    python mca2arena.py Twilight --region cache/Twilight/region --out out
    python mca2arena.py "Mister Cheesy" --region cache/MisterCheesy/region

Dependencies: numpy, nbtlib  (pip install numpy nbtlib)
"""
import argparse
import json
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import nbtlib

from packer import boxes_to_mask, merge_axis, pack

HERE = Path(__file__).resolve().parent

SOURCE_REPO = "https://github.com/5vl/BridgeMaps"

# Best-effort (id, meta) -> name table observed across the Bridge maps. Pairs
# that are not listed fall back to "block <id>:<meta>"; extend as new maps
# introduce unfamiliar blocks. Raw (id, meta) values are always preserved.
NAMES = {
    (1, 0): "stone",
    (4, 0): "cobblestone",
    (5, 5): "dark oak planks",
    (17, 1): "spruce log",
    (20, 0): "glass",
    (31, 1): "grass (tallgrass)",
    (35, 7): "gray wool",
    (35, 11): "blue wool",
    (35, 13): "green wool",
    (35, 14): "red wool",
    (44, 0): "stone slab (bottom half)",
    (44, 8): "stone slab (top half)",
    (95, 4): "yellow stained glass",
    (95, 8): "light gray stained glass",
    (95, 11): "blue stained glass",
    (95, 14): "red stained glass",
    (100, 15): "red mushroom block (meta 15 invalid - map artifact)",
    (119, 0): "end portal",
    (126, 1): "spruce wooden slab (bottom half)",
    (126, 9): "spruce wooden slab (top half)",
    (126, 11): "jungle wooden slab (top half)",
    (136, 0): "jungle stairs",
    (136, 1): "jungle stairs",
    (136, 2): "jungle stairs",
    (136, 3): "jungle stairs",
    (159, 0): "white terracotta",
    (159, 9): "cyan terracotta",
    (159, 11): "blue terracotta",
    (159, 12): "brown terracotta",
    (159, 14): "red terracotta",
    (159, 15): "black terracotta",
    (160, 0): "white glass pane",
    (160, 3): "light blue glass pane",
    (160, 11): "blue glass pane",
    (160, 14): "red glass pane",
    (164, 2): "dark oak stairs",
    (164, 3): "dark oak stairs",
    (166, 0): "barrier",
    (169, 0): "sea lantern",
    (171, 7): "gray carpet",
    (185, 0): "jungle fence gate",
    (185, 1): "jungle fence gate",
    (185, 2): "jungle fence gate",
    (185, 3): "jungle fence gate",
    (190, 0): "jungle fence",
}

# Non-solid in vanilla -> excluded from stone geometry (still listed in sidecar).
NON_SOLID = {31, 119, 171}  # tallgrass, end portal, carpet
# Not full cubes in vanilla -> approximated as full cubes, flagged in sidecar.
PARTIAL = {44, 126, 136, 160, 164, 185, 190}

# Mirror of the simulator's authored-arena limits (see validate_arena.py).
MAX_ARENA_DIM = 128
MAX_ARENA_CELLS = 262144
MAX_FILLS = 2048


def iter_chunks(path):
    """Yield (chunk_index, raw_nbt_bytes) for each present chunk in a region."""
    data = Path(path).read_bytes()
    for idx in range(1024):
        loc = int.from_bytes(data[4 * idx:4 * idx + 4], "big")
        if not loc:
            continue
        off = loc >> 8
        base = off * 4096
        if base + 5 > len(data):
            continue
        length = int.from_bytes(data[base:base + 4], "big")
        comp = data[base + 4]
        payload = data[base + 5:base + 5 + length]
        try:
            raw = zlib.decompress(payload) if comp == 2 else payload
        except zlib.error:
            continue
        yield idx, raw


def decode_legacy_section(sec):
    blocks = bytes(sec["Blocks"])
    data = bytes(sec["Data"]) if "Data" in sec else bytes(2048)
    ids = np.frombuffer(blocks, dtype=np.uint8)
    db = np.frombuffer(data, dtype=np.uint8)
    metas = np.empty(4096, dtype=np.uint8)
    metas[0::2] = db & 0x0F
    metas[1::2] = db >> 4
    return ids, metas


def decode_modern_section(sec, where):
    """Defensive 1.13+ linear-mode decode; raises on any structural surprise."""
    names = []
    for entry in sec["Palette"]:
        names.append(str(entry["Name"]))
    p = len(names)
    if p == 0 or p > 4096:
        raise ValueError(f"{where}: invalid palette size {p}")
    if "BlockStates" not in sec:
        if p != 1:
            raise ValueError(f"{where}: BlockStates missing with palette size {p}")
        return np.zeros(4096, dtype=np.uint8), np.zeros(4096, dtype=np.uint8), names
    bits = max(1, (p - 1).bit_length())
    longs = [int(v) & ((1 << 64) - 1) for v in sec["BlockStates"]]
    if len(longs) * 64 < 4096 * bits:
        raise ValueError(f"{where}: BlockStates too short for {4096 * bits} bits")
    mask = (1 << bits) - 1
    ids = np.empty(4096, dtype=np.uint16)
    for i in range(4096):
        k = i * bits
        v = (longs[k >> 6] >> (k & 63)) & mask
        if v >= p:
            raise ValueError(f"{where}: palette index {v} out of range at position {i}")
        ids[i] = v
    return ids, np.zeros(4096, dtype=np.uint8), names


def read_cells(region_dir, tmp_path):
    """Read every non-air block in a region directory.

    Returns (cells, pair_counts) where cells maps (x, y, z) -> (id, meta).
    """
    files = sorted(Path(region_dir).glob("r.*.mca"))
    if not files:
        raise SystemExit(f"no region files (r.*.mca) found in {region_dir}")
    cells = {}
    pair_counts = Counter()
    for f in files:
        for idx, raw in iter_chunks(f):
            tmp_path.write_bytes(raw)
            root = nbtlib.load(str(tmp_path), byteorder="big")
            lvl = root["Level"]
            rx, rz = int(lvl["xPos"]), int(lvl["zPos"])
            for sec in lvl["Sections"]:
                yb = int(sec["Y"]) * 16
                if "Blocks" in sec:
                    ids, metas = decode_legacy_section(sec)
                elif "Palette" in sec:
                    where = f"{f.name} chunk({rx},{rz}) Y={yb // 16}"
                    ids, metas, _ = decode_modern_section(sec, where)
                else:
                    continue
                for i in range(4096):
                    bid = int(ids[i])
                    if bid == 0:
                        continue
                    meta = int(metas[i])
                    x = rx * 16 + (i & 15)
                    z = rz * 16 + ((i >> 4) & 15)
                    y = yb + (i >> 8)
                    key = (x, y, z)
                    if key in cells:
                        raise ValueError(f"duplicate block at {key} - chunk overlap")
                    cells[key] = (bid, meta)
                    pair_counts[(bid, meta)] += 1
    return cells, pair_counts


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def excluded_by_box(block_id, position, exclusions):
    return any(block_id == entry[0] and all(lower <= value <= upper
               for lower, value, upper in zip(entry[1:4], position, entry[4:7]))
               for entry in exclusions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("map_name", help="Human-readable map name (e.g. Twilight)")
    parser.add_argument("--region", required=True, type=Path,
                        help="Directory containing the map's r.*.mca region files")
    parser.add_argument("--out", type=Path, default=HERE / "out",
                        help="Output directory (default: ./out next to this script)")
    parser.add_argument("--arena-name", default=None,
                        help="Arena name (default: bridge-<slug of map name>)")
    parser.add_argument("--source-path", default=None,
                        help="Source path recorded in the sidecar (default: <map>/region/)")
    parser.add_argument("--exclude-block-in-box", nargs=7, type=int, action="append", default=[],
                        metavar=("ID", "MIN_X", "MIN_Y", "MIN_Z", "MAX_X", "MAX_Y", "MAX_Z"),
                        help="Exclude a block ID inside an inclusive source-coordinate box; repeat as needed")
    args = parser.parse_args(argv)
    for entry in args.exclude_block_in_box:
        if not 0 <= entry[0] <= 4095 or any(lower > upper for lower, upper in zip(entry[1:4], entry[4:7])):
            parser.error("block exclusion needs an ID in 0..4095 and ordered box bounds")

    region = args.region.resolve()
    if not region.is_dir():
        raise SystemExit(f"region directory not found: {region}")
    arena_name = args.arena_name or ("bridge-" + slug(args.map_name))
    source_path = args.source_path or (args.map_name + "/region/")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    tmp = out / "_chunk_tmp.nbt"
    cells, pair_counts = read_cells(region, tmp)
    tmp.unlink(missing_ok=True)

    xs = [k[0] for k in cells]
    ys = [k[1] for k in cells]
    zs = [k[2] for k in cells]
    minx, miny, minz = min(xs), min(ys), min(zs)
    size = (max(xs) - minx + 1, max(ys) - miny + 1, max(zs) - minz + 1)
    print(f"blocks={len(cells)}  bounds min=({minx},{miny},{minz}) size={size}")

    if any(extent > MAX_ARENA_DIM for extent in size):
        raise SystemExit(f"arena dimensions {size} exceed per-axis limit {MAX_ARENA_DIM}; "
                         "this region is likely the wrong one or too large to convert")
    import math
    if math.prod(size) > MAX_ARENA_CELLS:
        raise SystemExit(f"arena has {math.prod(size)} cells, over the {MAX_ARENA_CELLS} limit")

    unknown = sorted({p for p in pair_counts if p not in NAMES})
    if unknown:
        print(f"WARNING unknown (id, meta) pairs: {unknown}")

    solid = np.zeros(size, dtype=bool)
    excluded = Counter()
    excluded_boxes = Counter()
    excluded_pairs = Counter()
    for (x, y, z), (bid, meta) in cells.items():
        if bid in NON_SOLID:
            excluded[bid] += 1
            continue
        if excluded_by_box(bid, (x, y, z), args.exclude_block_in_box):
            excluded_boxes[bid] += 1
            excluded_pairs[(bid, meta)] += 1
            continue
        solid[x - minx, y - miny, z - minz] = True
    print(f"geometry cells={int(solid.sum())}  excluded non-solid={dict(excluded)}")

    boxes = pack(solid, k=6)
    rebuilt = boxes_to_mask(boxes, solid.shape)
    if not np.array_equal(rebuilt, solid):
        raise SystemExit("PACKING ERROR: reconstruction does not match mask")
    if len(boxes) > MAX_FILLS:
        raise SystemExit(f"packing produced {len(boxes)} fills, over the {MAX_FILLS} limit")
    print(f"fills={len(boxes)}  (limit {MAX_FILLS})  coverage verified exact")

    arena = {
        "format": "minecraft_sim_arena",
        "version": 1,
        "minecraft": "26.3",
        "name": arena_name,
        "requires": ["movement", "melee"],
        "rules": {"simulate_food": False, "natural_regeneration": False},
        "bounds": {"min": [minx, miny, minz], "size": list(size)},
        "blocks": [
            {"from": [x0 + minx, y0 + miny, z0 + minz],
             "to": [x1 + minx, y1 + miny, z1 + minz],
             "block": "minecraft:stone"}
            for (x0, y0, z0, x1, y1, z1) in boxes
        ],
    }
    arena_path = out / f"{arena_name}.json"
    arena_path.write_text(json.dumps(arena, indent=1) + "\n", encoding="utf-8")

    palette = []
    for (bid, meta), count in sorted(pair_counts.items()):
        name = NAMES.get((bid, meta), f"block {bid}:{meta}")
        entry = {"id": bid, "meta": meta, "count": count, "name": name}
        entry["geometry"] = bid not in NON_SOLID and count > excluded_pairs[(bid, meta)]
        if excluded_pairs[(bid, meta)]:
            entry["excluded_by_box"] = excluded_pairs[(bid, meta)]
        if entry["geometry"] and bid in PARTIAL:
            entry["approx"] = "full_cube"
        palette.append(entry)

    blocks_out = []
    for (x, y, z), (bid, meta) in sorted(cells.items()):
        entry = {"x": x, "y": y, "z": z, "id": bid, "meta": meta,
                 "name": NAMES.get((bid, meta), f"block {bid}:{meta}")}
        entry["geometry"] = bid not in NON_SOLID and not excluded_by_box(
            bid, (x, y, z), args.exclude_block_in_box)
        if bid not in NON_SOLID and not entry["geometry"]:
            entry["excluded_by_box"] = True
        if entry["geometry"] and bid in PARTIAL:
            entry["approx"] = "full_cube"
        blocks_out.append(entry)

    sidecar = {
        "format": "minecraft_sim_bridge_block_source",
        "version": 1,
        "arena": f"{arena_name}.json",
        "map": {
            "name": args.map_name,
            "source_repo": SOURCE_REPO,
            "source_path": source_path,
            "chunk_format": "anvil region, pre-1.13 legacy (Blocks/Data)",
            "game_version": "Minecraft 1.8.9 era (Hypixel Bridge)",
        },
        "notes": [
            "Raw (id, meta) values are preserved exactly per block; names are best-effort",
            "resolutions from the observed Bridge block table.",
            "Non-solid blocks (tallgrass id 31, end portal id 119, carpet id 171) are excluded from stone",
            "geometry but still listed here. Slabs/stairs/panes/fences are approximated",
            "as full cubes (approx=full_cube).",
        ],
        "stats": {
            "non_air_blocks": len(cells),
            "geometry_blocks": len(cells) - sum(excluded.values()) - sum(excluded_boxes.values()),
            "excluded_non_solid": {str(k): v for k, v in sorted(excluded.items())},
            "distinct_id_meta_pairs": len(pair_counts),
            "arena_fills": len(boxes),
            "arena_bounds": {"min": [minx, miny, minz], "size": list(size)},
        },
        "palette": palette,
        "blocks": blocks_out,
    }
    if args.exclude_block_in_box:
        sidecar["notes"].append("Configured block IDs inside source-coordinate boxes were excluded from geometry.")
        sidecar["stats"]["excluded_by_box"] = {str(key): value for key, value in sorted(excluded_boxes.items())}
        sidecar["stats"]["geometry_exclusion_boxes"] = args.exclude_block_in_box
    sidecar_path = out / f"{arena_name}-blockids.json"
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    print(f"wrote {arena_path}")
    print(f"wrote {sidecar_path}")


if __name__ == "__main__":
    sys.exit(main())
