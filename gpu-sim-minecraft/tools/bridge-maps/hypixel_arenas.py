"""Generate rotated Hypixel Bridge arenas from the cached source maps."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from mca2arena import HERE, MAX_ARENA_CELLS, MAX_ARENA_DIM, MAX_FILLS, NON_SOLID, read_cells, slug
from packer import boxes_to_mask, pack


CAGES = {
    "Aquatica": (29, 102), "Atlantis": (34, 109), "Boo": (31, 107),
    "Chronon": (26, 105), "Condo": (34, 103), "Fortress": (31, 105),
    "Galaxy": (32, 106), "Licorice": (33, 104), "LightHouse": (30, 102),
    "MisterCheesy": (26, 102), "Stumped": (30, 107), "TreeHouse": (28, 104),
    "Twilight": (31, 104), "Urban": (30, 101),
}
OTHER_SPAWNS = {
    "Hyperfrost": ((320, 42, -540), (382, 42, -540)),
    "Tundra": ((-489, 44, 653), (-443, 44, 653)),
}


def without_cages(cells, cage):
    if cage is None:
        return cells
    center, height = cage
    return {position: value for position, value in cells.items()
            if not (abs(abs(position[0]) - center) <= 3
                    and abs(position[2]) <= 4 and height - 2 <= position[1] <= height + 3)}


def goal_centers(cells):
    portals = [position for position, (block, _) in cells.items() if block == 119]
    if not portals:
        return None
    midpoint = (min(position[0] for position in portals) + max(position[0] for position in portals)) / 2
    groups = [[position for position in portals if (position[0] < midpoint) == negative]
              for negative in (True, False)]
    if any(not group or len({position[1] for position in group}) != 1 for group in groups):
        raise ValueError("Expected two level portal groups")
    return groups


def choose_spawn(solid, target, height):
    candidates = []
    for delta_x in range(-6, 7):
        for delta_z in range(-6, 7):
            for delta_y in range(-2, 3):
                position = (target + delta_x, height + delta_y, delta_z)
                x, y, z = position
                if (x, y - 1, z) not in solid or (x, y, z) in solid or (x, y + 1, z) in solid:
                    continue
                clear = sum((x + dx, y + dy, z + dz) not in solid
                            for dx in (-1, 0, 1) for dy in (0, 1) for dz in (-1, 0, 1))
                candidates.append((-clear, abs(delta_y), abs(delta_x) + abs(delta_z), abs(delta_z), position))
    if not candidates:
        raise ValueError(f"No supported spawn near {(target, height, 0)}")
    return min(candidates)[-1]


def compact_boxes(mask):
    boxes = pack(mask, k=6, verbose=False)
    if len(boxes) > MAX_FILLS:
        expanded = []
        for original in boxes:
            box = list(original)
            for axis in range(3):
                for direction in (-1, 1):
                    edge = axis if direction == -1 else axis + 3
                    while 0 <= box[edge] + direction < mask.shape[axis]:
                        candidate = box.copy()
                        candidate[edge] += direction
                        if not mask[candidate[0]:candidate[3] + 1, candidate[1]:candidate[4] + 1,
                                    candidate[2]:candidate[5] + 1].all():
                            break
                        box = candidate
            expanded.append(tuple(box))
        coverage = np.zeros(mask.shape, dtype=np.uint16)
        for x0, y0, z0, x1, y1, z1 in expanded:
            coverage[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1] += 1
        boxes = []
        for box in sorted(expanded, key=lambda value: np.prod([value[axis + 3] - value[axis] + 1
                                                              for axis in range(3)])):
            x0, y0, z0, x1, y1, z1 = box
            region = coverage[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1]
            if (region > 1).all():
                region -= 1
            else:
                boxes.append(box)
    if len(boxes) > MAX_FILLS or not np.array_equal(mask, boxes_to_mask(boxes, mask.shape)):
        raise ValueError(f"Exact geometry requires {len(boxes)} fills; limit is {MAX_FILLS}")
    return boxes


def make_arena(name, source):
    groups = goal_centers(source)
    if groups:
        centers = [(min(point[0] for point in group) + max(point[0] for point in group)) // 2
                   for group in groups]
        center_x = (centers[0] + centers[1]) // 2
        center_z = (min(point[2] for group in groups for point in group)
                    + max(point[2] for group in groups for point in group)) // 2
    else:
        center_x = center_z = 0
    source = without_cages(source, CAGES.get(name))
    solid = {position for position, (block, _) in source.items() if block not in NON_SOLID}

    def rotate(position):
        x, y, z = position
        return (center_z - z - 1, y, x - center_x)

    rotated = [rotate(position) for position in solid]
    lower = np.min(rotated, axis=0)
    upper = np.max(rotated, axis=0)
    if groups:
        upper[1] += 3
    size = upper - lower + 1
    if any(extent > MAX_ARENA_DIM for extent in size) or np.prod(size) > MAX_ARENA_CELLS:
        raise ValueError(f"Arena dimensions exceed simulator limits: {tuple(size)}")
    mask = np.zeros(tuple(size), dtype=bool)
    for position in rotated:
        mask[tuple(np.asarray(position) - lower)] = True
    boxes = compact_boxes(mask)
    arena = {"format": "minecraft_sim_arena", "version": 1, "minecraft": "26.3",
             "name": "hbridge-hypixel-" + slug(name), "requires": ["movement", "melee"],
             "rules": {"simulate_food": False, "natural_regeneration": False},
             "bounds": {"min": lower.tolist(), "size": size.tolist()},
             "blocks": [{"from": [int(box[axis] + lower[axis]) for axis in range(3)],
                         "to": [int(box[axis + 3] + lower[axis]) for axis in range(3)],
                         "block": "minecraft:stone"} for box in boxes]}
    if groups:
        if name in CAGES:
            center, height = CAGES[name]
            spawns = [choose_spawn(solid, side * center, height - 5) for side in (-1, 1)]
        else:
            spawns = OTHER_SPAWNS[name]
        for x, y, z in spawns:
            if (x, y - 1, z) not in solid or (x, y, z) in solid or (x, y + 1, z) in solid:
                raise ValueError(f"Spawn {(x, y, z)} is not supported and clear")
        goals = []
        for center, group in zip(centers, groups):
            y = group[0][1]
            min_z = min(point[2] for point in group)
            max_z = max(point[2] for point in group)
            goals.append({"min": [center_z - max_z - 1, y, center - center_x - 1],
                          "max": [center_z - min_z, y + 1, center - center_x + 2]})
        spawn_positions = [rotate(position) for position in spawns]
        building_depth = min(abs(spawn_positions[0][2]), abs(spawn_positions[1][2])) - 8
        arena["bridge_layout"] = {
            "spawns": [{"position": [x + 0.5, y, z + 0.5], "yaw": yaw}
                       for (x, y, z), yaw in zip(spawn_positions, (0, 180))],
            "goals": goals, "void_y": int(lower[1]),
            "building": {"zones": [{"min": [max(int(lower[0]), -9), min(goal["min"][1] for goal in goals) - 2,
                                             -building_depth],
                                    "max": [min(int(upper[0]) + 1, 9),
                                             min(int(upper[1]) + 1, max(position[1] for position in spawn_positions) + 13),
                                             building_depth + 1]}]}}
    return arena


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", nargs="+", help="Map names under the cached source directory")
    parser.add_argument("--out", type=Path, required=True, help="Directory for new arena JSON files")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        for name in args.maps:
            destination = args.out / ("hbridge-hypixel-" + slug(name) + ".json")
            if destination.exists():
                raise FileExistsError(destination)
            cells, _ = read_cells(HERE / "cache" / name / "region", Path(temporary) / "chunk.nbt")
            arena = make_arena(name, cells)
            destination.write_text(json.dumps(arena, indent=1) + "\n", encoding="utf-8")
            print(f"{name}: {len(arena['blocks'])} fills; {'Bridge layout' if 'bridge_layout' in arena else 'geometry only'}", flush=True)


if __name__ == "__main__":
    main()