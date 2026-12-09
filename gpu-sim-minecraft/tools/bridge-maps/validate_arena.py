"""Standalone validator for minecraft_sim_arena v1 JSON files.

Replicates the validation the gpu-sim-minecraft compiler applies to authored
arenas (simulator/training/compiler.py::_Authoring.arena -> fields/_version/
_name/_geometry, plus contract.py RULES/CAPABILITIES), so an arena can be
checked without importing the repo:

    python validate_arena.py path/to/arena.json [more.json ...]

Exit code 0 = all files valid, 1 = at least one invalid.
"""
import json
import math
import os
import re
import sys
from pathlib import Path

# --- constants copied from contracts/policy_catalogue.json + contract.py ---
CAPABILITIES = ("movement", "melee", "equipment", "shield", "armor", "bow")
RULES = {"simulate_food": False, "natural_regeneration": False}
MAX_ARENA_CELLS = 262144
PORTABLE_ARENA_BYTES_PER_CELL = 9
DEFAULT_TERRAIN_BUDGET_BYTES = 536870912


def _terrain_budget_bytes():
    value = os.environ.get("MCSIM_TERRAIN_BUDGET_BYTES")
    if value is None:
        return DEFAULT_TERRAIN_BUDGET_BYTES
    if not re.fullmatch(r"[0-9]+", value) or not 1 <= int(value) <= 2**63 - 1:
        raise ValueError("MCSIM_TERRAIN_BUDGET_BYTES must be a positive decimal integer in range")
    return int(value)


def _name(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _version(value, format_name, version, label):
    if value.get("format") != format_name or type(value.get("version")) is not int or value["version"] != version:
        raise ValueError(f"Unsupported {label} format/version")
    if "minecraft" in value and value["minecraft"] != "26.3":
        raise ValueError(f"Unsupported {label} Minecraft version")


def _finite(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _vector(value, label, *, integer=False, limit=None):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} needs three coordinates")
    for number in value:
        _finite(number, label)
        if integer and type(number) is not int:
            raise ValueError(f"{label} coordinates must be integers")
        if limit is not None and abs(number) > limit:
            raise ValueError(f"{label} coordinate exceeds {limit}")
    return value


def fields(value, allowed, label):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"Unsupported {label} fields; expected {', '.join(allowed)}")
    return value


def _geometry(value):
    bounds = fields(value.get("bounds"), ("min", "size"), "arena bounds")
    origin = _vector(bounds.get("min"), "arena origin", integer=True, limit=4096)
    size = _vector(bounds.get("size"), "arena dimensions", integer=True)
    if any(not 1 <= extent <= 128 for extent in size) or math.prod(size) > MAX_ARENA_CELLS:
        raise ValueError("Arena dimensions must be 1..128 and at most 262144 cells")
    if math.prod(size) * PORTABLE_ARENA_BYTES_PER_CELL > _terrain_budget_bytes():
        raise ValueError("Terrain buffers exceed MCSIM_TERRAIN_BUDGET_BYTES")
    blocks = value.get("blocks")
    if not isinstance(blocks, list) or len(blocks) > 2048:
        raise ValueError("Arena blocks must be at most 2048 fill regions")
    for fill in blocks:
        fields(fill, ("from", "to", "block"), "block fill")
        lower = _vector(fill.get("from"), "fill minimum", integer=True, limit=4096)
        upper = _vector(fill.get("to"), "fill maximum", integer=True, limit=4096)
        if fill.get("block") not in ("minecraft:air", "minecraft:stone"):
            raise ValueError("Only minecraft:air and minecraft:stone blocks are supported")
        if any(a < start or a > b or b >= start + extent
               for a, b, start, extent in zip(lower, upper, origin, size)):
            raise ValueError("Arena block fill is outside bounds")
    required = value.get("requires", [])
    if not isinstance(required, list) or any(item not in CAPABILITIES for item in required):
        raise ValueError("Arena requires unsupported capabilities")
    rules = fields(value.get("rules", {}), (*RULES, "simulate_fall_damage"), "physical rules")
    if any(type(item) is not bool for item in rules.values()) or any(
            rules.get(name, False) for name in RULES):
        raise ValueError("Physical rules require frozen food and disabled natural regeneration")


def validate_arena(raw):
    """Raise ValueError on the first violated rule, else return None."""
    fields(raw, ("format", "version", "minecraft", "name", "requires", "rules", "bounds", "blocks"), "arena")
    _version(raw, "minecraft_sim_arena", 1, "arena")
    _name(raw.get("name"), "Arena name")
    _geometry(raw)


def simulate_fills(raw):
    """Last-write-wins fill simulation over the bounds grid (air-initialized).

    Mirrors simulator/apps/scene.hpp: fills apply in list order onto a grid
    initialized to air. Returns the final (size, grid) with grid in
    {'stone'} as a set of stone coordinate tuples.
    """
    origin = raw["bounds"]["min"]
    size = raw["bounds"]["size"]
    stone = set()
    air = set()
    for fill in raw["blocks"]:
        lo, hi, block = fill["from"], fill["to"], fill["block"]
        target = stone if block == "minecraft:stone" else air
        other = air if block == "minecraft:stone" else stone
        for x in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                for z in range(lo[2], hi[2] + 1):
                    key = (x - origin[0], y - origin[1], z - origin[2])
                    target.add(key)
                    other.discard(key)  # later fill overwrites earlier
    return size, stone


def main(argv):
    if len(argv) < 2:
        print("usage: python validate_arena.py arena.json [arena.json ...]")
        return 2
    failures = 0
    for path_text in argv[1:]:
        path = Path(path_text)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            validate_arena(raw)
        except Exception as exc:  # ValueError from checks, JSON errors, IO
            failures += 1
            print(f"INVALID {path}: {exc}")
            continue
        size, stone = simulate_fills(raw)
        n_air = sum(1 for f in raw["blocks"] if f["block"] == "minecraft:air")
        print(f"VALID   {path.name}: name={raw.get('name')!r} "
              f"fills={len(raw['blocks'])} (stone={len(raw['blocks']) - n_air}, air={n_air}) "
              f"bounds min={raw['bounds']['min']} size={size} "
              f"stone_cells={len(stone)}/{math.prod(size)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
