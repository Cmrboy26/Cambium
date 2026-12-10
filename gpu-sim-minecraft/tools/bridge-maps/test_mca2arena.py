import json
import sys
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy

with patch.dict(sys.modules, {"nbtlib": types.ModuleType("nbtlib")}):
    import mca2arena
    import hypixel_arenas


class GeometryExclusionTests(unittest.TestCase):
    def test_converter_preserves_source_and_excludes_only_matching_cells(self):
        cells = {(0, 0, 0): (95, 8), (1, 0, 0): (1, 0), (0, 1, 0): (166, 0),
             (2, 1, 0): (95, 8), (2, 0, 0): (31, 1), (1, 1, 0): (119, 0)}

        def read_cells(region, temporary):
            temporary.write_bytes(b"")
            return cells, Counter(cells.values())

        with tempfile.TemporaryDirectory() as directory, patch.object(mca2arena, "read_cells", read_cells):
            for filtered in (False, True):
                output = Path(directory) / str(filtered)
                arguments = ["Probe", "--region", directory, "--out", str(output)]
                if filtered:
                    arguments += ["--exclude-block-in-box", "95", "0", "0", "0", "1", "1", "0",
                                  "--exclude-block-in-box", "166", "0", "0", "0", "1", "1", "0"]
                with self.subTest(filtered=filtered):
                    mca2arena.main(arguments)
                    arena = json.loads((output / "bridge-probe.json").read_text())
                    source = json.loads((output / "bridge-probe-blockids.json").read_text())
                    records = {(block["x"], block["y"], block["z"]): block for block in source["blocks"]}
                    actual = {(x, y, z) for fill in arena["blocks"]
                              for x in range(fill["from"][0], fill["to"][0] + 1)
                              for y in range(fill["from"][1], fill["to"][1] + 1)
                              for z in range(fill["from"][2], fill["to"][2] + 1)}
                    expected = {(1, 0, 0), (2, 1, 0)}
                    if not filtered:
                        expected |= {(0, 0, 0), (0, 1, 0)}
                    self.assertEqual(actual, expected)
                    self.assertEqual(set(records), set(cells))
                    self.assertEqual(source["stats"]["geometry_blocks"], len(expected))
                    self.assertEqual({position for position, block in records.items() if block["geometry"]}, expected)
                    self.assertFalse(records[(1, 1, 0)]["geometry"])
                    self.assertEqual(source["stats"]["excluded_non_solid"]["119"], 1)
                    if filtered:
                        self.assertEqual(source["stats"]["excluded_by_box"], {"95": 1, "166": 1})
                        self.assertTrue(records[(0, 0, 0)]["excluded_by_box"])
                        self.assertNotIn("excluded_by_box", records[(2, 1, 0)])

    def test_exclusion_bounds_are_inclusive_and_id_specific(self):
        boxes = [[95, -2, 100, -4, 2, 105, 4]]
        self.assertTrue(mca2arena.excluded_by_box(95, (-2, 100, -4), boxes))
        self.assertTrue(mca2arena.excluded_by_box(95, (2, 105, 4), boxes))
        self.assertFalse(mca2arena.excluded_by_box(95, (3, 105, 4), boxes))
        self.assertFalse(mca2arena.excluded_by_box(166, (0, 102, 0), boxes))


class HypixelArenaTests(unittest.TestCase):
    def test_cage_exclusion_removes_all_materials_only_inside_both_boxes(self):
        cells = {(-32, 100, -4): (1, 0), (32, 105, 4): (95, 0),
                 (-33, 100, 0): (1, 0), (29, 99, 0): (1, 0)}
        self.assertEqual(hypixel_arenas.without_cages(cells, (29, 102)),
                         {(-33, 100, 0): (1, 0), (29, 99, 0): (1, 0)})

    def test_spawn_search_accepts_a_lower_supported_platform(self):
        self.assertEqual(hypixel_arenas.choose_spawn({(29, 96, 0)}, 29, 98), (29, 97, 0))

    def test_overlapping_fills_reconstruct_the_same_mask(self):
        mask = numpy.zeros((3, 1, 3), dtype=bool)
        mask[1, 0, :] = True
        mask[:, 0, 1] = True
        partition = [(1, 0, 0, 1, 0, 2), (0, 0, 1, 0, 0, 1), (2, 0, 1, 2, 0, 1)]
        with patch.object(hypixel_arenas, "MAX_FILLS", 2), patch.object(hypixel_arenas, "pack", return_value=partition):
            boxes = hypixel_arenas.compact_boxes(mask)
        self.assertEqual(len(boxes), 2)
        numpy.testing.assert_array_equal(mca2arena.boxes_to_mask(boxes, mask.shape), mask)

    def test_authored_cage_volumes_are_empty(self):
        root = Path(__file__).resolve().parents[2] / "simulator/setups/arenas/colten"
        for name, (center, height) in hypixel_arenas.CAGES.items():
            path = root / f"hbridge-hypixel-{mca2arena.slug(name)}.json"
            arena = json.loads(path.read_text(encoding="utf-8"))
            for side in (-1, 1):
                lower = [-5, height - 2, side * center - 3]
                upper = [3, height + 3, side * center + 3]
                volume = numpy.zeros((9, 6, 7), dtype=bool)
                for fill in arena["blocks"]:
                    start = [max(lower[axis], fill["from"][axis]) for axis in range(3)]
                    end = [min(upper[axis], fill["to"][axis]) for axis in range(3)]
                    if all(start[axis] <= end[axis] for axis in range(3)):
                        volume[start[0] - lower[0]:end[0] - lower[0] + 1,
                               start[1] - lower[1]:end[1] - lower[1] + 1,
                               start[2] - lower[2]:end[2] - lower[2] + 1] = fill["block"] != "minecraft:air"
                with self.subTest(map=name, side=side):
                    self.assertFalse(volume.any())


if __name__ == "__main__":
    unittest.main()
