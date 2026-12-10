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


if __name__ == "__main__":
    unittest.main()
