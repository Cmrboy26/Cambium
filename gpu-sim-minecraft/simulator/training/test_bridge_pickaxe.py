from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from simulator.training.bridge import validate_bridge
from simulator.training.environment import Environment, ROOT


class BridgePickaxeChecks(unittest.TestCase):
    def setUp(self):
        self.scene = json.loads((ROOT / "simulator/tests/reset_environment.json").read_text())
        for player in self.scene["players"]:
            player["loadout"] = {"weapons": ["minecraft:air", "minecraft:diamond_sword"],
                                 "selected": 0, "offhand": "minecraft:air"}
        self.kit = {"slots": ["pickaxe", "sword"], "blocks": 0, "golden_apples": 0}
        self.bridge = {
            "mode": {"name": "bridge", "version": 1},
            "goals": [{"min": [0, 1, 2.4], "max": [1, 3, 2.9]},
                      {"min": [0, 1, -1.1], "max": [1, 3, -0.8]}],
            "void_y": -2,
            "match": {"goals_to_win": 2, "max_ticks": 100, "cage_ticks": 0,
                      "persist_blocks_on_goal": True, "arrow_refill_ticks": 0},
            "kits": [deepcopy(self.kit), deepcopy(self.kit)],
            "task_rewards": {"score": 2, "win": 5, "loss": -3},
        }
        self.contract = {
            "format": "minecraft_sim_policy", "version": 1, "minecraft": "26.3", "ticks_per_action": 1,
            "observations": [{"feature": feature} for feature in
                             ("self.weapon_damage_fraction", "self.weapon_speed_fraction", "self.attack_charge")],
            "actions": [{"name": "weapon", "values": [0, 1]}, {"name": "attack", "values": [False, True]}],
        }

    def test_validation_preserves_legacy_and_rejects_invalid_materials(self):
        original = deepcopy(self.bridge)
        validate_bridge(self.bridge, self.scene)
        self.assertEqual(self.bridge, original)
        for material in ("wooden", "stone", "copper", "golden", "iron", "diamond", "netherite"):
            self.bridge["kits"][0]["pickaxe_material"] = material
            validate_bridge(self.bridge, self.scene)
        for material in ("gold", "cobblestone", "", None, True, 1, []):
            self.bridge["kits"][0]["pickaxe_material"] = material
            with self.subTest(material=material), self.assertRaises(ValueError):
                validate_bridge(self.bridge, self.scene)
        self.bridge["kits"][0] = {"slots": ["empty", "sword"], "blocks": 0, "golden_apples": 0,
                                  "pickaxe_material": "diamond"}
        with self.assertRaises(ValueError):
            validate_bridge(self.bridge, self.scene)

    @unittest.skipUnless(os.environ.get("MCSIM_TEST_CPU_LIBRARY"), "No explicit CPU library selected")
    def test_native_materials_cooldown_replay_and_version_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.json"
            path.write_text(json.dumps(self.scene))
            for material, damage in ((None, 5), ("wooden", 2), ("stone", 3), ("copper", 3),
                                     ("golden", 2), ("iron", 4), ("diamond", 5), ("netherite", 6)):
                bridge = deepcopy(self.bridge)
                if material is not None:
                    bridge["kits"][0]["pickaxe_material"] = material
                with self.subTest(material=material), Environment(
                        1, environment=path, contract=self.contract, max_ticks=100, bridge=bridge,
                        library=os.environ["MCSIM_TEST_CPU_LIBRARY"]) as env:
                    observation = env.observe()
                    self.assertEqual(env.episode_scenario(0)["experimental_bridge"]["kits"], bridge["kits"])
                    self.assertAlmostEqual(observation[0, 0, 0], damage / 10)
                    self.assertAlmostEqual(observation[0, 0, 1], (4.0 + float(np.float32(-2.8))) / 4)
                    self.assertEqual(env.replay_frame()["actors"][0]["weapon"], "minecraft:air")
                    actions = np.array([[[0, 1], [0, 0]]], dtype=np.int32)
                    observation, _, _, _ = env.step(actions)
                    frame = env.replay_frame()
                    self.assertEqual(frame["actors"][0]["weapon"], "minecraft:air")
                    self.assertTrue(frame["actors"][0]["outcome"]["accepted"])
                    self.assertAlmostEqual(frame["actors"][0]["outcome"]["damage"], damage)
                    self.assertLess(observation[0, 0, 2], 0.1)
                    observation = env.reset()
                    self.assertAlmostEqual(observation[0, 0, 0], damage / 10)
            invalid = deepcopy(self.bridge)
            invalid["kits"][0]["pickaxe_material"] = "gold"
            with self.assertRaisesRegex(RuntimeError, "pickaxe material"):
                Environment(1, environment=path, contract=self.contract, max_ticks=100, bridge=invalid,
                            library=os.environ["MCSIM_TEST_CPU_LIBRARY"])
            with Environment(1, environment=path, contract=self.contract, max_ticks=100,
                             library=os.environ["MCSIM_TEST_CPU_LIBRARY"]) as env:
                env.build_info["bridge_pickaxe_mechanics_version"] = 0
                with self.assertRaisesRegex(RuntimeError, "pickaxe mechanics"):
                    env.configure_bridge(self.bridge)

    @unittest.skipUnless(os.environ.get("MCSIM_TEST_CPU_LIBRARY"), "No explicit CPU library selected")
    def test_v4_replay_header_keeps_material_and_legacy_placeholders(self):
        import torch
        from simulator.training.research import export_replay
        from simulator.training.test_research import BridgeResearchChecks

        fixture = BridgeResearchChecks("test_bridge_replay_complete_match_and_provenance")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        scene = fixture.scenario["arenas"][0]["environment"]
        for player in scene["players"]:
            player["loadout"] = {"weapons": ["minecraft:air", "minecraft:diamond_sword"],
                                 "selected": 0, "offhand": "minecraft:air"}
        legacy = {**self.kit, "slots": ["pickaxe", "sword", *(["empty"] * 7)]}
        copper = {**legacy, "pickaxe_material": "copper"}
        fixture.scenario["bridge"]["kits"] = [copper, legacy]
        plan, options, scenario, provenance = fixture.replay_inputs()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(export_replay(fixture.model(), plan, fixture.stage, options, scenario, provenance,
                                      torch.device("cpu"), 17, 4, Path(directory) / "replays"))
            header, *frames = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(header["version"], 4)
            self.assertEqual(header["bridge"]["kits"], [copper, legacy])
            self.assertNotIn("experimental_bridge", header["environment"])
            self.assertTrue(frames)
            self.assertEqual(frames[0]["actors"][0]["weapon"], "minecraft:air")


if __name__ == "__main__":
    unittest.main()
