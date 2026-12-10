from copy import deepcopy
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from simulator.training._test_plans import TEST_SETUPS, example_plan
from simulator.training.compiler import (LEARNER_DEFAULTS, _Authoring, _concrete, _geometry, _learner,
                                         _opponents, _policy, _snapshots, _validate_bridge_opponents)
from simulator.training.contract import (FEATURES, bridge_observation_descriptor, categorical_values, fingerprint,
                                         from_legacy, project_observations, validate_contract)
from simulator.training.environment import Environment, REWARD_NAMES, ROOT, SCHEMA, SCHEMA_V2
from simulator.training.plans import (BridgeEpisodeSampler, EpisodeSampler, bridge_sampling_resident_unsupported,
                                      load_plan, plan_hash, resolve_plan, scene_key)
from simulator.training.validate_plans import main as validate_plans


class ObservationEncodingChecks(unittest.TestCase):
    def test_fixture_policy_keeps_legacy_values_dimensions_and_fingerprint(self):
        paths = [TEST_SETUPS / "policy.json"]
        self.assertTrue(paths)
        fixture = json.loads((ROOT / "contracts/policy_fixtures.json").read_text())
        from simulator.training.contract import FEATURES

        checked = 0
        for path in paths:
            raw = json.loads(path.read_text())
            if any(set(entry) - {"feature", "scale"} for entry in raw["observations"]):
                continue
            with self.subTest(path=path):
                expected = deepcopy(raw)
                for entry in expected["observations"]:
                    entry["scale"] = float(entry.get("scale", 1))
                expected["requires"] = sorted(set(expected.get("requires", [])))
                expected["observation_dim"] = len(expected["observations"])
                expected["action_names"] = [head["name"] for head in expected["actions"]]
                expected["action_sizes"] = [len(head["values"]) for head in expected["actions"]]
                self.assertEqual(_policy(raw), expected)
                old_hash = hashlib.sha256(json.dumps(expected, sort_keys=True, separators=(",", ":"),
                                                     allow_nan=False).encode()).hexdigest()
                self.assertEqual(fingerprint(raw), old_hash)
                self.assertEqual(project_observations(fixture["catalogue"], expected),
                                 [fixture["catalogue"][FEATURES.index(entry["feature"])] * entry["scale"]
                                  for entry in expected["observations"]])
                explicit = deepcopy(raw)
                for entry in explicit["observations"]:
                    entry["encoding"] = "scalar"
                self.assertEqual(fingerprint(explicit), old_hash)
                checked += 1
        self.assertGreater(checked, 0)

    def test_shared_projection_and_invalid_encoding_fixtures(self):
        fixture = json.loads((ROOT / "contracts/policy_fixtures.json").read_text())
        for sample in fixture["projection_cases"]:
            with self.subTest(sample=sample["name"]):
                parsed = _policy({**fixture["policy"], "observations": sample["observations"]})
                self.assertEqual(parsed["observation_dim"], len(sample["expected"]))
                self.assertEqual(validate_contract(parsed), parsed)
                np.testing.assert_allclose(project_observations(fixture["catalogue"], parsed),
                                           sample["expected"], atol=fixture["tolerance"], rtol=0)
        for change in fixture["invalid"]:
            raw = deepcopy(fixture["policy"])
            path = change["pointer"].strip("/").split("/")
            parent = raw
            for key in path[:-1]:
                parent = parent[int(key)] if isinstance(parent, list) else parent[key]
            parent[int(path[-1]) if isinstance(parent, list) else path[-1]] = change["value"]
            with self.subTest(change=change), self.assertRaises(ValueError):
                _policy(raw)

    def test_expansion_limits_and_stale_dimensions_are_rejected(self):
        fixture = json.loads((ROOT / "contracts/policy_fixtures.json").read_text())
        entry = {"feature": "self.weapon_slot", "encoding": "one_hot", "categories": list(range(9))}
        with self.assertRaisesRegex(ValueError, "Expanded"):
            validate_contract({**fixture["policy"], "observations": [entry] * 15})
        with self.assertRaisesRegex(ValueError, "observation_dim"):
            validate_contract({**fixture["policy"], "observations": [entry], "observation_dim": 1})
        self.assertNotEqual(fingerprint({**fixture["policy"], "observations": [entry]}),
                            fingerprint({**fixture["policy"], "observations": [
                                {**entry, "categories": list(reversed(range(9)))}]}))

    def test_bow_projection_is_seat_local_scaled_and_alias_safe(self):
        descriptors = [
            {"feature": "opponent.bow_equipped", "encoding": "one_hot", "categories": [1, 0], "scale": -2},
            {"feature": "self.bow_equipped", "encoding": "one_hot", "categories": [0, 1]},
            {"feature": "self.arrow_count_fraction", "scale": 4},
            {"feature": "self.bow_using", "encoding": "one_hot", "categories": [0, 1], "scale": 3},
            {"feature": "relative.x", "scale": -2},
            {"feature": "arrow.present", "encoding": "one_hot", "categories": [1, 0], "scale": -4},
        ]
        contract = validate_contract({
            "format": "minecraft_sim_policy", "version": 1, "minecraft": "26.3",
            "ticks_per_action": 1, "observations": descriptors,
            "requires": ["bow"],
            "actions": [{"name": "use_item", "values": [True, False]},
                        {"name": "yaw", "values": [-5, 0, 5]}],
        })
        self.assertEqual(contract["action_names"], ["use_item", "yaw"])
        for feature in ("self.bow_using", "self.bow_equipped", "opponent.bow_equipped",
                        "opponent.bow_using", "arrow.present"):
            self.assertEqual(categorical_values(feature), (0, 1))
        self.assertEqual(categorical_values("self.arrow_count_fraction"), ())

        catalogue = np.zeros((2, len(FEATURES)), dtype=np.float32)
        values = {
            "opponent.bow_equipped": [0, 1], "self.bow_equipped": [1, 0],
            "self.arrow_count_fraction": [0.5, 0], "self.bow_using": [1, 0],
            "relative.x": [0.2, -0.2], "arrow.present": [1, 0],
        }
        for feature, entries in values.items():
            catalogue[:, FEATURES.index(feature)] = entries
        projected = np.stack([project_observations(row, contract) for row in catalogue])
        np.testing.assert_allclose(projected, [
            [0, -2, 0, 1, 2, 0, 3, -0.4, -4, 0],
            [-2, 0, 1, 0, 0, 3, 0, 0.4, 0, -4],
        ])
        self.assertEqual(from_legacy(SCHEMA)["observation_dim"], 22)
        self.assertEqual(from_legacy(SCHEMA_V2)["action_names"], SCHEMA_V2["action_names"])

        invalid_ammo = deepcopy(contract)
        invalid_ammo.pop("observation_dim")
        invalid_ammo["observations"] = [{"feature": "self.arrow_count_fraction",
                                          "encoding": "one_hot", "categories": [0, 1]}]
        with self.assertRaisesRegex(ValueError, "one_hot"):
            validate_contract(invalid_ammo)
        legacy_alias = deepcopy(contract)
        legacy_alias.pop("observation_dim")
        legacy_alias.pop("action_names")
        legacy_alias.pop("action_sizes")
        legacy_alias["actions"] = [{"name": "shield", "values": [False, True]}]
        self.assertEqual(validate_contract(legacy_alias)["action_names"], ["shield"])
        conflict = deepcopy(contract)
        conflict.pop("observation_dim")
        conflict.pop("action_names")
        conflict.pop("action_sizes")
        conflict["actions"].append({"name": "shield", "values": [False, True]})
        with self.assertRaisesRegex(ValueError, "both shield and use_item"):
            validate_contract(conflict)


class SnapshotRuleChecks(unittest.TestCase):
    def test_learner_hyperparameters_validate_and_roundtrip(self):
        self.assertEqual(_learner({}), LEARNER_DEFAULTS)
        values = {"gamma": 0.9, "gae_lambda": 0.8, "clip_eps": 0.1,
                  "vf_coef": 0.25, "ent_coef": 0.02, "max_grad_norm": 1.0}
        raw = example_plan()
        raw["learner"] = values
        resolved = resolve_plan(raw)
        self.assertEqual(resolved["learner"], {**LEARNER_DEFAULTS, **values})
        self.assertEqual(resolve_plan(resolved), resolved)
        for key in values:
            for value in (True, float("nan"), float("inf"), -0.1):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    _learner({key: value})
        for key, value in (("gamma", 1.1), ("gae_lambda", 1.1), ("clip_eps", 0),
                           ("clip_eps", 1), ("max_grad_norm", 0)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                _learner({key: value})
        for key in ("gamma", "gae_lambda", "vf_coef", "ent_coef"):
            self.assertEqual(_learner({key: 0})[key], 0)

    def test_shared_plan_uses_test_owned_setup_files(self):
        raw = example_plan()
        references = [raw["environment"], raw["policy"],
                      *(suite["environment"] for suite in raw["evaluations"].values())]
        for reference in references:
            with self.subTest(reference=reference):
                self.assertTrue(Path(reference).is_relative_to(ROOT / "simulator/tests"))
                self.assertTrue(Path(reference).is_file())
        original = Path.read_text

        def read_test_file(path, *args, **kwargs):
            self.assertFalse(path.resolve().is_relative_to(ROOT / "simulator/setups"))
            return original(path, *args, **kwargs)

        with patch.object(Path, "read_text", read_test_file):
            resolve_plan(raw)

    def test_optional_combat_rewards_compile_and_stage_overrides_replace(self):
        additions = {"missed_attack": -0.1, "shield_disabled": 2.0, "win_speed": 20.0}
        scene = json.loads((ROOT / "simulator/environments/duel.json").read_text())
        arena = {"format": "minecraft_sim_arena", "version": 1, "minecraft": "26.3",
                 "name": "reward-arena", "bounds": scene["bounds"], "blocks": scene["blocks"]}
        environment = {"format": "minecraft_sim_environment", "version": 2, "minecraft": "26.3",
                       "name": "reward-duel", "arena": "arena.json",
                       "players": {"shared": {"loadout": {
                           "weapons": ["minecraft:diamond_sword", "minecraft:diamond_axe"],
                           "offhand": "minecraft:shield"}}, "overrides": scene["players"]},
                       "task": {"max_ticks": 100, "rewards": additions}}
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for name, value in (("arena.json", arena), ("environment.json", environment),
                                ("policy.json", from_legacy(SCHEMA_V2))):
                (base / name).write_text(json.dumps(value), encoding="utf-8")
            raw = example_plan()
            raw.update(environment="environment.json", policy="policy.json")
            raw["evaluations"]["held_out_combat"]["environment"] = "environment.json"
            resolved = resolve_plan(raw, base_dir=base)
            for name, value in additions.items():
                self.assertEqual(resolved["stages"][0]["rewards"]["weights"][name], 0.0)
                self.assertEqual(resolved["stages"][1]["rewards"]["weights"][name], value)
                self.assertEqual(resolved["evaluations"]["held_out_combat"]["rewards"]["weights"][name], value)
            self.assertEqual(resolve_plan(resolved), resolved)
            raw["stages"][0]["task_override"]["rewards"] = additions
            weights = resolve_plan(raw, base_dir=base)["stages"][0]["rewards"]["weights"]
            for name, value in additions.items():
                self.assertEqual(weights[name], value)
            self.assertEqual(weights["good_aim"], 0.0)

    def test_snapshot_rules_and_frozen_opponent_validation(self):
        names = set()
        _snapshots([{"name": "stage-100", "at_updates": 100}], names)
        _snapshots([{"name": "final", "on_completion": True}], names)
        _snapshots([{"name": "initial", "at_updates": 0}], names)
        self.assertEqual(names, {"stage-100", "final", "initial"})
        definition = {"past": {"type": "frozen_self_play", "every_updates": 100}}
        self.assertEqual(_opponents(definition, Path.cwd()), definition)
        invalid = [None, {}, [{"name": "../outside", "at_updates": 1}],
                   [{"name": "stage-100", "at_updates": 1}],
                   [{"name": "negative", "at_updates": -1}],
                   [{"name": "boolean", "at_updates": True}],
                   [{"name": "no", "on_completion": False}],
                   [{"name": "both", "at_updates": 1, "on_completion": True}],
                   [{"name": "none"}]]
        for rules in invalid:
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                _snapshots(rules, names.copy())
        for interval in (None, True, 0, -1, 1.5):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                _opponents({"past": {"type": "frozen_self_play", "every_updates": interval}}, Path.cwd())


class ExperimentChecks(unittest.TestCase):
    def setUp(self):
        self.directory = ROOT / "simulator/training/runs" / f"test-experiments-{uuid4().hex}"
        self.directory.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.directory)
        for name in ("arenas", "environments", "policies", "curricula"):
            (self.directory / name).mkdir()
        self.arena_path = self.directory / "arenas/flat.json"
        self.environment_path = self.directory / "environments/duel.json"
        self.policy_path = self.directory / "policies/combat.json"
        self.plan_path = self.directory / "curricula/train.json"
        self.arena = json.loads((TEST_SETUPS / "arena.json").read_text())
        self.environment = json.loads((TEST_SETUPS / "environment.json").read_text())
        self.policy = json.loads((TEST_SETUPS / "policy.json").read_text())
        self.raw = example_plan()
        self.environment["arena"] = "../arenas/flat.json"
        self.raw["environment"] = "../environments/duel.json"
        self.raw["policy"] = "../policies/combat.json"
        for suite in self.raw["evaluations"].values():
            suite["environment"] = "../environments/duel.json"
        self.write()

    def write(self):
        for path, value in ((self.arena_path, self.arena), (self.environment_path, self.environment),
                            (self.policy_path, self.policy), (self.plan_path, self.raw)):
            path.write_text(json.dumps(value), encoding="utf-8")

    def resolve(self):
        return resolve_plan(self.raw, base_dir=self.plan_path.parent)

    def bridge_setup(self):
        self.environment.pop("spawns")
        self.environment.pop("equipment")
        self.environment["task"]["rewards"] = {}
        self.raw["opponents"].pop("fighter")
        self.raw["mixtures"] = {"target": self.raw["mixtures"]["target"]}
        self.raw["stages"] = [{"name": "bridge", "opponents": "target", "advance": {"updates": 1}}]
        self.raw["evaluations"] = {}
        bridge = {"mode": {"name": "bridge", "version": 1},
                  "goals": [{"min": [-6, 1, -1], "max": [-5, 3, 1]},
                            {"min": [5, 1, -1], "max": [6, 3, 1]}],
                  "void_y": 0, "match": {"goals_to_win": 2, "max_ticks": 100,
                  "cage_ticks": 0, "persist_blocks_on_goal": True, "arrow_refill_ticks": 0},
                  "task_rewards": {"score": 2, "win": 5, "loss": -3}}
        self.environment["bridge"] = bridge
        self.write()
        return bridge

    def test_fixed_bridge_scenario_roundtrip(self):
        bridge = self.bridge_setup()
        resolved = self.resolve()
        self.assertEqual(resolved["scenario"]["bridge"], bridge)
        self.assertNotIn("bridge", resolved["scenario"]["arenas"][0]["environment"])
        self.assertEqual(resolve_plan(resolved), resolved)
        sampler = EpisodeSampler(resolved["scenario"], 1, 42)
        self.assertEqual(sampler.scenario["bridge"], bridge)
        sampler.configure(resolved["scenario"])
        changed = deepcopy(resolved["scenario"])
        changed["bridge"]["match"]["cage_ticks"] = 1
        with self.assertRaisesRegex(ValueError, "new sampler"):
            sampler.configure(changed)
        self.environment["spawns"] = {"sample": "episode"}
        self.write()
        self.assertEqual(self.resolve()["scenario"]["spawns"], {"sample": "episode"})

    def test_arena_bridge_layout_supplies_spawns_and_goals(self):
        bridge = deepcopy(self.bridge_setup())
        self.arena["bridge_layout"] = {
            "spawns": [{"position": [-2, 1, 0], "yaw": -90},
                       {"position": [2, 1, 0], "yaw": 90}],
            "goals": bridge["goals"], "void_y": bridge["void_y"],
        }
        self.environment["players"]["overrides"] = [{"yaw": -45}, {}]
        self.environment["bridge"].pop("goals")
        self.environment["bridge"].pop("void_y")
        self.write()
        resolved = self.resolve()
        self.assertEqual(resolved["scenario"]["bridge"]["goals"], bridge["goals"])
        self.assertEqual(resolved["scenario"]["bridge"]["void_y"], bridge["void_y"])
        players = resolved["scenario"]["arenas"][0]["environment"]["players"]
        self.assertEqual([player["position"] for player in players], [[-2, 1, 0], [2, 1, 0]])
        self.assertEqual([player["yaw"] for player in players], [-45, 90])
        self.assertEqual(resolve_plan(resolved), resolved)
        self.environment["players"]["shared"]["pitch"] = 12
        self.arena["bridge_layout"]["spawns"][1]["pitch"] = 4
        self.write()
        players = self.resolve()["scenario"]["arenas"][0]["environment"]["players"]
        self.assertEqual([player["pitch"] for player in players], [12, 12])

    def test_arena_bridge_building_layout_merges_with_environment_rules(self):
        bridge = self.bridge_setup()
        self.environment["players"]["shared"]["loadout"].update(weapons=["minecraft:iron_sword"])
        kit = {"slots": ["sword", "pickaxe", "blocks", "golden_apple", *(["empty"] * 5)],
               "blocks": 64, "golden_apples": 2}
        bridge["kits"] = [deepcopy(kit), deepcopy(kit)]
        bridge["building"] = {"block_range": 4.5, "entity_range": 3, "hardness": 0.8,
                              "mining_speed": 1, "correct_tool": True}
        zones = [{"min": [-6, 1, -6], "max": [7, 4, 7]}]
        self.arena["bridge_layout"] = {"building": {"zones": zones}}
        self.policy["observations"] = [{"feature": "self.health_fraction"}]
        self.write()
        building = self.resolve()["scenario"]["bridge"]["building"]
        self.assertEqual(building["zones"], zones)
        self.assertEqual(building["block_range"], 4.5)
        override = [{"min": [-5, 1, -5], "max": [6, 4, 6]}]
        bridge["building"]["zones"] = override
        self.write()
        self.assertEqual(self.resolve()["scenario"]["bridge"]["building"]["zones"], override)
        self.arena["bridge_layout"]["building"]["block_range"] = 2
        self.write()
        with self.assertRaisesRegex(ValueError, "arena Bridge building layout"):
            self.resolve()

    def test_arena_bridge_generation_bounds_merge_with_environment_patterns(self):
        bridge = self.bridge_setup()
        self.arena["bounds"] = {"min": [-3, 0, -6], "size": [7, 4, 12]}
        self.arena["blocks"] = [{"from": [0, 0, -6], "to": [0, 0, 5], "block": "minecraft:stone"}]
        self.arena["bridge_layout"] = {
            "spawns": [{"position": [0.5, 1, -4.5]}, {"position": [0.5, 1, 3.5]}],
            "goals": [{"min": [0, 1, -6], "max": [1, 3, -5]},
                      {"min": [0, 1, 4], "max": [1, 3, 5]}],
            "void_y": -1,
            "building": {"zones": [{"min": [-3, 0, -3], "max": [4, 4, 3]}]},
            "terrain_generation": {"bridge": {"min": [0, 0, -3], "max": [1, 1, 3]}},
        }
        for field in ("goals", "void_y"):
            bridge.pop(field)
        self.environment["players"]["overrides"] = [{}, {}]
        self.environment["players"]["shared"]["loadout"].update(weapons=["minecraft:iron_sword"])
        kit = {"slots": ["sword", "blocks", *(["empty"] * 7)], "blocks": 64, "golden_apples": 0}
        bridge["kits"] = [deepcopy(kit), deepcopy(kit)]
        bridge["building"] = {"block_range": 4.5, "entity_range": 3, "hardness": 0.8,
                              "mining_speed": 1, "correct_tool": True}
        bridge["terrain_generation"] = {"patterns": [{"type": "constant", "location": "top",
                                                       "value": 2, "percent": 1}]}
        self.policy["observations"] = [{"feature": "self.health_fraction"}]
        self.write()
        generation = self.resolve()["scenario"]["bridge"]["terrain_generation"]
        self.assertEqual(generation["bridge"], self.arena["bridge_layout"]["terrain_generation"]["bridge"])
        self.assertEqual(generation["patterns"], bridge["terrain_generation"]["patterns"])
        self.arena["bridge_layout"]["terrain_generation"]["bridge"]["max"][2] = 5
        self.write()
        with self.assertRaises(ValueError):
            self.resolve()

    def test_weighted_arena_authoring_and_world_assignments(self):
        other = deepcopy(self.arena)
        other["name"] = "other-arena"
        other["blocks"].append({"from": [0, 1, 4], "to": [0, 1, 4], "block": "minecraft:stone"})
        (self.arena_path.parent / "other.json").write_text(json.dumps(other), encoding="utf-8")
        self.environment.pop("arena")
        self.environment["arenas"] = [{"path": "../arenas/flat.json", "weight": 3},
                                      {"path": "../arenas/other.json"}]
        self.raw["stages"][0]["task_override"] = {"max_ticks": 123}
        self.write()
        resolved = self.resolve()
        stage = resolved["stages"][0]
        arenas = stage["scenario"]["arenas"]
        self.assertEqual(stage["arena_names"], [self.arena["name"], other["name"]])
        self.assertEqual([arena["weight"] for arena in arenas], [3, 1])
        self.assertEqual([arena["environment"]["max_ticks"] for arena in arenas], [123, 123])
        self.assertNotEqual(arenas[0]["environment"]["blocks"], arenas[1]["environment"]["blocks"])
        self.assertEqual(resolve_plan(resolved), resolved)
        sampler = EpisodeSampler(stage["scenario"], 128, 42)
        assignments = sampler.arenas[:]
        self.assertEqual(assignments, EpisodeSampler(stage["scenario"], 128, 42).arenas)
        self.assertEqual(set(assignments), {0, 1})
        for world in range(128):
            sampler.players(world)
            sampler.players(world)
        self.assertEqual(sampler.arenas, assignments)
        restored = EpisodeSampler(stage["scenario"], 128, 99)
        restored.load_state_dict(sampler.state_dict())
        self.assertEqual(restored.arenas, assignments)
        from simulator.training.research import requires_new_worlds
        self.assertTrue(requires_new_worlds(stage["scenario"], deepcopy(stage["scenario"])))
        from simulator.training.research import resident_unsupported
        self.assertIn("multiple arenas", resident_unsupported(resolved, "cuda"))

    def test_weighted_arena_authoring_rejects_invalid_entries(self):
        self.environment.pop("arena")
        invalid = [[], [{"path": "../arenas/flat.json", "weight": -1}],
                   [{"path": "../arenas/flat.json", "weight": 0}],
                   [{"path": "../arenas/flat.json", "weight": True}],
                   [{"path": "../arenas/flat.json", "weight": float("inf")}],
                   [{"path": "../arenas/flat.json", "unexpected": 1}], [{}]]
        for entries in invalid:
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                self.environment["arenas"] = entries
                self.write()
                self.resolve()
        self.environment["arena"] = "../arenas/flat.json"
        self.environment["arenas"] = [{"path": "../arenas/flat.json"}]
        self.write()
        with self.assertRaises(ValueError):
            self.resolve()

    def test_weighted_bridge_arenas_resolve_and_validate_each_layout(self):
        self.bridge_setup()
        self.arena["bridge_layout"] = {"goals": self.environment["bridge"].pop("goals"), "void_y": 0}
        other = deepcopy(self.arena)
        other["name"] = "other-arena"
        other["bridge_layout"]["goals"][0]["min"][0] += 0.25
        (self.arena_path.parent / "other.json").write_text(json.dumps(other), encoding="utf-8")
        self.environment.pop("arena")
        self.environment["arenas"] = [{"path": "../arenas/flat.json"},
                                      {"path": "../arenas/other.json"}]
        self.write()
        resolved = self.resolve()
        arenas = resolved["scenario"]["arenas"]
        self.assertNotEqual(arenas[0]["bridge"]["goals"], arenas[1]["bridge"]["goals"])
        self.assertEqual(resolve_plan(resolved), resolved)
        other["bridge_layout"]["goals"][0]["min"][0] = -100
        self.environment["arenas"][1]["weight"] = 0
        self.write()
        (self.arena_path.parent / "other.json").write_text(json.dumps(other), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.resolve()

    def test_bridge_sampling_preparation_is_world_isolated_and_checkpointed(self):
        from simulator.training.bridge import validate_bridge

        self.bridge_setup()
        scenario = self.resolve()["scenario"]
        scenario["spawns"] = {
            "sample": "episode", "region": {"min": [-5.5, 1, -3], "max": [5.5, 1, 3]},
            "minimum_separation": 1, "yaw": {"uniform": [-180, 180]},
        }
        scenario["equipment"] = {
            "sample": "world", "players": "independent", "loadout": {
                "offhand": {"choices": [{"value": "minecraft:shield"}, {"value": "minecraft:air"}]},
            },
        }
        first = BridgeEpisodeSampler(scenario, 2, 42)
        other = BridgeEpisodeSampler(scenario, 2, 42)
        self.assertEqual(first.players(1), other.players(1))
        first.players(0)
        first.players(0)
        self.assertEqual(first.players(1), other.players(1))
        saved = first.state_dict()
        clone = BridgeEpisodeSampler(scenario, 2, 999)
        clone.load_state_dict(saved)
        for world in (1, 0, 0, 1):
            players = first.players(world)
            self.assertEqual(players, clone.players(world))
            scene = {**scenario["arenas"][0]["environment"], "players": players}
            validate_bridge(scenario["bridge"], scene)
        self.assertEqual(first.state_dict(), clone.state_dict())
        saved["bridge_sampling"]["version"] = True
        with self.assertRaisesRegex(ValueError, "checkpoint identity"):
            clone.load_state_dict(saved)
        changed = deepcopy(scenario)
        changed["bridge"]["match"]["cage_ticks"] = 1
        with self.assertRaisesRegex(ValueError, "checkpoint identity"):
            BridgeEpisodeSampler(changed, 2, 42).load_state_dict(first.state_dict())
        with self.assertRaisesRegex(ValueError, "world index"):
            first.players(-1)
        self.assertIsNone(bridge_sampling_resident_unsupported(self.resolve()["scenario"]))
        self.assertIn("fixed spawns and equipment", bridge_sampling_resident_unsupported(scenario))
        with self.assertRaisesRegex(ValueError, "without spawn or equipment sampling"):
            EpisodeSampler(scenario, 2, 42)
        resolved = self.resolve()
        resolved.pop("scenario")
        resolved["stages"][0]["scenario"] = scenario
        self.assertEqual(resolve_plan(resolved)["stages"][0]["scenario"], scenario)

    def test_bridge_sampling_rejects_goal_and_unsupported_or_blocked_spawns(self):
        self.bridge_setup()
        scenario = self.resolve()["scenario"]
        for region in (
            {"min": [-5.8, 1, -0.5], "max": [-5.2, 1, 0.5]},
            {"min": [-2, 2, -2], "max": [2, 2, 2]},
            {"min": [7, 1, -2], "max": [7, 1, 2]},
        ):
            scenario["spawns"] = {"sample": "episode", "region": region}
            sampler = BridgeEpisodeSampler(scenario, 1, 42)
            counters = {}
            with self.subTest(region=region), self.assertRaisesRegex(ValueError, "corner fallback.*world 0"):
                sampler.players(0, counters)
            self.assertEqual(counters["spawn_attempts"], 256)
            self.assertEqual(counters["spawn_fallbacks"], 1)

    def test_bridge_sampling_corner_fallback_and_world_cache(self):
        self.bridge_setup()
        scenario = self.resolve()["scenario"]
        scenario["spawns"] = {
            "sample": "world", "region": {"min": [-0.1, 1, -1.3], "max": [0.1, 1, 1.3]},
            "minimum_separation": math.sqrt(0.2**2 + 2.6**2),
        }
        first = BridgeEpisodeSampler(scenario, 1, 42)
        clone = BridgeEpisodeSampler(scenario, 1, 42)
        counters = {}
        players = first.players(0, counters)
        self.assertEqual(counters["spawn_fallbacks"], 1)
        self.assertEqual(players, clone.players(0))
        self.assertEqual(players, first.players(0))
        self.assertEqual(first.state_dict(), clone.state_dict())

    def test_bridge_sampling_validates_all_equipment_choices_against_both_kits(self):
        bridge = self.bridge_setup()
        self.environment["players"]["shared"]["loadout"].update(
            weapons=["minecraft:iron_sword", "minecraft:bow"], arrows=1)
        bridge["match"]["arrow_refill_ticks"] = 80
        kit = {"slots": ["sword", "bow", *(["empty"] * 7)], "blocks": 0, "golden_apples": 0}
        bridge["kits"] = [deepcopy(kit), deepcopy(kit)]
        self.write()
        scenario = self.resolve()["scenario"]
        scenario["equipment"] = {"sample": "episode", "players": "independent", "loadout": {
            "weapons": [{"choices": [{"value": "minecraft:iron_sword"},
                                      {"value": "minecraft:diamond_sword"}]}, "minecraft:bow"],
            "arrows": {"choices": [{"value": 0}, {"value": 3}]},
        }}
        sampler = BridgeEpisodeSampler(scenario, 4, 123)
        for world in range(4):
            for player in sampler.players(world):
                self.assertIn(player["loadout"]["weapons"][0], ("minecraft:iron_sword", "minecraft:diamond_sword"))
                self.assertEqual(player["loadout"]["weapons"][1], "minecraft:bow")
        weighted = deepcopy(scenario)
        weighted["arenas"][0]["bridge"] = deepcopy(weighted["bridge"])
        second = deepcopy(weighted["arenas"][0])
        for index in range(2):
            second["bridge"]["kits"][index]["slots"][:2] = ["bow", "sword"]
            second["environment"]["players"][index]["loadout"]["weapons"][:2] = [
                "minecraft:bow", "minecraft:iron_sword"]
        weighted["arenas"].append(second)
        with self.assertRaisesRegex(ValueError, "kit slot disagrees"):
            BridgeEpisodeSampler(weighted, 1, 123)
        invalid = deepcopy(scenario)
        invalid["equipment"]["loadout"]["weapons"][0]["choices"].append({"value": "minecraft:iron_axe"})
        with self.assertRaisesRegex(ValueError, "kit slot disagrees"):
            BridgeEpisodeSampler(invalid, 1, 123)
        invalid = deepcopy(scenario)
        invalid["bridge"]["kits"][1]["slots"][:2] = ["bow", "sword"]
        invalid["arenas"][0]["environment"]["players"][1]["loadout"]["weapons"][:2] = [
            "minecraft:bow", "minecraft:iron_sword"]
        with self.assertRaisesRegex(ValueError, "kit slot disagrees"):
            BridgeEpisodeSampler(invalid, 1, 123)

    def test_bridge_sampling_avoids_potential_generated_terrain(self):
        environment = ROOT / "simulator/setups/environments/bridge/progression-narrow-generated.json"
        scenario = _Authoring(ROOT).environment(str(environment))["scenario"]
        scenario["spawns"] = {"sample": "episode", "region": {
            "min": [0.2, 1, -6], "max": [0.8, 1, 6]}, "minimum_separation": 1}
        sampler = BridgeEpisodeSampler(scenario, 1, 11)
        for _ in range(6):
            for player in sampler.players(0):
                self.assertGreaterEqual(player["position"][0], 0.3)
                self.assertLessEqual(player["position"][0], 0.7)

    def test_bridge_preparation_checks_opponent_sampling_compatibility(self):
        self.bridge_setup()
        resolved = self.resolve()
        scenario = deepcopy(resolved["scenario"])
        policy = resolved["policy"]
        opponents = resolved["opponents"]
        scenario["equipment"] = {"loadout": {"selected": {"choices": [{"value": 0}, {"value": 1}]}}}
        with self.assertRaisesRegex(ValueError, "sampled initial weapon slot 0"):
            _validate_bridge_opponents(policy, scenario, opponents)
        scenario.pop("equipment")
        scenario["spawns"] = {"sample": "episode", "yaw": 0}
        with self.assertRaisesRegex(ValueError, "sampled spawn positions or yaw"):
            _validate_bridge_opponents(policy, scenario, {
                "lane": {"type": "scripted", "controller": "bridge_fixed_lane"}})

    def test_bridge_opponents_validate_every_arena(self):
        self.bridge_setup()
        resolved = self.resolve()
        scenario = deepcopy(resolved["scenario"])
        scenario["arenas"].append(deepcopy(scenario["arenas"][0]))
        scenario["arenas"][1]["environment"]["players"][0]["loadout"]["selected"] = 1
        with self.assertRaisesRegex(ValueError, "initial weapon slot 0"):
            _validate_bridge_opponents(resolved["policy"], scenario, resolved["opponents"])

    def test_bridge_spawn_aabb_must_be_inside_all_bounds(self):
        from simulator.training.bridge import validate_bridge

        self.bridge_setup()
        scenario = self.resolve()["scenario"]
        scene = deepcopy(scenario["arenas"][0]["environment"])
        scene["blocks"] = [{"from": [-7, 0, -7], "to": [12, 0, 7], "block": "minecraft:stone"}]
        scene["players"][0]["position"] = [8.5, 1, 0]
        with self.assertRaisesRegex(ValueError, "inside bounds"):
            validate_bridge(scenario["bridge"], scene)

    def test_structured_bridge_plan_roundtrip_and_rejections(self):
        self.bridge_setup()
        scalar = self.resolve()
        self.assertNotIn("bridge_observation", scalar)
        self.assertEqual(plan_hash(scalar), plan_hash(resolve_plan(scalar)))
        descriptor = bridge_observation_descriptor()
        self.raw["bridge_observation"] = descriptor
        resolved = self.resolve()
        self.assertEqual(resolved["bridge_observation"], descriptor)
        self.assertEqual(resolve_plan(resolved), resolved)
        self.assertNotEqual(plan_hash(resolved), plan_hash(scalar))
        mixed = deepcopy(resolved)
        mixed["stages"].append(deepcopy(mixed["stages"][0]))
        mixed["stages"][1]["name"] = "duel"
        mixed["stages"][1]["scenario"].pop("bridge")
        with self.assertRaisesRegex(ValueError, "Bridge stages and evaluations only"):
            resolve_plan(mixed)
        for invalid in (None, {}, {**descriptor, "version": True}, {**descriptor, "version": 2},
                        {**descriptor, "extra": 1}, {**descriptor, "voxel_shape": [5, 9, 8]},
                        {**descriptor, "native_capabilities": {**descriptor["native_capabilities"], "extra": 1}}):
            for source in (self.raw, resolved):
                with self.subTest(invalid=invalid, format=source["format"]), self.assertRaisesRegex(ValueError, "descriptor"):
                    resolve_plan({**source, "bridge_observation": invalid}, base_dir=self.plan_path.parent)
        for opponent in ({"type": "self_play"}, {"type": "frozen_self_play", "every_updates": 1}):
            candidate = deepcopy(self.raw)
            candidate["opponents"]["other"] = opponent
            self.assertEqual(resolve_plan(candidate, base_dir=self.plan_path.parent)["opponents"]["other"], opponent)
        candidate = deepcopy(self.raw)
        candidate["opponents"].update(current={"type": "self_play"},
                                      past={"type": "frozen_self_play", "every_updates": 1})
        candidate["mixtures"]["target"].extend([{"id": "current", "weight": 1}, {"id": "past", "weight": 1}])
        mixed = resolve_plan(candidate, base_dir=self.plan_path.parent)
        self.assertEqual({entry["id"] for entry in mixed["stages"][0]["opponents"]},
                         {"stationary", "current", "past"})
        self.assertEqual(resolve_plan(mixed), mixed)
        with self.assertRaises(FileNotFoundError):
            resolve_plan({**self.raw, "opponents": {"stationary": {"type": "checkpoint", "path": "missing.pt"}}},
                         base_dir=self.plan_path.parent)
        for opponent in ({"type": "scripted", "controller": "basic_melee"},
                         {"type": "scripted", "controller": "stationary_target", "options": {"x": 1}}):
            with self.subTest(opponent=opponent), self.assertRaisesRegex(ValueError, "supports self-play"):
                resolve_plan({**self.raw, "opponents": {"stationary": opponent}}, base_dir=self.plan_path.parent)

    def test_bridge_rejects_invalid_configuration_and_spawns(self):
        bridge = self.bridge_setup()
        resolved = self.resolve()
        mutations = [
            lambda value: value.update(mode={"name": "bridge", "version": True}),
            lambda value: value.update(kits=[]),
            lambda value: value.update(building={}),
            lambda value: value.pop("goals"),
            lambda value: value.update(void_y=float("nan")),
            lambda value: value.update(goals=[]),
            lambda value: value["goals"][0].update(min=[-8, 1, -1]),
            lambda value: value["goals"][0].update(max=[-6, 3, 1]),
            lambda value: value["goals"][0].update(min=[-6, 0, -1]),
            lambda value: value["goals"][0].update(min=[-6, -1, -1]),
            lambda value: value["goals"].__setitem__(1, deepcopy(value["goals"][0])),
            lambda value: value["match"].update(goals_to_win=0),
            lambda value: value["match"].update(max_ticks=1000001),
            lambda value: value["match"].update(cage_ticks=True),
            lambda value: value["match"].update(persist_blocks_on_goal=1),
            lambda value: value["match"].update(arrow_refill_ticks=1),
            lambda value: value["task_rewards"].update(score=float("inf")),
            lambda value: value["task_rewards"].update(draw=float("inf")),
            lambda value: value["task_rewards"].update(draw=True),
            lambda value: value["task_rewards"].update(score=True),
            lambda value: value["task_rewards"].update(score=3.4028234663852886e38,
                                                        win=3.4028234663852886e38),
            lambda value: value["task_rewards"].pop("loss"),
            lambda value: value["goals"][0].update(min=[-3, 1, -1], max=[-1, 3, 1]),
        ]
        for index, mutate in enumerate(mutations):
            self.environment["bridge"] = deepcopy(bridge)
            mutate(self.environment["bridge"])
            self.write()
            with self.subTest(case=index), self.assertRaises(ValueError):
                self.resolve()
        self.environment["bridge"] = deepcopy(bridge)
        for position in ([-2, 0.5, 0], [-2, 2, 0], [-2, 3, 0]):
            self.environment["players"]["overrides"][0]["position"] = position
            self.write()
            with self.subTest(position=position), self.assertRaises(ValueError):
                self.resolve()
        self.assertEqual(resolve_plan(resolved), resolved)

    def test_bridge_accepts_goal_boundaries_and_matching_bow_refill(self):
        bridge = self.bridge_setup()
        bridge["goals"] = [{"min": [-6, 1, -6], "max": [-5, 3, -5]},
                           {"min": [-5, 1, -6], "max": [-4, 3, -5]}]
        bridge["match"]["arrow_refill_ticks"] = 80
        self.environment["players"]["shared"]["loadout"].update(
            weapons=["minecraft:iron_sword", "minecraft:bow"], arrows=1)
        self.write()
        resolved = self.resolve()
        self.assertEqual(resolved["scenario"]["bridge"], bridge)
        self.assertEqual(resolve_plan(resolved), resolved)
        self.environment["players"]["overrides"][0]["loadout"] = {
            "weapons": ["minecraft:iron_sword"], "arrows": 0}
        self.write()
        with self.assertRaisesRegex(ValueError, "bow for both players"):
            self.resolve()

    def test_bridge_explicit_kits_match_loadouts_and_observations(self):
        bridge = self.bridge_setup()
        self.environment["players"]["shared"]["loadout"].update(
            weapons=["minecraft:iron_sword", "minecraft:bow"], arrows=1)
        bridge["match"]["arrow_refill_ticks"] = 80
        kit = {"slots": ["sword", "bow", "pickaxe", "blocks", "golden_apple", *(["empty"] * 4)],
               "blocks": 64, "golden_apples": 2}
        bridge["kits"] = [deepcopy(kit), deepcopy(kit)]
        self.policy["observations"] = [{"feature": "self.health_fraction"}]
        self.write()
        resolved = self.resolve()
        self.assertEqual(resolved["scenario"]["bridge"], bridge)
        self.assertEqual(resolve_plan(resolved), resolved)
        for change in (
            lambda value: value["kits"].pop(),
            lambda value: value["kits"][0]["slots"].pop(),
            lambda value: value["kits"][0]["slots"].__setitem__(2, "axe"),
            lambda value: value["kits"][0]["slots"].__setitem__(2, "sword"),
            lambda value: value["kits"][0]["slots"].__setitem__(0, "empty"),
            lambda value: value["kits"][0]["slots"].__setitem__(1, "sword"),
            lambda value: value["kits"][0].update(blocks=True),
            lambda value: value["kits"][0].update(golden_apples=65),
            lambda value: value["kits"][0]["slots"].__setitem__(3, "empty"),
        ):
            changed = deepcopy(resolved)
            changed.pop("scenario")
            change(changed["stages"][0]["scenario"]["bridge"])
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve_plan(changed)
            self.environment["bridge"] = deepcopy(bridge)
            change(self.environment["bridge"])
            self.write()
            with self.subTest(authored_change=change), self.assertRaises(ValueError):
                self.resolve()
        self.environment["bridge"] = bridge
        self.write()
        for feature in ("self.attack_charge", "self.weapon_damage_fraction",
                        "opponent.weapon_damage_fraction", "self.weapon_speed_fraction",
                        "opponent.weapon_speed_fraction"):
            changed = deepcopy(resolved)
            changed["policy"]["observations"][0]["feature"] = feature
            with self.subTest(feature=feature):
                self.assertEqual(resolve_plan(changed)["policy"]["observations"][0]["feature"], feature)
        changed = deepcopy(resolved)
        changed["policy"]["observations"][0]["feature"] = "self.weapon_slot_2.present"
        with self.assertRaisesRegex(ValueError, "reserved kit"):
            resolve_plan(changed)

    def test_bridge_building_parameters_and_zones(self):
        bridge = self.bridge_setup()
        self.environment["players"]["shared"]["loadout"].update(weapons=["minecraft:iron_sword"])
        kit = {"slots": ["sword", "pickaxe", "blocks", "golden_apple", *(["empty"] * 5)],
               "blocks": 64, "golden_apples": 2}
        bridge["kits"] = [deepcopy(kit), deepcopy(kit)]
        bridge["building"] = {"zones": [{"min": [-7, 0, -7], "max": [8, 4, 8]}],
                              "block_range": 64, "entity_range": 0, "hardness": 0.8,
                              "mining_speed": 1, "correct_tool": True}
        self.policy["observations"] = [{"feature": "self.health_fraction"}]
        self.write()
        resolved = self.resolve()
        self.assertEqual(resolved["scenario"]["bridge"], bridge)
        self.assertEqual(resolve_plan(resolved), resolved)
        changes = (
            lambda value: value.pop("kits"),
            lambda value: value["building"].update(zones=[]),
            lambda value: value["building"].update(zones=value["building"]["zones"] * 9),
            lambda value: value["building"]["zones"][0].update(min=[-7.01, 0, -7]),
            lambda value: value["building"]["zones"][0].update(max=[8, 4.01, 8]),
            lambda value: value["building"]["zones"][0].update(max=[-7, 4, 8]),
            lambda value: value["building"]["zones"][0].update(min=[0, float("nan"), 0]),
            lambda value: value["building"].update(block_range=0),
            lambda value: value["building"].update(block_range=64.01),
            lambda value: value["building"].update(entity_range=-1),
            lambda value: value["building"].update(entity_range=True),
            lambda value: value["building"].update(hardness=1e-50),
            lambda value: value["building"].update(mining_speed=1e39),
            lambda value: value["building"].update(correct_tool=1),
            lambda value: value["building"].update(extra=1),
        )
        for change in changes:
            changed = deepcopy(resolved)
            changed.pop("scenario")
            change(changed["stages"][0]["scenario"]["bridge"])
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve_plan(changed)
            self.environment["bridge"] = deepcopy(bridge)
            change(self.environment["bridge"])
            self.write()
            with self.subTest(authored_change=change), self.assertRaises(ValueError):
                self.resolve()
        self.environment["bridge"] = bridge
        bridge["building"]["zones"] = [{"min": [-6.5, 0.25, -6.5], "max": [6.5, 3.75, 6.5]}] * 8
        self.write()
        self.assertEqual(self.resolve()["scenario"]["bridge"], bridge)

    @unittest.skipUnless(os.environ.get("MCSIM_TEST_CPU_LIBRARY"), "No explicit CPU library selected")
    def test_bridge_authored_kit_controls_reach_native_cpu(self):
        bridge = self.bridge_setup()
        self.environment["players"]["shared"]["loadout"].update(
            weapons=["minecraft:iron_sword", "minecraft:bow"], arrows=0, offhand="minecraft:air")
        bridge["match"]["arrow_refill_ticks"] = 3
        kit = {"slots": ["sword", "bow", "pickaxe", "blocks", "golden_apple", *(["empty"] * 4)],
               "blocks": 64, "golden_apples": 1}
        bridge["kits"] = [deepcopy(kit), deepcopy(kit)]
        bridge["building"] = {"zones": [{"min": [-6, 1, -6], "max": [7, 4, 7]}],
                              "block_range": 4.5, "entity_range": 3,
                              "hardness": 1, "mining_speed": 3, "correct_tool": True}
        self.arena["blocks"].append({"from": [0, 2, 0], "to": [0, 2, 0], "block": "minecraft:stone"})
        self.policy["observations"] = [{"feature": "self.health_fraction"}]
        next(action for action in self.policy["actions"] if action["name"] == "shield")["name"] = "use_item"
        self.raw["stages"][0]["controls"] = {"fixed": {"use_item": True}}
        self.write()
        resolved = self.resolve()
        self.assertEqual(resolved["stages"][0]["controls"]["fixed"]["use_item"], True)
        invalid = deepcopy(resolved)
        invalid["stages"][0]["controls"]["fixed"]["use_item"] = 1
        with self.assertRaisesRegex(ValueError, "no semantic choice"):
            resolve_plan(invalid)
        scene = resolved["scenario"]["arenas"][0]["environment"]
        scene_path = self.directory / "scene.json"
        scene_path.write_text(json.dumps(scene))
        policy = resolved["policy"]
        with Environment(environments=1, device="cpu", environment=scene_path,
                         library=os.environ["MCSIM_TEST_CPU_LIBRARY"], contract=policy, bridge=bridge) as environment:
            actions = np.zeros((1, 2, len(policy["actions"])), dtype=np.int32)
            for index, head in enumerate(policy["actions"]):
                value = ("neutral" if head["name"] == "movement" else
                         0 if head["name"] in ("yaw", "pitch") else False)
                if head["name"] == "weapon":
                    value = 0
                actions[:, :, index] = head["values"].index(value)
            heads = {head["name"]: (index, head["values"]) for index, head in enumerate(policy["actions"])}
            weapon, weapon_values = heads["weapon"]
            use, use_values = heads["use_item"]
            attack, attack_values = heads["attack"]
            actions[0, 0, weapon] = weapon_values.index(3)
            actions[0, 0, use] = use_values.index(True)
            environment.step(actions)
            self.assertEqual(environment.bridge_state()[0]["placed"], [True, False])
            self.assertEqual(environment.bridge_kits(0)[0]["blocks"], 63)
            actions[0, 0, weapon] = weapon_values.index(2)
            actions[0, 0, use] = use_values.index(False)
            actions[0, 0, attack] = attack_values.index(True)
            mining_seen = False
            for _ in range(20):
                environment.step(actions)
                state = environment.actor_task_state()[0, 0]
                self.assertAlmostEqual(state[6], environment.bridge_kits(0)[0]["break_progress"])
                self.assertAlmostEqual(environment.item_progress()[0, 0, 1], state[6])
                mining_seen |= state[6] > 0
                if environment.bridge_state()[0]["broke"][0]:
                    break
            self.assertTrue(mining_seen)
            self.assertEqual(environment.bridge_state()[0]["broke"], [True, False])
            self.assertEqual(environment.actor_task_state()[0, 0, 8], 5)
            actions[:, :, weapon] = weapon_values.index(4)
            actions[:, :, use] = use_values.index(True)
            actions[:, :, attack] = attack_values.index(False)
            environment.step(actions)
            np.testing.assert_array_equal(environment.actor_task_state()[0, :, 5], [31, 31])
            np.testing.assert_allclose(environment.item_progress()[0, :, 0], [1/32, 1/32])
            for _ in range(39):
                environment.step(actions)
            for player in range(2):
                state = environment.bridge_kits(player)[0]
                self.assertEqual(state["selected_slot"], 4)
                self.assertEqual(state["golden_apples"], 0)
                self.assertEqual(state["arrows"], 1)
                self.assertEqual(state["blocks"], 63 if player == 0 else 64)

    def test_bridge_rejects_native_spawn_overlap_boundaries(self):
        self.bridge_setup()
        resolved = self.resolve()
        resolved.pop("scenario")
        scenario = resolved["stages"][0]["scenario"]
        scene = scenario["arenas"][0]["environment"]
        bridge = scenario["bridge"]
        bridge["goals"][0] = {"min": [-3, 1, -1], "max": [-2.3, 3, 1]}
        with self.assertRaisesRegex(ValueError, "outside both goals"):
            resolve_plan(resolved)

        bridge["goals"][0] = {"min": [-6, 1, -1], "max": [-5, 3, 1]}
        scene["players"][0]["position"] = [-1.30000001, 1, 0]
        scene["blocks"].append({"from": [-1, 1, 0], "to": [-1, 1, 0], "block": "minecraft:stone"})
        with self.assertRaisesRegex(ValueError, "collision-free"):
            resolve_plan(resolved)

        scene["blocks"].pop()
        scene["players"][0]["position"] = [-2, 1, 0]
        scene["players"][1]["position"] = [-1.4, 1, 0]
        with self.assertRaisesRegex(ValueError, "must not intersect"):
            resolve_plan(resolved)

    def test_bridge_goal_contact_and_one_ulp_overlap(self):
        bridge = self.bridge_setup()
        half_width = float(np.float32(0.6)) / 2
        height = float(np.float32(1.8))
        cases = [
            ({"min": [-3, 1, -1], "max": [-2 - half_width, 3, 1]}, "max", 0, math.inf),
            ({"min": [-3, 1, -1], "max": [-1, 3, -half_width]}, "max", 2, math.inf),
            ({"min": [-3, 1 + height, -1], "max": [-1, 3, 1]}, "min", 1, -math.inf),
        ]
        for goal, face, axis, direction in cases:
            with self.subTest(goal=goal):
                bridge["goals"][0] = deepcopy(goal)
                self.write()
                resolved = self.resolve()
                self.assertEqual(resolve_plan(resolved), resolved)
                bridge["goals"][0][face][axis] = math.nextafter(goal[face][axis], direction)
                self.write()
                with self.assertRaisesRegex(ValueError, "outside both goals"):
                    self.resolve()
                resolved.pop("scenario")
                resolved["stages"][0]["scenario"]["bridge"]["goals"][0] = deepcopy(bridge["goals"][0])
                with self.assertRaisesRegex(ValueError, "outside both goals"):
                    resolve_plan(resolved)

    def test_spawn_collision_and_separation_at_native_boundaries(self):
        self.bridge_setup()
        scene = self.resolve()["scenario"]["arenas"][0]["environment"]
        half_width = float(np.float32(0.6)) / 2
        height = float(np.float32(1.8))
        for cell, position, axis in [([-1, 1, 0], [-1 - half_width, 1, 0], 0),
                                     ([0, 3, 0], [0, 3 - height, 0], 1)]:
            with self.subTest(cell=cell):
                scene["blocks"].append({"from": cell, "to": cell, "block": "minecraft:stone"})
                self.assertTrue(EpisodeSampler._valid_position(position, scene))
                position[axis] = math.nextafter(position[axis], math.inf)
                if axis == 1:
                    position[axis] = math.nextafter(position[axis], math.inf)
                self.assertFalse(EpisodeSampler._valid_position(position, scene))
                scene["blocks"].pop()
        positions = [[0, 1, 0], [2 * half_width, 1, 0]]
        self.assertTrue(EpisodeSampler._separated(positions, 0))
        positions[1][0] = math.nextafter(positions[1][0], -math.inf)
        self.assertFalse(EpisodeSampler._separated(positions, 0))
        positions = [[0, 0, 0], [0, height, 0]]
        self.assertTrue(EpisodeSampler._separated(positions, 0))
        positions[1][1] = math.nextafter(height, -math.inf)
        self.assertFalse(EpisodeSampler._separated(positions, 0))

    def test_legacy_concrete_scene_native_wall_boundary(self):
        legacy = json.loads((ROOT / "simulator/environments/duel.json").read_text())
        _concrete(legacy)
        position = legacy["players"][1]["position"]
        position[2] = 3 - float(np.float32(0.6)) / 2
        _concrete(legacy)
        position[2] = math.nextafter(position[2], math.inf)
        with self.assertRaisesRegex(ValueError, "collision-free"):
            _concrete(legacy)

    def test_bridge_rejects_unused_opponent_definitions(self):
        self.bridge_setup()
        resolved = self.resolve()
        checkpoint = self.directory / "unused.pt"
        checkpoint.write_bytes(b"checkpoint")
        for opponent in ({"type": "scripted", "controller": "custom_controller"},
                         {"type": "scripted", "controller": "stationary_target", "options": {"custom": True}},
                         {"type": "checkpoint", "path": str(checkpoint)}):
            self.raw["opponents"]["unused"] = opponent
            with self.subTest(opponent=opponent), self.assertRaisesRegex(ValueError, "stationary_target"):
                self.resolve()
            changed = deepcopy(resolved)
            changed["opponents"]["unused"] = opponent
            with self.subTest(resolved_opponent=opponent), self.assertRaisesRegex(ValueError, "stationary_target"):
                resolve_plan(changed)

        for opponent in ({"type": "self_play"}, {"type": "frozen_self_play", "every_updates": 1}):
            self.raw["opponents"]["unused"] = opponent
            with self.subTest(opponent=opponent):
                self.assertEqual(resolve_plan(self.resolve())["opponents"]["unused"], opponent)

    def test_bridge_self_play_admission_keeps_policy_guards(self):
        self.bridge_setup()
        self.raw["mixtures"]["self"] = [{"id": "self", "weight": 1}]
        self.raw["stages"][0]["opponents"] = "self"
        for definition in ({"type": "self_play", "deterministic": True},
                           {"type": "frozen_self_play", "every_updates": 2, "deterministic": False}):
            self.raw["opponents"]["self"] = definition
            resolved = self.resolve()
            self.assertEqual(resolve_plan(resolved), resolved)
            for mutate in (
                lambda value: value["policy"]["observations"][0].update(grid=[5, 9, 9]),
                lambda value: value["policy"]["observations"][0].update(feature="bridge.local_voxels"),
                lambda value: value["policy"]["actions"][0]["values"].remove("neutral"),
                lambda value: value["policy"].update(ticks_per_action=2),
                lambda value: value["opponents"]["self"].update(options={}),
            ):
                changed = deepcopy(resolved)
                mutate(changed)
                with self.subTest(definition=definition, mutate=mutate), self.assertRaises(ValueError):
                    resolve_plan(changed)
        for definition in ({"type": "self_play", "deterministic": 1},
                           {"type": "frozen_self_play", "every_updates": 0},
                           {"type": "frozen_self_play", "every_updates": True}):
            self.raw["opponents"]["self"] = definition
            with self.subTest(definition=definition), self.assertRaises(ValueError):
                self.resolve()

    def test_bridge_fixed_lane_controller_contract_and_spawn_alignment(self):
        bridge = self.bridge_setup()
        bridge["goals"] = [{"min": [-1, 1, -6], "max": [1, 3, -5]},
                           {"min": [-1, 1, 5], "max": [1, 3, 6]}]
        self.environment["players"]["overrides"] = [
            {"position": [0, 1, -2], "yaw": 0}, {"position": [0, 1, 2], "yaw": 180}]
        self.raw["opponents"]["lane"] = {"type": "scripted", "controller": "bridge_fixed_lane"}
        self.raw["mixtures"]["lane"] = [{"id": "lane", "weight": 1}]
        self.raw["stages"][0]["opponents"] = "lane"
        self.policy["actions"].append({"name": "sneak", "values": [False, True]})
        self.write()
        resolved = self.resolve()
        self.assertEqual(resolve_plan(resolved), resolved)
        self.raw["bridge_observation"] = bridge_observation_descriptor()
        self.assertEqual(resolve_plan(self.resolve()), self.resolve())
        self.raw["opponents"]["lane"]["options"] = {"sneak": True, "jump": True}
        configured = self.resolve()
        self.assertEqual(resolve_plan(configured), configured)
        self.assertEqual(configured["opponents"]["lane"]["options"], {"sneak": True, "jump": True})
        for options in ({"speed": 1}, {"jump": 1}, {"sneak": "true"}):
            self.raw["opponents"]["lane"]["options"] = options
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.resolve()
        self.raw["opponents"]["lane"].pop("options")
        self.raw.pop("bridge_observation")
        movement = next(action for action in self.policy["actions"] if action["name"] == "movement")
        movement["values"].remove("forward")
        self.write()
        with self.assertRaisesRegex(ValueError, "forward"):
            self.resolve()
        movement["values"].append("forward")
        self.write()
        for mutate, error in (
            (lambda value: value["opponents"]["lane"].update(options={"speed": 1}), "controller options"),
            (lambda value: value["policy"]["observations"].__setitem__(
                0, {"feature": "self.yaw_fraction", "scale": 1, "clip": [-0.5, 0.5]}), "unclipped"),
            (lambda value: next(entry for entry in value["policy"]["observations"]
                                if entry["feature"] == "self.yaw_fraction").update(scale=0), "yaw_fraction"),
            (lambda value: value["stages"][0]["scenario"]["arenas"][0]["environment"]["players"][0].update(yaw=90), "aligned"),
            (lambda value: value["stages"][0]["scenario"]["arenas"][0]["environment"]["players"][0].update(
                velocity=[0.1, 0, 0]), "aligned"),
            (lambda value: value["stages"][0]["scenario"]["bridge"]["goals"][1].update(
                min=[2, 1, 5], max=[3, 3, 6]), "aligned"),
            (lambda value: value["policy"].update(ticks_per_action=2), "tick rate"),
        ):
            changed = deepcopy(resolved)
            changed.pop("scenario")
            mutate(changed)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                resolve_plan(changed)

    def test_bridge_accepts_shared_reward_overrides(self):
        self.bridge_setup()
        self.environment["task"]["rewards"] = {"taking_damage": -1}
        self.write()
        self.raw["stages"][0]["task_override"] = {"rewards": {"doing_damage": 1, "no_damage_penalty": -2, "win_speed": 0.1}}
        self.raw["stages"][0]["evaluations"] = {"held": {"every_updates": 1, "episodes": 2, "seed": 1,
            "overrides": {"task_override": {"rewards": {"missed_attack": -0.5}}}}}
        resolved = self.resolve()
        weights = resolved["stages"][0]["rewards"]["weights"]
        self.assertEqual(weights["doing_damage"], 1)
        self.assertEqual(weights["no_damage_penalty"], -2)
        self.assertEqual(weights["win_speed"], 0.1)
        self.assertEqual(weights["taking_damage"], 0)
        evaluation = resolved["stages"][0]["evaluations"]["held"]["rewards"]["weights"]
        self.assertEqual(evaluation["missed_attack"], -0.5)
        self.assertEqual(evaluation["doing_damage"], 0)
        self.assertEqual(resolve_plan(resolved), resolved)
        for name in ("won_duel",):
            self.raw["stages"][0]["task_override"] = {"rewards": {name: 1}}
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "duel win rewards"):
                self.resolve()

    def test_bridge_rejects_unsupported_conditions_and_opponents(self):
        self.bridge_setup()
        resolved = self.resolve()
        for key, value in (("spawns", {"sample": "world"}),
                           ("equipment", {"sample": "world", "players": "independent", "loadout": {"arrows": 0}})):
            self.environment[key] = value
            self.write()
            self.raw["stages"][0][key] = None
            with self.subTest(key=key):
                self.assertNotIn(key, self.resolve()["stages"][0]["scenario"])
            self.raw["stages"][0].pop(key)
            self.environment.pop(key)
        self.write()
        self.raw["stages"][0]["task_override"] = {"max_ticks": 10}
        with self.assertRaisesRegex(ValueError, "max_ticks"):
            self.resolve()
        self.raw["stages"][0].pop("task_override")
        self.environment["task"]["rewards"] = {"won_duel": 1}
        self.write()
        with self.assertRaisesRegex(ValueError, "duel win rewards"):
            self.resolve()
        self.environment["task"]["rewards"] = {}
        self.raw["opponents"]["fighter"] = {"type": "scripted", "controller": "basic_melee"}
        self.raw["mixtures"]["combat"] = [{"id": "fighter", "weight": 1}]
        self.raw["stages"][0]["opponents"] = "combat"
        self.write()
        with self.assertRaisesRegex(ValueError, "stationary_target"):
            self.resolve()
        self.raw["stages"][0]["opponents"] = "target"
        self.raw["opponents"].pop("fighter")
        self.raw["mixtures"].pop("combat")
        self.policy["actions"][0]["values"].remove("neutral")
        self.write()
        with self.assertRaisesRegex(ValueError, "neutral movement"):
            self.resolve()
        evaluation = deepcopy(resolved["stages"][0])
        evaluation.update(every_updates=1, episodes=1, seed=1)
        evaluation.pop("name")
        evaluation.pop("advance")
        with_evaluation = deepcopy(resolved)
        with_evaluation["evaluations"]["bridge"] = evaluation
        self.assertEqual(resolve_plan(with_evaluation)["evaluations"]["bridge"], evaluation)
        with_evaluation["stages"][0]["advance"] = {"evaluation": {
            "suite": "bridge", "metric": "draw_rate", "at_least": 0.5}}
        resolve_plan(with_evaluation)
        with_evaluation["stages"][0]["advance"]["evaluation"]["metric"] = "mace_smash_rate"
        with self.assertRaisesRegex(ValueError, "metric"):
            resolve_plan(with_evaluation)
        different_arena = deepcopy(resolved["stages"][0])
        different_arena["name"] = "different-arena"
        different_arena["scenario"]["arenas"][0]["environment"]["blocks"].append(
            {"from": [0, 3, 0], "to": [0, 3, 0], "block": "minecraft:stone"})
        multi_arena = deepcopy(resolved)
        multi_arena["stages"].append(different_arena)
        self.assertEqual(resolve_plan(multi_arena)["stages"][1]["scenario"], different_arena["scenario"])
        changed = deepcopy(resolved["stages"][0])
        changed["name"] = "different"
        changed["scenario"]["bridge"]["match"]["cage_ticks"] = 1
        changed["scenario"]["bridge"]["task_rewards"]["score"] = 4
        resolved["stages"].append(changed)
        self.assertEqual(resolve_plan(resolved)["stages"][1]["scenario"]["bridge"], changed["scenario"]["bridge"])
        different_evaluation = deepcopy(evaluation)
        different_evaluation["scenario"]["bridge"]["task_rewards"]["score"] = 6
        resolved["evaluations"]["different"] = different_evaluation
        self.assertEqual(resolve_plan(resolved)["evaluations"]["different"]["scenario"]["bridge"]
                 ["task_rewards"]["score"], 6)
        invalid = deepcopy(resolved)
        invalid["stages"][1]["scenario"]["bridge"]["match"]["cage_ticks"] = -1
        with self.assertRaises(ValueError):
            resolve_plan(invalid)
        invalid = deepcopy(resolved)
        invalid["evaluations"]["different"]["scenario"]["bridge"]["task_rewards"]["score"] = float("inf")
        with self.assertRaises(ValueError):
            resolve_plan(invalid)
        mixed = deepcopy(resolved)
        mixed["stages"][1]["scenario"].pop("bridge")
        with self.assertRaisesRegex(ValueError, "cannot be mixed"):
            resolve_plan(mixed)

    def test_bridge_authored_evaluation_roundtrip(self):
        self.bridge_setup()
        self.raw["evaluations"] = {"held": {"stage": "bridge", "every_updates": 2,
                                             "episodes": 5, "seed": 1729, "worlds": 2}}
        self.raw["stages"][0]["advance"] = {"evaluation": {"suite": "held", "metric": "win_rate", "at_least": 0.5}}
        resolved = self.resolve()
        self.assertEqual(resolved["evaluations"]["held"]["seed"], 1729)
        self.assertEqual(resolve_plan(resolved), resolved)

    def test_large_arena_geometry_limits(self):
        self.arena["bounds"]["size"] = [32, 48, 96]
        with patch.dict("os.environ", {"MCSIM_TERRAIN_BUDGET_BYTES": "1327104"}):
            _geometry(self.arena)
            self.write()
            self.assertEqual(self.resolve()["scenario"]["arenas"][0]["environment"]["bounds"]["size"],
                             [32, 48, 96])
        for value in ("1327103", "", "0", "-1", "+1", "1x", "9223372036854775808"):
            with self.subTest(budget=value), patch.dict("os.environ", {"MCSIM_TERRAIN_BUDGET_BYTES": value}):
                with self.assertRaises(ValueError):
                    _geometry(self.arena)
        for size in ([129, 1, 1], [128, 128, 17], [2**63, 2**63, 2**63]):
            self.arena["bounds"]["size"] = size
            with self.subTest(size=size), self.assertRaises(ValueError):
                _geometry(self.arena)
        self.arena["bounds"]["size"] = [32, 48, 96]
        self.arena["blocks"] = [{}] * 257
        with self.assertRaises(ValueError):
            _geometry(self.arena)

    def test_arena_fall_damage_rule_roundtrip(self):
        self.arena["rules"] = {"simulate_fall_damage": True}
        self.write()
        resolved = self.resolve()
        for condition in [*resolved["stages"], *resolved["evaluations"].values()]:
            rules = condition["scenario"]["arenas"][0]["environment"]["rules"]
            self.assertEqual(rules, {"simulate_food": False, "natural_regeneration": False,
                                     "simulate_fall_damage": True})
        self.assertEqual(resolve_plan(resolved), resolved)
        self.arena["rules"]["simulate_fall_damage"] = False
        self.write()
        self.assertNotIn("simulate_fall_damage", self.resolve()["scenario"]["arenas"][0]["environment"]["rules"])
        for value in (1, "true", None):
            self.arena["rules"]["simulate_fall_damage"] = value
            self.write()
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.resolve()

    def test_explicit_files_and_canonical_runtime_contract(self):
        resolved = self.resolve()
        self.assertEqual(resolved["format"], "minecraft_sim_experiment")
        self.assertEqual(resolved["version"], 1)
        self.assertEqual(resolved["name"], "test-curriculum")
        self.assertEqual(resolved["learner"],
                         {"hidden_dim": 256, "lr": 0.0003, "epochs": 4, "minibatch_size": 1024,
                          "gamma": 0.99, "gae_lambda": 0.95, "clip_eps": 0.2,
                          "vf_coef": 0.5, "ent_coef": 0.01, "max_grad_norm": 0.5})
        self.assertEqual(resolved["policy"]["observation_dim"], 78)
        self.assertEqual(resolved["policy"]["action_sizes"], [9, 2, 2, 2, 9, 5, 9, 2])
        self.assertEqual(resolved["stages"][0]["opponents"], [{"id": "stationary", "weight": 1}])
        self.assertEqual(resolved["scenario"], resolved["stages"][0]["scenario"])
        for condition in [*resolved["stages"], *resolved["evaluations"].values()]:
            self.assertEqual(condition["environment_name"], self.environment["name"])
            self.assertEqual(condition["arena_names"], [self.arena["name"]])
            self.assertEqual(condition["rewards"]["mode"], "replace")
            self.assertEqual(set(condition["rewards"]["weights"]), set(REWARD_NAMES))
            scene = condition["scenario"]["arenas"][0]["environment"]
            self.assertEqual(scene["version"], 1)
            self.assertEqual(scene["max_ticks"], self.environment["task"]["max_ticks"])
            self.assertNotIn("policy", scene)
            for player in scene["players"]:
                self.assertEqual(len(player["loadout"]["weapons"]), 9)
            self.assertEqual(len(condition["scenario"]["equipment"]["loadout"]["weapons"]), 9)
        self.assertEqual(resolved["evaluations"]["held_out_combat"]["seed"], 1729)
        self.assertEqual(self.policy["actions"][-2]["values"], list(range(9)))

    def test_opt_in_validator_reports_invalid_files_without_stopping(self):
        invalid_json = self.directory / "curricula/broken.json"
        invalid_json.write_text("{", encoding="utf-8")
        invalid_plan = self.directory / "curricula/invalid.json"
        invalid_plan.write_text(json.dumps({**self.raw, "policy": "missing.json"}), encoding="utf-8")
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = validate_plans([str(self.plan_path), str(invalid_json), str(invalid_plan)])
        self.assertEqual(status, 1)
        self.assertIn(f"OK {self.plan_path}", output.getvalue())
        self.assertIn("Validated 3 plan(s); 2 failed.", output.getvalue())
        self.assertIn(str(invalid_json), errors.getvalue())
        self.assertIn(str(invalid_plan), errors.getvalue())

    def test_opt_in_validator_accepts_directories_and_empty_selections(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = validate_plans([str(self.plan_path.parent), str(self.plan_path)])
        self.assertEqual(status, 0)
        self.assertIn("Validated 1 plan(s); 0 failed.", output.getvalue())
        self.plan_path.unlink()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = validate_plans([str(self.plan_path.parent)])
        self.assertEqual(status, 0)
        self.assertIn("Validated 0 plan(s); 0 failed.", output.getvalue())

    def test_reference_directories_and_once_only_source_reads(self):
        original = Path.read_text
        calls = []
        def read(path, *args, **kwargs):
            calls.append(path.resolve())
            return original(path, *args, **kwargs)
        with patch.object(Path, "read_text", read):
            result = load_plan(self.plan_path)
        self.assertEqual(result, self.resolve())
        self.assertEqual(calls.count(self.arena_path), 1)
        self.assertEqual(calls.count(self.environment_path), 1)
        self.assertEqual(calls.count(self.policy_path), 1)
        with self.assertRaises(FileNotFoundError):
            resolve_plan(self.raw)

    def test_local_evaluation_inherits_resolved_stage_and_roundtrips(self):
        stage = self.raw["stages"][0]
        stage["task_override"]["max_ticks"] = 100
        stage["evaluations"] = {"aim_accuracy": {
            "every_updates": 25, "worlds": 64, "episodes": 64, "seed": 1729,
        }}
        stage["advance"] = {"evaluation": {"suite": "aim_accuracy", "metric": "reward_mean", "at_least": 6}}
        resolved = self.resolve()
        aim = resolved["stages"][0]
        suite = aim["evaluations"]["aim_accuracy"]
        for key in ("scenario", "controls", "opponents", "rewards", "environment_name", "arena_names"):
            self.assertEqual(suite[key], aim[key])
        self.assertEqual(suite["worlds"], 64)
        self.assertEqual(resolve_plan(resolved), resolved)
        self.assertNotIn("evaluations", resolved["stages"][1])

    def test_evaluation_overrides_merge_controls_but_replace_rewards(self):
        stage = self.raw["stages"][0]
        stage["task_override"]["max_ticks"] = 100
        stage["evaluations"] = {"aim_accuracy": {
            "every_updates": 25, "episodes": 64, "seed": 1729,
            "overrides": {"controls": {"fixed": {"attack": True}},
                          "spawns": {"yaw": 0}, "equipment": None,
                          "task_override": {"rewards": {"aim_hold": 1}}},
        }}
        resolved = self.resolve()
        aim = resolved["stages"][0]
        suite = aim["evaluations"]["aim_accuracy"]
        self.assertTrue(suite["controls"]["fixed"]["attack"])
        self.assertFalse(aim["controls"]["fixed"]["attack"])
        self.assertEqual(suite["controls"]["fixed"]["movement"], "neutral")
        self.assertEqual(suite["scenario"]["spawns"]["yaw"], 0)
        self.assertNotIn("equipment", suite["scenario"])
        self.assertEqual(suite["scenario"]["arenas"][0]["environment"]["max_ticks"], 100)
        self.assertEqual(suite["rewards"]["weights"]["aim_hold"], 1)
        self.assertEqual(suite["rewards"]["weights"]["good_aim"], 0)
        self.assertEqual(aim["rewards"]["weights"]["good_aim"], 5)

    def test_global_evaluation_can_reference_fixed_stage_with_overrides(self):
        self.raw["evaluations"] = {"benchmark": {
            "stage": "aim", "every_updates": 50, "episodes": 64, "seed": 1729,
            "overrides": {"opponents": "held_out", "environment": "../environments/duel.json"},
        }}
        self.raw["stages"][0]["task_override"]["max_ticks"] = 100
        self.raw["stages"][1]["advance"] = {"updates": 1500}
        resolved = self.resolve()
        suite = resolved["evaluations"]["benchmark"]
        self.assertEqual(suite["controls"], resolved["stages"][0]["controls"])
        self.assertEqual(suite["rewards"], resolved["stages"][0]["rewards"])
        self.assertEqual(suite["scenario"]["arenas"][0]["environment"]["max_ticks"], 100)
        self.assertEqual(suite["opponents"], [{"id": "fighter", "weight": 1}])

    def test_environment_override_preserves_stage_task_and_controls(self):
        alternate = deepcopy(self.environment)
        alternate["name"] = "alternate"
        alternate["task"] = {"max_ticks": 800, "rewards": {"death": -99}}
        alternate["spawns"]["yaw"] = 0
        (self.environment_path.parent / "alternate.json").write_text(json.dumps(alternate))
        self.raw["stages"][0]["evaluations"] = {"alternate_aim": {
            "every_updates": 25, "episodes": 64, "seed": 1729,
            "overrides": {"environment": "../environments/alternate.json"},
        }}
        resolved = self.resolve()
        aim = resolved["stages"][0]
        suite = aim["evaluations"]["alternate_aim"]
        self.assertEqual(suite["environment_name"], "alternate")
        self.assertEqual(suite["scenario"]["spawns"]["yaw"], 0)
        self.assertEqual(suite["rewards"], aim["rewards"])
        self.assertEqual(suite["controls"], aim["controls"])
        self.assertEqual(suite["scenario"]["arenas"][0]["environment"]["max_ticks"],
                         aim["scenario"]["arenas"][0]["environment"]["max_ticks"])

    def test_evaluation_controls_can_release_one_or_all_fixed_heads(self):
        stage = self.raw["stages"][0]
        stage["evaluations"] = {"aim_accuracy": {
            "every_updates": 25, "episodes": 64, "seed": 1729,
            "overrides": {"controls": {"fixed": {"attack": None}}},
        }}
        suite = self.resolve()["stages"][0]["evaluations"]["aim_accuracy"]
        self.assertNotIn("attack", suite["controls"]["fixed"])
        self.assertEqual(suite["controls"]["fixed"]["movement"], "neutral")
        stage["evaluations"]["aim_accuracy"]["overrides"]["controls"]["fixed"] = None
        suite = self.resolve()["stages"][0]["evaluations"]["aim_accuracy"]
        self.assertEqual(suite["controls"], {"fixed": {}})
        self.assertFalse(stage["controls"]["fixed"]["attack"])

    def test_evaluation_references_scopes_and_world_counts_are_validated(self):
        suite = {"every_updates": 25, "episodes": 64, "seed": 1729}
        mutations = [
            lambda plan: plan["evaluations"].update(broken={**suite, "stage": "missing"}),
            lambda plan: plan["stages"][0].update(evaluations={"local": {**suite, "worlds": 0}}),
            lambda plan: plan["stages"][0].update(evaluations={"local": {**suite, "worlds": True}}),
            lambda plan: plan["stages"][0].update(evaluations={"local": {**suite, "stage": "combat"}}),
            lambda plan: plan["stages"][0].update(evaluations={"local": {**suite, "controls": {"fixed": {}}}}),
            lambda plan: plan["stages"][0].update(evaluations={"held_out_combat": suite}),
            lambda plan: plan["stages"][1].update(advance={"evaluation": {
                "suite": "local", "metric": "reward_mean", "at_least": 1}}),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                original = deepcopy(self.raw)
                mutation(self.raw)
                with self.assertRaises(ValueError):
                    self.resolve()
                self.raw = original

    def test_resolved_roundtrip_has_no_source_file_dependency(self):
        resolved = self.resolve()
        for path in (self.arena_path, self.environment_path, self.policy_path, self.plan_path):
            path.unlink()
        restored = resolve_plan(json.loads(json.dumps(resolved)), base_dir=self.directory / "unrelated")
        self.assertEqual(plan_hash(resolved), plan_hash(restored))
        self.assertEqual(resolved, restored)

    def test_rewards_never_import_global_or_previous_stage_defaults(self):
        self.environment["task"]["rewards"] = {"doing_damage": 10, "blocked_with_shield": 2}
        self.raw["stages"][0]["task_override"] = {"rewards": {"good_aim": 5}}
        self.raw["stages"].append({
            "name": "zero", "opponents": "target", "advance": {"updates": 1},
            "task_override": {"max_ticks": 77, "rewards": {}},
        })
        self.write()
        resolved = self.resolve()
        aim, combat, zero = resolved["stages"]
        self.assertEqual(aim["rewards"]["weights"]["good_aim"], 5)
        self.assertEqual(aim["rewards"]["weights"]["doing_damage"], 0)
        self.assertEqual(aim["rewards"]["weights"]["episode_timeout"], 0)
        self.assertEqual(combat["rewards"]["weights"]["doing_damage"], 10)
        self.assertEqual(combat["rewards"]["weights"]["good_aim"], 0)
        self.assertTrue(all(value == 0 for value in zero["rewards"]["weights"].values()))
        self.assertEqual(zero["scenario"]["arenas"][0]["environment"]["max_ticks"], 77)
        self.environment["task"].pop("rewards")
        self.raw["stages"][0].pop("task_override")
        self.write()
        self.assertTrue(all(value == 0 for value in self.resolve()["stages"][0]["rewards"]["weights"].values()))

    def test_stage_sampling_patches_arrays_replace_and_null_disables(self):
        stage = self.raw["stages"][0]
        stage["spawns"] = {"region": {"min": [-1, 1, -1]}, "yaw": 0}
        stage["equipment"] = {"loadout": {"weapons": ["minecraft:stone_sword", "minecraft:bow"],
                                          "offhand": "minecraft:air", "arrows": 7}}
        self.raw["stages"][1].update(spawns=None, equipment=None)
        resolved = self.resolve()
        first, second = resolved["stages"]
        self.assertEqual(first["scenario"]["spawns"]["region"],
                         {"min": [-1, 1, -1], "max": [4.5, 1, 4.5]})
        self.assertEqual(first["scenario"]["spawns"]["minimum_separation"], 2)
        self.assertEqual(first["scenario"]["spawns"]["yaw"], 0)
        slots = first["scenario"]["equipment"]["loadout"]["weapons"]
        self.assertEqual(slots, ["minecraft:stone_sword", "minecraft:bow", *(["minecraft:air"] * 7)])
        self.assertEqual(first["scenario"]["equipment"]["loadout"]["arrows"], 7)
        players = EpisodeSampler(first["scenario"], 1, 17).players(0)
        self.assertEqual([player["loadout"]["arrows"] for player in players], [7, 7])
        self.assertNotIn("spawns", second["scenario"])
        self.assertNotIn("equipment", second["scenario"])
        self.assertEqual(self.environment["spawns"]["region"]["min"], [-4.5, 1, -4.5])

    def test_per_player_defaults_and_policy_are_independent(self):
        self.environment["equipment"] = None
        self.environment["spawns"] = None
        self.environment["players"]["overrides"][1]["loadout"] = {
            "weapons": ["minecraft:wooden_sword"], "selected": 8,
            "armor": {"helmet": "minecraft:turtle_helmet"},
        }
        self.write()
        result = self.resolve()
        players = EpisodeSampler(result["scenario"], 1, 12).players(0)
        self.assertEqual(players[0]["loadout"]["weapons"][0], "minecraft:iron_sword")
        self.assertEqual(players[1]["loadout"]["weapons"],
                         ["minecraft:wooden_sword", *(["minecraft:air"] * 8)])
        self.assertEqual(players[1]["loadout"]["selected"], 8)
        self.assertEqual(players[1]["loadout"]["armor"]["helmet"], "minecraft:turtle_helmet")
        self.assertEqual(result["policy"]["actions"][-2]["values"], list(range(9)))
        self.assertEqual(self.policy["actions"][-2]["values"], list(range(9)))

    def test_world_equipment_is_independent_and_stable_across_task_changes(self):
        resolved = self.resolve()
        first, second = resolved["stages"]
        self.assertEqual(scene_key(first["scenario"]), scene_key(second["scenario"]))
        sampler = EpisodeSampler(first["scenario"], 64, 101)
        gear = [[player["loadout"] for player in sampler.players(world)] for world in range(64)]
        self.assertTrue(any(players[0] != players[1] for players in gear))
        state = deepcopy(sampler.gear_rng.bit_generator.state)
        sampler.configure(second["scenario"])
        self.assertEqual(gear, [[player["loadout"] for player in sampler.players(world)] for world in range(64)])
        self.assertEqual(state, sampler.gear_rng.bit_generator.state)
        changed = deepcopy(second["scenario"])
        changed["arenas"][0]["environment"]["players"][0]["loadout"]["armor"]["helmet"] = "minecraft:turtle_helmet"
        sampler.configure(changed)
        self.assertTrue(all(cache["equipment"] is None for cache in sampler.cache))
        self.assertEqual(sampler.players(0)[0]["loadout"]["armor"]["helmet"], "minecraft:turtle_helmet")

    def test_sampled_players_do_not_alias_templates_or_component_caches(self):
        for sample in ("world", "episode"):
            with self.subTest(sample=sample):
                self.environment["equipment"]["sample"] = sample
                self.environment["equipment"]["loadout"]["armor"] = {"helmet": "minecraft:turtle_helmet"}
                self.write()
                sampler = EpisodeSampler(self.resolve()["scenario"], 2, 42)
                players = sampler.players(0)
                expected_scenario = deepcopy(sampler.scenario)
                expected_state = sampler.state_dict()
                for player in players:
                    player["position"][0] += 100
                    player["velocity"][0] = 100
                    player["loadout"]["weapons"][0] = "minecraft:air"
                    player["loadout"]["armor"]["helmet"] = "minecraft:air"
                self.assertEqual(sampler.scenario, expected_scenario)
                self.assertEqual(sampler.state_dict(), expected_state)
                following = sampler.players(0)
                self.assertTrue(all(player["loadout"]["armor"]["helmet"] == "minecraft:turtle_helmet"
                                    for player in following))
                self.assertTrue(all(player["loadout"]["weapons"][0] == "minecraft:iron_sword"
                                    for player in following))

    def test_literal_sampling_consumes_no_rng(self):
        self.environment["equipment"]["loadout"] = {
            "weapons": ["minecraft:iron_sword", "minecraft:air"],
            "selected": 8, "offhand": "minecraft:air",
        }
        self.environment["spawns"] = {"sample": "episode", "yaw": 0, "pitch": 0}
        self.write()
        sampler = EpisodeSampler(self.resolve()["scenario"], 2, 1)
        before = sampler.state_dict()["rng"]
        players = sampler.players(0)
        sampler.players(1)
        self.assertEqual(before, sampler.state_dict()["rng"])
        self.assertTrue(all(len(player["loadout"]["weapons"]) == 9 for player in players))

    def test_tight_spawn_region_does_not_exhaust_random_retries(self):
        self.environment["spawns"] = {
            "sample": "episode", "region": {"min": [-0.1, 1, -1.3], "max": [0.1, 1, 1.3]},
            "minimum_separation": 2.6,
        }
        self.write()
        scenario = self.resolve()["scenario"]
        sampler = EpisodeSampler(scenario, 1, 42)
        for _ in range(4):
            players = sampler.players(0)
            positions = np.asarray([player["position"] for player in players])
            self.assertGreaterEqual(np.linalg.norm(positions[0] - positions[1]), 2.6)
            self.assertTrue(np.all(positions >= [-0.1, 1, -1.3]))
            self.assertTrue(np.all(positions <= [0.1, 1, 1.3]))
            self.assertTrue(all(sampler._valid_position(position, scenario["arenas"][0]["environment"])
                                for position in positions))
        clone = EpisodeSampler(scenario, 1, 999)
        clone.load_state_dict(sampler.state_dict())
        self.assertEqual(sampler.players(0), clone.players(0))
        self.assertEqual(sampler.state_dict(), clone.state_dict())

    def test_spawn_sampling_matches_previous_positions_and_rng_state(self):
        class PreviousDraws:
            def __init__(self, generator):
                self.generator = generator

            def uniform(self, low, high, size=None):
                if size == (2, 3):
                    return np.array([self.generator.uniform(low, high), self.generator.uniform(low, high)])
                return self.generator.uniform(low, high, size=size)

            def __getattr__(self, name):
                return getattr(self.generator, name)

        def previous_separated(positions, minimum):
            delta = np.abs(np.subtract(positions[0], positions[1]))
            return ((delta[0] >= 0.6 or delta[2] >= 0.6 or delta[1] >= 1.8)
                    and np.linalg.norm(delta) >= minimum)

        for minimum in (2, 2.6):
            with self.subTest(minimum=minimum):
                self.environment["spawns"] = {
                    "sample": "episode", "region": {"min": [-0.1, 1, -1.3], "max": [0.1, 1, 1.3]},
                    "minimum_separation": minimum, "yaw": {"uniform": [-180, 180]},
                    "pitch": {"uniform": [-20, 20]},
                }
                self.write()
                scenario = self.resolve()["scenario"]
                optimized = EpisodeSampler(scenario, 4, 42)
                previous = EpisodeSampler(scenario, 4, 42)
                previous.spawn_rng = PreviousDraws(previous.spawn_rng)
                with patch.object(previous, "_separated", side_effect=previous_separated):
                    for world in (0, 1, 2, 3, 0, 2):
                        self.assertEqual(optimized.players(world), previous.players(world))
                        self.assertEqual(optimized.state_dict(), previous.state_dict())

    def test_impossible_spawn_region_still_fails(self):
        self.environment["spawns"] = {
            "sample": "episode", "region": {"min": [-0.1, 1, -1.3], "max": [0.1, 1, 1.3]},
            "minimum_separation": 3,
        }
        self.write()
        sampler = EpisodeSampler(self.resolve()["scenario"], 1, 42)
        with self.assertRaisesRegex(ValueError, "collision-free separated spawns"):
            sampler.players(0)

    def test_spawn_corner_fallback_rejects_blocked_positions(self):
        self.environment["spawns"] = {
            "sample": "episode", "region": {"min": [-0.1, 1, -1.3], "max": [0.1, 1, 1.3]},
            "minimum_separation": 2,
        }
        self.write()
        scenario = self.resolve()["scenario"]
        scenario["arenas"][0]["environment"]["blocks"].append({
            "from": [-1, 1, -2], "to": [0, 2, 1], "block": "minecraft:stone",
        })
        sampler = EpisodeSampler(scenario, 1, 42)
        with self.assertRaisesRegex(ValueError, "corner fallback.*world 0.*minimum_separation 2"):
            sampler.players(0)

    def test_checkpoint_opponents_are_the_only_reopened_runtime_files(self):
        checkpoint = self.directory / "opponent.pt"
        checkpoint.write_bytes(b"trusted-checkpoint-identity")
        self.raw["opponents"]["frozen"] = {"type": "checkpoint", "path": "../opponent.pt"}
        self.raw["mixtures"]["target"] = [{"id": "frozen", "weight": 1}]
        resolved = self.resolve()
        self.assertEqual(resolved["opponents"]["frozen"]["path"], str(checkpoint))
        self.assertEqual(len(resolved["opponents"]["frozen"]["sha256"]), 64)
        self.environment_path.unlink()
        self.assertEqual(resolved, resolve_plan(resolved))
        checkpoint.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            resolve_plan(resolved)

    def test_rejects_legacy_and_untyped_authoring(self):
        mutations = [
            lambda raw: raw.update(version=1),
            lambda raw: raw.update(policy={"preset": "equipment_v3"}),
            lambda raw: raw.update(scenario={}),
            lambda raw: raw.update(extends="other.json"),
            lambda raw: raw["stages"][0].update(opponents=[{"id": "stationary"}]),
            lambda raw: raw["stages"][0].update(rewards={"mode": "environment"}),
            lambda raw: raw["stages"][0].update(task_override={"rules": {}}),
            lambda raw: raw["stages"][0].update(task_override={"rewards": {"won_duel": True}}),
            lambda raw: raw["stages"][0].update(task_override={"max_ticks": True}),
            lambda raw: raw["stages"][0].update(equipment={"loadout": {"weapons": [
                "minecraft:iron_sword", "minecraft:iron_sword"]}}),
            lambda raw: raw["stages"][0].update(spawns={"minimum_separation": 0.1}),
            lambda raw: raw["evaluations"]["held_out_combat"].pop("environment"),
            lambda raw: raw["evaluations"]["held_out_combat"].pop("seed"),
            lambda raw: raw.update(learner={"lr": float("inf")}),
        ]
        original = deepcopy(self.raw)
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                self.raw = deepcopy(original)
                mutation(self.raw)
                with self.assertRaises(ValueError):
                    self.resolve()
        self.raw = original

    def test_rejects_cross_concept_fields_unknown_capabilities_and_bad_player_states(self):
        cases = [
            (self.arena, lambda value: value.update(policy={})),
            (self.arena, lambda value: value.update(players={})),
            (self.arena, lambda value: value.update(requires=["teleport"])),
            (self.arena, lambda value: value["rules"].update(block_edits=True)),
            (self.arena, lambda value: value["rules"].update(natural_regeneration=True)),
            (self.arena, lambda value: value["bounds"].update(size=[129, 4, 15])),
            (self.environment, lambda value: value.update(policy={})),
            (self.environment, lambda value: value.update(reward_weights={})),
            (self.environment, lambda value: value["players"]["shared"].update(pitch=91)),
            (self.environment, lambda value: value["players"]["shared"].update(health=False)),
            (self.environment, lambda value: value["players"]["shared"].update(attack_strength_ticks=-1)),
            (self.environment, lambda value: value["players"]["overrides"][0].update(position=[0, 0, 0])),
            (self.environment, lambda value: value["players"]["overrides"][0].update(position=[100, 1, 0])),
            (self.policy, lambda value: value.update(requires=["block_edits"])),
            (self.policy, lambda value: value["actions"][-2].update(values=[0, 9])),
        ]
        originals = [deepcopy(value) for value in (self.arena, self.environment, self.policy)]
        for target, mutate in cases:
            with self.subTest(mutation=mutate):
                mutate(target)
                self.write()
                with self.assertRaises(ValueError):
                    self.resolve()
                for value, original in zip((self.arena, self.environment, self.policy), originals):
                    value.clear()
                    value.update(deepcopy(original))
        self.write()

    def test_resolved_validation_rejects_authoring_references_and_tampering(self):
        resolved = self.resolve()
        mutations = [
            lambda value: value.update(environment=str(self.environment_path)),
            lambda value: value["stages"][0]["scenario"]["arenas"][0].update(base=str(self.environment_path)),
            lambda value: value["stages"][0]["rewards"].update(mode="environment"),
            lambda value: value["stages"][0]["rewards"]["weights"].pop("death"),
            lambda value: value["stages"][0]["scenario"]["arenas"][0]["environment"].update(
                reward_weights={"death": 1}),
            lambda value: value["stages"][0]["scenario"]["arenas"][0]["environment"].update(policy={}),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                value = deepcopy(resolved)
                mutate(value)
                with self.assertRaises(ValueError):
                    resolve_plan(value)

    def test_sampler_state_validation_is_atomic(self):
        sampler = EpisodeSampler(self.resolve()["scenario"], 2, 12)
        sampler.players(0)
        good = sampler.state_dict()
        mutations = [
            lambda value: value.update(arenas=[2, 0]),
            lambda value: value.update(rng=value["rng"][:2]),
            lambda value: value.update(cache=[{}, {}]),
            lambda value: value["cache"][0].update(equipment=[{}]),
            lambda value: value["rng"].__setitem__(1, {"invalid": True}),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                bad = deepcopy(good)
                mutate(bad)
                with self.assertRaises(ValueError):
                    sampler.load_state_dict(bad)
                self.assertEqual(good, sampler.state_dict())
        clone = EpisodeSampler(self.resolve()["scenario"], 2, 999)
        clone.load_state_dict(good)
        self.assertEqual(sampler.players(1), clone.players(1))
        np.testing.assert_array_equal(sampler.arenas, clone.arenas)


if __name__ == "__main__":
    unittest.main()
