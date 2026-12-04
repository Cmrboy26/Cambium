"""Focused controller checks; no native simulator or two-player serving API."""

from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType
import unittest
from unittest import mock
from uuid import uuid4

import numpy as np
import torch

from backend.fast_rl_model import ActorCritic, BridgeActorCritic
from simulator.training.contract import (FEATURES, bridge_observation_descriptor, fingerprint, from_legacy,
                                         project_observations, validate_contract)
from simulator.training.controllers import (
    BasicMeleeController, CheckpointController, Controller, CONTROLLER_REGISTRY, FrozenSelfPlayController,
    SelfPlayController, StationaryTargetController, checkpoint_sha256, create_controller, register_controller,
)
from simulator.training.environment import Environment, ROOT, SCHEMA, SCHEMA_V2


def policy(observations=None, actions=None):
    return validate_contract({
        "format": "minecraft_sim_policy", "version": 1, "minecraft": "26.3",
        "ticks_per_action": 1,
        "observations": observations or [
            {"feature": "target.distance_fraction"},
            {"feature": "target.yaw_error"},
            {"feature": "target.pitch_error"},
        ],
        "actions": actions or [
            {"name": "movement", "values": ["neutral", "forward", "right", "left",
                                           "forward_right", "forward_left"]},
            {"name": "attack", "values": [False, True]},
            {"name": "yaw", "values": [-20, -5, 0, 5, 20]},
            {"name": "pitch", "values": [-5, 0, 5]},
        ],
    })


def archer_policy(use_head="use_item", velocity=True, bow_slot=False):
    observation_descriptors = [
        {"feature": "relative.z", "scale": 2},
        {"feature": "self.bow_equipped", "encoding": "one_hot", "categories": [0, 1], "scale": -2},
        {"feature": "relative.x", "scale": -1},
        {"feature": "self.arrow_count_fraction", "scale": 3},
        {"feature": "self.yaw_fraction"},
        {"feature": "relative.y"},
        {"feature": "self.pitch_fraction"},
    ]
    if velocity:
        observation_descriptors.extend([
            {"feature": "relative.velocity.z", "scale": -3},
            {"feature": "relative.velocity.x", "scale": 2},
            {"feature": "relative.velocity.y", "scale": -1},
        ])
    actions = [
        {"name": "pitch", "values": [-20, -10, 0, 10, 20]},
        {"name": "yaw", "values": [-90, -60, -45, 0, 45, 60, 90]},
        {"name": "movement", "values": ["neutral", "forward"]},
    ]
    if use_head is not None:
        actions.insert(1, {"name": use_head, "values": [True, False]})
    if bow_slot:
        actions.append({"name": "weapon", "values": [0, 1]})
    return validate_contract({
        "format": "minecraft_sim_policy", "version": 1, "minecraft": "26.3",
        "ticks_per_action": 1, "observations": observation_descriptors, "actions": actions, "requires": ["bow"],
    })


def observations(contract, count=3, **features):
    result = np.zeros((count, contract["observation_dim"]), dtype=np.float32)
    catalogue = np.zeros((count, len(FEATURES)), dtype=np.float32)
    for name, values in features.items():
        catalogue[:, FEATURES.index(name)] = values
    for index in range(count):
        result[index] = project_observations(catalogue[index], contract)
    return result


def decoded(contract, actions, name):
    column = contract["action_names"].index(name)
    return np.asarray(contract["actions"][column]["values"])[actions[:, column]]


class ScriptedChecks(unittest.TestCase):
    def test_bridge_fixed_lane_attacks_and_resumes_building(self):
        contract = policy(observations=[{"feature": name} for name in (
            "self.yaw_fraction", "self.pitch_fraction", "opponent.alive", "relative.x", "relative.z",
            "target.distance_fraction", "target.yaw_error", "target.pitch_error", "self.weapon_slot")], actions=[
            {"name": "movement", "values": ["neutral", "forward"]},
            {"name": "yaw", "values": [-20, -2, 0, 2, 20]},
            {"name": "pitch", "values": [-10, 0, 10]},
            {"name": "jump", "values": [False, True]}, {"name": "sprint", "values": [False, True]},
            {"name": "attack", "values": [False, True]}, {"name": "weapon", "values": [0, 3]},
            {"name": "use_item", "values": [False, True]},
        ])
        definition = {"type": "scripted", "controller": "bridge_fixed_lane", "options": {
            "jump": True, "sprint": True, "place_blocks": True, "block_slot": 3,
            "attack_nearby": True, "sword_slot": 0}}
        controller = create_controller(definition, contract, 2)
        features = {"self.yaw_fraction": [0, 1], "opponent.alive": [1, 1], "relative.z": [0.2, -0.2],
                    "target.distance_fraction": [0.2, 0.2], "self.weapon_slot": [3, 3]}
        actions = controller.act(observations(contract, 2, **features))
        for name, expected in (("movement", "neutral"), ("weapon", 0), ("jump", False),
                               ("sprint", False), ("use_item", False), ("attack", False)):
            self.assertEqual(decoded(contract, actions, name).tolist(), [expected, expected])
        features["self.weapon_slot"] = [0, 0]
        actions = controller.act(observations(contract, 2, **features))
        self.assertEqual(decoded(contract, actions, "attack").tolist(), [True, True])
        saved = controller.state_dict()
        self.assertFalse(decoded(contract, controller.act(observations(contract, 2, **features)), "attack").any())
        restored = create_controller(definition, contract, 2)
        restored.load_state_dict(saved)
        np.testing.assert_array_equal(controller.act(observations(contract, 2, **features)),
                                      restored.act(observations(contract, 2, **features)))
        features["relative.z"] = [-0.2, 0.2]
        actions = controller.act(observations(contract, 2, **features))
        for name, expected in (("movement", "forward"), ("weapon", 3), ("jump", True),
                               ("sprint", True), ("use_item", True), ("attack", False)):
            self.assertEqual(decoded(contract, actions, name).tolist(), [expected, expected])
        with self.assertRaises(ValueError):
            create_controller({**definition, "options": {**definition["options"], "sword_slot": 3}}, contract, 1)
        for missing in ("opponent.alive", "relative.x", "relative.z", "target.distance_fraction",
                        "target.yaw_error", "target.pitch_error", "self.weapon_slot"):
            incomplete = policy(observations=[item for item in contract["observations"] if item["feature"] != missing],
                                actions=contract["actions"])
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                create_controller(definition, incomplete, 1)
        features.update({"relative.z": [0.2, -0.2], "relative.x": [0.2, 0], "opponent.alive": [1, 0]})
        actions = controller.act(observations(contract, 2, **features))
        self.assertEqual(decoded(contract, actions, "use_item").tolist(), [True, True])
        controller.reset(np.array([True, False]))
        self.assertEqual(controller.state_dict()["attack_cooldowns"][0], 0)

    def test_bridge_fixed_lane_sprint_option(self):
        contract = policy(observations=[{"feature": "self.yaw_fraction"}], actions=[
            {"name": "movement", "values": ["neutral", "forward"]},
            {"name": "yaw", "values": [-2, 0, 2]},
            {"name": "sprint", "values": [True, False]},
        ])
        initial = observations(contract, 2, **{"self.yaw_fraction": [0, 1]})
        for enabled in (False, True):
            controller = create_controller({"type": "scripted", "controller": "bridge_fixed_lane",
                                            "options": {"sprint": enabled}}, contract, 2)
            self.assertEqual(decoded(contract, controller.act(initial), "sprint").tolist(), [enabled, enabled])
        with self.assertRaises(ValueError):
            create_controller({"type": "scripted", "controller": "bridge_fixed_lane",
                               "options": {"sprint": "true"}}, contract, 1)
        missing = policy(observations=[{"feature": "self.yaw_fraction"}], actions=[
            {"name": "movement", "values": ["neutral", "forward"]},
            {"name": "yaw", "values": [-2, 0, 2]},
        ])
        with self.assertRaises(ValueError):
            create_controller({"type": "scripted", "controller": "bridge_fixed_lane",
                               "options": {"sprint": True}}, missing, 1)

    def test_bridge_fixed_lane_places_blocks_while_jumping(self):
        contract = policy(observations=[{"feature": "self.yaw_fraction"}, {"feature": "self.pitch_fraction"}], actions=[
            {"name": "movement", "values": ["neutral", "forward"]},
            {"name": "yaw", "values": [-2, 0, 2]},
            {"name": "pitch", "values": [-10, 0, 10]},
            {"name": "jump", "values": [False, True]},
            {"name": "weapon", "values": [0, 3]},
            {"name": "use_item", "values": [False, True]},
        ])
        definition = {"type": "scripted", "controller": "bridge_fixed_lane",
                      "options": {"jump": True, "place_blocks": True, "block_slot": 3}}
        controller = create_controller(definition, contract, 2)
        actions = controller.act(observations(contract, 2, **{"self.yaw_fraction": [0, 1],
                                                              "self.pitch_fraction": [0, 1]}))
        self.assertEqual(decoded(contract, actions, "movement").tolist(), ["forward", "forward"])
        self.assertEqual(decoded(contract, actions, "jump").tolist(), [True, True])
        self.assertEqual(decoded(contract, actions, "pitch").tolist(), [10, 0])
        self.assertEqual(decoded(contract, actions, "weapon").tolist(), [3, 3])
        self.assertEqual(decoded(contract, actions, "use_item").tolist(), [True, True])
        with self.assertRaises(ValueError):
            create_controller({"type": "scripted", "controller": "bridge_fixed_lane",
                               "options": {"place_blocks": True}}, contract, 1)

    def test_bridge_fixed_lane_jump_and_sneak_options(self):
        contract = policy(observations=[{"feature": "self.yaw_fraction"}], actions=[
            {"name": "movement", "values": ["neutral", "forward"]},
            {"name": "yaw", "values": [-2, 0, 2]},
            {"name": "jump", "values": [False, True]},
            {"name": "sneak", "values": [False, True]},
        ])
        initial = observations(contract, 2, **{"self.yaw_fraction": [0, 1]})
        for jump in (False, True):
            for sneak in (False, True):
                options = {"jump": jump, "sneak": sneak}
                definition = {"type": "scripted", "controller": "bridge_fixed_lane", "options": options}
                controller = create_controller(definition, contract, 2, seed=17)
                clone = create_controller(definition, contract, 2, seed=17)
                for _ in range(3):
                    actions = controller.act(initial)
                    self.assertEqual(decoded(contract, actions, "jump").tolist(), [jump, jump])
                    self.assertEqual(decoded(contract, actions, "sneak").tolist(), [sneak, sneak])
                    self.assertEqual(decoded(contract, actions, "movement").tolist(), ["forward", "forward"])
                clone.load_state_dict(controller.state_dict())
                np.testing.assert_array_equal(controller.act(initial), clone.act(initial))
                self.assertEqual(controller.describe["options"], options)
        for name in ("jump", "sneak"):
            for value in (1, "true", None):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    create_controller({"type": "scripted", "controller": "bridge_fixed_lane",
                                       "options": {name: value}}, contract, 1)
            missing = policy(observations=[{"feature": "self.yaw_fraction"}], actions=[
                {"name": "movement", "values": ["neutral", "forward"]},
                {"name": "yaw", "values": [-2, 0, 2]},
            ])
            with self.subTest(name=name), self.assertRaises(ValueError):
                create_controller({"type": "scripted", "controller": "bridge_fixed_lane",
                                   "options": {name: True}}, missing, 1)

    def test_bridge_fixed_lane_seats_sub_batches_and_restore(self):
        contract = policy(observations=[
            {"feature": "self.on_ground", "encoding": "one_hot", "categories": [1, 0]},
            {"feature": "self.yaw_fraction", "scale": -2},
        ], actions=[
            {"name": "yaw", "values": [10, 0, -10, 20, -20, 2, -2]},
            {"name": "attack", "values": [True, False]},
            {"name": "movement", "values": ["forward", "neutral"]},
            {"name": "jump", "values": [True, False]},
        ])
        definition = {"type": "scripted", "controller": "bridge_fixed_lane"}
        controller = create_controller(definition, contract, 3, seed=17)
        clone = create_controller(definition, contract, 3, seed=17)
        initial = observations(contract, 3, **{"self.yaw_fraction": [0, 1, 0]})
        batched = controller.act(initial)
        self.assertEqual(decoded(contract, batched, "movement").tolist(), ["forward"] * 3)
        self.assertFalse(decoded(contract, batched, "attack").any())
        self.assertFalse(decoded(contract, batched, "jump").any())
        for actor in (2, 0, 1):
            np.testing.assert_array_equal(batched[actor], clone.act(initial[actor:actor + 1], [actor])[0])
        turned = observations(contract, 3, **{"self.yaw_fraction": [0.25, -0.75, -0.25]})
        saved = controller.state_dict()
        clone.load_state_dict(saved)
        actions = controller.act(turned)
        np.testing.assert_array_equal(actions, clone.act(turned))
        self.assertEqual(decoded(contract, actions, "yaw").tolist(), [-20, -20, 20])
        self.assertEqual(decoded(contract, actions, "movement").tolist(), ["neutral"] * 3)
        near_heading = observations(contract, 3, **{"self.yaw_fraction": [0.5 / 180, 179.5 / 180, -0.5 / 180]})
        self.assertEqual(decoded(contract, controller.act(near_heading), "movement").tolist(), ["forward"] * 3)
        self.assertEqual(controller.act(observations(contract, 0)).shape, (0, len(contract["actions"])))
        controller.reset(np.array([False, True, False]))
        self.assertEqual(controller.state_dict()["directions"], [0, -1, 0])
        controller.act(initial[0:1], [1])
        self.assertEqual(controller.state_dict()["directions"], [0, 0, 0])
        controller.load_state_dict(saved)
        invalid = deepcopy(saved)
        invalid["directions"][1] = 3
        with self.assertRaises(ValueError):
            controller.load_state_dict(invalid)
        self.assertEqual(controller.state_dict(), saved)

    def test_bridge_fixed_lane_rejects_missing_contract_and_ambiguous_spawn(self):
        definition = {"type": "scripted", "controller": "bridge_fixed_lane"}
        with self.assertRaisesRegex(ValueError, "self.yaw_fraction"):
            create_controller(definition, policy(), 1)
        zero_scale = policy(observations=[{"feature": "self.yaw_fraction", "scale": 0}])
        with self.assertRaisesRegex(ValueError, "self.yaw_fraction"):
            create_controller(definition, zero_scale, 1)
        for movements in (["neutral"], ["forward"]):
            contract = policy(observations=[{"feature": "self.yaw_fraction"}], actions=[
                {"name": "movement", "values": movements},
                {"name": "yaw", "values": [-2, 0, 2]},
            ])
            with self.subTest(movements=movements), self.assertRaises(ValueError):
                create_controller(definition, contract, 1)
        for yaw in ([0, 2], [-2, 2], [-10, 0, 10]):
            contract = policy(observations=[{"feature": "self.yaw_fraction"}], actions=[
                {"name": "movement", "values": ["neutral", "forward"]},
                {"name": "yaw", "values": yaw},
            ])
            with self.assertRaises(ValueError):
                create_controller(definition, contract, 1)
        clipped = policy(observations=[{"feature": "self.yaw_fraction", "clip": [-0.5, 0.5]}], actions=[
            {"name": "movement", "values": ["neutral", "forward"]},
            {"name": "yaw", "values": [-2, 0, 2]},
        ])
        with self.assertRaisesRegex(ValueError, "unclipped"):
            create_controller(definition, clipped, 1)
        contract = policy(observations=[{"feature": "self.yaw_fraction"}], actions=[
            {"name": "movement", "values": ["neutral", "forward"]},
            {"name": "yaw", "values": [-2, 0, 2]},
        ])
        controller = create_controller(definition, contract, 1)
        with self.assertRaises(ValueError):
            create_controller({**definition, "options": {"unknown": True}}, contract, 1)
        with self.assertRaisesRegex(ValueError, "spawn-facing"):
            controller.act(observations(contract, 1, **{"self.yaw_fraction": [0.5]}))
        self.assertEqual(controller.state_dict()["directions"], [-1])
        for head in ({"name": "pitch", "values": [-2, 2]}, {"name": "attack", "values": [True]},
                 {"name": "weapon", "values": [1]}):
            unsupported = policy(observations=[{"feature": "self.yaw_fraction"}], actions=[
                {"name": "movement", "values": ["neutral", "forward"]},
                {"name": "yaw", "values": [-2, 0, 2]}, head,
            ])
            with self.subTest(head=head["name"]), self.assertRaises(ValueError):
                create_controller(definition, unsupported, 1)

    @unittest.skipUnless(os.environ.get("MCSIM_TEST_CPU_LIBRARY"), "MCSIM_TEST_CPU_LIBRARY not set")
    def test_bridge_fixed_lane_native_attacks_both_seats(self):
        contract = policy(observations=[{"feature": name} for name in (
            "self.yaw_fraction", "self.pitch_fraction", "self.weapon_slot", "opponent.alive",
            "opponent.health_fraction", "relative.x", "relative.z", "target.distance_fraction",
            "target.yaw_error", "target.pitch_error")], actions=[
            {"name": "movement", "values": ["neutral", "forward"]},
            {"name": "jump", "values": [False, True]}, {"name": "sprint", "values": [False, True]},
            {"name": "attack", "values": [False, True]},
            {"name": "yaw", "values": [-20, -10, -5, -2, 0, 2, 5, 10, 20]},
            {"name": "pitch", "values": [-10, -5, -2, 0, 2, 5, 10]},
            {"name": "weapon", "values": [0, 3]}, {"name": "use_item", "values": [False, True]},
        ])
        scene = json.loads((ROOT / "simulator/tests/reset_environment.json").read_text(encoding="utf-8"))
        scene["bounds"] = {"min": [-5, -4, -12], "size": [11, 10, 24]}
        scene["blocks"] = [{"from": [-3, 0, -11], "to": [3, 0, 11], "block": "minecraft:stone"}]
        for player, position, yaw in zip(scene["players"], ([0, 1, -2.5], [0, 1, 2.5]), (0, 180), strict=True):
            player.update(position=position, yaw=yaw, pitch=90)
            player["loadout"] = {"weapons": ["minecraft:diamond_sword", "minecraft:air", "minecraft:air", "minecraft:air"],
                                 "selected": 0, "offhand": "minecraft:air", "arrows": 0}
        kit = {"slots": ["sword", "empty", "empty", "blocks"],
               "blocks": 64, "golden_apples": 0}
        bridge = {"mode": {"name": "bridge", "version": 1},
                  "goals": [{"min": [-2, 1, -11], "max": [2, 3, -10]},
                            {"min": [-2, 1, 10], "max": [2, 3, 11]}],
                  "void_y": -3, "match": {"goals_to_win": 3, "max_ticks": 1200, "cage_ticks": 0,
                                           "persist_blocks_on_goal": True, "arrow_refill_ticks": 0},
                  "task_rewards": {"score": 1, "win": 5, "loss": -5}, "kits": [kit, deepcopy(kit)],
                  "building": {"zones": [{"min": [-3, 0, -9], "max": [4, 5, 10]}],
                               "block_range": 4.5, "entity_range": 3.0, "hardness": 0.8,
                               "mining_speed": 1.0, "correct_tool": True}}
        definition = {"type": "scripted", "controller": "bridge_fixed_lane", "options": {
            "jump": True, "sprint": True, "place_blocks": True, "block_slot": 3,
            "attack_nearby": True, "sword_slot": 0}}
        attack_column = contract["action_names"].index("attack")
        use_column = contract["action_names"].index("use_item")
        health_column = next(index for index, item in enumerate(contract["observations"])
                     if item["feature"] == "opponent.health_fraction")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "combat.json"
            for seat in (0, 1):
                with self.subTest(seat=seat):
                    scene["players"][seat]["position"][0] = 0
                    scene["players"][1 - seat]["position"][0] = 0.3
                    path.write_text(json.dumps(scene), encoding="utf-8")
                    controller = create_controller(definition, contract, 1)
                    target = StationaryTargetController(contract, 1)
                    with Environment(1, "cpu", path, os.environ["MCSIM_TEST_CPU_LIBRARY"],
                                     max_ticks=1200, seed=42, contract=contract, bridge=bridge) as environment:
                        current = environment.observe()
                        hits = 0
                        placing = 0
                        for _ in range(80):
                            actions = np.empty((1, 2, len(contract["actions"])), dtype=np.int64)
                            actions[:, seat] = controller.act(current[:, seat])
                            actions[:, 1 - seat] = target.act(current[:, 1 - seat])
                            hits += int(actions[0, seat, attack_column] == 1)
                            placing += int(actions[0, seat, use_column] == 1)
                            current, _, terminated, truncated = environment.step(actions)
                            health = current[0, seat, health_column]
                            if health < 1:
                                break
                            self.assertFalse(terminated[0] or truncated[0])
                        self.assertGreater(hits, 0)
                        self.assertGreater(placing, 0)
                        self.assertLess(health, 1)
                        self.assertLess(abs(environment.replay_frame()["actors"][seat]["position"][0]), 0.05)

    @unittest.skipUnless(os.environ.get("MCSIM_TEST_CPU_LIBRARY"), "MCSIM_TEST_CPU_LIBRARY not set")
    def test_bridge_fixed_lane_native_scores_both_seats(self):
        contract = policy(observations=[{"feature": name} for name in (
            "self.health_fraction", "self.yaw_fraction", "self.pitch_fraction",
            "self.velocity.x", "self.velocity.y", "self.velocity.z", "self.on_ground",
            "opponent.alive", "opponent.health_fraction", "relative.x", "relative.y", "relative.z",
            *(f"arena.ray_world_{angle}" for angle in range(0, 360, 45)),
            "target.distance_fraction", "target.aim_dot", "target.yaw_error", "target.pitch_error",
        )], actions=[
            {"name": "movement", "values": ["neutral", "forward", "forward_right", "right", "backward_right",
                                           "backward", "backward_left", "left", "forward_left"]},
            {"name": "jump", "values": [False, True]},
            {"name": "sprint", "values": [False, True]},
            {"name": "attack", "values": [False, True]},
            {"name": "yaw", "values": [-20, -10, -5, -2, 0, 2, 5, 10, 20]},
            {"name": "pitch", "values": [-5, -2, 0, 2, 5]},
        ])
        scene = json.loads((ROOT / "simulator/tests/reset_environment.json").read_text(encoding="utf-8"))
        scene["bounds"] = {"min": [-5, -4, -12], "size": [11, 10, 24]}
        scene["blocks"] = [
            {"from": [-3, 0, -11], "to": [3, 0, -6], "block": "minecraft:stone"},
            {"from": [-1, 0, -5], "to": [1, 0, 5], "block": "minecraft:stone"},
            {"from": [-3, 0, 6], "to": [3, 0, 11], "block": "minecraft:stone"},
        ]
        bridge = {
            "mode": {"name": "bridge", "version": 1},
            "goals": [{"min": [-2, 1, -11], "max": [2, 3, -10]},
                      {"min": [-2, 1, 10], "max": [2, 3, 11]}],
            "void_y": -3, "match": {"goals_to_win": 3, "max_ticks": 1200, "cage_ticks": 40,
                                      "persist_blocks_on_goal": True, "arrow_refill_ticks": 0},
            "task_rewards": {"score": 1, "win": 5, "loss": -5},
        }
        definition = {"type": "scripted", "controller": "bridge_fixed_lane"}
        relative_column = next(index for index, descriptor in enumerate(contract["observations"])
                       if descriptor["feature"] == "relative.z")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lane.json"
            for seat in (0, 1):
                with self.subTest(seat=seat):
                    scene["players"][0].update(position=[0, 1, -8], yaw=0)
                    scene["players"][1].update(position=[0, 1, 8], yaw=180)
                    for player in scene["players"]:
                        player["loadout"] = {"weapons": ["minecraft:diamond_sword"], "selected": 0,
                                             "offhand": "minecraft:air", "arrows": 0}
                    scene["players"][1 - seat]["position"][0] = 2.5
                    path.write_text(json.dumps(scene), encoding="utf-8")
                    controller = create_controller(definition, contract, 1, seed=42)
                    target = StationaryTargetController(contract, 1)
                    with Environment(1, "cpu", path, os.environ["MCSIM_TEST_CPU_LIBRARY"],
                                     max_ticks=1500, seed=42, contract=contract, bridge=bridge) as environment:
                        current = environment.observe()
                        initial_relative = current[0, seat, relative_column]
                        for tick in range(1200):
                            actions = np.empty((1, 2, len(contract["actions"])), dtype=np.int64)
                            actions[:, seat] = controller.act(current[:, seat])
                            actions[:, 1 - seat] = target.act(current[:, 1 - seat])
                            current, _, terminated, truncated = environment.step(actions)
                            if tick == 59:
                                relative = current[0, seat, relative_column]
                                self.assertGreater((initial_relative - relative) * (1 if seat == 0 else -1), 0.1)
                            if terminated[0] or truncated[0]:
                                break
                        state = environment.bridge_state()[0]
                        self.assertTrue(terminated[0])
                        self.assertFalse(truncated[0])
                        self.assertEqual(state["outcome"], f"team{seat}")
                        self.assertEqual(state["scores"], [3, 0] if seat == 0 else [0, 3])

    def test_encoded_features_preserve_scripted_actions_and_offsets(self):
        scalar = from_legacy(SCHEMA_V2)
        encoded = deepcopy(scalar)
        encoded.pop("observation_dim")
        for descriptor in encoded["observations"]:
            if descriptor["feature"] in ("self.shield_using", "self.shield_disabled", "opponent.shield_using"):
                descriptor.update(encoding="one_hot", categories=[1, 0], scale=-2)
        encoded = validate_contract(encoded)
        self.assertEqual(encoded["observation_dim"], scalar["observation_dim"] + 3)
        options = {"shield": True, "axe_slot": 1, "sword_slot": 0}
        original = BasicMeleeController(scalar, 3, options=options)
        transformed = BasicMeleeController(encoded, 3, options=options)
        features = {"target.distance_fraction": [0.2, 0.25, 0.6],
                    "target.yaw_error": [0.1, -0.1, 0], "target.pitch_error": [0, 0.1, -0.1],
                    "self.shield_using": [0, 1, 0], "self.shield_disabled": [0, 0, 1],
                    "opponent.shield_using": [1, 0, 1], "self.attack_charge": [0.5, 1, 0.2]}
        for _ in range(5):
            np.testing.assert_array_equal(original.act(observations(scalar, **features)),
                                          transformed.act(observations(encoded, **features)))
        self.assertEqual(transformed.act(observations(encoded, 0)).shape, (0, 8))

    def test_random_walk_avoids_walls_and_is_independent_of_batch_order(self):
        contract = from_legacy(SCHEMA)
        definition = {"type": "scripted", "controller": "random_walk", "options": {"change_interval": 2}}
        controller = create_controller(definition, contract, 3, seed=9)
        clone = create_controller(definition, contract, 3, seed=9)
        features = {f"arena.ray_world_{angle}": 1 for angle in range(0, 360, 45)}
        obs = observations(contract, **features)
        for _ in range(6):
            batched = controller.act(obs)
            for actor in (2, 0, 1):
                np.testing.assert_array_equal(batched[actor], clone.act(obs[actor:actor + 1], [actor])[0])
        before = controller.state_dict()
        controller.reset(np.array([False, True, False]))
        after = controller.state_dict()
        self.assertEqual(after["remaining"][1], 0)
        self.assertEqual(before["generators"], after["generators"])
        blocked = observations(contract, 1, **{"arena.ray_world_90": 1})
        actions = controller.act(blocked, [1])
        self.assertEqual(decoded(contract, actions, "movement").tolist(), ["left"])
        blocked = observations(contract, 1, **{"self.yaw_fraction": 0.5, "arena.ray_world_90": 1})
        controller.reset(np.array([False, True, False]))
        self.assertEqual(decoded(contract, controller.act(blocked, [1]), "movement").tolist(), ["forward"])
        self.assertEqual(controller.act(observations(contract, 0)).shape, (0, 6))
        saved = controller.state_dict()
        for field in ("directions", "remaining", "generators"):
            invalid = deepcopy(saved)
            invalid[field] = [None] * 3
            with self.subTest(field=field), self.assertRaises(ValueError):
                controller.load_state_dict(invalid)
            self.assertEqual(controller.state_dict(), saved)

    def test_stationary_retaliation_and_distinct_tactical_styles(self):
        contract = from_legacy(SCHEMA_V2)
        obs = observations(contract, **{"target.distance_fraction": [0.2, 0.35, 0.6],
                                       "self.attack_charge": [1, 0.1, 1]})
        stationary = create_controller({"type": "scripted", "controller": "stationary_melee"}, contract, 3)
        actions = stationary.act(obs)
        self.assertEqual(decoded(contract, actions, "movement").tolist(), ["neutral"] * 3)
        self.assertEqual(decoded(contract, actions, "attack").tolist(), [True, False, False])
        expected = {"evasive": ["backward", "left", "forward"],
                    "aggressive": ["forward"] * 3,
                    "patient": ["left", "backward", "forward"]}
        for style, movements in expected.items():
            definition = {"type": "scripted", "controller": "tactical_melee",
                          "options": {"style": style, "sprint": True}}
            controller = create_controller(definition, contract, 3)
            actions = controller.act(obs)
            self.assertEqual(decoded(contract, actions, "movement").tolist(), movements)
            clone = create_controller(definition, contract, 3)
            clone.load_state_dict(controller.state_dict())
            np.testing.assert_array_equal(controller.act(obs), clone.act(obs))
        for definition in (
            {"controller": "random_walk", "options": {"change_interval": 0}},
            {"controller": "random_walk", "options": {"wall_margin": float("nan")}},
            {"controller": "stationary_melee", "options": {"sprint": True}},
            {"controller": "tactical_melee", "options": {"style": "unknown"}},
        ):
            with self.subTest(definition=definition), self.assertRaises(ValueError):
                create_controller({"type": "scripted", **definition}, contract, 3)

    def test_random_walk_moves_without_attacking_and_resumes(self):
        contract = from_legacy(SCHEMA)
        definition = {"type": "scripted", "controller": "random_walk", "options": {"change_interval": 3}}
        controller = create_controller(definition, contract, 3, seed=17)
        features = {f"arena.ray_world_{angle}": 1 for angle in range(0, 360, 45)}
        obs = observations(contract, **features)
        for _ in range(4):
            actions = controller.act(obs)
            self.assertTrue(np.all(decoded(contract, actions, "movement") != "neutral"))
            self.assertFalse(decoded(contract, actions, "attack").any())
            self.assertFalse(decoded(contract, actions, "jump").any())
            self.assertFalse(decoded(contract, actions, "sprint").any())
        clone = create_controller(definition, contract, 3, seed=17)
        clone.load_state_dict(controller.state_dict())
        for _ in range(8):
            np.testing.assert_array_equal(controller.act(obs), clone.act(obs))

    def test_random_walk_sneak_is_opt_in_and_requires_action_choice(self):
        legacy = from_legacy(SCHEMA)
        contract = validate_contract({
            "format": "minecraft_sim_policy", "version": 1, "minecraft": "26.3",
            "ticks_per_action": 1, "observations": legacy["observations"],
            "actions": [*legacy["actions"], {"name": "sneak", "values": [False, True]}],
            "requires": legacy["requires"],
        })
        features = {f"arena.ray_world_{angle}": 1 for angle in range(0, 360, 45)}
        obs = observations(contract, 2, **features)
        normal = create_controller({"type": "scripted", "controller": "random_walk"},
                                   contract, 2, seed=9)
        crouching = create_controller({"type": "scripted", "controller": "random_walk",
                                       "options": {"sneak": True}}, contract, 2, seed=9)
        self.assertFalse(decoded(contract, normal.act(obs), "sneak").any())
        self.assertTrue(decoded(contract, crouching.act(obs), "sneak").all())
        with self.assertRaisesRegex(ValueError, "requires action sneak"):
            create_controller({"type": "scripted", "controller": "random_walk",
                               "options": {"sneak": True}}, from_legacy(SCHEMA), 1)
        with self.assertRaises(ValueError):
            create_controller({"type": "scripted", "controller": "random_walk",
                               "options": {"sneak": "yes"}}, contract, 1)

    def test_structured_self_play_sub_batches_rng_and_frozen_snapshots(self):
        contract = policy()
        model = BridgeActorCritic(contract["observation_dim"], bridge_observation_descriptor(), 8,
                                  dict(zip(contract["action_names"], contract["action_sizes"])))
        inputs = {"scalar": np.arange(9, dtype=np.float32).reshape(3, 3),
                  "match": np.arange(30, dtype=np.float32).reshape(3, 10) / 30,
                  "voxels": np.zeros((3, 5, 9, 9), dtype=np.uint8)}
        inputs["voxels"][0, 0, 1, 2] = 2
        inputs["voxels"][1, 2, 3, 4] = 3
        inputs["voxels"][2, 4, 5, 6] = 4
        first = create_controller({"type": "self_play"}, contract, 3, seed=7, learner=model)
        second = create_controller({"type": "self_play"}, contract, 3, seed=7, learner=model)
        with mock.patch("torch.rand", wraps=torch.rand) as random_draws, \
                mock.patch("torch.multinomial", side_effect=AssertionError("unbatched sampling")):
            batched = first.act(inputs)
        self.assertEqual(random_draws.call_count, 3)
        reordered = np.empty_like(batched)
        for actor in (2, 0, 1):
            batch = {name: value[actor:actor + 1] for name, value in inputs.items()}
            reordered[actor] = second.act(batch, [actor])[0]
        np.testing.assert_array_equal(batched, reordered)
        saved = first.state_dict()
        restored = create_controller({"type": "self_play"}, contract, 3, seed=7, learner=model)
        restored.load_state_dict(saved)
        first.reset(np.array([True, False, True]))
        np.testing.assert_array_equal(first.act(inputs), restored.act(inputs))
        with self.assertRaisesRegex(ValueError, "structured Bridge observations"):
            first.act({**inputs, "voxels": inputs["voxels"].astype(np.float32)})
        for invalid_name in (contract["action_names"][0], contract["action_names"][-1]):
            logits = {name: torch.zeros((3, size)) for name, size in
                      zip(contract["action_names"], contract["action_sizes"], strict=True)}
            logits[invalid_name][1, 0] = float("nan")
            with mock.patch.object(model, "forward", return_value=(logits, torch.zeros(3))), \
                    self.assertRaisesRegex(ValueError, "non-finite logits"):
                first.act(inputs)

        definition = {"type": "frozen_self_play", "every_updates": 1}
        frozen = create_controller(definition, contract, 3, seed=9, learner=model)
        frozen.capture(model, 1, {"fixed": {"attack": False}})
        frozen.reset(np.array([True, False, True]))
        self.assertEqual(frozen.snapshot_updates.tolist(), [1, 0, 1])
        seen = {}
        handles = []
        for update, (snapshot, _) in frozen.snapshots.items():
            def capture(module, arguments, output, update=update):
                seen[update] = {name: value.detach().cpu().numpy().copy()
                                for name, value in arguments[0].items()}
            handles.append(snapshot.register_forward_hook(capture))
        try:
            order = np.array([2, 1, 0])
            frozen.act({name: value[order] for name, value in inputs.items()}, order)
        finally:
            for handle in handles:
                handle.remove()
        for name in inputs:
            np.testing.assert_array_equal(seen[0][name], inputs[name][[1]])
            np.testing.assert_array_equal(seen[1][name], inputs[name][[2, 0]])
        saved = frozen.state_dict()
        restored = create_controller(definition, contract, 3, seed=9, learner=model)
        restored.load_state_dict(saved)
        np.testing.assert_array_equal(frozen.act(inputs), restored.act(inputs))
        frozen.reset(np.array([False, True, False]))
        self.assertEqual(set(frozen.snapshots), {1})
        bad_model = deepcopy(model)
        bad_model.descriptor["version"] = 2
        with self.assertRaisesRegex(ValueError, "descriptor"):
            frozen.capture(bad_model, 2, {"fixed": {}}, force=True)

    def test_structured_self_play_sampling_distribution_and_fixed_actions(self):
        contract = policy(actions=[{"name": "movement", "values": ["neutral", "forward", "right"]}])
        model = BridgeActorCritic(contract["observation_dim"], bridge_observation_descriptor(), 8,
                                  dict(zip(contract["action_names"], contract["action_sizes"])))
        count = 1024
        controller = create_controller({"type": "self_play"}, contract, count, seed=7, learner=model)
        inputs = {"scalar": np.zeros((count, contract["observation_dim"]), dtype=np.float32),
                  "match": np.zeros((count, 10), dtype=np.float32),
                  "voxels": np.zeros((count, 5, 9, 9), dtype=np.uint8)}
        logits = torch.tensor([0.1, 0.2, 0.7]).log().expand(count, -1)
        with mock.patch.object(model, "forward", return_value=({"movement": logits}, torch.zeros(count))):
            actions = controller.act(inputs)
            frequencies = np.bincount(actions[:, 0], minlength=3) / count
            np.testing.assert_allclose(frequencies, [0.1, 0.2, 0.7], atol=0.05)
            controller.set_controls({"fixed": {"movement": "forward"}})
            before = [generator.get_state().clone() for generator in controller._actor_generators]
            with mock.patch("torch.rand", side_effect=AssertionError("fixed action drew randomness")):
                np.testing.assert_array_equal(controller.act(inputs), np.ones((count, 1), dtype=np.int64))
            for generator, state in zip(controller._actor_generators, before, strict=True):
                torch.testing.assert_close(generator.get_state(), state)

    def test_frozen_self_play_replacement_episode_pinning_and_resume(self):
        contract = policy()
        learner = ActorCritic(contract["observation_dim"], 8,
                              action_sizes=dict(zip(contract["action_names"], contract["action_sizes"])))
        definition = {"type": "frozen_self_play", "every_updates": 2}
        controller = create_controller(definition, contract, 2, learner=learner)
        assert isinstance(controller, FrozenSelfPlayController)
        original = deepcopy(controller.snapshots[0][0].state_dict())
        with torch.no_grad():
            for parameter in learner.parameters():
                parameter.add_(1)
        controller.capture(learner, 1, {"fixed": {"attack": False}})
        self.assertEqual(controller.latest_update, 0)
        controller.capture(learner, 2, {"fixed": {"attack": False}})
        for name, value in controller.snapshots[0][0].state_dict().items():
            torch.testing.assert_close(value, original[name])
        controller.reset(np.array([True, False]))
        self.assertEqual(controller.snapshot_updates.tolist(), [2, 0])
        self.assertEqual(set(controller.snapshots), {0, 2})
        saved = controller.state_dict()
        restored = create_controller(definition, contract, 2, learner=learner)
        restored.load_state_dict(saved)
        obs = observations(contract, 2)
        np.testing.assert_array_equal(controller.act(obs), restored.act(obs))
        self.assertFalse(decoded(contract, controller.act(obs), "attack")[0])
        controller.reset(np.ones(2, dtype=bool))
        self.assertEqual(set(controller.snapshots), {2})
        copied = create_controller(definition, contract, 1, learner=learner)
        assert isinstance(copied, FrozenSelfPlayController)
        copied.copy_snapshot(controller)
        self.assertEqual(copied.snapshot_updates.tolist(), [2])
        self.assertEqual(copied.snapshots[2][1], controller.snapshots[2][1])
        for name, value in copied.model.state_dict().items():
            torch.testing.assert_close(value, controller.snapshots[2][0].state_dict()[name])
        self.assertIsNot(copied.model, controller.snapshots[2][0])
        controller.capture(learner, 4, {"fixed": {}})
        controller.reset(np.ones(2, dtype=bool))
        self.assertEqual(set(controller.snapshots), {4})
        self.assertIs(controller.model, controller.snapshots[4][0])
        self.assertTrue(all(not parameter.requires_grad for parameter in controller.model.parameters()))

    def test_stationary_legacy_and_reordered_neutral_values(self):
        legacy = from_legacy(SCHEMA)
        target = create_controller({"type": "scripted", "controller": "stationary_target"},
                                   legacy, 4)
        np.testing.assert_array_equal(target.act(np.zeros((4, 22))),
                                      np.tile([0, 0, 0, 0, 4, 2], (4, 1)))
        contract = policy(actions=[
            {"name": "pitch", "values": [5, -2]},
            {"name": "attack", "values": [True, False]},
            {"name": "movement", "values": ["forward", "neutral"]},
            {"name": "weapon", "values": [4, 2, 0]},
            {"name": "yaw", "values": [10, 0, -10]},
            {"name": "jump", "values": [True]},
        ])
        target = StationaryTargetController(contract, 4)
        self.assertIsInstance(target, Controller)
        np.testing.assert_array_equal(target.act(observations(contract, 2)),
                                      [[1, 1, 1, 2, 1, 0]] * 2)
        self.assertEqual(target.act(observations(contract, 0)).shape, (0, 6))
        description = target.describe
        description["options"]["injected"] = True
        self.assertEqual(target.provenance["options"], {})
        target.load_state_dict(target.state_dict())

    def test_basic_aim_movement_and_attack_timing(self):
        contract = policy()
        controller = BasicMeleeController(contract, 3)
        obs = observations(contract, **{"target.distance_fraction": [0.2, 0.4, 0.3],
                                       "target.yaw_error": [-1, 1 / 36, 1],
                                       "target.pitch_error": [1 / 18, -1 / 18, 0]})
        actions = controller.act(obs)
        np.testing.assert_array_equal(decoded(contract, actions, "movement"),
                                      ["neutral", "forward", "neutral"])
        np.testing.assert_array_equal(decoded(contract, actions, "attack"), [True, False, True])
        np.testing.assert_array_equal(decoded(contract, actions, "yaw"), [-20, 5, 20])
        np.testing.assert_array_equal(decoded(contract, actions, "pitch"), [5, -5, 0])
        for _ in range(12):
            self.assertFalse(decoded(contract, controller.act(obs), "attack").any())
        np.testing.assert_array_equal(decoded(contract, controller.act(obs), "attack"),
                                      [True, False, True])

    def test_reordered_scaled_features_and_heads(self):
        contract = policy(observations=[
            {"feature": "self.health_fraction", "scale": 5},
            {"feature": "target.pitch_error", "scale": -4},
            {"feature": "target.distance_fraction", "scale": 3},
            {"feature": "target.yaw_error", "scale": -2},
        ], actions=[
            {"name": "yaw", "values": [20, 0, -5]},
            {"name": "pitch", "values": [0, -5, 5]},
            {"name": "attack", "values": [True, False]},
            {"name": "movement", "values": ["forward", "neutral"]},
        ])
        controller = BasicMeleeController(contract, 2)
        obs = observations(contract, 2, **{"target.distance_fraction": [0.1, 0.8],
                                           "target.yaw_error": [-5 / 180, 20 / 180],
                                           "target.pitch_error": [5 / 90, -5 / 90]})
        np.testing.assert_array_equal(controller.act(obs), [[2, 2, 0, 1], [0, 1, 1, 0]])

    def test_subset_indices_selective_reset_and_roundtrip(self):
        contract = policy()
        controller = BasicMeleeController(contract, 5, options={"attack_interval": 3})
        obs = observations(contract, 2, **{"target.distance_fraction": 0.2})
        controller.act(obs, indices=np.array([4, 1]))
        self.assertEqual(controller.state_dict()["ticks"], [0, 1, 0, 0, 1])
        controller.reset(np.array([False, True, False, False, False]))
        actions = controller.act(obs, indices=np.array([1, 4]))
        np.testing.assert_array_equal(decoded(contract, actions, "attack"), [True, False])
        saved = controller.state_dict()
        clone = BasicMeleeController(contract, 5, options={"attack_interval": 3})
        clone.load_state_dict(saved)
        np.testing.assert_array_equal(controller.act(obs, indices=[4, 0]),
                                      clone.act(obs, indices=[4, 0]))
        saved["ticks"][0] = 20
        self.assertNotEqual(controller.state_dict()["ticks"][0], 20)
        controller.reset(np.ones(5, dtype=bool))
        self.assertEqual(controller.state_dict()["ticks"], [0] * 5)

    def test_strafe_sprint_and_omitted_heads(self):
        contract = policy(actions=[*policy()["actions"],
                                   {"name": "sprint", "values": [True, False]}])
        controller = BasicMeleeController(contract, 2, options={
            "strafe": True, "strafe_interval": 1, "sprint": True})
        obs = observations(contract, 2, **{"target.distance_fraction": [0.2, 0.6]})
        first = controller.act(obs)
        second = controller.act(obs)
        np.testing.assert_array_equal(decoded(contract, first, "movement"), ["right", "forward_right"])
        np.testing.assert_array_equal(decoded(contract, second, "movement"), ["left", "forward_left"])
        np.testing.assert_array_equal(decoded(contract, first, "sprint"), [False, True])
        aim_only = policy(actions=[{"name": "yaw", "values": [-10, 0, 10]}])
        self.assertEqual(BasicMeleeController(aim_only, 2).act(observations(aim_only, 2)).shape, (2, 1))

    def test_explicit_equipment_slots_and_shield_features(self):
        contract = policy(observations=[*policy()["observations"],
            {"feature": "self.attack_charge", "scale": -2},
            {"feature": "self.shield_using"},
            {"feature": "self.shield_disabled"},
            {"feature": "opponent.shield_using", "scale": 3},
            {"feature": "opponent.shield_disabled_observed"},
        ], actions=[*policy()["actions"],
            {"name": "weapon", "values": [5, 3]},
            {"name": "shield", "values": [True, False]},
        ])
        controller = BasicMeleeController(contract, 3, options={
            "axe_slot": 5, "sword_slot": 3, "shield": True})
        obs = observations(contract, **{
            "target.distance_fraction": 0.2, "self.attack_charge": 0.2,
            "self.shield_disabled": [0, 1, 0],
            "opponent.shield_using": 1, "opponent.shield_disabled_observed": [0, 0, 1]})
        first = controller.act(obs)
        np.testing.assert_array_equal(decoded(contract, first, "weapon"), [5, 5, 3])
        self.assertFalse(decoded(contract, first, "shield").any())
        second = controller.act(obs)
        np.testing.assert_array_equal(decoded(contract, second, "shield"), [True, False, True])

    def test_optional_equipment_uses_present_items_only(self):
        contract = policy(observations=[*policy()["observations"],
            {"feature": "self.attack_charge"},
            {"feature": "self.shield_using"},
            {"feature": "self.shield_disabled"},
            {"feature": "self.has_shield"},
            {"feature": "self.weapon_slot_1.present", "scale": 2},
            {"feature": "opponent.shield_using"},
            {"feature": "opponent.shield_disabled_observed"},
        ], actions=[*policy()["actions"],
            {"name": "weapon", "values": [1, 0]},
            {"name": "shield", "values": [False, True]},
        ])
        controller = BasicMeleeController(contract, 4, options={
            "axe_slot": 1, "sword_slot": 0, "shield": True})
        obs = observations(contract, 4, **{
            "target.distance_fraction": 0.2, "self.attack_charge": 0.2,
            "self.has_shield": [1, 1, 0, 0],
            "self.weapon_slot_1.present": [1, 0, 1, 0],
            "opponent.shield_using": 1,
        })
        controller.act(obs)
        actions = controller.act(obs)
        np.testing.assert_array_equal(decoded(contract, actions, "weapon"), [1, 0, 1, 0])
        np.testing.assert_array_equal(decoded(contract, actions, "shield"), [True, True, False, False])

    def test_required_features_and_options_are_not_silently_ignored(self):
        for feature in ("target.distance_fraction", "target.yaw_error", "target.pitch_error"):
            for remove in (False, True):
                entries = deepcopy(policy()["observations"])
                entries = [entry for entry in entries if entry["feature"] != feature] if remove else [
                    {**entry, "scale": 0} if entry["feature"] == feature else entry for entry in entries]
                with self.subTest(feature=feature, remove=remove), self.assertRaisesRegex(ValueError, feature):
                    BasicMeleeController(policy(observations=entries), 1)
        for options in ({"unknown": 1}, {"attack_interval": 0}, {"attack_interval": True},
                        {"strafe_interval": -1}, {"strafe": "yes"}, {"sprint": 1},
                        {"melee_distance": float("nan")}, {"melee_distance": 10},
                        {"melee_distance": True}, {"shield": True}, {"axe_slot": 1},
                        {"axe_slot": 0, "sword_slot": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                BasicMeleeController(policy(), 2, options=options)
        with self.assertRaises(ValueError):
            StationaryTargetController(policy(), 1, options={"strafe": True})
        with self.assertRaises(ValueError):
            StationaryTargetController(policy(actions=[{"name": "movement", "values": ["forward"]}]), 1)

    def test_invalid_batches_resets_and_states_do_not_mutate_ticks(self):
        contract = policy()
        controller = BasicMeleeController(contract, 2)
        obs = observations(contract, 2)
        for invalid in (obs.tolist(), np.zeros((3, 3)), np.zeros((2, 2)), np.zeros(3),
                        np.full((2, 3), np.nan), np.full((2, 3), "bad")):
            with self.subTest(observations=invalid), self.assertRaises(ValueError):
                controller.act(invalid)
        for indices in ([1, 1], [0, 2], [-1, 0], [0], [0.0, 1.0], [True, False]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                controller.act(obs, indices)
        for mask in ([True], [0, 1], [[True, False]]):
            with self.assertRaises(ValueError):
                controller.reset(mask)
        state = controller.state_dict()
        for invalid in ({}, {**state, "ticks": [-1, 0]}, {**state, "ticks": [True, 0]},
                        {**state, "ticks": [0]}, {**state, "extra": 0}):
            with self.assertRaises(ValueError):
                controller.load_state_dict(invalid)
        self.assertEqual(controller.state_dict()["ticks"], [0, 0])

    def test_archer_reordered_scaled_aim_and_per_actor_release_state(self):
        contract = archer_policy()
        definition = {"type": "scripted", "controller": "archer"}
        controller = create_controller(definition, contract, 3, seed=7)
        obs = observations(contract, 2, **{
            "relative.x": [1, -1], "relative.y": [0, 0], "relative.z": [1, 1],
            "self.bow_equipped": [1, 1], "self.arrow_count_fraction": [0.25, 0.25],
            "self.yaw_fraction": [0, 0], "self.pitch_fraction": [0, 0],
            "relative.velocity.x": [1, -1], "relative.velocity.y": [0, 0],
            "relative.velocity.z": [0, 0],
        })
        self.assertEqual(controller.describe["draw_ticks"], 20)
        for _ in range(20):
            actions = controller.act(obs, indices=[2, 0])
            np.testing.assert_array_equal(decoded(contract, actions, "use_item"), [True, True])
            np.testing.assert_array_equal(decoded(contract, actions, "yaw"), [-60, 60])
            np.testing.assert_array_equal(decoded(contract, actions, "movement"), ["neutral", "neutral"])
        saved = controller.state_dict()
        self.assertEqual(saved["draw_ticks"], [20, 0, 20])
        clone = create_controller(definition, contract, 3, seed=7)
        clone.load_state_dict(saved)
        controller.reset(np.array([False, False, True]))
        self.assertEqual(controller.state_dict()["draw_ticks"], [20, 0, 0])
        np.testing.assert_array_equal(decoded(contract, controller.act(obs, indices=[0, 2]), "use_item"),
                                      [False, True])
        np.testing.assert_array_equal(decoded(contract, clone.act(obs, indices=[2, 0]), "use_item"),
                                      [False, False])
        invalid = deepcopy(saved)
        invalid["draw_ticks"][0] = 21
        with self.assertRaisesRegex(ValueError, "draw ticks"):
            clone.load_state_dict(invalid)

    def test_archer_legacy_alias_ammo_neutrality_and_slot_cancellation(self):
        contract = archer_policy(use_head="shield", velocity=False, bow_slot=True)
        controller = create_controller({"type": "scripted", "controller": "archer",
                                        "options": {"bow_slot": 1}}, contract, 1)

        def sample(equipped, arrows):
            return observations(contract, 1, **{
                "relative.x": [1], "relative.y": [0], "relative.z": [1],
                "self.bow_equipped": [equipped], "self.arrow_count_fraction": [arrows],
                "self.yaw_fraction": [0], "self.pitch_fraction": [0],
            })

        empty = controller.act(sample(1, 0))
        self.assertEqual(decoded(contract, empty, "shield").tolist(), [False])
        self.assertEqual(decoded(contract, empty, "yaw").tolist(), [0])
        self.assertEqual(decoded(contract, empty, "weapon").tolist(), [1])
        self.assertEqual(controller.state_dict()["draw_ticks"], [0])
        for _ in range(19):
            self.assertTrue(decoded(contract, controller.act(sample(1, 1)), "shield")[0])
        cancelled = controller.act(sample(0, 1))
        self.assertFalse(decoded(contract, cancelled, "shield")[0])
        self.assertEqual(controller.state_dict()["draw_ticks"], [0])
        self.assertTrue(decoded(contract, controller.act(sample(1, 1)), "shield")[0])
        for _ in range(19):
            self.assertTrue(decoded(contract, controller.act(sample(1, 1)), "shield")[0])
        self.assertFalse(decoded(contract, controller.act(sample(1, 1)), "shield")[0])
        self.assertEqual(controller.state_dict()["draw_ticks"], [0])

        with self.assertRaisesRegex(ValueError, "use_item or legacy shield"):
            create_controller({"type": "scripted", "controller": "archer"},
                              archer_policy(use_head=None), 1)
        raw = archer_policy()
        raw.pop("observation_dim")
        raw.pop("action_names")
        raw.pop("action_sizes")
        raw["actions"].append({"name": "shield", "values": [False, True]})
        with self.assertRaisesRegex(ValueError, "both shield and use_item"):
            validate_contract(raw)

    def test_registered_and_explicit_import_factories_receive_contract(self):
        contract = policy()
        received = []

        def factory(**kwargs):
            received.append(kwargs)
            return StationaryTargetController(kwargs["contract"], kwargs["count"], kwargs["seed"])

        name = f"test_{uuid4().hex}"
        register_controller(name, factory)
        self.addCleanup(CONTROLLER_REGISTRY.pop, name)
        instance = create_controller({"type": "scripted", "controller": name, "options": {"custom": 4}},
                                     contract, 2, seed=7)
        self.assertIsInstance(instance, Controller)
        self.assertEqual(received[-1], {"contract": contract, "count": 2, "seed": 7, "options": {"custom": 4}})
        module = ModuleType("controller_test_plugin")
        module.factory = factory
        with mock.patch.dict(sys.modules, controller_test_plugin=module):
            instance = create_controller({"type": "scripted", "controller": "controller_test_plugin:factory"},
                                         contract, 1, seed=9)
            self.assertEqual(instance.seed, 9)
        with self.assertRaises(ValueError):
            register_controller(name, factory)
        with self.assertRaises(ValueError):
            register_controller("not:a:name", factory)
        with self.assertRaises(ValueError):
            register_controller("not_callable", None)

    def test_self_play_uses_learner_weights_constraints_and_isolated_rng(self):
        contract = policy()
        model = ActorCritic(contract["observation_dim"], 8,
                            action_sizes=dict(zip(contract["action_names"], contract["action_sizes"])))
        initial_rng = torch.get_rng_state().clone()
        controller = create_controller({"type": "self_play"}, contract, 4, seed=7, learner=model)
        assert isinstance(controller, SelfPlayController)
        self.assertIsInstance(controller, Controller)
        inputs = observations(contract, 4)
        controller.act(inputs)
        torch.testing.assert_close(torch.get_rng_state(), initial_rng)
        state = controller.state_dict()
        expected = controller.act(inputs)
        controller.load_state_dict(state)
        np.testing.assert_array_equal(controller.act(inputs), expected)
        controller.set_controls({"fixed": {"attack": False}})
        self.assertFalse(decoded(contract, controller.act(inputs), "attack").any())
        deterministic = create_controller({"type": "self_play", "deterministic": True},
                                          contract, 4, learner=model)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        np.testing.assert_array_equal(deterministic.act(inputs), np.zeros((4, 4), dtype=np.int64))
        with torch.no_grad():
            model.attack_head.bias[1] = 100
        self.assertTrue(decoded(contract, deterministic.act(inputs), "attack").all())
        self.assertTrue(model.training)
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))

    def test_invalid_definitions(self):
        for definition in (None, [], {}, {"type": "bad"},
                           {"type": "scripted", "controller": "missing"},
                           {"type": "scripted", "controller": "os:system('bad')"},
                           {"type": "scripted", "controller": "os:path"},
                           {"type": "scripted", "controller": "a:b:c"},
                           {"type": "scripted", "controller": "stationary_target", "options": []},
                           {"type": "scripted", "controller": "stationary_target", "extra": True},
                           {"type": "checkpoint"}, {"type": "checkpoint", "path": ""},
                           {"type": "checkpoint", "path": "policy.pt", "options": {}}):
            with self.subTest(definition=definition), self.assertRaises(ValueError):
                create_controller(definition, policy(), 2)
        for count, seed in ((0, 1), (True, 1), (2, True), (2, -1)):
            with self.assertRaises(ValueError):
                create_controller({"type": "scripted", "controller": "stationary_target"},
                                  policy(), count, seed=seed)


class CheckpointChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.directory = Path.cwd() / f".controller-check-{uuid4().hex}"
        self.directory.mkdir()
        self.addCleanup(shutil.rmtree, self.directory)
        self.path = self.directory / "policy.pt"
        self.contract = policy()
        with torch.random.fork_rng(devices=[]):
            model = ActorCritic(self.contract["observation_dim"], 8,
                                action_sizes=dict(zip(self.contract["action_names"],
                                                      self.contract["action_sizes"])))
        self.saved = {"format": "minecraft_sim_ppo", "version": 1,
                      "metadata": {"contract": deepcopy(self.contract), "schema": deepcopy(self.contract),
                                   "hidden_dim": 8, "players_per_environment": 2,
                                   "learner": "both_shared_policy"},
                      "model": model.state_dict()}
        torch.save(self.saved, self.path)

    def test_checkpoint_actions_arbitrary_batches_and_eval(self):
        controller = create_controller({"type": "checkpoint", "path": str(self.path),
                                        "deterministic": True}, self.contract, 7)
        self.assertFalse(controller.model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in controller.model.parameters()))
        for count in (0, 1, 3, 7):
            obs = observations(self.contract, count)
            actions = controller.act(obs, indices=np.arange(count)[::-1])
            self.assertEqual(actions.shape, (count, 4))
            self.assertEqual(actions.dtype, np.int64)
            self.assertTrue((actions >= 0).all())
            self.assertTrue((actions < self.contract["action_sizes"]).all())
            np.testing.assert_array_equal(actions, controller.act(obs))
        controller.reset(np.ones(7, dtype=bool))
        with self.assertRaises(ValueError):
            controller.act(observations(self.contract, 8))

    def test_structured_bridge_checkpoint_requires_explicit_compatible_descriptor(self):
        descriptor = bridge_observation_descriptor()
        model = BridgeActorCritic(self.contract["observation_dim"], descriptor, 8,
                                  dict(zip(self.contract["action_names"], self.contract["action_sizes"])))
        self.saved["metadata"].update(bridge_observation=descriptor,
                                      scenario={"experimental_bridge": {"mode": {"name": "bridge", "version": 1}}})
        self.saved["model"] = model.state_dict()
        torch.save(self.saved, self.path)
        with self.assertRaisesRegex(ValueError, "Structured Bridge checkpoints"):
            CheckpointController(self.path, self.contract, 2)
        controller = CheckpointController(self.path, self.contract, 2, bridge_observation=descriptor)
        self.assertIsInstance(controller.model, BridgeActorCritic)
        self.assertFalse(controller.model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in controller.model.parameters()))
        inputs = {"scalar": observations(self.contract, 2).astype(np.float32),
                  "match": np.zeros((2, 10), dtype=np.float32),
                  "voxels": np.zeros((2, 5, 9, 9), dtype=np.uint8)}
        self.assertEqual(controller.act(inputs).shape, (2, len(self.contract["actions"])))
        restored = CheckpointController(self.path, self.contract, 2, bridge_observation=descriptor)
        restored.load_state_dict(controller.state_dict())
        np.testing.assert_array_equal(controller.act(inputs), restored.act(inputs))
        self.saved["metadata"]["bridge_observation"] = {**descriptor, "version": True}
        torch.save(self.saved, self.path)
        with self.assertRaisesRegex(ValueError, "descriptor"):
            CheckpointController(self.path, self.contract, 2, bridge_observation=descriptor)
        self.saved["metadata"]["bridge_observation"] = descriptor
        self.saved["metadata"]["scenario"] = {}
        torch.save(self.saved, self.path)
        with self.assertRaisesRegex(ValueError, "not a Bridge policy"):
            CheckpointController(self.path, self.contract, 2, bridge_observation=descriptor)

    def test_explicit_v2_checkpoint_adapter_preserves_identity_and_actions(self):
        source, target = bridge_observation_descriptor(2), bridge_observation_descriptor(3)
        sizes = dict(zip(self.contract["action_names"], self.contract["action_sizes"]))
        model = BridgeActorCritic(self.contract["observation_dim"], source, 8, sizes)
        self.saved["metadata"].update(bridge_observation=source,
                                      scenario={"experimental_bridge": {"mode": {"name": "bridge", "version": 1}}})
        self.saved["model"] = model.state_dict()
        torch.save(self.saved, self.path)
        original_bytes = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "descriptor differs"):
            CheckpointController(self.path, self.contract, 2, bridge_observation=target)
        original = CheckpointController(self.path, self.contract, 2, deterministic=True, bridge_observation=source)
        learner = BridgeActorCritic(self.contract["observation_dim"], target, 8, sizes)
        adapted = create_controller({"type": "checkpoint", "path": str(self.path), "deterministic": True,
                                     "observation_adapter": "bridge_v2_on_v3"},
                                    self.contract, 2, learner=learner)
        self.assertEqual(adapted.model.descriptor, source)
        self.assertEqual(adapted.describe["bridge_observation"], source)
        self.assertEqual(adapted.describe["input_bridge_observation"], target)
        self.assertEqual(adapted.describe["observation_adapter"], "bridge_v2_on_v3")
        inputs = {"scalar": observations(self.contract, 2).astype(np.float32),
                  "match": np.linspace(0, 1, 34, dtype=np.float32).reshape(2, 17),
                  "voxels": np.arange(2 * 5 * 9 * 9, dtype=np.uint16).reshape(2, 5, 9, 9).astype(np.uint8) % 5}
        np.testing.assert_array_equal(adapted.act(inputs), original.act(inputs))
        self.assertEqual(self.path.read_bytes(), original_bytes)

        for invalid_target in (None, source, bridge_observation_descriptor(4)):
            with self.subTest(target=invalid_target), self.assertRaisesRegex(ValueError, "adapter"):
                CheckpointController(self.path, self.contract, 2, bridge_observation=invalid_target,
                                     observation_adapter="bridge_v2_on_v3")
        with self.assertRaisesRegex(ValueError, "Unsupported checkpoint observation adapter"):
            CheckpointController(self.path, self.contract, 2, bridge_observation=target,
                                 observation_adapter="unknown")
        self.saved["metadata"]["model"] = {"format": "minecraft_sim_model", "version": 1,
                                           "name": "spatial_voxel", "model_version": 1, "options": {}}
        torch.save(self.saved, self.path)
        with self.assertRaisesRegex(ValueError, "legacy v2"):
            CheckpointController(self.path, self.contract, 2, bridge_observation=target,
                                 observation_adapter="bridge_v2_on_v3")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_structured_cuda_actor_streams_are_independent_and_checkpointed(self):
        descriptor = bridge_observation_descriptor()
        model = BridgeActorCritic(self.contract["observation_dim"], descriptor, 8,
                                  dict(zip(self.contract["action_names"], self.contract["action_sizes"])))
        self.saved["metadata"].update(bridge_observation=descriptor,
                                      scenario={"experimental_bridge": {"mode": {"name": "bridge", "version": 1}}})
        self.saved["model"] = model.state_dict()
        torch.save(self.saved, self.path)
        first = CheckpointController(self.path, self.contract, 3, device="cuda", seed=7,
                                     bridge_observation=descriptor)
        second = CheckpointController(self.path, self.contract, 3, device="cuda", seed=7,
                                      bridge_observation=descriptor)
        inputs = {"scalar": observations(self.contract, 3).astype(np.float32),
                  "match": np.zeros((3, 10), dtype=np.float32),
                  "voxels": np.zeros((3, 5, 9, 9), dtype=np.uint8)}
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        batched = first.act(inputs)
        reordered = np.empty_like(batched)
        for actor in (2, 0, 1):
            batch = {name: value[actor:actor + 1] for name, value in inputs.items()}
            reordered[actor] = second.act(batch, [actor])[0]
        np.testing.assert_array_equal(batched, reordered)
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state()))
        second.load_state_dict(first.state_dict())
        np.testing.assert_array_equal(first.act(inputs), second.act(inputs))

    def test_rng_independence_and_checkpointable_sampling_roundtrip(self):
        learner_rng = torch.get_rng_state().clone()
        self.addCleanup(torch.set_rng_state, learner_rng)
        controller = CheckpointController(self.path, self.contract, 6, seed=12)
        self.assertTrue(torch.equal(learner_rng, torch.get_rng_state()))
        obs = observations(self.contract, 6)
        controller.act(obs)
        self.assertTrue(torch.equal(learner_rng, torch.get_rng_state()))
        state = controller.state_dict()
        archive = io.BytesIO()
        torch.save(state, archive)
        archive.seek(0)
        state = torch.load(archive, weights_only=True)
        clone = CheckpointController(self.path, self.contract, 6, seed=12)
        clone.load_state_dict(state)
        for _ in range(5):
            expected = controller.act(obs)
            torch.rand(13)
            before = torch.get_rng_state().clone()
            np.testing.assert_array_equal(expected, clone.act(obs))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
        snapshot = controller.state_dict()
        snapshot["rng_state"].zero_()
        self.assertFalse(torch.equal(snapshot["rng_state"], controller.state_dict()["rng_state"]))

    def test_pool_and_legacy_checkpoint_saved_controls_constrain_inference(self):
        self.saved["metadata"]["controls"] = {
            "fixed": {"movement": "forward", "yaw": -5, "attack": False}}
        for name, index in (("movement", 1), ("yaw", 1), ("attack", 0)):
            self.saved["model"][f"{name}_head.weight"].zero_()
            self.saved["model"][f"{name}_head.bias"].fill_(1000)
            self.saved["model"][f"{name}_head.bias"][index] = -1000
        obs = observations(self.contract, 4)
        for learner in ("opponent_pool", "both_shared_policy"):
            self.saved["metadata"]["learner"] = learner
            torch.save(self.saved, self.path)
            for deterministic in (False, True):
                with self.subTest(learner=learner, deterministic=deterministic):
                    definition = {"type": "checkpoint", "path": str(self.path),
                                  "sha256": checkpoint_sha256(self.path),
                                  "deterministic": deterministic}
                    before = torch.get_rng_state().clone()
                    controller = create_controller(definition, self.contract, 4, seed=17)
                    actions = controller.act(obs, indices=[3, 1, 2, 0])
                    self.assertTrue(torch.equal(before, torch.get_rng_state()))
                    np.testing.assert_array_equal(decoded(self.contract, actions, "movement"),
                                                  ["forward"] * 4)
                    np.testing.assert_array_equal(decoded(self.contract, actions, "yaw"), [-5] * 4)
                    np.testing.assert_array_equal(decoded(self.contract, actions, "attack"), [False] * 4)
                    if not deterministic:
                        generator = torch.Generator().manual_seed(17)
                        with torch.inference_mode():
                            logits, _ = controller.model(torch.as_tensor(obs))
                            expected_pitch = torch.multinomial(
                                logits["pitch"].softmax(-1), 1, generator=generator).squeeze(-1)
                        np.testing.assert_array_equal(actions[:, 3], expected_pitch.numpy())
                        self.assertTrue(torch.equal(controller.state_dict()["rng_state"],
                                                    generator.get_state()))
                    archive = io.BytesIO()
                    torch.save(controller.state_dict(), archive)
                    archive.seek(0)
                    clone = create_controller(definition, self.contract, 4, seed=17)
                    clone.load_state_dict(torch.load(archive, weights_only=True))
                    for _ in range(3):
                        np.testing.assert_array_equal(controller.act(obs), clone.act(obs))

    def test_checkpoint_rejects_invalid_saved_controls(self):
        for controls in (None, [], {"extra": {}}, {"fixed": []},
                         {"fixed": {"missing_head": True}}, {"fixed": {"yaw": 17}},
                         {"fixed": {"attack": 0}}):
            with self.subTest(controls=controls):
                self.saved["metadata"]["controls"] = controls
                torch.save(self.saved, self.path)
                with self.assertRaises(ValueError):
                    CheckpointController(self.path, self.contract, 1)

    def test_normalized_contract_and_exact_legacy_conversion(self):
        raw = deepcopy(self.contract)
        for key in ("observation_dim", "action_names", "action_sizes", "requires"):
            raw.pop(key)
        for entry in raw["observations"]:
            entry.pop("scale")
        self.saved["metadata"]["contract"] = raw
        torch.save(self.saved, self.path)
        self.assertEqual(CheckpointController(self.path, self.contract, 1).contract_hash,
                         fingerprint(raw))
        self.saved["metadata"]["schema"] = SCHEMA
        self.saved["metadata"].pop("contract")
        with torch.random.fork_rng(devices=[]):
            self.saved["model"] = ActorCritic(22, 8, movement_bins=9).state_dict()
        torch.save(self.saved, self.path)
        legacy = from_legacy(SCHEMA)
        controller = CheckpointController(self.path, legacy, 3)
        self.assertEqual(controller.act(np.zeros((3, 22))).shape, (3, 6))
        self.saved["metadata"]["schema"] = {**SCHEMA, "movement": SCHEMA["movement"][:-1]}
        torch.save(self.saved, self.path)
        with self.assertRaisesRegex(ValueError, "legacy"):
            CheckpointController(self.path, legacy, 1)

    def test_contract_mismatches_even_when_dimensions_match(self):
        for change in ("scale", "order", "choice", "requires"):
            altered = deepcopy(self.contract)
            if change == "scale":
                altered["observations"][0]["scale"] = 2
            elif change == "order":
                altered["observations"].reverse()
            elif change == "choice":
                altered["actions"][2]["values"].reverse()
            else:
                altered["requires"] = ["melee"]
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "fingerprint"):
                CheckpointController(self.path, altered, 1)
        self.saved["metadata"]["contract"]["observations"][0]["scale"] = 2
        torch.save(self.saved, self.path)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            CheckpointController(self.path, self.contract, 1)

    def test_bad_checkpoint_metadata_and_strict_parameter_validation(self):
        original = deepcopy(self.saved)
        for mutate in (
            lambda value: value.update(format="legacy"),
            lambda value: value.update(version=True),
            lambda value: value["metadata"].update(players_per_environment=1),
            lambda value: value["metadata"].update(learner="other"),
            lambda value: value["metadata"].update(hidden_dim=True),
            lambda value: value["metadata"].update(hidden_dim=9),
            lambda value: value["metadata"].update(schema={"id": "wrong"}),
            lambda value: value["model"].pop("value_head.bias"),
            lambda value: value["model"].update(extra=torch.zeros(1)),
            lambda value: value["model"]["yaw_head.bias"].fill_(float("inf")),
        ):
            value = deepcopy(original)
            mutate(value)
            torch.save(value, self.path)
            with self.assertRaises(ValueError):
                CheckpointController(self.path, self.contract, 1)

    def test_checkpoint_hash_provenance_and_replacement_guard(self):
        expected = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertEqual(checkpoint_sha256(self.path), expected)
        controller = create_controller({"type": "checkpoint", "path": str(self.path),
                                        "sha256": expected}, self.contract, 2)
        self.assertEqual(controller.provenance["sha256"], expected)
        controller.verify_checkpoint(expected)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            CheckpointController(self.path, self.contract, 2, expected_sha256="0" * 64)
        self.saved["update"] = 4
        torch.save(self.saved, self.path)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            controller.verify_checkpoint()
        with self.assertRaisesRegex(ValueError, "SHA256"):
            create_controller({"type": "checkpoint", "path": str(self.path), "sha256": expected},
                              self.contract, 2)

    def test_checkpoint_invalid_state_precision_and_configuration(self):
        controller = CheckpointController(self.path, self.contract, 2)
        state = controller.state_dict()
        for invalid in ({}, {**state, "rng_state": [1]}, {**state, "rng_state": torch.zeros(1)},
                        {**state, "rng_state": torch.zeros(1, dtype=torch.uint8)}):
            with self.assertRaises(ValueError):
                controller.load_state_dict(invalid)
        with self.assertRaisesRegex(ValueError, "precision"):
            controller.act(np.full((2, 3), 1e100))
        with self.assertRaises(ValueError):
            CheckpointController(self.path, self.contract, 2, deterministic="yes")
        with self.assertRaises(ValueError):
            CheckpointController(self.path, self.contract, 2, device="meta")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_local_generator_preserves_cpu_and_device_rng(self):
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        controller = CheckpointController(self.path, self.contract, 3, device="cuda", seed=7)
        obs = observations(self.contract)
        controller.act(obs)
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state()))
        state = controller.state_dict()
        expected = controller.act(obs)
        controller.load_state_dict(state)
        np.testing.assert_array_equal(expected, controller.act(obs))


if __name__ == "__main__":
    unittest.main()
