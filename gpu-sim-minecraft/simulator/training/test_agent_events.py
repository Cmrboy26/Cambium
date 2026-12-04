"""Host trajectory event transport, perspective and reset behavior."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from simulator.training.agent_api import CollectionRequirements
from simulator.training.agent_runtime import ActorStreams, collect_agent
from simulator.training.ppo_adapter import PPOOptions, PPOTrainer
from simulator.training.test_trainer_adapters import ACTIONS, SCALAR, legacy


def bridge_state(scored, died, respawn, placed, broke, round_reset):
    return dict(scored=scored, died=died, respawn=respawn, placed=placed,
                broke=broke, round_reset=round_reset)


class EventWorlds:
    def __init__(self, bridge, *, finish=True, available=True):
        self.count, self.tick, self.finish = 2, 0, finish
        self.bridge_scenario = {} if bridge else None
        native = SimpleNamespace(mcsim_bridge_state=object(), mcsim_step_behavior_events=object())
        self.groups = [(np.arange(2), SimpleNamespace(native=native,
                                                       build_info={"behavior_events_version": int(available)}))]
        self.episode_metrics = SimpleNamespace(
            begin_rollout=lambda: None, step=lambda *args: None,
            snapshot=lambda: {}, rollout_snapshot=lambda: {})

    def step(self, actions):
        self.tick += 1
        self.states = (
            [bridge_state([True, False], [False, True], [False, False], [False, True],
                          [True, False], False),
             bridge_state([False, True], [True, False], [True, False], [True, False],
                          [False, True], True)]
            if self.tick == 1 else
            [bridge_state([False, True], [True, False], [False, True], [True, False],
                          [False, True], True),
             bridge_state([True, False], [False, True], [False, False], [False, True],
                          [True, False], False)])
        self.behavior = (np.array([[[0.4, 1, 0], [0.1, 0, 1]],
                                   [[0.2, 0, 0], [0.8, 1, 1]]], dtype=np.float32)
                         if self.tick == 1 else
                         np.array([[[0.3, 0, 1], [0.6, 1, 0]],
                                   [[0.9, 1, 1], [0.5, 0, 0]]], dtype=np.float32))
        done = np.array([self.finish and self.tick == 1, self.finish and self.tick == 2])
        return (np.full((2, 2, 3), self.tick, dtype=np.float32),
                np.zeros((2, 2), dtype=np.float32), done, np.zeros(2, dtype=bool))

    def bridge_states(self):
        return self.states

    def step_behavior_events(self):
        return self.behavior

    def outcomes(self, done, terminated, slots, states):
        return ["win"] * int(done.sum())

    def reset(self, done):
        self.states = []
        self.behavior.fill(0)
        return np.zeros((2, 2, 3), dtype=np.float32)


class EventPool:
    def __init__(self):
        self.learner_slots = np.array([0, 1])
        self.names, self.assignments = ["target"], np.zeros(2, dtype=int)

    def act(self, observations, actions, bridge_inputs):
        return np.zeros((2, 2, actions.shape[-1]), dtype=np.int64)

    def reset(self, done):
        self.learner_slots[done] = 1 - self.learner_slots[done]


class AgentEventChecks(unittest.TestCase):
    def collect(self, worlds, requested, steps=2):
        agent = legacy()
        trainer = PPOTrainer(agent=agent, observation_spec=SCALAR, action_spec=ACTIONS,
                             device="cpu", options=PPOOptions(epochs=1))
        trainer.requirements = CollectionRequirements(events=frozenset(requested))
        pool = EventPool()
        rollout, *_ = collect_agent(
            trainer, agent, worlds, pool, np.zeros((2, 2, 3), dtype=np.float32), steps, {},
            ActorStreams(4, "cpu", 2), np.ones(2, dtype=bool), "cpu", None)
        return rollout["trajectory"]

    def test_bridge_events_follow_seats_before_reset(self):
        fields = ("scored", "died", "respawn", "placed", "broke")
        requested = {f"bridge_{prefix}{field}" for field in fields for prefix in ("", "opponent_")}
        requested.add("bridge_round_reset")
        batch = self.collect(EventWorlds(True), requested)
        self.assertEqual(batch.seat_ids.tolist(), [[0, 1], [1, 1]])
        self.assertEqual(batch.episode_start.tolist(), [[True, True], [True, False]])
        expected = {
            "bridge_scored": [[True, True], [True, False]],
            "bridge_opponent_scored": [[False, False], [False, True]],
            "bridge_died": [[False, False], [False, True]],
            "bridge_opponent_died": [[True, True], [True, False]],
            "bridge_respawn": [[False, False], [True, False]],
            "bridge_opponent_respawn": [[False, True], [False, False]],
            "bridge_placed": [[False, False], [False, True]],
            "bridge_opponent_placed": [[True, True], [True, False]],
            "bridge_broke": [[True, True], [True, False]],
            "bridge_opponent_broke": [[False, False], [False, True]],
            "bridge_round_reset": [[False, True], [True, False]],
        }
        for name, value in expected.items():
            self.assertEqual(batch.events[name].dtype, torch.bool)
            self.assertEqual(batch.events[name].tolist(), value, name)

    def test_duel_events_follow_seats_before_reset(self):
        batch = self.collect(EventWorlds(False),
                             {"duel_wind_self_launch", "duel_mace_smash", "duel_on_ground"})
        torch.testing.assert_close(batch.events["duel_wind_self_launch"],
                                   torch.tensor([[0.4, 0.8], [0.6, 0.5]]))
        self.assertEqual(batch.events["duel_mace_smash"].tolist(), [[True, True], [True, False]])
        self.assertEqual(batch.events["duel_on_ground"].tolist(), [[False, True], [False, False]])

    def test_unavailable_unknown_and_unrequested_events(self):
        with self.assertRaisesRegex(ValueError, "Unknown host collector events: missing"):
            self.collect(EventWorlds(True), {"missing"})
        with self.assertRaisesRegex(ValueError, "unavailable for duel worlds: bridge_scored"):
            self.collect(EventWorlds(False), {"bridge_scored"})
        with self.assertRaisesRegex(ValueError, "unavailable for Bridge worlds: duel_on_ground"):
            self.collect(EventWorlds(True), {"duel_on_ground"})
        with self.assertRaisesRegex(ValueError, "cannot provide requested duel"):
            self.collect(EventWorlds(False, available=False), {"duel_on_ground"})
        worlds = EventWorlds(True)
        worlds.groups[0][1].native.mcsim_bridge_state = None
        with self.assertRaisesRegex(ValueError, "cannot provide requested Bridge"):
            self.collect(worlds, {"bridge_scored"})
        selected = self.collect(EventWorlds(False), {"duel_on_ground"})
        self.assertEqual(set(selected.events), {"duel_on_ground"})
        for bridge in (False, True):
            worlds = EventWorlds(bridge, finish=False)
            with patch.object(worlds, "bridge_states", side_effect=AssertionError("unused Bridge events")), \
                    patch.object(worlds, "step_behavior_events", side_effect=AssertionError("unused duel events")):
                self.assertEqual(dict(self.collect(worlds, {}).events), {})

    def test_resident_bridge_events_require_the_new_native_capability(self):
        from simulator.training.research import resident_requirements_unsupported

        worlds = EventWorlds(True)
        worlds.build_info = {}
        basic = CollectionRequirements(events=frozenset({"bridge_scored", "bridge_opponent_scored"}))
        extended = CollectionRequirements(events=frozenset({"bridge_died", "bridge_round_reset"}))
        self.assertIsNone(resident_requirements_unsupported(basic, worlds, SCALAR))
        self.assertIn("lacks resident Bridge events", resident_requirements_unsupported(extended, worlds, SCALAR))
        worlds.build_info["cuda_resident_bridge_events_version"] = 1
        self.assertIn("lacks resident Bridge events", resident_requirements_unsupported(extended, worlds, SCALAR))
        worlds.groups[0][1].native.mcsim_register_cuda_bridge_events = object()
        self.assertIsNone(resident_requirements_unsupported(extended, worlds, SCALAR))
        wrong_world = CollectionRequirements(events=frozenset({"duel_on_ground"}))
        self.assertIn("cannot provide events", resident_requirements_unsupported(wrong_world, worlds, SCALAR))


if __name__ == "__main__":
    unittest.main()
