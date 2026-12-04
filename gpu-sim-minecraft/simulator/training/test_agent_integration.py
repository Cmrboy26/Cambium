"""Native CPU Bridge integration for the opt-in v1 agent/trainer path."""

import contextlib
from copy import deepcopy
from dataclasses import dataclass, replace
import io
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
import torch

from simulator.training import agent_runtime
from simulator.training._test_plans import TEST_SETUPS
from simulator.training.agent_api import Agent, ModelOutput, Trainer
from simulator.training.contract import bridge_observation_descriptor
from simulator.training.environment import ROOT, load_library
from simulator.training.plans import load_plan
from simulator.training.submit_form import resolve_model_configuration, write_snapshot
from simulator.training.train import main


@dataclass(frozen=True)
class ReplayFixtureOptions:
    pass


def replay_fixture_actions(spec, obs, fixed, rng):
    offset = int(random.random() * 100000) ^ int(np.random.randint(100000))
    indices = torch.stack([
        torch.full(obs.batch_shape, fixed[head.name], dtype=torch.long, device=obs.device)
        if head.name in fixed else
        (torch.randint(len(head.choices), obs.batch_shape, device=obs.device, generator=rng.generator)
         + offset) % len(head.choices)
        for head in spec.heads
    ], dim=-1)
    from simulator.training.agent_api import ActionBatch
    return ActionBatch(spec, indices, fixed=fixed)


class ReplayTrainerOnlyAgent(Agent):
    def __init__(self, *, observation_spec, action_spec, options):
        super().__init__(observation_spec, action_spec)
        self.weight = torch.nn.Parameter(torch.tensor(0.5))
        self.register_buffer("replay_calls", torch.zeros((), dtype=torch.int64))

    def forward(self, obs):
        self.replay_calls.add_(1)
        random.random()
        np.random.random()
        torch.rand(())
        return ModelOutput(value=self.weight.expand(obs.batch_shape))


class ReplayActAgent(ReplayTrainerOnlyAgent):
    def act(self, obs, *, deterministic, fixed, rng):
        self.replay_calls.add_(1)
        torch.rand(())
        return replay_fixture_actions(self.action_spec, obs, fixed, rng)


class ReplayLogitsAgent(ReplayTrainerOnlyAgent):
    def forward(self, obs):
        self.replay_calls.add_(1)
        noise = random.random() + float(np.random.random()) + torch.rand(()).item()
        logits = {}
        for head in self.action_spec.heads:
            values = torch.zeros((*obs.batch_shape, len(head.choices)), device=obs.device)
            if head.name == "movement":
                values.fill_(-1000)
                values[..., head.choices.index("forward")] = 1000
            else:
                values[..., 0] = noise
            logits[head.name] = values
        return ModelOutput(policy_logits=logits, value=self.weight.expand(obs.batch_shape))


class ReplayChangingAgent(ReplayLogitsAgent):
    def forward(self, obs):
        if self.replay_calls.item() % 2:
            return ReplayTrainerOnlyAgent.forward(self, obs)
        return super().forward(obs)


class ReplayErrorAgent(ReplayTrainerOnlyAgent):
    def forward(self, obs):
        raise ValueError("This operation requires policy logits")


class ReplayMalformedAgent(ReplayTrainerOnlyAgent):
    def forward(self, obs):
        return ModelOutput(policy_logits={"wrong": torch.zeros((*obs.batch_shape, 1), device=obs.device)})


class ReplayFixtureTrainer(Trainer):
    def __init__(self, *, agent, observation_spec, action_spec, device, options):
        self.agent, self.action_spec = agent, action_spec
        self.optimizer = torch.optim.Adam(agent.parameters(), lr=0.01)
        self.calls, self.updates = 0, 0

    def act(self, obs, *, fixed, rng):
        self.calls += 1
        torch.rand(())
        return replay_fixture_actions(self.action_spec, obs, fixed, rng)

    def update(self, batch):
        loss = (self.agent.weight - batch.rewards.mean()).square()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        return {"loss": loss.detach()}

    def state_dict(self):
        return {"calls": self.calls, "updates": self.updates, "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state):
        self.calls, self.updates = state["calls"], state["updates"]
        self.optimizer.load_state_dict(state["optimizer"])


class ReplayNeutralTrainer(ReplayFixtureTrainer):
    def act(self, obs, *, fixed, rng):
        from simulator.training.agent_api import ActionBatch
        self.calls += 1
        self.agent.replay_calls.add_(1)
        indices = torch.stack([
            torch.full(obs.batch_shape, fixed.get(head.name, head.choices.index("neutral")
                       if head.name == "movement" else 0), dtype=torch.long, device=obs.device)
            for head in self.action_spec.heads
        ], dim=-1)
        return ActionBatch(self.action_spec, indices, fixed=fixed)


class ReplayUncopyableTrainer(ReplayNeutralTrainer):
    def __deepcopy__(self, memo):
        raise TypeError("trainer cannot be copied")


class NativeAgentIntegrationChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.root = Path.cwd() / (".agent-integration-" + uuid4().hex)
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.temp = patch.object(tempfile, "tempdir", str(self.root))
        self.temp.start()
        self.addCleanup(self.temp.stop)
        self.library = str(load_library(os.environ.get("MCSIM_TEST_CPU_LIBRARY"))._name)
        environment = json.loads((TEST_SETUPS / "environment.json").read_text())
        environment["arena"] = str(TEST_SETUPS / "arena.json")
        environment.pop("spawns")
        environment.pop("equipment")
        environment["task"] = {"max_ticks": 3, "rewards": {}}
        environment["bridge"] = {"mode": {"name": "bridge", "version": 1},
            "goals": [{"min": [-6, 1, -1], "max": [-5, 3, 1]},
                      {"min": [5, 1, -1], "max": [6, 3, 1]}],
            "void_y": 0, "match": {"goals_to_win": 2, "max_ticks": 3, "cage_ticks": 0,
                "persist_blocks_on_goal": True, "arrow_refill_ticks": 0},
            "task_rewards": {"score": 2, "win": 5, "loss": -3, "opponent_score": -1}}
        path = self.root / "environment.json"
        path.write_text(json.dumps(environment))
        self.plan = {"format": "minecraft_sim_training_plan", "version": 2, "name": "agent-native",
            "seed": 42, "policy": str(TEST_SETUPS / "policy.json"), "environment": str(path),
            "bridge_observation": bridge_observation_descriptor(2),
            "model": {"format": "minecraft_sim_model", "version": 1, "name": "spatial_voxel",
                      "model_version": 1, "options": {"channels": 3, "hidden_dim": 12}},
            "learner": {"hidden_dim": 8, "epochs": 1, "minibatch_size": 2},
            "opponents": {"target": {"type": "scripted", "controller": "stationary_target"},
                          "current": {"type": "self_play"},
                          "past": {"type": "frozen_self_play", "every_updates": 1}},
            "mixtures": {"mixed": [{"id": "current", "weight": 1}, {"id": "past", "weight": 1}]},
            "stages": [{"name": "bridge", "opponents": "mixed", "controls": {"fixed": {"jump": False}},
                        "advance": {"updates": 8}}],
            "evaluations": {"held": {"stage": "bridge", "every_updates": 1, "episodes": 2, "seed": 9}},
            "snapshots": [{"name": "initial", "at_updates": 0}]}
        self.plan_path = self.root / "plan.json"
        self.plan_path.write_text(json.dumps(self.plan))
        self.output = self.root / "run"
        self.common = ["--device", "cpu", "--threads", "1", "--library", self.library,
                       "--updates", "1", "--trusted-model-module",
                       "simulator.training.example_actor_critic"]

    def launch(self, flags):
        with contextlib.redirect_stdout(io.StringIO()):
            return main(flags)

    def register_replay_fixtures(self):
        from simulator.training.agent_api import _AGENTS, _TRAINERS, register_agent, register_trainer
        for name, cls in (("replay_act_fixture", ReplayActAgent),
                          ("replay_trainer_only_fixture", ReplayTrainerOnlyAgent),
                          ("replay_logits_fixture", ReplayLogitsAgent),
                          ("replay_changing_fixture", ReplayChangingAgent),
                          ("replay_error_fixture", ReplayErrorAgent),
                          ("replay_malformed_fixture", ReplayMalformedAgent)):
            register_agent(name, 1, cls, options_type=ReplayFixtureOptions)
            self.addCleanup(_AGENTS.pop, (name, 1), None)
        for name, cls in (("replay_fixture", ReplayFixtureTrainer), ("replay_neutral", ReplayNeutralTrainer),
                          ("replay_uncopyable", ReplayUncopyableTrainer)):
            register_trainer(name, 1, cls, options_type=ReplayFixtureOptions)
            self.addCleanup(_TRAINERS.pop, (name, 1), None)

    @staticmethod
    def replay_contents(path):
        return [json.loads(line) for line in Path(path).read_text().splitlines()]

    def assert_nested_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right)
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right, strict=True):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_native_plugin_replay_rng_and_trainer_only_policy(self):
        from simulator.training import research

        self.register_replay_fixtures()
        environment_path = self.root / "environment.json"
        environment = json.loads(environment_path.read_text())
        environment["bridge"]["match"]["max_ticks"] = 12
        environment["task"]["max_ticks"] = 12
        environment_path.write_text(json.dumps(environment))
        self.plan["opponents"] = {"target": {"type": "scripted", "controller": "stationary_target"}}
        self.plan["mixtures"]["mixed"] = [{"id": "target", "weight": 1}]
        self.plan.pop("evaluations")
        self.plan.pop("snapshots")
        original = research.export_replay
        for name, actor in (("replay_act_fixture", "agent"), ("replay_trainer_only_fixture", "trainer")):
            with self.subTest(actor=actor):
                self.plan["model"] = {"format": "minecraft_sim_model", "version": 1, "name": name,
                                      "model_version": 1, "options": {}}
                self.plan_path.write_text(json.dumps(self.plan))
                reference, replay_run = self.root / (name + "-reference"), self.root / (name + "-replay")
                flags = ["--plan", str(self.plan_path), "--envs", "2", "--rollout-steps", "4",
                         "--max-ticks", "12", "--trainer", "replay_fixture", *self.common, "--updates", "2"]
                random.seed(231)
                np.random.seed(231)
                self.assertEqual(self.launch([*flags, "--output", str(reference)]), 0)
                comparisons, override_calls = [], []
                original_act = ReplayActAgent.act

                def observed_act(agent, obs, **kwargs):
                    override_calls.append(True)
                    return original_act(agent, obs, **kwargs)

                def export(*args, **kwargs):
                    rng = torch.get_rng_state().clone()
                    python_rng, numpy_rng = random.getstate(), np.random.get_state()
                    calls = kwargs["trainer"].calls
                    result = original(*args, **kwargs)
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertEqual(python_rng, random.getstate())
                    self.assert_nested_equal(numpy_rng, np.random.get_state())
                    self.assertEqual(kwargs["trainer"].calls, calls)
                    replica_args = list(args)
                    replica_args[9] = self.root / (name + "-replicas")
                    same = original(*replica_args, **kwargs)
                    varied = original(*replica_args, **{**kwargs, "replay_seed": kwargs["replay_seed"] + 1})
                    if actor == "trainer":
                        replica_args[9] = self.root / (name + "-no-probe")
                        with patch.object(research, "_replay_has_logits", return_value=False):
                            no_probe = original(*replica_args, **kwargs)
                        self.assertEqual(self.replay_contents(result), self.replay_contents(no_probe))
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertEqual(python_rng, random.getstate())
                    self.assert_nested_equal(numpy_rng, np.random.get_state())
                    self.assertEqual(kwargs["trainer"].calls, calls)
                    first, second, third = (self.replay_contents(path) for path in (result, same, varied))
                    self.assertEqual(first, second)
                    self.assertNotEqual(first[1:], third[1:])
                    self.assertEqual(first[0]["training"]["replay_actor"], actor)
                    self.assertEqual(first[0]["training"]["replay_seed"], kwargs["replay_seed"])
                    self.assertEqual((first[0]["format"], first[0]["version"]), ("minecraft_sim_replay", 4))
                    self.assertTrue(first[-1]["terminated"] or first[-1]["truncated"])
                    seat = first[0]["training"]["opponent"]["learner_slot"]
                    self.assertTrue(all(not frame["actors"][seat]["controls"]["jump"] for frame in first[2:]))
                    if actor == "trainer" and not comparisons:
                        altered = list(args)
                        plan = deepcopy(args[1])
                        plan["opponents"] = {"current": {"type": "self_play"}}
                        stage = plan["stages"][0]
                        stage["opponents"] = [{"id": "current", "weight": 1}]
                        pool = research.OpponentPool(plan["opponents"], plan["policy"], 1, "cpu",
                                                     plan["seed"], learner=args[0])
                        pool.configure(stage["opponents"], stage["controls"])
                        pool.reset(np.ones(1, dtype=bool))
                        altered[1], altered[2], altered[5] = plan, stage, pool.provenance(0)
                        altered[9] = self.root / "unsupported-opponent"
                        with self.assertRaisesRegex(ValueError, "trainer-only acting cannot control an opponent"):
                            original(*altered, **{**kwargs, "opponent_pool": pool})
                        self.assertEqual(list(altered[9].glob("*")), [])
                    comparisons.append(first)
                    return result

                random.seed(231)
                np.random.seed(231)
                with patch.object(research, "export_replay", new=export), \
                        patch.object(ReplayActAgent, "act", new=observed_act):
                    self.assertEqual(self.launch([*flags, "--output", str(replay_run),
                                                  "--replay-every-updates", "1"]), 0)
                self.assertEqual(len(comparisons), 2)
                self.assertEqual(bool(override_calls), actor == "agent")
                expected = torch.load(reference / "latest.pt", weights_only=True)
                actual = torch.load(replay_run / "latest.pt", weights_only=True)
                for key in expected["model"]:
                    torch.testing.assert_close(expected["model"][key], actual["model"][key])
                self.assertEqual(actual["model"]["agent.replay_calls"].item(),
                                 expected["model"]["agent.replay_calls"].item())
                self.assert_nested_equal(expected["trainer"], actual["trainer"])
                self.assert_nested_equal(expected["research"]["pool"], actual["research"]["pool"])
                torch.testing.assert_close(expected["rng_state"], actual["rng_state"])
                for old, new in zip(expected["actor_rngs"], actual["actor_rngs"], strict=True):
                    torch.testing.assert_close(old["state"], new["state"])

    def test_native_inherited_agent_replay_matches_served_policy_without_probe_rng(self):
        from simulator.training import research
        from simulator.training.agent_api import ActorRng, ObservationBatch
        from simulator.training.policies import fixed_indices

        self.register_replay_fixtures()
        self.plan["model"] = {"format": "minecraft_sim_model", "version": 1, "name": "replay_logits_fixture",
                              "model_version": 1, "options": {}}
        self.plan["mixtures"]["mixed"] = [{"id": "target", "weight": 1}]
        self.plan.pop("evaluations")
        self.plan.pop("snapshots")
        self.plan_path.write_text(json.dumps(self.plan))
        original_export, original_forward = research.export_replay, ReplayLogitsAgent.forward
        compared = []

        def export(*args, **kwargs):
            observations = []
            fixed = fixed_indices(args[1]["policy"], args[2]["controls"])

            def capture(agent, obs):
                if not observations:
                    observations.append(ObservationBatch(obs.spec, {name: value.clone()
                                                                    for name, value in obs.fields.items()}))
                return original_forward(agent, obs)

            with patch.object(ReplayLogitsAgent, "forward", new=capture):
                path = original_export(*args, **kwargs)
            self.assertTrue(observations)
            obs = observations[0]
            with research._preserve_replay_rng(obs.device):
                model = deepcopy(args[0]).eval()
                inputs = obs.fields["scalar"] if set(obs.fields) == {"scalar"} else dict(obs.fields)
                served = model.act(inputs, deterministic=False, fixed=fixed, rng=ActorRng(obs.device, 17))[0].tolist()
                agent = deepcopy(kwargs["agent"])
                opposing = ReplayNeutralTrainer(agent=agent, observation_spec=agent.observation_spec,
                                                 action_spec=agent.action_spec, device=obs.device,
                                                 options=ReplayFixtureOptions())
                trainer_actions = opposing.act(obs, fixed=fixed, rng=ActorRng(obs.device, 17)).indices[0].tolist()
            clone_args = list(args)
            clone_args[9] = self.root / "no-probe"
            with patch.object(research, "_replay_has_logits", return_value=True):
                no_probe = original_export(*clone_args, **kwargs)
            records = self.replay_contents(path)
            self.assertEqual(records, self.replay_contents(no_probe))
            self.assertEqual(records[0]["training"]["replay_actor"], "agent")
            movement = next(i for i, head in enumerate(kwargs["agent"].action_spec.heads)
                            if head.name == "movement")
            forward = kwargs["agent"].action_spec.heads[movement].choices.index("forward")
            neutral = kwargs["agent"].action_spec.heads[movement].choices.index("neutral")
            self.assertEqual(served[movement], forward)
            self.assertEqual(trainer_actions[movement], neutral)
            seat = records[0]["training"]["opponent"]["learner_slot"]
            self.assertGreater(len(records), 2)
            self.assertTrue(all(frame["actors"][seat]["controls"]["forward"] for frame in records[2:]))
            compared.append(True)
            return path

        for trainer_name in ("replay_neutral", "replay_uncopyable"):
            with self.subTest(trainer=trainer_name), patch.object(research, "export_replay", new=export):
                self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.root / trainer_name),
                                              "--envs", "1", "--rollout-steps", "4", "--max-ticks", "3",
                                              "--trainer", trainer_name, "--replay-every-updates", "1",
                                              *self.common]), 0)
        self.assertEqual(compared, [True, True])

    def test_native_replay_can_switch_between_agent_and_trainer(self):
        self.register_replay_fixtures()
        self.plan["model"] = {"format": "minecraft_sim_model", "version": 1, "name": "replay_changing_fixture",
                              "model_version": 1, "options": {}}
        self.plan["mixtures"]["mixed"] = [{"id": "target", "weight": 1}]
        self.plan.pop("evaluations")
        self.plan.pop("snapshots")
        self.plan_path.write_text(json.dumps(self.plan))
        self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                      "--envs", "1", "--rollout-steps", "4", "--max-ticks", "3",
                                      "--trainer", "replay_neutral", "--replay-every-updates", "1",
                                      *self.common]), 0)
        path, = (self.output / "replays").glob("*.jsonl")
        records = self.replay_contents(path)
        self.assertEqual(records[0]["training"]["replay_actor"], "mixed")
        seat = records[0]["training"]["opponent"]["learner_slot"]
        movements = [frame["actors"][seat]["controls"]["forward"] for frame in records[2:]]
        self.assertEqual(len(movements), 3)
        self.assertIn(True, movements)
        self.assertIn(False, movements)
        self.assertNotEqual(movements[0], movements[1])
        self.assertNotEqual(movements[1], movements[2])

    def test_native_replay_does_not_hide_unrelated_forward_errors(self):
        self.register_replay_fixtures()
        self.plan["mixtures"]["mixed"] = [{"id": "target", "weight": 1}]
        self.plan.pop("evaluations")
        self.plan.pop("snapshots")
        for name, message in (("replay_error_fixture", "This operation requires policy logits"),
                              ("replay_malformed_fixture", "Policy logits must match ordered action heads")):
            with self.subTest(name=name):
                self.plan["model"] = {"format": "minecraft_sim_model", "version": 1, "name": name,
                                      "model_version": 1, "options": {}}
                self.plan_path.write_text(json.dumps(self.plan))
                output = self.root / name
                with self.assertRaisesRegex(ValueError, message):
                    self.launch(["--plan", str(self.plan_path), "--output", str(output),
                                 "--envs", "1", "--rollout-steps", "4", "--max-ticks", "3",
                                 "--trainer", "replay_neutral", "--replay-every-updates", "1",
                                 *self.common])
                self.assertEqual(list((output / "replays").glob("*")), [])

    def test_native_dashboard_plugin_replay_request(self):
        from simulator.training.dashboard import RunStore
        from simulator.training.replay_requests import create_request, read_request

        original = agent_runtime.collect_agent

        def request(*args, **kwargs):
            result = original(*args, **kwargs)
            create_request(self.output)
            return result

        with patch.object(agent_runtime, "collect_agent", new=request):
            self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                          "--envs", "1", "--rollout-steps", "4", "--max-ticks", "2",
                                          "--trainer", "one_step_actor_critic", *self.common]), 0)
        request = read_request(self.output)
        self.assertEqual(request["status"], "completed")
        contents = self.replay_contents(self.output / "replays" / request["replay"])
        self.assertEqual(contents[0]["version"], 4)
        self.assertEqual(request["policy_update"], 1)
        store = RunStore(runs=[self.output], discover=False)
        identity = store.list_runs()[0]["id"]
        replay, = store.list_replays(identity)
        parsed = store.read_replay(identity, replay["id"])
        self.assertEqual(parsed["header"], contents[0])
        self.assertEqual(parsed["frames"], contents[1:])
        config = json.loads((self.output / "config.json").read_text())
        self.assertTrue(config["options"]["dashboard_replay_requests"])
        self.assertFalse(config["options"]["dashboard_analytics_requests"])

    def test_native_plugin_episode_periodic_replay(self):
        self.plan.pop("evaluations")
        self.plan_path.write_text(json.dumps(self.plan))
        self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                      "--envs", "1", "--rollout-steps", "4", "--max-ticks", "2",
                                      "--trainer", "one_step_actor_critic", "--replay-every", "1",
                                      *self.common]), 0)
        paths = sorted((self.output / "replays").glob("*.jsonl"))
        self.assertEqual(len(paths), 2)
        headers = [self.replay_contents(path)[0] for path in paths]
        self.assertEqual([header["training"]["completed_rounds"] for header in headers], [1, 2])
        self.assertEqual([header["training"]["replay_seed"] for header in headers], [43, 44])

    def test_native_plugin_replay_opponents_controls_and_seats(self):
        from simulator.training.research import OpponentPool

        self.plan.pop("evaluations")
        self.plan.pop("snapshots")
        self.plan["opponents"] = {"target": {"type": "scripted", "controller": "stationary_target"}}
        self.plan["mixtures"]["mixed"] = [{"id": "target", "weight": 1}]
        self.plan_path.write_text(json.dumps(self.plan))
        flags = ["--plan", str(self.plan_path), "--envs", "1", "--rollout-steps", "2",
                 "--max-ticks", "2", "--trainer", "one_step_actor_critic", *self.common]
        self.assertEqual(self.launch([*flags, "--output", str(self.root / "source")]), 0)
        definitions = {
            "target": {"type": "scripted", "controller": "stationary_target"},
            "current": {"type": "self_play"},
            "past": {"type": "frozen_self_play", "every_updates": 1},
            "checkpoint": {"type": "checkpoint", "path": str(self.root / "source" / "latest.pt")},
        }
        original_reset = OpponentPool.reset
        for name, definition in definitions.items():
            self.plan["opponents"] = {name: definition}
            self.plan["mixtures"]["mixed"] = [{"id": name, "weight": 1}]
            self.plan_path.write_text(json.dumps(self.plan))
            for seat in (0, 1):
                with self.subTest(opponent=name, seat=seat):
                    output = self.root / f"replay-{name}-{seat}"

                    def reset(pool, mask):
                        original_reset(pool, mask)
                        pool.learner_slots[mask] = seat

                    with patch.object(OpponentPool, "reset", new=reset):
                        self.assertEqual(self.launch([*flags, "--output", str(output),
                                                      "--replay-every-updates", "1"]), 0)
                        if name in ("current", "past") and seat == 0:
                            reference = self.root / f"no-replay-{name}"
                            self.assertEqual(self.launch([*flags, "--output", str(reference)]), 0)
                            expected = torch.load(reference / "latest.pt", weights_only=True)
                            actual = torch.load(output / "latest.pt", weights_only=True)
                            self.assert_nested_equal(expected["research"]["pool"], actual["research"]["pool"])
                            self.assert_nested_equal(expected["actor_rngs"], actual["actor_rngs"])
                            torch.testing.assert_close(expected["rng_state"], actual["rng_state"])
                    replay, = (output / "replays").glob("*.jsonl")
                    header, *frames = self.replay_contents(replay)
                    self.assertEqual(header["training"]["opponent"]["id"], name)
                    self.assertEqual(header["training"]["opponent"]["learner_slot"], seat)
                    self.assertTrue(all(not frame["actors"][seat]["controls"]["jump"] for frame in frames[1:]))
                    self.assertTrue(frames[-1]["terminated"] or frames[-1]["truncated"])

    def test_dashboard_plugin_replay_failure_is_reported_and_cleaned(self):
        from simulator.training.agent_api import ActionBatch
        from simulator.training.replay_requests import create_request, read_request

        self.register_replay_fixtures()
        self.plan["model"] = {"format": "minecraft_sim_model", "version": 1, "name": "replay_act_fixture",
                              "model_version": 1, "options": {}}
        self.plan["opponents"] = {"target": {"type": "scripted", "controller": "stationary_target"}}
        self.plan["mixtures"]["mixed"] = [{"id": "target", "weight": 1}]
        self.plan.pop("evaluations")
        self.plan_path.write_text(json.dumps(self.plan))
        original = agent_runtime.collect_agent

        def request(*args, **kwargs):
            result = original(*args, **kwargs)
            create_request(self.output)
            return result

        def bad_act(agent, obs, *, deterministic, fixed, rng):
            indices = torch.zeros((*obs.batch_shape, len(agent.action_spec.heads)),
                                  device=obs.device, dtype=torch.int64)
            jump = next(index for index, head in enumerate(agent.action_spec.heads) if head.name == "jump")
            indices[:, jump] = 1
            return ActionBatch(agent.action_spec, indices)

        with patch.object(agent_runtime, "collect_agent", new=request), patch.object(ReplayActAgent, "act", new=bad_act):
            self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                          "--envs", "1", "--rollout-steps", "4", "--max-ticks", "2",
                                          "--trainer", "replay_fixture", *self.common]), 0)
        request = read_request(self.output)
        self.assertEqual(request["status"], "failed")
        self.assertIn("fixed", request["error"].lower())
        self.assertEqual(list((self.output / "replays").glob("*")), [])
        self.assertTrue((self.output / "latest.pt").is_file())

    def native_event_trajectory(self, bridge):
        from simulator.training.example_actor_critic import OneStepActorCriticTrainer
        from simulator.training.research import OpponentPool, SampledWorlds

        environment_path = self.root / "environment.json"
        environment = json.loads(environment_path.read_text())
        if bridge:
            environment["bridge"]["goals"][1] = {"min": [-1.69, 1, -1], "max": [-1, 3, 1]}
            requested = set(agent_runtime.BRIDGE_EVENTS)
        else:
            environment.pop("bridge")
            self.plan.pop("bridge_observation")
            self.plan.pop("model")
            requested = set(agent_runtime.DUEL_EVENTS)
        environment_path.write_text(json.dumps(environment))
        self.plan["opponents"] = {"target": ({"type": "self_play"} if bridge else
                                              {"type": "scripted", "controller": "stationary_target"})}
        self.plan["mixtures"]["mixed"] = [{"id": "target", "weight": 1}]
        self.plan["stages"][0]["controls"] = {
            "fixed": {"movement": "forward" if bridge else "neutral", "jump": False, "attack": False}}
        self.plan.pop("evaluations")
        self.plan.pop("snapshots")
        self.plan_path.write_text(json.dumps(self.plan))
        originals = (OneStepActorCriticTrainer.__init__, SampledWorlds.step, OpponentPool.reset,
                     agent_runtime.collect_agent)
        states, batches = [], []

        def trainer_init(trainer, **kwargs):
            originals[0](trainer, **kwargs)
            trainer.requirements = replace(trainer.requirements, events=frozenset(requested))

        def step(worlds, actions):
            result = originals[1](worlds, actions)
            states.append(deepcopy(worlds.bridge_states()) if bridge else worlds.step_behavior_events().copy())
            return result

        def reset(pool, mask):
            previous = pool.learner_slots.copy()
            originals[2](pool, mask)
            if not getattr(pool, "_event_test_started", False):
                pool.learner_slots[:] = np.arange(pool.count) % 2
                pool._event_test_started = True
            else:
                pool.learner_slots[mask] = 1 - previous[mask]

        def collect(*args, **kwargs):
            result = originals[3](*args, **kwargs)
            batches.append(result[0]["trajectory"])
            return result

        with patch.object(OneStepActorCriticTrainer, "__init__", new=trainer_init), \
                patch.object(SampledWorlds, "step", new=step), \
                patch.object(OpponentPool, "reset", new=reset), \
                patch.object(agent_runtime, "collect_agent", new=collect):
            self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                          "--envs", "2", "--rollout-steps", "4", "--max-ticks", "2",
                                          "--trainer", "one_step_actor_critic", *self.common]), 0)
        self.assertEqual(len(states), 4)
        batch = batches[0]
        self.assertEqual(set(batch.events), requested)
        self.assertTrue(batch.terminated.any() or batch.truncated.any())
        self.assertEqual(batch.seat_ids[0].tolist(), [0, 1])
        self.assertTrue(torch.equal(batch.episode_start[1:], (batch.terminated | batch.truncated)[:-1]))
        for tick, raw in enumerate(states):
            slots = batch.seat_ids[tick].tolist()
            if bridge:
                for name, (field, opponent) in agent_runtime.BRIDGE_SEAT_EVENTS.items():
                    expected = [raw[i][field][1 - slot if opponent else slot] for i, slot in enumerate(slots)]
                    self.assertEqual(batch.events[name][tick].tolist(), expected, name)
                self.assertEqual(batch.events["bridge_round_reset"][tick].tolist(),
                                 [state["round_reset"] for state in raw])
            else:
                for name, column in agent_runtime.DUEL_EVENTS.items():
                    expected = torch.as_tensor(raw[np.arange(2), slots, column])
                    if name != "duel_wind_self_launch":
                        expected = expected.bool()
                    torch.testing.assert_close(batch.events[name][tick], expected)
        return batch

    def test_native_requested_bridge_events_survive_reset(self):
        batch = self.native_event_trajectory(True)
        self.assertEqual(batch.events["bridge_scored"][0].tolist(), [True, False])
        self.assertEqual(batch.events["bridge_opponent_scored"][0].tolist(), [False, True])
        self.assertTrue(batch.events["bridge_round_reset"][0].all())

    def test_native_requested_duel_events_survive_reset(self):
        batch = self.native_event_trajectory(False)
        self.assertTrue(batch.events["duel_on_ground"].any())

    def test_native_rejects_unavailable_event_before_stepping(self):
        from simulator.training.example_actor_critic import OneStepActorCriticTrainer
        from simulator.training.research import SampledWorlds

        original_init = OneStepActorCriticTrainer.__init__

        def trainer_init(trainer, **kwargs):
            original_init(trainer, **kwargs)
            trainer.requirements = replace(trainer.requirements, events=frozenset({"duel_on_ground"}))

        with patch.object(OneStepActorCriticTrainer, "__init__", new=trainer_init), \
                patch.object(SampledWorlds, "step", side_effect=AssertionError("unexpected step")):
            with self.assertRaisesRegex(ValueError, "unavailable for Bridge worlds: duel_on_ground"):
                self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                             "--envs", "1", "--rollout-steps", "2",
                             "--trainer", "one_step_actor_critic", *self.common])
        self.assertFalse((self.output / "latest.pt").exists())

    def test_placement_voxel_ppo_training_and_resume(self):
        self.plan["bridge_observation"] = bridge_observation_descriptor(5)
        self.plan["model"]["name"] = "placement_voxel"
        self.plan_path.write_text(json.dumps(self.plan))
        flags = ["--device", "cpu", "--threads", "1", "--library", self.library,
                 "--updates", "1", "--trusted-model-module",
                 "simulator.training.agents.placement_voxel_agent", "--trainer", "ppo"]
        self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                      "--envs", "2", "--rollout-steps", "4", *flags]), 0)
        first = torch.load(self.output / "latest.pt", weights_only=True)
        initial = torch.load(self.output / "snapshots" / "initial.pt", weights_only=True)
        self.assertEqual(first["metadata"]["bridge_observation"], bridge_observation_descriptor(5))
        self.assertEqual(first["metadata"]["model"]["name"], "placement_voxel")
        self.assertFalse(torch.equal(first["model"]["agent.encoder.0.weight"],
                                     initial["model"]["agent.encoder.0.weight"]))
        from simulator.training.serve import BridgePolicy
        policy = BridgePolicy(self.output / "latest.pt", deterministic=True)
        self.assertFalse(policy.info["minecraft_bridge_supported"])
        voxels = np.zeros((1, 5, 9, 9), dtype=np.uint8)
        voxels[0, 0, 0, 0] = 2
        request = {"protocol": 2, "session": "placement-test", "tick": 0, "players": [0],
                   "contract_hash": policy.info["contract_hash"],
                   "bridge_observation_hash": policy.info["bridge_observation_hash"],
                   "observations": {"scalar": np.zeros((1, policy.controller.contract["observation_dim"])).tolist(),
                                    "match": np.zeros((1, 17)).tolist(), "voxels": voxels.tolist()}}
        self.assertEqual(len(policy.act(request)["actions"]), 1)
        request["observations"]["voxels"][0][0][0][0] = 3
        with self.assertRaisesRegex(ValueError, "Invalid structured Bridge observation"):
            policy.observations(request)
        self.assertEqual(self.launch(["--resume", str(self.output / "latest.pt"),
                                      "--plan", str(self.plan_path), *flags]), 0)
        self.assertEqual(torch.load(self.output / "latest.pt", weights_only=True)["update"], 2)

    def test_native_training_resume_evaluation_opponents_and_fixed(self):
        self.plan["algorithm"] = {"format": "minecraft_sim_algorithm", "version": 1,
                                  "name": "one_step_actor_critic", "algorithm_version": 1,
                                  "options": {"lr": 0.001}}
        self.plan_path.write_text(json.dumps(self.plan))
        snapshot_path = self.root / "resolved.json"
        snapshot = resolve_model_configuration(load_plan(self.plan_path),
            modules=["simulator.training.example_actor_critic"], overrides={"channels": 4})
        write_snapshot(snapshot_path, snapshot)
        observed = []
        original_collect = agent_runtime.collect_agent

        def capture(*args, **kwargs):
            result = original_collect(*args, **kwargs)
            observed.append(result[0]["trajectory"])
            return result

        with patch.object(agent_runtime, "collect_agent", side_effect=capture):
            self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                          "--envs", "2", "--rollout-steps", "4", "--max-ticks", "2",
                                          "--resolved-options", str(snapshot_path), *self.common]), 0)
        first = torch.load(self.output / "latest.pt", weights_only=True)
        initial = torch.load(self.output / "snapshots" / "initial.pt", weights_only=True)
        self.assertEqual(first["format"], "minecraft_sim_agent_training")
        self.assertEqual(initial["format"], "minecraft_sim_agent_policy")
        self.assertEqual(first["trainer_identity"]["name"], "one_step_actor_critic")
        self.assertEqual(first["trainer_identity"]["options"]["lr"], 0.001)
        self.assertEqual(snapshot["trainer"]["name"], "one_step_actor_critic")
        self.assertEqual(snapshot["trainer"]["options"]["lr"], 0.001)
        self.assertEqual(first["metadata"]["model"]["options"]["channels"], 4)
        self.assertEqual(first["trainer"]["updates"], 1)
        self.assertTrue(first["trainer"]["optimizer"]["state"])
        self.assertFalse(torch.equal(first["model"]["agent.encoder.0.weight"],
                                     initial["model"]["agent.encoder.0.weight"]))
        batch = observed[0]
        jump = batch.actions.spec.heads.index(next(head for head in batch.actions.spec.heads if head.name == "jump"))
        self.assertTrue((batch.actions.indices[..., jump] == 0).all())
        self.assertTrue(batch.extras["ac_fixed"][..., jump].all())
        self.assertTrue((batch.actor_ids == torch.arange(2).unsqueeze(0) * 2 + batch.seat_ids).all())
        self.assertTrue(batch.truncated.any())
        done = batch.terminated[:-1] | batch.truncated[:-1]
        self.assertTrue(torch.equal(batch.episode_start[1:], done))
        self.assertTrue(torch.any(batch.next_observations.match[:-1, :, 2][done]
                                  != batch.observations.match[1:, :, 2][done]))
        metrics = json.loads((self.output / "metrics.jsonl").read_text().splitlines()[0])
        self.assertEqual(metrics["evaluations"]["held"]["episodes"], 2)
        self.assertEqual(metrics["rollout_backend"], "host")
        self.assertEqual(len(first["actor_rngs"]), 4)
        captured_resume = {}
        original_load = agent_runtime.ActorStreams.load_state_dict

        def capture_rng(streams, state):
            original_load(streams, state)
            captured_resume["rng"] = deepcopy(streams.state_dict())

        with patch.object(agent_runtime.ActorStreams, "load_state_dict", new=capture_rng):
            self.assertEqual(self.launch(["--resume", str(self.output / "latest.pt"), "--plan",
                                          str(self.plan_path), "--resolved-options", str(snapshot_path),
                                          *self.common]), 0)
        second = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(second["update"], 2)
        self.assertEqual(second["trainer"]["updates"], 2)
        self.assertEqual(second["trainer"]["samples_seen"], 16)
        for expected, actual in zip(first["actor_rngs"], captured_resume["rng"], strict=True):
            torch.testing.assert_close(expected["state"], actual["state"])
        self.assertTrue(any(not torch.equal(a["state"], b["state"])
                            for a, b in zip(first["actor_rngs"], second["actor_rngs"], strict=True)))
        self.assertEqual(second["research"]["resume_mode"], "fresh_episodes")
        with self.assertRaisesRegex(ValueError, "trainer identity or options differ"):
            self.launch(["--resume", str(self.output / "latest.pt"), "--trainer-options", '{"lr":0.002}', *self.common])
        different_path = self.root / "different.json"
        different = resolve_model_configuration(load_plan(self.plan_path),
            modules=["simulator.training.example_actor_critic"], overrides={"channels": 6},
            saved_identity=second["trainer_identity"])
        write_snapshot(different_path, different)
        with self.assertRaisesRegex(ValueError, "architecture"):
            self.launch(["--resume", str(self.output / "latest.pt"), "--plan", str(self.plan_path),
                         "--resolved-options", str(different_path), *self.common])

        from simulator.training import agent_api
        from simulator.training.serve import BridgePolicy, make_server
        for policy_path in (self.output / "latest.pt", self.output / "snapshots" / "initial.pt"):
            with patch.object(agent_api, "create_trainer", side_effect=AssertionError("trainer instantiated")):
                service = BridgePolicy(policy_path, deterministic=True)
            contract = service.controller.contract
            request = {"protocol": 2, "session": "agent-native", "tick": 0, "players": [0, 1],
                       "contract_hash": service.info["contract_hash"],
                       "bridge_observation_hash": service.info["bridge_observation_hash"],
                       "observations": {"scalar": [[0] * contract["observation_dim"] for _ in range(2)],
                                        "match": [[0] * len(service.info["bridge_observation"]["match_features"])
                                                  for _ in range(2)],
                                        "voxels": [[[[0] * 9 for _ in range(9)] for _ in range(5)]
                                                   for _ in range(2)]}}
            with make_server(service, 0) as server:
                worker = threading.Thread(target=server.serve_forever)
                worker.start()
                try:
                    call = Request(f"http://127.0.0.1:{server.server_port}/act",
                                   data=json.dumps(request).encode(), headers={"Content-Type": "application/json"})
                    with urlopen(call, timeout=5) as response:
                        actions = json.load(response)["actions"]
                finally:
                    server.shutdown()
                    worker.join()
            self.assertEqual(len(actions), 2)
            self.assertEqual([row[jump] for row in actions], [0, 0])
            with patch.dict(agent_api._AGENTS, {}, clear=True), \
                    patch("simulator.training.models.importlib.import_module") as importer:
                with self.assertRaisesRegex(ValueError, "not registered"):
                    BridgePolicy(policy_path)
                importer.assert_not_called()
        incompatible = deepcopy(second)
        incompatible["research"]["plan"]["bridge_observation"] = bridge_observation_descriptor(3)
        incompatible_path = self.root / "bad-descriptor.pt"
        torch.save(incompatible, incompatible_path)
        with self.assertRaisesRegex(ValueError, "descriptors disagree"):
            BridgePolicy(incompatible_path)
        incompatible = deepcopy(second)
        weights = incompatible["model"]
        weights["agent.encoder.0.weight"] = weights["agent.encoder.0.weight"].double()
        bad_weights = self.root / "bad-weights.pt"
        torch.save(incompatible, bad_weights)
        with self.assertRaisesRegex(ValueError, "tensors"):
            BridgePolicy(bad_weights)

        checkpoint_plan = deepcopy(self.plan)
        checkpoint_plan["opponents"] = {"saved": {"type": "checkpoint", "path": str(bad_weights)}}
        checkpoint_plan["mixtures"] = {"mixed": [{"id": "saved", "weight": 1}]}
        bad_checkpoint_path = self.root / "bad-checkpoint-plan.json"
        bad_checkpoint_path.write_text(json.dumps(checkpoint_plan))
        with self.assertRaisesRegex(ValueError, "tensors"):
            self.launch(["--plan", str(bad_checkpoint_path), "--output", str(self.root / "bad-opponent"),
                         "--envs", "1", "--rollout-steps", "2", *self.common])
        checkpoint_plan["opponents"] = {"saved": {"type": "checkpoint",
                                                   "path": str(self.output / "latest.pt")}}
        checkpoint_plan["mixtures"] = {"mixed": [{"id": "saved", "weight": 1}]}
        checkpoint_path = self.root / "checkpoint-plan.json"
        checkpoint_path.write_text(json.dumps(checkpoint_plan))
        self.assertEqual(self.launch(["--plan", str(checkpoint_path), "--output", str(self.root / "opponent"),
                                      "--envs", "2", "--rollout-steps", "2", "--trainer",
                                      "one_step_actor_critic", *self.common]), 0)
        result = json.loads((self.root / "opponent" / "metrics.jsonl").read_text().splitlines()[0])
        self.assertEqual(result["evaluations"]["held"]["episodes"], 2)

    def test_native_legacy_ppo_adapter_and_legacy_default(self):
        plan = deepcopy(self.plan)
        plan.pop("model")
        path = self.root / "legacy-plan.json"
        path.write_text(json.dumps(plan))
        for adapted in (True, False):
            output = self.root / ("adapted" if adapted else "legacy")
            flags = ["--plan", str(path), "--output", str(output), "--envs", "2",
                     "--rollout-steps", "2", *self.common]
            if adapted:
                flags.extend(["--trainer", "ppo", "--replay-every-updates", "1"])
            self.assertEqual(self.launch(flags), 0)
            if adapted:
                replay, = (output / "replays").glob("*.jsonl")
                self.assertEqual(self.replay_contents(replay)[0]["training"]["replay_actor"], "agent")
            saved = torch.load(output / "latest.pt", weights_only=True)
            self.assertEqual(saved["format"], "minecraft_sim_agent_training" if adapted else "minecraft_sim_ppo")
            self.assertIn("voxel_encoder.0.weight", saved["model"])
            self.assertNotIn("agent.voxel_encoder.0.weight", saved["model"])
            if adapted:
                self.assertEqual(saved["trainer_identity"]["name"], "ppo")
                self.assertEqual(saved["trainer"]["updates"], 1)
            else:
                self.assertIn("optimizer", saved)
            self.assertEqual(self.launch(["--resume", str(output / "latest.pt"), *self.common]), 0)
            resumed = torch.load(output / "latest.pt", weights_only=True)
            self.assertEqual(resumed["update"], 2)

    def test_native_agent_with_sampled_bridge_resume(self):
        path = self.root / "environment.json"
        environment = json.loads(path.read_text())
        environment["spawns"] = {
            "sample": "episode", "region": {"min": [-4, 1, -3], "max": [4, 1, 3]},
            "minimum_separation": 1}
        path.write_text(json.dumps(environment))
        flags = ["--plan", str(self.plan_path), "--output", str(self.output), "--envs", "2",
                 "--rollout-steps", "4", "--trainer", "one_step_actor_critic", *self.common]
        self.assertEqual(self.launch(flags), 0)
        first = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertIn("bridge_sampling", first["research"]["sampler"])
        self.assertEqual(self.launch(["--resume", str(self.output / "latest.pt"), *self.common]), 0)
        resumed = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(resumed["trainer"]["updates"], 2)
        self.assertEqual(resumed["research"]["resume_mode"], "fresh_episodes")

    def test_setup_algorithm_cli_override_is_restored_on_resume(self):
        self.plan["algorithm"] = {"format": "minecraft_sim_algorithm", "version": 1,
                                  "name": "one_step_actor_critic", "algorithm_version": 1,
                                  "options": {"lr": 0.001}}
        self.plan_path.write_text(json.dumps(self.plan))
        snapshot = resolve_model_configuration(load_plan(self.plan_path),
            modules=["simulator.training.example_actor_critic"], trainer_name="ppo",
            trainer_options={"gamma": 0.8})
        snapshot_path = self.root / "override-options.json"
        write_snapshot(snapshot_path, snapshot)
        flags = ["--plan", str(self.plan_path), "--output", str(self.output), "--envs", "1",
                 "--rollout-steps", "2", "--resolved-options", str(snapshot_path),
                 "--trainer", "ppo", "--trainer-options", '{"gamma":0.8}', *self.common]
        self.assertEqual(self.launch(flags), 0)
        saved = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(saved["trainer_identity"]["name"], "ppo")
        self.assertEqual(saved["trainer_identity"]["options"]["gamma"], 0.8)
        self.assertEqual(saved["research"]["plan"]["algorithm"], self.plan["algorithm"])
        self.assertEqual(self.launch(["--resume", str(self.output / "latest.pt"), "--plan",
                                      str(self.plan_path), "--resolved-options", str(snapshot_path),
                                      *self.common]), 0)
        resumed = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(resumed["trainer_identity"], saved["trainer_identity"])
        self.assertEqual(resumed["trainer"]["updates"], 2)

    def test_snapshot_defaults_to_ppo_and_trainer_module_is_explicit(self):
        snapshot_path = self.root / "agent-options.json"
        snapshot = resolve_model_configuration(load_plan(self.plan_path),
            modules=["simulator.training.example_actor_critic"], overrides={"channels": 5})
        write_snapshot(snapshot_path, snapshot)
        flags = ["--plan", str(self.plan_path), "--envs", "1", "--rollout-steps", "2",
                 "--resolved-options", str(snapshot_path), *self.common]
        self.assertEqual(self.launch([*flags, "--output", str(self.root / "default")]), 0)
        saved = torch.load(self.root / "default" / "latest.pt", weights_only=True)
        self.assertEqual(saved["trainer_identity"]["name"], "ppo")
        self.assertEqual(saved["trainer_identity"]["options"]["epochs"], 1)
        self.assertEqual(saved["metadata"]["model"]["options"]["channels"], 5)
        override_plan = load_plan(self.plan_path)
        override_plan["learner"]["lr"] = 0.002
        ppo_snapshot = resolve_model_configuration(override_plan,
            modules=["simulator.training.example_actor_critic"], overrides={"channels": 5},
            trainer_name="ppo", trainer_options={"gamma": 0.75})
        ppo_snapshot_path = self.root / "ppo-options.json"
        write_snapshot(ppo_snapshot_path, ppo_snapshot)
        ppo_flags = ["--plan", str(self.plan_path), "--envs", "1", "--rollout-steps", "2",
                     "--resolved-options", str(ppo_snapshot_path), *self.common]
        self.assertEqual(self.launch([*ppo_flags, "--output", str(self.root / "ppo-override"),
                                      "--trainer", "ppo", "--lr", "0.002",
                                      "--trainer-options", '{"gamma":0.75}']), 0)
        ppo = torch.load(self.root / "ppo-override" / "latest.pt", weights_only=True)
        self.assertEqual(ppo["trainer_identity"]["options"]["gamma"], 0.75)
        self.assertEqual(ppo["trainer_identity"]["options"]["lr"], 0.002)

        module_name = "trusted_trainer_" + uuid4().hex
        trainer_name = "trainer_" + uuid4().hex
        (self.root / (module_name + ".py")).write_text(
            "from simulator.training.agent_api import register_trainer\n"
            "from simulator.training.example_actor_critic import ActorCriticOptions, OneStepActorCriticTrainer\n"
            f"register_trainer({trainer_name!r}, 1, OneStepActorCriticTrainer, options_type=ActorCriticOptions)\n")
        self.addCleanup(sys.modules.pop, module_name, None)
        from simulator.training import agent_api
        self.addCleanup(agent_api._TRAINERS.pop, (trainer_name, 1), None)
        with patch.object(sys, "path", [str(self.root), *sys.path]):
            with self.assertRaisesRegex(ValueError, "Not registered"):
                self.launch(["--plan", str(self.plan_path), "--output", str(self.root / "denied"),
                             "--trainer", trainer_name, *self.common])
            trusted_snapshot = resolve_model_configuration(load_plan(self.plan_path),
                modules=["simulator.training.example_actor_critic"], overrides={"channels": 5},
                trainer_modules=[module_name], trainer_name=trainer_name, trainer_options={"lr": 0.001})
            trusted_path = self.root / "trusted-options.json"
            write_snapshot(trusted_path, trusted_snapshot)
            trusted_flags = ["--plan", str(self.plan_path), "--envs", "1", "--rollout-steps", "2",
                             "--resolved-options", str(trusted_path), *self.common]
            self.assertEqual(self.launch([*trusted_flags, "--output", str(self.root / "trusted"),
                                          "--trainer", trainer_name, "--trusted-trainer-module", module_name,
                                          "--trainer-options", '{"lr":0.001}']), 0)
        selected = torch.load(self.root / "trusted" / "latest.pt", weights_only=True)
        self.assertEqual(selected["trainer_identity"]["name"], trainer_name)
        self.assertEqual(selected["trainer_identity"]["options"]["lr"], 0.001)
        invalid = deepcopy(snapshot)
        invalid["trainer"] = {"name": trainer_name, "version": 1, "options": {}}
        invalid_path = self.root / "invalid-options.json"
        invalid_path.write_text(json.dumps(invalid))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.launch(["--plan", str(self.plan_path), "--resolved-options", str(invalid_path), *self.common])

    def test_strict_resident_rejects_and_auto_falls_back(self):
        flags = ["--plan", str(self.plan_path), "--envs", "1", "--rollout-steps", "2",
                 "--trainer", "one_step_actor_critic", *self.common]
        with self.assertRaisesRegex(ValueError, "Registered trainers do not yet support profiling"):
            self.launch([*flags, "--output", str(self.root / "profile"), "--profile-every", "1"])
        with self.assertRaisesRegex(ValueError, "CUDA resident collection requires --device cuda"):
            self.launch([*flags, "--output", str(self.root / "strict"), "--rollout-backend", "cuda-resident"])
        self.assertEqual(self.launch([*flags, "--output", str(self.root / "auto"),
                                      "--rollout-backend", "auto"]), 0)
        config = json.loads((self.root / "auto" / "config.json").read_text())
        self.assertEqual(config["options"]["effective_rollout_backend"], "host")
        self.assertIn("requires --device cuda", config["options"]["rollout_fallback_reason"])

    def test_resident_capabilities_and_ppo_sampling_are_explicit(self):
        from simulator.training.models import MODEL_REGISTRY
        from simulator.training.ppo_adapter import PPOOptions
        from simulator.training.research import resident_plugin_unsupported

        self.register_replay_fixtures()
        algorithm = {"name": "replay_fixture", "algorithm_version": 1}
        custom = {"name": "replay_act_fixture", "model_version": 1}
        legacy = {"name": "bridge_voxel", "model_version": 1}
        self.assertIn("agent", resident_plugin_unsupported(custom, algorithm, ReplayFixtureOptions()))
        self.assertIn("trainer", resident_plugin_unsupported(legacy, algorithm, ReplayFixtureOptions()))
        ppo = {"name": "ppo", "algorithm_version": 1}
        self.assertIn("sample_style", resident_plugin_unsupported(legacy, ppo, PPOOptions()))
        self.assertIsNone(resident_plugin_unsupported(legacy, ppo, PPOOptions(sample_style="resident")))
        with patch.dict(MODEL_REGISTRY, {("custom_legacy", 1): object()}):
            self.assertIn("does not declare resident capabilities", resident_plugin_unsupported(
                {"name": "custom_legacy", "model_version": 1}, ppo, PPOOptions(sample_style="resident")))

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("MCSIM_TEST_CUDA_LIBRARY"),
                         "CUDA and MCSIM_TEST_CUDA_LIBRARY are required")
    def test_resident_missing_event_rejects_or_reports_host_fallback(self):
        from simulator.training.example_actor_critic import OneStepActorCriticTrainer
        from simulator.training.research import SampledWorlds

        self.plan["bridge_observation"] = bridge_observation_descriptor(4)
        self.plan_path.write_text(json.dumps(self.plan))
        flags = ["--plan", str(self.plan_path), "--device", "cuda", "--threads", "1",
                 "--library", os.environ["MCSIM_TEST_CUDA_LIBRARY"], "--updates", "1",
                 "--envs", "2", "--rollout-steps", "2", "--trainer", "one_step_actor_critic",
                 "--trusted-model-module", "simulator.training.example_actor_critic"]
        original_init = OneStepActorCriticTrainer.__init__
        original_worlds_init = SampledWorlds.__init__

        def request_event(trainer, **kwargs):
            original_init(trainer, **kwargs)
            trainer.requirements = replace(trainer.requirements, events=frozenset({"bridge_died"}))

        def old_native(worlds, *args, **kwargs):
            original_worlds_init(worlds, *args, **kwargs)
            worlds.build_info = {**worlds.build_info, "cuda_resident_bridge_events_version": 0}

        with patch.object(OneStepActorCriticTrainer, "__init__", new=request_event), \
             patch.object(SampledWorlds, "__init__", new=old_native):
            with self.assertRaisesRegex(ValueError, "lacks resident Bridge events"):
                self.launch([*flags, "--output", str(self.root / "strict"), "--rollout-backend", "cuda-resident"])
            self.assertEqual(self.launch([*flags, "--output", str(self.root / "auto"), "--rollout-backend", "auto"]), 0)
        config = json.loads((self.root / "auto" / "config.json").read_text())
        self.assertEqual(config["options"]["effective_rollout_backend"], "host")
        self.assertIn("lacks resident Bridge events", config["options"]["rollout_fallback_reason"])

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("MCSIM_TEST_CUDA_LIBRARY"),
                         "CUDA and MCSIM_TEST_CUDA_LIBRARY are required")
    def test_resident_custom_trainer_collects_prereset_observations_and_resumes(self):
        from simulator.training import research
        from simulator.training.environment import Environment
        from simulator.training.example_actor_critic import OneStepActorCriticTrainer

        self.plan["bridge_observation"] = bridge_observation_descriptor(4)
        self.plan_path.write_text(json.dumps(self.plan))
        flags = ["--device", "cuda", "--rollout-backend", "cuda-resident", "--threads", "1",
                 "--library", os.environ["MCSIM_TEST_CUDA_LIBRARY"], "--updates", "1",
                 "--trusted-model-module", "simulator.training.example_actor_critic"]
        captured, native_events = [], []
        original = research.ResidentCollector.collect
        original_init = OneStepActorCriticTrainer.__init__
        original_step = Environment.step_cuda_resident_async

        def request_events(trainer, **kwargs):
            original_init(trainer, **kwargs)
            trainer.requirements = replace(trainer.requirements,
                                           events=agent_runtime.BRIDGE_EVENTS)

        def capture(collector, *args, **kwargs):
            result = original(collector, *args, **kwargs)
            captured.append(result[0]["trajectory"])
            return result

        def capture_step(environment):
            observations, outputs = original_step(environment)
            if "bridge_events" in outputs:
                native_events.append({name: outputs[name].clone() for name in ("bridge_scored", "bridge_events")})
            return observations, outputs

        with patch.object(OneStepActorCriticTrainer, "__init__", new=request_events), \
                patch.object(research.ResidentCollector, "collect", new=capture), \
                patch.object(Environment, "step_cuda_resident_async", new=capture_step):
            self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                          "--envs", "2", "--rollout-steps", "4", "--max-ticks", "2",
                                          "--trainer", "one_step_actor_critic", *flags]), 0)
        batch = captured[0]
        self.assertEqual(batch.version, 1)
        self.assertIsNotNone(batch.next_observations)
        self.assertEqual(set(batch.events), agent_runtime.BRIDGE_EVENTS)
        self.assertEqual(batch.events["bridge_scored"].dtype, torch.bool)
        indices = torch.arange(2, device=batch.seat_ids.device)
        columns = {"died": 0, "respawn": 1, "placed": 2, "broke": 3}
        for tick, raw in enumerate(native_events[:4]):
            slots = batch.seat_ids[tick]
            for name, (field, opponent) in agent_runtime.BRIDGE_SEAT_EVENTS.items():
                seats = 1 - slots if opponent else slots
                expected = (raw["bridge_scored"][indices, seats] if field == "scored" else
                            raw["bridge_events"][indices, seats, columns[field]])
                self.assertTrue(torch.equal(batch.events[name][tick], expected.bool()), name)
            self.assertTrue(torch.equal(batch.events["bridge_round_reset"][tick],
                                        raw["bridge_events"][indices, slots, 4].bool()))
        done = batch.terminated[:-1] | batch.truncated[:-1]
        self.assertTrue(done.any())
        self.assertTrue(torch.equal(batch.episode_start[1:], done))
        self.assertTrue(torch.any(batch.next_observations.match[:-1, :, 2][done]
                                  != batch.observations.match[1:, :, 2][done]))
        checkpoint = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(checkpoint["actor_rng_mode"], "resident-batched-v1")
        self.assertEqual(checkpoint["research"]["rollout_backend"], "cuda-resident")
        self.assertEqual(checkpoint["trainer"]["updates"], 1)
        self.assertTrue(checkpoint["trainer"]["optimizer"]["state"])
        self.assertEqual(self.launch(["--resume", str(self.output / "latest.pt"), *flags]), 0)
        resumed = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(resumed["trainer"]["updates"], 2)

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("MCSIM_TEST_CUDA_LIBRARY"),
                         "CUDA and MCSIM_TEST_CUDA_LIBRARY are required")
    def test_resident_registered_custom_agent_reuses_ppo(self):
        self.plan["bridge_observation"] = bridge_observation_descriptor(4)
        self.plan.pop("evaluations")
        self.plan_path.write_text(json.dumps(self.plan))
        flags = ["--device", "cuda", "--rollout-backend", "cuda-resident", "--threads", "1",
                 "--library", os.environ["MCSIM_TEST_CUDA_LIBRARY"], "--updates", "1",
                 "--trainer", "ppo", "--trainer-options", '{"sample_style":"resident"}',
                 "--trusted-model-module", "simulator.training.agents.example_actor_critic"]
        self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                      "--envs", "2", "--rollout-steps", "4", "--max-ticks", "2", *flags]), 0)
        checkpoint = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(checkpoint["trainer_identity"]["name"], "ppo")
        self.assertEqual(checkpoint["trainer"]["updates"], 1)
        self.assertTrue(checkpoint["trainer"]["optimizer"]["state"])
        self.assertEqual(checkpoint["actor_rng_mode"], "resident-batched-v1")
        self.assertEqual(self.launch(["--resume", str(self.output / "latest.pt"), *flags]), 0)
        resumed = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(resumed["trainer"]["updates"], 2)

    def check_deep_voxel_ppo_training(self, device, library):
        self.plan["bridge_observation"] = bridge_observation_descriptor(4)
        self.plan["model"] = {"format": "minecraft_sim_model", "version": 1, "name": "deep_voxel",
                              "model_version": 1, "options": {"channels": 3, "hidden_dim": 12,
                                                               "hidden_layers": 3}}
        self.plan["mixtures"]["target"] = [{"id": "target", "weight": 1}]
        self.plan["stages"][0]["opponents"] = "target"
        self.plan.pop("evaluations")
        self.plan_path.write_text(json.dumps(self.plan))
        flags = ["--device", device, "--threads", "1", "--library", library, "--updates", "1",
                 "--trainer", "ppo", "--trusted-model-module", "simulator.training.agents.deep_voxel_agent"]
        if device == "cuda":
            flags.extend(["--rollout-backend", "cuda-resident",
                          "--trainer-options", '{"sample_style":"resident"}'])
        self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                      "--envs", "2", "--rollout-steps", "4", "--max-ticks", "2", *flags]), 0)
        initial = torch.load(self.output / "snapshots/initial.pt", weights_only=True)
        checkpoint = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(checkpoint["metadata"]["model"]["name"], "deep_voxel")
        self.assertEqual(checkpoint["metadata"]["model"]["options"]["hidden_layers"], 3)
        self.assertEqual(checkpoint["trainer_identity"]["name"], "ppo")
        config = json.loads((self.output / "config.json").read_text())
        self.assertEqual(config["metadata"]["model"], checkpoint["metadata"]["model"])
        self.assertEqual(config["metadata"]["trainer"], checkpoint["trainer_identity"])
        self.assertEqual(config["metadata"]["model_parameters"],
                         sum(tensor.numel() for tensor in checkpoint["model"].values()))
        self.assertEqual(checkpoint["trainer"]["updates"], 1)
        self.assertTrue(checkpoint["trainer"]["optimizer"]["state"])
        self.assertTrue(any("hidden.4.weight" in key for key in checkpoint["model"]))
        self.assertTrue(any(not torch.equal(value, initial["model"][key])
                            for key, value in checkpoint["model"].items()))
        expected_backend = "cuda-resident" if device == "cuda" else "host"
        self.assertEqual(checkpoint["research"]["rollout_backend"], expected_backend)
        self.assertEqual(self.launch(["--resume", str(self.output / "latest.pt"), *flags]), 0)
        resumed = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(resumed["trainer"]["updates"], 2)
        self.assertEqual(resumed["metadata"]["model"], checkpoint["metadata"]["model"])
        from simulator.training.serve import BridgePolicy
        service = BridgePolicy(self.output / "latest.pt", deterministic=True)
        request = {"protocol": 2, "session": "deep-voxel", "tick": 0, "players": [0, 1],
                   "contract_hash": service.info["contract_hash"],
                   "bridge_observation_hash": service.info["bridge_observation_hash"],
                   "observations": {
                       "scalar": [[0] * service.controller.contract["observation_dim"] for _ in range(2)],
                       "match": [[0] * len(service.info["bridge_observation"]["match_features"]) for _ in range(2)],
                       "voxels": [[[[0] * 9 for _ in range(9)] for _ in range(5)] for _ in range(2)]}}
        actions = service.act(request)["actions"]
        self.assertEqual(len(actions), 2)
        self.assertTrue(all(len(row) == len(service.controller.contract["actions"]) for row in actions))

    def test_deep_voxel_ppo_host_training_and_resume(self):
        self.check_deep_voxel_ppo_training("cpu", self.library)

    def check_v2_opponent_on_v3(self, device, library, model_name, module):
        from backend.fast_rl_model import BridgeActorCritic
        from simulator.training.plans import load_plan

        contract = load_plan(self.plan_path)["policy"]
        source = bridge_observation_descriptor(2)
        model = BridgeActorCritic(contract["observation_dim"], source, 8,
                                  dict(zip(contract["action_names"], contract["action_sizes"])))
        checkpoint_path = self.root / "v2-opponent.pt"
        torch.save({"format": "minecraft_sim_ppo", "version": 1, "model": model.state_dict(),
                    "metadata": {"schema": contract, "contract": contract, "hidden_dim": 8,
                                 "players_per_environment": 2, "learner": "opponent_pool",
                                 "bridge_observation": source,
                                 "scenario": {"experimental_bridge": {"mode": {"name": "bridge", "version": 1}}},
                                 "controls": {"fixed": {}}}}, checkpoint_path)
        self.plan["bridge_observation"] = bridge_observation_descriptor(3)
        if model_name == "bridge_voxel":
            self.plan.pop("model")
        else:
            self.plan["model"] = {"format": "minecraft_sim_model", "version": 1, "name": model_name,
                                  "model_version": 1, "options": {"channels": 3, "hidden_dim": 12}}
        self.plan["opponents"]["legacy"] = {"type": "checkpoint", "path": str(checkpoint_path),
                                              "observation_adapter": "bridge_v2_on_v3"}
        self.plan["mixtures"]["mixed"] = [{"id": "legacy", "weight": 1}, {"id": "past", "weight": 1}]
        self.plan["mixtures"]["legacy"] = [{"id": "legacy", "weight": 1}]
        self.plan["evaluations"]["held"]["overrides"] = {"opponents": "legacy"}
        from simulator.training.plans import resolve_plan
        incompatible = deepcopy(self.plan)
        incompatible["bridge_observation"] = source
        with self.assertRaisesRegex(ValueError, "requires a version-3 Bridge plan"):
            resolve_plan(incompatible, self.root)
        incompatible = deepcopy(self.plan)
        incompatible["opponents"]["legacy"]["observation_adapter"] = "unknown"
        with self.assertRaisesRegex(ValueError, "Unsupported checkpoint observation adapter"):
            resolve_plan(incompatible, self.root)
        self.plan_path.write_text(json.dumps(self.plan))
        flags = ["--device", device, "--threads", "1", "--library", library, "--updates", "1"]
        if module is not None:
            flags.extend(["--trainer", "ppo", "--trusted-model-module", module])
        if device == "cuda":
            flags.extend(["--rollout-backend", "cuda-resident",
                          "--trainer-options", '{"sample_style":"resident"}'])
        self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                      "--envs", "4", "--rollout-steps", "4", "--max-ticks", "3", *flags]), 0)
        first = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(first["metadata"]["bridge_observation"], bridge_observation_descriptor(3))
        self.assertEqual(first["research"]["rollout_backend"], "cuda-resident" if device == "cuda" else "host")
        row = json.loads((self.output / "metrics.jsonl").read_text().splitlines()[0])
        controller = row["evaluations"]["held"]["opponents"][0]["controller"]
        self.assertEqual(controller["bridge_observation"], source)
        self.assertEqual(controller["input_bridge_observation"], bridge_observation_descriptor(3))
        self.assertEqual(controller["observation_adapter"], "bridge_v2_on_v3")
        if device == "cuda":
            self.assertEqual(row["evaluations"]["held"]["backend"], "cuda-resident")
        self.assertEqual(self.launch(["--resume", str(self.output / "latest.pt"), *flags]), 0)
        resumed = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(resumed["update"], 2)

    def test_v2_opponent_adapter_host_training_and_resume(self):
        self.check_v2_opponent_on_v3("cpu", self.library, "spatial_voxel",
                                    "simulator.training.agents.example_actor_critic")

    def test_v2_opponent_adapter_legacy_host_training_and_resume(self):
        self.check_v2_opponent_on_v3("cpu", self.library, "bridge_voxel", None)

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("MCSIM_TEST_CUDA_LIBRARY"),
                         "CUDA and MCSIM_TEST_CUDA_LIBRARY are required")
    def test_v2_opponent_adapter_resident_training_and_resume(self):
        self.check_v2_opponent_on_v3("cuda", os.environ["MCSIM_TEST_CUDA_LIBRARY"], "deep_voxel",
                                    "simulator.training.agents.deep_voxel_agent")

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("MCSIM_TEST_CUDA_LIBRARY"),
                         "CUDA and MCSIM_TEST_CUDA_LIBRARY are required")
    def test_placement_voxel_ppo_resident_training_and_resume(self):
        self.plan["bridge_observation"] = bridge_observation_descriptor(5)
        self.plan["model"]["name"] = "placement_voxel"
        self.plan_path.write_text(json.dumps(self.plan))
        flags = ["--device", "cuda", "--rollout-backend", "cuda-resident", "--threads", "1",
                 "--library", os.environ["MCSIM_TEST_CUDA_LIBRARY"], "--updates", "1",
                 "--trusted-model-module", "simulator.training.agents.placement_voxel_agent",
                 "--trainer", "ppo", "--trainer-options", '{"sample_style":"resident"}']
        self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                      "--envs", "2", "--rollout-steps", "4", *flags]), 0)
        saved = torch.load(self.output / "latest.pt", weights_only=True)
        self.assertEqual(saved["metadata"]["bridge_observation"], bridge_observation_descriptor(5))
        metrics = json.loads((self.output / "metrics.jsonl").read_text().splitlines()[0])
        self.assertEqual(metrics["rollout_backend"], "cuda-resident")
        self.assertEqual(self.launch(["--resume", str(self.output / "latest.pt"),
                                      "--plan", str(self.plan_path), *flags]), 0)
        self.assertEqual(torch.load(self.output / "latest.pt", weights_only=True)["update"], 2)

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("MCSIM_TEST_CUDA_LIBRARY"),
                         "CUDA and MCSIM_TEST_CUDA_LIBRARY are required")
    def test_deep_voxel_ppo_resident_training_and_resume(self):
        self.check_deep_voxel_ppo_training("cuda", os.environ["MCSIM_TEST_CUDA_LIBRARY"])

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("MCSIM_TEST_CUDA_LIBRARY"),
                         "CUDA and MCSIM_TEST_CUDA_LIBRARY are required")
    def test_resident_bridge_events_survive_curriculum_recreation(self):
        from simulator.training import research
        from simulator.training.example_actor_critic import OneStepActorCriticTrainer

        self.plan["bridge_observation"] = bridge_observation_descriptor(4)
        first = self.plan["stages"][0]
        first["advance"] = {"updates": 1}
        second = deepcopy(first)
        second["name"] = "next"
        second["advance"] = {"updates": 4}
        self.plan["stages"].append(second)
        self.plan.pop("evaluations")
        self.plan.pop("snapshots")
        self.plan_path.write_text(json.dumps(self.plan))
        captured = []
        original_init = OneStepActorCriticTrainer.__init__
        original_collect = research.ResidentCollector.collect

        def request_events(trainer, **kwargs):
            original_init(trainer, **kwargs)
            trainer.requirements = replace(trainer.requirements, events=frozenset({"bridge_died"}))

        def capture(collector, *args, **kwargs):
            result = original_collect(collector, *args, **kwargs)
            captured.append(result[0]["trajectory"])
            return result

        flags = ["--device", "cuda", "--rollout-backend", "cuda-resident", "--threads", "1",
                 "--library", os.environ["MCSIM_TEST_CUDA_LIBRARY"], "--updates", "2",
                 "--trainer", "one_step_actor_critic", "--trusted-model-module",
                 "simulator.training.example_actor_critic"]
        with patch.object(OneStepActorCriticTrainer, "__init__", new=request_events), \
             patch.object(research.ResidentCollector, "collect", new=capture):
            self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                          "--envs", "2", "--rollout-steps", "2", *flags]), 0)
        self.assertEqual(len(captured), 2)
        self.assertEqual([set(batch.events) for batch in captured], [{"bridge_died"}, {"bridge_died"}])

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("MCSIM_TEST_CUDA_LIBRARY"),
                         "CUDA and MCSIM_TEST_CUDA_LIBRARY are required")
    def test_registered_bridge_resident_decisions_have_no_host_transfers_or_waits(self):
        from simulator.training import research
        from torch.utils._python_dispatch import TorchDispatchMode

        self.plan["bridge_observation"] = bridge_observation_descriptor(4)
        self.plan.pop("model")
        self.plan_path.write_text(json.dumps(self.plan))
        flags = ["--device", "cuda", "--rollout-backend", "cuda-resident", "--threads", "1",
                 "--library", os.environ["MCSIM_TEST_CUDA_LIBRARY"], "--updates", "1",
                 "--trainer", "ppo", "--trainer-options", '{"sample_style":"resident"}']
        self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                      "--envs", "2", "--rollout-steps", "4", "--max-ticks", "2", *flags]), 0)
        original_collect = research.ResidentCollector.collect
        scopes = []
        scalar_fills = []

        class ScalarTrace(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if scopes and func == torch.ops.aten.fill_.Tensor:
                    scalar_fills.append(args[1].device.type)
                if scopes and func == torch.ops.aten._local_scalar_dense.default and args[0].is_cuda:
                    raise AssertionError("Resident decision read a CUDA scalar")
                return func(*args, **(kwargs or {}))

        scopes.append(None)
        try:
            with ScalarTrace(), self.assertRaisesRegex(AssertionError, "read a CUDA scalar"):
                torch.ones((), device="cuda").item()
        finally:
            scopes.pop()

        def collect(collector, *args, **kwargs):
            original_act, original_reset = collector.pool.act, collector.pool.reset

            def act(*args, **kwargs):
                scope = torch.profiler.record_function("mcsim_registered_bridge_decision")
                scope.__enter__()
                scopes.append(scope)
                return original_act(*args, **kwargs)

            def reset(*args, **kwargs):
                result = original_reset(*args, **kwargs)
                scopes.pop().__exit__(None, None, None)
                return result

            with patch.object(collector.pool, "act", side_effect=act), \
                    patch.object(collector.pool, "reset", side_effect=reset):
                return original_collect(collector, *args, **kwargs)

        with patch.object(research.ResidentCollector, "collect", new=collect), \
                ScalarTrace(), \
                torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as profiler:
            self.assertEqual(self.launch(["--resume", str(self.output / "latest.pt"), *flags]), 0)
        names, prohibited, cpu_scalar_items = [], [], 0
        for event in profiler.events():
            parent = event.cpu_parent
            ancestry = []
            while parent is not None:
                ancestry.append(parent.name)
                if parent.name == "mcsim_registered_bridge_decision":
                    names.append(event.name)
                    if event.name in ("aten::item", "aten::_local_scalar_dense") and "aten::fill_" in ancestry:
                        cpu_scalar_items += event.name == "aten::item"
                    elif event.name.startswith(("cudaDeviceSynchronize", "cudaStreamSynchronize",
                                                "cudaEventSynchronize", "aten::item", "aten::_local_scalar_dense")):
                        prohibited.append((event.name, tuple(ancestry)))
                    if event.name.startswith("cudaMemcpy"):
                        kernels = event.cpu_parent.kernels
                        if not kernels or any(not kernel.name.startswith("Memcpy DtoD") for kernel in kernels):
                            prohibited.append((event.name, tuple(ancestry)))
                    break
                parent = parent.cpu_parent
        self.assertFalse(scopes)
        self.assertIn("cudaLaunchKernel", names)
        self.assertFalse(prohibited, prohibited)
        self.assertEqual(len(scalar_fills), cpu_scalar_items)
        self.assertTrue(all(device == "cpu" for device in scalar_fills), scalar_fills)

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("MCSIM_TEST_CUDA_LIBRARY"),
                         "CUDA and MCSIM_TEST_CUDA_LIBRARY are required")
    def test_resident_legacy_ppo_migration_matches_original_resume(self):
        from simulator.training import research

        self.plan["bridge_observation"] = bridge_observation_descriptor(4)
        self.plan.pop("model")
        self.plan_path.write_text(json.dumps(self.plan))
        flags = ["--device", "cuda", "--rollout-backend", "cuda-resident", "--threads", "1",
                 "--library", os.environ["MCSIM_TEST_CUDA_LIBRARY"], "--updates", "1"]
        self.assertEqual(self.launch(["--plan", str(self.plan_path), "--output", str(self.output),
                                      "--envs", "2", "--rollout-steps", "4", "--max-ticks", "2", *flags]), 0)
        source = self.output / "latest.pt"
        original_bytes = source.read_bytes()
        reference_dir, migrated_dir = self.root / "reference", self.root / "migrated"
        self.assertEqual(self.launch(["--resume", str(source), "--output", str(reference_dir), *flags]), 0)
        captured = []
        original_collect = research.ResidentCollector.collect

        def capture(collector, *args, **kwargs):
            result = original_collect(collector, *args, **kwargs)
            captured.append(result[0]["trajectory"])
            return result

        with patch.object(research.ResidentCollector, "collect", new=capture):
            self.assertEqual(self.launch(["--resume", str(source), "--output", str(migrated_dir),
                                          "--migrate-legacy-ppo", "--trainer", "ppo",
                                          "--trainer-options", '{"sample_style":"resident"}',
                                          "--replay-every-updates", "1", *flags]), 0)
        self.assertEqual(source.read_bytes(), original_bytes)
        batch = captured[0]
        self.assertEqual(batch.version, 2)
        self.assertIsNone(batch.next_observations)
        self.assertIn("ppo_next_value", batch.extras)
        reference = torch.load(reference_dir / "latest.pt", weights_only=True)
        migrated = torch.load(migrated_dir / "latest.pt", weights_only=True)
        self.assertEqual(migrated["trainer"]["updates"], 2)
        self.assertEqual(migrated["actor_rng_mode"], "resident-batched-v1")
        self.assertEqual(migrated["research"]["migration"]["source_format"], "minecraft_sim_ppo")
        self.assertEqual(reference["model"].keys(), migrated["model"].keys())
        for name in reference["model"]:
            torch.testing.assert_close(migrated["model"][name], reference["model"][name], rtol=2e-5, atol=2e-6)
        reference_optimizer, migrated_optimizer = reference["optimizer"], migrated["trainer"]["optimizer"]
        self.assertEqual(reference_optimizer["param_groups"], migrated_optimizer["param_groups"])
        self.assertEqual(reference_optimizer["state"].keys(), migrated_optimizer["state"].keys())
        for parameter, state in reference_optimizer["state"].items():
            self.assertEqual(state.keys(), migrated_optimizer["state"][parameter].keys())
            for name, value in state.items():
                torch.testing.assert_close(migrated_optimizer["state"][parameter][name], value,
                                           rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(migrated["research"]["resident_rng"]["learner_rng"],
                                   reference["research"]["resident_rng"]["learner_rng"])
        self.assertEqual(self.launch(["--resume", str(migrated_dir / "latest.pt"), *flags]), 0)
        resumed = torch.load(migrated_dir / "latest.pt", weights_only=True)
        self.assertEqual(resumed["trainer"]["updates"], 3)
        self.assertEqual(resumed["research"]["migration"], migrated["research"]["migration"])

        replay, = (migrated_dir / "replays").glob("*.jsonl")
        self.assertEqual(self.replay_contents(replay)[0]["training"]["replay_actor"], "agent")
        from simulator.training.serve import BridgePolicy
        service = BridgePolicy(migrated_dir / "latest.pt", deterministic=True)
        contract = service.controller.contract
        request = {"protocol": 2, "session": "resident", "tick": 0, "players": [0, 1],
                   "contract_hash": service.info["contract_hash"],
                   "bridge_observation_hash": service.info["bridge_observation_hash"],
                   "observations": {"scalar": [[0] * contract["observation_dim"] for _ in range(2)],
                                    "match": [[0] * len(service.info["bridge_observation"]["match_features"])
                                              for _ in range(2)],
                                    "voxels": [[[[0] * 9 for _ in range(9)] for _ in range(5)]
                                               for _ in range(2)]}}
        self.assertEqual(len(service.act(request)["actions"]), 2)

        checkpoint_plan = deepcopy(self.plan)
        checkpoint_plan["opponents"] = {"saved": {"type": "checkpoint",
                                                    "path": str(migrated_dir / "latest.pt")}}
        checkpoint_plan["mixtures"] = {"mixed": [{"id": "saved", "weight": 1}]}
        checkpoint_path = self.root / "resident-checkpoint-plan.json"
        checkpoint_path.write_text(json.dumps(checkpoint_plan))
        self.assertEqual(self.launch(["--plan", str(checkpoint_path), "--output", str(self.root / "opponent"),
                                      "--envs", "2", "--rollout-steps", "4", "--max-ticks", "2",
                                      "--trainer", "ppo", "--trainer-options", '{"sample_style":"resident"}',
                                      *flags]), 0)


if __name__ == "__main__":
    unittest.main()
