import contextlib
import importlib.util
import io
import json
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
import torch

from backend.fast_rl_model import ActorCritic, BridgeActorCritic
from simulator.training import agent_api
from simulator.training.agent_api import ActionBatch, ActorRng, Agent, ModelOutput, register_agent
from simulator.training.contract import bridge_observation_descriptor, from_legacy, validate_contract
from simulator.training.controllers import CheckpointController, FrozenSelfPlayController, SelfPlayController
from simulator.training.environment import SCHEMA
from simulator.training.example_voxel_agent import VoxelOptions
from simulator.training.model_options import discover_options
from simulator.training.models import (checkpoint_model_descriptor, create_model, legacy_model_descriptor,
                                       model_identity, resolve_model_descriptor)
from simulator.training.serve import BridgeDuelPolicy, BridgePolicy, Policy, make_server


ROOT = Path(__file__).resolve().parents[2]
BRIDGE = bridge_observation_descriptor(2)


def descriptor(name, options=None):
    return {"format": "minecraft_sim_model", "version": 1, "name": name,
            "model_version": 1, "options": {} if options is None else options}


def policy():
    result = from_legacy(SCHEMA)
    for action in result["actions"]:
        if action["name"] in ("movement", "jump", "yaw"):
            action["values"].reverse()
    return validate_contract(result)


def make_model(architecture, contract, bridge=BRIDGE, backend="host"):
    return create_model(architecture, contract["observation_dim"], bridge, 16,
                        dict(zip(contract["action_names"], contract["action_sizes"])),
                        policy=contract, backend=backend)


def inputs(contract, count=2):
    return {"scalar": torch.zeros(count, contract["observation_dim"]),
            "match": torch.zeros(count, len(BRIDGE["match_features"])),
            "voxels": torch.zeros(count, 5, 9, 9, dtype=torch.uint8)}


@dataclass
class ActingOptions:
    offset: int = 0


class ActingAgent(Agent):
    def __init__(self, observation_spec, action_spec, options):
        super().__init__(observation_spec, action_spec)
        self.bias = torch.nn.Parameter(torch.tensor(float(options.offset)))

    def forward(self, obs):
        return ModelOutput()

    def act(self, obs, *, deterministic, fixed, rng):
        selected = []
        for head in self.action_spec.heads:
            if head.name in fixed:
                choice = torch.full(obs.batch_shape, fixed[head.name], device=obs.device, dtype=torch.int64)
            elif head.name == "movement":
                choice = ((obs.scalar[:, 0] + self.bias > 0).long() if deterministic else
                          (torch.rand(obs.batch_shape, generator=rng.generator, device=obs.device) >= 0.5).long())
            else:
                choice = torch.zeros(obs.batch_shape, device=obs.device, dtype=torch.int64)
            selected.append(choice)
        return ActionBatch(self.action_spec, torch.stack(selected, dim=-1))


def acting_factory(*, observation_spec, action_spec, options):
    return ActingAgent(observation_spec, action_spec, options)


class PluginModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.registry = patch.dict(agent_api._AGENTS)
        self.registry.start()
        self.addCleanup(self.registry.stop)
        register_agent("test_acting_agent", 1, acting_factory, options_type=ActingOptions)
        self.contract = policy()
        self.path = ROOT / f".plugin-model-test-{uuid4().hex}.pt"
        self.addCleanup(self.path.unlink, missing_ok=True)

    def checkpoint(self, model, bridge=BRIDGE, controls=None):
        scenario = json.loads((ROOT / "simulator/tests/reset_environment.json").read_text())
        if bridge is not None:
            scenario["experimental_bridge"] = {
                "mode": {"name": "bridge", "version": 1},
                "goals": [{"min": [0, 1, 2.4], "max": [1, 3, 2.9]},
                          {"min": [0, 1, -1.1], "max": [1, 3, -0.8]}],
                "void_y": -2,
                "match": {"goals_to_win": 2, "max_ticks": 100, "cage_ticks": 0,
                          "persist_blocks_on_goal": True, "arrow_refill_ticks": 0},
                "task_rewards": {"score": 2.0, "win": 5.0, "loss": -3.0},
            }
        metadata = {"schema": self.contract, "contract": self.contract, "scenario": scenario,
                    "hidden_dim": 16, "max_ticks": 300, "players_per_environment": 2,
                    "learner": "opponent_pool", "model": model_identity(model),
                    "controls": controls or {"fixed": {}}}
        if bridge is not None:
            metadata["bridge_observation"] = bridge
        torch.save({"format": "minecraft_sim_ppo", "version": 1, "metadata": metadata,
                    "model": model.state_dict()}, self.path)
        return metadata

    def agent_envelope(self, kind, bridge=BRIDGE):
        saved = torch.load(self.path, weights_only=True)
        metadata = saved["metadata"]
        metadata["experiment"] = {"stage": "combat", "stage_index": 0}
        saved.update(format=kind, update=1, samples=2,
                     trainer_identity={"name": "untrusted", "module": "never.import.this"},
                     trainer={"unused": torch.tensor(123)})
        if kind == "minecraft_sim_agent_training":
            plan = {"model": deepcopy(metadata["model"]), "policy": deepcopy(self.contract)}
            if bridge is not None:
                plan["bridge_observation"] = deepcopy(bridge)
            saved["research"] = {"plan": plan, "stage_index": 0, "progress": {"updates": 1}}
        else:
            metadata["snapshot"] = {"name": "test", "update": 1, "stage_updates": 1}
        torch.save(saved, self.path)
        return saved

    def test_legacy_factories_and_old_state_dicts(self):
        sizes = dict(zip(self.contract["action_names"], self.contract["action_sizes"]))
        for observation, legacy in ((None, ActorCritic(self.contract["observation_dim"], 16, action_sizes=sizes)),
                                    (BRIDGE, BridgeActorCritic(self.contract["observation_dim"], BRIDGE, 16, sizes))):
            model = make_model(legacy_model_descriptor(observation), self.contract, observation)
            self.assertEqual(list(model.state_dict()), list(legacy.state_dict()))
            model.load_state_dict(legacy.state_dict(), strict=True)
            sample = inputs(self.contract) if observation else inputs(self.contract)["scalar"]
            expected, values = legacy(sample)
            actual, result = model(sample)
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name])
            torch.testing.assert_close(result, values)
            self.assertEqual(checkpoint_model_descriptor({}, observation), legacy_model_descriptor(observation))

    def test_options_semantics_and_trust(self):
        architecture = descriptor("example_voxel_cnn", {"channels": 3})
        model = make_model(architecture, self.contract)
        self.assertEqual(model_identity(model)["options"], {"channels": 3, "hidden_dim": 64})
        self.assertEqual(resolve_model_descriptor(architecture), model_identity(model))
        self.assertEqual(architecture["options"], {"channels": 3})
        self.assertEqual(discover_options(VoxelOptions)["fields"]["channels"]["min"], 1)
        self.assertEqual(tuple((head.name, head.choices) for head in model.agent.action_spec.heads),
                         tuple((head["name"], tuple(head["values"])) for head in self.contract["actions"]))
        for options in ({"channels": 0}, {"channels": True}, {"extra": 1}):
            with self.assertRaises(ValueError):
                make_model(descriptor("example_voxel_cnn", options), self.contract)
        with self.assertRaisesRegex(ValueError, "complete semantic policy"):
            create_model(architecture, self.contract["observation_dim"], BRIDGE, 16,
                         dict(zip(self.contract["action_names"], self.contract["action_sizes"])))
        with self.assertRaisesRegex(ValueError, "backend"):
            make_model(architecture, self.contract, backend="resident")
        with patch("simulator.training.models.importlib.import_module") as importer:
            with self.assertRaisesRegex(ValueError, "not registered"):
                make_model(descriptor("unknown_executable"), self.contract)
            importer.assert_not_called()
        register_agent("bridge_voxel", 1, acting_factory, options_type=ActingOptions)
        with self.assertRaisesRegex(ValueError, "both a legacy model and an agent"):
            make_model(legacy_model_descriptor(BRIDGE), self.contract)

    def test_voxel_cnn_gradients_and_ppo_contract(self):
        from simulator.training.policies import policy_actions
        from simulator.training.ppo import optimize
        model = make_model(descriptor("example_voxel_cnn", {"channels": 3, "hidden_dim": 12}), self.contract)
        data = inputs(self.contract, 4)
        data["voxels"][:, 2, 4, 4] = 2
        before = model.agent.conv[0].weight.detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        with torch.no_grad():
            actions, log_probs, values, _ = policy_actions(model, data, model.action_names, {"jump": 1})
        self.assertTrue(torch.all(actions[:, model.action_names.index("jump")] == 1))
        rollout = {"observations": {name: value.unsqueeze(0) for name, value in data.items()},
                   "actions": actions.unsqueeze(0), "log_probs": log_probs.unsqueeze(0),
                   "values": values.unsqueeze(0), "advantages": torch.tensor([[1., 2., -1., -2.]]),
                   "returns": torch.ones(1, 4), "fixed_actions": {"jump": 1}}
        optimize(model, optimizer, rollout, epochs=1, minibatch_size=4)
        self.assertFalse(torch.equal(before, model.agent.conv[0].weight))
        rng = ActorRng("cpu", 2)
        saved = rng.state_dict()
        first = model.act(data, deterministic=False, fixed={"jump": 1}, rng=rng)
        rng.load_state_dict(saved)
        self.assertTrue(torch.equal(first, model.act(data, deterministic=False, fixed={"jump": 1}, rng=rng)))
        self.checkpoint(model)
        opponent = CheckpointController(self.path, self.contract, 2, deterministic=True, bridge_observation=BRIDGE)
        expected = model.act({name: value[:2] for name, value in data.items()}, deterministic=True,
                             fixed={}, rng=rng)
        actual = opponent.act({name: value[:2].numpy() for name, value in data.items()})
        self.assertTrue(np.array_equal(actual, expected.detach().numpy()))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, opponent.model.state_dict()[key])

    def test_custom_act_selfplay_and_checkpoint_serving(self):
        model = make_model(descriptor("test_acting_agent"), self.contract)
        data = inputs(self.contract)
        data["scalar"][1, 0] = 1
        with self.assertRaisesRegex(ValueError, "cannot reproduce an overridden Agent.act"):
            model(data)
        with self.assertRaisesRegex(ValueError, "semantic policy contract"):
            other = deepcopy(self.contract)
            other["actions"][0]["values"].reverse()
            SelfPlayController(model, validate_contract(other), 2)
        with self.assertRaisesRegex(ValueError, "semantic policy contract"):
            other = deepcopy(self.contract)
            other["observations"].reverse()
            SelfPlayController(model, validate_contract(other), 2)
        self_play = SelfPlayController(model, self.contract, 2, deterministic=True)
        self_play.set_controls({"fixed": {"jump": False}})
        np_data = {key: value.numpy() for key, value in data.items()}
        expected = self_play.act(np_data)
        movement, jump = (self.contract["action_names"].index(name) for name in ("movement", "jump"))
        self.assertEqual(expected[:, movement].tolist(), [0, 1])
        self.assertEqual(expected[:, jump].tolist(), [1, 1])
        frozen = FrozenSelfPlayController(model, self.contract, 2, deterministic=True, every_updates=1)
        frozen.capture(model, 1, {"fixed": {"jump": False}})
        frozen.reset(np.ones(2, dtype=bool))
        self.assertTrue(np.array_equal(frozen.act(np_data), expected))
        self.checkpoint(model, controls={"fixed": {"jump": False}})
        opponent = CheckpointController(self.path, self.contract, 2, deterministic=True, bridge_observation=BRIDGE)
        self.assertTrue(np.array_equal(opponent.act(np_data), expected))
        stochastic = CheckpointController(self.path, self.contract, 2, deterministic=False, bridge_observation=BRIDGE)
        state = stochastic.state_dict()
        both = stochastic.act(np_data)
        stochastic.load_state_dict(state)
        only_seat_one = stochastic.act({name: value[1:] for name, value in np_data.items()}, np.array([1]))
        self.assertTrue(np.array_equal(both[1], only_seat_one[0]))
        stochastic.load_state_dict(state)
        self.assertTrue(np.array_equal(both, stochastic.act(np_data)))
        service = BridgePolicy(self.path, deterministic=True)
        request = {"protocol": 2, "session": "test", "tick": 0, "players": [0, 1],
                   "contract_hash": service.info["contract_hash"],
                   "bridge_observation_hash": service.info["bridge_observation_hash"],
                   "observations": {name: value.tolist() for name, value in np_data.items()}}
        self.assertEqual(service.act(request)["actions"], expected.tolist())
        for seat in (0, 1):
            single = {**request, "players": [seat],
                      "observations": {name: [value[seat]] for name, value in request["observations"].items()}}
            self.assertEqual(service.act(single)["actions"], [expected[seat].tolist()])
        duel = BridgeDuelPolicy(self.path, self.path, deterministic=True)
        self.assertEqual(duel.act(request)["actions"], expected.tolist())
        self.assertFalse(service.info["minecraft_bridge_supported"])
        with make_server(service, 0, reload_policy=lambda: BridgePolicy(self.path, deterministic=True),
                         reload_token="test-token") as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                def post(path, body, token=None):
                    headers = {"Content-Type": "application/json"}
                    if token:
                        headers["Authorization"] = "Bearer " + token
                    call = Request(url + path, data=json.dumps(body).encode(), headers=headers)
                    with urlopen(call, timeout=5) as response:
                        return json.load(response)
                self.assertEqual(post("/act", request)["actions"], expected.tolist())
                self.assertTrue(post("/reload", {}, "test-token")["reloaded"])
                self.assertEqual(post("/act", request)["actions"], expected.tolist())
            finally:
                server.shutdown()
                worker.join()
        def ignore_fixed(agent, obs, **kwargs):
            return ActionBatch(agent.action_spec, torch.zeros((obs.batch_shape[0], len(agent.action_spec.heads)),
                                                               dtype=torch.int64))
        with patch.object(ActingAgent, "act", ignore_fixed):
            with self.assertRaisesRegex(ValueError, "conflicts with its fixed control"):
                service.act(request)
        with patch.dict(agent_api._AGENTS, {}, clear=True), \
                patch("simulator.training.models.importlib.import_module") as importer:
            with self.assertRaisesRegex(ValueError, "not registered"):
                BridgePolicy(self.path)
            importer.assert_not_called()

    def test_parameterless_custom_selfplay(self):
        class NoParameters(ActingAgent):
            def __init__(self, observation_spec, action_spec, options):
                Agent.__init__(self, observation_spec, action_spec)
            def act(self, obs, *, deterministic, fixed, rng):
                indices = torch.zeros((obs.batch_shape[0], len(self.action_spec.heads)),
                                      dtype=torch.int64, device=obs.device)
                return ActionBatch(self.action_spec, indices)
        register_agent("test_parameterless", 1,
                       lambda **kwargs: NoParameters(**kwargs), options_type=ActingOptions)
        model = make_model(descriptor("test_parameterless"), self.contract, bridge=None)
        controller = SelfPlayController(model, self.contract, 2, deterministic=True)
        actual = controller.act(np.zeros((2, self.contract["observation_dim"]), dtype=np.float32))
        self.assertEqual(actual.shape, (2, len(self.contract["actions"])))

    def test_agent_training_and_policy_envelopes_serve_and_validate(self):
        model = make_model(descriptor("test_acting_agent"), self.contract)
        source = inputs(self.contract)
        source["scalar"][1, 0] = 1
        arrays = {name: value.numpy() for name, value in source.items()}
        for kind in ("minecraft_sim_agent_training", "minecraft_sim_agent_policy"):
            self.checkpoint(model, controls={"fixed": {"jump": False}})
            saved = self.agent_envelope(kind)
            with patch("simulator.training.agent_api.create_trainer", side_effect=AssertionError("trainer")), \
                    patch("simulator.training.models.importlib.import_module") as importer:
                service = BridgePolicy(self.path, deterministic=True)
                opponent = CheckpointController(self.path, self.contract, 2, deterministic=True,
                                                bridge_observation=BRIDGE)
                request = {"protocol": 2, "session": "agent", "tick": 0, "players": [0, 1],
                           "contract_hash": service.info["contract_hash"],
                           "bridge_observation_hash": service.info["bridge_observation_hash"],
                           "observations": {name: value.tolist() for name, value in arrays.items()}}
                actual = service.act(request)["actions"]
                self.assertEqual(actual, opponent.act(arrays).tolist())
                movement = self.contract["action_names"].index("movement")
                self.assertEqual([row[movement] for row in actual], [0, 1])
                importer.assert_not_called()
            with patch.dict(agent_api._AGENTS, {}, clear=True), \
                    patch("simulator.training.models.importlib.import_module") as importer:
                with self.assertRaisesRegex(ValueError, "not registered"):
                    BridgePolicy(self.path)
                importer.assert_not_called()
            with self.assertRaisesRegex(ValueError, "descriptor differs"):
                CheckpointController(self.path, self.contract, 2, bridge_observation=bridge_observation_descriptor(3))
            corruptions = []
            mismatch = deepcopy(saved)
            mismatch["metadata"]["schema"] = deepcopy(mismatch["metadata"]["schema"])
            mismatch["metadata"]["schema"]["actions"][0]["values"].reverse()
            corruptions.append(mismatch)
            missing = deepcopy(saved)
            del missing["metadata"]["model"]
            corruptions.append(missing)
            bad_type = deepcopy(saved)
            key = next(iter(bad_type["model"]))
            bad_type["model"][key] = bad_type["model"][key].double()
            corruptions.append(bad_type)
            bad_finite = deepcopy(saved)
            bad_finite["model"][key].fill_(float("nan"))
            corruptions.append(bad_finite)
            wrong_version = deepcopy(saved)
            wrong_version["version"] = True
            corruptions.append(wrong_version)
            missing_weight = deepcopy(saved)
            del missing_weight["model"][key]
            corruptions.append(missing_weight)
            if kind == "minecraft_sim_agent_training":
                mismatch = deepcopy(saved)
                mismatch["research"]["plan"]["bridge_observation"] = bridge_observation_descriptor(3)
                corruptions.append(mismatch)
                mismatch = deepcopy(saved)
                mismatch["research"]["plan"]["policy"]["actions"][0]["values"].reverse()
                corruptions.append(mismatch)
            for corrupted in corruptions:
                torch.save(corrupted, self.path)
                with self.assertRaises(ValueError):
                    BridgePolicy(self.path)

    def test_agent_envelopes_support_legacy_weights_and_scalar_service(self):
        for bridge in (None, BRIDGE):
            model = make_model(legacy_model_descriptor(bridge), self.contract, bridge)
            for kind in ("minecraft_sim_agent_training", "minecraft_sim_agent_policy"):
                self.checkpoint(model, bridge=bridge)
                self.agent_envelope(kind, bridge)
                service = BridgePolicy(self.path, deterministic=True) if bridge else Policy(self.path, deterministic=True)
                loaded = service.controller.model if bridge else service.model
                self.assertEqual(list(model.state_dict()), list(loaded.state_dict()))
                self.assertFalse(any(key.startswith("agent.") for key in loaded.state_dict()))

    def test_agent_envelopes_use_custom_act_in_scalar_service(self):
        model = make_model(descriptor("test_acting_agent"), self.contract, bridge=None)
        values = np.zeros((2, self.contract["observation_dim"]), dtype=np.float32)
        values[1, 0] = 1
        movement = self.contract["action_names"].index("movement")
        for kind in ("minecraft_sim_agent_training", "minecraft_sim_agent_policy"):
            self.checkpoint(model, bridge=None)
            self.agent_envelope(kind, bridge=None)
            service = Policy(self.path, deterministic=True)
            request = {"protocol": 1, "session": "agent", "tick": 0,
                       "contract_hash": service.info["contract_hash"], "observations": values.tolist()}
            self.assertEqual([row[movement] for row in service.act(request)["actions"]], [0, 1])

    def test_agent_bridge_checkpoint_evaluation_for_both_formats(self):
        from simulator.training.contract import fingerprint
        from simulator.training.evaluate_checkpoints import _checkpoint_record, _evaluate_pairing, _load_candidate_model, _resolved_stage

        model = make_model(descriptor("test_acting_agent"), self.contract)
        contract = self.contract
        for kind in ("minecraft_sim_agent_training", "minecraft_sim_agent_policy"):
            self.checkpoint(model, controls={"fixed": {"jump": False}})
            saved = self.agent_envelope(kind)
            record = _checkpoint_record(self.path)
            stage = {"name": "combat", "scenario": {"bridge": {"mode": {"name": "bridge", "version": 1}}},
                     "controls": saved["metadata"]["controls"], "rewards": {}}
            plan = {"policy": contract, "model": model_identity(model), "bridge_observation": BRIDGE,
                    "stages": [stage]}
            _resolved_stage(plan, record)
            altered = deepcopy(plan)
            altered["bridge_observation"] = bridge_observation_descriptor(3)
            with self.assertRaisesRegex(ValueError, "Bridge observation descriptor"):
                _resolved_stage(altered, record)
            candidate = {"id": "test", "checkpoint": {"sha256": record["checkpoint_sha256"]},
                         "update": 1, "samples": 2, "snapshot_name": record["snapshot_name"],
                         "stage": {"name": "combat", "index": 0, "stage_updates": 1},
                         "controls": stage["controls"], "max_ticks": 300, "hidden_dim": 16,
                         "policy_sha256": fingerprint(contract), "model": model_identity(model),
                         "bridge_observation": BRIDGE}
            calls = []
            class Worlds:
                def __init__(self, scenario, contract, count, device, library, max_ticks, seed):
                    self.count, self.max_ticks = count, 1
                    self.action_names, self.action_count = tuple(contract["action_names"]), len(contract["actions"])
                def configure(self, value):
                    pass
                def observe(self):
                    return np.zeros((self.count, 2, contract["observation_dim"]), dtype=np.float32)
                def bridge_observations(self, scalar, descriptor):
                    self_descriptor = validate_bridge_observation_descriptor(descriptor)
                    assert self_descriptor == BRIDGE
                    return {"scalar": scalar, "match": np.zeros((self.count, 2, len(BRIDGE["match_features"])),
                                                                 dtype=np.float32),
                            "voxels": np.zeros((self.count, 2, 5, 9, 9), dtype=np.uint8)}
                def step(self, actions):
                    calls.append(actions)
                    return (self.observe(), np.zeros((self.count, 2), dtype=np.float32),
                            np.ones(self.count, dtype=bool), np.zeros(self.count, dtype=bool))
                def outcomes(self, done, terminated, learner_slots):
                    return ["win", "loss"]
                def close(self):
                    pass
            from simulator.training.contract import validate_bridge_observation_descriptor
            options = type("Options", (), {"device": "cpu", "worlds": 2, "library": None,
                                           "max_ticks": None, "bundle_root": ROOT})()
            with patch("simulator.training.evaluate_checkpoints._bundle_file", return_value=self.path), \
                    patch("simulator.training.evaluate_checkpoints.SampledWorlds", Worlds), \
                    patch("simulator.training.evaluate_checkpoints.policy_actions",
                          side_effect=AssertionError("PPO inference path")):
                loaded, _ = _load_candidate_model(ROOT, candidate, contract, torch.device("cpu"))
                altered = deepcopy(candidate)
                altered["model"]["options"]["offset"] = 1
                with self.assertRaisesRegex(ValueError, "metadata differs"):
                    _load_candidate_model(ROOT, altered, contract, torch.device("cpu"))
                summary = _evaluate_pairing(loaded, contract, stage,
                    {"type": "checkpoint", "checkpoint": candidate["checkpoint"]}, options, episodes=2, seed=7)
            self.assertEqual([sample["learner_slot"] for sample in summary["episode_samples"]], [0, 1])
            self.assertEqual([sample["outcome"] for sample in summary["episode_samples"]], ["win", "loss"])
            jump = contract["action_names"].index("jump")
            self.assertEqual(calls[0][:, :, jump].tolist(), [[1, 1], [1, 1]])

    def test_prepare_and_run_bridge_bundle_with_both_agent_formats(self):
        from simulator.training.evaluate_checkpoints import prepare, run

        model = make_model(descriptor("test_acting_agent"), self.contract)
        contract = self.contract
        root = ROOT / f".plugin-evaluation-{uuid4().hex}"
        root.mkdir()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        scenario = {"bridge": {"mode": {"name": "bridge", "version": 1}},
                    "arenas": [{"environment": {"max_ticks": 300}}]}
        stage = {"name": "combat", "scenario": scenario, "controls": {"fixed": {"jump": False}},
                 "rewards": {}}
        plan = {"policy": contract, "model": model_identity(model), "bridge_observation": BRIDGE,
                "stages": [stage],
                "opponents": {"target": {"type": "scripted", "controller": "stationary_target"}}}
        for name, kind in (("full", "minecraft_sim_agent_training"), ("snapshot", "minecraft_sim_agent_policy")):
            folder = root / name
            folder.mkdir()
            (folder / "config.json").write_text(json.dumps({"experiment": plan}), encoding="utf-8")
            self.checkpoint(model, controls=stage["controls"])
            self.agent_envelope(kind)
            if name == "full":
                shutil.copyfile(self.path, folder / "latest.pt")
            else:
                (folder / "snapshots").mkdir()
                shutil.copyfile(self.path, folder / "snapshots" / "test.pt")
        class Worlds:
            def __init__(self, scenario, contract, count, device, library, max_ticks, seed):
                self.count, self.max_ticks = count, 1
                self.action_names, self.action_count = tuple(contract["action_names"]), len(contract["actions"])
            def configure(self, value):
                pass
            def observe(self):
                return np.zeros((self.count, 2, contract["observation_dim"]), dtype=np.float32)
            def bridge_observations(self, scalar, descriptor):
                return {"scalar": scalar, "match": np.zeros((self.count, 2, len(BRIDGE["match_features"])),
                                                             dtype=np.float32),
                        "voxels": np.zeros((self.count, 2, 5, 9, 9), dtype=np.uint8)}
            def step(self, actions):
                return (self.observe(), np.zeros((self.count, 2), dtype=np.float32),
                        np.ones(self.count, dtype=bool), np.zeros(self.count, dtype=bool))
            def outcomes(self, done, terminated, learner_slots):
                return ["win" for _ in np.flatnonzero(done)]
            def close(self):
                pass
        bundle = prepare(["full", "snapshot"], root, output=root / "bundle")
        with patch("simulator.training.evaluate_checkpoints.SampledWorlds", Worlds), \
                patch("simulator.training.evaluate_checkpoints.policy_actions",
                      side_effect=AssertionError("PPO inference path")):
            run(bundle, episodes=2, worlds=2, device="cpu", seed=7)
        results = json.loads((bundle / "results.json").read_text())
        self.assertEqual(set(results["matrix"]), {"full", "snapshot"})
        self.assertTrue(all(result["episodes"] == 2 for matchups in results["matrix"].values()
                            for result in matchups.values()))

    def test_scalar_service_rejects_bad_actions_and_unresolved_checkpoint(self):
        model = make_model(descriptor("test_acting_agent"), self.contract, bridge=None)
        self.checkpoint(model, bridge=None)
        service = Policy(self.path, deterministic=True)
        values = np.zeros((2, self.contract["observation_dim"]), dtype=np.float32)
        values[1, 0] = 1
        request = {"protocol": 1, "session": "test", "tick": 0,
                   "contract_hash": service.info["contract_hash"], "observations": values.tolist()}
        movement = self.contract["action_names"].index("movement")
        self.assertEqual([row[movement] for row in service.act(request)["actions"]], [0, 1])
        with patch.object(ActingAgent, "act", return_value=None):
            with self.assertRaisesRegex(ValueError, "Action"):
                service.act(request)
        saved = torch.load(self.path, weights_only=True)
        saved["metadata"]["model"]["options"] = {}
        torch.save(saved, self.path)
        with self.assertRaisesRegex(ValueError, "complete resolved"):
            Policy(self.path)

    def test_evaluator_reloads_agent_and_uses_its_act_for_both_seats(self):
        from simulator.training.contract import fingerprint
        from simulator.training.evaluate_checkpoints import _evaluate_pairing, _load_candidate_model

        model = make_model(descriptor("test_acting_agent"), self.contract, bridge=None)
        metadata = self.checkpoint(model, bridge=None, controls={"fixed": {"jump": False}})
        metadata.update(snapshot={"name": "test", "stage_updates": 1},
                        experiment={"stage": "combat", "stage_index": 0})
        saved = {"format": "minecraft_sim_ppo", "version": 1, "metadata": metadata,
                 "model": model.state_dict(), "update": 1, "samples": 2}
        candidate = {"id": "test", "checkpoint": {"sha256": "digest"}, "update": 1, "samples": 2,
                     "snapshot_name": "test", "stage": {"name": "combat", "index": 0, "stage_updates": 1},
                     "controls": metadata["controls"], "max_ticks": 300,
                     "policy_sha256": fingerprint(self.contract), "hidden_dim": 16}
        with patch("simulator.training.evaluate_checkpoints._bundle_file", return_value=self.path), \
                patch("simulator.training.evaluate_checkpoints._load_checkpoint", return_value=(saved, "digest")):
            loaded, _ = _load_candidate_model(ROOT, candidate, self.contract, torch.device("cpu"))

        captured = []
        contract = self.contract
        class Worlds:
            def __init__(self, scenario, contract, count, device, library, max_ticks, seed):
                self.count = count
                self.max_ticks = 1
                self.action_names = tuple(contract["action_names"])
                self.action_count = len(self.action_names)
            def configure(self, stage):
                pass
            def observe(self):
                return np.zeros((self.count, 2, contract["observation_dim"]), dtype=np.float32)
            def step(self, actions):
                captured.append(actions)
                return (self.observe(), np.zeros((self.count, 2), dtype=np.float32),
                        np.ones(self.count, dtype=bool), np.zeros(self.count, dtype=bool))
            def losses(self, done):
                return np.zeros((self.count, 2), dtype=bool)
            def close(self):
                pass
        class Opponent:
            def reset(self, mask):
                pass
            def act(self, observations, world_ids):
                return np.zeros((len(world_ids), len(contract["actions"])), dtype=np.int64)
        options = type("Options", (), {"device": "cpu", "worlds": 2, "library": None,
                                       "max_ticks": None, "bundle_root": ROOT})()
        with patch("simulator.training.evaluate_checkpoints.SampledWorlds", Worlds), \
                patch("simulator.training.evaluate_checkpoints.create_controller", return_value=Opponent()), \
                patch("simulator.training.evaluate_checkpoints.policy_actions", side_effect=AssertionError("PPO path")):
            summary = _evaluate_pairing(loaded, contract, {"scenario": {}, "controls": metadata["controls"]},
                                        {"type": "scripted", "definition": {}}, options, episodes=2, seed=7)
        self.assertEqual([sample["learner_slot"] for sample in summary["episode_samples"]], [0, 1])
        jump = contract["action_names"].index("jump")
        self.assertEqual([captured[0][world, world, jump] for world in (0, 1)], [1, 1])


@unittest.skipUnless(os.environ.get("MCSIM_TEST_CPU_LIBRARY")
                     and importlib.util.find_spec("simulator.training.agent_runtime")
                     and importlib.util.find_spec("simulator.training.agents.example_actor_critic"),
                     "Integrated trainer and an isolated CPU library are required")
class NativeAgentServingChecks(unittest.TestCase):
    def test_native_train_save_serve_and_evaluate(self):
        from simulator.training._test_plans import TEST_SETUPS
        from simulator.training.evaluate_checkpoints import prepare, run
        from simulator.training.train import main

        torch.set_num_threads(1)
        root = ROOT / f".native-plugin-serving-{uuid4().hex}"
        root.mkdir()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        local_tmp = patch.object(tempfile, "tempdir", str(root))
        local_tmp.start()
        self.addCleanup(local_tmp.stop)
        environment = json.loads((TEST_SETUPS / "environment.json").read_text())
        environment["arena"] = str(TEST_SETUPS / "arena.json")
        environment.pop("spawns", None)
        environment.pop("equipment", None)
        environment["task"] = {"max_ticks": 3, "rewards": {}}
        environment["bridge"] = {
            "mode": {"name": "bridge", "version": 1},
            "goals": [{"min": [-6, 1, -1], "max": [-5, 3, 1]},
                      {"min": [5, 1, -1], "max": [6, 3, 1]}],
            "void_y": 0, "match": {"goals_to_win": 2, "max_ticks": 3, "cage_ticks": 0,
                                    "persist_blocks_on_goal": True, "arrow_refill_ticks": 0},
            "task_rewards": {"score": 2, "win": 5, "loss": -3}}
        environment_path = root / "environment.json"
        environment_path.write_text(json.dumps(environment))
        plan = {"format": "minecraft_sim_training_plan", "version": 2, "name": "serving-native",
                "seed": 42, "policy": str(TEST_SETUPS / "policy.json"), "environment": str(environment_path),
                "bridge_observation": BRIDGE,
                "model": descriptor("spatial_voxel", {"channels": 3, "hidden_dim": 12}),
                "learner": {"hidden_dim": 8, "epochs": 1, "minibatch_size": 2},
                "opponents": {"target": {"type": "scripted", "controller": "stationary_target"}},
                "mixtures": {"mixed": [{"id": "target", "weight": 1}]},
                "stages": [{"name": "bridge", "opponents": "mixed", "controls": {"fixed": {"jump": False}},
                            "advance": {"updates": 8}}],
                "evaluations": {}, "snapshots": [{"name": "after", "at_updates": 1}]}
        plan_path = root / "plan.json"
        plan_path.write_text(json.dumps(plan))
        output = root / "training"
        with contextlib.redirect_stdout(io.StringIO()):
            result = main(["--plan", str(plan_path), "--output", str(output), "--device", "cpu",
                           "--threads", "1", "--library", os.environ["MCSIM_TEST_CPU_LIBRARY"],
                           "--envs", "2", "--rollout-steps", "2", "--updates", "1", "--max-ticks", "2",
                           "--trainer", "one_step_actor_critic", "--trusted-model-module",
                           "simulator.training.agents.example_actor_critic"])
        self.assertEqual(result, 0)
        paths = (output / "latest.pt", output / "snapshots" / "after.pt")
        for path, kind in zip(paths, ("minecraft_sim_agent_training", "minecraft_sim_agent_policy"), strict=True):
            self.assertEqual(torch.load(path, weights_only=True)["format"], kind)
            with patch("simulator.training.agent_api.create_trainer", side_effect=AssertionError("trainer")):
                service = BridgePolicy(path, deterministic=True)
            request = {"protocol": 2, "session": "native", "tick": 0, "players": [0, 1],
                       "contract_hash": service.info["contract_hash"],
                       "bridge_observation_hash": service.info["bridge_observation_hash"],
                       "observations": {"scalar": np.zeros((2, service.controller.contract["observation_dim"])).tolist(),
                                        "match": np.zeros((2, len(BRIDGE["match_features"]))).tolist(),
                                        "voxels": np.zeros((2, 5, 9, 9), dtype=np.uint8).tolist()}}
            jump = service.controller.contract["action_names"].index("jump")
            jump_choice = service.controller.contract["actions"][jump]["values"].index(False)
            with make_server(service, 0) as server:
                worker = threading.Thread(target=server.serve_forever)
                worker.start()
                try:
                    call = Request(f"http://127.0.0.1:{server.server_port}/act",
                                   data=json.dumps(request).encode(), headers={"Content-Type": "application/json"})
                    with urlopen(call, timeout=5) as response:
                        actions = json.load(response)["actions"]
                    self.assertEqual([row[jump] for row in actions], [jump_choice, jump_choice])
                    for seat in (0, 1):
                        single = {**request, "players": [seat], "observations": {
                            name: [value[seat]] for name, value in request["observations"].items()}}
                        self.assertEqual(service.act(single)["actions"], [actions[seat]])
                finally:
                    server.shutdown()
                    worker.join()
            with patch.dict(agent_api._AGENTS, {}, clear=True), \
                    patch("simulator.training.models.importlib.import_module") as importer:
                with self.assertRaisesRegex(ValueError, "not registered"):
                    BridgePolicy(path)
                importer.assert_not_called()
        bad = torch.load(paths[0], weights_only=True)
        bad["research"]["plan"]["bridge_observation"] = bridge_observation_descriptor(3)
        bad_path = root / "incompatible.pt"
        torch.save(bad, bad_path)
        with self.assertRaisesRegex(ValueError, "descriptors disagree"):
            BridgePolicy(bad_path)

        for name, checkpoint in (("full", paths[0]), ("snapshot", paths[1])):
            directory = root / name
            directory.mkdir()
            shutil.copyfile(output / "config.json", directory / "config.json")
            if name == "full":
                shutil.copyfile(checkpoint, directory / "latest.pt")
            else:
                (directory / "snapshots").mkdir()
                shutil.copyfile(checkpoint, directory / "snapshots" / "after.pt")
        bundle = prepare(["full", "snapshot"], root, output=root / "bundle")
        run(bundle, episodes=2, worlds=2, device="cpu", library=os.environ["MCSIM_TEST_CPU_LIBRARY"], seed=7)
        results = json.loads((bundle / "results.json").read_text())
        self.assertEqual(set(results["matrix"]), {"full", "snapshot"})


if __name__ == "__main__":
    unittest.main()
