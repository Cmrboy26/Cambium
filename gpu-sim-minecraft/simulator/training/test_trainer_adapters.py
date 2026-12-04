"""Focused, native-free checks for the standalone agent/trainer adapters."""

from copy import deepcopy
from io import BytesIO
import unittest
from unittest import mock

import torch

from backend.fast_rl_model import ActorCritic, BridgeActorCritic
from simulator.training.agent_api import (
    ActionBatch, ActionSpec, ActorRng, Agent, CategoricalActionSpec, ModelOutput, ObservationBatch,
    ObservationFieldSpec, ObservationSpec, TrajectoryBatch, categorical_actions, create_agent, create_trainer,
    trainer_registration,
)
from simulator.training.example_actor_critic import (
    ActorCriticOptions, OneStepActorCriticTrainer, VoxelOptions,
)
from simulator.training.example_trainer_demo import (
    ACTIONS as TOY_ACTIONS, OBSERVATIONS as TOY_OBSERVATIONS, ToyCounterWorld, collect_toy,
)
from simulator.training.agent_runtime import ActorStreams, act_rows
from simulator.training.model_options import resolve_options
from simulator.training.policies import policy_actions, resident_policy_actions
from simulator.training.ppo import compute_gae, optimize
from simulator.training.ppo_adapter import LegacyAgent, PPOOptions, PPOTrainer


SCALAR = ObservationSpec((ObservationFieldSpec("scalar", (3,), torch.float32),))
BRIDGE = ObservationSpec((
    ObservationFieldSpec("scalar", (3,), torch.float32),
    ObservationFieldSpec("match", (2,), torch.float32),
    ObservationFieldSpec("voxels", (5, 9, 9), torch.uint8, categories=(0, 1, 2, 3, 4)),
))
ACTIONS = ActionSpec((CategoricalActionSpec("movement", ("left", "right", "forward")),
                      CategoricalActionSpec("jump", (False, True))))


def legacy(device="cpu"):
    model = ActorCritic(3, 12, action_sizes={"movement": 3, "jump": 2}).to(device)
    return LegacyAgent(model, SCALAR, ACTIONS)


def scalar_observation(values, device):
    return ObservationBatch(SCALAR, {"scalar": torch.as_tensor(values, dtype=torch.float32, device=device)})


def bridge_observation(state, device):
    state = torch.as_tensor(state, dtype=torch.float32, device=device)
    scalar = torch.stack((state, state * 0.1, torch.ones_like(state)), dim=-1)
    match = torch.stack((state * 0.2, -state), dim=-1)
    voxels = torch.zeros((state.numel(), 5, 9, 9), dtype=torch.uint8, device=device)
    voxels[:, :, 2:5, 4:6] = 2
    voxels[:, 1:3, 6:8, :] = 3
    return ObservationBatch(BRIDGE, {"scalar": scalar, "match": match, "voxels": voxels})


def trajectory(trainer, obs_steps, next_steps, terminal, truncated, fixed, rng):
    actions = [trainer.act(obs, fixed=fixed, rng=rng) for obs in obs_steps]
    shape = (len(obs_steps), obs_steps[0].batch_shape[0])
    device = obs_steps[0].device
    observations = ObservationBatch(obs_steps[0].spec, {
        key: torch.stack([obs[key] for obs in obs_steps]) for key in obs_steps[0].fields}, batch_ndim=2)
    next_observations = ObservationBatch(next_steps[0].spec, {
        key: torch.stack([obs[key] for obs in next_steps]) for key in next_steps[0].fields}, batch_ndim=2)
    return TrajectoryBatch(
        observations=observations, next_observations=next_observations,
        actions=ActionBatch(ACTIONS, torch.stack([action.indices for action in actions]), batch_ndim=2),
        rewards=torch.tensor([[0.7, -0.3], [1.2, 0.4], [-0.5, 0.8]], device=device),
        terminated=torch.tensor(terminal, dtype=torch.bool, device=device),
        truncated=torch.tensor(truncated, dtype=torch.bool, device=device),
        episode_start=torch.tensor([[True, True], [False, False], [True, True]], device=device),
        actor_ids=torch.tensor([[0, 1]] * shape[0], dtype=torch.long, device=device),
        seat_ids=torch.tensor([[0, 1]] * shape[0], dtype=torch.long, device=device),
        extras={key: torch.stack([action.extras[key] for action in actions]) for key in actions[0].extras})


def copy_trajectory(batch, **changes):
    fields = {name: getattr(batch, name) for name in (
        "observations", "next_observations", "actions", "rewards", "terminated",
        "truncated", "episode_start", "actor_ids", "seat_ids", "events", "extras", "version")}
    fields.update(changes)
    return TrajectoryBatch(**fields)


def snapshot(agent, trainer, rng):
    stream = BytesIO()
    torch.save({"agent": agent.state_dict(), "trainer": trainer.state_dict(),
                "actor_rng": rng.state_dict(), "torch_rng": torch.get_rng_state()}, stream)
    stream.seek(0)
    return torch.load(stream, weights_only=True)


class AdapterChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def devices(self):
        return ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)

    def test_legacy_flat_weights_and_host_resident_sample_parity(self):
        for device in self.devices():
            with self.subTest(device=device):
                torch.manual_seed(7)
                agent = legacy(device)
                obs = scalar_observation([[1, 2, 3], [3, 2, 1]], device)
                output = agent(obs)
                logits, values = agent.legacy(obs.scalar)
                self.assertEqual(list(agent.state_dict()), list(agent.legacy.state_dict()))
                self.assertTrue(torch.equal(output.value, values))
                for name in logits:
                    self.assertTrue(torch.equal(output.policy_logits[name], logits[name]))
                fixed = {"jump": 1}
                if device == "cpu":
                    torch.manual_seed(41)
                    expected, log_prob, _, _ = policy_actions(agent.legacy, obs.scalar, agent.legacy.action_names, fixed)
                    trainer = PPOTrainer(agent=agent, observation_spec=SCALAR, action_spec=ACTIONS, device=device,
                                         options=PPOOptions(epochs=1))
                    actual = trainer.act(obs, fixed=fixed, rng=ActorRng(device, 41))
                    self.assertTrue(torch.equal(expected, actual.indices))
                    torch.testing.assert_close(log_prob, actual.extras["ppo_log_prob"])
                generator = torch.Generator(device=device).manual_seed(32)
                expected, log_prob, _, valid = resident_policy_actions(
                    agent.legacy, obs.scalar, agent.legacy.action_names, fixed, generator)
                agent.sample_style = "resident"
                actual = agent.act(obs, deterministic=False, fixed=fixed, rng=ActorRng(device, 32))
                self.assertTrue(valid.all())
                self.assertTrue(torch.equal(expected, actual.indices))
                trainer = PPOTrainer(agent=agent, observation_spec=SCALAR, action_spec=ACTIONS, device=device,
                                     options=PPOOptions(sample_style="resident"))
                sampled = trainer.act(obs, fixed=fixed, rng=ActorRng(device, 32))
                torch.testing.assert_close(sampled.extras["ppo_log_prob"], log_prob)
                argmax = agent.act(obs, deterministic=True, fixed=fixed, rng=ActorRng(device, 32))
                self.assertTrue(torch.equal(argmax.indices[:, 0], logits["movement"].argmax(dim=-1)))
                self.assertTrue(torch.equal(argmax.indices[:, 1], torch.ones(2, dtype=torch.long, device=device)))
                fixed_rng = ActorRng(device, 91)
                initial = fixed_rng.state_dict()["state"]
                agent.act(obs, deterministic=False, fixed={"movement": 2, "jump": 0}, rng=fixed_rng)
                self.assertTrue(torch.equal(initial, fixed_rng.state_dict()["state"]))
                with self.assertRaises(ValueError):
                    agent.act(obs, deterministic=False, fixed={"jump": 2}, rng=ActorRng(device, 32))

    def test_structured_legacy_weight_names(self):
        from simulator.training.contract import bridge_observation_descriptor
        # Use the repository's actual descriptor, not a reconstructed model schema.
        descriptor = bridge_observation_descriptor()
        match_dim = len(descriptor["match_features"])
        spec = ObservationSpec((BRIDGE.fields[0], ObservationFieldSpec("match", (match_dim,), torch.float32),
                                BRIDGE.fields[2]))
        model = BridgeActorCritic(3, descriptor, 12, {"movement": 3, "jump": 2})
        agent = LegacyAgent(model, spec, ACTIONS)
        obs = ObservationBatch(spec, {"scalar": torch.zeros(2, 3), "match": torch.zeros(2, match_dim),
                                      "voxels": torch.zeros(2, 5, 9, 9, dtype=torch.uint8)})
        expected, values = model(dict(obs.fields))
        actual = agent(obs)
        self.assertEqual(list(agent.state_dict()), list(model.state_dict()))
        torch.testing.assert_close(actual.value, values)
        for name in expected:
            torch.testing.assert_close(actual.policy_logits[name], expected[name])
        clone = BridgeActorCritic(3, descriptor, 12, {"movement": 3, "jump": 2})
        LegacyAgent(clone, spec, ACTIONS).load_state_dict(model.state_dict())
        self.assertEqual(list(clone.state_dict()), list(model.state_dict()))

    def test_explicit_actor_rng_does_not_advance_legacy_global_rng(self):
        torch.manual_seed(7)
        agent = legacy()
        obs = scalar_observation([[1, 2, 3], [3, 2, 1]], "cpu")
        trainer = PPOTrainer(agent=agent, observation_spec=SCALAR, action_spec=ACTIONS, device="cpu",
                             options=PPOOptions(epochs=1))
        torch.manual_seed(41)
        expected, _, _, _ = policy_actions(agent.legacy, obs.scalar, agent.legacy.action_names, {"jump": 1})
        legacy_after = torch.get_rng_state().clone()
        torch.manual_seed(41)
        adapted = trainer.act(obs, fixed={"jump": 1}, rng=ActorRng("cpu", 41))
        self.assertTrue(torch.equal(expected, adapted.indices))
        self.assertFalse(torch.equal(legacy_after, torch.get_rng_state()))

    def test_ppo_and_legacy_act_reject_malformed_overridden_outputs(self):
        agent = legacy()
        obs = scalar_observation([[1, 2, 3]], "cpu")
        trainer = PPOTrainer(agent=agent, observation_spec=SCALAR, action_spec=ACTIONS,
                             device="cpu", options=PPOOptions(epochs=1))
        invalid = ModelOutput({"movement": torch.tensor([[float("nan"), 0, 0]]),
                               "jump": torch.zeros(1, 2)}, torch.zeros(1))
        with mock.patch.object(agent, "forward", return_value=invalid):
            with self.assertRaisesRegex(ValueError, "finite"):
                agent.act(obs, deterministic=False, fixed={}, rng=ActorRng("cpu", 41))
            with self.assertRaisesRegex(ValueError, "finite"):
                trainer.act(obs, fixed={}, rng=ActorRng("cpu", 41))

    def test_default_agent_sampler_is_not_the_legacy_host_rng_sequence(self):
        spec = ActionSpec((CategoricalActionSpec("movement", (0, 1, 2)),))
        logits = torch.zeros(64, 3)
        torch.manual_seed(41)
        torch.distributions.Categorical(logits=logits).sample()
        legacy_after = torch.get_rng_state()
        rng = ActorRng("cpu", 41)
        categorical_actions(ModelOutput({"movement": logits}), spec, (64,), torch.device("cpu"),
                            deterministic=False, fixed={}, rng=rng)
        self.assertFalse(torch.equal(legacy_after, rng.state_dict()["state"]))

    def test_legacy_cpu_shared_rng_requires_explicit_state_handoff(self):
        torch.manual_seed(7)
        agent = legacy()
        obs = scalar_observation([[1, 2, 3], [3, 2, 1]], "cpu")
        trainer = PPOTrainer(agent=agent, observation_spec=SCALAR, action_spec=ACTIONS, device="cpu",
                             options=PPOOptions(epochs=1))

        def legacy_loop():
            records = []
            for _ in range(3):
                actions, log_prob, _, _ = policy_actions(
                    agent.legacy, obs.scalar, agent.legacy.action_names, {"jump": 1})
                records.append((actions, log_prob, torch.rand(5), torch.randperm(7)))
            return records, torch.get_rng_state().clone()

        torch.manual_seed(41)
        expected, expected_rng = legacy_loop()
        torch.manual_seed(41)
        actor_rng = ActorRng("cpu", 0)
        actual = []
        for _ in range(3):
            actor_rng.generator.set_state(torch.get_rng_state())
            actions = trainer.act(obs, fixed={"jump": 1}, rng=actor_rng)
            torch.set_rng_state(actor_rng.generator.get_state())
            actual.append((actions.indices, actions.extras["ppo_log_prob"], torch.rand(5), torch.randperm(7)))
        for expected_row, actual_row in zip(expected, actual):
            for left, right in zip(expected_row, actual_row):
                torch.testing.assert_close(left, right)
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))

    def test_single_batch_generator_is_not_actor_order_independent(self):
        spec = ActionSpec((CategoricalActionSpec("movement", (0, 1, 2)),))
        output = ModelOutput({"movement": torch.zeros(64, 3)})
        first = categorical_actions(output, spec, (64,), torch.device("cpu"),
                                    deterministic=False, fixed={}, rng=ActorRng("cpu", 0)).indices
        second = categorical_actions(output, spec, (64,), torch.device("cpu"),
                                     deterministic=False, fixed={}, rng=ActorRng("cpu", 0)).indices
        self.assertTrue(torch.equal(first, second))
        self.assertGreater(torch.unique(first).numel(), 1)
        changed_row = torch.nonzero(first[:, 0] != first[0, 0])[0, 0].item()
        actor_ids = torch.arange(64)
        actor_ids[0], actor_ids[changed_row] = changed_row, 0
        reordered_by_actor = second[actor_ids.argsort()]
        self.assertNotEqual(first[0, 0], reordered_by_actor[0, 0])

    def test_collector_streams_are_actor_independent_and_checkpointed(self):
        torch.manual_seed(7)
        agent = create_agent("spatial_voxel", 1, observation_spec=TOY_OBSERVATIONS,
                             action_spec=TOY_ACTIONS, options=VoxelOptions(channels=2, hidden_dim=8))
        obs = ToyCounterWorld("cpu").observe()
        swapped = ObservationBatch(obs.spec, {name: value.flip(0) for name, value in obs.fields.items()})
        first, second = ActorStreams(8, "cpu", 18), ActorStreams(8, "cpu", 18)
        a = act_rows(agent, obs, [1, 6], first, {"jump": 0}, action_spec=TOY_ACTIONS, deterministic=False)
        b = act_rows(agent, swapped, [6, 1], second, {"jump": 0}, action_spec=TOY_ACTIONS, deterministic=False)
        self.assertTrue(torch.equal(a.indices, b.indices.flip(0)))
        for left, right in zip(first.state_dict(), second.state_dict(), strict=True):
            torch.testing.assert_close(left["state"], right["state"])
        restored = ActorStreams(8, "cpu", 90)
        restored.load_state_dict(first.state_dict())
        continued = act_rows(agent, obs, [1, 6], first, {}, action_spec=TOY_ACTIONS, deterministic=False)
        resumed = act_rows(agent, obs, [1, 6], restored, {}, action_spec=TOY_ACTIONS, deterministic=False)
        self.assertTrue(torch.equal(continued.indices, resumed.indices))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_collector_streams_restore_legacy_unindexed_checkpoint(self):
        device = torch.device("cuda", torch.cuda.current_device())
        first = ActorStreams(2, "cuda", 18)
        torch.rand((4,), device=device, generator=first.streams[0].generator)
        state = first.state_dict()
        stream = BytesIO()
        torch.save([{**row, "device": "cuda"} for row in state], stream)
        stream.seek(0)
        restored = ActorStreams(2, device, 90)
        restored.load_state_dict(torch.load(stream, weights_only=True))
        for expected, actual in zip(first.streams, restored.streams, strict=True):
            self.assertTrue(torch.equal(torch.rand((4,), device=device, generator=expected.generator),
                                        torch.rand((4,), device=device, generator=actual.generator)))

    def test_ppo_fixed_input_gae_and_update_parity(self):
        for device in self.devices():
            with self.subTest(device=device):
                torch.manual_seed(13)
                agent = legacy(device)
                reference = deepcopy(agent.legacy)
                options = PPOOptions(epochs=2, minibatch_size=4, gamma=0.8, gae_lambda=0.7)
                trainer = PPOTrainer(agent=agent, observation_spec=SCALAR, action_spec=ACTIONS,
                                     device=device, options=options)
                current = [scalar_observation(v, device) for v in (
                    [[1, 0, 0], [0, 1, 0]], [[2, 0, 0], [0, 2, 0]], [[3, 0, 0], [0, 3, 0]])]
                # Final pre-reset observations differ deliberately from the next rollout row.
                next_obs = [scalar_observation(v, device) for v in (
                    [[2, 0, 0], [0, 2, 0]], [[10, 0, 0], [0, 10, 0]], [[4, 0, 0], [0, 4, 0]])]
                batch = trajectory(trainer, current, next_obs,
                                   [[False, False], [True, False], [False, True]],
                                   [[False, False], [False, True], [False, True]],
                                   {"jump": 1}, ActorRng(device, 11))
                with torch.no_grad():
                    _, next_values = reference(batch.next_observations.scalar.flatten(0, 1))
                    advantages, returns = compute_gae(batch.rewards, batch.extras["ppo_value"],
                                                      next_values.reshape(3, 2), batch.terminated,
                                                      batch.truncated, options.gamma, options.gae_lambda)
                    # A truncation bootstraps the final observation; a coincident terminal does not.
                    torch.testing.assert_close(advantages[1, 1], batch.rewards[1, 1]
                                               + options.gamma * next_values.reshape(3, 2)[1, 1]
                                               - batch.extras["ppo_value"][1, 1])
                    torch.testing.assert_close(advantages[2, 1], batch.rewards[2, 1]
                                               - batch.extras["ppo_value"][2, 1])
                reference_optimizer = torch.optim.Adam(reference.parameters(), lr=options.lr, eps=1e-5)
                rollout = {"observations": batch.observations.scalar, "actions": batch.actions.indices,
                           "log_probs": batch.extras["ppo_log_prob"], "values": batch.extras["ppo_value"],
                           "advantages": advantages, "returns": returns, "fixed_actions": {"jump": 1}}
                learner = vars(options)
                torch.manual_seed(99)
                if device == "cuda":
                    torch.cuda.manual_seed(99)
                expected_stats = optimize(reference, reference_optimizer, rollout, options.epochs,
                                          options.minibatch_size, learner=learner)
                torch.manual_seed(99)
                if device == "cuda":
                    torch.cuda.manual_seed(99)
                before = {name: p.detach().clone() for name, p in agent.legacy.named_parameters()}
                actual_stats = trainer.update(batch)
                for key in expected_stats:
                    self.assertAlmostEqual(expected_stats[key], actual_stats[key], places=5)
                for name, param in reference.named_parameters():
                    actual_param = dict(agent.legacy.named_parameters())[name]
                    torch.testing.assert_close(param, actual_param)
                    if param.grad is None:
                        self.assertIsNone(actual_param.grad)
                    else:
                        torch.testing.assert_close(param.grad, actual_param.grad)
                self.assertTrue(any(not torch.equal(p, before[name]) for name, p in agent.legacy.named_parameters()))
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.parameters()))
                legacy_resumed = legacy(device)
                legacy_resumed.load_state_dict(reference.state_dict(), strict=True)
                resumed_trainer = PPOTrainer(agent=legacy_resumed, observation_spec=SCALAR, action_spec=ACTIONS,
                                             device=device, options=options)
                resumed_trainer.load_legacy_optimizer(deepcopy(reference_optimizer.state_dict()), updates=1)
                self.assertEqual(resumed_trainer.updates, 1)
                with torch.no_grad():
                    _, next_values = reference(batch.next_observations.scalar.flatten(0, 1))
                    rollout["advantages"], rollout["returns"] = compute_gae(
                        batch.rewards, batch.extras["ppo_value"], next_values.reshape(3, 2),
                        batch.terminated, batch.truncated, options.gamma, options.gae_lambda)
                torch.manual_seed(101)
                if device == "cuda":
                    torch.cuda.manual_seed(101)
                optimize(reference, reference_optimizer, rollout, options.epochs,
                         options.minibatch_size, learner=learner)
                torch.manual_seed(101)
                if device == "cuda":
                    torch.cuda.manual_seed(101)
                resumed_trainer.update(batch)
                for left, right in zip(reference.parameters(), legacy_resumed.parameters()):
                    torch.testing.assert_close(left, right)

    def test_ppo_resident_v2_matches_v1_values_gae_fixed_and_updates(self):
        registration = trainer_registration("ppo", 1)
        self.assertTrue(registration.capabilities.host)
        self.assertTrue(registration.capabilities.resident)
        for device in self.devices():
            with self.subTest(device=device):
                torch.manual_seed(13)
                host_agent = legacy(device)
                resident_agent = deepcopy(host_agent)
                options = PPOOptions(epochs=2, minibatch_size=4, gamma=0.8, gae_lambda=0.7,
                                     sample_style="resident")
                host = PPOTrainer(agent=host_agent, observation_spec=SCALAR, action_spec=ACTIONS,
                                  device=device, options=options)
                resident = create_trainer("ppo", 1, agent=resident_agent, observation_spec=SCALAR,
                                          action_spec=ACTIONS, device=device, options=options,
                                          backend="resident")
                self.assertEqual(resident.requirements.version, 1)
                self.assertEqual(resident.resident_requirements.version, 2)
                self.assertEqual(resident.resident_requirements.extras, resident.requirements.extras)
                self.assertEqual(resident.resident_requirements.observation_fields,
                                 resident.requirements.observation_fields)
                self.assertEqual(resident.resident_requirements.next_observation_fields, frozenset())
                self.assertEqual(resident.resident_requirements.post_step_extras, frozenset({"ppo_next_value"}))
                current = [scalar_observation(v, device) for v in (
                    [[1, 0, 0], [0, 1, 0]], [[2, 0, 0], [0, 2, 0]], [[3, 0, 0], [0, 3, 0]])]
                following = [scalar_observation(v, device) for v in (
                    [[2, 0, 0], [0, 2, 0]], [[10, 0, 0], [0, 10, 0]], [[4, 0, 0], [0, 4, 0]])]
                fixed = {"jump": 1}
                batch = trajectory(host, current, following,
                                   [[False, False], [True, False], [False, True]],
                                   [[False, False], [False, True], [False, True]],
                                   fixed, ActorRng(device, 11))
                values = []
                with mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("host extraction")), \
                     mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError("host transfer")), \
                     mock.patch.object(torch.Tensor, "numpy", side_effect=AssertionError("host transfer")), \
                     mock.patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host synchronization")):
                    resident.act(current[0], fixed=fixed, rng=ActorRng(device, 11))
                    for step, next_obs in enumerate(following):
                        action = ActionBatch(ACTIONS, batch.actions.indices[step], fixed=fixed)
                        output = resident.post_step(next_obs, actions=action, fixed=fixed)
                        self.assertEqual(set(output), {"ppo_next_value"})
                        self.assertFalse(output["ppo_next_value"].requires_grad)
                        values.append(output["ppo_next_value"].clone())
                next_values = torch.stack(values)
                with torch.no_grad():
                    _, reference_values = host_agent.legacy(batch.next_observations.scalar.flatten(0, 1))
                torch.testing.assert_close(next_values, reference_values.reshape(3, 2))
                v2 = copy_trajectory(batch, version=2, next_observations=None,
                                     extras={**batch.extras, "ppo_next_value": next_values})
                rollouts = []
                gaes = []
                for trainer, rollout_batch in ((host, batch), (resident, v2)):
                    torch.manual_seed(99)
                    if device == "cuda":
                        torch.cuda.manual_seed(99)
                    with mock.patch("simulator.training.ppo_adapter.compute_gae", wraps=compute_gae) as gae, \
                         mock.patch("simulator.training.ppo_adapter.optimize", wraps=optimize) as opt:
                        stats = trainer.update(rollout_batch)
                    gaes.append(gae.call_args.args[2].clone())
                    rollouts.append((opt.call_args.args[2], stats))
                torch.testing.assert_close(gaes[0], gaes[1])
                host_rollout, host_stats = rollouts[0]
                resident_rollout, resident_stats = rollouts[1]
                for name in ("values", "advantages", "returns", "actions", "log_probs"):
                    torch.testing.assert_close(host_rollout[name], resident_rollout[name])
                self.assertEqual(host_rollout["fixed_actions"], fixed)
                self.assertEqual(resident_rollout["fixed_actions"], fixed)
                for key in host_stats:
                    self.assertAlmostEqual(host_stats[key], resident_stats[key], places=5)
                for host_param, resident_param in zip(host_agent.parameters(), resident_agent.parameters(), strict=True):
                    torch.testing.assert_close(host_param, resident_param)
                    torch.testing.assert_close(host_param.grad, resident_param.grad)
                self.assertEqual(host.state_dict().keys(), resident.state_dict().keys())

    def test_ppo_host_act_avoids_scalar_extraction(self):
        for device in self.devices():
            with self.subTest(device=device):
                agent = legacy(device)
                trainer = PPOTrainer(agent=agent, observation_spec=SCALAR, action_spec=ACTIONS,
                                     device=device, options=PPOOptions(sample_style="host"))
                obs = scalar_observation([[1, 2, 3], [3, 2, 1]], device)
                with mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("host extraction")), \
                     mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError("host transfer")), \
                     mock.patch.object(torch.Tensor, "numpy", side_effect=AssertionError("host transfer")), \
                     mock.patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("host synchronization")):
                    trainer.act(obs, fixed={"jump": 1}, rng=ActorRng(device, 11))

    def test_ppo_v2_rejects_missing_or_invalid_next_values(self):
        agent = legacy()
        trainer = PPOTrainer(agent=agent, observation_spec=SCALAR, action_spec=ACTIONS, device="cpu",
                             options=PPOOptions(epochs=1))
        obs = [scalar_observation([[1, 0, 0], [0, 1, 0]], "cpu")] * 3
        batch = trajectory(trainer, obs, obs, [[False] * 2] * 3, [[False] * 2] * 3,
                           {"jump": 0}, ActorRng("cpu", 2))
        v2 = copy_trajectory(batch, version=2, next_observations=None)
        with self.assertRaisesRegex(ValueError, "missing"):
            trainer.update(v2)
        for invalid in (torch.zeros(3, 2, dtype=torch.int64), torch.zeros(3, 2, 1)):
            with self.subTest(invalid=invalid.shape), self.assertRaisesRegex(ValueError, "ppo_next_value"):
                trainer.update(copy_trajectory(v2, extras={**v2.extras, "ppo_next_value": invalid}))
        values = torch.zeros(3, 2)
        valid = copy_trajectory(v2, extras={**v2.extras, "ppo_next_value": values})
        values[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "ppo_next_value.*finite"):
            trainer.update(valid)
        action = ActionBatch(ACTIONS, batch.actions.indices[0], fixed={"jump": 0})
        with self.assertRaisesRegex(ValueError, "conflicts"):
            trainer.post_step(obs[0], actions=action, fixed={"jump": 1})
        with self.assertRaisesRegex(ValueError, "trajectory"):
            trainer.update(None)
        # A v1 batch cannot substitute a post-step value for full next observations.
        with self.assertRaisesRegex(ValueError, "pre-reset"):
            copy_trajectory(batch, next_observations=None,
                            extras={**batch.extras, "ppo_next_value": torch.zeros(3, 2)})

    def test_ppo_v2_accepts_partial_structured_next_observations(self):
        torch.manual_seed(8)
        agent = create_agent("spatial_voxel", 1, observation_spec=TOY_OBSERVATIONS,
                             action_spec=TOY_ACTIONS, options=VoxelOptions(channels=2, hidden_dim=8))
        trainer = create_trainer("ppo", 1, agent=agent, observation_spec=TOY_OBSERVATIONS,
                                 action_spec=TOY_ACTIONS, device="cpu",
                                 options=PPOOptions(epochs=1, minibatch_size=8, sample_style="resident"))
        batch = collect_toy(ToyCounterWorld("cpu"), trainer, ActorRng("cpu", 18), 4)
        next_values = []
        for step in range(batch.observations.batch_shape[0]):
            final = ObservationBatch(TOY_OBSERVATIONS,
                                     {name: value[step] for name, value in batch.next_observations.fields.items()})
            action = ActionBatch(TOY_ACTIONS, batch.actions.indices[step], fixed={"jump": 0})
            next_values.append(trainer.post_step(final, actions=action, fixed={"jump": 0})["ppo_next_value"])
        partial_spec = ObservationSpec((TOY_OBSERVATIONS.fields[0],))
        partial = ObservationBatch(partial_spec, {"scalar": batch.next_observations.scalar}, batch_ndim=2)
        resident = copy_trajectory(batch, version=2, next_observations=partial,
                                   extras={**batch.extras, "ppo_next_value": torch.stack(next_values)})
        trainer.update(resident)
        self.assertEqual(trainer.updates, 1)

    def test_one_step_targets_bootstrap_real_truncation_not_termination(self):
        class SimpleAgent(Agent):
            def __init__(self):
                super().__init__(SCALAR, ACTIONS)
                self.scale = torch.nn.Parameter(torch.tensor(1.0))
                self.logits = torch.nn.Parameter(torch.zeros(5))

            def forward(self, obs):
                logits = self.logits.expand(obs.batch_shape[0], -1)
                return ModelOutput({"movement": logits[:, :3], "jump": logits[:, 3:]},
                                   obs.scalar[:, 0] * self.scale)

        agent = SimpleAgent()
        trainer = OneStepActorCriticTrainer(agent=agent, observation_spec=SCALAR, action_spec=ACTIONS,
                                           device="cpu", options=ActorCriticOptions(gamma=0.5))
        current = [scalar_observation([[0, 0, 0], [0, 0, 0]], "cpu")] * 3
        following = [scalar_observation([[2, 0, 0], [4, 0, 0]], "cpu"),
                     scalar_observation([[10, 0, 0], [20, 0, 0]], "cpu"),
                     scalar_observation([[6, 0, 0], [8, 0, 0]], "cpu")]
        batch = trajectory(trainer, current, following,
                           [[False, False], [True, False], [False, True]],
                           [[False, False], [False, True], [False, True]], {}, ActorRng("cpu", 3))
        expected_targets = batch.rewards + 0.5 * (~batch.terminated) * batch.next_observations.scalar[..., 0]
        self.assertAlmostEqual(expected_targets[1, 1].item(), batch.rewards[1, 1].item() + 10, places=5)
        self.assertAlmostEqual(expected_targets[2, 1].item(), batch.rewards[2, 1].item())
        result = trainer.update(batch)
        torch.testing.assert_close(result["value_loss"], 0.5 * expected_targets.square().mean())

    def test_toy_collector_captures_final_state_before_reset(self):
        torch.manual_seed(4)
        agent = create_agent("spatial_voxel", 1, observation_spec=TOY_OBSERVATIONS,
                             action_spec=TOY_ACTIONS, options=VoxelOptions(channels=2, hidden_dim=8))
        trainer = create_trainer("one_step_actor_critic", 1, agent=agent, observation_spec=TOY_OBSERVATIONS,
                                 action_spec=TOY_ACTIONS, device="cpu", options=ActorCriticOptions())
        batch = collect_toy(ToyCounterWorld("cpu"), trainer, ActorRng("cpu", 18), 8)
        done = batch.terminated[:-1] | batch.truncated[:-1]
        self.assertTrue(done.any())
        self.assertTrue(torch.equal(batch.episode_start[1:], done))
        self.assertTrue(torch.all(batch.observations.scalar[1:, :, 1][done] == 0))
        self.assertTrue(torch.all(batch.next_observations.scalar[:-1, :, 1][done] > 0))
        self.assertTrue(torch.all(batch.actions.indices[..., 1] == 0))
        self.assertTrue(torch.allclose(batch.next_observations.scalar[..., 1],
                                       batch.observations.scalar[..., 1] + 1))
        trainer.update(batch)
        self.assertEqual(trainer.samples_seen, 16)

    def test_spatial_voxel_agent_also_trains_with_ppo(self):
        torch.manual_seed(8)
        agent = create_agent("spatial_voxel", 1, observation_spec=TOY_OBSERVATIONS,
                             action_spec=TOY_ACTIONS, options=VoxelOptions(channels=2, hidden_dim=8))
        trainer = create_trainer("ppo", 1, agent=agent, observation_spec=TOY_OBSERVATIONS,
                                 action_spec=TOY_ACTIONS, device="cpu",
                                 options=PPOOptions(epochs=1, minibatch_size=8))
        batch = collect_toy(ToyCounterWorld("cpu"), trainer, ActorRng("cpu", 18), 4)
        before = agent.encoder[0].weight.detach().clone()
        trainer.update(batch)
        self.assertTrue(agent.encoder[0].weight.grad.abs().sum() > 0)
        self.assertFalse(torch.equal(before, agent.encoder[0].weight))

    def test_trainers_update_and_checkpoint_resume(self):
        for device in self.devices():
            for kind in ("ppo", "example"):
                with self.subTest(device=device, kind=kind):
                    torch.manual_seed(17)
                    if kind == "ppo":
                        agent = legacy(device)
                        options = PPOOptions(epochs=1, minibatch_size=6)
                        make_trainer = lambda a: create_trainer("ppo", 1, agent=a, observation_spec=SCALAR,
                                                                action_spec=ACTIONS, device=device, options=options)
                        make_agent = lambda: legacy(device)
                        make_obs = lambda state: scalar_observation([[state, 1, 0], [0, state, 1]], device)
                    else:
                        voxel_options, _ = resolve_options(VoxelOptions, {"channels": 3, "hidden_dim": 12})
                        options, _ = resolve_options(ActorCriticOptions, {})
                        make_agent = lambda: create_agent("spatial_voxel", 1, observation_spec=BRIDGE,
                                                          action_spec=ACTIONS, options=voxel_options).to(device)
                        agent = make_agent()
                        make_trainer = lambda a: create_trainer(
                            "one_step_actor_critic", 1, agent=a, observation_spec=BRIDGE,
                            action_spec=ACTIONS, device=device, options=options)
                        make_obs = lambda state: bridge_observation([state, -state], device)
                    trainer = make_trainer(agent)
                    rng = ActorRng(device, 22)
                    # A tiny deterministic counter environment: step 1 ends at state 2;
                    # following reset starts state 0, not its final pre-reset observation.
                    current = [make_obs(x) for x in (0, 1, 0)]
                    following = [make_obs(x) for x in (1, 2, 1)]
                    flags = [[False, False], [True, False], [False, False]]
                    trunc = [[False, False], [False, True], [False, False]]
                    batch = trajectory(trainer, current, following, flags, trunc, {"jump": 0}, rng)
                    before = {name: value.detach().clone() for name, value in agent.named_parameters()}
                    trainer.update(batch)
                    self.assertTrue(any(not torch.equal(before[name], value)
                                        for name, value in agent.named_parameters()))
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.parameters()))
                    if kind == "example":
                        self.assertTrue(agent.encoder[0].weight.grad.abs().sum() > 0)
                        self.assertFalse(torch.equal(before["encoder.0.weight"], agent.encoder[0].weight))
                    state = snapshot(agent, trainer, rng)
                    restored = make_agent()
                    restored.load_state_dict(state["agent"], strict=True)
                    restored_trainer = make_trainer(restored)
                    restored_trainer.load_state_dict(state["trainer"])
                    restored_rng = ActorRng(device, 1)
                    restored_rng.load_state_dict(state["actor_rng"])
                    self.assertEqual(restored_trainer.updates, 1)
                    if kind == "example":
                        self.assertEqual(restored_trainer.samples_seen, 6)
                    self.assertTrue(torch.equal(trainer.act(current[0], fixed={}, rng=rng).indices,
                                                restored_trainer.act(current[0], fixed={}, rng=restored_rng).indices))
                    torch.set_rng_state(state["torch_rng"])
                    if device == "cuda":
                        torch.cuda.manual_seed(53)
                    trainer.update(batch)
                    torch.set_rng_state(state["torch_rng"])
                    if device == "cuda":
                        torch.cuda.manual_seed(53)
                    restored_trainer.update(batch)
                    for left, right in zip(agent.parameters(), restored.parameters()):
                        torch.testing.assert_close(left, right)

    def test_missing_next_fields_and_inconsistent_ppo_fixed_rejected(self):
        agent = legacy()
        trainer = PPOTrainer(agent=agent, observation_spec=SCALAR, action_spec=ACTIONS, device="cpu",
                             options=PPOOptions(epochs=1))
        obs = [scalar_observation([[1, 0, 0], [0, 1, 0]], "cpu")] * 3
        batch = trajectory(trainer, obs, obs, [[False] * 2] * 3, [[False] * 2] * 3,
                           {"jump": 0}, ActorRng("cpu", 2))
        bad_mask = batch.extras["ppo_fixed"].clone()
        bad_mask[1, 0, 1] = False
        with self.assertRaisesRegex(ValueError, "same fixed heads"):
            trainer.update(copy_trajectory(batch, extras={**batch.extras, "ppo_fixed": bad_mask}))
        del_extras = {key: value for key, value in batch.extras.items() if key != "ppo_value"}
        with self.assertRaisesRegex(ValueError, "missing"):
            trainer.update(copy_trajectory(batch, extras=del_extras))
        wrong_obs = ObservationSpec((ObservationFieldSpec("scalar", (3,), torch.float32),
                                     ObservationFieldSpec("extra", (1,), torch.float32)))
        # A partial next observation is legal in the common API but insufficient here.
        full = ObservationBatch(wrong_obs, {"scalar": batch.observations.scalar,
                                            "extra": torch.zeros(3, 2, 1)}, batch_ndim=2)
        with self.assertRaisesRegex(ValueError, "differ"):
            trainer.update(copy_trajectory(batch, observations=full))
        example = create_agent("spatial_voxel", 1, observation_spec=TOY_OBSERVATIONS,
                               action_spec=TOY_ACTIONS, options=VoxelOptions())
        example_trainer = create_trainer("one_step_actor_critic", 1, agent=example,
                                         observation_spec=TOY_OBSERVATIONS, action_spec=TOY_ACTIONS,
                                         device="cpu", options=ActorCriticOptions())
        toy = collect_toy(ToyCounterWorld("cpu"), example_trainer, ActorRng("cpu", 5), 2)
        partial_spec = ObservationSpec((TOY_OBSERVATIONS.fields[0],))
        partial_next = ObservationBatch(partial_spec, {"scalar": toy.next_observations.scalar}, batch_ndim=2)
        with self.assertRaisesRegex(ValueError, "missing"):
            example_trainer.update(copy_trajectory(toy, next_observations=partial_next))
        with self.assertRaisesRegex(ValueError, "version"):
            example_trainer.update(copy_trajectory(toy, version=2))


if __name__ == "__main__":
    unittest.main()
