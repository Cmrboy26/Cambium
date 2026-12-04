"""Focused tests of the standalone agent/trainer contracts."""

from dataclasses import dataclass
from io import BytesIO
import unittest
from unittest import mock

import torch
from torch import nn

from simulator.training.agent_api import (
    ActionBatch, ActionSpec, ActorRng, Agent, Capabilities, CategoricalActionSpec,
    CollectionRequirements, ModelOutput, ObservationBatch, ObservationFieldSpec,
    ObservationSpec, Trainer, TrajectoryBatch, agent_registration, categorical_actions,
    create_agent, create_trainer, register_agent, register_trainer, validate_actions,
    validate_agent_parameters,
)
from simulator.training.trainer_support import require_trajectory


OBS_SPEC = ObservationSpec((
    ObservationFieldSpec("scalar", (2,), torch.float32),
    ObservationFieldSpec("voxels", (2,), torch.uint8, categories=(0, 1, 2)),
))
ACTION_SPEC = ActionSpec((
    CategoricalActionSpec("movement", ("left", "right", "forward")),
    CategoricalActionSpec("jump", (False, True)),
))


def observations(batch=3):
    return ObservationBatch(OBS_SPEC, {
        "scalar": torch.ones(batch, 2),
        "voxels": torch.tensor([[0, 2]] * batch, dtype=torch.uint8),
    })


class CategoricalAgent(Agent):
    def __init__(self, observation_spec=OBS_SPEC, action_spec=ACTION_SPEC):
        super().__init__(observation_spec, action_spec)
        self.layer = nn.Linear(2, 5)

    def forward(self, obs):
        result = self.layer(obs.scalar)
        return ModelOutput({"movement": result[:, :3], "jump": result[:, 3:]})


class NoPolicyAgent(Agent):
    def forward(self, obs):
        return ModelOutput(auxiliary={"embedding": obs.scalar * 2})

    def act(self, obs, *, deterministic, fixed, rng):
        return ActionBatch(self.action_spec, torch.tensor([[2, 1]] * obs.batch_shape[0]),
                           fixed=fixed)


class ObservationTests(unittest.TestCase):
    def test_named_borrowed_view_and_absent_fields(self):
        obs = observations()
        self.assertIs(obs.scalar, obs["scalar"])
        self.assertIs(obs.voxels, obs.fields["voxels"])
        self.assertEqual(obs.batch_shape, (3,))
        self.assertEqual(obs.ownership, "borrowed")
        with self.assertRaisesRegex(KeyError, "not available"):
            obs["frame_buffer"]
        with self.assertRaisesRegex(AttributeError, "not available"):
            _ = obs.frame_buffer
        with self.assertRaises(TypeError):
            obs.fields["scalar"] = torch.zeros(3, 2)

    def test_missing_extra_shape_dtype_values_and_device_rejected(self):
        good = {"scalar": torch.ones(3, 2), "voxels": torch.zeros(3, 2, dtype=torch.uint8)}
        invalid = (
            {"scalar": good["scalar"]},
            {**good, "frame_buffer": torch.zeros(3, 1)},
            {**good, "scalar": torch.ones(3, 3)},
            {**good, "voxels": torch.zeros(2, 2, dtype=torch.uint8)},
            {**good, "voxels": torch.zeros(3, 2, dtype=torch.int64)},
            {**good, "voxels": torch.full((3, 2), 3, dtype=torch.uint8)},
            {**good, "scalar": torch.full((3, 2), float("nan"))},
            {**good, "voxels": torch.zeros(3, 2, dtype=torch.uint8, device="meta")},
        )
        for fields in invalid:
            with self.subTest(fields=tuple(fields)), self.assertRaises(ValueError):
                ObservationBatch(OBS_SPEC, fields)

    def test_descriptor_contracts(self):
        for fields in ((ObservationFieldSpec("device", (1,), torch.float32),),
                       (OBS_SPEC.fields[0], OBS_SPEC.fields[0])):
            with self.assertRaises(ValueError):
                ObservationSpec(fields)
        with self.assertRaises(ValueError):
            ObservationFieldSpec("sensor", (0,), torch.float32)
        with self.assertRaises(ValueError):
            ObservationFieldSpec("class", (1,), torch.float32)
        with self.assertRaises(ValueError):
            ObservationFieldSpec("sensor", (1,), torch.uint8, categories=(256,))
        with self.assertRaises(ValueError):
            ObservationFieldSpec("sensor", (1,), torch.uint8, bounds=(0, 300))
        with self.assertRaises(ValueError):
            ObservationFieldSpec("sensor", (1,), torch.float32, bounds=(0, 10**1000))
        bounded = ObservationSpec((ObservationFieldSpec("sensor", (), torch.float32, bounds=(-1, 1)),))
        with self.assertRaisesRegex(ValueError, "bounds"):
            ObservationBatch(bounded, {"sensor": torch.tensor([1.5])})
        with self.assertRaisesRegex(ValueError, "version"):
            ObservationSpec(OBS_SPEC.fields, version=2)

    def test_contiguous_and_sparse_categories_validate_exact_membership(self):
        for categories in ((2, -1, 0, 1), (-2, 0, 2)):
            spec = ObservationSpec((ObservationFieldSpec("sensor", (), torch.int8, categories=categories),))
            for value in range(-3, 4):
                with self.subTest(categories=categories, value=value):
                    fields = {"sensor": torch.tensor([value], dtype=torch.int8)}
                    if value in categories:
                        ObservationBatch(spec, fields)
                    else:
                        with self.assertRaisesRegex(ValueError, "invalid category"):
                            ObservationBatch(spec, fields)


class ActionTests(unittest.TestCase):
    def setUp(self):
        self.obs = observations()
        self.agent = CategoricalAgent()
        self.rng = ActorRng("cpu", 31)

    def test_default_actions_preserve_fixed_and_validate_custom_actions(self):
        action = self.agent.act(self.obs, deterministic=True, fixed={"jump": 1}, rng=self.rng)
        self.assertEqual(tuple(action.indices.shape), (3, 2))
        self.assertTrue(torch.equal(action.indices[:, 1], torch.ones(3, dtype=torch.int64)))
        validate_actions(action, self.obs, ACTION_SPEC, fixed={"jump": 1})
        for fixed in ({"jump": 2}, {"missing": 0}, {"jump": True}):
            with self.subTest(fixed=fixed), self.assertRaises(ValueError):
                self.agent.act(self.obs, deterministic=True, fixed=fixed, rng=self.rng)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            validate_actions(action, self.obs, ACTION_SPEC, fixed={"jump": 0})
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            ActionBatch(ACTION_SPEC, torch.tensor([[3, 0]]))
        with self.assertRaisesRegex(ValueError, "dtype"):
            ActionBatch(ACTION_SPEC, torch.tensor([[0, 0]], dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, "shape"):
            ActionBatch(ACTION_SPEC, torch.tensor([[0]]))
        reversed_spec = ActionSpec(tuple(reversed(ACTION_SPEC.heads)))
        reversed_action = ActionBatch(reversed_spec, torch.tensor([[1, 2]] * 3))
        with self.assertRaisesRegex(ValueError, "spec"):
            validate_actions(reversed_action, self.obs, ACTION_SPEC, fixed={})
        with self.assertRaisesRegex(ValueError, "unique"):
            CategoricalActionSpec("yaw", (0, 0.0))
        with self.assertRaisesRegex(ValueError, "scalars"):
            CategoricalActionSpec("yaw", (float("nan"),))
        integer_jump = ActionSpec((ACTION_SPEC.heads[0], CategoricalActionSpec("jump", (0, 1))))
        with self.assertRaisesRegex(ValueError, "spec"):
            validate_actions(action, self.obs, integer_jump, fixed={})

    def test_rng_checkpoint_restores_sequence_and_fixed_heads_do_not_draw(self):
        first = ActorRng("cpu", 99)
        second = ActorRng("cpu", 99)
        for _ in range(3):
            a = self.agent.act(self.obs, deterministic=False, fixed={"jump": 1}, rng=first)
            b = self.agent.act(self.obs, deterministic=False, fixed={"jump": 1}, rng=second)
            self.assertTrue(torch.equal(a.indices, b.indices))
        saved = first.state_dict()
        expected = self.agent.act(self.obs, deterministic=False, fixed={}, rng=first)
        first.load_state_dict(saved)
        actual = self.agent.act(self.obs, deterministic=False, fixed={}, rng=first)
        self.assertTrue(torch.equal(expected.indices, actual.indices))
        before = first.state_dict()["state"]
        self.agent.act(self.obs, deterministic=False, fixed={"movement": 0, "jump": 1}, rng=first)
        self.assertTrue(torch.equal(before, first.state_dict()["state"]))
        self.agent.act(self.obs, deterministic=True, fixed={}, rng=first)
        self.assertTrue(torch.equal(before, first.state_dict()["state"]))
        with self.assertRaisesRegex(ValueError, "state"):
            first.load_state_dict({**saved, "device": "cuda:0"})

    def test_sampling_does_not_consume_global_rng(self):
        state = torch.random.get_rng_state()
        self.agent.act(self.obs, deterministic=False, fixed={}, rng=self.rng)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_sampling_matches_categorical_distribution(self):
        output = ModelOutput({
            "movement": torch.tensor([[0.0, 0.0, 2.0]]).expand(10000, 3),
            "jump": torch.zeros(10000, 2),
        })
        actions = categorical_actions(output, ACTION_SPEC, (10000,), torch.device("cpu"),
                                      deterministic=False, fixed={}, rng=ActorRng("cpu", 123))
        fraction = (actions.indices[:, 0] == 2).float().mean().item()
        self.assertAlmostEqual(fraction, torch.softmax(torch.tensor([0.0, 0.0, 2.0]), 0)[2].item(),
                               delta=0.02)

    def test_model_output_and_gradient_validation(self):
        output = self.agent(self.obs)
        output.validate(ACTION_SPEC, self.obs.batch_shape, self.obs.device, require_logits=True)
        sum(logits.sum() for logits in output.policy_logits.values()).backward()
        self.assertIsNotNone(self.agent.layer.weight.grad)
        validate_agent_parameters(self.agent)
        with torch.no_grad():
            self.agent.layer.weight[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "parameter.*finite"):
            validate_agent_parameters(self.agent)
        with self.assertRaisesRegex(ValueError, "value"):
            output.validate(ACTION_SPEC, (3,), torch.device("cpu"), require_value=True)
        bad_outputs = (
            ModelOutput({"jump": torch.zeros(3, 2), "movement": torch.zeros(3, 3)}),
            ModelOutput({"movement": torch.zeros(3, 2), "jump": torch.zeros(3, 2)}),
            ModelOutput({"movement": torch.zeros(3, 3, dtype=torch.int64), "jump": torch.zeros(3, 2)}),
            ModelOutput({"movement": torch.full((3, 3), float("inf")), "jump": torch.zeros(3, 2)}),
            ModelOutput({"movement": torch.zeros(3, 3, device="meta"), "jump": torch.zeros(3, 2)}),
            ModelOutput(value=torch.zeros(3, 1)),
            ModelOutput(value=torch.full((3,), float("nan"))),
            ModelOutput(auxiliary={"hidden": torch.zeros(2, 5)}),
        )
        for bad in bad_outputs:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bad.validate(ACTION_SPEC, (3,), torch.device("cpu"))

    def test_non_ppo_agent_can_omit_logits_and_value(self):
        agent = NoPolicyAgent(OBS_SPEC, ACTION_SPEC)
        output = agent(self.obs)
        output.validate(ACTION_SPEC, (3,), self.obs.device)
        actions = agent.act(self.obs, deterministic=False, fixed={"jump": 1}, rng=self.rng)
        validate_actions(actions, self.obs, ACTION_SPEC, fixed={"jump": 1})
        with self.assertRaisesRegex(ValueError, "requires policy logits"):
            categorical_actions(output, ACTION_SPEC, (3,), self.obs.device, deterministic=True,
                                fixed={}, rng=self.rng)

    def test_device_mismatch_and_no_host_extraction_during_act(self):
        self.rng._device = torch.device("meta")
        with self.assertRaisesRegex(ValueError, "device"):
            self.agent.act(self.obs, deterministic=False, fixed={}, rng=self.rng)
        self.rng._device = torch.device("cpu")
        with mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("host extraction")), \
             mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError("host transfer")), \
             mock.patch.object(torch.Tensor, "numpy", side_effect=AssertionError("host transfer")):
            self.agent.act(self.obs, deterministic=False, fixed={"jump": 0}, rng=self.rng)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_resident_action_path_does_not_extract_to_host(self):
        obs = ObservationBatch(OBS_SPEC, {name: value.cuda() for name, value in self.obs.fields.items()})
        agent = self.agent.cuda()
        rng = ActorRng(obs.device, 11)
        with mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("host extraction")), \
             mock.patch.object(torch.Tensor, "cpu", side_effect=AssertionError("host transfer")), \
             mock.patch.object(torch.Tensor, "numpy", side_effect=AssertionError("host transfer")):
            result = agent.act(obs, deterministic=False, fixed={"jump": 1}, rng=rng)
            validate_actions(result, obs, ACTION_SPEC, fixed={"jump": 1})
        self.assertEqual(result.device, obs.device)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_actor_rng_unindexed_and_indexed_devices(self):
        for index in range(torch.cuda.device_count()):
            with self.subTest(index=index), torch.cuda.device(index):
                device = torch.device("cuda", index)
                obs = ObservationBatch(OBS_SPEC, {name: value.to(device) for name, value in self.obs.fields.items()})
                agent = CategoricalAgent().to(device)
                implicit, explicit = ActorRng("cuda", 13), ActorRng(device, 13)
                self.assertEqual(implicit.device, obs.device)
                self.assertEqual(explicit.device, obs.device)
                first = agent.act(obs, deterministic=False, fixed={}, rng=implicit)
                second = categorical_actions(agent(obs), ACTION_SPEC, obs.batch_shape, torch.device("cuda"),
                                             deterministic=False, fixed={}, rng=explicit)
                self.assertTrue(torch.equal(first.indices, second.indices))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_actor_rng_restores_indexed_and_legacy_unindexed_states(self):
        for index in range(torch.cuda.device_count()):
            with self.subTest(index=index), torch.cuda.device(index):
                device = torch.device("cuda", index)
                original = ActorRng(device, 91)
                torch.rand((8,), device=device, generator=original.generator)
                state = original.state_dict()
                self.assertEqual(state["device"], str(device))
                expected = torch.rand((8,), device=device, generator=original.generator)
                for saved_device in (str(device), "cuda"):
                    stream = BytesIO()
                    torch.save({**state, "device": saved_device}, stream)
                    stream.seek(0)
                    restored = ActorRng(device, 1)
                    restored.load_state_dict(torch.load(stream, weights_only=True))
                    actual = torch.rand((8,), device=device, generator=restored.generator)
                    self.assertTrue(torch.equal(expected, actual))
                for bad_device in ("cpu", f"cuda:{1 - index}", "cuda:999"):
                    with self.assertRaisesRegex(ValueError, "state"):
                        ActorRng(device, 1).load_state_dict({**state, "device": bad_device})

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "Two CUDA devices required")
    def test_cuda_actor_rng_rejects_another_gpu_and_keeps_creation_device(self):
        with torch.cuda.device(0):
            implicit = ActorRng("cuda", 7)
            explicit = ActorRng("cuda:1", 7)
            self.assertEqual(explicit.device, torch.device("cuda:1"))
            obs1 = ObservationBatch(OBS_SPEC, {name: value.to("cuda:1") for name, value in self.obs.fields.items()})
            agent1 = CategoricalAgent().to("cuda:1")
            self.assertEqual(agent1.act(obs1, deterministic=False, fixed={}, rng=explicit).device, obs1.device)
            saved = implicit.state_dict()
        with torch.cuda.device(1):
            self.assertEqual(implicit.device, torch.device("cuda:0"))
            obs0 = ObservationBatch(OBS_SPEC, {name: value.to("cuda:0") for name, value in self.obs.fields.items()})
            agent0 = CategoricalAgent().to("cuda:0")
            self.assertEqual(agent0.act(obs0, deterministic=False, fixed={}, rng=implicit).device, obs0.device)
            with self.assertRaisesRegex(ValueError, "device"):
                agent1.act(obs1, deterministic=False, fixed={}, rng=implicit)
            with self.assertRaisesRegex(ValueError, "state"):
                ActorRng("cuda:1", 1).load_state_dict(saved)


class TrajectoryTests(unittest.TestCase):
    def make_batch(self):
        old = ObservationBatch(OBS_SPEC, {
            "scalar": torch.ones(2, 3, 2), "voxels": torch.zeros(2, 3, 2, dtype=torch.uint8),
        }, batch_ndim=2)
        final = ObservationBatch(OBS_SPEC, {
            "scalar": torch.full((2, 3, 2), 7.0), "voxels": torch.ones(2, 3, 2, dtype=torch.uint8),
        }, batch_ndim=2)
        return {
            "observations": old, "next_observations": final,
            "actions": ActionBatch(ACTION_SPEC, torch.zeros(2, 3, 2, dtype=torch.int64), batch_ndim=2),
            "rewards": torch.ones(2, 3),
            "terminated": torch.tensor([[False, True, False], [False, False, False]]),
            "truncated": torch.tensor([[False, False, True], [False, False, False]]),
            "episode_start": torch.tensor([[True, True, True], [False, True, True]]),
            "actor_ids": torch.tensor([[4, 5, 6], [4, 5, 6]]),
            "seat_ids": torch.tensor([[0, 1, 0], [0, 1, 0]]),
            "events": {"goal": torch.zeros(2, 3, dtype=torch.bool)},
            "extras": {"features": torch.ones(2, 3, 4)},
        }

    def test_final_observations_are_supplied_not_fabricated(self):
        data = self.make_batch()
        batch = TrajectoryBatch(**data)
        self.assertIs(batch.next_observations, data["next_observations"])
        self.assertEqual(batch.next_observations.scalar[0, 2, 0].item(), 7)
        self.assertTrue(batch.truncated[0, 2].item())
        self.assertTrue(batch.terminated[0, 1].item())
        CollectionRequirements(frozenset({"goal"}), frozenset({"features"})).validate(batch)
        with self.assertRaisesRegex(ValueError, "missing"):
            CollectionRequirements(frozenset({"damage"})).validate(batch)
        with self.assertRaisesRegex(ValueError, "pre-reset"):
            TrajectoryBatch(**{**data, "next_observations": None})

    def test_next_observations_can_omit_large_unrequested_fields(self):
        data = self.make_batch()
        scalar_spec = ObservationSpec((OBS_SPEC.fields[0],))
        next_scalar = ObservationBatch(scalar_spec, {"scalar": data["next_observations"].scalar},
                                       batch_ndim=2)
        batch = TrajectoryBatch(**{**data, "next_observations": next_scalar})
        CollectionRequirements(next_observation_fields=frozenset({"scalar"})).validate(batch)
        with self.assertRaisesRegex(KeyError, "not available"):
            _ = batch.next_observations["voxels"]
        with self.assertRaisesRegex(ValueError, "missing"):
            CollectionRequirements(next_observation_fields=frozenset({"voxels"})).validate(batch)

    def test_v2_next_observations_and_post_step_requirements(self):
        data = self.make_batch()
        outputs = {"next_value": torch.ones(2, 3)}
        requirements = CollectionRequirements(
            version=2, observation_fields=frozenset({"scalar"}),
            extras=frozenset({"features"}), post_step_extras=frozenset({"next_value"}))
        batch = TrajectoryBatch(**{**data, "version": 2, "next_observations": None,
                                    "extras": {**data["extras"], **outputs}})
        requirements.validate(batch)
        agent = CategoricalAgent()
        require_trajectory(batch, agent, torch.device("cpu"), requirements)
        with self.assertRaisesRegex(ValueError, "missing"):
            requirements.validate(TrajectoryBatch(**{**data, "version": 2, "next_observations": None}))
        with self.assertRaisesRegex(ValueError, "missing"):
            CollectionRequirements(version=2, next_observation_fields=frozenset({"scalar"})).validate(batch)
        for request in (
            {"events": frozenset({"damage"})}, {"extras": frozenset({"missing"})},
            {"observation_fields": frozenset({"missing"})},
        ):
            with self.subTest(request=request), self.assertRaisesRegex(ValueError, "missing"):
                CollectionRequirements(version=2, **request).validate(batch)

        scalar_spec = ObservationSpec((OBS_SPEC.fields[0],))
        scalar = ObservationBatch(scalar_spec, {"scalar": data["next_observations"].scalar}, batch_ndim=2)
        partial = TrajectoryBatch(**{**data, "version": 2, "next_observations": scalar,
                                      "extras": {**data["extras"], **outputs}})
        require_trajectory(partial, agent, torch.device("cpu"), CollectionRequirements(
            version=2, next_observation_fields=frozenset({"scalar"})))
        with self.assertRaisesRegex(ValueError, "missing"):
            CollectionRequirements(version=2, next_observation_fields=frozenset({"voxels"})).validate(partial)
        reversed_spec = ObservationSpec(tuple(reversed(OBS_SPEC.fields)))
        reversed_next = ObservationBatch(reversed_spec, dict(data["next_observations"].fields), batch_ndim=2)
        with self.assertRaisesRegex(ValueError, "ordered subset"):
            TrajectoryBatch(**{**data, "version": 2, "next_observations": reversed_next})

        with self.assertRaisesRegex(ValueError, "version"):
            CollectionRequirements().validate(batch)
        with self.assertRaisesRegex(ValueError, "version"):
            requirements.validate(TrajectoryBatch(**data))
        with self.assertRaisesRegex(ValueError, "pre-reset"):
            TrajectoryBatch(**{**data, "next_observations": None})
        with self.assertRaisesRegex(ValueError, "differ"):
            require_trajectory(TrajectoryBatch(**{**data, "next_observations": scalar}),
                               agent, torch.device("cpu"), CollectionRequirements())

    def test_version_validation_and_default_post_step(self):
        data = self.make_batch()
        for version in (0, 3, True, 1.0):
            with self.subTest(version=version):
                with self.assertRaisesRegex(ValueError, "version"):
                    TrajectoryBatch(**data, version=version)
                with self.assertRaisesRegex(ValueError, "version"):
                    CollectionRequirements(version=version)
        with self.assertRaises(ValueError):
            CollectionRequirements(post_step_extras=frozenset({"next_value"}))
        with self.assertRaises(ValueError):
            CollectionRequirements(version=2, post_step_extras={"next_value"})
        with self.assertRaisesRegex(ValueError, "distinct"):
            CollectionRequirements(version=2, extras=frozenset({"value"}),
                                   post_step_extras=frozenset({"value"}))
        with self.assertRaisesRegex(NotImplementedError, "post_step"):
            SimpleTrainer(CategoricalAgent()).post_step(observations(), actions=None, fixed={})

    def test_terminal_and_cutoff_can_coincide(self):
        data = self.make_batch()
        data["truncated"][0, 1] = True
        batch = TrajectoryBatch(**data)
        self.assertTrue(batch.terminated[0, 1].item())
        self.assertTrue(batch.truncated[0, 1].item())

    def test_trajectory_rejects_bad_shapes_masks_and_observation_spec(self):
        data = self.make_batch()
        other_spec = ObservationSpec((ObservationFieldSpec("scalar", (2,), torch.float32, timing="other"),))
        other = ObservationBatch(other_spec, {"scalar": torch.ones(2, 3, 2)}, batch_ndim=2)
        invalid = (
            {"next_observations": other},
            {"next_observations": observations()},
            {"rewards": torch.ones(3, 2)},
            {"rewards": torch.zeros(2, 3, dtype=torch.int64)},
            {"terminated": torch.zeros(2, 3)},
            {"actor_ids": torch.zeros(2, 3)},
            {"seat_ids": torch.full((2, 3), -1, dtype=torch.int64)},
            {"events": {"goal": torch.zeros(2, 2)}},
            {"actions": ActionBatch(ACTION_SPEC, torch.zeros(3, 2, dtype=torch.int64))},
        )
        for change in invalid:
            with self.subTest(change=tuple(change)), self.assertRaises(ValueError):
                TrajectoryBatch(**{**data, **change})


@dataclass
class Options:
    width: int = 2


class SimpleTrainer(Trainer):
    def __init__(self, agent):
        self.agent = agent

    def act(self, obs, *, fixed, rng):
        return self.agent.act(obs, deterministic=False, fixed=fixed, rng=rng)

    def update(self, batch):
        return {}

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass


class RegistryTests(unittest.TestCase):
    def test_typed_factories_and_capabilities(self):
        register_agent("test_agent_api_agent", 1,
                       lambda *, observation_spec, action_spec, options:
                       CategoricalAgent(observation_spec, action_spec),
                       options_type=Options, capabilities=Capabilities(host=True, resident=True))
        register_trainer("test_agent_api_trainer", 1,
                         lambda *, agent, observation_spec, action_spec, device, options: SimpleTrainer(agent),
                         options_type=Options)
        agent = create_agent("test_agent_api_agent", 1, observation_spec=OBS_SPEC,
                             action_spec=ACTION_SPEC, options=Options(), backend="resident")
        trainer = create_trainer("test_agent_api_trainer", 1, agent=agent, observation_spec=OBS_SPEC,
                                 action_spec=ACTION_SPEC, device="cpu", options=Options())
        self.assertIs(trainer.agent, agent)
        self.assertIs(agent_registration("test_agent_api_agent", 1).options_type, Options)
        with self.assertRaisesRegex(ValueError, "options"):
            create_agent("test_agent_api_agent", 1, observation_spec=OBS_SPEC,
                         action_spec=ACTION_SPEC, options={"width": 2})
        with self.assertRaisesRegex(ValueError, "backend"):
            create_trainer("test_agent_api_trainer", 1, agent=agent, observation_spec=OBS_SPEC,
                           action_spec=ACTION_SPEC, device="cpu", options=Options(), backend="resident")
        with self.assertRaisesRegex(ValueError, "Already registered"):
            register_agent("test_agent_api_agent", 1, lambda **kwargs: agent, options_type=Options)
        with self.assertRaisesRegex(ValueError, "Not registered"):
            create_agent("not_registered", 1, observation_spec=OBS_SPEC,
                         action_spec=ACTION_SPEC, options=Options())


if __name__ == "__main__":
    unittest.main()
