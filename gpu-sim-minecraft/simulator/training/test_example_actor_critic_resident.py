"""Native-free checks of the example's batched resident contract."""

from copy import deepcopy
from io import BytesIO
import subprocess
import sys
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

import torch

from simulator.training.agent_api import (
    ActionBatch, ActionSpec, ActorRng, Capabilities, CategoricalActionSpec,
    ObservationBatch, ObservationFieldSpec, ObservationSpec, TrajectoryBatch,
    agent_registration, create_agent, create_trainer, trainer_registration,
)
from simulator.training.agent_runtime import ActorStreams, act_rows
from simulator.training.agents.deep_voxel_agent import DeepVoxelAgent, DeepVoxelOptions
from simulator.training.agents.example_actor_critic import ActorCriticOptions, VoxelOptions
from simulator.training.agents.placement_voxel_agent import PlacementVoxelAgent, PlacementVoxelOptions


OBSERVATIONS = ObservationSpec((
    ObservationFieldSpec("scalar", (3,), torch.float32),
    ObservationFieldSpec("match", (2,), torch.float32),
    ObservationFieldSpec("voxels", (5, 9, 9), torch.uint8, categories=(0, 1, 2, 3, 4)),
))
ACTIONS = ActionSpec((CategoricalActionSpec("movement", ("left", "neutral", "right")),
                      CategoricalActionSpec("jump", (False, True))))
VOXEL_OPTIONS = VoxelOptions(channels=2, hidden_dim=8)
TRAINER_OPTIONS = ActorCriticOptions(gamma=0.7)


def make_components(device, backend="resident"):
    agent = create_agent("spatial_voxel", 1, observation_spec=OBSERVATIONS,
                         action_spec=ACTIONS, options=VOXEL_OPTIONS, backend=backend).to(device)
    trainer = create_trainer("one_step_actor_critic", 1, agent=agent, observation_spec=OBSERVATIONS,
                             action_spec=ACTIONS, device=device, options=TRAINER_OPTIONS, backend=backend)
    return agent, trainer


def observe(age, position, actor_ids):
    scalar = torch.stack((age, position, actor_ids.float()), dim=-1)
    match = torch.stack((position * 0.1, age * 0.2), dim=-1)
    category = (age.to(torch.int64) + actor_ids).remainder(5).to(torch.uint8)
    voxels = category[:, None, None, None].expand(-1, 5, 9, 9).clone()
    return ObservationBatch(OBSERVATIONS, {"scalar": scalar, "match": match, "voxels": voxels})


def collect(trainer, rng, device):
    actor_ids = torch.arange(4, device=device)
    age = torch.zeros(4, device=device)
    position = torch.zeros(4, device=device)
    starts = torch.ones(4, dtype=torch.bool, device=device)
    current, finals, actions, rewards, terminated, truncated, episode_starts = [], [], [], [], [], [], []
    for _ in range(3):
        obs = observe(age, position, actor_ids)
        action = trainer.act(obs, fixed={"jump": 1}, rng=rng)
        next_age = age + 1
        next_position = position + action.indices[:, 0].float() + 1
        terminal = (actor_ids == 0) & (next_age == 2)
        cutoff = (actor_ids == 1) & (next_age == 2)
        current.append(obs)
        finals.append(observe(next_age, next_position, actor_ids))
        actions.append(action)
        rewards.append(next_position * 0.1)
        terminated.append(terminal)
        truncated.append(cutoff)
        episode_starts.append(starts)
        starts = terminal | cutoff
        age = torch.where(starts, 0, next_age)
        position = torch.where(starts, 0, next_position)

    def stack_observations(rows):
        return ObservationBatch(OBSERVATIONS, {name: torch.stack([row[name] for row in rows])
                                               for name in rows[0].fields}, batch_ndim=2)

    return TrajectoryBatch(
        observations=stack_observations(current),
        next_observations=stack_observations(finals),
        actions=ActionBatch(ACTIONS, torch.stack([action.indices for action in actions]), batch_ndim=2),
        rewards=torch.stack(rewards), terminated=torch.stack(terminated), truncated=torch.stack(truncated),
        episode_start=torch.stack(episode_starts), actor_ids=actor_ids.expand(3, -1),
        seat_ids=actor_ids.remainder(2).expand(3, -1),
        extras={"ac_fixed": torch.stack([action.extras["ac_fixed"] for action in actions])})


class ResidentExampleChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_agent_module_aliases_register_once_in_either_import_order(self):
        examples = (
            ("example_actor_critic", "spatial_voxel", ("SpatialVoxelAgent", "VoxelOptions",
                                                        "OneStepActorCriticTrainer", "ActorCriticOptions")),
            ("example_voxel_agent", "example_voxel_cnn", ("VoxelAgent", "VoxelOptions", "make_agent")),
        )
        script = """
import importlib
import sys
from simulator.training.agent_api import agent_registration
first, second = (importlib.import_module(name) for name in sys.argv[1:3])
assert all(getattr(first, name) is getattr(second, name) for name in sys.argv[4:])
agent_registration(sys.argv[3], 1)
"""
        for module, name, symbols in examples:
            old = f"simulator.training.{module}"
            new = f"simulator.training.agents.{module}"
            for first, second in ((old, new), (new, old)):
                with self.subTest(first=first, second=second):
                    subprocess.run([sys.executable, "-B", "-c", script, first, second, name, *symbols],
                                   check=True, capture_output=True, text=True)

    def test_explicit_capabilities_and_host_row_dispatch(self):
        self.assertEqual(agent_registration("spatial_voxel", 1).capabilities,
                         Capabilities(host=True, resident=True))
        self.assertEqual(trainer_registration("one_step_actor_critic", 1).capabilities,
                         Capabilities(host=True, resident=True))
        agent, trainer = make_components("cpu", backend="host")
        obs = observe(torch.zeros(4), torch.arange(4).float(), torch.arange(4))
        batches = []
        hook = agent.register_forward_hook(lambda _module, args, _output: batches.append(args[0].batch_shape))
        try:
            action = act_rows(trainer, obs, [0, 1, 2, 3], ActorStreams(4, "cpu", 3),
                              {"jump": 1}, action_spec=ACTIONS)
        finally:
            hook.remove()
        self.assertEqual(batches, [(1,)] * 4)
        self.assertTrue(torch.all(action.indices[:, 1] == 1))

    def test_deep_voxel_agent_has_configurable_hidden_layers(self):
        for depth in (2, 3, 4, 5):
            with self.subTest(depth=depth):
                agent = create_agent("deep_voxel", 1, observation_spec=OBSERVATIONS, action_spec=ACTIONS,
                                     options=DeepVoxelOptions(channels=2, hidden_dim=8, hidden_layers=depth),
                                     backend="resident")
                self.assertIsInstance(agent, DeepVoxelAgent)
                self.assertEqual(sum(isinstance(layer, torch.nn.Linear) for layer in agent.hidden), depth)
                obs = observe(torch.zeros(4), torch.arange(4).float(), torch.arange(4))
                output = agent(obs)
                output.validate(ACTIONS, obs.batch_shape, obs.device, require_logits=True, require_value=True)
                assert output.value is not None and output.policy_logits is not None
                (output.value.sum() + sum(logits.sum() for logits in output.policy_logits.values())).backward()
                for layer in agent.hidden:
                    if isinstance(layer, torch.nn.Linear):
                        self.assertIsNotNone(layer.weight.grad)
                        self.assertTrue(torch.isfinite(layer.weight.grad).all())
        for depth in (1, 9, True):
            with self.subTest(invalid_depth=depth), self.assertRaises(ValueError):
                create_agent("deep_voxel", 1, observation_spec=OBSERVATIONS, action_spec=ACTIONS,
                             options=DeepVoxelOptions(hidden_layers=depth))

    def test_placement_voxel_encoder_receives_signed_single_channel(self):
        spec = ObservationSpec((
            ObservationFieldSpec("scalar", (3,), torch.float32),
            ObservationFieldSpec("match", (2,), torch.float32),
            ObservationFieldSpec("voxels", (5, 9, 9), torch.uint8, categories=(0, 1, 2),
                                 perspective="actor_feet_yaw_placement_v1"),
        ))
        agent = create_agent("placement_voxel", 1, observation_spec=spec, action_spec=ACTIONS,
                             options=PlacementVoxelOptions(channels=2, hidden_dim=8), backend="resident")
        self.assertIsInstance(agent, PlacementVoxelAgent)
        voxels = torch.zeros((1, 5, 9, 9), dtype=torch.uint8)
        voxels[0, 0, 0, :3] = torch.tensor([0, 1, 2], dtype=torch.uint8)
        obs = ObservationBatch(spec, {"scalar": torch.zeros(1, 3), "match": torch.zeros(1, 2),
                                      "voxels": voxels})
        captured = []
        hook = agent.encoder[0].register_forward_pre_hook(lambda _layer, inputs: captured.append(inputs[0].clone()))
        try:
            output = agent(obs)
        finally:
            hook.remove()
        torch.testing.assert_close(captured[0][0, 0, 0, 0, :3], torch.tensor([0., 1., -1.]))
        output.validate(ACTIONS, obs.batch_shape, obs.device, require_logits=True, require_value=True)
        with self.assertRaisesRegex(ValueError, "placement-voxel"):
            create_agent("placement_voxel", 1, observation_spec=OBSERVATIONS, action_spec=ACTIONS,
                         options=PlacementVoxelOptions(channels=2, hidden_dim=8), backend="resident")
        with self.assertRaisesRegex(ValueError, "five-category"):
            create_agent("spatial_voxel", 1, observation_spec=spec, action_spec=ACTIONS,
                         options=VOXEL_OPTIONS, backend="resident")

    def check_batched_act(self, device):
        torch.manual_seed(7)
        agent, trainer = make_components(device)
        ids = torch.arange(4, device=device)
        obs = observe(torch.zeros(4, device=device), ids.float(), ids)
        rng, expected_rng = ActorRng(device, 22), ActorRng(device, 22)
        with torch.no_grad():
            logits = agent(obs).policy_logits["movement"]
            probabilities = logits.softmax(dim=-1).cumsum(dim=-1)[:, :-1]

        def expected_movement():
            uniform = torch.rand((4, 1), device=device, generator=expected_rng.generator)
            return (uniform >= probabilities).sum(dim=-1)

        expected = expected_movement()
        batches = []
        hook = agent.register_forward_hook(lambda _module, args, _output: batches.append(args[0].batch_shape))
        try:
            action = trainer.act(obs, fixed={"jump": 1}, rng=rng)
            self.assertEqual(batches, [(4,)])
            torch.testing.assert_close(action.indices[:, 0], expected)
            self.assertTrue(torch.all(action.indices[:, 1] == 1))
            self.assertTrue(torch.equal(rng.state_dict()["state"], expected_rng.state_dict()["state"]))
            self.assertFalse(action.extras["ac_fixed"][:, 0].any())
            self.assertTrue(action.extras["ac_fixed"][:, 1].all())
            batches.clear()
            with torch.no_grad():
                action = agent.act(obs, deterministic=False, fixed={"jump": 1}, rng=rng)
            self.assertEqual(batches, [(4,)])
            torch.testing.assert_close(action.indices[:, 0], expected_movement())
            self.assertTrue(torch.equal(rng.state_dict()["state"], expected_rng.state_dict()["state"]))
        finally:
            hook.remove()
        previous = rng.state_dict()["state"]
        all_fixed = trainer.act(obs, fixed={"movement": 2, "jump": 0}, rng=rng)
        self.assertTrue(torch.all(all_fixed.indices[:, 0] == 2))
        self.assertTrue(torch.all(all_fixed.indices[:, 1] == 0))
        self.assertTrue(all_fixed.extras["ac_fixed"].all())
        self.assertTrue(torch.equal(previous, rng.state_dict()["state"]))
        with torch.no_grad():
            deterministic = agent.act(obs, deterministic=True, fixed={"jump": 1}, rng=rng)
        torch.testing.assert_close(deterministic.indices[:, 0], logits.argmax(dim=-1))
        self.assertTrue(torch.equal(previous, rng.state_dict()["state"]))
        with self.assertRaises(ValueError):
            trainer.act(obs, fixed={"jump": 2}, rng=rng)
        self.assertTrue(torch.equal(previous, rng.state_dict()["state"]))
        return agent, trainer, obs, rng

    def test_batched_transition_update_and_checkpoint(self):
        agent, trainer, obs, rng = self.check_batched_act("cpu")
        # Make value predictions depend on age, distinguishing final and reset observations.
        with torch.no_grad():
            agent.hidden[0].weight.zero_()
            agent.hidden[0].bias.zero_()
            agent.hidden[0].weight[0, 0] = 1
            agent.value_head.weight.zero_()
            agent.value_head.weight[0, 0] = 1
            agent.value_head.bias.zero_()
        batch = collect(trainer, rng, "cpu")
        self.assertEqual(trainer.requirements.next_observation_fields,
                         frozenset(field.name for field in OBSERVATIONS.fields))
        self.assertTrue(batch.terminated[1, 0])
        self.assertTrue(batch.truncated[1, 1])
        torch.testing.assert_close(batch.next_observations.scalar[1, :2, 0], torch.tensor([2., 2.]))
        torch.testing.assert_close(batch.observations.scalar[2, :2, 0], torch.tensor([0., 0.]))
        self.assertEqual(batch.next_observations.voxels[1, 1, 0, 0, 0], 3)
        self.assertEqual(batch.observations.voxels[2, 1, 0, 0, 0], 1)
        self.assertTrue(batch.episode_start[2, :2].all())
        with torch.no_grad():
            values = batch.observations.scalar[..., 0]
            next_values = batch.next_observations.scalar[..., 0]
            target = batch.rewards + TRAINER_OPTIONS.gamma * (~batch.terminated) * next_values
            expected_loss = 0.5 * (target - values).square().mean()
            reset_next = next_values.clone()
            reset_next[1, :2] = 0
            incorrect_loss = 0.5 * (batch.rewards + TRAINER_OPTIONS.gamma
                                    * (~batch.terminated) * reset_next - values).square().mean()
        self.assertNotEqual(expected_loss.item(), incorrect_loss.item())
        before = deepcopy(agent.state_dict())
        stats = trainer.update(batch)
        torch.testing.assert_close(stats["value_loss"], expected_loss)
        self.assertTrue(any(not torch.equal(before[name], value) for name, value in agent.state_dict().items()))
        torch.testing.assert_close(agent.heads["jump"].weight.grad, torch.zeros_like(agent.heads["jump"].weight))
        torch.testing.assert_close(before["heads.jump.weight"], agent.heads["jump"].weight)
        torch.testing.assert_close(before["heads.jump.bias"], agent.heads["jump"].bias)
        self.assertEqual((trainer.updates, trainer.samples_seen), (1, 12))

        stream = BytesIO()
        torch.save({"agent": agent.state_dict(), "trainer": trainer.state_dict(), "rng": rng.state_dict()}, stream)
        stream.seek(0)
        saved = torch.load(stream, weights_only=True)
        restored, restored_trainer = make_components("cpu")
        restored.load_state_dict(saved["agent"])
        restored_trainer.load_state_dict(saved["trainer"])
        restored_rng = ActorRng("cpu", 0)
        restored_rng.load_state_dict(saved["rng"])
        torch.testing.assert_close(trainer.act(obs, fixed={"jump": 1}, rng=rng).indices,
                                   restored_trainer.act(obs, fixed={"jump": 1}, rng=restored_rng).indices)
        self.assertTrue(torch.equal(rng.state_dict()["state"], restored_rng.state_dict()["state"]))
        self.assertEqual((restored_trainer.updates, restored_trainer.samples_seen), (1, 12))
        trainer.update(batch)
        restored_trainer.update(batch)
        for original, copy in zip(agent.parameters(), restored.parameters(), strict=True):
            torch.testing.assert_close(original, copy)

    @skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_batched_act_does_not_synchronize(self):
        device = torch.device("cuda", torch.cuda.current_device())
        agent, trainer, obs, rng = self.check_batched_act(device)
        trainer.act(obs, fixed={"jump": 1}, rng=rng)
        with torch.no_grad():
            agent.act(obs, deterministic=False, fixed={"jump": 1}, rng=rng)
        torch.cuda.synchronize(device)
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            with patch.object(torch.Tensor, "item", side_effect=AssertionError("device scalar read")), \
                 patch.object(torch.Tensor, "cpu", side_effect=AssertionError("device-to-host copy")), \
                 patch.object(torch.Tensor, "tolist", side_effect=AssertionError("device-to-host conversion")):
                trainer.act(obs, fixed={"jump": 1}, rng=rng)
                with torch.no_grad():
                    agent.act(obs, deterministic=False, fixed={"jump": 1}, rng=rng)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        torch.cuda.synchronize(device)

    @skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_deep_agent_does_not_synchronize(self):
        device = torch.device("cuda", torch.cuda.current_device())
        agent = create_agent("deep_voxel", 1, observation_spec=OBSERVATIONS, action_spec=ACTIONS,
                             options=DeepVoxelOptions(channels=2, hidden_dim=8, hidden_layers=4),
                             backend="resident").to(device)
        ids = torch.arange(4, device=device)
        obs = observe(torch.zeros(4, device=device), ids.float(), ids)
        rng = ActorRng(device, 22)
        with torch.no_grad():
            agent.act(obs, deterministic=False, fixed={"jump": 1}, rng=rng)
        torch.cuda.synchronize(device)
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            with patch.object(torch.Tensor, "item", side_effect=AssertionError("device scalar read")), \
                 patch.object(torch.Tensor, "cpu", side_effect=AssertionError("device-to-host copy")), \
                 patch.object(torch.Tensor, "tolist", side_effect=AssertionError("device-to-host conversion")):
                with torch.no_grad():
                    agent.act(obs, deterministic=False, fixed={"jump": 1}, rng=rng)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        torch.cuda.synchronize(device)


if __name__ == "__main__":
    main()
