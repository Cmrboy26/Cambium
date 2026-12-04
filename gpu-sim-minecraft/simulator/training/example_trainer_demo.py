"""Runnable host-only toy collector for the standalone non-PPO example."""

import argparse
from io import BytesIO

import torch

from simulator.training.agent_api import (
    ActionBatch, ActionSpec, ActorRng, CategoricalActionSpec, ObservationBatch,
    ObservationFieldSpec, ObservationSpec, TrajectoryBatch, create_agent, create_trainer,
    validate_actions,
)
from simulator.training.agents.example_actor_critic import ActorCriticOptions, VoxelOptions


OBSERVATIONS = ObservationSpec((
    ObservationFieldSpec("scalar", (3,), torch.float32),
    ObservationFieldSpec("match", (2,), torch.float32),
    ObservationFieldSpec("voxels", (5, 9, 9), torch.uint8, categories=(0, 1, 2, 3, 4)),
))
ACTIONS = ActionSpec((CategoricalActionSpec("movement", ("left", "right")),
                      CategoricalActionSpec("jump", (False, True))))


class ToyCounterWorld:
    """Two independent counters; action moves each one, goal ends or three steps truncate."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.position = [0, 0]
        self.age = [0, 0]
        self.episode_start = [True, True]

    def observe(self):
        scalar = torch.tensor([[p, a, 1] for p, a in zip(self.position, self.age)],
                              dtype=torch.float32, device=self.device)
        match = torch.tensor([[2 - p, a] for p, a in zip(self.position, self.age)],
                             dtype=torch.float32, device=self.device)
        voxels = torch.zeros((2, 5, 9, 9), dtype=torch.uint8, device=self.device)
        voxels[:, 0, :, :] = 1
        for row, position in enumerate(self.position):
            voxels[row, 1, 4, max(0, min(8, 4 + position))] = 2
        return ObservationBatch(OBSERVATIONS, {"scalar": scalar, "match": match, "voxels": voxels})

    def step(self, actions):
        selected = actions.indices[:, 0].cpu().tolist()
        for row, choice in enumerate(selected):
            self.position[row] = max(-3, self.position[row] + (1 if choice else -1))
            self.age[row] += 1
        terminated = [position >= 2 for position in self.position]
        truncated = [age >= 3 and not terminal for age, terminal in zip(self.age, terminated)]
        rewards = [1.0 if terminal else -0.02 for terminal in terminated]
        final = self.observe()
        for row, done in enumerate(a or b for a, b in zip(terminated, truncated)):
            if done:
                self.position[row], self.age[row] = 0, 0
        self.episode_start = [a or b for a, b in zip(terminated, truncated)]
        return final, rewards, terminated, truncated


def collect_toy(world, trainer, rng, steps):
    """Collect actual toy transitions, capturing final observations before resets."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be positive")
    current, finals, actions, rewards, terminated, truncated, starts = [], [], [], [], [], [], []
    for _ in range(steps):
        obs = world.observe()
        starts.append(list(world.episode_start))
        with torch.no_grad():
            action = trainer.act(obs, fixed={"jump": 0}, rng=rng)
        validate_actions(action, obs, ACTIONS, fixed={"jump": 0})
        final, reward, term, trunc = world.step(action)
        current.append(obs)
        finals.append(final)
        actions.append(action)
        rewards.append(reward)
        terminated.append(term)
        truncated.append(trunc)
    device = world.device
    observation_batch = lambda rows: ObservationBatch(
        OBSERVATIONS, {name: torch.stack([row[name] for row in rows]) for name in rows[0].fields},
        batch_ndim=2, ownership="owned", lifetime="trajectory")
    return TrajectoryBatch(
        observations=observation_batch(current), next_observations=observation_batch(finals),
        actions=ActionBatch(ACTIONS, torch.stack([action.indices for action in actions]), batch_ndim=2),
        rewards=torch.tensor(rewards, dtype=torch.float32, device=device),
        terminated=torch.tensor(terminated, dtype=torch.bool, device=device),
        truncated=torch.tensor(truncated, dtype=torch.bool, device=device),
        episode_start=torch.tensor(starts, dtype=torch.bool, device=device),
        actor_ids=torch.tensor([[0, 1]] * steps, dtype=torch.long, device=device),
        seat_ids=torch.tensor([[0, 1]] * steps, dtype=torch.long, device=device),
        extras={name: torch.stack([action.extras[name] for action in actions]) for name in actions[0].extras})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--updates", type=int, default=2)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.manual_seed(7)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    agent = create_agent("spatial_voxel", 1, observation_spec=OBSERVATIONS, action_spec=ACTIONS,
                         options=VoxelOptions()).to(device)
    trainer = create_trainer("one_step_actor_critic", 1, agent=agent, observation_spec=OBSERVATIONS,
                             action_spec=ACTIONS, device=device, options=ActorCriticOptions())
    rng, world = ActorRng(device, 11), ToyCounterWorld(device)
    for _ in range(args.updates):
        batch = collect_toy(world, trainer, rng, 4)
        stats = trainer.update(batch)
        print(f"update={trainer.updates} samples={trainer.samples_seen} loss={stats['loss'].item():.6f}")
    stream = BytesIO()
    torch.save({"agent": agent.state_dict(), "trainer": trainer.state_dict(), "rng": rng.state_dict()}, stream)
    stream.seek(0)
    saved = torch.load(stream, map_location=device, weights_only=True)
    # ActorRng's generator state is explicitly CPU-owned, even for CUDA.
    saved["rng"]["state"] = saved["rng"]["state"].cpu()
    restored = create_agent("spatial_voxel", 1, observation_spec=OBSERVATIONS, action_spec=ACTIONS,
                            options=VoxelOptions()).to(device)
    restored.load_state_dict(saved["agent"])
    restored_trainer = create_trainer("one_step_actor_critic", 1, agent=restored,
                                      observation_spec=OBSERVATIONS, action_spec=ACTIONS,
                                      device=device, options=ActorCriticOptions())
    restored_trainer.load_state_dict(saved["trainer"])
    restored_rng = ActorRng(device, 0)
    restored_rng.load_state_dict(saved["rng"])
    obs = world.observe()
    with torch.no_grad():
        first = agent.act(obs, deterministic=True, fixed={"jump": 0}, rng=rng)
        second = restored.act(obs, deterministic=True, fixed={"jump": 0}, rng=restored_rng)
    if not torch.equal(first.indices, second.indices):
        raise RuntimeError("Restored policy differs")
    print(f"restored update={restored_trainer.updates} samples={restored_trainer.samples_seen}")


if __name__ == "__main__":
    main()
