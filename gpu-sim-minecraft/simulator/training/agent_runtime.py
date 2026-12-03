"""Host rollout and per-actor RNG streams for registered v1 agents."""

import numpy as np
import torch

from simulator.training.agent_api import (
    ActionBatch, ActorRng, CollectionRequirements, ObservationBatch, TrajectoryBatch, validate_actions,
)


BRIDGE_SEAT_EVENTS = {
    f"bridge_{prefix}{field}": (field, opponent)
    for field in ("scored", "died", "respawn", "placed", "broke")
    for prefix, opponent in (("", False), ("opponent_", True))
}
BRIDGE_EVENTS = frozenset((*BRIDGE_SEAT_EVENTS, "bridge_round_reset"))
DUEL_EVENTS = {"duel_wind_self_launch": 0, "duel_mace_smash": 1, "duel_on_ground": 2}


def validate_event_requirements(requirements, worlds):
    if not isinstance(requirements, CollectionRequirements):
        raise ValueError("Trainer collection requirements must be CollectionRequirements")
    requested = requirements.events
    unknown = requested - BRIDGE_EVENTS - DUEL_EVENTS.keys()
    if unknown:
        raise ValueError(f"Unknown host collector events: {', '.join(sorted(unknown))}")
    bridge = worlds.bridge_scenario is not None
    unavailable = requested & (DUEL_EVENTS.keys() if bridge else BRIDGE_EVENTS)
    if unavailable:
        mode = "Bridge" if bridge else "duel"
        raise ValueError(f"Events unavailable for {mode} worlds: {', '.join(sorted(unavailable))}")
    if requested & BRIDGE_EVENTS:
        if any(getattr(environment.native, "mcsim_bridge_state", None) is None
               for _, environment in worlds.groups):
            raise ValueError("Native library cannot provide requested Bridge events")
    if requested & DUEL_EVENTS.keys():
        if any(environment.build_info.get("behavior_events_version") != 1
               or getattr(environment.native, "mcsim_step_behavior_events", None) is None
               for _, environment in worlds.groups):
            raise ValueError("Native library cannot provide requested duel behavior events")
    return requested


def _step_events(requested, worlds, states, slots, device):
    values = {}
    for name in sorted(requested & BRIDGE_EVENTS):
        try:
            if name == "bridge_round_reset":
                row = [state["round_reset"] for state in states]
            else:
                field, opponent = BRIDGE_SEAT_EVENTS[name]
                row = [state[field][1 - int(slot) if opponent else int(slot)]
                       for state, slot in zip(states, slots, strict=True)]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError(f"Native Bridge event {name} is unavailable") from error
        values[name] = torch.as_tensor(np.asarray(row, dtype=np.bool_), device=device).clone()
    if requested & DUEL_EVENTS.keys():
        behavior = worlds.step_behavior_events()
        if behavior.shape != (worlds.count, 2, 3):
            raise ValueError("Native duel behavior events have an incompatible shape")
        selected = behavior[np.arange(worlds.count), slots]
        for name in sorted(requested & DUEL_EVENTS.keys()):
            row = selected[:, DUEL_EVENTS[name]]
            if name != "duel_wind_self_launch":
                row = row != 0
            values[name] = torch.as_tensor(row, device=device).clone()
    return values


class ActorStreams:
    """One generator per stable world/seat actor, independent of sub-batch order."""

    def __init__(self, count, device, seed):
        seeds = np.random.SeedSequence(seed).spawn(count)
        self.streams = [ActorRng(device, int(stream.generate_state(1, dtype=np.uint64)[0]))
                        for stream in seeds]

    def state_dict(self):
        return [rng.state_dict() for rng in self.streams]

    def load_state_dict(self, states):
        if not isinstance(states, list) or len(states) != len(self.streams):
            raise ValueError("Actor RNG checkpoint stream count differs")
        for rng, state in zip(self.streams, states, strict=True):
            rng.load_state_dict(state)


def act_rows(actor, obs, actor_ids, streams, fixed, *, action_spec, deterministic=None):
    """Act row-wise so each actor's supplied RNG advances independently."""
    if len(actor_ids) != obs.batch_shape[0] or len(set(map(int, actor_ids))) != len(actor_ids):
        raise ValueError("Actor IDs must be unique and match the observation batch")
    rows = []
    for row, actor_id in enumerate(actor_ids):
        actor_id = int(actor_id)
        if not 0 <= actor_id < len(streams.streams):
            raise ValueError("Actor ID is outside its RNG pool")
        single = ObservationBatch(obs.spec, {name: value[row:row + 1] for name, value in obs.fields.items()})
        rng = streams.streams[actor_id]
        with torch.no_grad():
            action = (actor.act(single, fixed=fixed, rng=rng) if deterministic is None
                      else actor.act(single, deterministic=deterministic, fixed=fixed, rng=rng))
        validate_actions(action, single, action_spec, fixed=fixed)
        rows.append(action)
    names = tuple(rows[0].extras)
    if any(tuple(row.extras) != names for row in rows):
        raise ValueError("Actor extras differ across batch rows")
    return ActionBatch(rows[0].spec, torch.cat([row.indices for row in rows]),
                       extras={name: torch.cat([row.extras[name] for row in rows]) for name in names}, fixed=fixed)


def collect_agent(trainer, agent, worlds, pool, observations, steps, fixed, streams, episode_start, device, descriptor):
    """Collect actual native pre-reset transitions on the host path."""
    requirements = getattr(trainer, "requirements", CollectionRequirements())
    requested = validate_event_requirements(requirements, worlds)
    structured = descriptor is not None
    if structured:
        bridge_inputs = worlds.bridge_observations(observations, descriptor)
    current_steps, final_steps, action_steps = [], [], []
    rewards_steps, term_steps, trunc_steps, starts, actors, seats, extras, events = [], [], [], [], [], [], {}, {}
    worlds.episode_metrics.begin_rollout()
    ids = np.arange(worlds.count)
    endings = timeouts = 0
    for _ in range(steps):
        slots = pool.learner_slots.copy()
        fields = ({name: torch.as_tensor(value[ids, slots], device=device).clone()
                   for name, value in bridge_inputs.items()} if structured else
                  {"scalar": torch.as_tensor(observations[ids, slots], device=device).clone()})
        current = ObservationBatch(agent.observation_spec, fields, ownership="owned", lifetime="trajectory")
        actor_ids = ids * 2 + slots
        action = act_rows(trainer, current, actor_ids, streams, fixed, action_spec=agent.action_spec)
        combined = pool.act(observations, action.indices.cpu().numpy(), bridge_inputs if structured else None)
        final, rewards, terminated, truncated = worlds.step(combined)
        done = terminated | truncated
        states = (worlds.bridge_states() if worlds.bridge_scenario is not None and
                  (structured or requested & BRIDGE_EVENTS or done.any()) else None)
        if requested:
            for name, value in _step_events(requested, worlds, states, slots, device).items():
                events.setdefault(name, []).append(value)
        if structured:
            final_inputs = worlds.bridge_observations(final, descriptor, states)
            final_fields = {name: torch.as_tensor(value[ids, slots], device=device).clone()
                            for name, value in final_inputs.items()}
        else:
            final_fields = {"scalar": torch.as_tensor(final[ids, slots], device=device).clone()}
        current_steps.append(current)
        final_steps.append(ObservationBatch(agent.observation_spec, final_fields,
                                            ownership="owned", lifetime="trajectory"))
        action_steps.append(action.indices.clone())
        for name, value in action.extras.items():
            extras.setdefault(name, []).append(value.clone())
        if any(len(values) != len(action_steps) for values in extras.values()):
            raise ValueError("Actor extras differ across trajectory steps")
        rewards_steps.append(torch.as_tensor(rewards[ids, slots], device=device).clone())
        term_steps.append(torch.as_tensor(terminated, dtype=torch.bool, device=device).clone())
        trunc_steps.append(torch.as_tensor(truncated, dtype=torch.bool, device=device).clone())
        starts.append(torch.as_tensor(episode_start, dtype=torch.bool, device=device).clone())
        actors.append(torch.as_tensor(actor_ids, dtype=torch.long, device=device).clone())
        seats.append(torch.as_tensor(slots, dtype=torch.long, device=device).clone())
        outcomes = worlds.outcomes(done, terminated, slots, states) if done.any() else []
        opponents = [pool.names[int(pool.assignments[world])] for world in np.flatnonzero(done)]
        worlds.episode_metrics.step(rewards[ids, slots], done, outcomes, opponents)
        endings += int(terminated.sum())
        timeouts += int(truncated.sum())
        episode_start = done.copy()
        if done.any():
            observations = worlds.reset(done)
            pool.reset(done)
            if structured:
                bridge_inputs = worlds.bridge_observations(observations, descriptor)
        else:
            observations = final
            if structured:
                bridge_inputs = final_inputs
    def observation_batch(rows):
        return ObservationBatch(agent.observation_spec,
                                {name: torch.stack([row[name] for row in rows]) for name in rows[0].fields},
                                batch_ndim=2, ownership="owned", lifetime="trajectory")
    trajectory = TrajectoryBatch(
        observations=observation_batch(current_steps), next_observations=observation_batch(final_steps),
        actions=ActionBatch(agent.action_spec, torch.stack(action_steps), batch_ndim=2),
        rewards=torch.stack(rewards_steps), terminated=torch.stack(term_steps), truncated=torch.stack(trunc_steps),
        episode_start=torch.stack(starts), actor_ids=torch.stack(actors), seat_ids=torch.stack(seats),
        events={name: torch.stack(values) for name, values in events.items()},
        extras={name: torch.stack(values) for name, values in extras.items()})
    requirements.validate(trajectory)
    rollout = {"trajectory": trajectory, "rewards": trajectory.rewards,
               "episode_metrics": {**worlds.episode_metrics.snapshot(),
                                   "training_rollout": worlds.episode_metrics.rollout_snapshot()}}
    return rollout, observations, endings, timeouts, episode_start
