"""Opponent-driven PPO, reusable scenes, curriculum stages and held-out evaluation."""

from contextlib import ExitStack, contextmanager
from collections import deque
from collections.abc import Mapping
from copy import Error as CopyError, deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import numpy as np
import torch

from simulator.training.compiler import LEARNER_DEFAULTS, _structured_opponents, _validate_bridge_opponents
from simulator.training.contract import fingerprint, validate_bridge_observation_descriptor
from simulator.training.controllers import (BridgeFixedLaneController, CheckpointController, FrozenSelfPlayController, SelfPlayController,
                                            StationaryTargetController, create_controller)
from simulator.training.environment import Environment, REWARD_NAMES, REWARD_SEMANTICS, ROOT, actor_lost as _lost
from simulator.training.models import (AgentModelAdapter, bridge_model_descriptor, checkpoint_model_descriptor, create_model,
                                       legacy_model_descriptor, load_trusted_models, model_factory, model_identity,
                                       resolve_model_descriptor, validate_checkpoint_identity,
                                       validate_structured_model)
from simulator.training.objectives import actor_task_observations
from simulator.training.plans import (BridgeEpisodeSampler, EpisodeSampler, bridge_sampling_resident_unsupported,
                                     plan_hash, reached, resolve_plan, weights)
from simulator.training.policies import fixed_indices, policy_actions, resident_policy_actions
from simulator.training.ppo import compute_gae, metadata, optimize
from simulator.training.timing import CollectionTimer, OptimizationTimer


BRIDGE_REWARD_SEMANTICS = "bridge_score_win_loss_v1"
BRIDGE_OBJECTIVE_REWARD_SEMANTICS = "bridge_score_opponent_objective_progress_v2"
BRIDGE_SHARED_REWARD_SEMANTICS = "bridge_shared_rewards_v1"
BRIDGE_OUTCOME_REWARD_SEMANTICS = "bridge_draw_win_speed_v1"


def bridge_reward_semantics(configuration, weights=None):
    fields = configuration["task_rewards"]
    if fields.get("draw", 0) or (weights and weights.get("win_speed", 0)):
        return BRIDGE_OUTCOME_REWARD_SEMANTICS
    if weights and any(weights.values()):
        return BRIDGE_SHARED_REWARD_SEMANTICS
    return (BRIDGE_OBJECTIVE_REWARD_SEMANTICS if set(fields) & {"opponent_score", "toward", "away"}
            else BRIDGE_REWARD_SEMANTICS)


def bridge_scenario_reward_semantics(scenario):
    versions = (BRIDGE_REWARD_SEMANTICS, BRIDGE_OBJECTIVE_REWARD_SEMANTICS,
                BRIDGE_SHARED_REWARD_SEMANTICS, BRIDGE_OUTCOME_REWARD_SEMANTICS)
    return max((bridge_reward_semantics(arena.get("bridge", scenario["bridge"]),
                                        arena["environment"]["reward_weights"])
                for arena in scenario["arenas"]), key=versions.index)


def bridge_observation_inputs(environment, scalar, descriptor=None, states=None):
    """Sample versioned Bridge inputs from the current host state."""
    if environment.bridge is None:
        raise ValueError("Structured Bridge observations require a Bridge environment")
    scalar = np.asarray(scalar)
    if scalar.shape != (environment.count, 2, environment.observation_dim) or scalar.dtype != np.float32:
        raise ValueError("Bridge scalar observations have an invalid shape or dtype")
    match = environment.bridge["match"]
    states = environment.bridge_state() if states is None else states
    kits = [environment.bridge_kits(player) for player in (0, 1)]
    version = 1 if descriptor is None else validate_bridge_observation_descriptor(descriptor)["version"]
    voxels = (environment.bridge_local_voxels(placement=True) if version == 5
              else environment.bridge_local_voxels(forward=True) if version in (6, 7)
              else environment.bridge_local_voxels())
    feature_count = 10 if descriptor is None else len(descriptor["match_features"])
    features = np.empty((environment.count, 2, feature_count), dtype=np.float32)
    for world, state in enumerate(states):
        for player in (0, 1):
            kit = kits[player][world]
            features[world, player, :10] = (
                state["scores"][player] / match["goals_to_win"],
                state["scores"][1 - player] / match["goals_to_win"],
                max(0, match["max_ticks"] - state["ticks"]) / match["max_ticks"],
                state["cage_remaining"] / max(1, match["cage_ticks"]),
                kit["blocks"] / 64, kit["golden_apples"] / 64, kit["arrows"] / 64,
                kit["arrow_refill_elapsed"] / max(1, match["arrow_refill_ticks"]),
                float(match["arrow_refill_ticks"] > 0), kit["selected_slot"] / 8,
            )
    if version >= 2:
        goals = environment.bridge["goals"]
        targets = np.asarray([(np.asarray(goals[1 - player]["min"]) + goals[1 - player]["max"]) / 2
                              for player in (0, 1)], dtype=np.float64)
        targets = np.broadcast_to(targets, (environment.count, 2, 3))
        actor_state = environment.actor_task_state()
        features[..., 10:17] = actor_task_observations(actor_state, targets)
    if version == 4:
        features[..., 17] = environment.bridge_match_features_v3()[..., 17]
    if version == 7:
        yaw = actor_state[..., 3]
        reduced = np.fmod(yaw, 360.0)
        quarter = np.where(
            reduced >= 0.0,
            np.where(reduced < 45.0, 0, np.where(reduced < 135.0, 1, np.where(reduced < 225.0, 2, np.where(reduced < 315.0, 3, 0)))),
            np.where(reduced >= -45.0, 0, np.where(reduced >= -135.0, 3, np.where(reduced >= -225.0, 2, np.where(reduced >= -315.0, 1, 0)))),
        )
        fx = actor_state[..., 0] - (np.floor(actor_state[..., 0]) + 0.5)
        fy = actor_state[..., 1] - np.floor(actor_state[..., 1])
        fz = actor_state[..., 2] - (np.floor(actor_state[..., 2]) + 0.5)
        forward_x = np.asarray([0, -1, 0, 1])[quarter]
        forward_z = np.asarray([1, 0, -1, 0])[quarter]
        right_x = np.asarray([1, 0, -1, 0])[quarter]
        right_z = np.asarray([0, 1, 0, -1])[quarter]
        raw_delta = yaw - quarter * 90.0
        yaw_offset = raw_delta - 360.0 * np.floor((raw_delta + 180.0) / 360.0)
        features[..., 17] = (fx * right_x + fz * right_z).astype(np.float32)
        features[..., 18] = (fx * forward_x + fz * forward_z).astype(np.float32)
        features[..., 19] = fy.astype(np.float32)
        features[..., 20] = (yaw_offset / 45.0).astype(np.float32)
    return {"scalar": scalar.copy(), "match": features, "voxels": voxels}


def _validate_structured_bridge_model(model, policy):
    validate_structured_model(model, policy)


def _validate_structured_bridge_consumer(model, plan, scenario):
    policy = plan["policy"]
    _validate_structured_bridge_model(model, policy)
    if validate_bridge_observation_descriptor(plan.get("bridge_observation")) != model.descriptor:
        raise ValueError("Structured Bridge plan and model descriptors differ")
    if (scenario.get("bridge") is None or not scenario.get("arenas")
            or policy["ticks_per_action"] != 1):
        raise ValueError("Structured Bridge requires a compatible fixed Bridge model and stage")
    _structured_opponents(plan["opponents"])
    _validate_bridge_opponents(policy, scenario, plan["opponents"])


def scene_key(scenario):
    return [{"weight": arena.get("weight", 1), **{name: arena["environment"].get(name)
            for name in ("bounds", "blocks", "rules")}} for arena in scenario["arenas"]]


def requires_new_worlds(current, next_scenario):
    if len(next_scenario["arenas"]) > 1 or scene_key(current) != scene_key(next_scenario):
        return True
    return (current.get("bridge") is not None or next_scenario.get("bridge") is not None) and current != next_scenario


def deployment_summary(plan, stage, stage_index):
    return {"name": plan.get("name", "Experiment"), "stage": stage["name"], "stage_index": stage_index,
            "environment": stage.get("environment_name", stage["name"]), "arenas": stage.get("arena_names", []),
            "controllers": "shared_learner", "sampling": "fixed_checkpoint_episode"}


def research_metadata(environment, hidden_dim, learner, scenario=None):
    result = metadata(environment, hidden_dim, learner)
    if environment.bridge is not None:
        if not any(environment.weights.values()):
            result.pop("reward_weights", None)
        result["reward_semantics"] = (bridge_scenario_reward_semantics(scenario) if scenario is not None
                          else bridge_reward_semantics(environment.bridge, environment.weights))
    return result


def _validate_checkpoint_model(metadata, descriptor, model_descriptor=None):
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint is missing model metadata")
    saved = metadata.get("bridge_observation")
    if "bridge_observation" in metadata:
        saved = validate_bridge_observation_descriptor(saved)
    if (descriptor is None) != ("bridge_observation" not in metadata) or (descriptor is not None and saved != descriptor):
        raise ValueError("Checkpoint structured Bridge model descriptor differs from the selected plan")
    expected = legacy_model_descriptor(descriptor) if model_descriptor is None else model_descriptor
    if checkpoint_model_descriptor(metadata, descriptor) != expected:
        raise ValueError("Checkpoint model architecture differs from the selected plan")


def resident_unsupported(plan, device):
    if device != "cuda":
        return "CUDA resident collection requires --device cuda"
    for stage in plan["stages"]:
        scenario = stage["scenario"]
        bridge = scenario.get("bridge") is not None
        if bridge:
            reason = bridge_sampling_resident_unsupported(scenario)
            if reason:
                return f"Stage {stage['name']!r}: {reason}"
            descriptor = plan.get("bridge_observation")
            if descriptor is None or validate_bridge_observation_descriptor(descriptor)["version"] not in (3, 4, 5, 6, 7):
                return f"Stage {stage['name']!r} requires a portable Bridge observation descriptor"
        if not bridge and len(scenario["arenas"]) != 1:
            return f"Stage {stage['name']!r} has multiple arenas"
        for component in ("spawns", "equipment"):
            if scenario.get(component, {}).get("sample") == "episode":
                return f"Stage {stage['name']!r} has per-episode {component} sampling"
        for entry in stage["opponents"]:
            definition = plan["opponents"][entry["id"]]
            supported = (definition["type"] in ("self_play", "checkpoint", "frozen_self_play") or
                         definition["type"] == "scripted" and definition.get("controller") == "stationary_target")
            if bridge:
                supported = (supported or definition["type"] == "scripted"
                             and definition.get("controller") == "bridge_fixed_lane")
            if not supported:
                return f"Stage {stage['name']!r} has unsupported opponent {entry['id']!r}"
    return None


def resident_plugin_unsupported(architecture, algorithm, trainer_options):
    from simulator.training.agent_api import agent_registration, trainer_registration
    from simulator.training.models import MODEL_REGISTRY

    identity = (architecture["name"], architecture["model_version"])
    if identity in MODEL_REGISTRY and identity not in (("bridge_voxel", 1), ("scalar_mlp", 1)):
        return f"Legacy model {identity[0]!r} does not declare resident capabilities"
    if identity not in MODEL_REGISTRY and not agent_registration(*identity).capabilities.resident:
        return f"Registered agent {identity[0]!r} does not support resident collection"
    if not trainer_registration(algorithm["name"], algorithm["algorithm_version"]).capabilities.resident:
        return f"Registered trainer {algorithm['name']!r} does not support resident collection"
    if algorithm["name"] == "ppo" and algorithm["algorithm_version"] == 1 and trainer_options.sample_style != "resident":
        return "Resident PPO requires trainer option sample_style='resident'"
    return None


def resident_opponent_unsupported(pool, stages):
    from simulator.training.agent_api import agent_registration

    names = {entry["id"] for stage in stages for entry in stage["opponents"]}
    for name in sorted(names):
        controller = pool.controllers[name]
        if not isinstance(controller, CheckpointController) or not isinstance(controller.model, AgentModelAdapter):
            continue
        descriptor = model_identity(controller.model)
        if not agent_registration(descriptor["name"], descriptor["model_version"]).capabilities.resident:
            return f"Checkpoint opponent {name!r} does not support resident collection"
    return None


class EpisodeMetrics:
    def __init__(self, count, history=(), window=1000):
        self.returns = np.zeros(count, dtype=np.float64)
        self.lengths = np.zeros(count, dtype=np.int64)
        self.history = deque(history, maxlen=window)
        self.begin_rollout()

    def begin_rollout(self):
        self.rollout_totals = {}
        self.opponent_totals = {}

    @staticmethod
    def accumulate(totals, episode):
        for name, value in (("count", 1), ("return", episode["return"]), ("length", episode["length"]),
                            (episode["outcome"], 1), (episode["outcome"] + "_length", episode["length"])):
            totals[name] = totals.get(name, 0) + value

    @staticmethod
    def summarize_totals(totals):
        count = totals.get("count", 0)
        result = {"training_episodes": count}
        if count:
            result.update(training_return=totals["return"] / count, training_length=totals["length"] / count)
            for outcome in ("win", "loss", "timeout", "draw"):
                amount = totals.get(outcome, 0)
                result[f"training_{outcome}_rate"] = amount / count
                if amount and outcome in ("win", "loss"):
                    result[f"training_{outcome}_length"] = totals[outcome + "_length"] / amount
        return result

    def rollout_snapshot(self):
        return {**self.summarize_totals(self.rollout_totals), "source": "recorded",
                "training_opponents": {name: self.summarize_totals(totals)
                                       for name, totals in sorted(self.opponent_totals.items())}}

    def reset(self):
        self.returns.fill(0)
        self.lengths.fill(0)
        self.history.clear()
        self.begin_rollout()

    def step(self, rewards, done, outcomes, opponents):
        self.returns += rewards
        self.lengths += 1
        for world, outcome, opponent in zip(np.flatnonzero(done), outcomes, opponents, strict=True):
            episode = {"return": float(self.returns[world]), "length": int(self.lengths[world]),
                       "outcome": outcome, "opponent": opponent}
            self.history.append(episode)
            self.accumulate(self.rollout_totals, episode)
            self.accumulate(self.opponent_totals.setdefault(opponent, {}), episode)
        self.returns[done] = 0
        self.lengths[done] = 0

    @staticmethod
    def summarize(episodes):
        result = {"training_episodes": len(episodes)}
        if not episodes:
            return result
        result.update(training_return=sum(episode["return"] for episode in episodes) / len(episodes),
                      training_length=sum(episode["length"] for episode in episodes) / len(episodes))
        for outcome in ("win", "loss", "timeout", "draw"):
            selected = [episode for episode in episodes if episode["outcome"] == outcome]
            result[f"training_{outcome}_rate"] = len(selected) / len(episodes)
            if selected and outcome in ("win", "loss"):
                result[f"training_{outcome}_length"] = sum(episode["length"] for episode in selected) / len(selected)
        return result

    def snapshot(self):
        episodes = list(self.history)
        result = self.summarize(episodes)
        result["training_episode_window"] = self.history.maxlen
        result["training_opponents"] = {
            name: self.summarize([episode for episode in episodes if episode["opponent"] == name])
            for name in sorted({episode["opponent"] for episode in episodes})}
        return result


class SampledWorlds:
    """Group worlds by immutable scene; changing players never recreates terrain."""

    def __init__(self, scenario, contract, count, device, library, max_ticks, seed, state=None):
        self.resources = ExitStack()
        self.count, self.device, self.contract = count, device, contract
        self.episode_metrics = EpisodeMetrics(count)
        self.max_ticks_override = max_ticks
        self.schema = contract
        self.observation_dim = contract["observation_dim"]
        self.action_names = tuple(contract["action_names"])
        self.action_count = len(self.action_names)
        bridge = scenario.get("bridge")
        self.bridge_scenario = deepcopy(scenario) if bridge is not None else None
        self.sampled_bridge = bridge is not None and any(scenario.get(name) for name in ("spawns", "equipment"))
        sampler_scenario = {name: value for name, value in scenario.items() if name != "bridge"}
        sampler_scenario["arenas"] = [{key: value for key, value in arena.items() if key != "bridge"}
                          for arena in scenario["arenas"]]
        self.sampler = (BridgeEpisodeSampler(scenario, count, seed) if self.sampled_bridge
                        else EpisodeSampler(sampler_scenario, count, seed))
        if state is not None:
            self.sampler.load_state_dict(state)
        self.groups = []
        directory = Path(self.resources.enter_context(tempfile.TemporaryDirectory()))
        try:
            initial = [self.sampler.players(world) for world in range(count)]
            for arena_id in sorted(set(self.sampler.arenas)):
                ids = np.flatnonzero(np.asarray(self.sampler.arenas) == arena_id)
                definition = deepcopy(scenario["arenas"][arena_id]["environment"])
                definition["players"] = initial[int(ids[0])]
                path = directory / f"arena-{arena_id}.json"
                path.write_text(json.dumps(definition, allow_nan=False), encoding="utf-8")
                environment = self.resources.enter_context(Environment(len(ids), device, path, library,
                    max_ticks, (seed + arena_id) % 2**63, contract=contract,
                    bridge=scenario["arenas"][arena_id].get("bridge", bridge)))
                if bridge is None or self.sampled_bridge:
                    environment.reset_players([initial[int(world)] for world in ids], np.ones(len(ids), dtype=bool))
                self.groups.append((ids, environment))
            self.max_ticks = max(environment.max_ticks for _, environment in self.groups)
            self.build_info = self.groups[0][1].build_info
        except BaseException:
            self.resources.close()
            raise

    def configure(self, stage):
        scenario = stage["scenario"]
        if self.bridge_scenario is not None:
            if scenario != self.bridge_scenario:
                raise ValueError("Changing a Bridge scenario requires a new environment batch")
            if "rewards" in stage and any(environment.weights != stage["rewards"]["weights"]
                                          for _, environment in self.groups):
                raise ValueError("Bridge stage rewards disagree with its environment batch")
            self.episode_metrics.reset()
            return
        if scenario.get("bridge") is not None:
            raise ValueError("Changing to Bridge requires a new environment batch")
        self.episode_metrics.reset()
        self.sampler.configure(scenario)
        for ids, environment in self.groups:
            arena_id = self.sampler.arenas[int(ids[0])]
            definition = stage["scenario"]["arenas"][arena_id]["environment"]
            limit = self.max_ticks_override if self.max_ticks_override is not None else definition.get("max_ticks", 300)
            if environment.max_ticks != limit:
                environment.set_max_ticks(limit)
            environment.set_rewards(stage["rewards"]["weights"])
        self.max_ticks = max(environment.max_ticks for _, environment in self.groups)

    @contextmanager
    def profile_collection(self, timer):
        with ExitStack() as stack:
            if timer.enabled:
                for _, environment in self.groups:
                    stack.enter_context(environment.profile_collection(timer))
            yield

    def observe(self):
        result = np.empty((self.count, 2, self.observation_dim), dtype=np.float32)
        for ids, environment in self.groups:
            result[ids] = environment.observe()
        return result

    def bridge_observations(self, scalar, descriptor=None, states=None):
        if self.bridge_scenario is None:
            raise ValueError("Structured Bridge observations require Bridge worlds")
        if (not isinstance(scalar, np.ndarray) or scalar.dtype != np.float32
                or scalar.shape != (self.count, 2, self.observation_dim)):
            raise ValueError("Bridge scalar observations have an invalid shape or dtype")
        feature_count = 10 if descriptor is None else len(descriptor["match_features"])
        voxel_shape = (5, 9, 9) if descriptor is None else tuple(descriptor["voxel_shape"])
        result = {"scalar": np.empty((self.count, 2, self.observation_dim), dtype=np.float32),
                  "match": np.empty((self.count, 2, feature_count), dtype=np.float32),
                  "voxels": np.empty((self.count, 2, *voxel_shape), dtype=np.uint8)}
        for ids, environment in self.groups:
            group_states = None if states is None else [states[int(world)] for world in ids]
            inputs = bridge_observation_inputs(environment, scalar[ids], descriptor, group_states)
            for name in result:
                result[name][ids] = inputs[name]
        return result

    def bridge_reset_episodes(self):
        if self.bridge_scenario is None:
            raise ValueError("Bridge reset episodes require Bridge worlds")
        result = np.empty(self.count, dtype=np.uint64)
        for ids, environment in self.groups:
            result[ids] = environment.bridge_reset_episodes()
        return result.tolist()

    def restore_bridge_reset_episodes(self, episodes):
        if (self.bridge_scenario is None or not isinstance(episodes, list) or len(episodes) != self.count
                or any(type(value) is not int or not 0 <= value < 2**64 - 1 for value in episodes)):
            raise ValueError("Invalid Bridge checkpoint reset episodes")
        for ids, environment in self.groups:
            environment.restore_bridge_reset_episodes([episodes[int(world)] for world in ids])

    def reset(self, mask=None, timer=None):
        timer = timer or CollectionTimer(self.device)
        mask = np.ones(self.count, dtype=bool) if mask is None else np.asarray(mask)
        if mask.shape != (self.count,) or mask.dtype.kind != "b":
            raise ValueError("Sampled reset mask must contain one boolean per world")
        if self.bridge_scenario is not None and not self.sampled_bridge:
            observations = np.empty((self.count, 2, self.observation_dim), dtype=np.float32)
            for ids, environment in self.groups:
                selected = mask[ids]
                observations[ids] = environment.reset(selected) if selected.any() else environment.observe()
            return observations
        with timer.phase("environment_reset.sample"):
            definitions = {int(world): self.sampler.players(int(world), timer.counts if timer.enabled else None)
                           for world in np.flatnonzero(mask)}
        observations = np.empty((self.count, 2, self.observation_dim), dtype=np.float32)
        for ids, environment in self.groups:
            selected = mask[ids]
            if selected.any():
                with timer.phase("environment_reset.payload"):
                    players = [definitions[int(world)] if selected[index] else None
                               for index, world in enumerate(ids)]
                observations[ids] = environment.reset_players(players, selected, timer=timer)
            else:
                with timer.phase("environment_reset.unchanged_observe"):
                    observations[ids] = environment.observe()
        return observations

    def step(self, actions):
        observations = np.empty((self.count, 2, self.observation_dim), dtype=np.float32)
        rewards = np.empty((self.count, 2), dtype=np.float32)
        terminated, truncated = np.zeros(self.count, dtype=bool), np.zeros(self.count, dtype=bool)
        for ids, environment in self.groups:
            obs, rew, term, trunc = environment.step(actions[ids])
            observations[ids], rewards[ids], terminated[ids], truncated[ids] = obs, rew, term, trunc
        return observations, rewards, terminated, truncated

    def step_reward_totals(self, learner_slots):
        totals = dict.fromkeys(REWARD_NAMES, 0.0)
        for ids, environment in self.groups:
            selected = np.zeros((len(ids), 2), dtype=bool)
            selected[np.arange(len(ids)), learner_slots[ids]] = True
            contributions = environment.step_reward_totals(selected)
            if contributions is None:
                return None
            for name, amount in contributions.items():
                totals[name] += amount
        return totals

    def step_behavior_events(self):
        result = np.empty((self.count, 2, 3), dtype=np.float32)
        for ids, environment in self.groups:
            result[ids] = environment.step_behavior_events()
        return result

    def bridge_goal_counts(self, learner_slots, states=None):
        goals_for = goals_against = 0
        for ids, environment in self.groups:
            group_states = environment.bridge_state() if states is None else [states[int(world)] for world in ids]
            for local, state in enumerate(group_states):
                player = int(learner_slots[ids[local]])
                goals_for += int(state["scored"][player])
                goals_against += int(state["scored"][1 - player])
        return goals_for, goals_against

    def bridge_reward_totals(self, learner_slots):
        if any(environment.build_info.get("bridge_objective_reward_version") != 1 for _, environment in self.groups):
            return None
        totals = np.zeros(4, dtype=np.float64)
        for ids, environment in self.groups:
            terms = environment.bridge_reward_terms()
            totals += terms[np.arange(len(ids)), learner_slots[ids]].sum(axis=0)
        return dict(zip(("bridge_reward_score", "bridge_reward_opponent_score",
                         "bridge_reward_toward", "bridge_reward_away"), totals.tolist()))

    def bridge_states(self):
        if self.bridge_scenario is None:
            raise ValueError("Bridge state requires Bridge worlds")
        states = [None] * self.count
        for ids, environment in self.groups:
            for world, state in zip(ids, environment.bridge_state(), strict=True):
                states[int(world)] = state
        return states

    def losses(self, mask):
        result = np.zeros((self.count, 2), dtype=bool)
        for ids, environment in self.groups:
            if mask[ids].any():
                result[ids] = environment.losses(mask[ids])
        return result

    def outcomes(self, done, terminated, learner_slots, states=None):
        if self.bridge_scenario is None:
            losses = self.losses(done)
            return ["timeout" if not terminated[world] else
                    "draw" if losses[world, 0] == losses[world, 1] else
                    "loss" if losses[world, learner_slots[world]] else "win"
                    for world in np.flatnonzero(done)]
        results = {}
        for ids, environment in self.groups:
            if not done[ids].any():
                continue
            group_states = environment.bridge_state() if states is None else [states[int(world)] for world in ids]
            for local, world in enumerate(ids):
                if not done[world]:
                    continue
                outcome = group_states[local]["outcome"]
                if not terminated[world]:
                    results[int(world)] = "timeout"
                elif outcome == "draw":
                    results[int(world)] = "draw"
                elif outcome in ("team0", "team1"):
                    results[int(world)] = "win" if outcome == f"team{learner_slots[world]}" else "loss"
                else:
                    raise RuntimeError(f"Invalid terminated Bridge outcome: {outcome!r}")
        return [results[int(world)] for world in np.flatnonzero(done)]

    def episode(self, world):
        for ids, environment in self.groups:
            found = np.flatnonzero(ids == world)
            if len(found):
                local = int(found[0])
                return environment.episode_scenario(local), environment.replay_frame(local)
        raise ValueError("Unknown world")

    def episode_scenario(self, world):
        for ids, environment in self.groups:
            found = np.flatnonzero(ids == world)
            if len(found):
                return environment.episode_scenario(int(found[0]))
        raise ValueError("Unknown world")

    def close(self):
        self.resources.close()


class OpponentPool:
    def __init__(self, definitions, contract, count, device, seed, learner=None, learner_seat=None):
        if learner_seat not in (None, 0, 1):
            raise ValueError("Learner seat must be None, 0, or 1")
        self.learner_seat = learner_seat
        self.count = count
        self.names = list(definitions)
        streams = np.random.SeedSequence(seed).spawn(2)
        self.rng, self.side_rng = [np.random.default_rng(stream) for stream in streams]
        self.controllers = {name: create_controller(definition, contract, count, device,
            int(np.random.SeedSequence([seed, index + 1]).generate_state(1)[0]), learner=learner)
            for index, (name, definition) in enumerate(definitions.items())}
        self.assignments = np.zeros(count, dtype=int)
        self.learner_slots = np.zeros(count, dtype=int)
        self.mixture: list[dict] = []

    def configure(self, mixture, controls=None):
        weights(mixture)
        self.mixture = mixture
        for controller in self.controllers.values():
            if isinstance(controller, SelfPlayController):
                controller.set_controls({"fixed": {}} if controls is None else controls)

    def reset(self, mask):
        if not self.mixture:
            raise ValueError("Configure the opponent mixture before reset")
        for controller in self.controllers.values():
            controller.reset(mask)
        ids = np.flatnonzero(mask)
        selected = self.rng.choice(len(self.mixture), len(ids), p=weights(self.mixture))
        self.assignments[ids] = [self.names.index(self.mixture[int(index)]["id"]) for index in selected]
        self.learner_slots[ids] = (self.learner_seat if self.learner_seat is not None
                                   else self.side_rng.integers(0, 2, len(ids)))

    def capture(self, learner, update, controls, force=False):
        for controller in self.controllers.values():
            if isinstance(controller, FrozenSelfPlayController):
                controller.capture(learner, update, controls, force)

    def copy_snapshots(self, source):
        for name, controller in self.controllers.items():
            if isinstance(controller, FrozenSelfPlayController):
                controller.copy_snapshot(source.controllers[name])

    def act(self, observations, learner_actions, bridge_inputs=None):
        actions = np.empty((self.count, 2, learner_actions.shape[-1]), dtype=np.int64)
        ids = np.arange(self.count)
        actions[ids, self.learner_slots] = learner_actions
        for index, name in enumerate(self.names):
            selected = np.flatnonzero(self.assignments == index)
            if len(selected):
                controller = self.controllers[name]
                slots = 1 - self.learner_slots[selected]
                if bridge_inputs is not None and isinstance(controller, (SelfPlayController, CheckpointController)):
                    opponent_inputs = {key: value[selected, slots] for key, value in bridge_inputs.items()}
                else:
                    opponent_inputs = observations[selected, slots]
                opponent_actions = controller.act(opponent_inputs, indices=selected)
                raw = np.asarray(opponent_actions)
                if raw.shape != (len(selected), learner_actions.shape[-1]) or raw.dtype.kind not in "iu":
                    raise ValueError(f"Controller {name} returned an invalid action shape/dtype")
                actions[selected, 1 - self.learner_slots[selected]] = raw
        return actions

    def provenance(self, world):
        name = self.names[int(self.assignments[world])]
        controller = self.controllers[name]
        provenance = controller.provenance
        if isinstance(controller, FrozenSelfPlayController):
            provenance["snapshot_update"] = int(controller.snapshot_updates[world])
        if isinstance(controller, SelfPlayController) and "bridge_observation" in provenance:
            provenance["actor_slot"] = int(world)
            if (isinstance(controller, FrozenSelfPlayController)
                    and provenance["snapshot_update"] not in controller.snapshots):
                raise ValueError(f"Bridge frozen self-play opponent {name!r} snapshot is unavailable")
            fixed = (controller.snapshots[provenance["snapshot_update"]][1]
                     if isinstance(controller, FrozenSelfPlayController) else controller._fixed)
            provenance["fixed_actions"] = fixed.copy()
            if isinstance(controller, FrozenSelfPlayController):
                provenance["snapshot_sha256"] = _bridge_snapshot_sha256(controller, provenance["snapshot_update"])
        return {"id": name, "controller": provenance,
                "learner_slot": int(self.learner_slots[world])}

    def state_dict(self):
        return {"rng": self.rng.bit_generator.state, "side_rng": self.side_rng.bit_generator.state,
                "controllers": {name: controller.state_dict() for name, controller in self.controllers.items()}}

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state["rng"]
        self.side_rng.bit_generator.state = state["side_rng"]
        if set(state["controllers"]) != set(self.controllers):
            raise ValueError("Checkpoint opponent pool differs")
        for name, saved in state["controllers"].items():
            self.controllers[name].load_state_dict(saved)


class ResidentFixedLane:
    def __init__(self, controller, device):
        self.directions = torch.full((controller.count,), -1, dtype=torch.long, device=device)
        self.feature, descriptor = controller._features["self.yaw_fraction"]
        self.scale = descriptor["scale"]
        self.yaw_column, yaw_choices = controller._heads["yaw"]
        self.yaw_choices = torch.tensor(yaw_choices, dtype=torch.float64, device=device)
        self.movement_column, movement_choices = controller._heads["movement"]
        self.forward = movement_choices.index("forward")
        self.neutral_movement = movement_choices.index("neutral")
        self.neutral = torch.as_tensor(controller._neutral, device=device)
        self.enabled = [(controller._heads[name][0], controller._heads[name][1].index(True))
                        for name in ("jump", "sprint", "sneak") if getattr(controller, name)]
        self.placing = controller.place_blocks
        if self.placing:
            self.pitch_feature, pitch_descriptor = controller._features["self.pitch_fraction"]
            self.pitch_scale = pitch_descriptor["scale"]
            self.pitch_column, pitch_choices = controller._heads["pitch"]
            self.pitch_choices = torch.tensor(pitch_choices, dtype=torch.float64, device=device)
            self.weapon_column, weapon_choices = controller._heads["weapon"]
            self.block_choice = weapon_choices.index(controller.block_slot)
            self.use_column, use_choices = controller._heads["use_item"]
            self.use_choice = use_choices.index(True)
        self.attacking = controller.attack_nearby
        if self.attacking:
            names = ("opponent.alive", "relative.x", "relative.z", "target.distance_fraction",
                     "target.yaw_error", "target.pitch_error", "self.weapon_slot")
            self.combat_features = {name: (controller._features[name][0], controller._features[name][1]["scale"])
                                    for name in names}
            self.sword_slot = controller.sword_slot
            self.sword_choice = weapon_choices.index(controller.sword_slot)
            self.attack_column, attack_choices = controller._heads["attack"]
            self.attack_choice = attack_choices.index(True)
            self.combat_false = [(controller._heads[name][0], controller._heads[name][1].index(False))
                                 for name in ("jump", "sprint", "use_item") if name in controller._heads]
            self.attack_cooldowns = torch.zeros(controller.count, dtype=torch.long, device=device)

    def reset(self, mask):
        self.directions = torch.where(mask, -1, self.directions)
        if self.attacking:
            self.attack_cooldowns = torch.where(mask, 0, self.attack_cooldowns)

    def act(self, observations, selected):
        yaw = torch.remainder(observations[:, self.feature].to(torch.float64) / self.scale * 180 + 180, 360) - 180
        uninitialized = self.directions == -1
        distance = torch.minimum(yaw.abs(), 180 - yaw.abs())
        valid = ~uninitialized | (distance < 45)
        initial = (yaw.abs() > 90).to(torch.long)
        self.directions = torch.where(selected & uninitialized & valid, initial, self.directions)
        error = torch.remainder(self.directions * 180 - yaw + 180, 360) - 180
        actions = self.neutral.expand(len(observations), -1).clone()
        actions[:, self.yaw_column] = (error.unsqueeze(1) - self.yaw_choices).abs().argmin(dim=1)
        actions[:, self.movement_column] = torch.where(error.abs() <= 1, self.forward, self.neutral_movement)
        for column, choice in self.enabled:
            actions[:, column] = choice
        if self.placing:
            pitch = observations[:, self.pitch_feature].to(torch.float64) / self.pitch_scale * 90
            actions[:, self.pitch_column] = (90 - pitch.unsqueeze(1) - self.pitch_choices).abs().argmin(dim=1)
            actions[:, self.weapon_column] = self.block_choice
            actions[:, self.use_column] = self.use_choice
        if self.attacking:
            features = {name: observations[:, index].to(torch.float64) / scale
                        for name, (index, scale) in self.combat_features.items()}
            distance = features["target.distance_fraction"] * 10
            forward = features["relative.z"] * torch.where(self.directions == 0, 1, -1)
            nearby = ((features["opponent.alive"] >= 0.5) & (forward > 0)
                      & (features["relative.x"].abs() <= 0.15) & (distance <= 4))
            yaw_error = features["target.yaw_error"] * 180
            pitch_error = features["target.pitch_error"] * 90
            for column, choices, aim_error in ((self.yaw_column, self.yaw_choices, yaw_error),
                                                (self.pitch_column, self.pitch_choices, pitch_error)):
                aim = (aim_error.unsqueeze(1) - choices).abs().argmin(dim=1)
                actions[:, column] = torch.where(nearby, aim, actions[:, column])
            actions[:, self.movement_column] = torch.where(nearby, self.neutral_movement, actions[:, self.movement_column])
            for column, choice in self.combat_false:
                actions[:, column] = torch.where(nearby, choice, actions[:, column])
            actions[:, self.weapon_column] = torch.where(nearby, self.sword_choice, self.block_choice)
            attack = (nearby & (distance <= 3) & (yaw_error.abs() <= 5) & (pitch_error.abs() <= 5)
                      & (features["self.weapon_slot"] == self.sword_slot) & (self.attack_cooldowns == 0))
            actions[:, self.attack_column] = torch.where(attack, self.attack_choice, actions[:, self.attack_column])
            next_cooldowns = torch.where(attack, 12, (self.attack_cooldowns - 1).clamp(min=0))
            self.attack_cooldowns = torch.where(selected, next_cooldowns, self.attack_cooldowns)
        return actions, valid


def _resident_bridge_observations(model, observations, count, device):
    if set(observations) != {"scalar", "match", "voxels"}:
        raise ValueError("Resident Bridge observations require scalar, match and voxels")
    voxel_shape = tuple(model.descriptor["voxel_shape"]) if getattr(model, "descriptor", None) else (5, 9, 9)
    shapes = {"scalar": (count, 2, model.observation_dim),
              "match": (count, 2, model.match_dim), "voxels": (count, 2, *voxel_shape)}
    dtypes = {"scalar": torch.float32, "match": torch.float32, "voxels": torch.uint8}
    for name, value in observations.items():
        if (not isinstance(value, torch.Tensor) or value.shape != shapes[name]
                or value.dtype != dtypes[name] or value.device != device):
            raise ValueError(f"Invalid resident Bridge {name} observation buffer")
    scalar_finite = torch.isfinite(observations["scalar"])
    match_finite = torch.isfinite(observations["match"])
    valid = (scalar_finite.all(dim=(1, 2)) & match_finite.all(dim=(1, 2))
             & (observations["voxels"] < 5).all(dim=(1, 2, 3, 4)))
    safe = {"scalar": torch.where(scalar_finite, observations["scalar"], 0),
            "match": torch.where(match_finite, observations["match"], 0),
            "voxels": observations["voxels"].clamp(max=4)}
    return safe, valid


class ResidentOpponentPool:
    def __init__(self, pool, device, seed):
        if not pool.mixture:
            raise ValueError("Configure the opponent mixture before enabling resident opponents")
        reason = resident_opponent_unsupported(pool, [{"opponents": pool.mixture}])
        if reason is not None:
            raise ValueError(reason)
        self.pool = pool
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.count = pool.count
        self.learner_seat = pool.learner_seat
        self.names = pool.names
        self.controllers = []
        self.lanes = {}
        self.frozen = {}
        for entry in pool.mixture:
            name = entry["id"]
            controller = pool.controllers[name]
            if type(controller) is StationaryTargetController:
                neutral = torch.as_tensor(controller._neutral, device=self.device)
            elif type(controller) is BridgeFixedLaneController:
                neutral = torch.as_tensor(controller._neutral, device=self.device)
                self.lanes[self.names.index(name)] = ResidentFixedLane(controller, self.device)
            elif type(controller) in (SelfPlayController, CheckpointController):
                neutral = None
            elif type(controller) is FrozenSelfPlayController:
                neutral = None
                self.frozen[self.names.index(name)] = {
                    "updates": torch.full((self.count,), controller.latest_update, dtype=torch.long, device=self.device),
                    "snapshots": dict(controller.snapshots)}
            else:
                raise ValueError(f"Resident rollout does not support opponent {name!r}")
            self.controllers.append((self.names.index(name), controller, neutral))
        cumulative = np.cumsum(weights(pool.mixture))
        cumulative[-1] = 1.0
        self.cumulative = torch.as_tensor(cumulative, device=self.device)
        self.choices = torch.tensor([self.names.index(entry["id"]) for entry in pool.mixture],
                                    dtype=torch.long, device=self.device)
        self.assignments = torch.zeros(self.count, dtype=torch.long, device=self.device)
        self.learner_slots = torch.zeros(self.count, dtype=torch.long, device=self.device)
        self.indices = torch.arange(self.count, device=self.device)
        self.seed = seed % 2**63
        self.episodes = torch.zeros(self.count, dtype=torch.long, device=self.device)
        self.learner_rng = torch.Generator(device=self.device).manual_seed((seed + 2) % 2**63)
        from simulator.training.models import actor_rng_for_generator
        self.learner_actor_rng = actor_rng_for_generator(self.learner_rng)
        self.opponent_actor_rngs = {
            index: actor_rng_for_generator(controller._generator)
            for index, controller, neutral in self.controllers if neutral is None
        }

    def _uniform(self, stream):
        value = self.indices * 6364136223846793005 + self.episodes * 1442695040888963407
        value = value + ((self.seed + stream * 2862933555777941757) % 2**63)
        value = (value ^ ((value >> 30) & ((1 << 34) - 1))) * -4658895280553007687
        value = (value ^ ((value >> 27) & ((1 << 37) - 1))) * -7723592293110705685
        value = value ^ ((value >> 31) & ((1 << 33) - 1))
        return (value & ((1 << 53) - 1)).to(torch.float64) * (1.0 / (1 << 53))

    def reset(self, mask):
        if mask.shape != (self.count,) or mask.dtype != torch.bool or mask.device != self.device:
            raise ValueError("Resident opponent reset mask must be a device boolean vector")
        selected = self.choices[torch.searchsorted(self.cumulative, self._uniform(0))]
        sides = (torch.full_like(selected, self.learner_seat) if self.learner_seat is not None
                 else (self._uniform(1) >= 0.5).to(torch.long))
        self.assignments = torch.where(mask, selected, self.assignments)
        self.learner_slots = torch.where(mask, sides, self.learner_slots)
        self.episodes += mask.to(torch.long)
        for lane in self.lanes.values():
            lane.reset(mask)
        for index, controller, _ in self.controllers:
            if index in self.frozen:
                frozen = self.frozen[index]
                frozen["snapshots"].update(controller.snapshots)
                frozen["updates"] = torch.where(mask, controller.latest_update, frozen["updates"])

    def sync_snapshots(self):
        for index, controller, _ in self.controllers:
            if index in self.frozen:
                frozen = self.frozen[index]
                controller.snapshots.update(frozen["snapshots"])
                controller.snapshot_updates[:] = frozen["updates"].cpu().numpy()
                controller._prune()
                frozen["snapshots"] = dict(controller.snapshots)

    def _model_actions(self, model, inputs, action_names, fixed, generator, rng, deterministic=False):
        if not isinstance(model, AgentModelAdapter):
            return resident_policy_actions(model, inputs, action_names, fixed, generator, deterministic)
        actions = model.act(inputs, deterministic=deterministic, fixed=fixed, rng=rng)
        zeros = torch.zeros(actions.shape[0], dtype=torch.float32, device=self.device)
        return actions, zeros, zeros, torch.ones_like(zeros, dtype=torch.bool)

    def act(self, model, observations, action_names, fixed, *, trainer=None, agent=None):
        slots = self.learner_slots
        if isinstance(observations, dict):
            safe, input_valid = _resident_bridge_observations(model, observations, self.count, self.device)
            current = {name: value[self.indices, slots] for name, value in safe.items()}
            other = {name: value[self.indices, 1 - slots] for name, value in safe.items()}
            other_scalar = other["scalar"]
        else:
            current = observations[self.indices, slots]
            other = observations[self.indices, 1 - slots]
            other_scalar = other
            input_valid = torch.isfinite(observations).all(dim=(1, 2))
        action_batch = None
        if trainer is None:
            learner, log_probs, values, valid = self._model_actions(
                model, current, action_names, fixed, self.learner_rng, self.learner_actor_rng)
        else:
            from simulator.training.agent_api import ObservationBatch, validate_actions
            fields = current if isinstance(current, dict) else {"scalar": current}
            current_batch = ObservationBatch(agent.observation_spec, fields)
            action_batch = trainer.act(current_batch, fixed=fixed, rng=self.learner_actor_rng)
            validate_actions(action_batch, current_batch, agent.action_spec, fixed=fixed)
            learner = action_batch.indices
            log_probs = action_batch.extras.get("ppo_log_prob")
            values = action_batch.extras.get("ppo_value")
            if log_probs is None:
                log_probs = torch.zeros(self.count, device=self.device)
            if values is None:
                values = torch.zeros(self.count, device=self.device)
            valid = torch.ones(self.count, dtype=torch.bool, device=self.device)
        valid = valid & input_valid
        opponent = torch.zeros_like(learner)
        for index, controller, neutral in self.controllers:
            selected = self.assignments == index
            if index in self.lanes:
                actions, opponent_valid = self.lanes[index].act(other_scalar, selected)
                valid = valid & (~selected | opponent_valid)
            elif index in self.frozen:
                actions = torch.zeros_like(learner)
                matched = torch.zeros_like(selected)
                frozen = self.frozen[index]
                for update, (snapshot, snapshot_fixed) in frozen["snapshots"].items():
                    assigned = selected & (frozen["updates"] == update)
                    matched |= assigned
                    snapshot_actions, _, _, opponent_valid = self._model_actions(
                        snapshot, other, action_names, snapshot_fixed, controller._generator,
                        self.opponent_actor_rngs[index], controller.deterministic)
                    actions = torch.where(assigned.unsqueeze(-1), snapshot_actions, actions)
                    valid = valid & (~assigned | opponent_valid)
                valid = valid & (~selected | matched)
            elif neutral is None:
                actions, _, _, opponent_valid = self._model_actions(
                    controller.model if type(controller) is CheckpointController else model,
                    other, action_names, controller._fixed, controller._generator,
                    self.opponent_actor_rngs[index], controller.deterministic)
                valid = valid & (~selected | opponent_valid)
            else:
                actions = neutral.expand_as(learner)
            opponent = torch.where(selected.unsqueeze(-1), actions, opponent)
        first = torch.where((slots == 0).unsqueeze(-1), learner, opponent)
        second = torch.where((slots == 1).unsqueeze(-1), learner, opponent)
        result = current, learner, log_probs, values, torch.stack((first, second), dim=1), valid
        return result if action_batch is None else (*result, action_batch)

    def state_dict(self):
        return {"episodes": self.episodes.cpu().clone(), "learner_rng": self.learner_rng.get_state()}

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or set(state) != {"episodes", "learner_rng"}
                or not isinstance(state["episodes"], torch.Tensor)
                or state["episodes"].dtype != torch.long or state["episodes"].shape != (self.count,)
                or (state["episodes"] < 0).any().item()):
            raise ValueError("Invalid resident opponent RNG state")
        self.episodes.copy_(state["episodes"])
        try:
            self.learner_rng.set_state(state["learner_rng"].cpu())
        except (AttributeError, RuntimeError, TypeError) as error:
            raise ValueError("Invalid resident opponent RNG state") from error


def resident_requirements_unsupported(requirements, worlds, observation_spec):
    from simulator.training.agent_api import CollectionRequirements
    from simulator.training.agent_runtime import BRIDGE_EVENTS, DUEL_EVENTS

    if not isinstance(requirements, CollectionRequirements):
        raise ValueError("Trainer collection requirements must be CollectionRequirements")
    available = {field.name for field in observation_spec.fields}
    missing = (requirements.observation_fields | requirements.next_observation_fields) - available
    if missing:
        return f"Resident observations do not provide: {', '.join(sorted(missing))}"
    if worlds.bridge_scenario is not None:
        supported = BRIDGE_EVENTS
        extended = requirements.events & (BRIDGE_EVENTS - {"bridge_scored", "bridge_opponent_scored"})
        if extended and (worlds.build_info.get("cuda_resident_bridge_events_version") != 1
                         or any(getattr(environment.native, "mcsim_register_cuda_bridge_events", None) is None
                                for _, environment in worlds.groups)):
            return "Native library lacks resident Bridge events"
    else:
        supported = DUEL_EVENTS.keys()
        if requirements.events and worlds.build_info.get("cuda_resident_behavior_version") != 1:
            return "Native library lacks resident duel behavior events"
    unsupported = requirements.events - supported
    if unsupported:
        return f"Resident collector cannot provide events: {', '.join(sorted(unsupported))}"
    return None


class ResidentGroupedBatches:
    def __init__(self, worlds, bridge_descriptor, behavior_events, bridge_events):
        self.count = worlds.count
        self.groups = []
        for ids, environment in worlds.groups:
            environment.register_cuda_observations()
            actions = environment.register_cuda_actions()
            buffers = environment.register_cuda_resident(
                bridge_descriptor, behavior_events=behavior_events, bridge_events=bridge_events)
            indices = torch.as_tensor(ids, dtype=torch.long, device=actions.device)
            self.groups.append((ids, indices, environment, actions, buffers))
        first_actions, first_buffers = self.groups[0][3:]
        self.actions = first_actions.new_empty((self.count, *first_actions.shape[1:]))
        self.buffers = {name: value.new_empty((self.count, *value.shape[1:]))
                        for name, value in first_buffers.items()}
        scalar = self.groups[0][2]._cuda_observations
        self.scalar = scalar.new_empty((self.count, *scalar.shape[1:]))
        self.observations = ({"scalar": self.scalar, "match": self.buffers["bridge_match"],
                              "voxels": self.buffers["bridge_voxels"]}
                             if bridge_descriptor is not None else self.scalar)

    def _gather_observations(self, indices, observations):
        if isinstance(observations, dict):
            self.scalar.index_copy_(0, indices, observations["scalar"])
            self.buffers["bridge_match"].index_copy_(0, indices, observations["match"])
            self.buffers["bridge_voxels"].index_copy_(0, indices, observations["voxels"])
        else:
            self.scalar.index_copy_(0, indices, observations)

    def observe_cuda_async(self):
        for _, indices, environment, _, _ in self.groups:
            self._gather_observations(indices, environment.observe_cuda_async())
        return self.observations

    def step_cuda_resident_async(self):
        for _, indices, environment, actions, buffers in self.groups:
            torch.index_select(self.actions, 0, indices, out=actions)
            observations, _ = environment.step_cuda_resident_async()
            self._gather_observations(indices, observations)
            for name, value in buffers.items():
                if name not in ("reset_mask", "bridge_match", "bridge_voxels"):
                    self.buffers[name].index_copy_(0, indices, value)
        return self.observations, self.buffers

    def reset_cuda_resident_async(self):
        for _, indices, environment, _, buffers in self.groups:
            torch.index_select(self.buffers["reset_mask"], 0, indices, out=buffers["reset_mask"])
            self._gather_observations(indices, environment.reset_cuda_resident_async())
        return self.observations

    def wait_cuda_actions(self):
        for _, _, environment, _, _ in self.groups:
            environment.wait_cuda_actions()

    def cuda_reset_episodes(self):
        result = torch.empty(self.count, dtype=torch.int64)
        for ids, _, environment, _, _ in self.groups:
            result[torch.as_tensor(ids, dtype=torch.long)] = environment.cuda_reset_episodes()
        return result

    def set_cuda_reset_episodes(self, episodes):
        if not isinstance(episodes, torch.Tensor) or episodes.dtype != torch.int64 or episodes.shape != (self.count,):
            raise ValueError("CUDA reset episodes must be an int64 tensor with one entry per world")
        episodes = episodes.cpu()
        for ids, _, environment, _, _ in self.groups:
            environment.set_cuda_reset_episodes(episodes[torch.as_tensor(ids, dtype=torch.long)])


class ResidentCollector:
    def __init__(self, worlds, pool, seed, bridge_descriptor=None, behavior_events=False, bridge_events=False):
        if worlds.device != "cuda" or (worlds.bridge_scenario is None and len(worlds.groups) != 1):
            raise ValueError("Resident rollout requires CUDA arena batches")
        if worlds.sampled_bridge:
            raise ValueError("Resident Bridge requires fixed spawns and equipment")
        for component in ("spawns", "equipment"):
            if worlds.sampler.scenario.get(component, {}).get("sample") == "episode":
                raise ValueError(f"Resident rollout does not support per-episode {component} sampling")
        self.worlds = worlds
        self.pool = ResidentOpponentPool(pool, "cuda", seed)
        self.device = self.pool.device
        self.returns = torch.zeros(worlds.count, dtype=torch.float64, device=self.device)
        self.lengths = torch.zeros(worlds.count, dtype=torch.int64, device=self.device)
        if len(worlds.groups) == 1:
            ids, environment = worlds.groups[0]
            if not np.array_equal(ids, np.arange(worlds.count)):
                raise ValueError("Resident rollout requires a contiguous world batch")
            environment.register_cuda_observations()
            self.actions = environment.register_cuda_actions()
            self.buffers = (environment.register_cuda_resident(bridge_descriptor, bridge_events=bridge_events)
                if bridge_descriptor is not None and bridge_events
                else environment.register_cuda_resident(bridge_descriptor) if bridge_descriptor is not None
                else environment.register_cuda_resident(behavior_events=True) if behavior_events
                else environment.register_cuda_resident())
        else:
            environment = ResidentGroupedBatches(worlds, bridge_descriptor, behavior_events, bridge_events)
            self.actions, self.buffers = environment.actions, environment.buffers
        self.environment = environment
        self.observations = environment.observe_cuda_async()
        self.pool.reset(torch.ones(worlds.count, dtype=torch.bool, device=self.device))
        self.episode_start = torch.ones(worlds.count, dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def collect(self, model, steps, fixed, learner=None, profile=False, *, trainer=None, agent=None):
        learner = LEARNER_DEFAULTS if learner is None else learner
        worlds, pool = self.worlds, self.pool
        requirements = None
        if trainer is not None:
            from simulator.training.agent_api import Agent, CollectionRequirements
            if not isinstance(agent, Agent):
                raise ValueError("Resident trainer collection requires an agent")
            requirements = getattr(trainer, "resident_requirements",
                                   getattr(trainer, "requirements", CollectionRequirements()))
            reason = resident_requirements_unsupported(requirements, worlds, agent.observation_spec)
            if reason is not None:
                raise ValueError(reason)
        timer = CollectionTimer(self.device, profile)
        timer.count("worlds", worlds.count)
        timer.count("steps", steps)
        worlds.episode_metrics.begin_rollout()
        shape = (steps, worlds.count)
        fields = (("log_probs", "values", "next_values") if trainer is None else ()) + (
            "rewards", "terminated", "truncated")
        rollout = {name: torch.empty(shape, dtype=torch.bool if name in ("terminated", "truncated")
                                    else torch.float32, device=self.device) for name in fields}
        if isinstance(self.observations, dict):
            rollout["observations"] = {
                name: value.new_empty((*shape, *value.shape[2:])) for name, value in self.observations.items()}
        else:
            rollout["observations"] = torch.empty((*shape, worlds.observation_dim), device=self.device)
        rollout["actions"] = torch.empty((*shape, worlds.action_count), dtype=torch.long, device=self.device)
        rollout["fixed_actions"] = fixed.copy()
        if trainer is not None:
            from simulator.training.agent_api import ObservationSpec
            next_names = ({item.name for item in agent.observation_spec.fields} if requirements.version == 1
                          else requirements.next_observation_fields)
            next_fields = tuple(item for item in agent.observation_spec.fields if item.name in next_names)
            next_spec = ObservationSpec(next_fields, version=agent.observation_spec.version) if next_fields else None
            next_observations = ({name: value.new_empty((*shape, *value.shape[2:]))
                                  for name, value in self.observations.items() if name in next_names}
                                 if isinstance(self.observations, dict) else
                                 {"scalar": self.observations.new_empty((*shape, worlds.observation_dim))}
                                 if "scalar" in next_names else {})
            episode_starts = torch.empty(shape, dtype=torch.bool, device=self.device)
            actor_ids = torch.empty(shape, dtype=torch.int64, device=self.device)
            seat_ids = torch.empty(shape, dtype=torch.int64, device=self.device)
            trajectory_extras, trajectory_events = {}, {}
        event_returns = torch.empty(shape, dtype=torch.float64, device=self.device)
        event_lengths = torch.empty(shape, dtype=torch.int64, device=self.device)
        event_losses = torch.empty((*shape, 2), dtype=torch.uint8, device=self.device)
        event_opponents = torch.empty(shape, dtype=torch.long, device=self.device)
        event_slots = torch.empty(shape, dtype=torch.long, device=self.device)
        reward_totals = torch.zeros(len(REWARD_NAMES), dtype=torch.float64, device=self.device)
        bridge = isinstance(self.observations, dict)
        if bridge:
            bridge_goals = torch.zeros(2, dtype=torch.int64, device=self.device)
            bridge_task_totals = torch.zeros(4, dtype=torch.float64, device=self.device)
            bridge_outcomes = dict.fromkeys(("win", "loss", "draw"), 0)
        valid = torch.ones((), dtype=torch.bool, device=self.device)
        for step in range(steps):
            with timer.phase("learner_opponent_inference", cuda=True):
                result = (pool.act(model, self.observations, worlds.action_names, fixed) if trainer is None else
                          pool.act(model, self.observations, worlds.action_names, fixed, trainer=trainer, agent=agent))
                current, actions, log_probs, values, combined, finite = result[:6]
                if trainer is not None:
                    action_batch = result[6]
                valid &= finite.all() & torch.isfinite(log_probs).all()
                if isinstance(current, dict):
                    for name, value in current.items():
                        rollout["observations"][name][step].copy_(value)
                else:
                    rollout["observations"][step].copy_(current)
                rollout["actions"][step].copy_(actions)
                if trainer is None:
                    rollout["log_probs"][step].copy_(log_probs)
                    rollout["values"][step].copy_(values)
                else:
                    if step and set(action_batch.extras) != acting_extra_names:
                        raise ValueError("Resident actor extras differ across trajectory steps")
                    acting_extra_names = set(action_batch.extras)
                    if not requirements.extras <= acting_extra_names:
                        raise ValueError("Resident actor did not provide its requested extras")
                    for name, value in action_batch.extras.items():
                        if name not in trajectory_extras:
                            trajectory_extras[name] = value.new_empty((steps, *value.shape))
                        if (trajectory_extras[name].shape[1:] != value.shape
                                or trajectory_extras[name].dtype != value.dtype):
                            raise ValueError(f"Resident actor extra {name!r} changed shape or dtype")
                        trajectory_extras[name][step].copy_(value)
                    episode_starts[step].copy_(self.episode_start)
                    actor_ids[step].copy_(pool.indices * 2 + pool.learner_slots)
                    seat_ids[step].copy_(pool.learner_slots)
                self.actions.copy_(combined)
            with timer.phase("environment_step", cuda=True):
                final, outputs = self.environment.step_cuda_resident_async()
                slots = pool.learner_slots
                rewards = outputs["rewards"][pool.indices, slots]
                terminated = outputs["terminated"].bool()
                truncated = outputs["truncated"].bool()
                done = terminated | truncated
                if isinstance(final, dict):
                    safe_final, final_valid = _resident_bridge_observations(model, final, worlds.count, self.device)
                    valid &= final_valid.all()
                    next_inputs = {name: value[pool.indices, slots] for name, value in safe_final.items()}
                else:
                    valid &= torch.isfinite(final).all()
                    next_inputs = final[pool.indices, slots]
                if trainer is None:
                    _, next_values = model(next_inputs)
                    next_finite = torch.isfinite(next_values)
                    valid &= next_finite.all()
                    rollout["next_values"][step].copy_(torch.where(next_finite, next_values, 0))
                else:
                    from simulator.training.agent_api import ObservationBatch
                    next_input_fields = next_inputs if isinstance(next_inputs, dict) else {"scalar": next_inputs}
                    for name, storage in next_observations.items():
                        storage[step].copy_(next_input_fields[name])
                    if requirements.post_step_extras:
                        next_batch = ObservationBatch(agent.observation_spec, next_input_fields)
                        post_step = trainer.post_step(next_batch, actions=action_batch, fixed=fixed)
                        if not isinstance(post_step, Mapping) or set(post_step) != requirements.post_step_extras:
                            raise ValueError("Resident trainer post-step extras differ from its requirements")
                        for name, value in post_step.items():
                            if name in acting_extra_names or not isinstance(value, torch.Tensor):
                                raise ValueError(f"Invalid resident post-step extra {name!r}")
                            if value.device != self.device or value.shape[:1] != (worlds.count,):
                                raise ValueError(f"Resident post-step extra {name!r} has incompatible shape or device")
                            if name not in trajectory_extras:
                                trajectory_extras[name] = value.new_empty((steps, *value.shape))
                            if (trajectory_extras[name].shape[1:] != value.shape
                                    or trajectory_extras[name].dtype != value.dtype):
                                raise ValueError(f"Resident post-step extra {name!r} changed shape or dtype")
                            trajectory_extras[name][step].copy_(value)
                    for name in requirements.events:
                        if name.startswith("bridge_"):
                            from simulator.training.agent_runtime import BRIDGE_SEAT_EVENTS
                            if name == "bridge_round_reset":
                                event = outputs["bridge_events"][pool.indices, slots, 4].bool()
                            else:
                                field, opponent = BRIDGE_SEAT_EVENTS[name]
                                seat = 1 - slots if opponent else slots
                                if field == "scored":
                                    event = outputs["bridge_scored"][pool.indices, seat].bool()
                                else:
                                    column = {"died": 0, "respawn": 1, "placed": 2, "broke": 3}[field]
                                    event = outputs["bridge_events"][pool.indices, seat, column].bool()
                        else:
                            column = {"duel_wind_self_launch": 0, "duel_mace_smash": 1,
                                      "duel_on_ground": 2}[name]
                            event = outputs["behavior_events"][pool.indices, slots, column]
                            if name != "duel_wind_self_launch":
                                event = event != 0
                        if name not in trajectory_events:
                            trajectory_events[name] = event.new_empty((steps, *event.shape))
                        trajectory_events[name][step].copy_(event)
                valid &= torch.isfinite(rewards).all() & torch.isfinite(outputs["contributions"]).all()
                rollout["rewards"][step].copy_(rewards)
                rollout["terminated"][step].copy_(terminated)
                rollout["truncated"][step].copy_(truncated)
                reward_totals += outputs["contributions"][pool.indices, slots].sum(dim=0)
                if bridge:
                    scored = outputs.get("bridge_scored")
                    task_terms = outputs.get("bridge_reward_terms")
                    if (not isinstance(scored, torch.Tensor) or scored.shape != (worlds.count, 2)
                            or scored.dtype != torch.uint8 or scored.device != self.device):
                        raise ValueError("Invalid resident Bridge scored buffer")
                    if (not isinstance(task_terms, torch.Tensor) or task_terms.shape != (worlds.count, 2, 4)
                            or task_terms.dtype != torch.float64 or task_terms.device != self.device):
                        raise ValueError("Invalid resident Bridge reward terms buffer")
                    valid &= (scored <= 1).all() & torch.isfinite(task_terms).all()
                    valid &= ((outputs["losses"] <= 1).all() & (outputs["losses"].sum(dim=1) <= 1).all()
                              & ((outputs["losses"] == 0) | terminated.unsqueeze(1)).all())
                    bridge_goals += torch.stack((scored[pool.indices, slots].sum(),
                                                 scored[pool.indices, 1 - slots].sum()))
                    bridge_task_totals += task_terms[pool.indices, slots].sum(dim=0)
            with timer.phase("episode_bookkeeping", cuda=True):
                self.returns += rewards.to(torch.float64)
                self.lengths += 1
                event_returns[step].copy_(self.returns)
                event_lengths[step].copy_(self.lengths)
                event_losses[step].copy_(outputs["losses"])
                event_opponents[step].copy_(pool.assignments)
                event_slots[step].copy_(slots)
                self.returns = torch.where(done, 0, self.returns)
                self.lengths = torch.where(done, 0, self.lengths)
                outputs["reset_mask"].copy_(done)
                self.observations = self.environment.reset_cuda_resident_async()
                pool.reset(done)
                self.episode_start = done
        if trainer is None:
            with timer.phase("gae", cuda=True):
                rollout["advantages"], rollout["returns"] = compute_gae(
                    rollout["rewards"], rollout["values"], rollout["next_values"], rollout["terminated"],
                    rollout["truncated"], learner["gamma"], learner["gae_lambda"])
                valid &= torch.isfinite(rollout["advantages"]).all() & torch.isfinite(rollout["returns"]).all()
        self.environment.wait_cuda_actions()
        if not valid.item():
            raise ValueError("Resident rollout encountered invalid observations, rewards or nonfinite policy outputs")
        if trainer is not None:
            from simulator.training.agent_api import ActionBatch, ObservationBatch, TrajectoryBatch
            observations = rollout["observations"] if isinstance(rollout["observations"], dict) else {
                "scalar": rollout["observations"]}
            trajectory = TrajectoryBatch(
                observations=ObservationBatch(agent.observation_spec, observations, batch_ndim=2,
                                              ownership="owned", lifetime="trajectory"),
                next_observations=(ObservationBatch(next_spec, next_observations, batch_ndim=2,
                                                   ownership="owned", lifetime="trajectory")
                                   if next_spec is not None else None),
                actions=ActionBatch(agent.action_spec, rollout["actions"], batch_ndim=2),
                rewards=rollout["rewards"], terminated=rollout["terminated"], truncated=rollout["truncated"],
                episode_start=episode_starts, actor_ids=actor_ids, seat_ids=seat_ids,
                events=trajectory_events, extras=trajectory_extras, version=requirements.version)
            requirements.validate(trajectory)
            rollout["trajectory"] = trajectory
        terminated = rollout["terminated"].cpu().numpy()
        truncated = rollout["truncated"].cpu().numpy()
        returns, lengths = event_returns.cpu().numpy(), event_lengths.cpu().numpy()
        losses, opponents, slots = event_losses.cpu().numpy(), event_opponents.cpu().numpy(), event_slots.cpu().numpy()
        for step, world in zip(*np.nonzero(terminated | truncated), strict=True):
            loss = losses[step, world]
            slot = slots[step, world]
            outcome = ("timeout" if truncated[step, world] else "draw" if loss[0] == loss[1]
                       else "loss" if loss[slot] else "win")
            episode = {"return": float(returns[step, world]), "length": int(lengths[step, world]),
                       "outcome": outcome, "opponent": pool.names[int(opponents[step, world])]}
            if bridge and outcome != "timeout":
                bridge_outcomes[outcome] += 1
            metrics = worlds.episode_metrics
            metrics.history.append(episode)
            metrics.accumulate(metrics.rollout_totals, episode)
            metrics.accumulate(metrics.opponent_totals.setdefault(episode["opponent"], {}), episode)
        rollout["reward_types"] = dict(zip(REWARD_NAMES, reward_totals.cpu().tolist()))
        if bridge:
            goals_for, goals_against = bridge_goals.cpu().tolist()
            rollout["bridge_events"] = {
                "bridge_goals_for": goals_for, "bridge_goals_against": goals_against,
                "bridge_wins": bridge_outcomes["win"], "bridge_losses": bridge_outcomes["loss"],
                "bridge_draws": bridge_outcomes["draw"],
                **dict(zip(("bridge_reward_score", "bridge_reward_opponent_score",
                            "bridge_reward_toward", "bridge_reward_away"), bridge_task_totals.cpu().tolist()))}
        rollout["episode_metrics"] = {**worlds.episode_metrics.snapshot(),
                                      "training_rollout": worlds.episode_metrics.rollout_snapshot()}
        pool.pool.assignments[:] = pool.assignments.cpu().numpy()
        pool.pool.learner_slots[:] = pool.learner_slots.cpu().numpy()
        pool.sync_snapshots()
        if timer.enabled:
            timer.count("reset_calls", np.any(terminated | truncated, axis=1).sum())
            timer.count("reset_worlds", (terminated | truncated).sum())
            rollout["collection_profile"] = timer.finish()
        return rollout, self.observations, int(terminated.sum()), int(truncated.sum())


@torch.no_grad()
def collect(model, worlds, pool, observations, steps, device, fixed, profile=False, learner=None,
            structured_bridge=False):
    if type(structured_bridge) is not bool:
        raise ValueError("Structured Bridge collection opt-in must be boolean")
    if structured_bridge:
        if (bridge_model_descriptor(model) is None or worlds.bridge_scenario is None
                or not worlds.bridge_scenario["arenas"] or worlds.contract["ticks_per_action"] != 1):
            raise ValueError("Structured Bridge collection requires a compatible fixed Bridge model and stage")
        _validate_structured_bridge_model(model, worlds.contract)
        if any(type(controller) not in (StationaryTargetController, BridgeFixedLaneController,
                                        SelfPlayController, FrozenSelfPlayController, CheckpointController)
               for controller in pool.controllers.values()):
            raise ValueError("Structured Bridge collection supports scripted, checkpoint and self-play opponents only")
        if (pool.count != worlds.count or any(controller.contract_hash != fingerprint(worlds.contract)
                                              for controller in pool.controllers.values())):
            raise ValueError("Structured Bridge opponent pool differs from the world contract")
        if any(isinstance(controller, (SelfPlayController, CheckpointController)) and
               (controller.describe.get("input_bridge_observation",
                                        controller.describe.get("bridge_observation")) != model.descriptor
                or bridge_model_descriptor(controller.model) is None
                or controller.model.descriptor != controller.describe.get("bridge_observation")
                or type(controller) is SelfPlayController and controller.model is not model)
               for controller in pool.controllers.values()):
            raise ValueError("Structured Bridge opponent model descriptor differs from the learner")
        if not np.array_equal(observations, worlds.observe()):
            raise ValueError("Structured Bridge collection requires current scalar observations")
    elif bridge_model_descriptor(model) is not None:
        raise ValueError("Structured Bridge collection requires explicit opt-in")
    timer = CollectionTimer(device, profile)
    timer.count("worlds", worlds.count)
    timer.count("steps", steps)
    with worlds.profile_collection(timer):
        result = _collect(model, worlds, pool, observations, steps, device, fixed, timer,
                          LEARNER_DEFAULTS if learner is None else learner, structured_bridge)
    if timer.enabled:
        result[0]["collection_profile"] = timer.finish()
    return result


def _collect(model, worlds, pool, observations, steps, device, fixed, timer, learner, structured_bridge=False):
    trace = os.environ.get("MCSIM_TRACE_PROGRESS") == "1"
    with timer.phase("setup"):
        worlds.episode_metrics.begin_rollout()
        shape = (steps, worlds.count)
        rollout = {name: torch.empty(shape, dtype=torch.bool if name in ("terminated", "truncated")
                                    else torch.float32, device=device)
                   for name in ("log_probs", "values", "next_values", "rewards", "terminated", "truncated")}
        if structured_bridge:
            voxel_shape = tuple(model.descriptor["voxel_shape"])
            rollout["observations"] = {
                "scalar": torch.empty((*shape, worlds.observation_dim), device=device),
                "match": torch.empty((*shape, model.match_dim), device=device),
                "voxels": torch.empty((*shape, *voxel_shape), dtype=torch.uint8, device=device)}
            bridge_inputs = worlds.bridge_observations(observations, model.descriptor)
        else:
            rollout["observations"] = torch.empty((*shape, worlds.observation_dim), device=device)
        rollout["actions"] = torch.empty((*shape, worlds.action_count), dtype=torch.long, device=device)
        rollout["fixed_actions"] = fixed.copy()
        reward_types = worlds.step_reward_totals(pool.learner_slots)
        if reward_types is not None:
            reward_types = dict.fromkeys(reward_types, 0.0)
        bridge_events = (dict.fromkeys(("bridge_goals_for", "bridge_goals_against", "bridge_wins",
                                       "bridge_losses", "bridge_draws"), 0)
                         if worlds.bridge_scenario is not None else None)
        bridge_rewards = worlds.bridge_reward_totals(pool.learner_slots) if bridge_events is not None else None
        if bridge_rewards is not None:
            bridge_rewards = dict.fromkeys(bridge_rewards, 0.0)
        endings = timeouts = 0
        ids = np.arange(worlds.count)
    for step in range(steps):
        if trace:
            print(f"TRACE rollout step={step + 1}/{steps} phase=begin", flush=True)
        slots = pool.learner_slots.copy()
        with timer.phase("observation_transfer", cuda=True):
            current = ({name: torch.as_tensor(value[ids, slots], device=device)
                        for name, value in bridge_inputs.items()} if structured_bridge
                       else torch.as_tensor(observations[ids, slots], device=device))
        with timer.phase("learner_inference", cuda=True):
            actions, log_probs, values, _ = policy_actions(model, current, worlds.action_names, fixed)
        with timer.phase("action_transfer", cuda=True):
            learner_actions = actions.cpu().numpy()
        with timer.phase("opponent_actions", cuda=True):
            combined_actions = (pool.act(observations, learner_actions, bridge_inputs) if structured_bridge
                                else pool.act(observations, learner_actions))
        with timer.phase("environment_step"):
            if trace:
                print(f"TRACE rollout step={step + 1}/{steps} phase=environment_step_begin", flush=True)
            final, rewards, terminated, truncated = worlds.step(combined_actions)
            if trace:
                print(f"TRACE rollout step={step + 1}/{steps} phase=environment_step_done", flush=True)
        with timer.phase("reward_breakdown"):
            if reward_types is not None:
                contributions = worlds.step_reward_totals(slots)
                if contributions is None:
                    raise RuntimeError("Native reward breakdown support changed during rollout")
                for name, amount in contributions.items():
                    reward_types[name] += amount
        with timer.phase("next_value", cuda=True):
            bridge_states = worlds.bridge_states() if bridge_events is not None else None
            if structured_bridge:
                final_inputs = worlds.bridge_observations(final, model.descriptor, bridge_states)
                next_observation = {name: torch.as_tensor(value[ids, slots], device=device)
                                    for name, value in final_inputs.items()}
            else:
                next_observation = torch.as_tensor(final[ids, slots], device=device)
            _, next_values = model(next_observation)
        with timer.phase("rollout_storage", cuda=True):
            if structured_bridge:
                for name, value in current.items():
                    rollout["observations"][name][step] = value
            else:
                rollout["observations"][step] = current
            rollout["actions"][step] = actions
            for name, value in (("log_probs", log_probs), ("values", values), ("next_values", next_values),
                                ("rewards", rewards[ids, slots]), ("terminated", terminated), ("truncated", truncated)):
                rollout[name][step] = torch.as_tensor(value, device=device)
        with timer.phase("episode_bookkeeping"):
            if bridge_events is not None:
                goals_for, goals_against = worlds.bridge_goal_counts(slots, bridge_states)
                bridge_events["bridge_goals_for"] += goals_for
                bridge_events["bridge_goals_against"] += goals_against
                if bridge_rewards is not None:
                    for name, value in worlds.bridge_reward_totals(slots).items():
                        bridge_rewards[name] += value
            done = terminated | truncated
            endings += int(terminated.sum())
            timeouts += int(truncated.sum())
            selected = np.flatnonzero(done)
            outcomes = worlds.outcomes(done, terminated, slots, bridge_states) if len(selected) else []
            if bridge_events is not None:
                for outcome in ("win", "loss", "draw"):
                    key = {"win": "bridge_wins", "loss": "bridge_losses", "draw": "bridge_draws"}[outcome]
                    bridge_events[key] += outcomes.count(outcome)
            opponents = [pool.names[int(pool.assignments[world])] for world in selected]
            worlds.episode_metrics.step(rewards[ids, slots], done, outcomes, opponents)
        if done.any():
            if trace:
                print(f"TRACE rollout step={step + 1}/{steps} phase=reset_begin", flush=True)
            if timer.enabled:
                timer.count("reset_calls")
                timer.count("reset_worlds", done.sum())
            with timer.phase("environment_reset"):
                observations = worlds.reset(done, timer=timer)
                if structured_bridge:
                    bridge_inputs = worlds.bridge_observations(observations, model.descriptor)
            with timer.phase("opponent_reset"):
                pool.reset(done)
            if trace:
                print(f"TRACE rollout step={step + 1}/{steps} phase=reset_done", flush=True)
        else:
            observations = final
            if structured_bridge:
                bridge_inputs = final_inputs
    if trace:
        print("TRACE rollout phase=gae_begin", flush=True)
    with timer.phase("gae", cuda=True):
        rollout["advantages"], rollout["returns"] = compute_gae(
            rollout["rewards"], rollout["values"], rollout["next_values"], rollout["terminated"],
            rollout["truncated"], learner["gamma"], learner["gae_lambda"])
    if reward_types is not None:
        rollout["reward_types"] = reward_types
    if bridge_events is not None:
        if bridge_rewards is not None:
            bridge_events.update(bridge_rewards)
        rollout["bridge_events"] = bridge_events
    rollout["episode_metrics"] = {**worlds.episode_metrics.snapshot(),
                                  "training_rollout": worlds.episode_metrics.rollout_snapshot()}
    if trace:
        print("TRACE rollout phase=done", flush=True)
    return rollout, observations, endings, timeouts


class ResidentBridgeEvaluation:
    def __init__(self, count, episodes, device, learner_seat=None):
        if learner_seat not in (None, 0, 1):
            raise ValueError("Learner seat must be None, 0, or 1")
        self.learner_seat = learner_seat
        self.episodes = episodes
        self.indices = torch.arange(count, device=device)
        self.tickets = self.indices.clone()
        self.next_ticket = torch.tensor(count, device=device)
        self.finished = torch.zeros((), dtype=torch.long, device=device)
        self.returns = torch.zeros(count, dtype=torch.float64, device=device)
        self.scores = torch.zeros((count, 2), dtype=torch.long, device=device)
        self.reward_total = torch.zeros((), dtype=torch.float64, device=device)
        self.totals = torch.zeros((2, 7), dtype=torch.long, device=device)

    def learner_slots(self):
        if self.learner_seat is not None:
            return torch.full_like(self.tickets, self.learner_seat)
        return self.tickets.clamp_min(0) % 2

    def step(self, outputs, slots):
        terminated = outputs["terminated"].bool()
        truncated = outputs["truncated"].bool()
        done = terminated | truncated
        active = self.tickets >= 0
        completed = active & done
        rewards = outputs["rewards"][self.indices, slots].to(torch.float64)
        self.returns += torch.where(active, rewards, 0)
        self.scores += torch.where(active.unsqueeze(1), outputs["bridge_scored"].long(), 0)
        losses = outputs["losses"].bool()
        learner_lost = losses[self.indices, slots]
        opponent_lost = losses[self.indices, 1 - slots]
        wins = terminated & ~learner_lost & opponent_lost
        lost = terminated & learner_lost & ~opponent_lost
        draws = terminated & ~learner_lost & ~opponent_lost
        for seat in range(2):
            selected = completed & (slots == seat)
            self.totals[seat] += torch.stack((selected.sum(), (selected & wins).sum(),
                (selected & lost).sum(), (selected & draws).sum(), (selected & truncated).sum(),
                torch.where(selected, self.scores[:, seat], 0).sum(),
                torch.where(selected, self.scores[:, 1 - seat], 0).sum()))
        self.reward_total += torch.where(completed, self.returns, 0).sum()
        self.finished += completed.sum()
        self.returns = torch.where(done, 0, self.returns)
        self.scores = torch.where(done.unsqueeze(1), 0, self.scores)
        tickets = self.next_ticket + completed.long().cumsum(dim=0) - 1
        self.tickets = torch.where(completed, torch.where(tickets < self.episodes, tickets, -1), self.tickets)
        self.next_ticket = (self.next_ticket + completed.sum()).clamp_max(self.episodes)
        return done

    def result(self, seed):
        names = ("episodes", "wins", "losses", "draws", "truncations", "goals_for", "goals_against")
        seats = [dict(zip(names, row)) for row in self.totals.cpu().tolist()]
        totals = {name: sum(seat[name] for seat in seats) for name in names}
        finished = totals["episodes"]
        result = {**totals, "worlds": len(self.indices), "seed": seed, "seats": seats,
                  "reward_mean": self.reward_total.item() / finished}
        for name, rate in (("wins", "win_rate"), ("losses", "loss_rate"),
                           ("draws", "draw_rate"), ("truncations", "truncation_rate")):
            result[rate] = totals[name] / finished
        for name in ("goals_for", "goals_against"):
            result[name + "_mean"] = totals[name] / finished
        result["min_seat_win_rate"] = min(seat["wins"] / seat["episodes"] if seat["episodes"] else 0.0
                                          for seat in seats)
        return result


class BehaviorEvaluation:
    def __init__(self, count):
        self.launched = np.zeros(count, dtype=bool)
        self.smashed = np.zeros(count, dtype=bool)
        self.launch_smash = np.zeros(count, dtype=bool)
        self.remaining = np.zeros(count, dtype=np.int32)
        self.airborne = np.zeros(count, dtype=bool)

    def step(self, events, slots):
        selected = events[np.arange(len(slots)), slots]
        launch = selected[:, 0] >= 0.2
        smash = selected[:, 1] > 0
        grounded = selected[:, 2] > 0
        self.smashed |= smash
        self.launch_smash |= smash & (self.remaining > 0) & self.airborne
        self.remaining = np.maximum(0, self.remaining - 1)
        self.airborne |= (self.remaining > 0) & ~grounded
        landed = grounded & self.airborne
        self.remaining[landed] = 0
        self.airborne[landed] = False
        self.launched |= launch
        self.remaining[launch] = 80
        self.airborne[launch] = ~grounded[launch]

    def reset(self, mask):
        for value in (self.launched, self.smashed, self.launch_smash, self.remaining, self.airborne):
            value[mask] = 0


class ResidentBehaviorEvaluation:
    def __init__(self, count, device):
        self.indices = torch.arange(count, device=device)
        self.launched = torch.zeros(count, dtype=torch.bool, device=device)
        self.smashed = torch.zeros(count, dtype=torch.bool, device=device)
        self.launch_smash = torch.zeros(count, dtype=torch.bool, device=device)
        self.remaining = torch.zeros(count, dtype=torch.int32, device=device)
        self.airborne = torch.zeros(count, dtype=torch.bool, device=device)

    def step(self, events, slots):
        selected = events[self.indices, slots]
        launch = selected[:, 0] >= 0.2
        smash = selected[:, 1] > 0
        grounded = selected[:, 2] > 0
        self.smashed |= smash
        self.launch_smash |= smash & (self.remaining > 0) & self.airborne
        self.remaining = (self.remaining - 1).clamp_min(0)
        self.airborne |= (self.remaining > 0) & ~grounded
        landed = grounded & self.airborne
        self.remaining = torch.where(landed, 0, self.remaining)
        self.airborne &= ~landed
        self.launched |= launch
        self.remaining = torch.where(launch, 80, self.remaining)
        self.airborne = torch.where(launch, ~grounded, self.airborne)

    def reset(self, mask):
        self.launched &= ~mask
        self.smashed &= ~mask
        self.launch_smash &= ~mask
        self.remaining = torch.where(mask, 0, self.remaining)
        self.airborne &= ~mask


def _bridge_snapshot_sha256(controller, update):
    model, fixed = controller.snapshots[update]
    digest = hashlib.sha256(json.dumps({"contract_hash": controller.contract_hash,
        "bridge_observation": controller.describe.get("bridge_observation"), "fixed_actions": fixed},
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    for name, value in sorted(model.state_dict().items()):
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":")).encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _copy_bridge_snapshot(pool, source, name, update=None):
    target = pool.controllers[name]
    original = None if source is None else source.controllers.get(name)
    if (not isinstance(original, FrozenSelfPlayController)
            or original.contract_hash != target.contract_hash
            or original.deterministic != target.deterministic
            or original.every_updates != target.every_updates):
        raise ValueError(f"Bridge frozen self-play opponent {name!r} requires a compatible source snapshot")
    selected = original.latest_update if update is None else update
    if type(selected) is not int or selected not in original.snapshots:
        raise ValueError(f"Bridge frozen self-play opponent {name!r} snapshot is unavailable")
    snapshot = original.snapshots[selected][0]
    if (original.describe.get("bridge_observation") != target.describe.get("bridge_observation")
            or getattr(snapshot, "descriptor", None) != target.describe.get("bridge_observation")):
        raise ValueError(f"Bridge frozen self-play opponent {name!r} requires a compatible source snapshot")
    if bridge_model_descriptor(target.model) is not None:
        if bridge_model_descriptor(snapshot) is None:
            raise ValueError(f"Bridge frozen self-play opponent {name!r} requires a compatible source snapshot")
        try:
            _validate_structured_bridge_model(snapshot, target.contract)
        except (AttributeError, ValueError) as error:
            raise ValueError(f"Bridge frozen self-play opponent {name!r} requires a compatible source snapshot") from error
    target.copy_snapshot(original, selected)


def _bridge_evaluation_opponents(pool, suite):
    result = []
    for entry in suite["opponents"]:
        controller = pool.controllers[entry["id"]]
        details = controller.provenance
        if isinstance(controller, FrozenSelfPlayController):
            details["snapshot_update"] = controller.latest_update
            details["fixed_actions"] = controller.snapshots[controller.latest_update][1].copy()
            details["snapshot_sha256"] = _bridge_snapshot_sha256(controller, controller.latest_update)
        elif isinstance(controller, SelfPlayController):
            details["fixed_actions"] = controller._fixed.copy()
        result.append({"id": entry["id"], "weight": entry["weight"], "controller": details})
    return result


def _resident_bridge_evaluation_loop(model, collector, episodes, fixed, seed, poll_steps=32, learner_seat=None):
    worlds, pool, environment = collector.worlds, collector.pool, collector.environment
    evaluation = ResidentBridgeEvaluation(worlds.count, episodes, collector.device, learner_seat=learner_seat)
    pool.learner_slots.copy_(evaluation.learner_slots())
    valid = torch.ones((), dtype=torch.bool, device=collector.device)
    while True:
        for _ in range(poll_steps):
            slots = pool.learner_slots
            _, _, log_probs, _, actions, finite = pool.act(model, collector.observations, worlds.action_names, fixed)
            valid &= finite.all() & torch.isfinite(log_probs).all()
            collector.actions.copy_(actions)
            _, outputs = environment.step_cuda_resident_async()
            terminated, truncated, losses = outputs["terminated"], outputs["truncated"], outputs["losses"]
            scored = outputs["bridge_scored"]
            valid &= (torch.isfinite(outputs["rewards"]).all() & (terminated <= 1).all()
                      & (truncated <= 1).all() & ((terminated == 0) | (truncated == 0)).all()
                      & (losses <= 1).all() & (losses.sum(dim=1) <= 1).all()
                      & ((losses == 0) | terminated.bool().unsqueeze(1)).all() & (scored <= 1).all())
            done = evaluation.step(outputs, slots)
            outputs["reset_mask"].copy_(done)
            collector.observations = environment.reset_cuda_resident_async()
            pool.reset(done)
            pool.learner_slots.copy_(evaluation.learner_slots())
        environment.wait_cuda_actions()
        if not valid.item():
            raise ValueError("Resident Bridge evaluation encountered invalid observations, rewards or outcomes")
        if evaluation.finished.item() == episodes:
            break
    return evaluation.result(seed)


@torch.no_grad()
def _evaluate_bridge_resident(model, plan, suite, options, opponent_pool):
    scenario = suite["scenario"]
    _validate_structured_bridge_consumer(model, plan, scenario)
    _validate_bridge_opponents(plan["policy"], scenario, plan["opponents"])
    count = min(suite.get("worlds", 16), suite["episodes"])
    fixed = fixed_indices(plan["policy"], suite["controls"])
    worlds = SampledWorlds(scenario, plan["policy"], count, options.device,
                           options.library, options.max_ticks, suite["seed"])
    was_training = model.training
    model.eval()
    try:
        learner_seat = plan.get("learner_seat")
        pool = OpponentPool(plan["opponents"], plan["policy"], count, options.device, suite["seed"],
                            learner=model, learner_seat=learner_seat)
        pool.configure(suite["opponents"], suite["controls"])
        for entry in suite["opponents"]:
            if isinstance(pool.controllers[entry["id"]], FrozenSelfPlayController):
                _copy_bridge_snapshot(pool, opponent_pool, entry["id"])
        collector = ResidentCollector(worlds, pool, suite["seed"], bridge_descriptor=model.descriptor)
        result = _resident_bridge_evaluation_loop(model, collector, suite["episodes"], fixed, suite["seed"],
                                                  learner_seat=learner_seat)
        result["opponents"] = _bridge_evaluation_opponents(pool, suite)
        return result
    finally:
        model.train(was_training)
        worlds.close()


def _evaluate_bridge(model, plan, suite, options, device, opponent_pool):
    scenario = suite["scenario"]
    structured = bridge_model_descriptor(model) is not None
    if structured:
        _validate_structured_bridge_consumer(model, plan, scenario)
    if not scenario.get("arenas") or plan["policy"].get("ticks_per_action") != 1:
        raise ValueError("Bridge evaluation requires arenas and ticks_per_action 1")
    _validate_bridge_opponents(plan["policy"], scenario, plan["opponents"])
    count = min(suite.get("worlds", 16), suite["episodes"])
    fixed = fixed_indices(plan["policy"], suite["controls"])
    worlds = SampledWorlds(suite["scenario"], plan["policy"], count, options.device,
                           options.library, options.max_ticks, suite["seed"])
    was_training = model.training
    model.eval()
    try:
        learner_seat = plan.get("learner_seat")
        pool = OpponentPool(plan["opponents"], plan["policy"], count, options.device, suite["seed"],
                            learner=model, learner_seat=learner_seat)
        pool.configure(suite["opponents"], suite["controls"])
        for entry in suite["opponents"]:
            if isinstance(pool.controllers[entry["id"]], FrozenSelfPlayController):
                _copy_bridge_snapshot(pool, opponent_pool, entry["id"])
        pool.reset(np.ones(count, dtype=bool))
        tickets = np.arange(count, dtype=np.int64)
        pool.learner_slots[:] = learner_seat if learner_seat is not None else tickets % 2
        next_ticket = count
        generator = torch.Generator(device=device).manual_seed(suite["seed"])
        if isinstance(model, AgentModelAdapter):
            from simulator.training.agent_runtime import ActorStreams
            agent_streams = ActorStreams(count * 2, device, suite["seed"])
        observations = worlds.observe()
        rewards_sum = np.zeros(count, dtype=np.float64)
        totals = {name: 0 for name in ("wins", "losses", "draws", "truncations", "goals_for", "goals_against")}
        seats = [{"episodes": 0, "wins": 0, "losses": 0, "draws": 0, "truncations": 0,
                  "goals_for": 0, "goals_against": 0} for _ in range(2)]
        reward_total = 0.0
        finished = 0
        ids = np.arange(count)
        while finished < suite["episodes"]:
            slots = pool.learner_slots.copy()
            if structured:
                inputs = worlds.bridge_observations(observations, model.descriptor)
                current = {name: torch.as_tensor(value[ids, slots], device=device)
                           for name, value in inputs.items()}
            else:
                current = torch.as_tensor(observations[ids, slots], device=device)
            if isinstance(model, AgentModelAdapter):
                from simulator.training.agent_runtime import act_rows
                actions = act_rows(model.agent, model.observations(current), ids * 2 + slots, agent_streams,
                                   fixed, action_spec=model.agent.action_spec, deterministic=False).indices
            else:
                actions, _, _, valid = resident_policy_actions(model, current, worlds.action_names, fixed, generator)
                if not bool(valid.all()):
                    raise ValueError("Nonfinite Bridge evaluation policy outputs")
            learner_actions = actions.cpu().numpy()
            combined = (pool.act(observations, learner_actions, inputs) if structured
                        else pool.act(observations, learner_actions))
            observations, rewards, terminated, truncated = worlds.step(combined)
            rewards_sum += rewards[ids, slots]
            done = terminated | truncated
            if done.any():
                states = worlds.bridge_states()
                for world in np.flatnonzero(done):
                    if tickets[world] < 0:
                        continue
                    slot = int(slots[world])
                    state = states[world]
                    if terminated[world]:
                        outcome = state["outcome"]
                        if outcome == "draw":
                            key = "draws"
                        elif outcome in ("team0", "team1"):
                            key = "wins" if outcome == f"team{slot}" else "losses"
                        else:
                            raise RuntimeError(f"Invalid terminated Bridge outcome: {outcome!r}")
                    elif truncated[world] and state["outcome"] == "ongoing":
                        key = "truncations"
                    else:
                        raise RuntimeError("Invalid truncated Bridge outcome")
                    seat = seats[slot]
                    totals[key] += 1
                    seat[key] += 1
                    for name, player in (("goals_for", slot), ("goals_against", 1 - slot)):
                        amount = state["scores"][player]
                        totals[name] += amount
                        seat[name] += amount
                    seat["episodes"] += 1
                    reward_total += float(rewards_sum[world])
                    finished += 1
                if finished < suite["episodes"]:
                    observations = worlds.reset(done)
                    pool.reset(done)
                    rewards_sum[done] = 0
                    for world in np.flatnonzero(done):
                        tickets[world] = next_ticket if next_ticket < suite["episodes"] else -1
                        if tickets[world] >= 0:
                            pool.learner_slots[world] = (learner_seat if learner_seat is not None
                                                         else tickets[world] % 2)
                            next_ticket += 1
        result = {**totals, "episodes": finished, "worlds": count, "seed": suite["seed"], "seats": seats,
                  "reward_mean": reward_total / finished}
        if structured:
            result["opponents"] = _bridge_evaluation_opponents(pool, suite)
        for name in ("wins", "losses", "draws", "truncations"):
            rate = {"wins": "win_rate", "losses": "loss_rate", "draws": "draw_rate",
                    "truncations": "truncation_rate"}[name]
            result[rate] = totals[name] / finished
        for name in ("goals_for", "goals_against"):
            result[name + "_mean"] = totals[name] / finished
        result["min_seat_win_rate"] = min(seat["wins"] / seat["episodes"] if seat["episodes"] else 0.0
                                          for seat in seats)
        return result
    finally:
        model.train(was_training)
        worlds.close()


def _resident_duel_evaluation_loop(model, collector, episodes, fixed, poll_steps=32):
    worlds, pool, environment = collector.worlds, collector.pool, collector.environment
    behavior = ResidentBehaviorEvaluation(worlds.count, collector.device)
    returns = torch.zeros(worlds.count, dtype=torch.float64, device=collector.device)
    finished = torch.zeros((), dtype=torch.long, device=collector.device)
    totals = torch.zeros(4, dtype=torch.long, device=collector.device)
    reward_total = torch.zeros((), dtype=torch.float64, device=collector.device)
    valid = torch.ones((), dtype=torch.bool, device=collector.device)
    while True:
        for _ in range(poll_steps):
            slots = pool.learner_slots
            _, _, log_probs, _, actions, finite = pool.act(model, collector.observations, worlds.action_names, fixed)
            valid &= finite.all() & torch.isfinite(log_probs).all()
            collector.actions.copy_(actions)
            _, outputs = environment.step_cuda_resident_async()
            terminated = outputs["terminated"].bool()
            truncated = outputs["truncated"].bool()
            done = terminated | truncated
            losses, events = outputs["losses"], outputs["behavior_events"]
            valid &= (torch.isfinite(outputs["rewards"]).all() & torch.isfinite(events).all()
                      & (outputs["terminated"] <= 1).all() & (outputs["truncated"] <= 1).all()
                      & ~(terminated & truncated).any() & (losses <= 1).all())
            returns += outputs["rewards"][pool.indices, slots].to(torch.float64)
            behavior.step(events, slots)
            selected = done & (finished + done.long().cumsum(dim=0) <= episodes)
            learner_lost = losses[pool.indices, slots].bool()
            opponent_lost = losses[pool.indices, 1 - slots].bool()
            wins = selected & terminated & ~learner_lost & opponent_lost
            totals += torch.stack((wins.sum(), (selected & behavior.launched).sum(),
                                   (selected & behavior.smashed).sum(), (selected & behavior.launch_smash).sum()))
            reward_total += torch.where(selected, returns, 0).sum()
            finished += selected.sum()
            returns = torch.where(done, 0, returns)
            behavior.reset(done)
            outputs["reset_mask"].copy_(done)
            collector.observations = environment.reset_cuda_resident_async()
            pool.reset(done)
        environment.wait_cuda_actions()
        if not valid.item():
            raise ValueError("Resident duel evaluation encountered invalid observations, rewards or outcomes")
        if finished.item() == episodes:
            break
    wins, launches, smashes, launch_smashes = totals.cpu().tolist()
    return {"win_rate": wins / episodes, "reward_mean": reward_total.item() / episodes,
            "self_launch_rate": launches / episodes, "mace_smash_rate": smashes / episodes,
            "launch_smash_rate": launch_smashes / episodes, "episodes": episodes, "worlds": worlds.count}


@torch.no_grad()
def _evaluate_duel_resident(model, plan, suite, options, opponent_pool=None):
    count = min(suite.get("worlds", 16), suite["episodes"])
    fixed = fixed_indices(plan["policy"], suite["controls"])
    worlds = SampledWorlds(suite["scenario"], plan["policy"], count, options.device,
                           options.library, options.max_ticks, suite["seed"])
    was_training = model.training
    model.eval()
    try:
        pool = OpponentPool(plan["opponents"], plan["policy"], count, options.device, suite["seed"],
                            learner=model, learner_seat=plan.get("learner_seat"))
        pool.configure(suite["opponents"], suite["controls"])
        if opponent_pool is not None:
            pool.copy_snapshots(opponent_pool)
        collector = ResidentCollector(worlds, pool, suite["seed"], behavior_events=True)
        return _resident_duel_evaluation_loop(model, collector, suite["episodes"], fixed)
    finally:
        model.train(was_training)
        worlds.close()


def resident_evaluation_unsupported(plan, suite, device, build_info):
    scenario = suite["scenario"]
    bridge = scenario.get("bridge") is not None
    if bridge and any(scenario.get(name) for name in ("spawns", "equipment")):
        return "Resident Bridge evaluation requires fixed spawns and equipment"
    if bridge and plan["policy"].get("ticks_per_action") != 1:
        return "Resident Bridge evaluation requires ticks_per_action 1"
    evaluation_plan = {"bridge_observation": plan.get("bridge_observation"), "opponents": plan["opponents"],
                       "learner_seat": plan.get("learner_seat"),
                       "stages": [{"name": "evaluation", "scenario": scenario, "opponents": suite["opponents"]}]}
    reason = resident_unsupported(evaluation_plan, device)
    if reason is not None:
        return reason
    capabilities = ("cuda_async_observation_version", "cuda_action_decode_version", "cuda_resident_step_version",
                    "cuda_resident_episode_version", "cuda_resident_bridge_version" if bridge
                    else "cuda_resident_behavior_version")
    if any(build_info.get(name) != 1 for name in capabilities):
        return "Native library lacks the required resident CUDA capabilities"
    return None


@torch.no_grad()
def evaluate(model, plan, suite, options, device, fixed, opponent_pool=None):
    if suite["scenario"].get("bridge") is not None:
        return _evaluate_bridge(model, plan, suite, options, device, opponent_pool)
    if bridge_model_descriptor(model) is not None:
        raise ValueError("Structured Bridge evaluation requires a Bridge scenario")
    count = min(suite.get("worlds", 16), suite["episodes"])
    fixed = fixed_indices(plan["policy"], suite["controls"])
    worlds = SampledWorlds(suite["scenario"], plan["policy"], count, options.device,
                          options.library, options.max_ticks, suite["seed"])
    was_training = model.training
    model.eval()
    try:
        pool = OpponentPool(plan["opponents"], plan["policy"], count, options.device, suite["seed"],
                            learner=model, learner_seat=plan.get("learner_seat"))
        pool.configure(suite["opponents"], suite["controls"])
        if opponent_pool is not None:
            pool.copy_snapshots(opponent_pool)
        total = wins = finished = 0
        behavior = BehaviorEvaluation(count)
        launch_successes = smash_successes = launch_smash_successes = 0
        episode_rewards = np.zeros(count)
        observations = worlds.observe()
        pool.reset(np.ones(count, dtype=bool))
        ids = np.arange(count)
        if isinstance(model, AgentModelAdapter):
            from simulator.training.agent_runtime import ActorStreams
            agent_streams = ActorStreams(count * 2, device, suite["seed"])
        while finished < suite["episodes"]:
            current = torch.as_tensor(observations[ids, pool.learner_slots], device=device)
            if isinstance(model, AgentModelAdapter):
                from simulator.training.agent_runtime import act_rows
                actions = act_rows(model.agent, model.observations(current), ids * 2 + pool.learner_slots,
                                   agent_streams, fixed, action_spec=model.agent.action_spec,
                                   deterministic=False).indices
            else:
                actions, _, _, _ = policy_actions(model, current, worlds.action_names, fixed)
            observations, rewards, terminated, truncated = worlds.step(pool.act(observations, actions.cpu().numpy()))
            behavior.step(worlds.step_behavior_events(), pool.learner_slots)
            episode_rewards += rewards[ids, pool.learner_slots]
            done = terminated | truncated
            for world in np.flatnonzero(done):
                if finished == suite["episodes"]:
                    break
                slot = int(pool.learner_slots[world])
                scenario, frame = worlds.episode(int(world))
                wins += int(terminated[world] and not _lost(frame["actors"][slot], scenario)
                            and _lost(frame["actors"][1 - slot], scenario))
                total += float(episode_rewards[world])
                launch_successes += int(behavior.launched[world])
                smash_successes += int(behavior.smashed[world])
                launch_smash_successes += int(behavior.launch_smash[world])
                finished += 1
            if done.any() and finished < suite["episodes"]:
                observations = worlds.reset(done)
                pool.reset(done)
                episode_rewards[done] = 0
                behavior.reset(done)
        return {"win_rate": wins / suite["episodes"], "reward_mean": total / suite["episodes"],
            "self_launch_rate": launch_successes / suite["episodes"],
            "mace_smash_rate": smash_successes / suite["episodes"],
            "launch_smash_rate": launch_smash_successes / suite["episodes"],
            "episodes": suite["episodes"], "worlds": count}
    finally:
        model.train(was_training)
        worlds.close()


@contextmanager
def _preserve_replay_rng(device):
    target = torch.device(device)
    devices = [target.index if target.index is not None else torch.cuda.current_device()] if target.type == "cuda" else []
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def _replay_has_logits(agent, observation):
    from simulator.training.agent_api import ModelOutput, ObservationBatch

    with _preserve_replay_rng(observation.device):
        try:
            probe = deepcopy(agent)
        except (CopyError, TypeError, ValueError, RuntimeError) as error:
            raise ValueError("Registered replay requires a copyable agent for inference probing") from error
        copied = ObservationBatch(observation.spec,
                                  {name: value.clone() for name, value in observation.fields.items()})
        output = probe(copied)
        if not isinstance(output, ModelOutput):
            raise ValueError("Agent forward must return ModelOutput")
        output.validate(agent.action_spec, observation.batch_shape, observation.device)
        return output.policy_logits is not None


@torch.no_grad()
def export_replay(model, plan, stage, options, scenario, provenance, device, rounds, update, directory,
                  opponent_pool=None, agent=None, trainer=None, replay_seed=None):
    if agent is None and trainer is None:
        return _export_replay(model, plan, stage, options, scenario, provenance, device, rounds, update,
                              directory, opponent_pool, replay_seed=replay_seed)
    if agent is None or trainer is None or type(replay_seed) is not int or not 0 <= replay_seed < 2**64:
        raise ValueError("Registered replay requires an agent, trainer and unsigned 64-bit replay seed")
    from simulator.training.agent_api import ActorRng

    target = torch.device(device)
    devices = [target.index if target.index is not None else torch.cuda.current_device()] if target.type == "cuda" else []
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(replay_seed)
            np.random.seed(replay_seed % 2**32)
            torch.random.default_generator.manual_seed(replay_seed)
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(replay_seed)
            try:
                with _preserve_replay_rng(device):
                    memo = {}
                    replay_model = deepcopy(model, memo)
                    replay_agent = deepcopy(agent, memo)
            except (CopyError, TypeError, ValueError, RuntimeError) as error:
                raise ValueError("Registered replay requires copyable model and agent state") from error
            replay_agent.eval()
            return _export_replay(replay_model, plan, stage, options, scenario, provenance, device, rounds, update,
                                  directory, opponent_pool, replay_agent, trainer, memo,
                                  ActorRng(device, replay_seed), replay_seed)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def _export_replay(model, plan, stage, options, scenario, provenance, device, rounds, update, directory,
                   opponent_pool=None, replay_agent=None, trainer=None, replay_memo=None,
                   replay_rng=None, replay_seed=None):
    stage_scenario = stage["scenario"]
    bridge = stage_scenario.get("bridge")
    arena_id = provenance.get("arena_index")
    if arena_id is not None:
        if type(arena_id) is not int or not 0 <= arena_id < len(stage_scenario["arenas"]):
            raise ValueError("Replay provenance has an invalid arena index")
        bridge = stage_scenario["arenas"][arena_id].get("bridge", bridge)
    structured = bridge_model_descriptor(model) is not None
    if structured:
        _validate_structured_bridge_consumer(model, plan, stage["scenario"])
    if "experimental_bridge" in scenario and scenario["experimental_bridge"] != bridge:
        raise ValueError("Replay scenario Bridge configuration differs from the stage")
    if bridge is not None and plan["policy"].get("ticks_per_action") != 1:
        raise ValueError("Bridge replay requires ticks_per_action 1")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"research-{rounds:09d}-{datetime.now():%Y%m%d-%H%M%S-%f}.jsonl"
    partial = destination.with_suffix(".jsonl.part")
    was_training = model.training
    model.eval()
    try:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "episode.json"
            scene = {name: value for name, value in scenario.items() if name != "experimental_bridge"}
            path.write_text(json.dumps(scene), encoding="utf-8")
            environment_seed = plan["seed"] if replay_seed is None else replay_seed
            with Environment(1, options.device, path, options.library, options.max_ticks,
                             environment_seed, contract=plan["policy"], bridge=bridge) as environment:
                if bridge is not None and environment.max_ticks > 100000:
                    raise ValueError("Research replay requires max_ticks <= 100000")
                pool = OpponentPool({provenance["id"]: plan["opponents"][provenance["id"]]},
                                    plan["policy"], 1, options.device, plan["seed"], learner=model)
                pool.configure([{"id": provenance["id"], "weight": 1}], stage["controls"])
                controller = pool.controllers[provenance["id"]]
                if structured and isinstance(controller, SelfPlayController):
                    details = provenance.get("controller", {})
                    seed, actor_slot = details.get("seed"), details.get("actor_slot")
                    if (type(seed) is not int or not 0 <= seed < 2**63 or type(actor_slot) is not int
                            or type(details.get("count")) is not int or actor_slot < 0
                            or actor_slot >= details["count"]
                            or type(provenance.get("learner_slot")) is not int
                            or provenance["learner_slot"] not in (0, 1)
                            or details.get("bridge_observation") != model.descriptor
                            or any(details.get(key) != controller.describe.get(key)
                               for key in ("type", "deterministic", "contract_hash"))):
                        raise ValueError("Structured Bridge replay requires compatible opponent seed and descriptor provenance")
                    controller = create_controller(plan["opponents"][provenance["id"]], plan["policy"], 1,
                                                   options.device, seed, learner=model)
                    pool.controllers[provenance["id"]] = controller
                    controller.set_controls(stage["controls"])
                    stream = np.random.SeedSequence(seed).spawn(actor_slot + 1)[actor_slot]
                    actor_seed = int(stream.generate_state(1, dtype=np.uint64)[0]) % 2**63
                    controller._actor_generators[0].manual_seed(actor_seed)
                if isinstance(controller, FrozenSelfPlayController):
                    if bridge is not None:
                        snapshot_update = provenance.get("controller", {}).get("snapshot_update")
                        if type(snapshot_update) is not int:
                            raise ValueError("Bridge frozen self-play replay requires a snapshot update")
                        _copy_bridge_snapshot(pool, opponent_pool, provenance["id"], snapshot_update)
                        if structured:
                            source = opponent_pool.controllers[provenance["id"]]
                            if (source.seed != seed or source.count != details["count"]
                                    or opponent_pool.names[int(opponent_pool.assignments[actor_slot])] != provenance["id"]
                                    or int(source.snapshot_updates[actor_slot]) != snapshot_update
                                    or int(opponent_pool.learner_slots[actor_slot]) != provenance["learner_slot"]):
                                raise ValueError("Structured Bridge replay opponent assignment differs from provenance")
                            if details.get("snapshot_sha256") != _bridge_snapshot_sha256(source, snapshot_update):
                                raise ValueError("Structured Bridge replay snapshot differs from provenance")
                    elif opponent_pool is not None:
                        controller.copy_snapshot(opponent_pool.controllers[provenance["id"]],
                                                 provenance["controller"]["snapshot_update"])
                if structured and isinstance(controller, SelfPlayController):
                    actual_fixed = (controller.snapshots[controller.latest_update][1]
                                    if isinstance(controller, FrozenSelfPlayController) else controller._fixed)
                    if details.get("fixed_actions") != actual_fixed:
                        raise ValueError("Structured Bridge replay opponent controls differ from provenance")
                pool.reset(np.ones(1, dtype=bool))
                pool.learner_slots[:] = provenance["learner_slot"]
                fixed = fixed_indices(plan["policy"], stage["controls"])
                with partial.open("x", encoding="utf-8") as output:
                    header = {"format": "minecraft_sim_replay", "version": 3, "minecraft": "26.3",
                              "backend": options.device.upper(), "players": 2, "ticks_per_second": 20,
                              "environment": environment.scenario, "policy": plan["policy"],
                              "training": {"stage": stage["name"], "controls": stage["controls"],
                                           "experiment": deployment_summary(plan, stage, plan["stages"].index(stage)),
                                           "opponent": provenance, "completed_rounds": rounds, "policy_update": update}}
                    if replay_agent is not None:
                        header["training"]["replay_seed"] = replay_seed
                        header["training"]["replay_actor"] = "trainer"
                    if bridge is not None:
                        initial_scene = environment.episode_scenario(0)
                        initial_scene.pop("experimental_bridge", None)
                        header.update(version=4, bridge=bridge, environment=initial_scene)
                        if structured:
                            header["training"]["bridge_observation"] = deepcopy(model.descriptor)
                    written = 0

                    def write(frame):
                        nonlocal written
                        line = json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n"
                        written += len(line.encode("utf-8"))
                        if written > 64 * 1024 * 1024:
                            raise RuntimeError("Research replay exceeds the viewer's 64 MiB limit")
                        output.write(line)

                    header_width = len(json.dumps(header, allow_nan=False, separators=(",", ":")))
                    write(header)
                    replay_trainer, actors_used = None, set()
                    observations = environment.observe()
                    write(environment.replay_frame())
                    for _ in range(environment.max_ticks):
                        slot = pool.learner_slots[0]
                        if structured:
                            inputs = bridge_observation_inputs(environment, observations, model.descriptor)
                            current = {name: torch.as_tensor(value[:, slot], device=device)
                                       for name, value in inputs.items()}
                        else:
                            current = torch.as_tensor(observations[:, slot], device=device)
                        if replay_agent is not None:
                            from simulator.training.agent_api import Agent, ObservationBatch, validate_actions
                            fields = current if structured else {"scalar": current}
                            observation = ObservationBatch(replay_agent.observation_spec, fields)
                            use_agent = (getattr(replay_agent.act, "__func__", None) is not Agent.act
                                         or _replay_has_logits(replay_agent, observation))
                            if use_agent:
                                actors_used.add("agent")
                                actions = replay_agent.act(observation, deterministic=False, fixed=fixed, rng=replay_rng)
                            else:
                                actors_used.add("trainer")
                                if replay_trainer is None:
                                    try:
                                        with _preserve_replay_rng(device):
                                            replay_trainer = deepcopy(trainer, replay_memo)
                                    except (CopyError, TypeError, ValueError, RuntimeError) as error:
                                        raise ValueError("Trainer-only replay requires copyable trainer state") from error
                                actions = replay_trainer.act(observation, fixed=fixed, rng=replay_rng)
                            validate_actions(actions, observation, replay_agent.action_spec, fixed=fixed)
                            actions = actions.indices
                        else:
                            actions, _, _, _ = policy_actions(model, current, environment.action_names, fixed)
                        learner_actions = actions.cpu().numpy()
                        try:
                            combined = (pool.act(observations, learner_actions, inputs) if structured
                                        else pool.act(observations, learner_actions))
                        except ValueError as error:
                            if (replay_agent is not None
                                    and isinstance(controller, (SelfPlayController, CheckpointController))
                                    and "requires policy logits" in str(error)):
                                raise ValueError("Replay opponent requires an inference-capable Agent.act; "
                                                 "trainer-only acting cannot control an opponent") from error
                            raise
                        observations, _, terminated, truncated = environment.step(combined)
                        frame = environment.replay_frame()
                        frame.update(terminated=bool(terminated[0]), truncated=bool(truncated[0]))
                        write(frame)
                        if terminated[0] or truncated[0]:
                            break
                    if replay_agent is not None:
                        # The reserved field fits all actor labels without buffering the replay.
                        header["training"]["replay_actor"] = next(iter(actors_used)) if len(actors_used) == 1 else "mixed"
                        line = json.dumps(header, allow_nan=False, separators=(",", ":"))
                        output.seek(0)
                        output.write(line.ljust(header_width) + "\n")
        partial.rename(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    finally:
        model.train(was_training)
    return str(destination)


def run(options, checkpoint=None):
    from simulator.training.analytics_requests import (
        finish_request as finish_analytics_request,
        mark_running as mark_analytics_request_running,
        read_request as read_analytics_request,
    )
    from simulator.training.replay_requests import finish_request, read_request, requested_replay_round

    load_trusted_models(getattr(options, "trusted_model_module", []))
    load_trusted_models(getattr(options, "trusted_trainer_module", []))
    run_started = time.perf_counter()
    if options.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but unavailable")
    os.environ["OMP_NUM_THREADS"] = str(options.threads)
    torch.set_num_threads(options.threads)
    device = torch.device(options.device)
    if checkpoint is None and options.resume:
        checkpoint = torch.load(options.resume, map_location=device, weights_only=True)
    plugin_checkpoint = checkpoint is not None and checkpoint.get("format") == "minecraft_sim_agent_training"
    migrate_legacy = getattr(options, "migrate_legacy_ppo", False)
    if migrate_legacy and (checkpoint is None or checkpoint.get("format") != "minecraft_sim_ppo"):
        raise ValueError("Legacy PPO migration requires a minecraft_sim_ppo training checkpoint")
    plugin = plugin_checkpoint or migrate_legacy or getattr(options, "trainer", None) is not None
    if options.plan:
        raw = json.loads(Path(options.plan).read_text(encoding="utf-8"))
    elif checkpoint is not None and "research" in checkpoint:
        raw = checkpoint["research"]["plan"]
    else:
        raise ValueError("Research training requires a plan")
    plan = resolve_plan(raw, base_dir=Path(options.plan).parent if options.plan else ROOT)
    for name in LEARNER_DEFAULTS:
        override = getattr(options, name)
        if override is not None:
            plan["learner"][name] = override
        setattr(options, name, plan["learner"][name])
    plan = resolve_plan(plan)
    snapshot = getattr(options, "resolved_snapshot", None)
    if snapshot is not None and "legacy_hidden_dim" not in snapshot:
        plan["model"] = deepcopy(snapshot["model"])
    descriptor = plan.get("bridge_observation")
    architecture = plan.get("model", legacy_model_descriptor(descriptor))
    model_factory(architecture)
    from simulator.training.models import MODEL_REGISTRY
    if "algorithm" in plan or (
            checkpoint is None and (architecture["name"], architecture["model_version"]) not in MODEL_REGISTRY):
        plugin = True
    if checkpoint is not None and plugin and not plugin_checkpoint and not migrate_legacy:
        raise ValueError("A legacy PPO checkpoint cannot be resumed as a registered trainer")
    from simulator.training.algorithm import resolve_algorithm
    saved_identity = checkpoint.get("trainer_identity") if plugin_checkpoint else None
    if plugin_checkpoint and saved_identity is None:
        raise ValueError("Checkpoint is missing trainer identity")
    algorithm, trainer_options = resolve_algorithm(
        plan, name=getattr(options, "trainer", None), version=getattr(options, "trainer_version", None),
        options=getattr(options, "trainer_options", None), saved_identity=saved_identity, implicit=plugin)
    if snapshot is not None and snapshot["trainer"] is not None and snapshot["trainer"] != algorithm:
        raise ValueError("Resolved algorithm differs from the submission snapshot")
    trainer_identity = ({"name": algorithm["name"], "version": algorithm["algorithm_version"],
                         "options": algorithm["options"]} if algorithm is not None else None)
    if migrate_legacy:
        if (algorithm["name"], algorithm["algorithm_version"]) != ("ppo", 1):
            raise ValueError("Legacy PPO migration requires the built-in PPO trainer")
        if (architecture["name"], architecture["model_version"]) not in (("bridge_voxel", 1), ("scalar_mlp", 1)):
            raise ValueError("Legacy PPO migration only supports the built-in Bridge and scalar models")
        if any(algorithm["options"][name] != value for name, value in plan["learner"].items()
               if name != "hidden_dim"):
            raise ValueError("Legacy PPO migration requires the original learner settings")
    if plugin and options.profile_every:
        raise ValueError("Registered trainers do not yet support profiling")
    original_plan = deepcopy(plan)
    if plugin:
        architecture = resolve_model_descriptor(architecture)
        plan["model"] = deepcopy(architecture)
    if checkpoint is not None:
        _validate_checkpoint_model(checkpoint.get("metadata"), descriptor, architecture)
    saved = {} if checkpoint is None else checkpoint.get("research", {})
    requested_backend = getattr(options, "rollout_backend", "host")
    reason = resident_unsupported(plan, options.device) if requested_backend != "host" else None
    if plugin and requested_backend != "host" and reason is None:
        reason = resident_plugin_unsupported(architecture, algorithm, trainer_options)
    if requested_backend == "cuda-resident" and reason is not None:
        raise ValueError(f"CUDA resident rollout unavailable: {reason}")
    rollout_backend = "host" if requested_backend == "host" or reason is not None else "cuda-resident"
    if options.envs is None:
        options.envs = saved.get("world_count", 16 if options.device == "cpu" else 8192)
    if options.rollout_steps is None:
        options.rollout_steps = saved.get("rollout_steps", 128)
    if checkpoint is not None and options.max_ticks is None:
        options.max_ticks = saved.get("max_ticks_override")
    if checkpoint is not None:
        expected_plan = original_plan if migrate_legacy else plan
        if checkpoint.get("research", {}).get("plan_hash") != plan_hash(expected_plan):
            original = checkpoint.get("research", {}).get("plan")
            if (original is None or plan_hash(original) != checkpoint["research"].get("plan_hash")
                    or plan_hash(resolve_plan(original)) != plan_hash(expected_plan)):
                raise ValueError("Training plan differs from checkpoint; use --initialize for a new experiment")
        if checkpoint["research"]["world_count"] != options.envs:
            raise ValueError("Research resume requires the original world count")
    replay_every_updates = getattr(options, "replay_every_updates", 0)
    if (options.replay_every or replay_every_updates) and any(
            (options.max_ticks if options.max_ticks is not None else arena["environment"]["max_ticks"]) > 100000
            for stage in plan["stages"] for arena in stage["scenario"]["arenas"]):
        raise ValueError("Enabled replays require every training stage max_ticks <= 100000")
    torch.manual_seed(plan["seed"])
    output = (Path(options.output) if options.output else Path(options.resume).resolve().parent if options.resume else
              ROOT / "simulator/training/runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    if output.exists() and any(output.iterdir()) and (checkpoint is None or migrate_legacy):
        raise ValueError("Output directory is not empty; choose another output or use --resume")
    migration = deepcopy(saved.get("migration"))
    if migrate_legacy:
        digest = hashlib.sha256()
        with open(options.resume, "rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        migration = {"source_format": "minecraft_sim_ppo", "source_sha256": digest.hexdigest(),
                     "source_plan_hash": saved["plan_hash"]}
    if options.start_stage:
        if checkpoint is not None:
            raise ValueError("--start-stage cannot be combined with --resume; use --initialize for a new run")
        stage_names = [stage["name"] for stage in plan["stages"]]
        if options.start_stage not in stage_names:
            raise ValueError(f"Unknown start stage {options.start_stage!r}; expected one of: {', '.join(stage_names)}")
        stage_index = stage_names.index(options.start_stage)
        progress = {"updates": 0, "episodes": 0, "transitions": 0}
    else:
        stage_index = saved.get("stage_index", 0)
        progress = saved.get("progress", {"updates": 0, "episodes": 0, "transitions": 0})
    completed = saved.get("completed", False)
    if completed:
        raise ValueError("Curriculum is complete; initialize a new plan to continue training")
    stage = plan["stages"][stage_index]
    worlds = SampledWorlds(stage["scenario"], plan["policy"], options.envs, options.device, options.library,
                          options.max_ticks, plan["seed"], saved.get("sampler"))
    try:
        if rollout_backend == "cuda-resident" and any(worlds.build_info.get(name) != 1 for name in (
            "cuda_async_observation_version", "cuda_action_decode_version", "cuda_resident_step_version",
            "cuda_resident_episode_version", *(() if worlds.bridge_scenario is None else
                                               ("cuda_resident_bridge_version",)))):
            reason = "Native library lacks the required resident CUDA capabilities"
            if requested_backend == "cuda-resident":
                raise ValueError(f"CUDA resident rollout unavailable: {reason}")
            rollout_backend = "host"
        action_sizes = dict(zip(worlds.action_names, plan["policy"]["action_sizes"]))
        model = create_model(architecture, worlds.observation_dim, descriptor,
                     options.hidden_dim, action_sizes, policy=plan["policy"],
                     backend="resident" if rollout_backend == "cuda-resident" else "host").to(device)
        trainer = actor_streams = api_agent = None
        if plugin:
            from simulator.training.agent_api import CollectionRequirements, create_trainer
            from simulator.training.agent_runtime import ActorStreams, validate_event_requirements
            from simulator.training.ppo_adapter import LegacyAgent
            if isinstance(model, AgentModelAdapter):
                api_agent = model.agent
            else:
                from simulator.training.models import _specs
                observation_spec, action_spec = _specs(plan["policy"], worlds.observation_dim, descriptor, action_sizes)
                api_agent = LegacyAgent(model, observation_spec, action_spec,
                                        sample_style="resident" if rollout_backend == "cuda-resident" else "host")
            architecture = model_identity(model)
            validate_checkpoint_identity(model, architecture)
            trainer = create_trainer(algorithm["name"], algorithm["algorithm_version"], agent=api_agent,
                                     observation_spec=api_agent.observation_spec,
                                     action_spec=api_agent.action_spec, device=device,
                                     options=trainer_options,
                                     backend="resident" if rollout_backend == "cuda-resident" else "host")
            if rollout_backend == "cuda-resident":
                requirements = getattr(trainer, "resident_requirements",
                                       getattr(trainer, "requirements", CollectionRequirements()))
                reason = resident_requirements_unsupported(requirements, worlds, api_agent.observation_spec)
                if reason is not None:
                    if requested_backend == "cuda-resident":
                        raise ValueError(f"CUDA resident rollout unavailable: {reason}")
                    from simulator.training.agent_api import agent_registration, trainer_registration
                    from simulator.training.models import MODEL_REGISTRY
                    identity = (architecture["name"], architecture["model_version"])
                    if identity not in MODEL_REGISTRY:
                        agent_registration(*identity).capabilities.require("host")
                    trainer_registration(algorithm["name"], algorithm["algorithm_version"]).capabilities.require("host")
                    rollout_backend = "host"
                    if isinstance(api_agent, LegacyAgent):
                        api_agent.sample_style = "host"
            if rollout_backend == "host":
                validate_event_requirements(getattr(trainer, "requirements", CollectionRequirements()), worlds)
                actor_streams = ActorStreams(options.envs * 2, device, plan["seed"])
            optimizer = None
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=options.lr, eps=1e-5)
        pool = OpponentPool(plan["opponents"], plan["policy"], options.envs, options.device, plan["seed"],
                            learner=model, learner_seat=plan.get("learner_seat"))
        pool.configure(stage["opponents"], stage["controls"])
        if rollout_backend == "cuda-resident":
            opponent_reason = resident_opponent_unsupported(pool, plan["stages"])
            if opponent_reason is not None:
                if requested_backend == "cuda-resident":
                    raise ValueError(f"CUDA resident rollout unavailable: {opponent_reason}")
                reason, rollout_backend = opponent_reason, "host"
                if plugin:
                    from simulator.training.agent_api import agent_registration, trainer_registration
                    from simulator.training.models import MODEL_REGISTRY
                    identity = (architecture["name"], architecture["model_version"])
                    if identity not in MODEL_REGISTRY:
                        agent_registration(*identity).capabilities.require("host")
                    trainer_registration(algorithm["name"], algorithm["algorithm_version"]).capabilities.require("host")
                    validate_event_requirements(getattr(trainer, "requirements", CollectionRequirements()), worlds)
                    actor_streams = ActorStreams(options.envs * 2, device, plan["seed"])
                    if isinstance(api_agent, LegacyAgent):
                        api_agent.sample_style = "host"
        if checkpoint is not None and saved.get("rollout_backend", "host") != rollout_backend:
            raise ValueError("Checkpoint rollout backend differs; use --initialize for a new experiment")
        if migrate_legacy and rollout_backend != "cuda-resident":
            raise ValueError("Legacy PPO migration requires a resident checkpoint and resident backend; "
                             "use --initialize for a weights-only experiment")
        if requested_backend == "auto" and reason is not None:
            print(f"CUDA resident rollout unavailable; using host collection: {reason}")
        if checkpoint is not None:
            expected_format = "minecraft_sim_agent_training" if plugin and not migrate_legacy else "minecraft_sim_ppo"
            if (checkpoint.get("format") != expected_format or checkpoint.get("version") != 1
                    or checkpoint["metadata"].get("reward_semantics") != (
                        bridge_scenario_reward_semantics(worlds.bridge_scenario)
                        if worlds.bridge_scenario is not None else REWARD_SEMANTICS)
                    or checkpoint["metadata"]["hidden_dim"] != options.hidden_dim
                    or saved.get("rollout_steps") != options.rollout_steps
                    or saved.get("max_ticks_override") != options.max_ticks):
                raise ValueError("Research checkpoint architecture, reward semantics or rollout settings differ")
            model.load_state_dict(checkpoint["model"], strict=True)
            if plugin:
                if migrate_legacy:
                    trainer.load_legacy_optimizer(checkpoint["optimizer"], updates=checkpoint["update"])
                    for parameter, state in trainer.optimizer.state.items():
                        for name, value in state.items():
                            if isinstance(value, torch.Tensor) and value.ndim and value.shape != parameter.shape:
                                raise ValueError(f"Legacy PPO optimizer state {name!r} has incompatible shape")
                            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                                raise ValueError(f"Legacy PPO optimizer state {name!r} is nonfinite")
                else:
                    trainer.load_state_dict(checkpoint["trainer"])
                if rollout_backend == "host":
                    states = deepcopy(checkpoint["actor_rngs"])
                    for state in states:
                        state["state"] = state["state"].cpu()
                    actor_streams.load_state_dict(states)
                elif not migrate_legacy and checkpoint.get("actor_rng_mode") != "resident-batched-v1":
                    raise ValueError("Resident trainer checkpoint has incompatible actor RNG semantics")
            else:
                optimizer.load_state_dict(checkpoint["optimizer"])
            pool.load_state_dict(saved["pool"])
            torch.set_rng_state(checkpoint["rng_state"].cpu())
            if device.type == "cuda" and checkpoint["cuda_rng_state"] is not None:
                torch.cuda.set_rng_state(checkpoint["cuda_rng_state"].cpu())
        elif options.initialize:
            initial = torch.load(options.initialize, map_location=device, weights_only=True)
            _validate_checkpoint_model(initial.get("metadata"), descriptor, architecture)
            from simulator.training.contract import from_legacy
            schema = initial["metadata"]["schema"]
            contract = schema if schema.get("format") == "minecraft_sim_policy" else from_legacy(schema)
            if fingerprint(contract) != fingerprint(plan["policy"]):
                raise ValueError("Initialization checkpoint policy contract differs")
            if descriptor is not None and initial["metadata"].get("hidden_dim") != options.hidden_dim:
                raise ValueError("Initialization checkpoint architecture differs")
            model.load_state_dict(initial["model"], strict=True)
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise ValueError("Learner checkpoint contains nonfinite parameters")
        if checkpoint is None:
            pool.capture(model, 0, stage["controls"], force=True)
        worlds.configure(stage)
        worlds.episode_metrics = EpisodeMetrics(options.envs, saved.get("episode_history", ()))
        resident = None
        if rollout_backend == "cuda-resident":
            behavior_events = bool(plugin and requirements.events and worlds.bridge_scenario is None)
            from simulator.training.agent_runtime import BRIDGE_EVENTS
            bridge_events = bool(plugin and worlds.bridge_scenario is not None and
                                 requirements.events & (BRIDGE_EVENTS - {"bridge_scored", "bridge_opponent_scored"}))
            resident = ResidentCollector(worlds, pool, plan["seed"] + stage_index, descriptor,
                                         behavior_events, bridge_events)
            if checkpoint is not None:
                if "resident_rng" not in saved or "resident_episodes" not in saved:
                    raise ValueError("Resident checkpoint is missing sampler or native episode state")
                resident.pool.load_state_dict(saved["resident_rng"])
                resident.environment.set_cuda_reset_episodes(saved["resident_episodes"])
                resident.buffers["reset_mask"].fill_(1)
                resident.observations = resident.environment.reset_cuda_resident_async()
                resident.pool.reset(torch.ones(options.envs, dtype=torch.bool, device=resident.device))
            observations = resident.observations
        else:
            if checkpoint is not None and worlds.bridge_scenario is not None:
                if "bridge_episodes" not in saved:
                    raise ValueError("Bridge checkpoint is missing reset episode counters")
                worlds.restore_bridge_reset_episodes(saved["bridge_episodes"])
            observations = worlds.observe()
            pool.reset(np.ones(options.envs, dtype=bool))
            episode_start = np.ones(options.envs, dtype=bool)
            if worlds.bridge_scenario is None and worlds.step_reward_totals(pool.learner_slots) is None:
                print("Reward breakdown unavailable: rebuild minecraft_sim_training and restart/resume training "
                      "to record learner-only per-type rewards. Total rewards are still recorded.")
        output.mkdir(parents=True, exist_ok=True)
        base_update = 0 if checkpoint is None else checkpoint["update"]
        samples = 0 if checkpoint is None else checkpoint["samples"]
        rounds = 0 if checkpoint is None else checkpoint.get("completed_rounds", 0)
        evaluations = saved.get("evaluations", {})
        config = vars(options).copy()
        config["effective_rollout_backend"] = rollout_backend
        if plugin:
            config["actor_rng_mode"] = ("resident-batched-v1" if resident is not None else "per-actor-v1")
        if reason is not None:
            config["rollout_fallback_reason"] = reason
        config["dashboard_replay_requests"] = True
        config["dashboard_analytics_requests"] = not plugin
        run_metadata = research_metadata(worlds.groups[0][1], options.hidden_dim, plan["learner"], worlds.bridge_scenario)
        run_metadata["model"] = deepcopy(architecture)
        run_metadata["model_parameters"] = sum(parameter.numel() for parameter in model.parameters())
        if trainer_identity is not None:
            run_metadata["trainer"] = deepcopy(trainer_identity)
        if descriptor is not None:
            run_metadata["bridge_observation"] = deepcopy(descriptor)
        run_metadata.update(learner="opponent_pool", controls=stage["controls"], rollout_backend=rollout_backend,
                            experiment=deployment_summary(plan, stage, stage_index))
        (output / "config.json").write_text(json.dumps({"options": config, "metadata": run_metadata,
            "experiment": plan, "training": {"start_update": base_update, "target_update": base_update + options.updates}},
            indent=2), encoding="utf-8")
        print(f"Research training: {options.envs} worlds; {worlds.observation_dim} observations; "
              f"stage {stage['name']}; rollout {rollout_backend}")
        if checkpoint is not None:
            print("Resumed schedule, samplers and weights; starting fresh episodes (not mid-episode continuation).")

        def save_snapshot(rule, snapshot_update, stage_updates):
            scenario = worlds.episode_scenario(0)
            manifest = research_metadata(worlds.groups[0][1], options.hidden_dim, plan["learner"], worlds.bridge_scenario)
            if "model" in plan:
                manifest["model"] = deepcopy(architecture)
            if descriptor is not None:
                manifest["bridge_observation"] = deepcopy(descriptor)
            manifest.update(schema=plan["policy"], contract=plan["policy"], environment=scenario,
                            scenario=scenario, learner="opponent_pool", controls=stage["controls"],
                            experiment=deployment_summary(plan, stage, stage_index),
                            snapshot={"name": rule["name"], "update": snapshot_update,
                                      "stage_updates": stage_updates})
            directory = output / "snapshots"
            directory.mkdir(exist_ok=True)
            temporary = directory / f"{rule['name']}.tmp"
            torch.save({"format": "minecraft_sim_agent_policy" if plugin else "minecraft_sim_ppo",
                        "version": 1, "metadata": manifest,
                        "model": model.state_dict(), "update": snapshot_update, "samples": samples,
                        "completed_rounds": rounds}, temporary)
            destination = directory / f"{rule['name']}.pt"
            temporary.replace(destination)
            return str(destination.relative_to(output))

        if checkpoint is None:
            for rule in [*plan.get("snapshots", []), *stage.get("snapshots", [])]:
                if rule.get("at_updates") == 0:
                    save_snapshot(rule, base_update, 0)
        for update in range(base_update + 1, base_update + options.updates + 1):
            trace = os.environ.get("MCSIM_TRACE_PROGRESS") == "1"
            if trace:
                print(f"TRACE update={update} phase=collection_begin", flush=True)
            start = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            fixed = fixed_indices(plan["policy"], stage["controls"])
            periodic_profile = options.profile_every > 0 and update % options.profile_every == 0
            analytics_request = None
            try:
                request = None if plugin else read_analytics_request(output)
                if (request is not None and request["status"] in ("pending", "running")
                        and mark_analytics_request_running(output, request["request_id"], update, stage["name"])):
                    analytics_request = request
            except (OSError, ValueError) as error:
                print(f"Dashboard analytics request could not be read: {error}")
            try:
                if plugin and resident is not None:
                    rollout, observations, endings, timeouts = resident.collect(
                        model, options.rollout_steps, fixed, trainer=trainer, agent=api_agent)
                elif plugin:
                    from simulator.training.agent_runtime import collect_agent
                    rollout, observations, endings, timeouts, episode_start = collect_agent(
                        trainer, api_agent, worlds, pool, observations, options.rollout_steps,
                        fixed, actor_streams, episode_start, device, descriptor)
                elif resident is None:
                    rollout, observations, endings, timeouts = collect(
                        model, worlds, pool, observations, options.rollout_steps, device, fixed,
                        profile=periodic_profile or analytics_request is not None, learner=plan["learner"],
                        structured_bridge=descriptor is not None)
                else:
                    rollout, observations, endings, timeouts = resident.collect(
                        model, options.rollout_steps, fixed, learner=plan["learner"],
                        profile=periodic_profile or analytics_request is not None)
            except RuntimeError as error:
                if (resident is not None or analytics_request is None or periodic_profile
                        or "collection profiling" not in str(error)):
                    raise
                finish_analytics_request(output, analytics_request["request_id"], "failed",
                                         error=str(error)[:500])
                print(f"Dashboard analytics request failed: {error}")
                analytics_request = None
                rollout, observations, endings, timeouts = collect(
                    model, worlds, pool, observations, options.rollout_steps, device, fixed,
                    profile=False, learner=plan["learner"], structured_bridge=descriptor is not None)
            collection_seconds = time.perf_counter() - start
            if trace:
                print(f"TRACE update={update} phase=optimization_begin", flush=True)
            optimization_start = time.perf_counter()
            optimization_timer = OptimizationTimer(device, enabled=True) if analytics_request is not None else None
            if plugin:
                from simulator.training.agent_api import validate_agent_parameters
                with torch.enable_grad():
                    result = trainer.update(rollout["trajectory"])
                if not isinstance(result, dict):
                    result = dict(result)
                statistics = {}
                for name, value in result.items():
                    if isinstance(value, torch.Tensor):
                        if value.numel() != 1:
                            raise ValueError(f"Trainer statistic {name!r} must be scalar")
                        value = value.detach().item()
                    if type(value) not in (int, float) or not np.isfinite(value):
                        raise ValueError(f"Trainer statistic {name!r} must be finite")
                    statistics[name] = value
                validate_agent_parameters(api_agent)
            else:
                statistics = dict(optimize(model, optimizer, rollout, options.epochs,
                                           options.minibatch_size, learner=plan["learner"],
                                           timer=optimization_timer))
            if optimization_timer is not None:
                statistics["optimization_profile"] = optimization_timer.finish()
            optimization_seconds = time.perf_counter() - optimization_start
            if trace:
                print(f"TRACE update={update} phase=optimization_done", flush=True)
            if "reward_types" in rollout:
                statistics["reward_types"] = rollout["reward_types"]
            statistics.update(rollout["episode_metrics"])
            if "collection_profile" in rollout:
                statistics["collection_profile"] = rollout["collection_profile"]
            transitions = options.envs * options.rollout_steps
            samples += transitions
            previous_rounds = rounds
            rounds += endings + timeouts
            progress = {"updates": progress["updates"] + 1, "episodes": progress["episodes"] + endings + timeouts,
                        "transitions": progress["transitions"] + transitions}
            pool.capture(model, update, stage["controls"])
            evaluation_seconds = 0.0
            evaluation_episodes = 0
            replay_seconds = 0.0
            devices = [torch.cuda.current_device()] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                for suites, counter in ((plan["evaluations"], update),
                                        (stage.get("evaluations", {}), progress["updates"])):
                    for name, suite in suites.items():
                        if counter % suite["every_updates"] == 0:
                            evaluation_start = time.perf_counter()
                            torch.manual_seed(suite["seed"])
                            reason = (resident_evaluation_unsupported(plan, suite, options.device, worlds.build_info)
                                      if rollout_backend == "cuda-resident" else None)
                            if rollout_backend == "cuda-resident" and reason is None:
                                reason = resident_opponent_unsupported(pool, [suite])
                            if rollout_backend == "cuda-resident" and reason is None:
                                with torch.no_grad():
                                    result = (_evaluate_bridge_resident(model, plan, suite, options, pool)
                                              if suite["scenario"].get("bridge") is not None
                                              else _evaluate_duel_resident(model, plan, suite, options, pool))
                                result["backend"] = "cuda-resident"
                            else:
                                result = evaluate(model, plan, suite, options, device, fixed, opponent_pool=pool)
                                result["backend"] = "host"
                                if reason is not None:
                                    result["resident_fallback_reason"] = reason
                            elapsed = time.perf_counter() - evaluation_start
                            result.update(seconds=elapsed, snapshot_update=update,
                                          stage=stage["name"], stage_index=stage_index)
                            evaluations[name] = result
                            evaluation_seconds += elapsed
                            evaluation_episodes += result["episodes"]
                replay_rounds = []
                if options.replay_every or replay_every_updates:
                    if replay_every_updates:
                        replay_rounds = [rounds] if update % replay_every_updates == 0 else []
                    else:
                        replay_rounds = list(range((previous_rounds // options.replay_every + 1) * options.replay_every,
                                                   rounds + 1, options.replay_every))
                try:
                    replay_request = read_request(output)
                except (OSError, ValueError) as error:
                    print(f"Dashboard replay request could not be read: {error}")
                    replay_request = None
                request_round = None
                if replay_request is not None and replay_request["status"] == "pending":
                    request_round = requested_replay_round(previous_rounds, rounds, replay_rounds)
                    if request_round is not None and request_round not in replay_rounds:
                        replay_rounds.append(request_round)
                if replay_rounds:
                    replay_start = time.perf_counter()
                    for replay_round in replay_rounds:
                        replay_seed = (update if replay_every_updates or not options.replay_every
                                       else replay_round // options.replay_every)
                        seed = plan["seed"] + replay_seed
                        world = random.Random(f"{plan['seed']}:{stage_index}:{update}:{replay_round}:replay-world").randrange(worlds.count)
                        scenario = worlds.episode_scenario(world)
                        if not plugin:
                            torch.manual_seed(seed)
                        try:
                            kwargs = ({"agent": api_agent, "trainer": trainer,
                                       "replay_seed": seed % 2**64}
                                      if plugin else {"replay_seed": seed % 2**64})
                            provenance = pool.provenance(world)
                            if worlds.bridge_scenario is not None and len(stage["scenario"]["arenas"]) > 1:
                                provenance["arena_index"] = worlds.sampler.arenas[world]
                            replay_path = export_replay(model, plan, stage, options, scenario,
                                provenance, device, replay_round, update,
                                options.replay_dir or output / "replays", opponent_pool=pool, **kwargs)
                        except Exception as error:
                            if replay_request is None or replay_round != request_round:
                                raise
                            finish_request(output, replay_request["request_id"], "failed", error=str(error)[:500])
                            print(f"Dashboard replay request failed: {error}")
                            continue
                        if replay_request is not None and replay_round == request_round:
                            finish_request(output, replay_request["request_id"], "completed",
                                replay=Path(replay_path).name, completed_rounds=replay_round, policy_update=update)
                    replay_seconds = time.perf_counter() - replay_start
            stage_complete = reached(stage["advance"], progress, evaluations)
            plan_complete = stage_complete and stage_index + 1 == len(plan["stages"])
            retained_snapshots = []
            for rules, counter, complete in ((plan.get("snapshots", []), update, plan_complete),
                                              (stage.get("snapshots", []), progress["updates"], stage_complete)):
                for rule in rules:
                    if rule.get("at_updates") != counter and not (rule.get("on_completion") and complete):
                        continue
                    retained_snapshots.append(save_snapshot(rule, update, progress["updates"]))
            iteration_seconds = time.perf_counter() - start
            statistics.update(update=update, samples=samples, stage=stage["name"], stage_index=stage_index,
                stage_progress=progress.copy(), completed_rounds=rounds, timeouts=timeouts,
                rollout_backend=rollout_backend,
                reward_mean=rollout["rewards"].mean().item(), reward_total=rollout["rewards"].sum(dtype=torch.float64).item(),
                collection_seconds=collection_seconds, update_seconds=optimization_seconds,
                evaluation_seconds=evaluation_seconds, evaluation_episodes=evaluation_episodes,
                replay_seconds=replay_seconds, iteration_seconds=iteration_seconds,
                evaluations=deepcopy(evaluations), player_transitions_per_second=transitions / iteration_seconds)
            statistics["terminated_matches" if worlds.bridge_scenario is not None else "terminated_duels"] = endings
            if "bridge_events" in rollout:
                statistics.update(rollout["bridge_events"])
            if retained_snapshots:
                statistics["snapshots"] = retained_snapshots
            if device.type == "cuda":
                statistics["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                statistics["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
            if stage_complete:
                if stage_index + 1 == len(plan["stages"]):
                    completed = True
                else:
                    stage_index += 1
                    next_stage = plan["stages"][stage_index]
                    statistics["curriculum_boundary"] = {"reset_worlds": options.envs, "next_stage": next_stage["name"]}
                    statistics["next_stage_index"] = stage_index
                    recreate = resident is not None or requires_new_worlds(stage["scenario"], next_stage["scenario"])
                    if recreate:
                        worlds.close()
                        worlds = SampledWorlds(next_stage["scenario"], plan["policy"], options.envs, options.device,
                            options.library, options.max_ticks, plan["seed"] + stage_index)
                        worlds.configure(next_stage)
                    else:
                        worlds.configure(next_stage)
                        worlds.reset()
                    stage = next_stage
                    pool.configure(stage["opponents"], stage["controls"])
                    if resident is not None:
                        behavior_events = bool(plugin and requirements.events and worlds.bridge_scenario is None)
                        bridge_events = bool(plugin and worlds.bridge_scenario is not None and
                                             requirements.events & (BRIDGE_EVENTS - {
                                                 "bridge_scored", "bridge_opponent_scored"}))
                        resident = ResidentCollector(worlds, pool, plan["seed"] + stage_index, descriptor,
                                                     behavior_events, bridge_events)
                        observations = resident.observations
                    else:
                        observations = worlds.observe()
                        pool.reset(np.ones(options.envs, dtype=bool))
                        episode_start = np.ones(options.envs, dtype=bool)
                    progress = {"updates": 0, "episodes": 0, "transitions": 0}
                    evaluations = {}
                    for rule in stage.get("snapshots", []):
                        if rule.get("at_updates") == 0:
                            statistics.setdefault("snapshots", []).append(save_snapshot(rule, update, 0))
            statistics["completed_curriculum"] = completed
            statistics["elapsed_seconds"] = saved.get("elapsed_seconds", 0.0) + time.perf_counter() - run_started
            print(json.dumps(statistics, allow_nan=False))
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(statistics, allow_nan=False) + "\n")
            if analytics_request is not None:
                try:
                    finish_analytics_request(output, analytics_request["request_id"], "completed",
                                             update=update, stage=statistics["stage"],
                                             profile=rollout["collection_profile"],
                                             optimization_profile=statistics["optimization_profile"])
                except (OSError, ValueError) as error:
                    print(f"Dashboard analytics request could not be completed: {error}")
            if update % options.save_every == 0 or update == base_update + options.updates or completed:
                scenario = worlds.episode_scenario(0)
                manifest = research_metadata(worlds.groups[0][1], options.hidden_dim, plan["learner"], worlds.bridge_scenario)
                if "model" in plan:
                    manifest["model"] = deepcopy(architecture)
                if descriptor is not None:
                    manifest["bridge_observation"] = deepcopy(descriptor)
                manifest.update(schema=plan["policy"], contract=plan["policy"], environment=scenario, scenario=scenario,
                                rollout_backend=rollout_backend,
                                learner="opponent_pool", controls=stage["controls"],
                                experiment=deployment_summary(plan, stage, stage_index))
                research = {"plan": plan, "plan_hash": plan_hash(plan), "stage_index": stage_index,
                            "progress": progress, "completed": completed, "evaluations": evaluations,
                            "sampler": worlds.sampler.state_dict(), "pool": pool.state_dict(),
                            "world_count": options.envs, "rollout_steps": options.rollout_steps,
                            "max_ticks_override": options.max_ticks,
                            "resume_mode": "fresh_episodes",
                            "rollout_backend": rollout_backend,
                            "episode_history": list(worlds.episode_metrics.history),
                            "elapsed_seconds": saved.get("elapsed_seconds", 0.0) + time.perf_counter() - run_started}
                if migration is not None:
                    research["migration"] = deepcopy(migration)
                if resident is not None:
                    research["resident_rng"] = resident.pool.state_dict()
                    research["resident_episodes"] = resident.environment.cuda_reset_episodes()
                elif worlds.bridge_scenario is not None:
                    research["bridge_episodes"] = worlds.bridge_reset_episodes()
                temporary = output / "latest.tmp"
                record = {"format": "minecraft_sim_agent_training" if plugin else "minecraft_sim_ppo",
                    "version": 1, "metadata": manifest,
                    "model": model.state_dict(), "config": config,
                    "update": update, "samples": samples, "completed_rounds": rounds, "research": research,
                    "rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state() if device.type == "cuda" else None}
                if plugin:
                    record.update(trainer_identity=trainer_identity, trainer=trainer.state_dict())
                    if actor_streams is not None:
                        record["actor_rngs"] = actor_streams.state_dict()
                    else:
                        record["actor_rng_mode"] = "resident-batched-v1"
                else:
                    record["optimizer"] = optimizer.state_dict()
                torch.save(record, temporary)
                temporary.replace(output / "latest.pt")
                checkpoint_dir = output / "checkpoints"
                checkpoint_dir.mkdir(exist_ok=True)
                checkpoint = checkpoint_dir / f"update-{update:08d}.pt"
                suffix = 1
                while checkpoint.exists():
                    checkpoint = checkpoint_dir / f"update-{update:08d}-{suffix:03d}.pt"
                    suffix += 1
                checkpoint_temporary = checkpoint.with_suffix(".tmp")
                shutil.copyfile(output / "latest.pt", checkpoint_temporary)
                checkpoint_temporary.replace(checkpoint)
            if completed:
                break
        print(f"Checkpoint: {output / 'latest.pt'}")
        return 0
    finally:
        worlds.close()
