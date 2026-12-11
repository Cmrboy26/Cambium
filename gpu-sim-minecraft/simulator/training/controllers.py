"""Batched, checkpointable opponents over semantic policy descriptors.

``act(obs, indices)`` addresses actor slots in a fixed-size controller pool.
Without indices, rows address slots 0..N-1; ``reset`` always takes a full-pool
boolean mask. Custom ``module:factory`` imports execute trusted Python code.

Builtins: stationary_target accepts no options. basic_melee accepts
attack_interval (13), melee_distance (3 blocks), strafe (False),
strafe_interval (20 ticks), sprint (False), shield (False), and optional
axe_slot/sword_slot (explicit loadout slots, supplied together). Equipment
behaviors require their relevant observations and controls, never guessed slots.
stationary_melee retains aim/attacks/equipment without locomotion options.
random_walk accepts change_interval (20 ticks), wall_margin (1.25 blocks) and
sneak (False), using yaw/world rays and independent checkpointed RNG streams
per actor.
bridge_fixed_lane accepts jump, sprint, sneak, place_blocks and attack_nearby
booleans (False by default), with explicit block_slot and sword_slot for the
corresponding behaviors. It follows the initial north/south spawn heading
without position-aware navigation.
tactical_melee accepts basic_melee options plus style: evasive, aggressive or
patient. These vary retreat/pressure/charge-based movement, not just timing.
Checkpoint files are trusted standalone policy archives, loaded with weights_only.
Both shared-policy and opponent-pool checkpoints retain saved fixed controls.
Self-play uses the bound learner's rollout-frozen weights and its own sampling RNG.
"""

from copy import deepcopy
import hashlib
import importlib
import io
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Protocol, runtime_checkable

import numpy as np

from simulator.training.contract import (BRIDGE_V2_ON_V3, fingerprint, from_legacy, observation_width,
                                         reject_structured_bridge_checkpoint, validate_contract)

if TYPE_CHECKING:
    import torch


@runtime_checkable
class Controller(Protocol):
    def act(self, observations: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray: ...

    def reset(self, mask: np.ndarray) -> None: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...

    @property
    def describe(self) -> dict[str, Any]: ...

    @property
    def provenance(self) -> dict[str, Any]: ...


ControllerFactory = Callable[..., Controller]
CONTROLLER_REGISTRY: dict[str, ControllerFactory] = {}


def register_controller(name: str, factory: ControllerFactory) -> None:
    """Register a trusted factory(contract=..., count=..., seed=..., options=...)."""
    if not isinstance(name, str) or not name or ":" in name:
        raise ValueError("Controller name must be nonempty and cannot contain ':'")
    if not callable(factory):
        raise ValueError("Controller factory must be callable")
    if name in CONTROLLER_REGISTRY:
        raise ValueError(f"Controller already registered: {name}")
    CONTROLLER_REGISTRY[name] = factory


def _contract(value):
    if isinstance(value, dict) and value.get("format") == "minecraft_sim_policy":
        return validate_contract(value)
    # Legacy preset identities must be exact; an arbitrary old layout is unsafe.
    from simulator.training.environment import SCHEMAS

    if not any(value == candidate for candidate in SCHEMAS.values()):
        raise ValueError("Unsupported legacy policy schema")
    return from_legacy(value)


def _integer(value, name, minimum=1, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be an integer >= {minimum}"
                         + (f" and <= {maximum}" if maximum is not None else ""))
    return value


def _options(options, allowed):
    if not isinstance(options, dict) or set(options) - set(allowed):
        raise ValueError(f"Unknown or invalid controller options; allowed: {sorted(allowed)}")
    return deepcopy(options)


def _boolean(options, name, default=False):
    value = options.get(name, default)
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean")
    return value


def checkpoint_sha256(path) -> str:
    """Hash the bytes a resolved opponent plan intends to load."""
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() if hasattr(hashlib, "file_digest") \
            else hashlib.sha256(source.read()).hexdigest()


class _BatchedController:
    def __init__(self, contract, count, seed):
        self.contract = _contract(contract)
        self.count = _integer(count, "count")
        self.seed = _integer(seed, "seed", 0, 2**63 - 1)
        self.contract_hash = fingerprint(self.contract)
        self._description = {"contract_hash": self.contract_hash, "count": count, "seed": seed}

    @property
    def describe(self):
        return deepcopy(self._description)

    @property
    def provenance(self):
        return self.describe

    def _batch(self, observations, indices):
        if (not isinstance(observations, np.ndarray) or observations.ndim != 2
                or observations.shape[1] != self.contract["observation_dim"]
                or len(observations) > self.count or observations.dtype.kind not in "fiu"
                or not np.isfinite(observations).all()):
            raise ValueError(f"Expected finite numeric observations [N,{self.contract['observation_dim']}]"
                             f" with N <= {self.count}")
        size = len(observations)
        if indices is None:
            indices = np.arange(size)
        else:
            indices = np.asarray(indices)
            if (indices.shape != (size,) or indices.dtype.kind not in "iu"
                    or (indices < 0).any() or (indices >= self.count).any()
                    or len(np.unique(indices)) != size):
                raise ValueError("indices must be unique integer actor slots matching the batch")
        return observations, indices

    def _mask(self, mask):
        mask = np.asarray(mask)
        if mask.shape != (self.count,) or mask.dtype != np.bool_:
            raise ValueError(f"reset mask must be boolean with shape [{self.count}]")
        return mask

    def reset(self, mask):
        self._mask(mask)

    def state_dict(self):
        return {"version": 1, "provenance": self.provenance}

    def _state(self, state, keys):
        if (not isinstance(state, dict) or set(state) != {"version", "provenance", *keys}
                or type(state["version"]) is not int or state["version"] != 1
                or state["provenance"] != self.provenance):
            raise ValueError("Controller state is incompatible with this controller")

    def load_state_dict(self, state):
        self._state(state, ())


class StationaryTargetController(_BatchedController):
    def __init__(self, contract, count, seed=1, options=None):
        super().__init__(contract, count, seed)
        self.options = _options({} if options is None else options, ())
        self._description.update(type="scripted", controller="stationary_target", options=self.options)
        self._heads = {head["name"]: (index, head["values"])
                       for index, head in enumerate(self.contract["actions"])}
        self._features = {}
        offset = 0
        for observation in self.contract["observations"]:
            if observation["scale"] != 0:
                self._features.setdefault(observation["feature"], (offset, observation))
            offset += observation_width(observation)
        neutral = []
        for name, (_, values) in self._heads.items():
            if name == "movement":
                if "neutral" not in values:
                    raise ValueError("Stationary controls require a neutral movement choice")
                neutral.append(values.index("neutral"))
            elif name in ("yaw", "pitch", "weapon"):
                neutral.append(min(range(len(values)), key=lambda index: abs(values[index])))
            else:
                neutral.append(values.index(False) if False in values else 0)
        self._neutral = np.asarray(neutral, dtype=np.int64)

    def _require_feature(self, name):
        if name not in self._features:
            raise ValueError(f"{self._description['controller']} requires a nonzero-scale feature: {name}")

    def _require_choice(self, name, value):
        if name not in self._heads or value not in self._heads[name][1]:
            raise ValueError(f"{self._description['controller']} requires action {name} with choice {value!r}")

    def _feature(self, observations, name):
        index, descriptor = self._features[name]
        if descriptor.get("encoding") == "one_hot":
            values = observations[:, index:index + observation_width(descriptor)] / descriptor["scale"]
            if (not np.isclose(values.sum(axis=1), 1).all()
                    or not (np.isclose(values, 0) | np.isclose(values, 1)).all()):
                raise ValueError(f"Cannot recover required controller feature {name} from one_hot inputs")
            return np.asarray(descriptor["categories"], dtype=np.float64)[values.argmax(axis=1)]
        return observations[:, index].astype(np.float64) / descriptor["scale"]

    def _set(self, actions, name, values):
        if name in self._heads:
            column, choices = self._heads[name]
            for index, choice in enumerate(choices):
                actions[np.asarray(values) == choice, column] = index

    def act(self, observations, indices=None):
        observations, _ = self._batch(observations, indices)
        return np.tile(self._neutral, (len(observations), 1))


class BridgeFixedLaneController(StationaryTargetController):
    def __init__(self, contract, count, seed=1, options=None):
        options = _options({} if options is None else options,
                   ("jump", "sprint", "sneak", "place_blocks", "block_slot", "attack_nearby", "sword_slot"))
        super().__init__(contract, count, seed)
        self.options = options
        self._description.update(controller="bridge_fixed_lane", options=options)
        self.jump = _boolean(options, "jump")
        self.sprint = _boolean(options, "sprint")
        self.sneak = _boolean(options, "sneak")
        self.place_blocks = _boolean(options, "place_blocks")
        self.attack_nearby = _boolean(options, "attack_nearby")
        self.block_slot = None
        if self.place_blocks:
            self.block_slot = _integer(options.get("block_slot"), "block_slot", 0, 8)
            self._require_feature("self.pitch_fraction")
            pitch_descriptor = self._features["self.pitch_fraction"][1]
            if "clip" in pitch_descriptor and (pitch_descriptor["clip"][0] > -1 or pitch_descriptor["clip"][1] < 1):
                raise ValueError("bridge_fixed_lane requires unclipped self.pitch_fraction")
            self._require_choice("weapon", self.block_slot)
            self._require_choice("use_item", True)
            if "pitch" not in self._heads or not any(choice > 0 for choice in self._heads["pitch"][1]):
                raise ValueError("bridge_fixed_lane block placement requires a positive pitch choice")
        elif "block_slot" in options:
            raise ValueError("block_slot requires place_blocks")
        self.sword_slot = None
        if self.attack_nearby:
            if not self.place_blocks:
                raise ValueError("attack_nearby requires place_blocks")
            self.sword_slot = _integer(options.get("sword_slot"), "sword_slot", 0, 8)
            if self.sword_slot == self.block_slot:
                raise ValueError("sword_slot and block_slot must differ")
            for name in ("opponent.alive", "relative.x", "relative.z", "target.distance_fraction",
                         "target.yaw_error", "target.pitch_error", "self.weapon_slot"):
                self._require_feature(name)
                descriptor = self._features[name][1]
                if descriptor.get("encoding", "scalar") != "scalar" or "clip" in descriptor:
                    raise ValueError(f"bridge_fixed_lane attack_nearby requires an unclipped scalar {name}")
            self._require_choice("weapon", self.sword_slot)
            self._require_choice("attack", True)
            if not any(choice < 0 for choice in self._heads["pitch"][1]):
                raise ValueError("bridge_fixed_lane attack_nearby requires a negative pitch choice")
            self._attack_cooldowns = np.zeros(self.count, dtype=np.int64)
        elif "sword_slot" in options:
            raise ValueError("sword_slot requires attack_nearby")
        self._require_feature("self.yaw_fraction")
        yaw_descriptor = self._features["self.yaw_fraction"][1]
        if "clip" in yaw_descriptor and (yaw_descriptor["clip"][0] > -1 or yaw_descriptor["clip"][1] < 1):
            raise ValueError("bridge_fixed_lane requires unclipped self.yaw_fraction")
        for choice in ("neutral", "forward"):
            self._require_choice("movement", choice)
        self._require_choice("yaw", 0)
        yaw_choices = self._heads["yaw"][1]
        if not any(-2 <= choice < 0 for choice in yaw_choices) or not any(0 < choice <= 2 for choice in yaw_choices):
            raise ValueError("bridge_fixed_lane requires positive and negative yaw choices of at most 2 degrees")
        for name in ("pitch", "weapon"):
            if name in self._heads:
                self._require_choice(name, 0)
        for name in ("attack", "jump", "sprint", "sneak", "shield", "use_item"):
            if name in self._heads:
                self._require_choice(name, False)
        for name in ("jump", "sprint", "sneak"):
            if getattr(self, name):
                self._require_choice(name, True)
        self._directions = np.full(self.count, -1, dtype=np.int64)

    def act(self, observations, indices=None):
        observations, indices = self._batch(observations, indices)
        actions = np.tile(self._neutral, (len(observations), 1))
        yaw = ((self._feature(observations, "self.yaw_fraction") * 180 + 180) % 360) - 180
        directions = self._directions[indices].copy()
        uninitialized = directions == -1
        distance_from_spawn_heading = np.minimum(np.abs(yaw), 180 - np.abs(yaw))
        if np.any(uninitialized & (distance_from_spawn_heading >= 45)):
            raise ValueError("bridge_fixed_lane requires a north/south spawn-facing yaw")
        directions[uninitialized] = (np.abs(yaw[uninitialized]) > 90).astype(np.int64)
        self._directions[indices] = directions
        error = ((directions * 180 - yaw + 180) % 360) - 180
        column, choices = self._heads["yaw"]
        actions[:, column] = np.abs(error[:, None] - np.asarray(choices)).argmin(axis=1)
        self._set(actions, "movement", np.where(np.abs(error) <= 1, "forward", "neutral"))
        for name in ("jump", "sprint", "sneak"):
            if getattr(self, name):
                self._set(actions, name, np.ones(len(observations), dtype=bool))
        if self.place_blocks:
            pitch = self._feature(observations, "self.pitch_fraction") * 90
            column, choices = self._heads["pitch"]
            actions[:, column] = np.abs((90 - pitch)[:, None] - np.asarray(choices)).argmin(axis=1)
            self._set(actions, "weapon", np.full(len(observations), self.block_slot))
            self._set(actions, "use_item", np.ones(len(observations), dtype=bool))
        if self.attack_nearby:
            distance = self._feature(observations, "target.distance_fraction") * 10
            forward = self._feature(observations, "relative.z") * np.where(directions == 0, 1, -1)
            nearby = ((self._feature(observations, "opponent.alive") >= 0.5) & (forward > 0)
                      & (np.abs(self._feature(observations, "relative.x")) <= 0.15) & (distance <= 4))
            yaw_error = self._feature(observations, "target.yaw_error") * 180
            pitch_error = self._feature(observations, "target.pitch_error") * 90
            for name, aim_error in (("yaw", yaw_error), ("pitch", pitch_error)):
                column, choices = self._heads[name]
                actions[nearby, column] = np.abs(aim_error[nearby, None] - np.asarray(choices)).argmin(axis=1)
            movement_column, movement_choices = self._heads["movement"]
            actions[nearby, movement_column] = movement_choices.index("neutral")
            for name in ("jump", "sprint", "use_item"):
                if name in self._heads:
                    column, choices = self._heads[name]
                    actions[nearby, column] = choices.index(False)
            self._set(actions, "weapon", np.where(nearby, self.sword_slot, self.block_slot))
            cooldowns = self._attack_cooldowns[indices]
            attack = (nearby & (distance <= 3) & (np.abs(yaw_error) <= 5) & (np.abs(pitch_error) <= 5)
                      & (self._feature(observations, "self.weapon_slot") == self.sword_slot) & (cooldowns == 0))
            self._set(actions, "attack", attack)
            self._attack_cooldowns[indices] = np.where(attack, 12, np.maximum(cooldowns - 1, 0))
        return actions

    def reset(self, mask):
        mask = self._mask(mask)
        self._directions[mask] = -1
        if self.attack_nearby:
            self._attack_cooldowns[mask] = 0

    def state_dict(self):
        state = {**super().state_dict(), "directions": self._directions.tolist()}
        if self.attack_nearby:
            state["attack_cooldowns"] = self._attack_cooldowns.tolist()
        return state

    def load_state_dict(self, state):
        self._state(state, ("directions", "attack_cooldowns") if self.attack_nearby else ("directions",))
        directions = state["directions"]
        if (not isinstance(directions, list) or len(directions) != self.count
                or any(type(direction) is not int or direction not in (-1, 0, 1) for direction in directions)):
            raise ValueError("Invalid per-actor bridge_fixed_lane directions")
        if self.attack_nearby:
            cooldowns = state["attack_cooldowns"]
            if (not isinstance(cooldowns, list) or len(cooldowns) != self.count
                    or any(type(cooldown) is not int or not 0 <= cooldown <= 12 for cooldown in cooldowns)):
                raise ValueError("Invalid per-actor bridge_fixed_lane attack cooldowns")
            self._attack_cooldowns[:] = cooldowns
        self._directions[:] = directions


class BasicMeleeController(StationaryTargetController):
    def __init__(self, contract, count, seed=1, options=None):
        options = _options({} if options is None else options,
                           ("attack_interval", "melee_distance", "strafe", "strafe_interval",
                            "sprint", "shield", "axe_slot", "sword_slot"))
        super().__init__(contract, count, seed)
        self.options = options
        self._description.update(controller="basic_melee", options=options)
        self.attack_interval = _integer(options.get("attack_interval", 13), "attack_interval", 1, 1_000_000)
        self.strafe_interval = _integer(options.get("strafe_interval", 20), "strafe_interval", 1, 1_000_000)
        self.melee_distance = options.get("melee_distance", 3.0)
        if (type(self.melee_distance) not in (int, float) or not math.isfinite(self.melee_distance)
                or not 0 < self.melee_distance < 10):
            raise ValueError("melee_distance must be finite and strictly between 0 and 10 blocks")
        self.strafe = _boolean(options, "strafe")
        self.sprint = _boolean(options, "sprint")
        self.shield = _boolean(options, "shield")
        for feature in ("target.distance_fraction", "target.yaw_error", "target.pitch_error"):
            self._require_feature(feature)
        if "movement" in self._heads:
            self._require_choice("movement", "forward")
        if self.strafe:
            for choice in ("left", "right", "forward_left", "forward_right"):
                self._require_choice("movement", choice)
        if self.sprint:
            self._require_choice("sprint", True)
        if self.shield:
            self._require_choice("shield", True)
            self._require_choice("shield", False)
            self._require_feature("self.shield_using")
            self._require_feature("self.shield_disabled")
            self._require_feature("self.attack_charge")
        self.axe_slot = options.get("axe_slot")
        self.sword_slot = options.get("sword_slot")
        if "axe_slot" in options or "sword_slot" in options:
            for name, slot in (("axe_slot", self.axe_slot), ("sword_slot", self.sword_slot)):
                _integer(slot, name, 0, 8)
                self._require_choice("weapon", slot)
            if self.axe_slot == self.sword_slot:
                raise ValueError("axe_slot and sword_slot must differ")
            self._require_feature("opponent.shield_using")
            self._require_feature("opponent.shield_disabled_observed")
        self._ticks = np.zeros(self.count, dtype=np.int64)

    def act(self, observations, indices=None):
        observations, indices = self._batch(observations, indices)
        actions = np.tile(self._neutral, (len(observations), 1))
        distance = self._feature(observations, "target.distance_fraction") * 10.0
        near = (distance <= self.melee_distance) | np.isclose(
            distance, self.melee_distance, rtol=1e-7, atol=0)
        ticks = self._ticks[indices]
        attack = near & (ticks % self.attack_interval == 0)
        if self.shield:
            attack &= self._feature(observations, "self.shield_using") < 0.5
        for name, degrees in (("yaw", 180.0), ("pitch", 90.0)):
            if name in self._heads:
                column, choices = self._heads[name]
                error = self._feature(observations, f"target.{name}_error") * degrees
                actions[:, column] = np.abs(error[:, None] - np.asarray(choices)).argmin(axis=1)
        movement = np.where(near, "neutral", "forward")
        if self.strafe:
            right = (ticks // self.strafe_interval) % 2 == 0
            movement = np.where(near, np.where(right, "right", "left"),
                                np.where(right, "forward_right", "forward_left"))
        self._set(actions, "movement", movement)
        self._set(actions, "attack", attack)
        if self.sprint:
            self._set(actions, "sprint", ~near)
        if self.shield:
            # Releasing an active shield consumes that tick's attack in the simulator.
            release_ahead = (ticks + 1) % self.attack_interval == 0
            use = (near & ~attack & ~release_ahead
                   & (self._feature(observations, "self.attack_charge") < 1)
                   & (self._feature(observations, "self.shield_disabled") < 0.5))
            if "self.has_shield" in self._features:
                use &= self._feature(observations, "self.has_shield") >= 0.5
            self._set(actions, "shield", use)
        if self.axe_slot is not None:
            blocked = ((self._feature(observations, "opponent.shield_using") >= 0.5)
                       & (self._feature(observations, "opponent.shield_disabled_observed") < 0.5))
            slot_present = f"self.weapon_slot_{self.axe_slot}.present"
            if slot_present in self._features:
                blocked &= self._feature(observations, slot_present) >= 0.5
            self._set(actions, "weapon", np.where(blocked, self.axe_slot, self.sword_slot))
        self._ticks[indices] = (ticks + 1) % math.lcm(self.attack_interval, 2 * self.strafe_interval)
        return actions

    def reset(self, mask):
        self._ticks[self._mask(mask)] = 0

    def state_dict(self):
        return {**super().state_dict(), "ticks": self._ticks.tolist()}

    def load_state_dict(self, state):
        self._state(state, ("ticks",))
        ticks = state["ticks"]
        period = math.lcm(self.attack_interval, 2 * self.strafe_interval)
        if (not isinstance(ticks, list) or len(ticks) != self.count
                or any(type(tick) is not int or not 0 <= tick < period for tick in ticks)):
            raise ValueError("Invalid per-actor controller ticks")
        self._ticks[:] = ticks


class StationaryMeleeController(BasicMeleeController):
    def __init__(self, contract, count, seed=1, options=None):
        options = _options({} if options is None else options,
                           ("attack_interval", "melee_distance", "shield", "axe_slot", "sword_slot"))
        super().__init__(contract, count, seed, options)
        self._description.update(controller="stationary_melee")

    def act(self, observations, indices=None):
        actions = super().act(observations, indices)
        self._set(actions, "movement", np.full(len(actions), "neutral"))
        return actions


class TacticalMeleeController(BasicMeleeController):
    def __init__(self, contract, count, seed=1, options=None):
        options = deepcopy({} if options is None else options)
        if not isinstance(options, dict):
            raise ValueError("Tactical controller options must be an object")
        self.style = options.pop("style", "evasive")
        if self.style not in ("evasive", "aggressive", "patient"):
            raise ValueError("Tactical style must be evasive, aggressive or patient")
        super().__init__(contract, count, seed, options)
        self.options = {**options, "style": self.style}
        self._description.update(controller="tactical_melee", options=self.options)
        if self.style != "aggressive":
            for movement in ("backward", "left", "right"):
                self._require_choice("movement", movement)
        if self.style == "patient":
            self._require_feature("self.attack_charge")
            if "attack" in self._heads:
                self._require_choice("attack", False)

    def act(self, observations, indices=None):
        observations, indices = self._batch(observations, indices)
        ticks = self._ticks[indices].copy()
        actions = super().act(observations, indices)
        distance = self._feature(observations, "target.distance_fraction") * 10
        near = distance <= self.melee_distance
        lateral = np.where((ticks // self.strafe_interval) % 2 == 0, "left", "right")
        if self.style == "aggressive":
            movement = np.full(len(actions), "forward")
            if self.sprint:
                self._set(actions, "sprint", np.ones(len(actions), dtype=bool))
            self._set(actions, "jump", near & (ticks % self.attack_interval == 0))
        elif self.style == "evasive":
            movement = np.where(distance < self.melee_distance - 0.3, "backward",
                                np.where(distance > self.melee_distance + 0.8, "forward", lateral))
        else:
            charged = self._feature(observations, "self.attack_charge") >= 0.95
            movement = np.where(charged, np.where(near, lateral, "forward"), "backward")
            if "attack" in self._heads:
                column, choices = self._heads["attack"]
                actions[~charged, column] = choices.index(False)
        self._set(actions, "movement", movement)
        return actions


class RandomWalkController(StationaryTargetController):
    def __init__(self, contract, count, seed=1, options=None):
        super().__init__(contract, count, seed)
        self.options = _options(
            {} if options is None else options,
            ("change_interval", "wall_margin", "sneak"),
        )
        self._description.update(controller="random_walk", options=self.options)
        self.change_interval = _integer(self.options.get("change_interval", 20), "change_interval", 1, 1_000_000)
        self.wall_margin = self.options.get("wall_margin", 1.25)
        self.sneak = _boolean(self.options, "sneak")
        if (type(self.wall_margin) not in (int, float) or not math.isfinite(self.wall_margin)
                or not 0 < self.wall_margin < 10):
            raise ValueError("wall_margin must be finite and strictly between 0 and 10 blocks")
        self._movements = ("forward", "forward_right", "right", "backward_right",
                           "backward", "backward_left", "left", "forward_left")
        for movement in self._movements:
            self._require_choice("movement", movement)
        self._require_feature("self.yaw_fraction")
        for angle in range(0, 360, 45):
            self._require_feature(f"arena.ray_world_{angle}")
        for name in ("attack", "jump", "sprint", "shield"):
            if name in self._heads:
                self._require_choice(name, False)
        if "sneak" in self._heads:
            self._require_choice("sneak", False)
        if self.sneak:
            self._require_choice("sneak", True)
        self._directions = np.zeros(self.count, dtype=np.int64)
        self._remaining = np.zeros(self.count, dtype=np.int64)
        self._generators = [np.random.default_rng(np.random.SeedSequence([self.seed, actor]))
                            for actor in range(self.count)]

    def act(self, observations, indices=None):
        observations, indices = self._batch(observations, indices)
        actions = np.tile(self._neutral, (len(observations), 1))
        rays = np.column_stack([self._feature(observations, f"arena.ray_world_{angle}")
                                for angle in range(0, 360, 45)]) * 50
        yaw = self._feature(observations, "self.yaw_fraction") * 180
        offsets = np.array([0, -45, -90, -135, 180, 135, 90, 45])
        ray_indices = (np.floor((yaw[:, None] + offsets) / 45 + 0.5).astype(np.int64) % 8)
        clearances = np.take_along_axis(rays, ray_indices, axis=1)
        for row, actor in enumerate(indices):
            if self._remaining[actor] == 0 or clearances[row, self._directions[actor]] < self.wall_margin:
                choices = np.flatnonzero(clearances[row] >= self.wall_margin)
                self._directions[actor] = (self._generators[actor].choice(choices) if len(choices)
                                           else clearances[row].argmax())
                self._remaining[actor] = self.change_interval
            self._remaining[actor] -= 1
        self._set(actions, "movement", np.asarray(self._movements)[self._directions[indices]])
        if self.sneak:
            self._set(actions, "sneak", np.ones(len(actions), dtype=bool))
        return actions

    def reset(self, mask):
        selected = self._mask(mask)
        self._directions[selected] = 0
        self._remaining[selected] = 0

    def state_dict(self):
        return {**super().state_dict(), "directions": self._directions.tolist(),
                "remaining": self._remaining.tolist(),
                "generators": [deepcopy(generator.bit_generator.state) for generator in self._generators]}

    def load_state_dict(self, state):
        self._state(state, ("directions", "remaining", "generators"))
        for name, maximum in (("directions", 8), ("remaining", self.change_interval)):
            values = state[name]
            if (not isinstance(values, list) or len(values) != self.count
                    or any(type(value) is not int or not 0 <= value < maximum for value in values)):
                raise ValueError(f"Invalid per-actor random_walk {name}")
        if not isinstance(state["generators"], list) or len(state["generators"]) != self.count:
            raise ValueError("Invalid random_walk generators")
        generators = [np.random.default_rng() for _ in range(self.count)]
        try:
            for generator, saved in zip(generators, state["generators"]):
                generator.bit_generator.state = deepcopy(saved)
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError("Invalid random_walk generator state") from error
        self._directions[:] = state["directions"]
        self._remaining[:] = state["remaining"]
        self._generators = generators


# Source: minecraft-26.3-src/net/minecraft/world/item/BowItem.java, releaseUsing;
# minecraft-26.3-src/net/minecraft/world/entity/projectile/arrow/AbstractArrow.java, getDefaultGravity.
# This fixed-speed lead/drop estimate is a controller heuristic, not projectile physics.
def _archer_target(relative_position, relative_velocity=None):
    target = np.asarray(relative_position, dtype=np.float64).copy()
    target[:, 1] -= 0.62
    velocity = (np.zeros_like(target) if relative_velocity is None
                else np.asarray(relative_velocity, dtype=np.float64))
    flight_time = np.clip(np.linalg.norm(target, axis=1) / 3.0, 0.0, 50.0 / 3.0)
    for _ in range(3):
        predicted = target + velocity * flight_time[:, None]
        predicted[:, 1] += 0.5 * 0.05 * flight_time**2
        flight_time = np.clip(np.linalg.norm(predicted, axis=1) / 3.0, 0.0, 50.0 / 3.0)
    return predicted


class ArcherController(StationaryTargetController):
    draw_ticks = 20

    def __init__(self, contract, count, seed=1, options=None):
        options = _options({} if options is None else options, ("bow_slot",))
        super().__init__(contract, count, seed)
        self.options = options
        self._description.update(controller="archer", options=options, draw_ticks=self.draw_ticks,
                                 aim="ballistic_prediction_heuristic")
        for feature in ("relative.x", "relative.y", "relative.z", "self.yaw_fraction",
                        "self.pitch_fraction", "self.bow_equipped", "self.arrow_count_fraction"):
            self._require_feature(feature)
        for name in ("yaw", "pitch"):
            if name not in self._heads or len(self._heads[name][1]) < 2:
                raise ValueError(f"archer requires at least two {name} choices")
        use_heads = [name for name in ("use_item", "shield") if name in self._heads]
        if len(use_heads) != 1:
            raise ValueError("archer requires use_item or legacy shield, but not both")
        self.use_head = use_heads[0]
        self._require_choice(self.use_head, True)
        self._require_choice(self.use_head, False)
        self.bow_slot = options.get("bow_slot")
        if "bow_slot" in options:
            _integer(self.bow_slot, "bow_slot", 0, 8)
            self._require_choice("weapon", self.bow_slot)
        velocity_features = tuple(f"relative.velocity.{axis}" for axis in "xyz")
        self._lead_features = velocity_features if all(name in self._features for name in velocity_features) else None
        self._draw_ticks = np.zeros(self.count, dtype=np.int64)

    def act(self, observations, indices=None):
        observations, indices = self._batch(observations, indices)
        actions = np.tile(self._neutral, (len(observations), 1))
        if not len(observations):
            return actions
        equipped = self._feature(observations, "self.bow_equipped") >= 0.5
        has_arrows = self._feature(observations, "self.arrow_count_fraction") > 0
        eligible = equipped & has_arrows
        ticks = self._draw_ticks[indices]
        self._set(actions, self.use_head, eligible & (ticks < self.draw_ticks))
        if self.bow_slot is not None:
            self._set(actions, "weapon", np.full(len(actions), self.bow_slot))

        rows = np.flatnonzero(eligible)
        if len(rows):
            relative_position = np.column_stack([
                self._feature(observations, f"relative.{axis}")[rows] * 10.0 for axis in "xyz"
            ])
            relative_velocity = (None if self._lead_features is None else np.column_stack([
                self._feature(observations, name)[rows] for name in self._lead_features
            ]))
            # Minecraft 26.3 source anchors: BowItem.java (charge/release),
            # Projectile.java (launch direction and inherited motion), and AbstractArrow.java (gravity).
            # This lead/drop estimate is a controller heuristic, not projectile physics.
            aim = _archer_target(relative_position, relative_velocity)
            target_yaw = np.degrees(np.arctan2(-aim[:, 0], aim[:, 2]))
            target_pitch = np.degrees(np.arctan2(-aim[:, 1], np.hypot(aim[:, 0], aim[:, 2])))
            yaw_delta = ((target_yaw - self._feature(observations, "self.yaw_fraction")[rows] * 180.0 + 180.0)
                         % 360.0) - 180.0
            pitch_delta = target_pitch - self._feature(observations, "self.pitch_fraction")[rows] * 90.0
            for index, name, delta in ((rows, "yaw", yaw_delta), (rows, "pitch", pitch_delta)):
                column, choices = self._heads[name]
                actions[index, column] = np.abs(delta[:, None] - np.asarray(choices, dtype=np.float64)).argmin(axis=1)

        self._draw_ticks[indices] = np.where(eligible & (ticks < self.draw_ticks), ticks + 1, 0)
        return actions

    def reset(self, mask):
        self._draw_ticks[self._mask(mask)] = 0

    def state_dict(self):
        return {**super().state_dict(), "draw_ticks": self._draw_ticks.tolist()}

    def load_state_dict(self, state):
        self._state(state, ("draw_ticks",))
        ticks = state["draw_ticks"]
        if (not isinstance(ticks, list) or len(ticks) != self.count
                or any(type(tick) is not int or not 0 <= tick <= self.draw_ticks for tick in ticks)):
            raise ValueError("Invalid per-actor archer draw ticks")
        self._draw_ticks[:] = ticks


class _PolicyController(_BatchedController):
    model: "torch.nn.Module"
    device: "torch.device"
    deterministic: bool
    _fixed: dict[str, int]
    _generator: "torch.Generator"

    def _policy_batch(self, observations, indices):
        from simulator.training.models import bridge_model_descriptor
        from simulator.training.contract import validate_bridge_observation_descriptor

        if bridge_model_descriptor(self.model) is None:
            return self._batch(observations, indices)
        if validate_bridge_observation_descriptor(self.model.descriptor) != self._description.get("bridge_observation"):
            raise ValueError("Structured Bridge self-play model descriptor differs")
        if not isinstance(observations, dict) or set(observations) != {"scalar", "match", "voxels"}:
            raise ValueError("Structured Bridge policy requires scalar, match and voxel observations")
        scalar, indices = self._batch(observations["scalar"], indices)
        match, voxels = observations["match"], observations["voxels"]
        if (scalar.dtype != np.float32 or not isinstance(match, np.ndarray)
                or match.dtype != np.float32 or match.shape != (len(scalar), self.model.match_dim)
                or not np.isfinite(match).all() or not isinstance(voxels, np.ndarray)
                or voxels.dtype != np.uint8 or voxels.shape != (len(scalar), *self.model.descriptor["voxel_shape"])
                or (voxels >= self.model.descriptor["voxel_categories"]).any()):
            raise ValueError("Invalid structured Bridge observations")
        return observations, indices

    def act(self, observations, indices=None):
        import torch
        from simulator.training.models import AgentModelAdapter, actor_rng_for_generator

        observations, indices = self._policy_batch(observations, indices)
        if not len(indices):
            return np.empty((0, len(self.contract["actions"])), dtype=np.int64)
        with torch.inference_mode():
            inputs = ({name: torch.as_tensor(value.copy(), device=self.device)
                       for name, value in observations.items()} if isinstance(observations, dict)
                      else torch.as_tensor(np.array(observations, dtype=np.float32, copy=True), device=self.device))
            if not torch.stack([torch.isfinite(value).all()
                                for value in (inputs.values() if isinstance(inputs, dict) else (inputs,))]).all():
                raise ValueError("Observations are not finite at model precision")
            if isinstance(self.model, AgentModelAdapter):
                if isinstance(inputs, dict):
                    actions = []
                    for row, actor in enumerate(indices):
                        selected = {name: value[row:row + 1] for name, value in inputs.items()}
                        rng = actor_rng_for_generator(self._actor_generators[int(actor)])
                        actions.append(self.model.act(selected, deterministic=self.deterministic,
                                                      fixed=self._fixed, rng=rng))
                    return torch.cat(actions, dim=0).cpu().numpy()
                rng = actor_rng_for_generator(self._generator)
                return self.model.act(inputs, deterministic=self.deterministic,
                                      fixed=self._fixed, rng=rng).cpu().numpy()
            logits, _ = self.model(inputs)
            if not torch.stack([torch.isfinite(value).all() for value in logits.values()]).all():
                raise ValueError("Policy inference produced non-finite logits")
            stochastic_names = [name for name in self.contract["action_names"] if name not in self._fixed]
            uniforms = None
            if isinstance(inputs, dict) and not self.deterministic and stochastic_names:
                uniforms = torch.stack([torch.rand(len(stochastic_names), device=self.device,
                                                   generator=self._actor_generators[int(actor)])
                                        for actor in indices])
            stochastic_index = 0
            actions = []
            for name in self.contract["action_names"]:
                if name in self._fixed:
                    action = torch.full((len(indices),), self._fixed[name], dtype=torch.long, device=self.device)
                elif self.deterministic:
                    action = logits[name].argmax(-1)
                elif isinstance(inputs, dict):
                    probabilities = logits[name].softmax(-1)
                    action = (uniforms[:, stochastic_index:stochastic_index + 1] >=
                              probabilities.cumsum(dim=-1)).sum(dim=-1).clamp_max(probabilities.shape[-1] - 1)
                    stochastic_index += 1
                else:
                    action = torch.multinomial(logits[name].softmax(-1), 1, generator=self._generator).squeeze(-1)
                actions.append(action)
            return torch.stack(actions, dim=-1).cpu().numpy()

    def _rng_keys(self):
        return ("rng_state", "actor_rng_states") if hasattr(self, "_actor_generators") else ("rng_state",)

    def state_dict(self):
        state = {**super().state_dict(), "rng_state": self._generator.get_state().clone()}
        if hasattr(self, "_actor_generators"):
            state["actor_rng_states"] = [generator.get_state().clone() for generator in self._actor_generators]
        return state

    def load_state_dict(self, state):
        import torch

        self._state(state, self._rng_keys())
        value = state["rng_state"]
        if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 or value.ndim != 1:
            raise ValueError("Invalid controller RNG state")
        actor_states = state.get("actor_rng_states", [])
        if (hasattr(self, "_actor_generators") and (not isinstance(actor_states, list)
                or len(actor_states) != self.count or any(not isinstance(item, torch.Tensor)
                or item.dtype != torch.uint8 or item.ndim != 1 for item in actor_states))):
            raise ValueError("Invalid per-actor controller RNG states")
        try:
            self._generator.set_state(value.cpu())
            for generator, actor_state in zip(getattr(self, "_actor_generators", ()), actor_states, strict=True):
                generator.set_state(actor_state.cpu())
        except RuntimeError as error:
            raise ValueError("Invalid controller RNG state") from error


class SelfPlayController(_PolicyController):
    def __init__(self, learner, contract, count, device="cpu", seed=1, deterministic=False):
        import torch
        from simulator.training.models import bridge_model_descriptor, validate_agent_policy, validate_structured_model

        super().__init__(contract, count, seed)
        if learner is None:
            raise ValueError("Self-play requires the learner policy model")
        if type(deterministic) is not bool:
            raise ValueError("deterministic must be boolean")
        validate_agent_policy(learner, self.contract)
        if bridge_model_descriptor(learner) is not None:
            descriptor = validate_structured_model(learner, self.contract)
            self._description["bridge_observation"] = descriptor
        self.model = learner
        requested = torch.device(device)
        reference = next(learner.parameters(), None)
        if reference is None:
            reference = next(learner.buffers(), None)
        self.device = reference.device if reference is not None else requested
        if (requested.type != self.device.type
                or requested.index is not None and requested.index != self.device.index):
            raise ValueError("Self-play and learner devices must match")
        self.deterministic = deterministic
        self._fixed = {}
        self._generator = torch.Generator(device=self.device).manual_seed(self.seed)
        if "bridge_observation" in self._description:
            seeds = np.random.SeedSequence(self.seed).spawn(self.count)
            self._actor_generators = [torch.Generator(device=self.device).manual_seed(
                int(stream.generate_state(1, dtype=np.uint64)[0]) % 2**63) for stream in seeds]
        self._description.update(type="self_play", device=str(self.device), deterministic=deterministic)

    def set_controls(self, controls):
        from simulator.training.policies import fixed_indices

        self._fixed = fixed_indices(self.contract, controls)


class FrozenSelfPlayController(SelfPlayController):
    def __init__(self, learner, contract, count, device="cpu", seed=1, deterministic=False,
                 every_updates=100):
        super().__init__(learner, contract, count, device, seed, deterministic)
        self.every_updates = _integer(every_updates, "every_updates")
        self._description.update(type="frozen_self_play", every_updates=self.every_updates)
        self.latest_update = 0
        self.snapshot_updates = np.zeros(count, dtype=np.int64)
        self.model = deepcopy(learner).eval().requires_grad_(False)
        self.snapshots = {0: (self.model, {})}

    def capture(self, learner, update, controls, force=False):
        from simulator.training.models import bridge_model_descriptor, model_identity, validate_agent_policy

        from simulator.training.policies import fixed_indices

        _integer(update, "snapshot update", 0)
        if not force and (update <= self.latest_update or update % self.every_updates):
            return
        if bridge_model_descriptor(learner) != self._description.get("bridge_observation"):
            raise ValueError("Frozen self-play model descriptor differs")
        validate_agent_policy(learner, self.contract)
        if model_identity(learner) != model_identity(self.model):
            raise ValueError("Frozen self-play model architecture differs")
        fixed = fixed_indices(self.contract, controls)
        self.snapshots[update] = (deepcopy(learner).eval().requires_grad_(False), fixed)
        self.latest_update = update
        self._prune()

    def _prune(self):
        retained = set(self.snapshot_updates.tolist()) | {self.latest_update}
        self.snapshots = {update: value for update, value in self.snapshots.items() if update in retained}
        self.model = self.snapshots[self.latest_update][0]

    def reset(self, mask):
        self.snapshot_updates[self._mask(mask)] = self.latest_update
        self._prune()

    def act(self, observations, indices=None):
        observations, indices = self._policy_batch(observations, indices)
        actions = np.empty((len(indices), len(self.contract["actions"])), dtype=np.int64)
        for update in np.unique(self.snapshot_updates[indices]):
            selected = self.snapshot_updates[indices] == update
            self.model, self._fixed = self.snapshots[int(update)]
            selected_observations = ({name: value[selected] for name, value in observations.items()}
                                     if isinstance(observations, dict) else observations[selected])
            actions[selected] = super().act(selected_observations, indices[selected])
        return actions

    def copy_snapshot(self, source, update=None):
        from simulator.training.models import model_identity, validate_agent_policy

        if (not isinstance(source, FrozenSelfPlayController)
            or source.contract_hash != self.contract_hash
            or source._description.get("bridge_observation") != self._description.get("bridge_observation")):
            raise ValueError("Frozen self-play snapshot is incompatible")
        update = source.latest_update if update is None else update
        model, fixed = source.snapshots[update]
        validate_agent_policy(model, self.contract)
        if model_identity(model) != model_identity(self.model):
            raise ValueError("Frozen self-play model architecture differs")
        self.model = deepcopy(model).to(self.device).eval().requires_grad_(False)
        self.latest_update = update
        self.snapshot_updates[:] = update
        self.snapshots = {update: (self.model, fixed.copy())}

    def state_dict(self):
        return {**super().state_dict(), "latest_update": self.latest_update,
                "snapshot_updates": self.snapshot_updates.tolist(),
                "snapshots": {update: {"model": deepcopy(model.state_dict()), "fixed": fixed.copy()}
                              for update, (model, fixed) in self.snapshots.items()}}

    def load_state_dict(self, state):
        import torch

        self._state(state, (*self._rng_keys(), "latest_update", "snapshot_updates", "snapshots"))
        latest = _integer(state["latest_update"], "latest snapshot update", 0)
        assignments = state["snapshot_updates"]
        snapshots = state["snapshots"]
        if (not isinstance(assignments, list) or len(assignments) != self.count
                or any(type(update) is not int or update < 0 for update in assignments)
                or not isinstance(snapshots, dict) or latest not in snapshots
                or not set(assignments).issubset(snapshots)):
            raise ValueError("Invalid frozen self-play snapshots")
        restored = {}
        for update, saved in snapshots.items():
            _integer(update, "snapshot update", 0, latest)
            model = deepcopy(self.model)
            model.load_state_dict(saved["model"], strict=True)
            fixed = saved["fixed"]
            if (not all(torch.isfinite(parameter).all() for parameter in model.parameters())
                    or not isinstance(fixed, dict)
                    or any(name not in self.contract["action_names"] or type(index) is not int
                           or not 0 <= index < self.contract["action_sizes"][self.contract["action_names"].index(name)]
                           for name, index in fixed.items())):
                raise ValueError("Invalid frozen self-play policy")
            restored[update] = (model.eval().requires_grad_(False), fixed.copy())
        super().load_state_dict({key: state[key] for key in ("version", "provenance", *self._rng_keys())})
        self.latest_update, self.snapshots = latest, restored
        self.snapshot_updates[:] = assignments
        self.model = self.snapshots[latest][0]


class CheckpointController(_PolicyController):
    def __init__(self, path, contract, count, device="cpu", seed=1, deterministic=False,
                 expected_sha256=None, bridge_observation=None, observation_adapter=None):
        import torch
        from simulator.training.contract import bridge_observation_descriptor, validate_bridge_observation_descriptor
        from simulator.training.models import (AGENT_CHECKPOINT_FORMATS, checkpoint_model_descriptor, create_model,
                                               legacy_model_descriptor, load_inference_weights, validate_checkpoint_identity,
                                               validate_inference_checkpoint)
        from simulator.training.policies import fixed_indices

        super().__init__(contract, count, seed)
        if type(deterministic) is not bool:
            raise ValueError("deterministic must be boolean")
        self.path = Path(path).resolve()
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Checkpoint inference supports cpu or cuda")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA inference requested but unavailable")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
        data = self.path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.checkpoint_hash = self.sha256
        if expected_sha256 is not None and expected_sha256 != self.sha256:
            raise ValueError("Checkpoint SHA256 differs from the resolved plan")
        saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        metadata = validate_inference_checkpoint(saved)
        agent_format = saved["format"] in AGENT_CHECKPOINT_FORMATS
        if observation_adapter is not None and observation_adapter != BRIDGE_V2_ON_V3:
            raise ValueError("Unsupported checkpoint observation adapter")
        if (not isinstance(metadata, dict) or metadata.get("players_per_environment") != 2
                or metadata.get("learner") not in ("both_shared_policy", "opponent_pool")):
            raise ValueError("Checkpoint is not a compatible standalone PPO policy")
        if bridge_observation is None:
            if observation_adapter is not None:
                raise ValueError("The Bridge opponent adapter requires structured Bridge observations")
            reject_structured_bridge_checkpoint(metadata)
        else:
            descriptor = validate_bridge_observation_descriptor(bridge_observation)
            source_descriptor = validate_bridge_observation_descriptor(metadata.get("bridge_observation"))
            if observation_adapter == BRIDGE_V2_ON_V3:
                v2, v3 = bridge_observation_descriptor(2), bridge_observation_descriptor(3)
                v2_layout = {key: value for key, value in v2.items() if key not in ("version", "sampling")}
                v3_layout = {key: value for key, value in v3.items() if key not in ("version", "sampling")}
                if (source_descriptor != v2 or descriptor != v3 or v2_layout != v3_layout or agent_format
                        or checkpoint_model_descriptor(metadata, source_descriptor)
                        != legacy_model_descriptor(source_descriptor)):
                    raise ValueError("Bridge v2-on-v3 adapter requires a legacy v2 Bridge checkpoint and v3 inputs")
                self._description.update(input_bridge_observation=descriptor, observation_adapter=observation_adapter)
            elif source_descriptor != descriptor:
                raise ValueError("Checkpoint Bridge observation descriptor differs")
            scenario = metadata.get("scenario", {})
            bridge = scenario.get("experimental_bridge") if isinstance(scenario, dict) else None
            mode = bridge.get("mode") if isinstance(bridge, dict) else None
            if not isinstance(mode, dict) or mode != {"name": "bridge", "version": 1} or type(mode["version"]) is not int:
                raise ValueError("Checkpoint is not a Bridge policy")
            self._description["bridge_observation"] = source_descriptor
            bridge_observation = source_descriptor
        descriptors = [metadata[key] for key in ("schema", "contract") if key in metadata]
        if not descriptors or any(fingerprint(_contract(value)) != self.contract_hash
                                  for value in descriptors):
            raise ValueError("Checkpoint policy contract fingerprint does not match")
        controls = metadata.get("controls", {})
        if not isinstance(controls, dict):
            raise ValueError("Checkpoint controls must contain a fixed-action object")
        self._fixed = fixed_indices(self.contract, controls)
        hidden = _integer(metadata.get("hidden_dim"), "checkpoint hidden_dim", 1, 4096)
        # Initialization consumes global CPU RNG even though all weights are replaced.
        with torch.random.fork_rng(devices=[]):
            sizes = dict(zip(self.contract["action_names"], self.contract["action_sizes"]))
            architecture = checkpoint_model_descriptor(metadata, bridge_observation)
            self.model = create_model(architecture, self.contract["observation_dim"],
                                      bridge_observation, hidden, sizes, policy=self.contract)
            validate_checkpoint_identity(self.model, architecture, required=agent_format)
        load_inference_weights(self.model, saved.get("model"), strict_tensors=agent_format)
        self.model.to(self.device).eval().requires_grad_(False)
        self.deterministic = deterministic
        self._generator = torch.Generator(device=self.device).manual_seed(self.seed)
        if bridge_observation is not None:
            seeds = np.random.SeedSequence(self.seed).spawn(self.count)
            self._actor_generators = [torch.Generator(device=self.device).manual_seed(
                int(stream.generate_state(1, dtype=np.uint64)[0]) % 2**63) for stream in seeds]
        self._description.update(type="checkpoint", path=str(self.path), sha256=self.sha256,
                                 device=str(self.device), deterministic=deterministic,
                                 controls=deepcopy(controls))

    def verify_checkpoint(self, expected_sha256=None):
        """Reject replacement after resolution/loading, without reloading weights."""
        expected = self.sha256 if expected_sha256 is None else expected_sha256
        if expected != self.sha256 or checkpoint_sha256(self.path) != self.sha256:
            raise ValueError("Checkpoint SHA256 differs from the resolved plan")


def create_controller(definition, contract, count, device="cpu", seed=1, *, learner=None) -> Controller:
    """Instantiate a scripted/checkpoint opponent or learner-bound self-play."""
    if not isinstance(definition, dict):
        raise ValueError("Controller definition must be an object")
    kind = definition.get("type")
    if kind == "scripted":
        _options(definition, ("type", "controller", "options"))
        name = definition.get("controller")
        if not isinstance(name, str) or not name:
            raise ValueError("Scripted controller requires a controller name")
        factory = CONTROLLER_REGISTRY.get(name)
        if factory is None:
            if name.count(":") != 1:
                raise ValueError(f"Unknown controller: {name}")
            module_name, factory_name = name.split(":")
            if (not module_name or not all(part.isidentifier() for part in module_name.split("."))
                    or not factory_name.isidentifier()):
                raise ValueError("Custom controller must use an explicit module:factory")
            factory = getattr(importlib.import_module(module_name), factory_name, None)
            if not callable(factory):
                raise ValueError(f"Custom controller factory is not callable: {name}")
        options = definition.get("options", {})
        if not isinstance(options, dict):
            raise ValueError("Controller options must be an object")
        controller = factory(contract=_contract(contract), count=_integer(count, "count"),
                             seed=_integer(seed, "seed", 0, 2**63 - 1), options=deepcopy(options))
        if not isinstance(controller, Controller):
            raise ValueError("Custom controller does not implement the Controller protocol")
        return controller
    if kind == "self_play":
        _options(definition, ("type", "deterministic"))
        return SelfPlayController(learner, contract, count, device, seed,
                                  definition.get("deterministic", False))
    if kind == "frozen_self_play":
        _options(definition, ("type", "deterministic", "every_updates"))
        return FrozenSelfPlayController(learner, contract, count, device, seed,
                                        definition.get("deterministic", False),
                                        _integer(definition.get("every_updates"), "every_updates"))
    if kind == "checkpoint":
        from simulator.training.models import bridge_model_descriptor

        _options(definition, ("type", "path", "deterministic", "sha256", "observation_adapter"))
        path = definition.get("path")
        if not isinstance(path, (str, Path)) or not str(path):
            raise ValueError("Checkpoint controller requires a path")
        return CheckpointController(path, contract, count, device, seed,
                        definition.get("deterministic", False), definition.get("sha256"),
                        bridge_model_descriptor(learner), definition.get("observation_adapter"))
    raise ValueError(f"Unknown controller type: {kind!r}")


register_controller("stationary_target", StationaryTargetController)
register_controller("bridge_fixed_lane", BridgeFixedLaneController)
register_controller("basic_melee", BasicMeleeController)
register_controller("stationary_melee", StationaryMeleeController)
register_controller("tactical_melee", TacticalMeleeController)
register_controller("random_walk", RandomWalkController)
register_controller("archer", ArcherController)
