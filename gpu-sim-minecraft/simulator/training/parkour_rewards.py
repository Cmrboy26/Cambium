"""
Modular, dependency-injected reward system for Minecraft parkour reinforcement learning.
Supports dynamic strategy swapping, itemized reward diagnostics, and curriculum-based tuning.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


@dataclass
class ParkourTransition:
    """Encapsulates the state and physical dynamics of an agent transition."""
    prev_position: Tuple[float, float, float]
    curr_position: Tuple[float, float, float]
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    pitch: float = 0.0
    prev_yaw: float = 0.0
    prev_pitch: float = 0.0
    on_ground: bool = True
    landed_on_block: bool = False
    block_type: int = 0  # 0: Air, 1: Solid, 2: Hazard/Lava, 3: Goal, 4: Boundary
    step_count: int = 0
    max_steps: int = 500
    goal_position: Tuple[float, float, float] = (0.0, 24.0, 61.0)
    is_terminated: bool = False
    is_truncated: bool = False
    died_in_hazard: bool = False
    reached_goal: bool = False
    extra_info: Dict[str, Any] = field(default_factory=dict)


class ParkourRewardComponent(ABC):
    """Abstract base class for modular parkour reward signals."""

    def __init__(self, name: str, weight: float = 1.0):
        self.name = name
        self.weight = float(weight)

    @abstractmethod
    def compute(self, transition: ParkourTransition) -> float:
        """Computes the weighted reward contribution for this transition."""
        pass

    def reset(self) -> None:
        """Resets any episodic state held by this component."""
        pass


class FootholdMilestoneReward(ParkourRewardComponent):
    """
    Rewards landing on new discrete footholds/platforms.
    Prevents farming points by jumping repeatedly on the same block.
    """
    def __init__(
        self,
        weight: float = 10.0,
        require_new: bool = True,
        name: str = "foothold_milestone",
        foothold_key_fn: Optional[Callable[[Tuple[float, float, float]], Any]] = None,
        initial_footholds: Optional[Set[Any]] = None,
    ):
        super().__init__(name=name, weight=weight)
        self.require_new = require_new
        self.foothold_key_fn = foothold_key_fn or self._default_foothold_key
        self._initial_footholds = set(initial_footholds) if initial_footholds else set()
        self.visited_footholds: Set[Any] = set(self._initial_footholds)

    @staticmethod
    def _default_foothold_key(pos: Tuple[float, float, float]) -> Tuple[int, int, int]:
        return (int(round(pos[0])), int(round(pos[1] - 0.5)), int(round(pos[2])))

    def compute(self, transition: ParkourTransition) -> float:
        if not transition.landed_on_block or transition.block_type not in (1, 3):
            return 0.0

        key = self.foothold_key_fn(transition.curr_position)
        if self.require_new:
            if key in self.visited_footholds:
                return 0.0
            self.visited_footholds.add(key)

        return self.weight

    def reset(self) -> None:
        self.visited_footholds = set(self._initial_footholds)


class DistanceProgressReward(ParkourRewardComponent):
    """
    Rewards advancing beyond the maximum achieved distance along a target axis or Euclidean distance.
    """
    def __init__(
        self,
        weight: float = 2.5,
        axis: int = 2,  # Z axis by default
        use_euclidean_to_goal: bool = False,
        retreat_penalty_ratio: float = 0.0,
        initial_progress: Optional[float] = None,
        name: str = "distance_progress",
        distance_fn: Optional[Callable[[ParkourTransition], float]] = None,
    ):
        super().__init__(name=name, weight=weight)
        self.axis = axis
        self.use_euclidean = use_euclidean_to_goal
        self.retreat_penalty_ratio = retreat_penalty_ratio
        self.initial_progress = initial_progress
        self.distance_fn = distance_fn or self._default_distance
        self.furthest_progress: Optional[float] = initial_progress

    @staticmethod
    def _calc_euclidean(pos: Tuple[float, float, float], goal: Tuple[float, float, float]) -> float:
        dx = pos[0] - goal[0]
        dy = pos[1] - goal[1]
        dz = pos[2] - goal[2]
        return -math.sqrt(dx * dx + dy * dy + dz * dz)

    def _default_distance(self, transition: ParkourTransition) -> float:
        if self.use_euclidean:
            return self._calc_euclidean(transition.curr_position, transition.goal_position)
        return transition.curr_position[self.axis]

    def compute(self, transition: ParkourTransition) -> float:
        if transition.died_in_hazard:
            return 0.0

        current_progress = self.distance_fn(transition)
        if self.furthest_progress is None:
            if self.use_euclidean:
                self.furthest_progress = self._calc_euclidean(transition.prev_position, transition.goal_position)
            else:
                self.furthest_progress = transition.prev_position[self.axis]

        delta = current_progress - self.furthest_progress
        if delta > 0:
            self.furthest_progress = current_progress
            return delta * self.weight
        elif self.retreat_penalty_ratio > 0:
            return delta * self.weight * self.retreat_penalty_ratio
        return 0.0

    def reset(self) -> None:
        self.furthest_progress = self.initial_progress


class HazardPenaltyReward(ParkourRewardComponent):
    """Penalizes falling into lava, the void, or terminating in a hazard."""

    def __init__(self, penalty: float = -15.0, name: str = "hazard_death"):
        super().__init__(name=name, weight=penalty)

    def compute(self, transition: ParkourTransition) -> float:
        if transition.died_in_hazard or transition.block_type == 2:
            return self.weight
        if transition.is_terminated and not transition.reached_goal and transition.curr_position[1] <= 11.2:
            return self.weight
        return 0.0


class GoalVictoryReward(ParkourRewardComponent):
    """Rewards reaching the gold/beacon goal platform, with optional speed bonus."""

    def __init__(
        self,
        bonus: float = 500.0,
        speed_multiplier: bool = True,
        proximity_radius: float = 2.0,
        name: str = "goal_victory",
    ):
        super().__init__(name=name, weight=bonus)
        self.speed_multiplier = speed_multiplier
        self.proximity_radius = proximity_radius

    def compute(self, transition: ParkourTransition) -> float:
        is_victory = transition.reached_goal or (transition.block_type == 3 and transition.landed_on_block)
        if not is_victory and transition.goal_position:
            dx = transition.curr_position[0] - transition.goal_position[0]
            dy = transition.curr_position[1] - transition.goal_position[1]
            dz = transition.curr_position[2] - transition.goal_position[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist <= self.proximity_radius:
                is_victory = True

        if not is_victory:
            return 0.0

        if self.speed_multiplier and transition.max_steps > 0:
            speed_fraction = max(0.1, 1.0 - (transition.step_count / transition.max_steps))
            return self.weight * speed_fraction
        return self.weight


class TimeStepCostReward(ParkourRewardComponent):
    """Small penalty per tick to encourage quick execution."""

    def __init__(self, cost: float = -0.01, name: str = "time_cost"):
        super().__init__(name=name, weight=cost)

    def compute(self, transition: ParkourTransition) -> float:
        if transition.reached_goal:
            return 0.0
        return self.weight


class VelocityAlignmentReward(ParkourRewardComponent):
    """Rewards horizontal velocity aligning with the direction toward the goal."""

    def __init__(self, weight: float = 0.5, name: str = "velocity_alignment"):
        super().__init__(name=name, weight=weight)

    def compute(self, transition: ParkourTransition) -> float:
        vx, _, vz = transition.velocity
        speed_sq = vx * vx + vz * vz
        if speed_sq < 1e-4:
            return 0.0

        speed = math.sqrt(speed_sq)
        dx = transition.goal_position[0] - transition.curr_position[0]
        dz = transition.goal_position[2] - transition.curr_position[2]
        dist_sq = dx * dx + dz * dz
        if dist_sq < 1e-4:
            return 0.0

        dist = math.sqrt(dist_sq)
        cos_sim = (vx * dx + vz * dz) / (speed * dist)
        return max(0.0, cos_sim) * speed * self.weight


class SmoothOrientationReward(ParkourRewardComponent):
    """Penalizes rapid, erratic camera turning."""

    def __init__(self, weight: float = -0.05, max_yaw_delta: float = 15.0, name: str = "smooth_orientation"):
        super().__init__(name=name, weight=weight)
        self.max_yaw_delta = max_yaw_delta

    def compute(self, transition: ParkourTransition) -> float:
        yaw_diff = abs(transition.yaw - transition.prev_yaw)
        pitch_diff = abs(transition.pitch - transition.prev_pitch)
        penalty = 0.0
        if yaw_diff > self.max_yaw_delta:
            penalty += (yaw_diff - self.max_yaw_delta) * self.weight
        if pitch_diff > 10.0:
            penalty += (pitch_diff - 10.0) * self.weight * 0.5
        return penalty


class CompositeParkourRewardStrategy:
    """
    Composite reward strategy employing dependency injection.
    Manages a collection of pluggable components, computes total returns,
    and produces itemized breakdowns for training telemetry.
    """
    def __init__(
        self,
        components: Optional[List[ParkourRewardComponent]] = None,
        name: str = "composite_parkour_strategy",
    ):
        self.name = name
        self._components: Dict[str, ParkourRewardComponent] = {}
        for c in (components or []):
            self.add_component(c)

    @property
    def components(self) -> List[ParkourRewardComponent]:
        return list(self._components.values())

    def add_component(self, component: ParkourRewardComponent) -> "CompositeParkourRewardStrategy":
        self._components[component.name] = component
        return self

    def remove_component(self, name: str) -> "CompositeParkourRewardStrategy":
        self._components.pop(name, None)
        return self

    def get_component(self, name: str) -> Optional[ParkourRewardComponent]:
        return self._components.get(name)

    def set_weight(self, name: str, new_weight: float) -> bool:
        comp = self.get_component(name)
        if comp is not None:
            comp.weight = float(new_weight)
            return True
        return False

    def compute_reward(self, transition: ParkourTransition) -> Tuple[float, Dict[str, float]]:
        total = 0.0
        breakdown: Dict[str, float] = {}
        for name, comp in self._components.items():
            val = comp.compute(transition)
            breakdown[name] = val
            total += val
        return total, breakdown

    def reset(self) -> None:
        for comp in self._components.values():
            comp.reset()


# ─────────────────────────────────────────────────────────────────────────────
# Pre-configured Dependency-Injected Strategy Factories
# ─────────────────────────────────────────────────────────────────────────────

def create_dense_shaping_strategy(
    milestone_weight: float = 10.0,
    progress_weight: float = 2.5,
    hazard_penalty: float = -15.0,
    goal_bonus: float = 500.0,
    step_cost: float = -0.01,
) -> CompositeParkourRewardStrategy:
    """Strategy with dense guidance: forward distance progress + footholds + goal."""
    return CompositeParkourRewardStrategy([
        FootholdMilestoneReward(weight=milestone_weight),
        DistanceProgressReward(weight=progress_weight),
        HazardPenaltyReward(penalty=hazard_penalty),
        GoalVictoryReward(bonus=goal_bonus, speed_multiplier=True),
        TimeStepCostReward(cost=step_cost),
    ], name="dense_shaping_strategy")


def create_sparse_milestone_strategy(
    milestone_weight: float = 15.0,
    hazard_penalty: float = -15.0,
    goal_bonus: float = 500.0,
) -> CompositeParkourRewardStrategy:
    """Sparse strategy: rewards landing on new blocks and reaching the goal."""
    return CompositeParkourRewardStrategy([
        FootholdMilestoneReward(weight=milestone_weight),
        HazardPenaltyReward(penalty=hazard_penalty),
        GoalVictoryReward(bonus=goal_bonus, speed_multiplier=False),
        TimeStepCostReward(cost=-0.005),
    ], name="sparse_milestone_strategy")


def create_speedrun_strategy(
    milestone_weight: float = 5.0,
    progress_weight: float = 1.0,
    goal_bonus: float = 600.0,
    step_cost: float = -0.05,
) -> CompositeParkourRewardStrategy:
    """High-tempo strategy: higher time cost and heavy speed multiplier on goal."""
    return CompositeParkourRewardStrategy([
        FootholdMilestoneReward(weight=milestone_weight),
        DistanceProgressReward(weight=progress_weight),
        HazardPenaltyReward(penalty=-20.0),
        GoalVictoryReward(bonus=goal_bonus, speed_multiplier=True),
        TimeStepCostReward(cost=step_cost),
        VelocityAlignmentReward(weight=1.0),
    ], name="speedrun_strategy")


def create_curriculum_strategy(stage: int) -> CompositeParkourRewardStrategy:
    """
    Dependency injection factory returning appropriate reward structures
    customized for progressive curriculum stages (1: Flat, 2: Heights, 3: Diagonal, 4+: Generalization).
    """
    if stage == 1:
        # Stage 1: Flat Gaps — strong distance guidance to learn takeoff and forward velocity
        return create_dense_shaping_strategy(milestone_weight=10.0, progress_weight=3.0)
    elif stage == 2:
        # Stage 2: Elevation Changes — milestone footholds become primary, velocity alignment guided
        strategy = create_dense_shaping_strategy(milestone_weight=12.0, progress_weight=2.0)
        strategy.add_component(VelocityAlignmentReward(weight=0.5))
        return strategy
    elif stage == 3:
        # Stage 3: Lateral/Corner Jumps — orientation smoothness + velocity alignment
        strategy = create_dense_shaping_strategy(milestone_weight=15.0, progress_weight=1.5)
        strategy.add_component(VelocityAlignmentReward(weight=0.8))
        strategy.add_component(SmoothOrientationReward(weight=-0.02))
        return strategy
    else:
        # Stage 4+: Sprint chasms & speedrun
        return create_speedrun_strategy()


# ---------------------------------------------------------------------------
# Dependency-Injected Simulator Reward Suite & Trainer Integration
# ---------------------------------------------------------------------------

import copy as _copy
import math as _math
from dataclasses import asdict as _asdict, field as _field, fields as _dc_fields
from typing import Any as _Any, Literal as _Literal, Mapping as _Mapping, Sequence as _Sequence

import torch as _torch

from simulator.training.agent_api import (
    ActionBatch as _ActionBatch,
    ActionSpec as _ActionSpec,
    Agent as _Agent,
    Capabilities as _Capabilities,
    CollectionRequirements as _CollectionRequirements,
    ObservationBatch as _ObservationBatch,
    ObservationSpec as _ObservationSpec,
    Trainer as _Trainer,
    TrajectoryBatch as _TrajectoryBatch,
    register_trainer as _register_trainer,
)
from simulator.training.model_options import resolve_options as _resolve_options
from simulator.training.ppo_adapter import PPOOptions as _PPOOptions, PPOTrainer as _PPOTrainer
from simulator.training.trainer_support import require_trajectory as _require_trajectory


def _validate_reward_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Reward component name must be a non-empty string")
    return name


def _validate_finite_weight(weight: float, label: str = "weight") -> float:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not _math.isfinite(float(weight)):
        raise ValueError(f"{label} must be a finite number")
    return float(weight)


class SimulatorRewardComponent(ABC):
    """Interface for swappable simulator or trainer-side reward components.

    Components can contribute in two complementary places:
    - ``native_task_rewards()`` / ``native_bridge_rewards()`` export weights into
      compiled C++/CUDA environment plans (zero Python/host overhead).
    - ``compute_batch(batch)`` adds a ``[T, B]`` shaping delta directly onto a
      collected ``TrajectoryBatch`` on CPU or CUDA.
    """

    def __init__(self, *, name: str, weight: float, required_events: frozenset[str] = frozenset()) -> None:
        self.name = _validate_reward_name(name)
        self.weight = _validate_finite_weight(weight, f"{self.name} weight")
        self.required_events = frozenset(required_events)

    def native_task_rewards(self) -> dict[str, float]:
        """Return native C++/CUDA ``task.rewards`` weights contributed by this component."""
        return {}

    def native_bridge_rewards(self) -> dict[str, float]:
        """Return native C++/CUDA ``bridge.task_rewards`` weights contributed by this component."""
        return {}

    def compute_batch(self, batch: _TrajectoryBatch) -> _torch.Tensor | None:
        """Optionally return a finite ``[T, B]`` reward delta tensor matching ``batch.rewards``."""
        return None

    def clone(self, *, weight: float | None = None) -> "SimulatorRewardComponent":
        """Return an independent copy, optionally overriding ``weight``."""
        cloned = _copy.deepcopy(self)
        if weight is not None:
            cloned.weight = _validate_finite_weight(weight, f"{self.name} weight")
        return cloned


class _NativeKeyReward(SimulatorRewardComponent):
    """Shared base for components that map cleanly to one native C++ reward key."""

    _native_scope: str = "task"
    _native_key: str = ""
    _default_name: str = ""

    def __init__(self, weight: float, *, name: str | None = None) -> None:
        super().__init__(name=self._default_name if name is None else name, weight=weight)

    def native_task_rewards(self) -> dict[str, float]:
        return {self._native_key: self.weight} if self._native_scope == "task" else {}

    def native_bridge_rewards(self) -> dict[str, float]:
        return {self._native_key: self.weight} if self._native_scope == "bridge" else {}


class WinSpeedReward(_NativeKeyReward):
    """Native C++/CUDA time-scaled victory bonus (``win_speed``)."""

    _native_scope = "task"
    _native_key = "win_speed"
    _default_name = "win_speed"

    def __init__(self, weight: float = 25.0, *, name: str | None = None) -> None:
        super().__init__(weight, name=name)


class VoidDeathPenalty(_NativeKeyReward):
    """Native C++/CUDA death penalty (``task.rewards.death``)."""

    _native_scope = "task"
    _native_key = "death"
    _default_name = "death"

    def __init__(self, weight: float = -2.0, *, name: str | None = None) -> None:
        super().__init__(weight, name=name)


class TimeoutPenalty(_NativeKeyReward):
    """Native C++/CUDA episode timeout penalty (``task.rewards.episode_timeout``)."""

    _native_scope = "task"
    _native_key = "episode_timeout"
    _default_name = "episode_timeout"

    def __init__(self, weight: float = -5.0, *, name: str | None = None) -> None:
        super().__init__(weight, name=name)


class GoalScoreReward(_NativeKeyReward):
    """Native Bridge goal score reward (``bridge.task_rewards.score``)."""

    _native_scope = "bridge"
    _native_key = "score"
    _default_name = "bridge_score"

    def __init__(self, weight: float = 25.0, *, name: str | None = None) -> None:
        super().__init__(weight, name=name)


class GoalWinReward(_NativeKeyReward):
    """Native Bridge match win reward (``bridge.task_rewards.win``)."""

    _native_scope = "bridge"
    _native_key = "win"
    _default_name = "bridge_win"

    def __init__(self, weight: float = 75.0, *, name: str | None = None) -> None:
        super().__init__(weight, name=name)


class GoalLossPenalty(_NativeKeyReward):
    """Native Bridge match loss penalty (``bridge.task_rewards.loss``)."""

    _native_scope = "bridge"
    _native_key = "loss"
    _default_name = "bridge_loss"

    def __init__(self, weight: float = -5.0, *, name: str | None = None) -> None:
        super().__init__(weight, name=name)


class OpponentScorePenalty(_NativeKeyReward):
    """Native Bridge opponent score penalty (``bridge.task_rewards.opponent_score``)."""

    _native_scope = "bridge"
    _native_key = "opponent_score"
    _default_name = "bridge_opponent_score"

    def __init__(self, weight: float = -1.0, *, name: str | None = None) -> None:
        super().__init__(weight, name=name)


class TowardGoalReward(_NativeKeyReward):
    """Native Bridge monotonic high-water progress toward the goal (``bridge.task_rewards.toward``)."""

    _native_scope = "bridge"
    _native_key = "toward"
    _default_name = "bridge_toward"

    def __init__(self, weight: float = 25.0, *, name: str | None = None) -> None:
        super().__init__(weight, name=name)


class RetreatPenalty(_NativeKeyReward):
    """Native Bridge retreat shaping weight (``bridge.task_rewards.away``)."""

    _native_scope = "bridge"
    _native_key = "away"
    _default_name = "bridge_away"

    def __init__(self, weight: float = 0.0, *, name: str | None = None) -> None:
        super().__init__(weight, name=name)


class BatchStepCostReward(SimulatorRewardComponent):
    """Trainer-side uniform per-step tick cost to discourage idle stalling."""

    def __init__(self, weight: float = -0.01, *, name: str = "batch_step_cost") -> None:
        super().__init__(name=name, weight=weight)

    def compute_batch(self, batch: _TrajectoryBatch) -> _torch.Tensor | None:
        if self.weight == 0.0:
            return None
        return _torch.full_like(batch.rewards, float(self.weight))


class BatchFallEventPenalty(SimulatorRewardComponent):
    """Trainer-side penalty triggered on ``bridge_died`` trajectory events."""

    def __init__(self, weight: float = -1.0, *, name: str = "batch_fall_penalty") -> None:
        super().__init__(name=name, weight=weight, required_events=frozenset(("bridge_died",)))

    def compute_batch(self, batch: _TrajectoryBatch) -> _torch.Tensor | None:
        if self.weight == 0.0:
            return None
        died = batch.events["bridge_died"].to(device=batch.rewards.device, dtype=batch.rewards.dtype)
        return died * float(self.weight)


class BatchWinSpeedReward(SimulatorRewardComponent):
    """Trainer-side speed bonus scaled by remaining steps when ``bridge_scored`` occurs."""

    def __init__(self, weight: float = 25.0, *, max_steps: int = 1200,
                 name: str = "batch_win_speed") -> None:
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        super().__init__(name=name, weight=weight, required_events=frozenset(("bridge_scored",)))
        self.max_steps = max_steps

    def compute_batch(self, batch: _TrajectoryBatch) -> _torch.Tensor | None:
        if self.weight == 0.0:
            return None
        steps, batch_size = batch.rewards.shape
        device, dtype = batch.rewards.device, batch.rewards.dtype
        elapsed = _torch.ones(batch_size, dtype=dtype, device=device)
        episode_ticks = _torch.empty((steps, batch_size), dtype=dtype, device=device)
        for t in range(steps):
            if t > 0:
                reset = batch.episode_start[t] | batch.terminated[t - 1] | batch.truncated[t - 1]
                elapsed = _torch.where(reset, _torch.ones_like(elapsed), elapsed + 1.0)
            episode_ticks[t] = elapsed
        speed_fraction = _torch.clamp(1.0 - episode_ticks / float(self.max_steps), min=0.0, max=1.0)
        scored = batch.events["bridge_scored"].to(device=device, dtype=dtype)
        return scored * (float(self.weight) * speed_fraction)


def _accumulate_native(components: _Sequence[SimulatorRewardComponent], method_name: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    for component in components:
        for key, value in getattr(component, method_name)().items():
            totals[key] = totals.get(key, 0.0) + float(value)
    return {key: value for key, value in totals.items() if value != 0.0}


class SimulatorRewardSuite:
    """Dependency-injection container managing swappable ``SimulatorRewardComponent``s."""

    def __init__(self, components: _Sequence[SimulatorRewardComponent] = (), *, name: str = "custom") -> None:
        self.name = _validate_reward_name(name)
        self._components: dict[str, SimulatorRewardComponent] = {}
        for component in components:
            self.add(component)

    @property
    def components(self) -> tuple[SimulatorRewardComponent, ...]:
        return tuple(self._components.values())

    def names(self) -> tuple[str, ...]:
        return tuple(self._components.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._components

    def get(self, name: str) -> SimulatorRewardComponent:
        return self._components[name]

    def add(self, component: SimulatorRewardComponent, *, overwrite: bool = False) -> "SimulatorRewardSuite":
        if not isinstance(component, SimulatorRewardComponent):
            raise TypeError("SimulatorRewardSuite requires SimulatorRewardComponent instances")
        if component.name in self._components and not overwrite:
            raise ValueError(f"Duplicate reward component {component.name!r}; pass overwrite=True or use replace()")
        self._components[component.name] = component
        return self

    def replace(self, component: SimulatorRewardComponent) -> "SimulatorRewardSuite":
        """Swap an existing component with matching ``name`` in-place, preserving order."""
        if not isinstance(component, SimulatorRewardComponent):
            raise TypeError("SimulatorRewardSuite requires SimulatorRewardComponent instances")
        if component.name not in self._components:
            raise KeyError(f"Reward component {component.name!r} is not present in suite {self.name!r}")
        self._components[component.name] = component
        return self

    def remove(self, name: str) -> "SimulatorRewardSuite":
        if name not in self._components:
            raise KeyError(f"Reward component {name!r} is not present in suite {self.name!r}")
        del self._components[name]
        return self

    def set_weight(self, name: str, weight: float) -> "SimulatorRewardSuite":
        if name not in self._components:
            raise KeyError(f"Reward component {name!r} is not present in suite {self.name!r}")
        self._components[name].weight = _validate_finite_weight(weight, f"{name} weight")
        return self

    def clone(self, *, name: str | None = None) -> "SimulatorRewardSuite":
        return SimulatorRewardSuite(
            tuple(component.clone() for component in self._components.values()),
            name=self.name if name is None else name,
        )

    def required_events(self) -> frozenset[str]:
        events: set[str] = set()
        for component in self._components.values():
            events.update(component.required_events)
        return frozenset(events)

    def to_native_task_rewards(self) -> dict[str, float]:
        return _accumulate_native(self.components, "native_task_rewards")

    def to_native_bridge_rewards(self) -> dict[str, float]:
        return _accumulate_native(self.components, "native_bridge_rewards")

    def apply_to_plan(self, plan: _Mapping[str, _Any], *,
                      stage_names: _Sequence[str] | None = None,
                      overwrite_task_rewards: bool = True) -> dict[str, _Any]:
        """Inject native ``task.rewards`` from this suite into matching curriculum stages."""
        updated = _copy.deepcopy(dict(plan))
        task_rewards = self.to_native_task_rewards()
        target_stages = None if stage_names is None else set(stage_names)
        stages = updated.get("stages")
        if isinstance(stages, list):
            for stage in stages:
                if not isinstance(stage, dict):
                    continue
                if target_stages is not None and stage.get("name") not in target_stages:
                    continue
                override = dict(stage.get("task_override") or {})
                merged = dict(task_rewards) if overwrite_task_rewards else {**dict(override.get("rewards") or {}), **task_rewards}
                override["rewards"] = merged
                stage["task_override"] = override
        else:
            override = dict(updated.get("task_override") or {})
            merged = dict(task_rewards) if overwrite_task_rewards else {**dict(override.get("rewards") or {}), **task_rewards}
            override["rewards"] = merged
            updated["task_override"] = override
        return updated

    def apply_to_batch(self, batch: _TrajectoryBatch) -> tuple[_torch.Tensor, dict[str, float]]:
        """Apply all trainer-side batch reward components onto ``batch.rewards``."""
        total_delta: _torch.Tensor | None = None
        stats: dict[str, float] = {}
        for component in self._components.values():
            delta = component.compute_batch(batch)
            if delta is None:
                continue
            if not isinstance(delta, _torch.Tensor) or delta.shape != batch.rewards.shape:
                raise ValueError(f"Reward component {component.name!r} returned invalid shape")
            delta = delta.to(device=batch.rewards.device, dtype=batch.rewards.dtype)
            if not _torch.isfinite(delta).all():
                raise ValueError(f"Reward component {component.name!r} produced non-finite values")
            total_delta = delta if total_delta is None else (total_delta + delta)
            stats[f"reward_suite/{component.name}_mean"] = float(delta.mean().item())
        if total_delta is None:
            return batch.rewards, stats
        shaped = batch.rewards + total_delta
        if not _torch.isfinite(shaped).all():
            raise ValueError("Shaped rewards contain non-finite values")
        stats["reward_suite/total_delta_mean"] = float(total_delta.mean().item())
        return shaped, stats


def _baseline_bridge_components() -> tuple[SimulatorRewardComponent, ...]:
    return (
        GoalScoreReward(25.0),
        GoalWinReward(75.0),
        GoalLossPenalty(-5.0),
        OpponentScorePenalty(-1.0),
        TowardGoalReward(25.0),
    )


REWARD_SUITES: dict[str, SimulatorRewardSuite] = {
    "baseline": SimulatorRewardSuite(_baseline_bridge_components(), name="baseline"),
    "win_speed": SimulatorRewardSuite(
        (*_baseline_bridge_components(), WinSpeedReward(100.0)),
        name="win_speed",
    ),
    "clean_runs": SimulatorRewardSuite(
        (*_baseline_bridge_components(), WinSpeedReward(100.0), VoidDeathPenalty(-2.0), TimeoutPenalty(-5.0)),
        name="clean_runs",
    ),
    "speedrun": SimulatorRewardSuite(
        (*_baseline_bridge_components(), WinSpeedReward(120.0), BatchStepCostReward(-0.01), BatchFallEventPenalty(-1.0)),
        name="speedrun",
    ),
}


def get_reward_suite(name: str = "win_speed") -> SimulatorRewardSuite:
    """Return a fresh clone of a registered preset ``SimulatorRewardSuite``."""
    if name not in REWARD_SUITES:
        raise KeyError(f"Unknown parkour reward suite {name!r}; expected one of {sorted(REWARD_SUITES)}")
    return REWARD_SUITES[name].clone()


@dataclass(frozen=True)
class ParkourPPOOptions:
    """Configurable PPO + dependency-injected reward suite trainer options."""

    lr: float = _field(default=0.0003, metadata={"min": 0.0, "label": "Learning rate"})
    epochs: int = _field(default=2, metadata={"min": 1, "label": "PPO epochs"})
    minibatch_size: int = _field(default=4096, metadata={"min": 1, "label": "Minibatch size"})
    gamma: float = _field(default=0.99, metadata={"min": 0.0, "max": 1.0, "label": "Discount gamma"})
    gae_lambda: float = _field(default=0.95, metadata={"min": 0.0, "max": 1.0, "label": "GAE lambda"})
    clip_eps: float = _field(default=0.2, metadata={"min": 0.0, "max": 1.0, "label": "Clip epsilon"})
    vf_coef: float = _field(default=0.5, metadata={"min": 0.0, "label": "Value loss coef"})
    ent_coef: float = _field(default=0.01, metadata={"min": 0.0, "label": "Entropy coef"})
    max_grad_norm: float = _field(default=0.5, metadata={"min": 0.0, "label": "Max grad norm"})
    sample_style: _Literal["host", "resident"] = _field(default="resident", metadata={"label": "Sampling style"})
    reward_suite: _Literal["baseline", "win_speed", "clean_runs", "speedrun"] = _field(
        default="win_speed",
        metadata={"label": "Reward suite", "help": "Preset SimulatorRewardSuite applied during training"},
    )
    batch_win_speed_weight: float | None = _field(
        default=None,
        metadata={"label": "Batch win speed weight", "help": "Optional trainer-side win speed reward override"},
    )
    step_cost_weight: float | None = _field(
        default=None,
        metadata={"label": "Step cost weight", "help": "Optional trainer-side per-step cost override"},
    )
    fall_penalty_weight: float | None = _field(
        default=None,
        metadata={"label": "Fall penalty weight", "help": "Optional bridge_died penalty override"},
    )


def _suite_from_options(options: ParkourPPOOptions) -> SimulatorRewardSuite:
    suite = get_reward_suite(options.reward_suite)
    overrides = (
        (options.batch_win_speed_weight, BatchWinSpeedReward),
        (options.step_cost_weight, BatchStepCostReward),
        (options.fall_penalty_weight, BatchFallEventPenalty),
    )
    for weight, component_cls in overrides:
        if weight is not None:
            suite.add(component_cls(weight=weight), overwrite=True)
    return suite


class ParkourPPOTrainer(_Trainer):
    """PPO trainer with a dependency-injected ``SimulatorRewardSuite``."""

    def __init__(
        self,
        *,
        agent: _Agent,
        observation_spec: _ObservationSpec,
        action_spec: _ActionSpec,
        device: _torch.device,
        options: ParkourPPOOptions,
        reward_suite: SimulatorRewardSuite | None = None,
    ) -> None:
        if not isinstance(options, ParkourPPOOptions):
            raise ValueError("ParkourPPOTrainer requires ParkourPPOOptions")
        options, _ = _resolve_options(ParkourPPOOptions, _asdict(options))
        ppo_fields = {f.name: getattr(options, f.name) for f in _dc_fields(_PPOOptions)}
        self.options = options
        self._ppo = _PPOTrainer(
            agent=agent,
            observation_spec=observation_spec,
            action_spec=action_spec,
            device=device,
            options=_PPOOptions(**ppo_fields),
        )
        if reward_suite is None:
            self.reward_suite = _suite_from_options(options)
        else:
            if not isinstance(reward_suite, SimulatorRewardSuite):
                raise ValueError("reward_suite must be a SimulatorRewardSuite")
            self.reward_suite = reward_suite
        self.agent = self._ppo.agent
        self.device = self._ppo.device
        self.optimizer = self._ppo.optimizer
        self.updates = self._ppo.updates
        required_events = self.reward_suite.required_events()
        self.requirements = _CollectionRequirements(
            events=required_events,
            extras=self._ppo.requirements.extras,
            observation_fields=self._ppo.requirements.observation_fields,
            next_observation_fields=self._ppo.requirements.next_observation_fields,
            version=self._ppo.requirements.version,
        )
        self.resident_requirements = _CollectionRequirements(
            events=required_events,
            extras=self._ppo.resident_requirements.extras,
            observation_fields=self._ppo.resident_requirements.observation_fields,
            next_observation_fields=self._ppo.resident_requirements.next_observation_fields,
            version=self._ppo.resident_requirements.version,
            post_step_extras=self._ppo.resident_requirements.post_step_extras,
        )

    def act(self, obs: _ObservationBatch, *, fixed, rng) -> _ActionBatch:
        return self._ppo.act(obs, fixed=fixed, rng=rng)

    def post_step(self, obs: _ObservationBatch, *, actions: _ActionBatch, fixed) -> _Mapping[str, _torch.Tensor]:
        return self._ppo.post_step(obs, actions=actions, fixed=fixed)

    def update(self, batch: _TrajectoryBatch) -> dict[str, float]:
        requirements = self.resident_requirements if getattr(batch, "version", None) == 2 else self.requirements
        _require_trajectory(batch, self.agent, self.device, requirements)
        shaped_rewards, reward_stats = self.reward_suite.apply_to_batch(batch)
        if shaped_rewards is batch.rewards:
            shaped_batch = batch
        else:
            shaped_batch = _TrajectoryBatch(
                observations=batch.observations,
                next_observations=batch.next_observations,
                actions=batch.actions,
                rewards=shaped_rewards,
                terminated=batch.terminated,
                truncated=batch.truncated,
                episode_start=batch.episode_start,
                actor_ids=batch.actor_ids,
                seat_ids=batch.seat_ids,
                events=batch.events,
                extras=batch.extras,
                version=batch.version,
            )
        stats = dict(self._ppo.update(shaped_batch))
        self.updates = self._ppo.updates
        stats.update(reward_stats)
        return stats

    def state_dict(self) -> dict[str, _Any]:
        return {
            "version": 1,
            "options": _asdict(self.options),
            "reward_suite": self.reward_suite.name,
            "ppo": self._ppo.state_dict(),
        }

    def load_state_dict(self, state: _Mapping[str, _Any]) -> None:
        if (not isinstance(state, _Mapping)
                or set(state) != {"version", "options", "reward_suite", "ppo"}
                or type(state["version"]) is not int
                or state["version"] != 1
                or state["options"] != _asdict(self.options)
                or not isinstance(state["reward_suite"], str)):
            raise ValueError("Incompatible ParkourPPOTrainer state")
        self._ppo.load_state_dict(state["ppo"])
        self.updates = self._ppo.updates


_register_trainer(
    "parkour_ppo",
    1,
    ParkourPPOTrainer,
    options_type=ParkourPPOOptions,
    capabilities=_Capabilities(host=True, resident=True),
)

