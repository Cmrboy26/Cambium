"""Versioned, framework-neutral PyTorch agent and trainer contracts.

This module defines the API; collectors, adapters, checkpoints and inference
are implemented separately. No registry entry imports code; each process must
explicitly import trusted plugins. The caller validates JSON options before
passing typed option instances to a factory.

An observation field describes one actor; batches have leading [B] or [T, B]
dimensions. Retained next observations are actual post-step, pre-reset
observations, including at termination and truncation. Version 2 trajectories
may omit them when the trainer only needs derived post-step outputs. No field is
fabricated. Views are read-only mappings, but their tensors are not immutable.
Unless a producer specifies otherwise, tensors are borrowed and must be copied
before the producer reuses its buffers. The caller owns model train/eval mode:
collect under no_grad, and run trainer updates with gradients enabled.

For example, a plugin may declare a scalar field and a movement head::

    observation_spec = ObservationSpec((ObservationFieldSpec("scalar", (4,), torch.float32),))
    action_spec = ActionSpec((CategoricalActionSpec("movement", ("neutral", "forward")),))
    obs = ObservationBatch(observation_spec, {"scalar": real_sensor_tensor})
    rng = ActorRng(obs.device, seed=7)
    actions = agent.act(obs, deterministic=False, fixed={"movement": 0}, rng=rng)
    validate_actions(actions, obs, action_spec, fixed={"movement": 0})

An agent subclasses Agent and returns ModelOutput from forward; overriding act
permits algorithms with neither logits nor value. Register a trusted factory
with register_agent(name, version, factory, options_type=Options), and register
a TrainerFactory similarly. Factories receive only already-validated options
instances. Parameters and registered buffers must contain all inference
preprocessing state; a trainer's exploration/optimizer is not needed to serve.

Resident capability is an explicit opt-in on both registrations. Acting and
post-step receive complete [B] CUDA batches on the current stream; trajectories
use [T,B] and stay on that device. Never read a device scalar, transfer to the
host, or wait during a decision. The resident ActorRng is one checkpointed
batched stream: actor order affects draws, and it is not equivalent to the
host collector's per-actor streams. Observations and action outputs can alias
reusable buffers; copy anything retained beyond the call before reset. Custom
streams require the plugin to establish ordering and buffer lifetime itself.

Tensor content checks use PyTorch's asynchronous assertion on CUDA to avoid a
device-to-host synchronization per step. Such failures can surface at a later
CUDA operation and poison the CUDA context; treat them as fatal and restart the
process. CPU content checks raise ValueError immediately. Shape, dtype, device,
field and fixed-control metadata errors are always raised immediately.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import keyword
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol

import torch
from torch import nn


def _identifier(name: object, what: str) -> str:
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_"):
        raise ValueError(f"{what} must be a public Python identifier")
    return name


def _finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _mapping(value: Mapping[str, Any], what: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be a mapping")
    for name in value:
        _identifier(name, f"{what} name")
    return MappingProxyType(dict(value))


def _check(condition: torch.Tensor, message: str) -> None:
    # CUDA validation must remain on the device; CPU errors are synchronous.
    try:
        torch._assert_async(condition, message)
    except RuntimeError as error:
        raise ValueError(message) from error


def _tensor(value: object, name: str, *, device: torch.device | None = None,
            dtype: torch.dtype | None = None, shape: tuple[int, ...] | None = None) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a tensor")
    if value.device.type not in ("cpu", "cuda"):
        raise ValueError(f"{name} must be on a CPU or CUDA device")
    if device is not None and value.device != device:
        raise ValueError(f"{name} must be on {device}, got {value.device}")
    if dtype is not None and value.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {value.dtype}")
    if shape is not None and tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
    return value


def _finite(value: torch.Tensor, name: str) -> None:
    if value.is_floating_point() or value.is_complex():
        _check(torch.isfinite(value).all(), f"{name} must be finite")


def _extras(values: Mapping[str, torch.Tensor], prefix: tuple[int, ...],
            device: torch.device, what: str) -> Mapping[str, torch.Tensor]:
    result = _mapping(values, what)
    for name, value in result.items():
        tensor = _tensor(value, f"{what}.{name}", device=device)
        if tuple(tensor.shape[:len(prefix)]) != prefix:
            raise ValueError(f"{what}.{name} must start with shape {prefix}")
        _finite(tensor, f"{what}.{name}")
    return result


@dataclass(frozen=True)
class ObservationFieldSpec:
    """One named field's per-actor shape and exact dtype.

    Optional inclusive bounds and integer categories describe actual producer
    data. Perspective, timing and availability are descriptive, not providers.
    """

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    bounds: tuple[float, float] | None = None
    categories: tuple[int, ...] | None = None
    perspective: str = "actor"
    timing: str = "pre_step"
    availability: str = "provided"

    def __post_init__(self) -> None:
        _identifier(self.name, "Observation field")
        if (not isinstance(self.shape, tuple)
                or any(type(size) is not int or size < 1 for size in self.shape)):
            raise ValueError("Observation field shape must be a tuple of positive integers")
        if not isinstance(self.dtype, torch.dtype) or self.dtype not in {
            torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32,
            torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64,
        }:
            raise ValueError("Unsupported observation field dtype")
        if self.bounds is not None:
            if (not isinstance(self.bounds, tuple) or len(self.bounds) != 2
                    or any(not _finite_number(bound) for bound in self.bounds)
                    or self.bounds[0] > self.bounds[1]):
                raise ValueError("Observation bounds must be finite and ordered")
            if self.dtype in {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}:
                limits = torch.iinfo(self.dtype)
                if self.bounds[0] < limits.min or self.bounds[1] > limits.max:
                    raise ValueError("Observation bounds are outside their dtype")
        if self.categories is not None:
            if (self.dtype not in {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
                    or not isinstance(self.categories, tuple) or not self.categories
                    or any(type(category) is not int for category in self.categories)
                    or len(set(self.categories)) != len(self.categories)):
                raise ValueError("Observation categories must be unique integers for an integer dtype")
            limits = torch.iinfo(self.dtype)
            if any(category < limits.min or category > limits.max for category in self.categories):
                raise ValueError("Observation category is outside its dtype")
            if self.bounds is not None and any(not self.bounds[0] <= c <= self.bounds[1]
                                               for c in self.categories):
                raise ValueError("Observation categories conflict with bounds")
        for name in ("perspective", "timing", "availability"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"Observation {name} must be a nonempty string")


@dataclass(frozen=True)
class ObservationSpec:
    """Ordered, versioned set of available observation fields."""

    fields: tuple[ObservationFieldSpec, ...]
    version: int = 1

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != 1:
            raise ValueError("Unsupported observation spec version")
        if (not isinstance(self.fields, tuple) or not self.fields
                or any(not isinstance(item, ObservationFieldSpec) for item in self.fields)):
            raise ValueError("Observation spec must have fields")
        names = [item.name for item in self.fields]
        if len(set(names)) != len(names) or set(names) & {
            "spec", "fields", "batch_shape", "device", "ownership", "lifetime",
        }:
            raise ValueError("Observation field names must be unique and not reserved")


@dataclass(frozen=True, init=False)
class ObservationBatch:
    """Read-only field mapping; both ``obs.scalar`` and ``obs['scalar']`` work."""

    spec: ObservationSpec
    fields: Mapping[str, torch.Tensor]
    batch_shape: tuple[int, ...]
    device: torch.device
    ownership: str
    lifetime: str

    def __init__(self, spec: ObservationSpec, fields: Mapping[str, torch.Tensor], *,
                 batch_ndim: int = 1, ownership: str = "borrowed",
                 lifetime: str = "until producer reuses buffers") -> None:
        if not isinstance(spec, ObservationSpec) or type(batch_ndim) is not int or batch_ndim not in (1, 2):
            raise ValueError("Observation batch requires a spec and one or two batch dimensions")
        if not isinstance(ownership, str) or not ownership or not isinstance(lifetime, str) or not lifetime:
            raise ValueError("Observation ownership and lifetime must be nonempty strings")
        values = _mapping(fields, "Observation fields")
        expected = {item.name for item in spec.fields}
        if set(values) != expected:
            raise ValueError(f"Observation fields differ from spec: missing {expected - set(values)}, "
                             f"unexpected {set(values) - expected}")
        batch_shape = None
        device = None
        for item in spec.fields:
            value = _tensor(values[item.name], f"Observation {item.name}", device=device, dtype=item.dtype)
            if value.ndim != batch_ndim + len(item.shape) or tuple(value.shape[batch_ndim:]) != item.shape:
                raise ValueError(f"Observation {item.name} has incompatible shape {tuple(value.shape)}")
            prefix = tuple(value.shape[:batch_ndim])
            if any(size < 1 for size in prefix) or (batch_shape is not None and prefix != batch_shape):
                raise ValueError(f"Observation {item.name} has incompatible batch shape")
            batch_shape, device = prefix, value.device
            _finite(value, f"Observation {item.name}")
            if item.bounds is not None:
                _check(((value >= item.bounds[0]) & (value <= item.bounds[1])).all(),
                       f"Observation {item.name} is outside its bounds")
            if item.categories is not None:
                low, high = min(item.categories), max(item.categories)
                if len(item.categories) >= 3 and high - low + 1 == len(item.categories):
                    allowed = (value >= low) & (value <= high)
                else:
                    allowed = torch.zeros_like(value, dtype=torch.bool)
                    for category in item.categories:
                        allowed = allowed | (value == category)
                _check(allowed.all(), f"Observation {item.name} has an invalid category")
        object.__setattr__(self, "spec", spec)
        object.__setattr__(self, "fields", values)
        object.__setattr__(self, "batch_shape", batch_shape)
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "ownership", ownership)
        object.__setattr__(self, "lifetime", lifetime)

    def __getitem__(self, name: str) -> torch.Tensor:
        try:
            return self.fields[name]
        except KeyError:
            raise KeyError(f"Observation field {name!r} is not available") from None

    def __getattr__(self, name: str) -> torch.Tensor:
        try:
            return object.__getattribute__(self, "fields")[name]
        except (AttributeError, KeyError):
            raise AttributeError(f"Observation field {name!r} is not available") from None


@dataclass(frozen=True, eq=False)
class CategoricalActionSpec:
    """A head's name and unique ordered JSON scalar choices; outputs are indices."""

    name: str
    choices: tuple[Any, ...]

    def __post_init__(self) -> None:
        _identifier(self.name, "Action head")
        if not isinstance(self.choices, tuple) or not self.choices:
            raise ValueError("Action choices must be a nonempty ordered tuple")
        if any(type(choice) not in (bool, int, float, str)
               or (type(choice) is float and not math.isfinite(choice)) for choice in self.choices):
            raise ValueError("Action choices must be finite JSON scalars")
        for i, choice in enumerate(self.choices):
            for other in self.choices[:i]:
                if (type(choice) is type(other) and choice == other
                        or type(choice) in (int, float) and type(other) in (int, float) and choice == other):
                    raise ValueError("Action choices must be semantically unique")

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, CategoricalActionSpec) and self.name == other.name
                and len(self.choices) == len(other.choices)
                and all(type(left) is type(right) and left == right
                        for left, right in zip(self.choices, other.choices)))

    def __hash__(self) -> int:
        return hash((self.name, tuple((type(choice), choice) for choice in self.choices)))


@dataclass(frozen=True)
class ActionSpec:
    heads: tuple[CategoricalActionSpec, ...]
    version: int = 1

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != 1:
            raise ValueError("Unsupported action spec version")
        if (not isinstance(self.heads, tuple) or not self.heads
                or any(not isinstance(head, CategoricalActionSpec) for head in self.heads)
                or len({head.name for head in self.heads}) != len(self.heads)):
            raise ValueError("Action spec must have unique ordered categorical heads")


FixedActions = Mapping[str, int]


def _fixed(spec: ActionSpec, fixed: FixedActions) -> Mapping[str, int]:
    values = _mapping(fixed, "Fixed actions")
    heads = {head.name: head for head in spec.heads}
    for name, index in values.items():
        if name not in heads or type(index) is not int or not 0 <= index < len(heads[name].choices):
            raise ValueError(f"Invalid fixed action for head {name!r}")
    return values


@dataclass(frozen=True, init=False)
class ActionBatch:
    """int64 indices [B,H] or [T,B,H] and optional per-actor tensors."""

    spec: ActionSpec
    indices: torch.Tensor
    extras: Mapping[str, torch.Tensor]
    batch_shape: tuple[int, ...]
    device: torch.device

    def __init__(self, spec: ActionSpec, indices: torch.Tensor, *,
                 extras: Mapping[str, torch.Tensor] | None = None,
                 fixed: FixedActions | None = None, batch_ndim: int = 1) -> None:
        if not isinstance(spec, ActionSpec) or type(batch_ndim) is not int or batch_ndim not in (1, 2):
            raise ValueError("Action batch requires a spec and one or two batch dimensions")
        value = _tensor(indices, "Action indices", dtype=torch.int64)
        if (value.ndim != batch_ndim + 1 or value.shape[-1] != len(spec.heads)
                or any(size < 1 for size in value.shape[:-1])):
            raise ValueError("Action indices have incompatible shape")
        object.__setattr__(self, "spec", spec)
        object.__setattr__(self, "indices", value)
        object.__setattr__(self, "batch_shape", tuple(value.shape[:-1]))
        object.__setattr__(self, "device", value.device)
        object.__setattr__(self, "extras", _extras({} if extras is None else extras,
                                                   self.batch_shape, value.device, "Action extras"))
        self.validate(fixed={} if fixed is None else fixed)

    def validate(self, *, fixed: FixedActions, device: torch.device | None = None,
                 batch_shape: tuple[int, ...] | None = None) -> None:
        """Validate custom actions at the framework boundary, including fixed heads."""
        controls = _fixed(self.spec, fixed)
        _tensor(self.indices, "Action indices", device=device, dtype=torch.int64,
                shape=self.batch_shape + (len(self.spec.heads),))
        _extras(self.extras, self.batch_shape, self.indices.device, "Action extras")
        if batch_shape is not None and self.batch_shape != batch_shape:
            raise ValueError("Action batch shape differs from observations")
        for column, head in enumerate(self.spec.heads):
            values = self.indices[..., column]
            _check(((values >= 0) & (values < len(head.choices))).all(),
                   f"Action head {head.name} has an out-of-range index")
            if head.name in controls:
                _check((values == controls[head.name]).all(),
                       f"Action head {head.name} conflicts with its fixed control")


def validate_actions(actions: ActionBatch, obs: ObservationBatch, spec: ActionSpec, *,
                     fixed: FixedActions) -> None:
    """Collector/service boundary validation, also required for custom ``act`` methods."""
    if (not isinstance(actions, ActionBatch) or not isinstance(obs, ObservationBatch)
            or not isinstance(spec, ActionSpec) or actions.spec != spec
            or len(obs.batch_shape) != 1):
        raise ValueError("Action, observation or ordered action spec is incompatible")
    actions.validate(fixed=fixed, device=obs.device, batch_shape=obs.batch_shape)


@dataclass(frozen=True)
class ModelOutput:
    """Differentiable optional policy/value outputs plus algorithm-specific tensors."""

    policy_logits: Mapping[str, torch.Tensor] | None = None
    value: torch.Tensor | None = None
    auxiliary: Mapping[str, torch.Tensor] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.policy_logits is not None:
            object.__setattr__(self, "policy_logits", _mapping(self.policy_logits, "Policy logits"))
        object.__setattr__(self, "auxiliary", _mapping(self.auxiliary, "Auxiliary"))

    def validate(self, action_spec: ActionSpec, batch_shape: tuple[int, ...],
                 device: torch.device, *, require_logits: bool = False,
                 require_value: bool = False) -> None:
        if require_logits and self.policy_logits is None:
            raise ValueError("This operation requires policy logits")
        if require_value and self.value is None:
            raise ValueError("This operation requires a value output")
        if self.policy_logits is not None:
            if tuple(self.policy_logits) != tuple(head.name for head in action_spec.heads):
                raise ValueError("Policy logits must match ordered action heads")
            for head in action_spec.heads:
                value = _tensor(self.policy_logits[head.name], f"Logits {head.name}",
                                device=device, shape=batch_shape + (len(head.choices),))
                if not value.is_floating_point():
                    raise ValueError(f"Logits {head.name} must be floating point")
                _finite(value, f"Logits {head.name}")
        if self.value is not None:
            value = _tensor(self.value, "Value", device=device, shape=batch_shape)
            if not value.is_floating_point():
                raise ValueError("Value must be floating point")
            _finite(value, "Value")
        _extras(self.auxiliary, batch_shape, device, "Auxiliary")


def _resolve_cuda_device(device: torch.device | str) -> torch.device:
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


class ActorRng:
    """An explicitly owned, checkpointable PyTorch generator on one device.

    The owner chooses stream granularity (e.g. learner or per actor). No global
    RNG is used. Save/restore at checkpoint boundaries, not in the step loop.
    Identical streams require the same device, draw order and head layout.
    """

    def __init__(self, device: torch.device | str, seed: int) -> None:
        device = torch.device(device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Actor RNG supports CPU and CUDA devices")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("Actor RNG seed must be an unsigned 64-bit integer")
        device = _resolve_cuda_device(device)
        self._generator = torch.Generator(device=device).manual_seed(seed)
        self._device = device if device.type == "cuda" else self._generator.device

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def generator(self) -> torch.Generator:
        return self._generator

    def state_dict(self) -> dict[str, object]:
        return {"version": 1, "device": str(self.device), "state": self._generator.get_state().clone()}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if (not isinstance(state, Mapping) or set(state) != {"version", "device", "state"}
                or type(state["version"]) is not int or state["version"] != 1
                or not (state["device"] == str(self.device)
                        or state["device"] == "cuda" and self.device.type == "cuda")
                or not isinstance(state["state"], torch.Tensor)
                or state["state"].device.type != "cpu" or state["state"].dtype != torch.uint8
                or state["state"].ndim != 1):
            raise ValueError("Invalid or incompatible actor RNG state")
        try:
            self._generator.set_state(state["state"])
        except RuntimeError as error:
            raise ValueError("Invalid actor RNG state") from error


def categorical_actions(output: ModelOutput, spec: ActionSpec, batch_shape: tuple[int, ...],
                        device: torch.device, *, deterministic: bool, fixed: FixedActions,
                        rng: ActorRng) -> ActionBatch:
    """Sample ordered categorical indices, never drawing for fixed heads.

    Deterministic acting uses argmax. Stochastic acting samples inverse CDFs
    with the supplied generator. This helper preserves autograd in output
    tensors, but actions themselves are discrete and non-differentiable.
    """
    if type(deterministic) is not bool or not isinstance(rng, ActorRng):
        raise ValueError("A boolean deterministic flag and ActorRng are required")
    device = _resolve_cuda_device(device)
    if rng.device != device:
        raise ValueError(f"Actor RNG device {rng.device} differs from action device {device}")
    if len(batch_shape) != 1 or type(batch_shape[0]) is not int or batch_shape[0] < 1:
        raise ValueError("Acting requires a nonempty [B] batch")
    controls = _fixed(spec, fixed)
    if not isinstance(output, ModelOutput):
        raise ValueError("Agent forward must return ModelOutput")
    output.validate(spec, batch_shape, device, require_logits=True)
    selected = []
    for head in spec.heads:
        logits = output.policy_logits[head.name]
        if head.name in controls:
            action = torch.full(batch_shape, controls[head.name], dtype=torch.int64, device=device)
        elif deterministic:
            action = logits.argmax(dim=-1)
        else:
            logits = logits if logits.dtype == torch.float64 else logits.float()
            probabilities = logits.softmax(dim=-1)
            uniform = torch.rand(batch_shape + (1,), dtype=logits.dtype, device=device,
                                 generator=rng.generator)
            action = (uniform >= probabilities.cumsum(dim=-1)[..., :-1]).sum(dim=-1)
        selected.append(action)
    return ActionBatch(spec, torch.stack(selected, dim=-1), fixed=controls)


class Agent(nn.Module, ABC):
    """Stateless batched acting. Recurrent hidden state is not a v1 contract."""

    def __init__(self, observation_spec: ObservationSpec, action_spec: ActionSpec) -> None:
        super().__init__()
        if not isinstance(observation_spec, ObservationSpec) or not isinstance(action_spec, ActionSpec):
            raise ValueError("Agent requires observation and action specs")
        self.observation_spec = observation_spec
        self.action_spec = action_spec

    @abstractmethod
    def forward(self, obs: ObservationBatch) -> ModelOutput:
        raise NotImplementedError

    def act(self, obs: ObservationBatch, *, deterministic: bool, fixed: FixedActions,
            rng: ActorRng) -> ActionBatch:
        if not isinstance(obs, ObservationBatch) or obs.spec != self.observation_spec or len(obs.batch_shape) != 1:
            raise ValueError("Agent observation spec or batch shape is incompatible")
        return categorical_actions(self(obs), self.action_spec, obs.batch_shape, obs.device,
                                   deterministic=deterministic, fixed=fixed, rng=rng)


def validate_agent_parameters(agent: Agent) -> None:
    """Check floating/complex parameters and buffers after updates or loading."""
    if not isinstance(agent, Agent):
        raise ValueError("Parameter validation requires an Agent")
    for name, value in agent.named_parameters():
        _finite(_tensor(value, f"Agent parameter {name}"), f"Agent parameter {name}")
    for name, value in agent.named_buffers():
        _finite(_tensor(value, f"Agent buffer {name}"), f"Agent buffer {name}")


@dataclass(frozen=True, init=False)
class TrajectoryBatch:
    """Shared [T,B] transitions, optionally retaining pre-reset next observations.

    ``terminated`` is an environment terminal; ``truncated`` is an external
    cutoff. Both may be true when those coincide; a terminal transition must
    not bootstrap even if also truncated. ``episode_start`` marks the
    observation at the beginning of an episode. Identity and requested events/extras are
    supplied by the collector, not synthesized by this API; identities are
    nonnegative int64. In v1 next observations contain a nonempty ordered subset
    of observation fields. V2 also permits None. Retained fields are always
    true post-step, pre-reset observations, not the next episode's reset state.
    """

    observations: ObservationBatch
    next_observations: ObservationBatch | None
    actions: ActionBatch
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    episode_start: torch.Tensor
    actor_ids: torch.Tensor
    seat_ids: torch.Tensor
    events: Mapping[str, torch.Tensor]
    extras: Mapping[str, torch.Tensor]
    version: int = 1

    def __init__(self, *, observations: ObservationBatch, next_observations: ObservationBatch | None,
                 actions: ActionBatch, rewards: torch.Tensor, terminated: torch.Tensor,
                 truncated: torch.Tensor, episode_start: torch.Tensor,
                 actor_ids: torch.Tensor, seat_ids: torch.Tensor,
                 events: Mapping[str, torch.Tensor] | None = None,
                 extras: Mapping[str, torch.Tensor] | None = None, version: int = 1) -> None:
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported trajectory version")
        if (not isinstance(observations, ObservationBatch)
                or len(observations.batch_shape) != 2):
            raise ValueError("Trajectory requires compatible [T,B] observations and pre-reset next observations")
        if next_observations is None:
            if version == 1:
                raise ValueError("Trajectory requires compatible [T,B] observations and pre-reset next observations")
        else:
            if (not isinstance(next_observations, ObservationBatch)
                    or observations.batch_shape != next_observations.batch_shape
                    or observations.device != next_observations.device):
                raise ValueError("Trajectory requires compatible [T,B] observations and pre-reset next observations")
            next_fields = next_observations.spec.fields
            next_names = {item.name for item in next_fields}
            if tuple(item for item in observations.spec.fields if item.name in next_names) != next_fields:
                raise ValueError("Next observation fields must be an ordered subset of observation fields")
        shape, device = observations.batch_shape, observations.device
        if not isinstance(actions, ActionBatch) or actions.batch_shape != shape or actions.device != device:
            raise ValueError("Trajectory actions differ from observation shape or device")
        actions.validate(fixed={}, device=device, batch_shape=shape)
        rewards = _tensor(rewards, "Rewards", device=device, shape=shape)
        if not rewards.is_floating_point():
            raise ValueError("Rewards must be floating point")
        _finite(rewards, "Rewards")
        masks = {}
        for name, value in (("terminated", terminated), ("truncated", truncated), ("episode_start", episode_start)):
            masks[name] = _tensor(value, name, device=device, dtype=torch.bool, shape=shape)
        for name, value in (("actor_ids", actor_ids), ("seat_ids", seat_ids)):
            _tensor(value, name, device=device, dtype=torch.int64, shape=shape)
            _check((value >= 0).all(), f"{name} must be nonnegative")
        for name, value in (("observations", observations), ("next_observations", next_observations),
                            ("actions", actions), ("rewards", rewards), ("actor_ids", actor_ids),
                            ("seat_ids", seat_ids), *masks.items()):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "events", _extras({} if events is None else events, shape, device, "Events"))
        object.__setattr__(self, "extras", _extras({} if extras is None else extras, shape, device, "Trajectory extras"))
        object.__setattr__(self, "version", version)


@dataclass(frozen=True)
class CollectionRequirements:
    """Optional data a collector must explicitly provide; core fields are required.

    V2 post_step_extras are derived from pre-reset observations and stored in
    trajectory extras. Their names must not overlap acting extras. The
    requirements and trajectory versions must match.
    """

    events: frozenset[str] = frozenset()
    extras: frozenset[str] = frozenset()
    observation_fields: frozenset[str] = frozenset()
    next_observation_fields: frozenset[str] = frozenset()
    version: int = 1
    post_step_extras: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version not in (1, 2):
            raise ValueError("Unsupported collection requirements version")
        for names in (self.events, self.extras, self.observation_fields,
                      self.next_observation_fields, self.post_step_extras):
            if not isinstance(names, frozenset):
                raise ValueError("Collection requirements must be frozensets")
            for name in names:
                _identifier(name, "Collection requirement")
        if self.version == 1 and self.post_step_extras:
            raise ValueError("Post-step extras require collection requirements version 2")
        if self.extras & self.post_step_extras:
            raise ValueError("Acting and post-step extras must have distinct names")

    def validate(self, batch: TrajectoryBatch) -> None:
        if not isinstance(batch, TrajectoryBatch):
            raise ValueError("Collection requirements need a trajectory")
        if batch.version != self.version:
            raise ValueError("Trajectory and collection requirements version differ")
        next_fields = batch.next_observations.fields if batch.next_observations is not None else {}
        if (self.events - batch.events.keys() or self.extras - batch.extras.keys()
                or self.post_step_extras - batch.extras.keys()
                or self.observation_fields - batch.observations.fields.keys()
                or self.next_observation_fields - next_fields.keys()):
            raise ValueError("Trajectory is missing requested observations, events or extras (including post-step outputs)")


class Trainer(ABC):
    """Trainer owns exploration, learning, optimizer and its own checkpoint state."""

    @abstractmethod
    def act(self, obs: ObservationBatch, *, fixed: FixedActions, rng: ActorRng) -> ActionBatch:
        raise NotImplementedError

    def post_step(self, obs: ObservationBatch, *, actions: ActionBatch,
                  fixed: FixedActions) -> Mapping[str, torch.Tensor]:
        """Consume borrowed post-step, pre-reset observations for requested extras.

        The collector calls this only when post_step_extras are requested. It
        must verify the requested names and copy the returned tensors into
        trajectory extras before reset. Observations and returned tensors may
        alias reusable producer buffers.
        """
        raise NotImplementedError("Trainer does not implement post_step")

    @abstractmethod
    def update(self, batch: TrajectoryBatch) -> Mapping[str, float | torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def state_dict(self) -> Mapping[str, object]:
        raise NotImplementedError

    @abstractmethod
    def load_state_dict(self, state: Mapping[str, object]) -> None:
        raise NotImplementedError


class AgentFactory(Protocol):
    def __call__(self, *, observation_spec: ObservationSpec, action_spec: ActionSpec,
                 options: object) -> Agent: ...


class TrainerFactory(Protocol):
    def __call__(self, *, agent: Agent, observation_spec: ObservationSpec,
                 action_spec: ActionSpec, device: torch.device, options: object) -> Trainer: ...


@dataclass(frozen=True)
class Capabilities:
    host: bool = True
    resident: bool = False

    def __post_init__(self) -> None:
        if type(self.host) is not bool or type(self.resident) is not bool or not (self.host or self.resident):
            raise ValueError("Capabilities must select at least one backend")

    def require(self, backend: str) -> None:
        if backend not in ("host", "resident") or not getattr(self, backend):
            raise ValueError(f"Plugin does not support backend {backend!r}")


@dataclass(frozen=True)
class Registration:
    factory: Callable[..., object]
    options_type: type
    capabilities: Capabilities


_AGENTS: dict[tuple[str, int], Registration] = {}
_TRAINERS: dict[tuple[str, int], Registration] = {}


def _register(registry: dict[tuple[str, int], Registration], name: str, version: int,
              factory: Callable[..., object], options_type: type, capabilities: Capabilities) -> None:
    _identifier(name, "Registry name")
    if type(version) is not int or version < 1 or not callable(factory) or not isinstance(options_type, type):
        raise ValueError("Registration requires a positive version, callable factory and options type")
    if not isinstance(capabilities, Capabilities):
        raise ValueError("Registration requires declared capabilities")
    key = (name, version)
    if key in registry:
        raise ValueError(f"Already registered: {name} version {version}")
    registry[key] = Registration(factory, options_type, capabilities)


def register_agent(name: str, version: int, factory: AgentFactory, *, options_type: type,
                   capabilities: Capabilities = Capabilities()) -> None:
    _register(_AGENTS, name, version, factory, options_type, capabilities)


def register_trainer(name: str, version: int, factory: TrainerFactory, *, options_type: type,
                     capabilities: Capabilities = Capabilities()) -> None:
    _register(_TRAINERS, name, version, factory, options_type, capabilities)


def _registration(registry: dict[tuple[str, int], Registration], name: str, version: int) -> Registration:
    _identifier(name, "Registry name")
    if type(version) is not int or version < 1:
        raise ValueError("Registry version must be a positive integer")
    try:
        return registry[(name, version)]
    except KeyError:
        raise ValueError(f"Not registered: {name} version {version}") from None


def agent_registration(name: str, version: int) -> Registration:
    return _registration(_AGENTS, name, version)


def trainer_registration(name: str, version: int) -> Registration:
    return _registration(_TRAINERS, name, version)


def _options(registration: Registration, options: object) -> None:
    if not isinstance(options, registration.options_type):
        raise ValueError("Factory requires an instance of its declared, already-validated options type")


def create_agent(name: str, version: int, *, observation_spec: ObservationSpec,
                 action_spec: ActionSpec, options: object, backend: str = "host") -> Agent:
    registration = agent_registration(name, version)
    registration.capabilities.require(backend)
    _options(registration, options)
    if not isinstance(observation_spec, ObservationSpec) or not isinstance(action_spec, ActionSpec):
        raise ValueError("Agent factory requires observation and action specs")
    agent = registration.factory(observation_spec=observation_spec, action_spec=action_spec, options=options)
    if (not isinstance(agent, Agent) or agent.observation_spec != observation_spec
            or agent.action_spec != action_spec):
        raise ValueError("Agent factory returned an incompatible agent")
    return agent


def create_trainer(name: str, version: int, *, agent: Agent, observation_spec: ObservationSpec,
                   action_spec: ActionSpec, device: torch.device | str, options: object,
                   backend: str = "host") -> Trainer:
    registration = trainer_registration(name, version)
    registration.capabilities.require(backend)
    _options(registration, options)
    if (not isinstance(agent, Agent) or agent.observation_spec != observation_spec
            or agent.action_spec != action_spec):
        raise ValueError("Trainer agent and specs are incompatible")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Trainer device must be CPU or CUDA")
    trainer = registration.factory(agent=agent, observation_spec=observation_spec,
                                   action_spec=action_spec, device=device, options=options)
    if not isinstance(trainer, Trainer):
        raise ValueError("Trainer factory must return a Trainer")
    return trainer
