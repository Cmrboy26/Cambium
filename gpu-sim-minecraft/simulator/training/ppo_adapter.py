"""Standalone legacy model and PPO trainer adapters for the agent API."""

from dataclasses import asdict, dataclass, field
from typing import Literal, Mapping

import torch
from torch import nn

from simulator.training.agent_api import (
    ActionBatch, ActorRng, Agent, Capabilities, CollectionRequirements, ModelOutput,
    ObservationBatch, Trainer, _finite, register_trainer, validate_actions, validate_agent_parameters,
)
from simulator.training.model_options import resolve_options
from simulator.training.ppo import compute_gae, optimize
from simulator.training.trainer_support import (
    action_with_extras, checked_output, fixed_controls, fixed_mask,
    flatten_observations, require_trajectory,
)


def _sample_validated(output, spec, obs, fixed, rng, *, deterministic, style):
    if not isinstance(rng, ActorRng) or rng.device != obs.device:
        raise ValueError("Actor RNG must match the observation device")
    # Validate fixed metadata before drawing any random numbers.
    if not isinstance(fixed, Mapping):
        raise ValueError("Fixed actions must be a mapping")
    heads = {head.name: head for head in spec.heads}
    for name, index in fixed.items():
        if name not in heads or type(index) is not int or not 0 <= index < len(heads[name].choices):
            raise ValueError(f"Invalid fixed action for head {name!r}")
    controls = fixed
    selected = []
    log_prob = torch.zeros_like(output.value)
    for head in spec.heads:
        logits = output.policy_logits[head.name]
        if head.name in controls:
            action = torch.full(obs.batch_shape, controls[head.name], dtype=torch.long, device=obs.device)
        else:
            # Logits were already checked; Categorical's Python validation synchronizes CUDA.
            distribution = (torch.distributions.Categorical(logits=logits, validate_args=False)
                            if style == "host" else None)
            if deterministic:
                action = logits.argmax(dim=-1)
            elif style == "host":
                # Categorical.sample uses multinomial, with the caller's actor stream instead of global RNG.
                action = torch.multinomial(distribution.probs, 1, generator=rng.generator).squeeze(-1)
            else:
                uniform = torch.rand(logits.shape, dtype=logits.dtype, device=logits.device,
                                     generator=rng.generator)
                uniform = uniform.clamp_min(torch.finfo(logits.dtype).tiny)
                action = (logits - torch.log(-torch.log(uniform))).argmax(dim=-1)
            log_prob = log_prob + (logits.log_softmax(dim=-1).gather(-1, action.unsqueeze(-1)).squeeze(-1)
                                   if style == "resident" else distribution.log_prob(action))
        selected.append(action)
    return ActionBatch(spec, torch.stack(selected, dim=-1), fixed=controls), log_prob


class LegacyAgent(Agent):
    """Adapt a legacy tuple-output model while exposing its original weight keys."""

    def __init__(self, model, observation_spec, action_spec, *, sample_style="host"):
        super().__init__(observation_spec, action_spec)
        if (not isinstance(model, nn.Module)
                or getattr(model, "action_names", None) != tuple(h.name for h in action_spec.heads)
                or sample_style not in ("host", "resident")):
            raise ValueError("Legacy model, action ordering or sampling style is incompatible")
        self.legacy = model
        self.sample_style = sample_style

    def forward(self, obs):
        if not isinstance(obs, ObservationBatch) or obs.spec != self.observation_spec or len(obs.batch_shape) != 1:
            raise ValueError("Legacy agent observation spec or batch shape is incompatible")
        inputs = obs.scalar if tuple(obs.fields) == ("scalar",) else dict(obs.fields)
        logits, value = self.legacy(inputs)
        output = ModelOutput(logits, value)
        output.validate(self.action_spec, obs.batch_shape, obs.device, require_logits=True, require_value=True)
        return output

    def act(self, obs, *, deterministic, fixed, rng):
        if type(deterministic) is not bool:
            raise ValueError("deterministic must be a boolean")
        output = self(obs)
        output.validate(self.action_spec, obs.batch_shape, obs.device, require_logits=True, require_value=True)
        return _sample_validated(output, self.action_spec, obs, fixed, rng,
                                 deterministic=deterministic, style=self.sample_style)[0]

    def state_dict(self, *args, **kwargs):
        return self.legacy.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return self.legacy.load_state_dict(state_dict, strict=strict, assign=assign)


@dataclass(frozen=True)
class PPOOptions:
    lr: float = field(default=0.0003, metadata={"min": 0.0})
    epochs: int = field(default=4, metadata={"min": 1})
    minibatch_size: int = field(default=1024, metadata={"min": 1})
    gamma: float = field(default=0.99, metadata={"min": 0.0, "max": 1.0})
    gae_lambda: float = field(default=0.95, metadata={"min": 0.0, "max": 1.0})
    clip_eps: float = field(default=0.2, metadata={"min": 0.0, "max": 1.0})
    vf_coef: float = field(default=0.5, metadata={"min": 0.0})
    ent_coef: float = field(default=0.01, metadata={"min": 0.0})
    max_grad_norm: float = field(default=0.5, metadata={"min": 0.0})
    sample_style: Literal["host", "resident"] = "host"

    def validate_options(self):
        if self.lr <= 0 or self.max_grad_norm <= 0 or not 0 < self.clip_eps < 1:
            raise ValueError("PPO lr and max_grad_norm must be positive and clip_eps strictly between 0 and 1")


class _OptimizeModel(nn.Module):
    """Translate the existing optimize/policy_actions interface to the shared agent."""

    def __init__(self, agent):
        super().__init__()
        self.agent = agent
        self.action_names = tuple(head.name for head in agent.action_spec.heads)

    def forward(self, fields):
        obs = ObservationBatch(self.agent.observation_spec, fields)
        output = checked_output(self.agent, obs)
        return output.policy_logits, output.value


class PPOTrainer(Trainer):
    """PPO over shared transitions using host v1 or resident v2 collection.

    Resident collection is opt-in and uses one batched ActorRng stream: actors
    are not isolated and changing batch order changes their random draws. Host
    collection retains its existing per-actor streams. A resident runtime must
    require explicit ``PPOOptions(sample_style="resident")``.
    """

    def __init__(self, *, agent, observation_spec, action_spec, device, options):
        if not isinstance(options, PPOOptions):
            raise ValueError("PPOTrainer requires PPOOptions")
        options, _ = resolve_options(PPOOptions, asdict(options))
        if agent.observation_spec != observation_spec or agent.action_spec != action_spec:
            raise ValueError("PPO agent and specs differ")
        self.agent, self.options = agent, options
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.type not in ("cpu", "cuda") or any(p.device != self.device for p in agent.parameters()):
            raise ValueError("PPO agent parameters must be on the trainer device")
        self.optimizer = torch.optim.Adam(agent.parameters(), lr=options.lr, eps=1e-5)
        self.updates = 0
        self.requirements = CollectionRequirements(
            extras=frozenset(("ppo_log_prob", "ppo_value", "ppo_fixed")),
            observation_fields=frozenset(field.name for field in observation_spec.fields),
            next_observation_fields=frozenset(field.name for field in observation_spec.fields))
        self.resident_requirements = CollectionRequirements(
            extras=self.requirements.extras, observation_fields=self.requirements.observation_fields,
            version=2, post_step_extras=frozenset(("ppo_next_value",)))

    @torch.no_grad()
    def act(self, obs, *, fixed, rng):
        if obs.spec != self.agent.observation_spec or obs.device != self.device or len(obs.batch_shape) != 1:
            raise ValueError("PPO acting observations are incompatible")
        output = checked_output(self.agent, obs)
        actions, log_prob = _sample_validated(output, self.agent.action_spec, obs, fixed, rng,
                                              deterministic=False, style=self.options.sample_style)
        return action_with_extras(actions, {"ppo_log_prob": log_prob, "ppo_value": output.value,
                                           "ppo_fixed": fixed_mask(actions, fixed)}, fixed)

    @torch.no_grad()
    def post_step(self, obs, *, actions, fixed):
        if (not isinstance(obs, ObservationBatch) or obs.spec != self.agent.observation_spec
                or obs.device != self.device or len(obs.batch_shape) != 1):
            raise ValueError("PPO post-step observations are incompatible")
        validate_actions(actions, obs, self.agent.action_spec, fixed=fixed)
        return {"ppo_next_value": checked_output(self.agent, obs).value}

    def update(self, batch):
        requirements = self.resident_requirements if getattr(batch, "version", None) == 2 else self.requirements
        require_trajectory(batch, self.agent, self.device, requirements)
        shape = batch.observations.batch_shape
        names = ("ppo_log_prob", "ppo_value", "ppo_next_value") if batch.version == 2 else (
            "ppo_log_prob", "ppo_value")
        for name in names:
            tensor = batch.extras[name]
            if tensor.shape != shape or not tensor.is_floating_point():
                raise ValueError(f"{name} must be a floating [T,B] tensor")
            _finite(tensor, name)
        controls = fixed_controls(batch, "ppo_fixed")
        with torch.no_grad():
            if batch.version == 1:
                next_output = checked_output(self.agent, flatten_observations(batch.next_observations))
                next_values = next_output.value.reshape(shape)
            else:
                next_values = batch.extras["ppo_next_value"].detach()
            old_values = batch.extras["ppo_value"].detach()
            advantages, returns = compute_gae(
                batch.rewards, old_values, next_values, batch.terminated, batch.truncated,
                self.options.gamma, self.options.gae_lambda)
        rollout = {"observations": dict(batch.observations.fields), "actions": batch.actions.indices,
                   "log_probs": batch.extras["ppo_log_prob"].detach(), "values": old_values,
                   "advantages": advantages, "returns": returns, "fixed_actions": controls}
        stats = optimize(_OptimizeModel(self.agent), self.optimizer, rollout,
                         self.options.epochs, self.options.minibatch_size, learner=asdict(self.options))
        validate_agent_parameters(self.agent)
        self.updates += 1
        return stats

    def state_dict(self):
        return {"version": 1, "options": asdict(self.options), "updates": self.updates,
                "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state):
        if (not isinstance(state, Mapping) or set(state) != {"version", "options", "updates", "optimizer"}
                or type(state["version"]) is not int or state["version"] != 1
                or state["options"] != asdict(self.options)
                or type(state["updates"]) is not int or state["updates"] < 0
                or not isinstance(state["optimizer"], Mapping)):
            raise ValueError("Incompatible PPO trainer state")
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
        validate_agent_parameters(self.agent)

    def load_legacy_optimizer(self, optimizer_state, *, updates):
        """Restore an already contract-validated minecraft_sim_ppo optimizer."""
        if not isinstance(optimizer_state, Mapping) or type(updates) is not int or updates < 0:
            raise ValueError("Invalid legacy PPO optimizer state or update count")
        self.optimizer.load_state_dict(optimizer_state)
        self.updates = updates
        validate_agent_parameters(self.agent)


register_trainer("ppo", 1, PPOTrainer, options_type=PPOOptions,
                 capabilities=Capabilities(host=True, resident=True))
