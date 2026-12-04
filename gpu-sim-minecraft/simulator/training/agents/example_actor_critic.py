"""A small spatial voxel agent and one-step actor-critic trainer, independent of PPO."""

from dataclasses import asdict, dataclass, field
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from simulator.training.agent_api import (
    Agent, Capabilities, CollectionRequirements, ModelOutput, Trainer, categorical_actions,
    register_agent, register_trainer, validate_agent_parameters,
)
from simulator.training.model_options import resolve_options
from simulator.training.trainer_support import (
    action_with_extras, checked_output, fixed_mask, flatten_observations, require_trajectory,
)


@dataclass(frozen=True)
class VoxelOptions:
    channels: int = field(default=8, metadata={"min": 1, "max": 128})
    hidden_dim: int = field(default=64, metadata={"min": 1, "max": 4096})


class SpatialVoxelAgent(Agent):
    """Keep coarse spatial bins and act on batches using the caller's RNG."""

    def __init__(self, *, observation_spec, action_spec, options):
        super().__init__(observation_spec, action_spec)
        if not isinstance(options, VoxelOptions):
            raise ValueError("SpatialVoxelAgent requires VoxelOptions")
        options, _ = resolve_options(VoxelOptions, asdict(options))
        fields = {item.name: item for item in observation_spec.fields}
        if (set(fields) != {"scalar", "match", "voxels"}
                or fields["scalar"].dtype != torch.float32 or len(fields["scalar"].shape) != 1
                or fields["match"].dtype != torch.float32 or len(fields["match"].shape) != 1
                or fields["voxels"].dtype != torch.uint8 or fields["voxels"].shape != (5, 9, 9)
                or fields["voxels"].categories != (0, 1, 2, 3, 4)):
            raise ValueError("SpatialVoxelAgent requires scalar, match and five-category Bridge voxels")
        self.encoder = nn.Sequential(
            nn.Conv3d(5, options.channels, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv3d(options.channels, options.channels, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d((2, 3, 3)), nn.Flatten())
        width = fields["scalar"].shape[0] + fields["match"].shape[0] + options.channels * 18
        self.hidden = nn.Sequential(nn.Linear(width, options.hidden_dim), nn.ReLU())
        self.heads = nn.ModuleDict({head.name: nn.Linear(options.hidden_dim, len(head.choices))
                                    for head in action_spec.heads})
        self.value_head = nn.Linear(options.hidden_dim, 1)

    def forward(self, obs):
        if obs.spec != self.observation_spec or len(obs.batch_shape) != 1:
            raise ValueError("Spatial voxel observation spec or batch shape differs")
        voxels = F.one_hot(obs.voxels.to(torch.long), num_classes=5).movedim(-1, 1).to(obs.scalar.dtype)
        features = self.hidden(torch.cat((obs.scalar, obs.match, self.encoder(voxels)), dim=-1))
        return ModelOutput({head.name: self.heads[head.name](features) for head in self.action_spec.heads},
                           self.value_head(features).squeeze(-1))


@dataclass(frozen=True)
class ActorCriticOptions:
    lr: float = field(default=0.0003, metadata={"min": 0.0})
    gamma: float = field(default=0.99, metadata={"min": 0.0, "max": 1.0})
    value_coef: float = field(default=0.5, metadata={"min": 0.0})
    entropy_coef: float = field(default=0.01, metadata={"min": 0.0})
    max_grad_norm: float = field(default=0.5, metadata={"min": 0.0})

    def validate_options(self):
        if self.lr <= 0 or self.max_grad_norm <= 0:
            raise ValueError("Actor-critic lr and max_grad_norm must be positive")


class OneStepActorCriticTrainer(Trainer):
    """Batched TD(0) actor-critic using actual post-step next observations."""

    def __init__(self, *, agent, observation_spec, action_spec, device, options):
        if not isinstance(options, ActorCriticOptions):
            raise ValueError("Trainer requires ActorCriticOptions")
        options, _ = resolve_options(ActorCriticOptions, asdict(options))
        if agent.observation_spec != observation_spec or agent.action_spec != action_spec:
            raise ValueError("Actor-critic agent and specs differ")
        self.agent, self.options = agent, options
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.type not in ("cpu", "cuda") or any(p.device != self.device for p in agent.parameters()):
            raise ValueError("Actor-critic agent parameters must be on the trainer device")
        self.optimizer = torch.optim.Adam(agent.parameters(), lr=options.lr)
        self.updates = 0
        self.samples_seen = 0
        self.requirements = CollectionRequirements(
            extras=frozenset(("ac_fixed",)),
            observation_fields=frozenset(item.name for item in observation_spec.fields),
            next_observation_fields=frozenset(item.name for item in observation_spec.fields))

    @torch.no_grad()
    def act(self, obs, *, fixed, rng):
        if obs.spec != self.agent.observation_spec or obs.device != self.device or len(obs.batch_shape) != 1:
            raise ValueError("Actor-critic acting observations are incompatible")
        output = checked_output(self.agent, obs)
        actions = categorical_actions(output, self.agent.action_spec, obs.batch_shape, obs.device,
                                      deterministic=False, fixed=fixed, rng=rng)
        return action_with_extras(actions, {"ac_fixed": fixed_mask(actions, fixed)}, fixed)

    def update(self, batch):
        require_trajectory(batch, self.agent, self.device, self.requirements)
        shape = batch.observations.batch_shape
        mask = batch.extras["ac_fixed"]
        if mask.dtype != torch.bool or mask.shape != batch.actions.indices.shape:
            raise ValueError("ac_fixed must be a bool [T,B,H] tensor")
        output = checked_output(self.agent, flatten_observations(batch.observations))
        with torch.no_grad():
            next_values = checked_output(self.agent, flatten_observations(batch.next_observations)).value.reshape(shape)
            targets = batch.rewards + self.options.gamma * (~batch.terminated) * next_values
        values = output.value.reshape(shape)
        advantage = targets - values
        log_prob = torch.zeros_like(values)
        entropy = torch.zeros_like(values)
        for column, head in enumerate(self.agent.action_spec.heads):
            logits = output.policy_logits[head.name].reshape(*shape, -1)
            distribution = torch.distributions.Categorical(logits=logits)
            active = ~mask[..., column]
            log_prob = log_prob + distribution.log_prob(batch.actions.indices[..., column]) * active
            entropy = entropy + distribution.entropy() * active
        policy_loss = -(log_prob * advantage.detach()).mean()
        value_loss = 0.5 * advantage.square().mean()
        loss = policy_loss + self.options.value_coef * value_loss - self.options.entropy_coef * entropy.mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite actor-critic loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.parameters(), self.options.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        validate_agent_parameters(self.agent)
        self.updates += 1
        self.samples_seen += shape[0] * shape[1]
        return {"loss": loss.detach(), "policy_loss": policy_loss.detach(),
                "value_loss": value_loss.detach(), "entropy": entropy.detach().mean()}

    def state_dict(self):
        return {"version": 1, "options": asdict(self.options), "updates": self.updates,
                "samples_seen": self.samples_seen, "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state):
        if (not isinstance(state, Mapping)
                or set(state) != {"version", "options", "updates", "samples_seen", "optimizer"}
                or type(state["version"]) is not int or state["version"] != 1
                or state["options"] != asdict(self.options)
                or type(state["updates"]) is not int or state["updates"] < 0
                or type(state["samples_seen"]) is not int or state["samples_seen"] < 0
                or not isinstance(state["optimizer"], Mapping)):
            raise ValueError("Incompatible actor-critic trainer state")
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates, self.samples_seen = state["updates"], state["samples_seen"]
        validate_agent_parameters(self.agent)


register_agent("spatial_voxel", 1, SpatialVoxelAgent, options_type=VoxelOptions,
               capabilities=Capabilities(host=True, resident=True))
register_trainer("one_step_actor_critic", 1, OneStepActorCriticTrainer, options_type=ActorCriticOptions,
                 capabilities=Capabilities(host=True, resident=True))
