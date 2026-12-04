"""Helpers shared by the standalone trainer adapters, not a collector."""

import torch

from simulator.training.agent_api import ActionBatch, ModelOutput, ObservationBatch


def flatten_observations(obs):
    if len(obs.batch_shape) != 2:
        raise ValueError("Trainer requires [T,B] observations")
    return ObservationBatch(obs.spec, {name: value.flatten(0, 1)
                                       for name, value in obs.fields.items()})


def require_trajectory(batch, agent, device, requirements):
    requirements.validate(batch)
    if (batch.observations.spec != agent.observation_spec
            or (batch.version == 1 and batch.next_observations.spec != agent.observation_spec)
            or batch.actions.spec != agent.action_spec
            or batch.observations.device != device):
        raise ValueError("Trajectory specs or device differ from the trainer")


def checked_output(agent, obs):
    output = agent(obs)
    if not isinstance(output, ModelOutput):
        raise ValueError("Agent forward must return ModelOutput")
    output.validate(agent.action_spec, obs.batch_shape, obs.device,
                    require_logits=True, require_value=True)
    return output


def fixed_mask(actions, fixed):
    actions.validate(fixed=fixed)
    mask = torch.zeros_like(actions.indices, dtype=torch.bool)
    for column, head in enumerate(actions.spec.heads):
        if head.name in fixed:
            mask[..., column] = True
    return mask


def fixed_controls(batch, name):
    mask = batch.extras[name]
    if mask.dtype != torch.bool or mask.shape != batch.actions.indices.shape:
        raise ValueError(f"{name} must be a bool [T,B,H] tensor")
    first_mask = mask[0, 0]
    first_action = batch.actions.indices[0, 0]
    if not torch.equal(mask, first_mask.expand_as(mask)):
        raise ValueError("PPO requires the same fixed heads throughout a trajectory")
    if not torch.all((batch.actions.indices == first_action) | ~mask):
        raise ValueError("PPO requires the same fixed indices throughout a trajectory")
    return {head.name: int(first_action[index].item())
            for index, head in enumerate(batch.actions.spec.heads) if first_mask[index].item()}


def action_with_extras(actions, extras, fixed):
    return ActionBatch(actions.spec, actions.indices, extras=extras, fixed=fixed)
