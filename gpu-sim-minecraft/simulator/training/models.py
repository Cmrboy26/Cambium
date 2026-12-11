"""Trusted, versioned factories for standalone actor-critic architectures."""

from copy import deepcopy
import importlib
import json

import torch
import torch.nn as nn

from backend.fast_rl_model import ActorCritic, BridgeActorCritic
from simulator.training.agent_api import (ActionSpec, ActorRng, Agent, CategoricalActionSpec,
                                          ModelOutput, ObservationBatch, ObservationFieldSpec,
                                          ObservationSpec, agent_registration, create_agent,
                                          validate_actions, validate_agent_parameters)
from simulator.training.contract import fingerprint, validate_bridge_observation_descriptor, validate_contract
from simulator.training.model_options import resolve_options


MODEL_REGISTRY = {}
AGENT_CHECKPOINT_FORMATS = frozenset(("minecraft_sim_agent_training", "minecraft_sim_agent_policy"))
INFERENCE_CHECKPOINT_FORMATS = AGENT_CHECKPOINT_FORMATS | {"minecraft_sim_ppo"}


def load_trusted_models(modules):
    if not isinstance(modules, (list, tuple)):
        raise ValueError("Trusted model modules must be a list")
    for name in modules:
        if not isinstance(name, str) or not name or not all(part.isidentifier() for part in name.split(".")):
            raise ValueError("Trusted model module must be a dotted Python module name")
        importlib.import_module(name)


def register_model(name, version, factory):
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError("Model name must be an identifier")
    if type(version) is not int or version < 1:
        raise ValueError("Model version must be a positive integer")
    if not callable(factory):
        raise ValueError("Model factory must be callable")
    key = (name, version)
    if key in MODEL_REGISTRY:
        raise ValueError(f"Model is already registered: {name} version {version}")
    MODEL_REGISTRY[key] = factory


def validate_model_descriptor(descriptor):
    if (not isinstance(descriptor, dict)
            or set(descriptor) != {"format", "version", "name", "model_version", "options"}
            or descriptor["format"] != "minecraft_sim_model"
            or type(descriptor["version"]) is not int or descriptor["version"] != 1
            or not isinstance(descriptor["name"], str) or not descriptor["name"].isidentifier()
            or type(descriptor["model_version"]) is not int or descriptor["model_version"] < 1
            or not isinstance(descriptor["options"], dict)):
        raise ValueError("Invalid model architecture descriptor")
    try:
        encoded = json.dumps(descriptor["options"], allow_nan=False, sort_keys=True)
        if json.loads(encoded) != descriptor["options"]:
            raise ValueError("Model options must contain only JSON values")
    except (TypeError, ValueError) as error:
        raise ValueError("Model options must contain only finite JSON values") from error
    return deepcopy(descriptor)


def legacy_model_descriptor(bridge_observation):
    if bridge_observation is not None:
        validate_bridge_observation_descriptor(bridge_observation)
    return {"format": "minecraft_sim_model", "version": 1,
            "name": "bridge_voxel" if bridge_observation is not None else "scalar_mlp",
            "model_version": 1, "options": {}}


def checkpoint_model_descriptor(metadata, bridge_observation):
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint is missing model metadata")
    return (validate_model_descriptor(metadata["model"]) if "model" in metadata
            else legacy_model_descriptor(bridge_observation))


def model_factory(descriptor):
    descriptor = validate_model_descriptor(descriptor)
    factory = MODEL_REGISTRY.get((descriptor["name"], descriptor["model_version"]))
    try:
        registration = agent_registration(descriptor["name"], descriptor["model_version"])
    except ValueError:
        registration = None
    if factory is not None and registration is not None:
        raise ValueError("Model identity is registered as both a legacy model and an agent")
    if factory is None and registration is None:
        raise ValueError(f"Model is not registered: {descriptor['name']} version {descriptor['model_version']}")
    return factory if factory is not None else registration.factory


def _agent_registration(descriptor):
    if (descriptor["name"], descriptor["model_version"]) in MODEL_REGISTRY:
        return None
    return agent_registration(descriptor["name"], descriptor["model_version"])


def resolve_model_descriptor(descriptor):
    """Resolve trusted agent defaults before persisting or comparing an identity."""
    descriptor = validate_model_descriptor(descriptor)
    model_factory(descriptor)
    registration = _agent_registration(descriptor)
    if registration is not None:
        _, descriptor["options"] = resolve_options(registration.options_type, descriptor["options"])
    return descriptor


def _specs(policy, observation_dim, bridge_observation, action_sizes):
    if policy is None:
        raise ValueError("Registered agents require the complete semantic policy contract, not just action sizes")
    policy = validate_contract(policy)
    if (policy["observation_dim"] != observation_dim
            or dict(zip(policy["action_names"], policy["action_sizes"])) != action_sizes
            or tuple(policy["action_names"]) != tuple(action_sizes)):
        raise ValueError("Agent policy contract differs from model dimensions or ordered action heads")
    fields = [ObservationFieldSpec("scalar", (observation_dim,), torch.float32)]
    if bridge_observation is not None:
        descriptor = validate_bridge_observation_descriptor(bridge_observation)
        fields.extend((
            ObservationFieldSpec("match", (len(descriptor["match_features"]),), torch.float32),
            ObservationFieldSpec("voxels", tuple(descriptor["voxel_shape"]), torch.uint8,
                                 categories=tuple(range(descriptor["voxel_categories"])),
                                 perspective=descriptor["voxel_perspective"],
                                 timing=descriptor["sampling"]),
        ))
    return (ObservationSpec(tuple(fields)),
            ActionSpec(tuple(CategoricalActionSpec(action["name"], tuple(action["values"]))
                             for action in policy["actions"])))


class AgentModelAdapter(nn.Module):
    """Expose a registered agent to legacy PPO without changing its own weights."""

    def __init__(self, agent, bridge_observation, observation_dim):
        super().__init__()
        self.agent = agent
        self.action_names = tuple(head.name for head in agent.action_spec.heads)
        self.observation_dim = observation_dim
        if bridge_observation is not None:
            self.descriptor = deepcopy(bridge_observation)
            self.match_dim = len(bridge_observation["match_features"])

    def observations(self, inputs):
        fields = inputs if isinstance(inputs, dict) else {"scalar": inputs}
        return ObservationBatch(self.agent.observation_spec, fields)

    def forward(self, inputs):
        if getattr(self.agent.act, "__func__", None) is not Agent.act:
            raise ValueError("Legacy PPO forward cannot reproduce an overridden Agent.act")
        obs = self.observations(inputs)
        output = self.agent(obs)
        if not isinstance(output, ModelOutput):
            raise ValueError("Agent forward must return ModelOutput")
        output.validate(self.agent.action_spec, obs.batch_shape, obs.device,
                        require_logits=True, require_value=True)
        return output.policy_logits, output.value

    def act(self, inputs, *, deterministic, fixed, rng):
        obs = self.observations(inputs)
        actions = self.agent.act(obs, deterministic=deterministic, fixed=fixed, rng=rng)
        validate_actions(actions, obs, self.agent.action_spec, fixed=fixed)
        return actions.indices


def validate_agent_policy(model, policy):
    if isinstance(model, AgentModelAdapter):
        if validate_contract(policy) != model._mcsim_policy:
            raise ValueError("Agent semantic policy contract differs from the model")


def validate_checkpoint_identity(model, descriptor, *, required=False):
    if ((required or isinstance(model, AgentModelAdapter))
            and json.dumps(model_identity(model), sort_keys=True, allow_nan=False)
            != json.dumps(descriptor, sort_keys=True, allow_nan=False)):
        raise ValueError("Checkpoint agent options must contain the complete resolved configuration")


def validate_inference_checkpoint(saved):
    """Validate metadata without importing or constructing a trainer."""
    if (not isinstance(saved, dict) or not isinstance(saved.get("format"), str)
            or saved["format"] not in INFERENCE_CHECKPOINT_FORMATS
            or type(saved.get("version")) is not int or saved["version"] != 1
            or not isinstance(saved.get("metadata"), dict)):
        raise ValueError("Unsupported policy checkpoint envelope")
    metadata = saved["metadata"]
    if saved["format"] in AGENT_CHECKPOINT_FORMATS:
        if not {"model", "schema", "contract", "controls"} <= metadata.keys():
            raise ValueError("Agent checkpoint requires model, policy and control descriptors")
        validate_model_descriptor(metadata["model"])
        if fingerprint(metadata["schema"]) != fingerprint(metadata["contract"]):
            raise ValueError("Checkpoint policy descriptors disagree")
        if "bridge_observation" in metadata:
            validate_bridge_observation_descriptor(metadata["bridge_observation"])
            scenario = metadata.get("scenario")
            bridge = scenario.get("experimental_bridge") if isinstance(scenario, dict) else None
            mode = bridge.get("mode") if isinstance(bridge, dict) else None
            if mode != {"name": "bridge", "version": 1} or type(mode.get("version")) is not int:
                raise ValueError("Structured checkpoint is missing its Bridge scenario")
        if not isinstance(metadata["controls"], dict):
            raise ValueError("Checkpoint controls must be an object")
        from simulator.training.policies import fixed_indices
        fixed_indices(metadata["contract"], metadata["controls"])
        if type(metadata.get("players_per_environment")) is not int or metadata["players_per_environment"] != 2:
            raise ValueError("Checkpoint must describe two players")
        if saved["format"] == "minecraft_sim_agent_training":
            research = saved.get("research")
            plan = research.get("plan") if isinstance(research, dict) else None
            if not isinstance(plan, dict):
                raise ValueError("Agent training checkpoint is missing its resolved plan")
            if "bridge_observation" in plan:
                validate_bridge_observation_descriptor(plan["bridge_observation"])
            try:
                plan_model = json.dumps(plan.get("model"), sort_keys=True, allow_nan=False)
                metadata_model = json.dumps(metadata["model"], sort_keys=True, allow_nan=False)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("Invalid agent training checkpoint model descriptor") from error
            if (plan_model != metadata_model
                    or fingerprint(plan.get("policy")) != fingerprint(metadata["contract"])
                    or ("bridge_observation" in plan) != ("bridge_observation" in metadata)
                    or plan.get("bridge_observation") != metadata.get("bridge_observation")):
                raise ValueError("Agent training checkpoint plan and policy descriptors disagree")
    return metadata


def load_inference_weights(model, saved, *, strict_tensors=False):
    """Load unpickled weights; new envelopes must preserve tensor shapes and dtypes."""
    if strict_tensors:
        expected = model.state_dict()
        if (not isinstance(saved, dict) or saved.keys() != expected.keys()
                or any(not isinstance(value, torch.Tensor) or not isinstance(expected[name], torch.Tensor)
                       or value.layout != torch.strided or expected[name].layout != torch.strided
                       or value.shape != expected[name].shape or value.dtype != expected[name].dtype
                       for name, value in saved.items())):
            raise ValueError("Checkpoint model tensors do not match its contract")
        if any((value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all()
               for value in saved.values()):
            raise ValueError("Checkpoint contains non-finite model tensors")
    try:
        model.load_state_dict(saved, strict=True)
    except (TypeError, RuntimeError, KeyError) as error:
        raise ValueError("Checkpoint model parameters do not match its contract") from error
    if not all(torch.isfinite(value).all() for value in (*model.parameters(), *model.buffers())):
        raise ValueError("Checkpoint contains non-finite parameters")


def actor_rng_for_generator(generator):
    """Use the controller's existing checkpointed stream for an agent."""
    rng = ActorRng(generator.device, 0)
    rng._generator = generator
    return rng


def bridge_model_descriptor(model):
    if isinstance(model, BridgeActorCritic):
        return model.descriptor
    return getattr(model, "_mcsim_bridge_observation", None)


def model_identity(model):
    descriptor = getattr(model, "_mcsim_model_descriptor", None)
    if descriptor is not None:
        return deepcopy(descriptor)
    if type(model) is ActorCritic:
        return legacy_model_descriptor(None)
    if type(model) is BridgeActorCritic:
        return legacy_model_descriptor(model.descriptor)
    return type(model)


def validate_structured_model(model, policy):
    descriptor = validate_bridge_observation_descriptor(bridge_model_descriptor(model))
    if isinstance(model, BridgeActorCritic):
        sizes = [getattr(model.policy, f"{name}_head").out_features for name in model.action_names]
    else:
        sizes = getattr(model, "_mcsim_action_sizes", None)
    if (model.observation_dim != policy["observation_dim"]
            or model.match_dim != len(descriptor["match_features"])
            or model.action_names != tuple(policy["action_names"])
            or sizes != policy["action_sizes"]):
        raise ValueError("Structured Bridge model and scalar policy are incompatible")
    return descriptor


def create_model(descriptor, observation_dim, bridge_observation, hidden_dim, action_sizes, *,
                 policy=None, backend="host"):
    descriptor = validate_model_descriptor(descriptor)
    factory = model_factory(descriptor)
    registration = _agent_registration(descriptor)
    if registration is not None:
        observation_spec, action_spec = _specs(policy, observation_dim, bridge_observation, action_sizes)
        options, resolved = resolve_options(registration.options_type, descriptor["options"])
        agent = create_agent(descriptor["name"], descriptor["model_version"],
                             observation_spec=observation_spec, action_spec=action_spec,
                             options=options, backend=backend)
        validate_agent_parameters(agent)
        model = AgentModelAdapter(agent, bridge_observation, observation_dim)
        model._mcsim_action_sizes = list(action_sizes.values())
        model._mcsim_model_descriptor = {**descriptor, "options": resolved}
        model._mcsim_policy = validate_contract(policy)
        if bridge_observation is not None:
            model._mcsim_bridge_observation = deepcopy(bridge_observation)
        sample = torch.zeros(2, observation_dim, dtype=torch.float32)
        inputs = sample if bridge_observation is None else {
            "scalar": sample, "match": torch.zeros(2, model.match_dim, dtype=torch.float32),
            "voxels": torch.zeros(2, *bridge_observation["voxel_shape"], dtype=torch.uint8)}
        was_training = model.training
        try:
            model.eval()
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                obs = model.observations(inputs)
                output = agent(obs)
                if not isinstance(output, ModelOutput):
                    raise ValueError("Agent forward must return ModelOutput")
                output.validate(action_spec, obs.batch_shape, obs.device)
        finally:
            model.train(was_training)
        return model
    model = factory(observation_dim=observation_dim, bridge_observation=deepcopy(bridge_observation),
                    hidden_dim=hidden_dim, action_sizes=dict(action_sizes), options=deepcopy(descriptor["options"]))
    if not isinstance(model, nn.Module) or getattr(model, "action_names", None) != tuple(action_sizes):
        raise ValueError("Model factory must return a torch module with the configured action names")
    if bridge_observation is not None:
        observation = validate_bridge_observation_descriptor(bridge_observation)
        if (getattr(model, "descriptor", None) != observation
                or getattr(model, "observation_dim", None) != observation_dim
                or getattr(model, "match_dim", None) != len(observation["match_features"])):
            raise ValueError("Structured model attributes differ from its observation contract")
        model._mcsim_bridge_observation = deepcopy(observation)
    model._mcsim_action_sizes = list(action_sizes.values())
    model._mcsim_model_descriptor = deepcopy(descriptor)
    sample = torch.zeros(2, observation_dim, dtype=torch.float32)
    inputs = sample if bridge_observation is None else {
        "scalar": sample, "match": torch.zeros(2, model.match_dim, dtype=torch.float32),
        "voxels": torch.zeros(2, *observation["voxel_shape"], dtype=torch.uint8)}
    was_training = model.training
    try:
        model.eval()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            logits, values = model(inputs)
        if (not isinstance(logits, dict) or tuple(logits) != tuple(action_sizes)
                or any(not isinstance(logits[name], torch.Tensor)
                       or logits[name].shape != (2, size) or logits[name].device.type != "cpu"
                       or not torch.is_floating_point(logits[name]) or not torch.isfinite(logits[name]).all()
                       for name, size in action_sizes.items())
                or not isinstance(values, torch.Tensor) or values.shape != (2,) or values.device.type != "cpu"
                or not torch.is_floating_point(values) or not torch.isfinite(values).all()):
            raise ValueError("Model outputs differ from the finite logits/value contract")
    finally:
        model.train(was_training)
    return model


def _scalar_model(*, observation_dim, bridge_observation, hidden_dim, action_sizes, options):
    if bridge_observation is not None or options:
        raise ValueError("Scalar MLP requires scalar observations and no model options")
    return ActorCritic(observation_dim, hidden_dim, movement_bins=9, action_sizes=action_sizes)


def _bridge_model(*, observation_dim, bridge_observation, hidden_dim, action_sizes, options):
    if bridge_observation is None or options:
        raise ValueError("Bridge voxel model requires Bridge observations and no model options")
    return BridgeActorCritic(observation_dim, bridge_observation, hidden_dim, action_sizes)


register_model("scalar_mlp", 1, _scalar_model)
register_model("bridge_voxel", 1, _bridge_model)
