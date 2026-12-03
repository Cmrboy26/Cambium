"""Versioned setup descriptors and trusted trainer option resolution."""

from copy import deepcopy
import json
import keyword


def validate_algorithm_descriptor(value):
    if (type(value) is not dict
            or set(value) != {"format", "version", "name", "algorithm_version", "options"}
            or value["format"] != "minecraft_sim_algorithm"
            or type(value["version"]) is not int or value["version"] != 1
            or not isinstance(value["name"], str)
            or not value["name"].isidentifier() or keyword.iskeyword(value["name"]) or value["name"].startswith("_")
            or type(value["algorithm_version"]) is not int or value["algorithm_version"] < 1
            or type(value["options"]) is not dict):
        raise ValueError("Invalid training algorithm descriptor")
    try:
        if json.loads(json.dumps(value, allow_nan=False)) != value:
            raise ValueError("Algorithm options must contain only JSON values")
    except (TypeError, ValueError) as error:
        raise ValueError("Algorithm options must be finite JSON data") from error
    return deepcopy(value)


def descriptor_from_identity(identity):
    if (type(identity) is not dict or set(identity) != {"name", "version", "options"}):
        raise ValueError("Checkpoint is missing trainer identity")
    return validate_algorithm_descriptor({"format": "minecraft_sim_algorithm", "version": 1,
        "name": identity["name"], "algorithm_version": identity["version"], "options": identity["options"]})


def resolve_algorithm(plan, *, name=None, version=None, options=None, saved_identity=None, implicit=False):
    """Resolve plan, checkpoint and explicit CLI choices; never import plugin modules."""
    from simulator.training.agent_api import trainer_registration
    from simulator.training.model_options import resolve_options

    authored = validate_algorithm_descriptor(plan["algorithm"]) if "algorithm" in plan else None
    saved = descriptor_from_identity(saved_identity) if saved_identity is not None else None
    if name is None and authored is None and saved is None and not implicit:
        if version is not None or options is not None:
            raise ValueError("Trainer version/options require --trainer or an algorithm in the plan")
        return None, None
    selected_name = name if name is not None else (saved or authored or {"name": "ppo"})["name"]
    source = authored if authored and authored["name"] == selected_name else None
    checkpoint = saved if saved and saved["name"] == selected_name else None
    selected_version = version if version is not None else (
        checkpoint["algorithm_version"] if checkpoint else source["algorithm_version"] if source else 1)
    descriptor = validate_algorithm_descriptor({"format": "minecraft_sim_algorithm", "version": 1,
        "name": selected_name, "algorithm_version": selected_version, "options": {}})
    defaults = ({key: value for key, value in plan["learner"].items() if key != "hidden_dim"}
                if selected_name == "ppo" and selected_version == 1 else {})
    if source and source["algorithm_version"] == selected_version:
        defaults.update(source["options"])
    if checkpoint and checkpoint["algorithm_version"] == selected_version:
        defaults.update(checkpoint["options"])
    if options is not None:
        if type(options) is not dict:
            raise ValueError("Trainer options must be a JSON object")
        defaults.update(options)
    if selected_name == "ppo" and selected_version == 1:
        from simulator.training import ppo_adapter  # Register built-in PPO, never checkpoint code.
    registration = trainer_registration(selected_name, selected_version)
    typed, resolved = resolve_options(registration.options_type, defaults)
    descriptor["options"] = resolved
    if saved is not None and descriptor != saved:
        raise ValueError("Registered trainer identity or options differ from checkpoint")
    return descriptor, typed
