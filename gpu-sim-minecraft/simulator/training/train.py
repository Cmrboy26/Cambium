"""Train a resolved experiment compiled from arena, environment, policy and plan."""

import argparse
import json
from pathlib import Path

from simulator.training.compiler import LEARNER_DEFAULTS, _learner
from simulator.training.environment import ROOT
from simulator.training.ppo import compute_gae, metadata, optimize


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def json_object(value):
    try:
        result = json.loads(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected a JSON object") from error
    if not isinstance(result, dict):
        raise argparse.ArgumentTypeError("Expected a JSON object")
    return result


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", help="Version 2 training plan; defaults to the shield/axe curriculum")
    parser.add_argument("--resume", help="Resume a resolved-experiment checkpoint with fresh episodes")
    parser.add_argument("--initialize", help="Initialize compatible weights for a new experiment")
    parser.add_argument("--migrate-legacy-ppo", action="store_true",
                        help="Explicitly migrate a compatible resident legacy PPO resume to registered PPO")
    parser.add_argument("--start-stage", help="Start a new plan at this stage; may be combined with --initialize")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rollout-backend", choices=("host", "cuda-resident", "auto"), default="host",
                        help="Collection backend; auto falls back to host for unsupported plans")
    parser.add_argument("--envs", type=positive, help="Worlds: default 16 CPU / 8192 CUDA; restored on resume")
    parser.add_argument("--updates", type=positive, default=100, help="Maximum additional PPO updates")
    parser.add_argument("--rollout-steps", type=positive, help="Ticks per rollout: default 128; restored on resume")
    parser.add_argument("--threads", type=positive, default=4)
    parser.add_argument("--profile-every", type=int, default=0,
                        help="Profile collection every N global updates; 0 disables profiling")
    parser.add_argument("--library", help="Explicit native training DLL/SO")
    parser.add_argument("--trusted-model-module", action="append", default=[],
                        help="Explicitly import a trusted Python module that registers model factories")
    parser.add_argument("--trusted-trainer-module", action="append", default=[],
                        help="Explicitly trust a trainer registration module")
    parser.add_argument("--resolved-options", help="Immutable per-run resolved model options JSON snapshot")
    parser.add_argument("--trainer", help="Opt in to a registered v1 trainer")
    parser.add_argument("--trainer-version", type=positive, help="Registered trainer version (default 1)")
    parser.add_argument("--trainer-options", type=json_object, help="Trainer options as a JSON object")
    parser.add_argument("--output", help="Run directory; default timestamp or resumed checkpoint directory")
    parser.add_argument("--save-every", type=positive, default=10)
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--replay-every", type=int, default=0, help="Completed training episodes between replay samples")
    replay.add_argument("--replay-every-updates", type=int, default=0,
                        help="Global PPO updates between single replay samples; independent of episode count")
    parser.add_argument("--replay-dir", help="Replay directory; default OUTPUT/replays")
    parser.add_argument("--hidden-dim", type=positive, help="Override plan learner width for a new experiment")
    parser.add_argument("--epochs", type=positive, help="Override plan learner PPO epochs")
    parser.add_argument("--minibatch-size", type=positive, help="Override plan learner minibatch size")
    parser.add_argument("--lr", type=float, help="Override plan learner learning rate")
    for name in ("gamma", "gae_lambda", "clip_eps", "vf_coef", "ent_coef", "max_grad_norm"):
        parser.add_argument("--" + name.replace("_", "-"), type=float,
                            help=f"Override plan learner {name} (default {LEARNER_DEFAULTS[name]})")
    parser.add_argument("--max-ticks", type=positive, help="Explicit override of all episode limits for smoke checks")
    options = parser.parse_args(argv)
    if options.profile_every < 0:
        parser.error("profile-every must be nonnegative")
    if options.envs is not None and options.envs > 65536:
        parser.error("envs must be <=65536")
    if options.hidden_dim is not None and options.hidden_dim > 4096:
        parser.error("hidden-dim must be <=4096")
    if options.max_ticks is not None and options.max_ticks > 1000000:
        parser.error("max-ticks must be <=1000000")
    try:
        _learner({name: getattr(options, name) for name in LEARNER_DEFAULTS if getattr(options, name) is not None})
    except ValueError as error:
        parser.error(str(error))
    if options.initialize and options.resume:
        parser.error("Choose --initialize or --resume, not both")
    if options.migrate_legacy_ppo and (not options.resume or not options.output):
        parser.error("--migrate-legacy-ppo requires --resume and a new --output directory")
    if options.start_stage and options.resume:
        parser.error("Choose --start-stage for a new run or --resume to restore checkpoint progress")
    if (options.replay_every < 0 or options.replay_every_updates < 0
            or options.replay_dir and not (options.replay_every or options.replay_every_updates)):
        parser.error("Replay intervals must be nonnegative; replay-dir requires an enabled replay interval")
    if not options.plan and not options.resume:
        options.plan = str(ROOT / "simulator/setups/curricula/shield-axe-curriculum.json")
    if options.plan:
        options.plan = str(Path(options.plan).resolve())
    if options.resolved_options:
        try:
            from simulator.training.plans import load_plan
            from simulator.training.submit_form import resolve_model_configuration, resume_trainer_identity

            if not options.plan:
                raise ValueError("A resolved options snapshot requires an explicit plan")
            with open(options.resolved_options, encoding="utf-8") as stream:
                snapshot = json.load(stream)
            if type(snapshot) is not dict or type(snapshot.get("model")) is not dict:
                raise ValueError("Invalid resolved options snapshot")
            model = snapshot["model"]
            if type(model.get("options")) is not dict:
                raise ValueError("Invalid resolved model options")
            plan = load_plan(options.plan)
            for name in LEARNER_DEFAULTS:
                if getattr(options, name) is not None:
                    plan["learner"][name] = getattr(options, name)
            expected = resolve_model_configuration(
                plan, options.trusted_model_module, model["options"], snapshot.get("legacy_hidden_dim"),
                trainer_modules=options.trusted_trainer_module, trainer_name=options.trainer,
                trainer_version=options.trainer_version, trainer_options=options.trainer_options,
                saved_identity=resume_trainer_identity(options.resume))
            if json.dumps(expected, sort_keys=True) != json.dumps(snapshot, sort_keys=True):
                raise ValueError("Resolved options snapshot does not match the selected plan and trusted schema")
            if "legacy_hidden_dim" in snapshot:
                if options.hidden_dim is not None and options.hidden_dim != snapshot["legacy_hidden_dim"]:
                    raise ValueError("hidden-dim differs from the resolved options snapshot")
                options.hidden_dim = snapshot["legacy_hidden_dim"]
            elif options.hidden_dim is not None and options.hidden_dim != model["options"].get("hidden_dim"):
                raise ValueError("hidden-dim differs from the resolved model options")
            options.resolved_snapshot = snapshot
        except (ValueError, OSError, ImportError) as error:
            parser.error(str(error))
    return options


def main(argv=None):
    from simulator.training.research import run
    return run(arguments(argv))


if __name__ == "__main__":
    raise SystemExit(main())
