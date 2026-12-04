"""SSH artifact protocol tests using local subprocesses instead of a cluster."""

import base64
import contextlib
from dataclasses import dataclass, field
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from typing import Literal
from unittest.mock import patch

from simulator.training.rosie import (
    REMOTE_SCRIPT, SESSION_SCRIPT, Rosie, configure, connect_terminal, connection_id, ensure_connection,
    main, session_path, session_response, valid_name,
)


class SubmissionFormTests(unittest.TestCase):
    def values(self):
        from simulator.training.submit_form import LEARNER_FIELDS
        from simulator.training.compiler import LEARNER_DEFAULTS
        return {"JOB_NAME": "test", "ROLLOUT_BACKEND": "host", "WORKLOAD_PRESET": "custom", "DURATION_PRESET": "custom",
            "TIME": "1-00:00:00", "ENVS": "8192", "UPDATES": "1500",
                "ROLLOUT": "128", "CPUS": "8", "MEMORY": "24G", "THREADS": "auto", "REPLAY": "0",
                "PROFILE_EVERY": "0", "SAVE_EVERY": "10", "RESUME": "", "INITIALIZE": "",
                "START_STAGE": "", "DEPENDENCY": "none",
                **{key: str(LEARNER_DEFAULTS[name]) for key, name in LEARNER_FIELDS.items()}}

    def test_resident_eligibility_uses_resolved_trusted_plugin_options(self):
        from dataclasses import asdict, replace
        from simulator.training import agent_api, models, ppo_adapter, research
        from simulator.training.compiler import LEARNER_DEFAULTS
        from simulator.training.submit_form import backend_status, normalize, resident_reason

        @dataclass
        class Options:
            pass

        @dataclass
        class TrainerOptions:
            rate: float = 1.0

        def plugin_reason(architecture, algorithm, options):
            name, version = architecture["name"], architecture["model_version"]
            if (name, version) in models.MODEL_REGISTRY and (name, version) not in (
                    ("bridge_voxel", 1), ("scalar_mlp", 1)):
                return f"Legacy model {name!r} does not declare resident capabilities"
            if name not in ("scalar_mlp", "bridge_voxel"):
                if not agent_api.agent_registration(name, version).capabilities.resident:
                    return "agent does not support resident"
            if not agent_api.trainer_registration(algorithm["name"], algorithm["algorithm_version"]).capabilities.resident:
                return "trainer does not support resident"
            if algorithm["name"] == "ppo" and options.sample_style != "resident":
                return "sample_style must be resident"
            return None

        capable = agent_api.Capabilities(resident=True)
        ppo = agent_api.trainer_registration("ppo", 1)
        with patch.dict(agent_api._AGENTS), patch.dict(agent_api._TRAINERS), patch.dict(models.MODEL_REGISTRY), \
                patch.object(research, "resident_unsupported", return_value=None) as native, \
                patch.object(research, "resident_plugin_unsupported", side_effect=plugin_reason, create=True) as plugin:
            agent_api._TRAINERS[("ppo", 1)] = replace(ppo, capabilities=capable)
            agent_api.register_agent("rosie_resident_agent", 1, lambda **kwargs: None,
                                     options_type=Options, capabilities=capable)
            agent_api.register_agent("rosie_host_agent", 1, lambda **kwargs: None, options_type=Options)
            agent_api.register_trainer("rosie_resident_trainer", 1, lambda **kwargs: None,
                                       options_type=TrainerOptions, capabilities=capable)
            agent_api.register_trainer("rosie_host_trainer", 1, lambda **kwargs: None,
                                       options_type=TrainerOptions)
            model = {"format": "minecraft_sim_model", "version": 1, "name": "rosie_resident_agent",
                     "model_version": 1, "options": {}}
            plan = {"learner": dict(LEARNER_DEFAULTS), "model": model}

            self.assertIsNone(resident_reason(plan, modules=(), trainer_name="rosie_resident_trainer"))
            self.assertEqual(plugin.call_args.args[0], model)
            self.assertIsInstance(plugin.call_args.args[2], TrainerOptions)
            host_model = {**plan, "model": {**model, "name": "rosie_host_agent"}}
            self.assertIn("agent", resident_reason(host_model, modules=(), trainer_name="rosie_resident_trainer"))
            self.assertIn("trainer", resident_reason(plan, modules=(), trainer_name="rosie_host_trainer"))
            self.assertIn("trainer", resident_reason(plan, trainer_name="rosie_host_trainer"))

            reason = resident_reason(plan, modules=())
            self.assertIn("sample_style", reason)
            self.assertIn("Auto will use host", backend_status("auto", reason))
            with self.assertRaisesRegex(ValueError, "sample_style"):
                normalize({**self.values(), "ROLLOUT_BACKEND": "cuda-resident"}, unsupported=reason)
            self.assertEqual(normalize({**self.values(), "ROLLOUT_BACKEND": "host"}, unsupported=reason)[0]
                             ["ROLLOUT_BACKEND"], "host")
            self.assertIsNone(resident_reason(plan, modules=(), trainer_options={"sample_style": "resident"}))
            algorithm = {"format": "minecraft_sim_algorithm", "version": 1, "name": "ppo",
                         "algorithm_version": 1, "options": {"sample_style": "resident"}}
            authored = {**plan, "algorithm": algorithm}
            self.assertIsNone(resident_reason(authored, modules=()))
            self.assertIn("sample_style", resident_reason(authored, modules=(), trainer_options={"sample_style": "host"}))
            saved = {"name": "ppo", "version": 1,
                     "options": asdict(ppo_adapter.PPOOptions(sample_style="resident"))}
            self.assertIsNone(resident_reason(plan, modules=(), saved_identity=saved))
            with self.assertRaisesRegex(ValueError, "differ from checkpoint"):
                resident_reason(plan, modules=(), saved_identity=saved, trainer_options={"sample_style": "host"})

            legacy = {"learner": dict(LEARNER_DEFAULTS)}
            self.assertIsNone(resident_reason(legacy, modules=(), trainer_name="rosie_resident_trainer"))
            bridge_legacy = {**legacy, "model": {**model, "name": "bridge_voxel"}}
            self.assertIsNone(resident_reason(bridge_legacy, modules=(), trainer_name="rosie_resident_trainer"))
            models.register_model("rosie_legacy_custom", 1, lambda **kwargs: None)
            custom_legacy = {**legacy, "model": {**model, "name": "rosie_legacy_custom"}}
            self.assertIn("does not declare resident capabilities",
                          resident_reason(custom_legacy, modules=(), trainer_name="rosie_resident_trainer"))
            plugin.reset_mock()
            self.assertIsNone(resident_reason(legacy, modules=()))
            plugin.assert_not_called()
            native.return_value = "multiple arenas"
            self.assertEqual(resident_reason(plan, modules=(), trainer_name="rosie_resident_trainer"), "multiple arenas")
            self.assertIn("multiple arenas", backend_status("auto", "multiple arenas"))

    def test_resident_eligibility_requires_trusted_registration(self):
        from simulator.training import agent_api, research
        from simulator.training.compiler import LEARNER_DEFAULTS
        from simulator.training.submit_form import resident_reason

        legacy = {"learner": dict(LEARNER_DEFAULTS)}
        model = {"format": "minecraft_sim_model", "version": 1, "name": "rosie_missing_agent",
                 "model_version": 1, "options": {}}
        with patch.object(research, "resident_unsupported", return_value=None), \
                patch("simulator.training.models.importlib.import_module") as importer:
            with self.assertRaisesRegex(ValueError, "explicitly trust"):
                resident_reason({**legacy, "model": model}, modules=())
            with self.assertRaisesRegex(ValueError, "Not registered"):
                resident_reason(legacy, modules=(), trainer_name="rosie_missing_trainer")
            with self.assertRaisesRegex(ValueError, "identity and options"):
                resident_reason(legacy, True, modules=())
            importer.assert_not_called()
            self.assertIsNone(resident_reason(legacy))
            self.assertIn("identity and options are required", resident_reason(legacy, True))

    def test_resident_eligibility_loads_only_explicitly_trusted_modules(self):
        from simulator.training import agent_api, research
        from simulator.training.compiler import LEARNER_DEFAULTS
        from simulator.training.submit_form import resident_reason

        @dataclass
        class Options:
            pass

        model = {"format": "minecraft_sim_model", "version": 1, "name": "rosie_trusted_agent",
                 "model_version": 1, "options": {}}
        plan = {"learner": dict(LEARNER_DEFAULTS), "model": model}

        def import_plugin(name):
            capabilities = agent_api.Capabilities(resident=True)
            if name == "trusted.rosie_agent":
                agent_api.register_agent("rosie_trusted_agent", 1, lambda **kwargs: None,
                                         options_type=Options, capabilities=capabilities)
            elif name == "trusted.rosie_trainer":
                agent_api.register_trainer("rosie_trusted_trainer", 1, lambda **kwargs: None,
                                           options_type=Options, capabilities=capabilities)
            elif name == "trusted.rosie_joint":
                agent_api.register_agent("rosie_joint_agent", 1, lambda **kwargs: None,
                                         options_type=Options, capabilities=capabilities)
                agent_api.register_trainer("rosie_joint_trainer", 1, lambda **kwargs: None,
                                           options_type=Options, capabilities=capabilities)
            else:
                raise AssertionError(name)

        with patch.dict(agent_api._AGENTS), patch.dict(agent_api._TRAINERS), \
                patch.object(research, "resident_unsupported", return_value=None), \
                patch.object(research, "resident_plugin_unsupported", return_value=None, create=True), \
                patch("simulator.training.models.importlib.import_module", side_effect=import_plugin) as importer:
            with self.assertRaisesRegex(ValueError, "explicitly trust"):
                resident_reason(plan, modules=(), trainer_name="rosie_trusted_trainer")
            importer.assert_not_called()
            self.assertIsNone(resident_reason(
                plan, modules=("trusted.rosie_agent",), trainer_modules=("trusted.rosie_trainer",),
                trainer_name="rosie_trusted_trainer"))
            self.assertEqual([call.args[0] for call in importer.call_args_list],
                             ["trusted.rosie_trainer", "trusted.rosie_agent"])
            joint = {**plan, "model": {**model, "name": "rosie_joint_agent"}}
            self.assertIsNone(resident_reason(
                joint, modules=(), trainer_modules=("trusted.rosie_joint",), trainer_name="rosie_joint_trainer"))

    def test_form_main_resolves_cli_and_saved_trainer_identity(self):
        from dataclasses import asdict, replace
        from simulator.training import agent_api, ppo_adapter, research
        from simulator.training.compiler import LEARNER_DEFAULTS
        from simulator.training.submit_form import main

        plan = {"stages": [{"advance": {"updates": 1}, "scenario": {}}],
                "learner": dict(LEARNER_DEFAULTS)}
        saved = {"name": "ppo", "version": 1,
                 "options": asdict(ppo_adapter.PPOOptions(sample_style="resident"))}
        ppo = agent_api.trainer_registration("ppo", 1)
        with patch.dict(agent_api._TRAINERS), \
                patch.object(research, "resident_unsupported", return_value=None), \
                patch.object(research, "resident_plugin_unsupported", return_value=None, create=True) as plugin, \
                patch("simulator.training.models.load_trusted_models") as loader, \
                patch("simulator.training.submit_form.load_plan", return_value=plan), \
                patch("simulator.training.submit_form.resume_trainer_identity", return_value=saved), \
                patch("simulator.training.submit_form.resume_details", return_value=(
                    {"world_count": 16, "rollout_steps": 128, "rollout_backend": "cuda-resident"}, {})), \
                patch("simulator.training.submit_form.SubmissionForm") as form, \
                contextlib.redirect_stdout(io.StringIO()):
            agent_api._TRAINERS[("ppo", 1)] = replace(ppo, capabilities=agent_api.Capabilities(resident=True))
            form.return_value.run.return_value = (self.values(), {})
            self.assertEqual(main(["--plan", "plan.json", "--recommend-backend", "--resume-default", "resume.pt",
                                   "--registered-trainer",
                                   "--trusted-trainer-module", "trusted.trainer", "--trainer", "ppo",
                                   "--trainer-options", '{"sample_style":"resident"}']), 0)
            self.assertEqual(form.call_args.args[0]["ROLLOUT_BACKEND"], "cuda-resident")
            self.assertEqual(form.call_args.args[0]["REPLAY"], "0")
            self.assertIsNone(form.call_args.kwargs["unsupported"])
            self.assertFalse(form.call_args.kwargs["registered_trainer"])
            self.assertEqual(plugin.call_args.args[2].sample_style, "resident")
            loader.assert_any_call(["trusted.trainer"])

    def test_form_refreshes_eligibility_for_edited_resume_identity(self):
        from dataclasses import asdict, replace
        from prompt_toolkit.output import DummyOutput
        from simulator.training import agent_api, ppo_adapter, research
        from simulator.training.compiler import LEARNER_DEFAULTS
        from simulator.training.submit_form import SubmissionForm, backend_status, model_configuration

        @dataclass
        class Options:
            pass

        def reason(_architecture, _algorithm, options):
            return None if options.sample_style == "resident" else "sample_style must be resident"

        ppo = agent_api.trainer_registration("ppo", 1)
        with patch.dict(agent_api._AGENTS), patch.dict(agent_api._TRAINERS), \
                patch.object(research, "resident_unsupported", return_value=None), \
                patch.object(research, "resident_plugin_unsupported", side_effect=reason, create=True), \
                patch("simulator.training.submit_form.check_model_resume"), \
                patch("simulator.training.submit_form.validate_checkpoints"), \
                patch("simulator.training.submit_form.resume_trainer_identity") as identity:
            agent_api._TRAINERS[("ppo", 1)] = replace(ppo, capabilities=agent_api.Capabilities(resident=True))
            agent_api.register_agent("rosie_resume_agent", 1, lambda **kwargs: None, options_type=Options,
                                     capabilities=agent_api.Capabilities(resident=True))
            plan = {"learner": dict(LEARNER_DEFAULTS), "model": {
                "format": "minecraft_sim_model", "version": 1, "name": "rosie_resume_agent",
                "model_version": 1, "options": {}}}
            _, schema = model_configuration(plan)
            identity.side_effect = lambda path: {"name": "ppo", "version": 1, "options": asdict(
                ppo_adapter.PPOOptions(sample_style="resident" if path == "resident.pt" else "host"))} if path else None
            form = SubmissionForm({**self.values(), "ROLLOUT_BACKEND": "cuda-resident"}, output=DummyOutput(),
                                  plan=plan, model_schema=schema, modules=(), algorithm_kwargs={})
            form.application.exit = unittest.mock.Mock()
            form.fields["RESUME"].buffer.text = "host.pt"
            self.assertIn("sample_style", form.unsupported)
            self.assertIn("Auto will use host", backend_status("auto", form.unsupported))
            form.submit.handler()
            self.assertIn("sample_style", form.error.text)
            form.application.exit.assert_not_called()
            form.fields["RESUME"].buffer.text = "resident.pt"
            self.assertIsNone(form.unsupported)
            loads = identity.call_count
            form.fields["GAMMA"].buffer.text = "0.95"
            self.assertEqual(identity.call_count, loads)
            saved_identity = identity.side_effect
            identity.side_effect = lambda path: saved_identity("host.pt")
            form.submit.handler()
            self.assertIn("sample_style", form.error.text)
            form.application.exit.assert_not_called()
            identity.side_effect = saved_identity
            form.fields["PROFILE_EVERY"].buffer.text = "1"
            form.submit.handler()
            self.assertIn("profiling disabled", form.error.text)
            form.application.exit.assert_not_called()
            form.fields["PROFILE_EVERY"].buffer.text = "0"
            form.submit.handler()
            form.application.exit.assert_called_once()

    def test_plan_picker_filters_paths_and_selects_with_keys(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from simulator.training.submit_form import PlanPicker, matching_plans
        plans = ["colten/cbridge1.json", "colten/cbridge2.json", "other/cbridge2.json"]
        self.assertEqual(matching_plans(plans, "COLTEN bridge2"), ["colten/cbridge2.json"])
        self.assertEqual(matching_plans(plans, "missing"), [])
        with create_pipe_input() as pipe:
            picker = PlanPicker(plans, input=pipe, output=DummyOutput())
            pipe.send_text("cbridge2\x1b[B\r")
            self.assertEqual(picker.run(), "other/cbridge2.json")

    def test_plan_picker_can_cancel(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from simulator.training.submit_form import PlanPicker
        with create_pipe_input() as pipe:
            picker = PlanPicker(["plan.json"], input=pipe, output=DummyOutput())
            pipe.send_text("\x03")
            with self.assertRaises(KeyboardInterrupt):
                picker.run()

    def test_bridge_replay_defaults_and_validation(self):
        from simulator.training.submit_form import normalize, replay_default
        duel = {"scenario": {}}
        bridge = {"scenario": {"bridge": {}}}
        self.assertEqual(replay_default({"stages": [duel]}), "50000")
        self.assertEqual(replay_default({"stages": [duel, bridge]}), "0")
        self.assertEqual(normalize(self.values(), bridge=True)[0]["REPLAY"], "0")
        for value in ("1", "0,5", "5,0"):
            with self.subTest(value=value):
                settings, sweep = normalize({**self.values(), "REPLAY": value}, bridge=True)
                self.assertEqual(settings["REPLAY"], value.split(",")[0])
                if "," in value:
                    self.assertEqual(sweep["values"], value.split(","))
        self.assertEqual(normalize({**self.values(), "REPLAY": "5"})[0]["REPLAY"], "5")

    def test_form_main_passes_resolved_replay_policy_to_form(self):
        from simulator.training.compiler import LEARNER_DEFAULTS
        from simulator.training.submit_form import main
        for bridge, expected in ((False, "50000"), (True, "0")):
            plan = {"stages": [{"advance": {"updates": 1}, "scenario": {"bridge": {}} if bridge else {}}],
                    "learner": LEARNER_DEFAULTS}
            with self.subTest(bridge=bridge), patch("simulator.training.submit_form.load_plan", return_value=plan), \
                    patch("simulator.training.submit_form.resident_reason", return_value=None), \
                    patch("simulator.training.submit_form.SubmissionForm") as form, contextlib.redirect_stdout(io.StringIO()):
                form.return_value.run.return_value = (self.values(), {})
                self.assertEqual(main(["--plan", "plan.json"]), 0)
                self.assertEqual(form.call_args.args[0]["REPLAY"], expected)
                self.assertEqual(form.call_args.kwargs["bridge"], bridge)

    def test_rollout_backend_choices_use_compatibility_reason(self):
        from simulator.training.submit_form import backend_status, normalize
        values = self.values()
        self.assertEqual(normalize({**values, "ROLLOUT_BACKEND": "cuda-resident"})[0]["ROLLOUT_BACKEND"],
                         "cuda-resident")
        with self.assertRaisesRegex(ValueError, "multiple arenas"):
            normalize({**values, "ROLLOUT_BACKEND": "cuda-resident"}, unsupported="multiple arenas")
        self.assertIn("multiple arenas", backend_status("auto", "multiple arenas"))
        self.assertIn("multiple arenas", backend_status("host", "multiple arenas"))
        self.assertEqual(normalize({**values, "ROLLOUT_BACKEND": "auto"}, unsupported="multiple arenas")[0]
                         ["ROLLOUT_BACKEND"], "auto")
        with self.assertRaisesRegex(ValueError, "Shared-GPU"):
            normalize({**values, "ROLLOUT_BACKEND": "cuda-resident"}, shared_gpu=True)
        for value in ("invalid", "host,auto"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize({**values, "ROLLOUT_BACKEND": value})

    def test_presets_change_only_their_own_setting_and_manual_edits_are_custom(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from simulator.training.submit_form import SubmissionForm, duration_presets, workload_presets
        workloads = workload_presets(8192)
        durations = duration_presets(600)
        self.assertEqual(workloads, {"small": 512, "medium": 2048, "large": 8192})
        self.assertEqual(durations, {"short": 20, "standard": 600, "extended": 1200})
        with create_pipe_input() as pipe:
            form = SubmissionForm(self.values(), input=pipe, output=DummyOutput(), workloads=workloads,
                                  durations=durations)
            form.fields["WORKLOAD_PRESET"].buffer.text = "medium"
            self.assertEqual(form.fields["ENVS"].text, "2048")
            self.assertEqual(form.fields["UPDATES"].text, "1500")
            form.fields["DURATION_PRESET"].buffer.text = "short"
            self.assertEqual(form.fields["UPDATES"].text, "20")
            self.assertEqual(form.fields["ENVS"].text, "2048")
            form.fields["ENVS"].buffer.text = "1234"
            self.assertEqual(form.fields["WORKLOAD_PRESET"].text, "custom")

    def test_resume_preflight_requires_original_backend_and_batch_shape(self):
        import torch
        from simulator.training.submit_form import validate_checkpoints
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "latest.pt"
            torch.save({"research": {"world_count": 2048, "rollout_steps": 128, "rollout_backend": "host"},
                        "metadata": {"hidden_dim": 512}}, checkpoint)
            values = {**self.values(), "RESUME": str(checkpoint), "ENVS": "2048", "HIDDEN": "512"}
            validate_checkpoints(values, None)
            for changes, expected in (({"ROLLOUT_BACKEND": "cuda-resident"}, "requires backend host"),
                                      ({"ROLLOUT_BACKEND": "auto"}, "requires backend host"),
                                      ({"ENVS": "8192"}, "Parallel worlds = 2048"),
                                      ({"ROLLOUT": "64"}, "Steps per rollout = 128"),
                                      ({"HIDDEN": "128"}, "Hidden width = 512")):
                with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, expected):
                    validate_checkpoints({**values, **changes}, None)

    def test_stage_change_updates_preset_without_overwriting_custom_budget(self):
        from prompt_toolkit.output import DummyOutput
        from simulator.training.submit_form import SubmissionForm, duration_presets, stage_budgets
        plan = {"stages": [{"name": "first", "advance": {"updates": 100}},
                           {"name": "last", "advance": {"updates": 200}}]}
        budgets = stage_budgets(plan)
        self.assertEqual(budgets, {"": 300, "first": 300, "last": 200})
        values = {**self.values(), "DURATION_PRESET": "standard", "UPDATES": "300"}
        form = SubmissionForm(values, output=DummyOutput(), durations=duration_presets(300), budgets=budgets)
        form.fields["START_STAGE"].buffer.text = "last"
        self.assertEqual(form.fields["UPDATES"].text, "200")
        form.fields["UPDATES"].buffer.text = "333"
        form.fields["START_STAGE"].buffer.text = "first"
        self.assertEqual(form.fields["UPDATES"].text, "333")
        self.assertEqual(form.fields["DURATION_PRESET"].text, "custom")

    def test_preset_and_backend_choices_cycle_with_arrow_keys(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from simulator.training.submit_form import ORDER, SubmissionForm, duration_presets, workload_presets
        with create_pipe_input() as pipe:
            form = SubmissionForm(self.values(), input=pipe, output=DummyOutput(),
                                  workloads=workload_presets(8192), durations=duration_presets(600))
            pipe.send_text("\x1b[B\x1b[C\x1b[B\x1b[C\x1b[B\x1b[C" + "\x1b[B" * (len(ORDER) - 3) + "\r")
            settings, _ = form.run()
        self.assertEqual(settings["ROLLOUT_BACKEND"], "auto")
        self.assertEqual(settings["ENVS"], "512")
        self.assertEqual(settings["UPDATES"], "20")

    def test_form_validates_numeric_sweeps_and_cpu_limits(self):
        from simulator.training.submit_form import normalize
        values = self.values()
        values["ENT_COEF"] = "0,0.01,0.02"
        settings, sweep = normalize(values, shared_gpu=True)
        self.assertEqual(settings["THREADS"], "2")
        self.assertEqual(sweep["variable"], "ENT_COEF")
        self.assertEqual(sweep["values"], ["0", "0.01", "0.02"])
        for changes in ({"LR": "0.0001,0.0003"}, {"ENT_COEF": "0.01,1e-2"}, {"GAMMA": "1.1"},
                        {"CLIP_EPS": "nan"}, {"THREADS": "4"}, {"ENT_COEF": "0.01,"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                normalize({**values, **changes}, shared_gpu=True)

    def test_form_validates_checkpoint_controls_and_timing_intervals(self):
        from simulator.training.submit_form import normalize
        values = self.values()
        for changes in ({"PROFILE_EVERY": "-1"}, {"PROFILE_EVERY": "0,10"}, {"SAVE_EVERY": "0"},
                        {"RESUME": "latest.pt", "INITIALIZE": "latest.pt"},
                        {"RESUME": "latest.pt", "START_STAGE": "duel"},
                        {"RESUME": "latest.pt,other.pt"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                normalize({**values, **changes})
        with self.assertRaisesRegex(ValueError, "shared-GPU"):
            normalize({**values, "SAVE_EVERY": "250"}, shared_gpu=True)
        settings, sweep = normalize({**values, "PROFILE_EVERY": "10", "SAVE_EVERY": "250",
                                     "RESUME": "", "START_STAGE": "duel"})
        self.assertEqual(settings["PROFILE_EVERY"], "10")
        self.assertEqual(settings["SAVE_EVERY"], "250")
        self.assertEqual(settings["START_STAGE"], "duel")
        self.assertEqual(sweep, {})

    def test_local_form_omits_slurm_resources_and_resolves_threads(self):
        from simulator.training.submit_form import LOCAL_ORDER, SubmissionForm, normalize
        values = {key: value for key, value in self.values().items()
                  if key not in ("TIME", "CPUS", "MEMORY", "DEPENDENCY")}
        settings, sweep = normalize(values, local=True)
        self.assertEqual(settings["THREADS"], str(min(4, os.cpu_count() or 1)))
        self.assertEqual(sweep, {})
        from prompt_toolkit.output import DummyOutput
        form = SubmissionForm(self.values(), local=True, output=DummyOutput())
        self.assertEqual(tuple(form.fields), LOCAL_ORDER)

    def test_arrow_navigation_editing_and_enter_on_submit(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from simulator.training.submit_form import ORDER, SubmissionForm
        with create_pipe_input() as pipe:
            form = SubmissionForm(self.values(), input=pipe, output=DummyOutput())
            pipe.send_text("\x15edited-name\x1b[B\x1b[A\x1b[B" + "\x1b[B" * (len(ORDER) - 1) + "\r")
            settings, sweep = form.run()
        self.assertEqual(settings["JOB_NAME"], "edited-name")
        self.assertEqual(sweep, {})

    def test_form_cancellation_does_not_return_settings(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from simulator.training.submit_form import SubmissionForm
        with create_pipe_input() as pipe:
            form = SubmissionForm(self.values(), input=pipe, output=DummyOutput())
            pipe.send_text("\x03")
            with self.assertRaises(KeyboardInterrupt):
                form.run()


class ModelSubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from simulator.training.agent_api import register_agent

        @dataclass
        class ConvolutionOptions:
            hidden_dim: int = field(default=128, metadata={"min": 1})
            channels: list[int] = field(default_factory=lambda: [8, 16])
            activation: Literal["relu", "tanh"] = "relu"
            use_match: bool = True

        @dataclass
        class NestedOptions:
            tags: list[str] = field(default_factory=list)

        @dataclass
        class LinearOptions:
            scale: float = field(default=1.0, metadata={"min": 0.0})
            offsets: list[int] = field(default_factory=list)
            nested: NestedOptions = field(default_factory=NestedOptions)

        register_agent("submission_conv", 1, lambda **kwargs: None, options_type=ConvolutionOptions)
        register_agent("submission_linear", 1, lambda **kwargs: None, options_type=LinearOptions)

    def plan(self, name, options):
        return {"learner": {"hidden_dim": 256}, "model": {
            "format": "minecraft_sim_model", "version": 1, "name": name,
            "model_version": 1, "options": options}}

    def test_schemas_precedence_width_and_json_fields(self):
        from simulator.training.submit_form import model_configuration, parse_model_fields, resolve_model_configuration
        plan = self.plan("submission_conv", {"hidden_dim": 64, "channels": [3, 5], "activation": "tanh"})
        _, schema = model_configuration(plan)
        fields = {"MODEL__hidden_dim": "96", "MODEL__channels": "[7, 9]",
                  "MODEL__activation": '"relu"', "MODEL__use_match": "false"}
        overrides = parse_model_fields(fields, schema)
        snapshot = resolve_model_configuration(plan, overrides=overrides, hidden_width=192)
        self.assertEqual(snapshot["model"]["options"],
                         {"hidden_dim": 192, "channels": [7, 9], "activation": "relu", "use_match": False})
        self.assertEqual(plan["model"]["options"]["channels"], [3, 5])
        linear = self.plan("submission_linear", {"offsets": [1, 2]})
        self.assertEqual(resolve_model_configuration(linear)["model"]["options"],
                         {"scale": 1.0, "offsets": [1, 2], "nested": {"tags": []}})
        with self.assertRaisesRegex(ValueError, "inapplicable"):
            resolve_model_configuration(linear, hidden_width=128)
        for bad in ({"hidden_dim": 0}, {"unknown": 1}, {"channels": [1, "2"]}, {"use_match": "false"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_model_configuration(plan, overrides=bad)
        with self.assertRaisesRegex(ValueError, "JSON"):
            parse_model_fields({**fields, "MODEL__channels": "[1,2"}, schema)

    def test_legacy_width_and_snapshot_are_immutable_and_exclusive(self):
        from simulator.training.submit_form import resolve_model_configuration, write_snapshot
        plan = {"learner": {"hidden_dim": 128}}
        snapshot = resolve_model_configuration(plan, hidden_width=512)
        self.assertEqual(snapshot["legacy_hidden_dim"], 512)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "one.json"
            write_snapshot(path, snapshot)
            self.assertEqual(json.loads(path.read_text()), snapshot)
            self.assertEqual(path.stat().st_mode & 0o777, 0o400)
            with self.assertRaises(FileExistsError):
                write_snapshot(path, snapshot)
            self.assertEqual(json.loads(path.read_text()), snapshot)
            link = Path(directory) / "link.json"
            link.symlink_to(path)
            with self.assertRaises(FileExistsError):
                write_snapshot(link, snapshot)
            self.assertEqual(json.loads(path.read_text()), snapshot)

    def test_schema_form_uses_model_controls_without_splitting_json_commas(self):
        from prompt_toolkit.output import DummyOutput
        from simulator.training.submit_form import SubmissionForm, model_configuration
        plan = self.plan("submission_conv", {"channels": [3, 5]})
        _, schema = model_configuration(plan)
        values = SubmissionFormTests().values()
        values.update({"MODEL__hidden_dim": "128", "MODEL__channels": "[3, 5]",
                       "MODEL__activation": '"relu"', "MODEL__use_match": "true"})
        form = SubmissionForm(values, output=DummyOutput(), plan=plan, model_schema=schema)
        self.assertNotIn("HIDDEN", form.fields)
        self.assertIn("MODEL__use_match", form.fields)
        form.application.exit = unittest.mock.Mock()
        form.fields["MODEL__hidden_dim"].buffer.text = "0"
        form.submit.handler()
        self.assertIn("options.hidden_dim", form.error.text)
        form.application.exit.assert_not_called()
        form.fields["MODEL__hidden_dim"].buffer.text = "128"
        form.fields["MODEL__channels"].buffer.text = "[7, 11]"
        form.submit.handler()
        settings, sweep = form.application.exit.call_args.kwargs["result"]
        self.assertEqual(json.loads(settings["MODEL_OPTIONS_JSON"])["channels"], [7, 11])
        self.assertEqual(sweep, {})

        linear = self.plan("submission_linear", {"offsets": [1, 2]})
        _, linear_schema = model_configuration(linear)
        linear_values = SubmissionFormTests().values()
        linear_values.update({"MODEL__scale": "1.5", "MODEL__offsets": "[1,2]",
                              "MODEL__nested": '{"tags":["one,two","three"]}'})
        linear_form = SubmissionForm(linear_values, output=DummyOutput(), plan=linear, model_schema=linear_schema)
        self.assertNotIn("MODEL__channels", linear_form.fields)
        self.assertIn("MODEL__nested", linear_form.fields)
        linear_form.application.exit = unittest.mock.Mock()
        linear_form.submit.handler()
        settings, sweep = linear_form.application.exit.call_args.kwargs["result"]
        self.assertEqual(json.loads(settings["MODEL_OPTIONS_JSON"])["nested"], {"tags": ["one,two", "three"]})
        self.assertEqual(sweep, {})

    def test_training_revalidates_legacy_and_agent_snapshot(self):
        from simulator.training.submit_form import check_model_resume, resolve_model_configuration, write_snapshot
        from simulator.training.train import arguments
        legacy = {"learner": {"hidden_dim": 128}}
        agent = self.plan("submission_conv", {"channels": [2, 4]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            write_snapshot(path, resolve_model_configuration(legacy, hidden_width=256))
            with patch("simulator.training.plans.load_plan", return_value=legacy):
                self.assertEqual(arguments(["--plan", "test.json", "--resolved-options", str(path)]).hidden_dim, 256)
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    arguments(["--plan", "test.json", "--resolved-options", str(path), "--hidden-dim", "128"])
            agent_path = Path(directory) / "agent.json"
            snapshot = resolve_model_configuration(agent)
            write_snapshot(agent_path, snapshot)
            with patch("simulator.training.plans.load_plan", return_value=agent):
                self.assertEqual(arguments(["--plan", "test.json", "--resolved-options", str(agent_path)])
                                 .resolved_snapshot, snapshot)
            with patch("simulator.training.submit_form.resume_details",
                       return_value=({}, {"model": {**snapshot["model"], "options": {}},
                                          "module": "untrusted.checkpoint_module"})), \
                    patch("importlib.import_module") as importer:
                with self.assertRaisesRegex(ValueError, "differ"):
                    check_model_resume("checkpoint.pt", snapshot)
                importer.assert_not_called()

    def test_integrated_runtime_resolver_and_duplicate_identity_check(self):
        from simulator.training import models
        from simulator.training.submit_form import model_configuration, resolve_model_configuration
        plan = self.plan("submission_conv", {"channels": [3, 5]})
        with patch.object(models, "model_factory", return_value=lambda **kwargs: None), \
                patch.object(models, "resolve_model_descriptor", create=True, side_effect=lambda value: value) as resolver:
            snapshot = resolve_model_configuration(plan)
            resolver.assert_called_once_with(snapshot["model"])
        with patch.object(models, "resolve_model_descriptor", create=True), \
                patch.object(models, "model_factory", side_effect=ValueError("registered as both a legacy model and an agent")):
            with self.assertRaisesRegex(ValueError, "both a legacy model and an agent"):
                model_configuration(plan)

    def test_choice_and_boolean_controls_cycle(self):
        from prompt_toolkit.input.defaults import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from simulator.training.submit_form import SubmissionForm, model_configuration
        plan = self.plan("submission_conv", {})
        _, schema = model_configuration(plan)
        values = SubmissionFormTests().values()
        values.update({"MODEL__hidden_dim": "128", "MODEL__channels": "[8,16]",
                       "MODEL__activation": '"relu"', "MODEL__use_match": "true"})
        with create_pipe_input() as pipe:
            form = SubmissionForm(values, input=pipe, output=DummyOutput(), plan=plan, model_schema=schema)
            keys = list(form.fields)
            position = keys.index("MODEL__activation")
            pipe.send_text("\x1b[B" * position + "\x1b[C\x1b[B\x1b[C" +
                           "\x1b[B" * (len(keys) - position - 1) + "\r")
            settings, _ = form.run()
        self.assertEqual(json.loads(settings["MODEL_OPTIONS_JSON"])["activation"], "tanh")
        self.assertFalse(json.loads(settings["MODEL_OPTIONS_JSON"])["use_match"])


@unittest.skipUnless(os.name != "nt" and shutil.which("bash"), "Requires a POSIX shell")
class SetupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "project with spaces"
        rosie = self.root / "rosie"
        rosie.mkdir(parents=True)
        source = Path(__file__).resolve().parents[2] / "rosie/setup.sh"
        self.script = rosie / "setup.sh"
        shutil.copyfile(source, self.script)
        self.bin = self.root / "tools"
        self.bin.mkdir()
        self.log = self.root / "calls"
        self.environment = self.root / ".venv-rosie"
        self.python = self.bin / "python3"
        self.python.write_text(
            '#!/usr/bin/env bash\n'
            'printf "%s\\n" "$*" >> "$SETUP_TEST_LOG"\n'
            'if [[ "$1" == "-m" && "$2" == "venv" ]]; then\n'
            '  mkdir -p "$3/bin"\n'
            '  printf "test\\n" > "$3/pyvenv.cfg"\n'
            '  cp "$0" "$3/bin/python"\n'
            '  chmod u+x "$3/bin/python"\n'
            'fi\n'
            'if [[ "$1" == "-c" && "${SETUP_TEST_BROKEN:-0}" == "1" ]]; then exit 7; fi\n',
            encoding="utf-8",
        )
        self.python.chmod(0o700)

    def run_setup(self, broken=False):
        environment = {**os.environ, "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
                       "SETUP_TEST_LOG": str(self.log), "SETUP_TEST_BROKEN": "1" if broken else "0"}
        return subprocess.run(["bash", str(self.script)], env=environment, capture_output=True,
                              text=True, timeout=10)

    def existing(self):
        (self.environment / "bin").mkdir(parents=True)
        (self.environment / "pyvenv.cfg").write_text("test\n")
        shutil.copyfile(self.python, self.environment / "bin/python")
        (self.environment / "bin/python").chmod(0o700)
        activation = self.environment / "bin/activate"
        activation.write_text("preserve this activation script\n")
        activation.chmod(0o444)
        return activation

    def test_reuses_environment_without_rewriting_readonly_activation(self):
        activation = self.existing()
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Reusing Python environment", result.stdout)
        self.assertEqual(activation.read_text(), "preserve this activation script\n")
        self.assertEqual(activation.stat().st_mode & 0o777, 0o444)
        calls = self.log.read_text().splitlines()
        self.assertFalse(any(line.startswith("-m venv ") for line in calls))
        self.assertEqual(sum(line.startswith("-m pip install") for line in calls), 3)

    def test_creates_new_environment(self):
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.environment / "pyvenv.cfg").is_file())
        self.assertTrue(self.log.read_text().startswith("-m venv "))

    def test_incomplete_environment_is_preserved(self):
        self.environment.mkdir()
        marker = self.environment / "keep"
        marker.write_text("untouched")
        result = self.run_setup()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("incomplete", result.stderr)
        self.assertEqual(marker.read_text(), "untouched")
        self.assertFalse(self.log.exists())

    def test_broken_environment_fails_before_package_changes(self):
        activation = self.existing()
        result = self.run_setup(broken=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("failed validation", result.stderr)
        self.assertNotIn("-m pip", self.log.read_text())
        self.assertEqual(activation.stat().st_mode & 0o777, 0o444)


@unittest.skipUnless(os.name != "nt" and shutil.which("bash"), "Requires a POSIX shell")
class TrainingJobTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "project with spaces"
        self.tools = self.root / "tools"
        self.tools.mkdir(parents=True)
        (self.root / "simulator/training").mkdir(parents=True)
        (self.root / "simulator/setups/curricula").mkdir(parents=True)
        (self.root / "simulator/setups/curricula/shield-axe-curriculum.json").write_text("{}")
        (self.root / "simulator/build-rosie-cuda-75").mkdir()
        (self.root / "simulator/build-rosie-cuda-75/minecraft_sim_training.so").write_bytes(b"compiled simulator")
        (self.root / ".venv-rosie/bin").mkdir(parents=True)
        self.log = self.root / "arguments"
        self.snapshot = self.root / "library-snapshot"
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        for name in ("module", "nvcc", "nvidia-smi"):
            self.executable(self.tools / name, "#!/usr/bin/env bash\nexit 0\n")
        self.executable(self.tools / "cmake",
                        '#!/usr/bin/env bash\n'
                        'if [[ "$1" == "--version" ]]; then echo "cmake version 3.25.0"; exit 0; fi\n'
                        'if [[ "${JOB_TEST_BUILD_FAIL:-0}" == "1" ]]; then exit 9; fi\n'
                        'if flock --nonblock "$JOB_TEST_BUILD/.build.lock" true; then\n'
                        '  echo "Build lock was not held" >&2; exit 10\n'
                        'fi\n'
                        'if [[ "${JOB_TEST_VERSIONED_BUILD:-0}" == "1" && "$1" == "--build" ]]; then\n'
                        '  printf "%s" "$SLURM_JOB_ID" > "$JOB_TEST_BUILD/minecraft_sim_training.so"\n'
                        'fi\n')
        self.executable(self.root / ".venv-rosie/bin/python",
                        '#!/usr/bin/env bash\n'
                        'if [[ "$1" == "-B" ]]; then\n'
                        '  if [[ -n "${JOB_TEST_TMPDIR_LOG:-}" ]]; then printf "%s" "$TMPDIR" > "$JOB_TEST_TMPDIR_LOG"; fi\n'
                        '  printf "%s\\n" "$@" > "$JOB_TEST_LOG"\n'
                        '  while (( $# )); do\n'
                        '    if [[ "$1" == "--library" ]]; then cp -- "$2" "$JOB_TEST_SNAPSHOT"; break; fi\n'
                        '    shift\n'
                        '  done\n'
                        '  if ! flock --nonblock "$JOB_TEST_BUILD/.build.lock" true; then\n'
                        '    echo "Build lock was held during training" >&2; exit 11\n'
                        '  fi\n'
                        '  if [[ "${JOB_TEST_WAIT_FOR_INPUT:-0}" == "1" ]]; then\n'
                        '    printf "TRAINING_READY\\n"\n'
                        '    IFS= read -r answer\n'
                        '    cp -- "$2" "$JOB_TEST_AFTER_SNAPSHOT"\n'
                        '  fi\n'
                        '  exit "${JOB_TEST_TRAIN_FAIL:-0}"\n'
                        'fi\n')
        self.script = Path(__file__).resolve().parents[2] / "rosie/train.sbatch"

    def test_shared_sweep_uses_private_library_and_exports_one_png(self):
        manifest = self.root / "sweep.json"
        manifest.write_text("{}")
        plot_log = self.root / "plot-arguments"
        self.executable(self.root / ".venv-rosie/bin/python", '''#!/usr/bin/env bash
if [[ "$1" != "-B" ]]; then exit 0; fi
if [[ "$3" == simulator.training.plot_sweep ]]; then
    printf '%s\n' "$@" > "$JOB_TEST_PLOT"
    exit 0
fi
printf '%s\n' "$@" > "$JOB_TEST_LOG"
while (( $# )); do
    if [[ "$1" == --library ]]; then cp -- "$2" "$JOB_TEST_SNAPSHOT"; break; fi
    shift
done
''')
        result = self.launch(SIM_SWEEP=str(manifest), JOB_TEST_PLOT=str(plot_log), SLURM_CPUS_PER_GPU="12")
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        self.assertEqual(arguments[:5], ["-B", "-m", "simulator.training.sweep", "run", str(manifest)])
        self.assertEqual(arguments[-2:], ["--allocated-cpus", "12"])
        self.assertEqual(self.snapshot.read_bytes(), b"compiled simulator")
        self.assertEqual(plot_log.read_text().splitlines(), ["-B", "-m", "simulator.training.plot_sweep", str(manifest)])
        self.assertEqual(list(self.scratch.iterdir()), [])

    def executable(self, path, text):
        path.write_text(text)
        path.chmod(0o700)

    def job_environment(self, **settings):
        environment = {key: value for key, value in os.environ.items() if not key.startswith("SIM_")}
        environment.update(PATH=str(self.tools) + os.pathsep + os.environ["PATH"],
                           SLURM_SUBMIT_DIR=str(self.root), SLURM_JOB_ID="77", JOB_TEST_LOG=str(self.log),
                           SLURM_TMPDIR=str(self.scratch), JOB_TEST_SNAPSHOT=str(self.snapshot),
                           JOB_TEST_BUILD=str(self.root / "simulator/build-rosie-cuda-75"),
                           MCSIM_CUDA_ARCHITECTURES="75")
        environment.update(settings)
        return environment

    def launch(self, **settings):
        return subprocess.run(["bash", str(self.script)], env=self.job_environment(**settings), capture_output=True,
                              text=True, timeout=10)

    def test_defaults_use_plan_learner_without_legacy_flags(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        self.assertIn("--plan", arguments)
        self.assertEqual(arguments[arguments.index("--plan") + 1],
                         "simulator/setups/curricula/shield-axe-curriculum.json")
        self.assertEqual(arguments[arguments.index("--envs") + 1], "256")
        for removed in ("--schema", "--environment", "--seed", "--epochs", "--hidden-dim", "--minibatch-size"):
            self.assertNotIn(removed, arguments)

    def test_batch_forwards_snapshot_and_explicit_trust_as_arguments(self):
        snapshot = str(self.root / "options, with spaces.json")
        flags = ["--resolved-options", snapshot, "--trusted-model-module", "trusted.model",
                 "--trusted-trainer-module", "trusted.trainer", "--trainer", "example",
                 "--trainer-version", "1", "--trainer-options", '{"label":"$(not shell)"}']
        result = subprocess.run(["bash", str(self.script), *flags], env=self.job_environment(),
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        for flag, value in zip(flags[::2], flags[1::2]):
            self.assertEqual(arguments[arguments.index(flag) + 1], value)

    def test_learner_hyperparameters_reach_trainer(self):
        settings = {"GAMMA": "0.9", "GAE_LAMBDA": "0.8", "CLIP_EPS": "0.1",
                    "VF_COEF": "0.25", "ENT_COEF": "0", "MAX_GRAD_NORM": "1"}
        result = self.launch(**{"SIM_" + key: value for key, value in settings.items()})
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        for key, value in settings.items():
            flag = "--" + key.lower().replace("_", "-")
            self.assertEqual(arguments[arguments.index(flag) + 1], value)

    def test_collection_profiling_reaches_trainer(self):
        result = self.launch(SIM_PROFILE_EVERY="10")
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        self.assertEqual(arguments[arguments.index("--profile-every") + 1], "10")

    def test_rollout_backend_reaches_trainer_and_rejects_invalid_values(self):
        result = self.launch(SIM_ROLLOUT_BACKEND="cuda-resident")
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        self.assertEqual(arguments[arguments.index("--rollout-backend") + 1], "cuda-resident")
        self.log.unlink()
        result = self.launch(SIM_ROLLOUT_BACKEND="invalid")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SIM_ROLLOUT_BACKEND", result.stdout)
        self.assertFalse(self.log.exists())

    def test_invalid_collection_profiling_fails_before_build(self):
        for value in ("-1", "abc", "1.5"):
            with self.subTest(value=value):
                result = self.launch(SIM_PROFILE_EVERY=value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("SIM_PROFILE_EVERY", result.stdout)
                self.assertFalse(self.log.exists())

    def test_resume_does_not_override_checkpoint_settings(self):
        checkpoint = self.root / "latest.pt"
        checkpoint.touch()
        result = self.launch(SIM_RESUME=str(checkpoint))
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        self.assertIn(str(checkpoint), arguments)
        for omitted in ("--plan", "--envs", "--rollout-steps", "--hidden-dim", "--epochs"):
            self.assertNotIn(omitted, arguments)

    def test_removed_configuration_fails_before_build(self):
        result = self.launch(SIM_ENVIRONMENT="old-scene.json")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("were replaced", result.stdout)
        self.assertFalse(self.log.exists())

    def test_named_output_directory_reaches_trainer(self):
        output = "simulator/training/runs/lr-test-.0001"
        result = self.launch(SIM_OUTPUT=output)
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        self.assertEqual(arguments[arguments.index("--output") + 1], output)

    def test_private_library_is_copied_and_cleaned_after_training(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        library = Path(arguments[arguments.index("--library") + 1])
        self.assertEqual(library.parent.parent, self.scratch)
        self.assertTrue(library.parent.name.startswith("cambium-77."))
        self.assertEqual(self.snapshot.read_bytes(), b"compiled simulator")
        self.assertFalse(library.parent.exists())
        self.assertTrue((self.root / "simulator/build-rosie-cuda-75/minecraft_sim_training.so").is_file())
        self.assertTrue((self.root / "simulator/build-rosie-cuda-75/.build.lock").is_file())

    def test_build_failure_never_starts_training_and_cleans_scratch(self):
        result = self.launch(JOB_TEST_BUILD_FAIL="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.log.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_training_failure_still_cleans_private_library(self):
        result = self.launch(JOB_TEST_TRAIN_FAIL="9")
        self.assertEqual(result.returncode, 9, result.stderr)
        self.assertTrue(self.snapshot.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_lock_failure_never_starts_build_or_training(self):
        self.executable(self.tools / "flock", "#!/usr/bin/env bash\nexit 12\n")
        result = self.launch()
        self.assertEqual(result.returncode, 12, result.stderr)
        self.assertNotIn("Building native CUDA library", result.stdout)
        self.assertFalse(self.log.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_missing_library_aborts_and_cleans_private_directory(self):
        (self.root / "simulator/build-rosie-cuda-75/minecraft_sim_training.so").unlink()
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("native training library was not produced", result.stdout)
        self.assertFalse(self.log.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_private_library_uses_tmpdir_when_slurm_scratch_is_unset(self):
        fallback = self.root / "fallback scratch"
        fallback.mkdir()
        result = self.launch(SLURM_TMPDIR="", TMPDIR=str(fallback))
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        self.assertEqual(Path(arguments[arguments.index("--library") + 1]).parent.parent, fallback)
        self.assertEqual(list(fallback.iterdir()), [])

    def test_private_library_uses_tmpdir_when_slurm_scratch_fails(self):
        result = self.launch(SLURM_TMPDIR=str(self.root / "missing scratch"), TMPDIR=str(self.scratch))
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        self.assertEqual(Path(arguments[arguments.index("--library") + 1]).parent.parent, self.scratch)
        self.assertIn("trying another location", result.stderr)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_private_library_falls_back_when_scratch_is_full(self):
        self.executable(self.tools / "mktemp", '#!/usr/bin/env bash\n'
                        'case "$3" in "$JOB_TEST_BAD_SCRATCH"/*|/tmp/cambium-*)\n'
                        '  echo "No space left on device" >&2; exit 1;;\n'
                        'esac\n'
                        'exec /usr/bin/mktemp "$@"\n')
        tmpdir_log = self.root / "training-tmpdir"
        result = self.launch(SLURM_TMPDIR=str(self.scratch), TMPDIR=str(self.scratch),
                             JOB_TEST_BAD_SCRATCH=str(self.scratch), JOB_TEST_TMPDIR_LOG=str(tmpdir_log))
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.log.read_text().splitlines()
        library = Path(arguments[arguments.index("--library") + 1])
        self.assertEqual(library.parent.parent, self.root / "simulator")
        self.assertEqual(tmpdir_log.read_text(), str(library.parent))
        self.assertFalse(library.parent.exists())
        self.assertIn("trying another location", result.stderr)
        self.assertEqual(self.snapshot.read_bytes(), b"compiled simulator")

    def test_private_library_fails_cleanly_when_all_scratch_is_unavailable(self):
        self.executable(self.tools / "mktemp", '#!/usr/bin/env bash\necho "No space left on device" >&2\nexit 1\n')
        result = self.launch(TMPDIR=str(self.scratch))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cannot create private job directory in any scratch or project location", result.stderr)
        self.assertFalse(self.log.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_failed_private_library_copy_never_starts_training(self):
        self.executable(self.tools / "cp", '#!/usr/bin/env bash\necho "No space left on device" >&2\nexit 1\n')
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Failed to copy the native library to private job directory", result.stderr)
        self.assertFalse(self.log.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertTrue((self.root / "simulator/build-rosie-cuda-75/minecraft_sim_training.so").is_file())

    def test_custom_build_directory_uses_its_own_lock_and_snapshot(self):
        build = self.root / "custom build"
        build.mkdir()
        (build / "minecraft_sim_training.so").write_bytes(b"custom simulator")
        result = self.launch(SIM_BUILD_DIR=str(build), JOB_TEST_BUILD=str(build))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((build / ".build.lock").exists())
        self.assertEqual(self.snapshot.read_bytes(), b"custom simulator")
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_second_job_builds_while_first_trains_from_unchanged_snapshot(self):
        after = self.root / "first-library-after-rebuild"
        environment = self.job_environment(JOB_TEST_VERSIONED_BUILD="1", JOB_TEST_WAIT_FOR_INPUT="1",
                                           JOB_TEST_AFTER_SNAPSHOT=str(after))
        with subprocess.Popen(["bash", str(self.script)], env=environment, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as first:
            try:
                assert first.stdout is not None
                for line in first.stdout:
                    if line.strip() == "TRAINING_READY":
                        break
                else:
                    self.fail("First job never reached training")
                second_snapshot = self.root / "second-library"
                second = self.launch(SLURM_JOB_ID="78", JOB_TEST_VERSIONED_BUILD="1",
                                     JOB_TEST_LOG=str(self.root / "second-arguments"),
                                     JOB_TEST_SNAPSHOT=str(second_snapshot))
                self.assertEqual(second.returncode, 0, second.stderr)
                self.assertIsNone(first.poll(), "First job must still be training when the second completes")
                self.assertEqual(self.snapshot.read_bytes(), b"77")
                self.assertEqual(second_snapshot.read_bytes(), b"78")
                _, errors = first.communicate("continue\n", timeout=10)
                self.assertEqual(first.returncode, 0, errors)
                self.assertEqual(after.read_bytes(), b"77", "A later build must not change the first job's library")
            finally:
                if first.poll() is None:
                    first.kill()
                    first.communicate(timeout=10)
        self.assertEqual(list(self.scratch.iterdir()), [])


@unittest.skipUnless(os.name != "nt" and shutil.which("bash"), "Requires a POSIX shell")
class SubmitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "project with spaces"
        (self.root / "rosie").mkdir(parents=True)
        source = Path(__file__).resolve().parents[2] / "rosie/submit.sh"
        self.script = self.root / "rosie/submit.sh"
        shutil.copyfile(source, self.script)
        plans = self.root / "simulator/setups/curricula"
        plans.mkdir(parents=True)
        definitions = {
            "arenas/test.json": {
                "format": "minecraft_sim_arena", "version": 1, "minecraft": "26.3", "name": "test-arena",
                "bounds": {"min": [-3, 0, -3], "size": [7, 4, 7]},
                "blocks": [{"from": [-3, 0, -3], "to": [3, 0, 3], "block": "minecraft:stone"}],
            },
            "environments/test.json": {
                "format": "minecraft_sim_environment", "version": 2, "minecraft": "26.3", "name": "test-duel",
                "arena": "../arenas/test.json",
                "players": {"shared": {"loadout": {"weapons": ["minecraft:iron_sword"]}},
                            "overrides": [{"position": [-1, 1, 0]}, {"position": [1, 1, 0]}]},
                "task": {"max_ticks": 100, "rewards": {"doing_damage": 1}},
            },
            "policies/test.json": {
                "format": "minecraft_sim_policy", "version": 1, "minecraft": "26.3", "name": "test-policy",
                "ticks_per_action": 1, "requires": ["movement", "melee"],
                "observations": [{"feature": name} for name in
                                 ("target.distance_fraction", "target.yaw_error", "target.pitch_error")],
                "actions": [{"name": "movement", "values": ["neutral", "forward"]},
                            {"name": "attack", "values": [False, True]},
                            {"name": "yaw", "values": [-5, 0, 5]},
                            {"name": "pitch", "values": [-5, 0, 5]}],
            },
        }
        for relative, definition in definitions.items():
            path = self.root / "simulator/setups" / relative
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(definition))
        for name, budgets in (("axe-shield-fighting", [1500]),
                              ("shield-axe-curriculum", [100, 200, 200, 1500])):
            self.write_plan(plans / f"{name}.json", budgets)
        python = self.root / ".venv-rosie/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(f"#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} \"$@\"\n")
        python.chmod(0o700)
        self.tools = self.root / "tools"
        self.tools.mkdir()
        self.log = self.root / "submission.json"
        self.history = self.root / "submissions.jsonl"
        sbatch = self.tools / "sbatch"
        sbatch.write_text(f"#!{sys.executable}\n" + '''import json
import os
from pathlib import Path
import sys

submission = {
    "arguments": sys.argv[1:], "cwd": os.getcwd(),
    "inherited": [name for name in os.environ if name.startswith(("SIM_", "SBATCH_"))],
}
Path(os.environ["SUBMIT_TEST_LOG"]).write_text(json.dumps(submission))
history = Path(os.environ["SUBMIT_TEST_HISTORY"])
count = len(history.read_text().splitlines()) if history.exists() else 0
with history.open("a") as stream:
    stream.write(json.dumps(submission) + "\\n")
if os.environ.get("SUBMIT_TEST_FAIL") == "1" or os.environ.get("SUBMIT_TEST_FAIL_AT") == str(count + 1):
    raise SystemExit(9)
print(f"{12345 + count};test-cluster")
''')
        sbatch.chmod(0o700)

    def write_plan(self, path, budgets):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "format": "minecraft_sim_training_plan", "version": 2, "name": path.stem, "seed": 42,
            "policy": str(self.root / "simulator/setups/policies/test.json"),
            "environment": str(self.root / "simulator/setups/environments/test.json"),
            "opponents": {"target": {"type": "scripted", "controller": "stationary_target"}},
            "mixtures": {"targets": [{"id": "target", "weight": 1}]},
            "stages": [{"name": f"stage-{index}", "opponents": "targets", "advance": {"updates": budget}}
                       for index, budget in enumerate(budgets)],
            "learner": {"hidden_dim": 512, "epochs": 2, "minibatch_size": 16384, "lr": 0.0003},
        }))

    def make_bridge_plan(self):
        path = self.root / "simulator/setups/environments/test.json"
        environment = json.loads(path.read_text())
        environment["task"]["rewards"] = {}
        environment["bridge"] = {
            "mode": {"name": "bridge", "version": 1},
            "goals": [{"min": [0, 1, -2.9], "max": [1, 3, -2.2]},
                      {"min": [0, 1, 2.2], "max": [1, 3, 2.9]}],
            "void_y": -2,
            "match": {"goals_to_win": 2, "max_ticks": 100, "cage_ticks": 0,
                      "persist_blocks_on_goal": True, "arrow_refill_ticks": 0},
            "task_rewards": {"score": 2, "win": 5, "loss": -3},
        }
        path.write_text(json.dumps(environment))

    def launch(self, answers=None, dry_run=True, profile_every=None, shared_gpu=False, max_parallel=None,
               learner=None, local=False, resume=None, initialize=None, start_stage=None, save_every=None,
               line_mode=False, extra_arguments=(), **settings):
        environment = {**os.environ, "PATH": str(self.tools) + os.pathsep + os.environ["PATH"],
                       "PYTHONPATH": str(Path(__file__).resolve().parents[2]) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                       "SUBMIT_TEST_LOG": str(self.log), "SUBMIT_TEST_HISTORY": str(self.history), **settings}
        arguments = ["bash", str(self.script)] + (["--dry-run"] if dry_run else [])
        if line_mode:
            arguments.append("--line-mode")
        arguments.extend(extra_arguments)
        if profile_every is not None:
            arguments.extend(["--profile-every", str(profile_every)])
        if resume is not None:
            arguments.extend(["--resume", str(resume)])
        if initialize is not None:
            arguments.extend(["--initialize", str(initialize)])
        if start_stage is not None:
            arguments.extend(["--start-stage", str(start_stage)])
        if save_every is not None:
            arguments.extend(["--save-every", str(save_every)])
        if shared_gpu:
            arguments.append("--shared-gpu")
        if local:
            arguments.append("--local")
        if max_parallel is not None:
            arguments.extend(["--max-parallel", str(max_parallel)])
        for key, value in (learner or {}).items():
            arguments.extend(["--" + key.replace("_", "-"), str(value)])
        return subprocess.run(arguments, input="\n".join(answers or [""] * 17) + "\n",
                              cwd=self.temporary.name, env=environment,
                              capture_output=True, text=True, timeout=20)

    def test_trusted_plugin_preview_validation_and_handoff(self):
        plugin = self.root / "submission_test_plugin.py"
        plugin.write_text('''from dataclasses import dataclass, field
from simulator.training.agent_api import register_agent, register_trainer
@dataclass
class Options:
    channels: list[int] = field(default_factory=lambda: [8, 16])
    enabled: bool = True
    labels: list[str] = field(default_factory=list)
register_agent("submission_plugin", 1, lambda **kwargs: None, options_type=Options)
@dataclass
class TrainerOptions:
    label: str = ""
register_trainer("custom", 1, lambda **kwargs: None, options_type=TrainerOptions)
''')
        path = self.root / "simulator/setups/curricula/shield-axe-curriculum.json"
        plan = json.loads(path.read_text())
        plan["model"] = {"format": "minecraft_sim_model", "version": 1, "name": "submission_plugin",
                         "model_version": 1, "options": {"channels": [2, 4]}}
        path.write_text(json.dumps(plan))
        denied = self.launch()
        self.assertNotEqual(denied.returncode, 0)
        self.assertIn("explicitly trust", denied.stderr)
        missing = self.launch(extra_arguments=("--trusted-model-module", "missing_submission_plugin"))
        self.assertNotEqual(missing.returncode, 0)
        flags = ("--trusted-model-module", "submission_test_plugin",
                 "--trusted-trainer-module", "submission_test_plugin", "--trainer", "custom",
                 "--trainer-version", "1", "--trainer-options", '{"label":"$(touch SHOULD_NOT_EXIST)"}',
                 "--model-options",
                 '{"channels":[5,7],"enabled":false,"labels":["$(touch SHOULD_NOT_EXIST)","a,b"]}')
        for local in (False, True):
            with self.subTest(local=local):
                result = self.launch(local=local, extra_arguments=flags)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('"channels": [5, 7]', result.stdout)
                command = next(shlex.split(line) for line in result.stdout.splitlines()
                               if line.lstrip().startswith("env MCSIM_CUDA_ARCHITECTURES=" if local else "sbatch --parsable"))
                self.assertIn("--resolved-options", command)
                self.assertEqual(command[command.index("--trusted-model-module") + 1], "submission_test_plugin")
                self.assertEqual(command[command.index("--trusted-trainer-module") + 1], "submission_test_plugin")
                self.assertEqual(command[command.index("--trainer") + 1], "custom")
                self.assertEqual(command[command.index("--trainer-options") + 1], flags[9])
                if not local:
                    export = next(arg for arg in command if arg.startswith("--export="))
                    self.assertNotIn("channels", export)
        replay = self.launch([""] * 9 + ["123", ""], local=True, line_mode=True, extra_arguments=flags)
        self.assertEqual(replay.returncode, 0, replay.stderr)
        self.assertIn("SIM_REPLAY_EVERY=123", replay.stdout)
        invalid = self.launch(extra_arguments=("--trusted-model-module", "submission_test_plugin",
                                               "--model-options", '{"channels":[1,"bad"]}'))
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("options.channels", invalid.stderr)
        hidden = self.launch(extra_arguments=(*flags, "--hidden-dim", "128"))
        self.assertNotEqual(hidden.returncode, 0)
        self.assertIn("inapplicable", hidden.stderr)
        refused = self.launch(extra_arguments=flags, profile_every=5)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("profiling disabled", refused.stderr)
        resident = self.launch(extra_arguments=(*flags, "--rollout-backend", "cuda-resident"))
        self.assertNotEqual(resident.returncode, 0)
        self.assertIn("does not support resident", resident.stdout + resident.stderr)
        shared = self.launch(extra_arguments=flags, shared_gpu=True)
        self.assertNotEqual(shared.returncode, 0)
        self.assertIn("does not yet support", shared.stderr)
        submitted = self.launch([""] * 15 + ["y"], dry_run=False, extra_arguments=flags)
        self.assertEqual(submitted.returncode, 0, submitted.stderr)
        command = json.loads(self.history.read_text().splitlines()[0])["arguments"]
        self.assertEqual(command[command.index("--trainer-options") + 1], flags[9])
        self.assertFalse((self.root / "SHOULD_NOT_EXIST").exists())

    def test_legacy_sweep_creates_independent_snapshot_files(self):
        answers = [""] * 7 + ["multiple", "128", "256", ""] + [""] * 8 + ["y"]
        result = self.launch(answers, dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        submissions = [json.loads(line) for line in self.history.read_text().splitlines()]
        self.assertEqual(len(submissions), 2)
        for submission, width in zip(submissions, (128, 256)):
            args = submission["arguments"]
            snapshot = Path(args[args.index("--resolved-options") + 1])
            self.assertEqual(json.loads(snapshot.read_text())["legacy_hidden_dim"], width)
            self.assertEqual(snapshot.stat().st_mode & 0o777, 0o400)
            self.assertNotIn(str(snapshot), next(arg for arg in args if arg.startswith("--export=")))

    def test_setup_algorithm_is_validated_frozen_and_rejects_shared_gpu(self):
        plugin = self.root / "setup_trainer.py"
        plugin.write_text('''from dataclasses import dataclass
from simulator.training.agent_api import register_trainer
@dataclass
class Options:
    lr: float = 0.001
register_trainer("setup_trainer", 1, lambda **kwargs: None, options_type=Options)
''')
        path = self.root / "simulator/setups/curricula/shield-axe-curriculum.json"
        plan = json.loads(path.read_text())
        plan["algorithm"] = {"format": "minecraft_sim_algorithm", "version": 1,
                             "name": "setup_trainer", "algorithm_version": 1, "options": {"lr": 0.002}}
        path.write_text(json.dumps(plan))
        flags = ("--trusted-trainer-module", "setup_trainer", "--rollout-backend", "auto")
        denied = self.launch(extra_arguments=("--rollout-backend", "auto"))
        self.assertNotEqual(denied.returncode, 0)
        self.assertIn("Not registered", denied.stderr)
        shared = self.launch(extra_arguments=flags, shared_gpu=True)
        self.assertNotEqual(shared.returncode, 0)
        self.assertIn("shared-gpu", (shared.stdout + shared.stderr).lower())
        preview = self.launch(extra_arguments=flags)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("Auto will use host", preview.stdout)
        self.assertIn('"name": "setup_trainer"', preview.stdout)
        self.assertIn('"lr": 0.002', preview.stdout)
        override = self.launch(extra_arguments=(*flags, "--trainer", "ppo",
                                                "--trainer-options", '{"gamma":0.7}'))
        self.assertEqual(override.returncode, 0, override.stderr)
        self.assertIn('"name": "ppo"', override.stdout)
        self.assertIn('"gamma": 0.7', override.stdout)

    def test_registered_trainer_resume_defaults_to_host_and_no_replay(self):
        import torch
        from dataclasses import asdict
        from simulator.training.ppo_adapter import PPOOptions
        checkpoint = self.root / "registered-trainer.pt"
        torch.save({"format": "minecraft_sim_agent_training", "version": 1,
                    "research": {"world_count": 16, "rollout_steps": 128, "rollout_backend": "host"},
                    "metadata": {"hidden_dim": 512},
                    "trainer_identity": {"name": "ppo", "version": 1, "options": asdict(PPOOptions())}}, checkpoint)
        result = self.launch(resume=checkpoint, extra_arguments=("--rollout-backend", "auto"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Auto will use host", result.stdout)
        self.assertIn("SIM_REPLAY_EVERY=0", result.stdout)

    def test_registered_resident_resume_uses_saved_trainer_options(self):
        import torch
        from dataclasses import asdict
        from simulator.training.ppo_adapter import PPOOptions

        checkpoint = self.root / "resident-trainer.pt"
        torch.save({"format": "minecraft_sim_agent_training", "version": 1,
                    "research": {"world_count": 16, "rollout_steps": 128, "rollout_backend": "cuda-resident"},
                    "metadata": {"hidden_dim": 512},
                    "trainer_identity": {"name": "ppo", "version": 1,
                                         "options": asdict(PPOOptions(sample_style="resident"))}}, checkpoint)
        result = self.launch(resume=checkpoint, extra_arguments=("--rollout-backend", "cuda-resident"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SIM_ROLLOUT_BACKEND=cuda-resident", result.stdout)
        self.assertIn('"sample_style": "resident"', result.stdout)

    def test_explicit_legacy_hidden_width_overrides_plan(self):
        result = self.launch(extra_arguments=("--hidden-dim", "384"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SIM_HIDDEN_DIM=384", result.stdout)
        self.assertIn('"legacy_hidden_dim": 384', result.stdout)
        path = self.root / "simulator/setups/curricula/shield-axe-curriculum.json"
        self.assertEqual(json.loads(path.read_text())["learner"]["hidden_dim"], 512)

    def test_local_dry_run_uses_same_plan_without_slurm(self):
        result = self.launch(local=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Local CUDA training (architecture 86", result.stdout)
        self.assertIn("MCSIM_CUDA_ARCHITECTURES=86", result.stdout)
        self.assertIn("bash rosie/train-local.sh", result.stdout)
        self.assertNotIn("sbatch --parsable", result.stdout)
        self.assertNotIn("Wall-time limit", result.stdout)

    def test_rollout_backend_reaches_rosie_and_local_submissions(self):
        for local in (False, True):
            with self.subTest(local=local):
                result = self.launch(local=local, extra_arguments=("--rollout-backend", "auto"))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("SIM_ROLLOUT_BACKEND=auto", result.stdout)
        result = self.launch(extra_arguments=("--rollout-backend", "invalid"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("rollout-backend", result.stderr)
        result = self.launch(shared_gpu=True, extra_arguments=("--rollout-backend", "auto"))
        self.assertNotEqual(result.returncode, 0)

    def test_incompatible_explicit_resident_is_rejected_before_submission(self):
        self.make_bridge_plan()
        forced = self.launch(extra_arguments=("--rollout-backend", "cuda-resident"), dry_run=False)
        self.assertNotEqual(forced.returncode, 0)
        self.assertIn("requires a portable Bridge observation descriptor", forced.stdout)
        self.assertFalse(self.log.exists())
        automatic = self.launch(extra_arguments=("--rollout-backend", "auto"))
        self.assertEqual(automatic.returncode, 0, automatic.stderr)
        self.assertIn("Auto will use host", automatic.stdout)
        self.assertIn("SIM_ROLLOUT_BACKEND=auto", automatic.stdout)

    def test_registered_ppo_resident_submission_and_fallback(self):
        resident = ("--trainer", "ppo", "--trainer-options", '{"sample_style":"resident"}')
        for local in (False, True):
            with self.subTest(local=local):
                result = self.launch(local=local, extra_arguments=(*resident, "--rollout-backend", "cuda-resident"))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("SIM_ROLLOUT_BACKEND=cuda-resident", result.stdout)
                self.assertIn("--trainer-options", result.stdout)
        incompatible = ("--trainer", "ppo")
        forced = self.launch(extra_arguments=(*incompatible, "--rollout-backend", "cuda-resident"))
        self.assertNotEqual(forced.returncode, 0)
        self.assertIn("sample_style", forced.stdout + forced.stderr)
        automatic = self.launch(extra_arguments=(*incompatible, "--rollout-backend", "auto"))
        self.assertEqual(automatic.returncode, 0, automatic.stderr)
        self.assertIn("Auto will use host", automatic.stdout)

    def test_registered_trainer_accepts_initialization_checkpoint(self):
        checkpoint = self.root / "prior.pt"
        checkpoint.write_bytes(b"snapshot")
        result = self.launch(initialize=checkpoint, extra_arguments=("--trainer", "ppo"))
        self.assertEqual(result.returncode, 0, result.stderr)
        command = next(shlex.split(line) for line in result.stdout.splitlines()
                       if line.lstrip().startswith("sbatch --parsable"))
        export = next(arg for arg in command if arg.startswith("--export="))
        self.assertIn(f"SIM_INITIALIZE={checkpoint}", export)

    def test_local_dry_run_exports_stage_checkpoint_and_cadence(self):
        checkpoint = self.root / "prior-run" / "snapshots" / "aim-1.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"snapshot")
        result = self.launch(local=True, initialize=checkpoint, start_stage="stage-2", save_every=250,
                             profile_every=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        command = next(shlex.split(line) for line in result.stdout.splitlines()
                       if line.lstrip().startswith("env MCSIM_CUDA_ARCHITECTURES="))
        settings = dict(item.split("=", 1) for item in command[1:] if "=" in item)
        self.assertEqual(settings["SIM_INITIALIZE"], str(checkpoint))
        self.assertEqual(settings["SIM_START_STAGE"], "stage-2")
        self.assertEqual(settings["SIM_SAVE_EVERY"], "250")
        self.assertEqual(settings["SIM_PROFILE_EVERY"], "10")

    def test_resume_checkpoint_reaches_rosie_and_local_launchers(self):
        import torch

        checkpoint = self.root / "prior-run" / "latest.pt"
        checkpoint.parent.mkdir(parents=True)
        torch.save({"format": "minecraft_sim_ppo", "version": 1,
                    "metadata": {"hidden_dim": 512}}, checkpoint)
        rosie = self.launch(resume=checkpoint, profile_every=25)
        self.assertEqual(rosie.returncode, 0, rosie.stderr)
        command = next(shlex.split(line) for line in rosie.stdout.splitlines()
                       if line.lstrip().startswith("sbatch --parsable"))
        export = next(argument for argument in command if argument.startswith("--export="))
        settings = dict(item.split("=", 1) for item in export.removeprefix("--export=ALL,").split(","))
        self.assertEqual(settings["SIM_RESUME"], str(checkpoint))
        self.assertEqual(settings["SIM_PROFILE_EVERY"], "25")

        local = self.launch(local=True, resume=checkpoint)
        self.assertEqual(local.returncode, 0, local.stderr)
        local_command = next(shlex.split(line) for line in local.stdout.splitlines()
                             if line.lstrip().startswith("env MCSIM_CUDA_ARCHITECTURES="))
        local_settings = dict(item.split("=", 1) for item in local_command[1:] if "=" in item)
        self.assertEqual(local_settings["SIM_RESUME"], str(checkpoint))

    def test_new_ppo_overrides_and_single_variable_sweep_reach_submissions(self):
        result = self.launch([""] * 16 + ["y"], dry_run=False,
                             learner={"gamma": "0.9", "gae_lambda": "0.8", "clip_eps": "0.1",
                                      "vf_coef": "0.25", "ent_coef": "0,0.01", "max_grad_norm": "1"})
        self.assertEqual(result.returncode, 0, result.stderr)
        submissions = [json.loads(line) for line in self.history.read_text().splitlines()]
        self.assertEqual(len(submissions), 2)
        for submission, entropy in zip(submissions, ("0", "0.01")):
            export = next(value for value in submission["arguments"] if value.startswith("--export="))
            for expected in ("SIM_GAMMA=0.9", "SIM_GAE_LAMBDA=0.8", "SIM_CLIP_EPS=0.1", "SIM_VF_COEF=0.25",
                             "SIM_ENT_COEF=" + entropy, "SIM_MAX_GRAD_NORM=1"):
                self.assertIn(expected, export)
        invalid = self.launch(learner={"gamma": "nan"})
        self.assertNotEqual(invalid.returncode, 0)
        self.assertEqual(len(self.history.read_text().splitlines()), 2)

    def test_terminal_form_enter_submits_with_edited_values(self):
        import fcntl
        import pty
        import select
        import struct
        import termios
        import time
        from simulator.training.submit_form import ORDER
        primary, secondary = pty.openpty()
        fcntl.ioctl(secondary, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 100, 0, 0))
        environment = {**os.environ, "PATH": str(self.tools) + os.pathsep + os.environ["PATH"],
                       "PYTHONPATH": str(Path(__file__).resolve().parents[2]), "TERM": "xterm-256color",
                       "PROMPT_TOOLKIT_NO_CPR": "1", "SUBMIT_TEST_LOG": str(self.log),
                       "SUBMIT_TEST_HISTORY": str(self.history)}
        process = subprocess.Popen(["bash", str(self.script)], stdin=secondary, stdout=secondary, stderr=secondary,
                                   cwd=self.temporary.name, env=environment)
        os.close(secondary)
        captured = b""
        phase = 0
        deadline = time.monotonic() + 25
        try:
            while process.poll() is None and time.monotonic() < deadline:
                if not select.select([primary], [], [], 1)[0]:
                    continue
                try:
                    captured += os.read(primary, 65536)
                except OSError:
                    break
                if phase == 0 and b"GPU preset [" in captured:
                    os.write(primary, b"\n")
                    phase = 1
                if phase == 1 and b"Choose a training plan" in captured:
                    os.write(primary, b"\n")
                    phase = 2
                if phase == 2 and b"Rosie Training Submission" in captured:
                    import torch
                    checkpoint = self.root / "prior run" / "latest.pt"
                    checkpoint.parent.mkdir(parents=True)
                    torch.save({"research": {"world_count": 2048, "rollout_steps": 128,
                                              "rollout_backend": "cuda-resident"},
                                "metadata": {"hidden_dim": 512}}, checkpoint)
                    entropy = ORDER.index("ENT_COEF")
                    profile = ORDER.index("PROFILE_EVERY")
                    resume = ORDER.index("RESUME")
                    save_every = ORDER.index("SAVE_EVERY")
                    keys = "\x15arrow-submit" + "\x1b[B" * entropy + "\x15" + "0.025"
                    keys += "\x1b[B" * (profile - entropy) + "\x15" + "10"
                    keys += "\x1b[B" * (save_every - profile) + "\x15" + "250"
                    keys += "\x1b[B" * (resume - save_every) + "\x15" + str(checkpoint)
                    keys += "\x1b[B" * (len(ORDER) - resume) + "\r"
                    os.write(primary, keys.encode())
                    phase = 3
                if phase == 3 and b"Submit 1 job(s)? (y/n)" in captured:
                    os.write(primary, b"y\n")
                    phase = 4
            self.assertEqual(process.wait(timeout=2), 0, captured.decode(errors="replace"))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            os.close(primary)
        submission = json.loads(self.log.read_text())
        self.assertIn("--job-name=arrow-submit", submission["arguments"])
        export = next(value for value in submission["arguments"] if value.startswith("--export="))
        self.assertIn("SIM_ROLLOUT_BACKEND=cuda-resident", export)
        self.assertIn("SIM_ENT_COEF=0.025", export)
        self.assertIn("SIM_PROFILE_EVERY=10", export)
        self.assertIn("SIM_SAVE_EVERY=250", export)
        self.assertIn(f"SIM_RESUME={self.root}/prior run/latest.pt", export)
        self.assertEqual(len(self.history.read_text().splitlines()), 1)

    def test_interactive_plan_search_and_stage_defaults_reach_dry_run(self):
        import fcntl
        import pty
        import select
        import struct
        import termios
        import time
        from simulator.training.submit_form import ORDER
        checkpoint = self.root / "seed checkpoint.pt"
        checkpoint.write_bytes(b"checkpoint")
        (self.root / "simulator/setups/curricula/bad-plan.json").write_text("{broken")
        primary, secondary = pty.openpty()
        fcntl.ioctl(secondary, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 100, 0, 0))
        environment = {**os.environ, "PATH": str(self.tools) + os.pathsep + os.environ["PATH"],
                       "PYTHONPATH": str(Path(__file__).resolve().parents[2]), "TERM": "xterm-256color",
                       "PROMPT_TOOLKIT_NO_CPR": "1", "SUBMIT_TEST_LOG": str(self.log),
                       "SUBMIT_TEST_HISTORY": str(self.history)}
        process = subprocess.Popen(["bash", str(self.script), "--dry-run", "--initialize", str(checkpoint),
                                    "--start-stage", "stage-2"], stdin=secondary, stdout=secondary, stderr=secondary,
                                   cwd=self.temporary.name, env=environment)
        os.close(secondary)
        captured = b""
        phase = 0
        picker_start = 0
        deadline = time.monotonic() + 30
        try:
            while process.poll() is None and time.monotonic() < deadline:
                if not select.select([primary], [], [], 1)[0]:
                    continue
                try:
                    captured += os.read(primary, 65536)
                except OSError:
                    break
                if phase == 0 and b"GPU preset [" in captured:
                    os.write(primary, b"\n")
                    phase = 1
                if phase == 1 and b"Choose a training plan" in captured:
                    os.write(primary, b"bad-plan\n")
                    phase = 2
                if phase == 2 and b"Choose another plan? (y/n)" in captured:
                    picker_start = len(captured)
                    os.write(primary, b"y\n")
                    phase = 3
                if phase == 3 and b"Choose a training plan" in captured[picker_start:]:
                    os.write(primary, b"shield-axe\n")
                    phase = 4
                if phase == 4 and b"Rosie Training Submission" in captured:
                    os.write(primary, ("\x1b[B" * len(ORDER) + "\r").encode())
                    phase = 5
            self.assertEqual(process.wait(timeout=2), 0, captured.decode(errors="replace"))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            os.close(primary)
        output = captured.decode(errors="replace")
        self.assertIn("Selected training plan validation failed", output)
        for expected in ("SIM_ROLLOUT_BACKEND=cuda-resident", "SIM_ENVS=2048", "SIM_UPDATES=1700",
                         "SIM_START_STAGE=stage-2", "Dry run: nothing submitted"):
            self.assertIn(expected, output)
        self.assertFalse(self.log.exists())

    def test_enter_defaults_use_h100_and_current_plan_budget(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in ("--partition=dgxh100", "--gres=gpu:h100:1", "MCSIM_CUDA_ARCHITECTURES=90",
                         "SIM_ROLLOUT_BACKEND=host",
                         "SIM_ENVS=8192", "SIM_UPDATES=2000", "SIM_ROLLOUT_STEPS=128",
                         "SIM_HIDDEN_DIM=512", "SIM_EPOCHS=2", "SIM_MINIBATCH_SIZE=16384",
                         "SIM_LR=0.0003", "SIM_REPLAY_EVERY=50000", "Validated 1 plan(s); 0 failed",
                         "Dry run: nothing submitted"):
            self.assertIn(expected, result.stdout)
        self.assertFalse(self.log.exists())

    def test_bridge_replay_defaults_to_zero_in_both_line_modes(self):
        self.make_bridge_plan()
        for local, line_mode in ((False, False), (False, True), (True, True)):
            with self.subTest(local=local, line_mode=line_mode):
                result = self.launch(local=local, line_mode=line_mode,
                                     SIM_REPLAY_EVERY="99", SIM_REPLAY_EVERY_UPDATES="99")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Replay interval in completed episodes (0 disables) [0]", result.stderr)
                self.assertIn("SIM_REPLAY_EVERY=0", result.stdout)
                self.assertNotIn("SIM_REPLAY_EVERY=99", result.stdout)
                self.assertFalse(self.log.exists())

    def test_duel_replay_interval_and_sweep_remain_available(self):
        result = self.launch([""] * 14 + ["123", ""])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SIM_REPLAY_EVERY=123", result.stdout)
        result = self.launch(self.sweep_answers(14, ["0", "123"]))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SIM_REPLAY_EVERY=0", result.stdout)
        self.assertIn("SIM_REPLAY_EVERY=123", result.stdout)
        self.assertFalse(self.log.exists())

    def test_bridge_replay_interval_and_sweep_remain_available(self):
        self.make_bridge_plan()
        for local, shared_gpu, values in ((False, False, ["5"]), (True, False, ["5"]),
                                          (False, False, ["0", "5"]), (False, True, ["0", "5"])):
            with self.subTest(local=local, shared_gpu=shared_gpu, values=values):
                if len(values) == 1:
                    answers = [""] * (10 if local else 14) + values + [""] * 2 + ["y"]
                else:
                    answers = self.sweep_answers(14, values)
                result = self.launch(answers, dry_run=True, local=local, shared_gpu=shared_gpu, line_mode=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Shared-GPU sweep: replay_every, 2 trials" if shared_gpu
                              else "SIM_REPLAY_EVERY=5", result.stdout)
                self.assertFalse(self.log.exists())

    def test_explicit_replay_flags_remain_unsupported(self):
        for bridge in (False, True):
            if bridge:
                self.make_bridge_plan()
            for flag in ("--replay-every", "--replay-every-updates"):
                with self.subTest(bridge=bridge, flag=flag):
                    result = self.launch(extra_arguments=(flag, "1"), dry_run=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Unknown option: " + flag, result.stderr)
                    self.assertFalse(self.log.exists())

    def test_stage_start_initialization_and_checkpoint_cadence_reach_dry_run(self):
        checkpoint = self.root / "prior-run" / "latest.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"checkpoint")
        result = self.launch(initialize=checkpoint, start_stage="stage-2", save_every=250)
        self.assertEqual(result.returncode, 0, result.stderr)
        command = next(shlex.split(line) for line in result.stdout.splitlines()
                       if line.lstrip().startswith("sbatch --parsable"))
        export = next(argument for argument in command if argument.startswith("--export="))
        settings = dict(item.split("=", 1) for item in export.removeprefix("--export=ALL,").split(","))
        self.assertEqual(settings["SIM_INITIALIZE"], str(checkpoint))
        self.assertEqual(settings["SIM_START_STAGE"], "stage-2")
        self.assertEqual(settings["SIM_SAVE_EVERY"], "250")
        self.assertEqual(settings["SIM_UPDATES"], "1700")

    def test_unknown_start_stage_and_missing_checkpoint_block_submission(self):
        checkpoint = self.root / "missing.pt"
        for kwargs, expected in (({"start_stage": "missing"}, "Unknown start stage"),
                                 ({"initialize": checkpoint}, "checkpoint not found")):
            with self.subTest(kwargs=kwargs):
                result = self.launch(**kwargs)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)
                self.assertFalse(self.log.exists())

    def test_shared_gpu_preview_is_one_job_without_creating_files(self):
        result = self.launch(self.sweep_answers(10, [".0001", ".0003", ".0006"]), shared_gpu=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("sbatch --parsable"), 1)
        self.assertIn("3 trials, max parallel=0", result.stdout)
        self.assertIn("SIM_SWEEP=", result.stdout)
        self.assertFalse((self.root / "simulator/training/sweeps").exists())
        self.assertFalse(self.log.exists())

    def test_shared_gpu_freezes_trials_then_submits_one_job(self):
        answers = self.sweep_answers(10, [".0001", ".0003", ".0006"])
        answers[-1] = "y"
        result = self.launch(answers, dry_run=False, shared_gpu=True, profile_every=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.history.read_text().splitlines()), 1)
        manifests = list((self.root / "simulator/training/sweeps").glob("*/sweep.json"))
        self.assertEqual(len(manifests), 1)
        sweep = json.loads(manifests[0].read_text())
        self.assertEqual([trial["value"] for trial in sweep["trials"]], [.0001, .0003, .0006])
        self.assertTrue(all(trial["options"]["profile_every"] == 10 for trial in sweep["trials"]))

    def test_shared_gpu_rejects_resource_sweeps_and_honors_optional_cap(self):
        invalid = self.launch(self.sweep_answers(12, ["16G", "32G"]), shared_gpu=True)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertFalse(self.log.exists())
        limited = self.launch(self.sweep_answers(10, [".0001", ".0003", ".0006"]), shared_gpu=True, max_parallel=1)
        self.assertEqual(limited.returncode, 0, limited.stderr)
        self.assertIn("max parallel=1", limited.stdout)

    def test_collection_profile_interval_is_explicit(self):
        result = self.launch(profile_every=10, SIM_PROFILE_EVERY="99")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SIM_PROFILE_EVERY=10", result.stdout)
        self.assertNotIn("SIM_PROFILE_EVERY=99", result.stdout)
        default = self.launch(SIM_PROFILE_EVERY="99")
        self.assertIn("SIM_PROFILE_EVERY=0", default.stdout)
        invalid = self.launch(profile_every=-1)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("nonnegative integer", invalid.stderr)
        self.assertFalse(self.log.exists())

    def test_invalid_advancement_blocks_preview_and_submission(self):
        path = self.root / "simulator/setups/curricula/shield-axe-curriculum.json"
        value = json.loads(path.read_text())
        value["stages"][0]["advance"] = {"updates": 0}
        path.write_text(json.dumps(value))
        for dry_run in (True, False):
            with self.subTest(dry_run=dry_run):
                result = self.launch([""] * 16 + ["y"], dry_run=dry_run)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("validation failed; nothing submitted", result.stderr)
                self.assertIn("ERROR", result.stderr)
                self.assertNotIn("Training settings", result.stdout)
                self.assertNotIn("sbatch --parsable", result.stdout)
                self.assertFalse(self.log.exists())

    def test_missing_reference_blocks_submission(self):
        (self.root / "simulator/setups/policies/test.json").unlink()
        result = self.launch([""] * 16 + ["y"], dry_run=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("test.json", result.stderr)
        self.assertIn("validation failed; nothing submitted", result.stderr)
        self.assertFalse(self.log.exists())

    def test_malformed_json_blocks_submission(self):
        (self.root / "simulator/setups/curricula/shield-axe-curriculum.json").write_text("{broken")
        result = self.launch([""] * 16 + ["y"], dry_run=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("validation failed; nothing submitted", result.stderr)
        self.assertFalse(self.log.exists())

    def test_unselected_invalid_plan_does_not_block_valid_submission(self):
        (self.root / "simulator/setups/curricula/unselected.json").write_text("{broken")
        result = self.launch([""] * 16 + ["y"], dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Validated 1 plan(s); 0 failed", result.stdout)
        self.assertTrue(self.log.exists())

    def test_other_gpu_presets_and_fighting_plan(self):
        for gpu, partition, arch, worlds, rollout in (("v100", "dgx", 70, 2048, 128),
                                                      ("teaching", "teaching", 75, 256, 64)):
            with self.subTest(gpu=gpu):
                result = self.launch([gpu, "1"] + [""] * 14)
                self.assertEqual(result.returncode, 0, result.stderr)
                for expected in (f"--partition={partition}", f"MCSIM_CUDA_ARCHITECTURES={arch}",
                                 f"SIM_ENVS={worlds}", f"SIM_ROLLOUT_STEPS={rollout}",
                                 "SIM_UPDATES=1500", "axe-shield-fighting.json"):
                    self.assertIn(expected, result.stdout)
                self.assertFalse(self.log.exists())

    def test_nested_plan_learning_rate_sweep_preview(self):
        relative = "simulator/setups/curricula/experiments/comparison.json"
        destination = self.root / relative
        self.write_plan(destination, [300, 1200])
        answers = self.sweep_answers(10, [".0001", ".0003", ".0006"])
        answers[1] = "2"
        answers[2] = "comparison-lr"
        result = self.launch(answers)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("experiments/comparison.json", result.stdout)
        commands = [shlex.split(line) for line in result.stdout.splitlines()
                    if line.lstrip().startswith("sbatch --parsable")]
        self.assertEqual(len(commands), 3)
        for rate, command in zip((".0001", ".0003", ".0006"), commands):
            self.assertIn(f"--job-name=comparison-lr-{rate}", command)
            export = next(argument for argument in command if argument.startswith("--export="))
            settings = dict(item.split("=", 1) for item in export.removeprefix("--export=ALL,").split(","))
            self.assertEqual(settings["SIM_UPDATES"], "1500")
            self.assertEqual(settings["SIM_PLAN"], relative)
            self.assertEqual(settings["SIM_OUTPUT"], f"simulator/training/runs/comparison-lr-{rate}")
            self.assertEqual(settings["SIM_LR"], rate)
        self.assertFalse(self.log.exists())

    def test_recursive_buckets_show_distinct_names_and_select_nested_default(self):
        plans = self.root / "simulator/setups/curricula"
        first = plans / "v1"
        first.mkdir()
        for plan in plans.glob("*.json"):
            plan.rename(first / plan.name)
        nested = plans / "v2/aim practice/shield-axe-curriculum.json"
        nested.parent.mkdir(parents=True)
        value = json.loads((first / nested.name).read_text())
        value["stages"] = [{**value["stages"][0], "advance": {"updates": 25}}]
        nested.write_text(json.dumps(value))
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ("v1/axe-shield-fighting.json", "v1/shield-axe-curriculum.json",
                     "v2/aim practice/shield-axe-curriculum.json"):
            self.assertIn(name, result.stdout)
        self.assertIn("Plan number [3]", result.stderr)
        self.assertIn("SIM_UPDATES=25", result.stdout)
        self.assertFalse(self.log.exists())
        result = self.launch([""] * 16 + ["y"], dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        submission = json.loads(self.log.read_text())
        export = next(argument for argument in submission["arguments"] if argument.startswith("--export="))
        self.assertIn("SIM_PLAN=simulator/setups/curricula/v2/aim practice/shield-axe-curriculum.json,", export)

    def test_empty_plan_tree_fails_without_submission(self):
        plans = self.root / "simulator/setups/curricula"
        for plan in plans.glob("*.json"):
            plan.unlink()
        (plans / "empty/deeply/nested").mkdir(parents=True)
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No training plans found", result.stderr)
        self.assertFalse(self.log.exists())

    def test_invalid_choices_reprompt_and_overrides_are_applied(self):
        answers = ["bad-gpu", "v100", "99", "1", "custom", "2-00:00:00", "0", "1024",
                   "50", "32", "256", "3", "4096", "0", "1e-4", "2", "32G", "3", "2", "0", "77:78"]
        result = self.launch(answers)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Invalid value", result.stderr)
        self.assertIn("listed plans", result.stderr)
        self.assertIn("must not exceed", result.stderr)
        for expected in ("--job-name=custom", "SIM_ENVS=1024", "SIM_UPDATES=50", "SIM_THREADS=2",
                         "SIM_LR=1e-4", "SIM_REPLAY_EVERY=0", "--dependency=afterany:77:78"):
            self.assertIn(expected, result.stdout)

    def test_confirmation_submits_once_and_clears_stale_settings(self):
        result = self.launch([""] * 16 + ["y"], dry_run=False,
                             SIM_RESUME="old.pt", SIM_OUTPUT="old-run", SIM_BUILD_DIR="old-build",
                             SIM_ENVIRONMENT="old.json", SBATCH_PARTITION="wrong")
        self.assertEqual(result.returncode, 0, result.stderr)
        submission = json.loads(self.log.read_text())
        self.assertEqual(submission["cwd"], str(self.root))
        self.assertEqual(submission["inherited"], [])
        self.assertIn("rosie/train.sbatch", submission["arguments"])
        self.assertIn("--resolved-options", submission["arguments"])
        self.assertIn("--partition=dgxh100", submission["arguments"])
        self.assertTrue((self.root / "rosie/logs").is_dir())
        self.assertIn("Submitted job 12345", result.stdout)
        self.assertIn("runs/shield-axe-curriculum", result.stdout)

    def test_custom_name_sets_job_and_dashboard_run_directory(self):
        result = self.launch(["", "", "lr-experiment"] + [""] * 13 + ["y"], dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = json.loads(self.log.read_text())["arguments"]
        self.assertIn("--job-name=lr-experiment", arguments)
        export = next(argument for argument in arguments if argument.startswith("--export="))
        self.assertIn("SIM_OUTPUT=simulator/training/runs/lr-experiment,", export)
        self.assertIn("Run: simulator/training/runs/lr-experiment", result.stdout)

    def test_enter_at_confirmation_cancels(self):
        result = self.launch(dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Cancelled", result.stdout)
        self.assertFalse(self.log.exists())

    def sweep_answers(self, index, values):
        answers = [""] * 16
        answers[2] = "sweep-test"
        answers[index:index + 1] = ["multiple", *values, ""]
        return answers + ["y"]

    def test_learning_rate_sweep_submits_only_one_changed_setting(self):
        rates = [".0001", ".0003", ".0006"]
        answers = self.sweep_answers(10, rates)
        answers[-2] = "77:78"
        result = self.launch(answers, dry_run=False, SIM_RESUME="old.pt", SBATCH_PARTITION="wrong")
        self.assertEqual(result.returncode, 0, result.stderr)
        submissions = [json.loads(line) for line in self.history.read_text().splitlines()]
        self.assertEqual(len(submissions), 3)
        common = None
        for rate, submission in zip(rates, submissions):
            arguments = submission["arguments"]
            self.assertEqual(submission["inherited"], [])
            self.assertIn(f"--job-name=sweep-test-{rate}", arguments)
            export = next(argument for argument in arguments if argument.startswith("--export="))
            settings = dict(item.split("=", 1) for item in export.removeprefix("--export=ALL,").split(","))
            self.assertEqual(settings.pop("SIM_LR"), rate)
            self.assertEqual(settings.pop("SIM_OUTPUT"), f"simulator/training/runs/sweep-test-{rate}")
            if common is None:
                common = settings
            self.assertEqual(settings, common)
            self.assertIn("--dependency=afterany:77:78", arguments)
            self.assertIn(f"Run: simulator/training/runs/sweep-test-{rate}", result.stdout)

    def test_sweep_dry_run_previews_every_job_without_submitting(self):
        result = self.launch(self.sweep_answers(10, [".0001", ".0003", ".0006"]))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("sbatch --parsable"), 3)
        self.assertIn("3 jobs", result.stdout)
        self.assertIn("concurrently", result.stdout)
        self.assertNotIn("--dependency=", result.stdout)
        self.assertNotIn("previous-job-id", result.stdout)
        self.assertFalse(self.log.exists())

    def test_sweep_without_explicit_dependencies_submits_independent_jobs(self):
        result = self.launch(self.sweep_answers(10, [".0001", ".0003", ".0006"]), dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        submissions = [json.loads(line) for line in self.history.read_text().splitlines()]
        self.assertEqual(len(submissions), 3)
        for submission in submissions:
            self.assertFalse(any(argument.startswith("--dependency=") for argument in submission["arguments"]))

    def test_second_multiple_reprompts_for_single_value(self):
        answers = self.sweep_answers(4, ["1024", "2048"])
        answers[13:14] = ["multiple", "0.0001"]
        result = self.launch(answers, dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Only one setting can use multiple", result.stderr)
        submissions = [json.loads(line) for line in self.history.read_text().splitlines()]
        self.assertEqual(len(submissions), 2)
        for submission in submissions:
            self.assertIn("SIM_LR=0.0001,", " ".join(submission["arguments"]))

    def test_sweep_rejects_invalid_empty_and_duplicate_values(self):
        result = self.launch(self.sweep_answers(10, ["", "0", "bad", ".0001", ".0001", ".0003"]), dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("at least one value", result.stderr)
        self.assertIn("Invalid value", result.stderr)
        self.assertIn("already included", result.stderr)
        self.assertEqual(len(self.history.read_text().splitlines()), 2)

    def test_cpu_sweep_keeps_threads_valid_and_fixed(self):
        result = self.launch(self.sweep_answers(11, ["8", "2"]), dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        submissions = [json.loads(line) for line in self.history.read_text().splitlines()]
        self.assertEqual(len(submissions), 2)
        for cores, submission in zip((8, 2), submissions):
            self.assertIn(f"--cpus-per-gpu={cores}", submission["arguments"])
            self.assertIn("SIM_THREADS=2,", " ".join(submission["arguments"]))

    def test_thread_sweep_rejects_values_above_allocated_cores(self):
        result = self.launch(self.sweep_answers(13, ["2", "9", "4"]), dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("must not exceed", result.stderr)
        self.assertEqual(len(self.history.read_text().splitlines()), 2)

    def test_existing_run_name_aborts_entire_sweep_before_submission(self):
        directory = self.root / "simulator/training/runs/sweep-test-.0003"
        directory.mkdir(parents=True)
        result = self.launch(self.sweep_answers(10, [".0001", ".0003"]), dry_run=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)
        self.assertFalse(self.log.exists())

    def test_sweep_submission_failure_stops_remaining_jobs(self):
        result = self.launch(self.sweep_answers(10, [".0001", ".0003", ".0006"]), dry_run=False,
                             SUBMIT_TEST_FAIL_AT="2")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout.count("Submitted job"), 1)
        self.assertEqual(len(self.history.read_text().splitlines()), 2)
        self.assertIn("no further jobs submitted", result.stderr)

    def test_canceled_sweep_submits_nothing(self):
        answers = self.sweep_answers(10, [".0001", ".0003"])
        answers[-1] = ""
        result = self.launch(answers, dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Cancelled", result.stdout)
        self.assertFalse(self.log.exists())

    def test_closed_sweep_input_submits_nothing(self):
        result = self.launch([""] * 10 + ["multiple", ".0001"], dry_run=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Input closed", result.stderr)
        self.assertFalse(self.log.exists())

    def test_wall_time_sweep_uses_filename_safe_suffixes(self):
        result = self.launch(self.sweep_answers(3, ["00:30:00", "01:00:00"]), dry_run=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        submissions = [json.loads(line) for line in self.history.read_text().splitlines()]
        self.assertEqual(len(submissions), 2)
        for time, submission in zip(("00:30:00", "01:00:00"), submissions):
            self.assertIn(f"--time={time}", submission["arguments"])
            self.assertIn(f"--job-name=sweep-test-{time.replace(':', '-')}", submission["arguments"])

    def test_sweep_name_length_includes_value_suffix(self):
        answers = self.sweep_answers(10, [".0001", ".0003"])
        answers[2] = "a" * 118
        result = self.launch(answers, dry_run=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("120 filename-safe characters", result.stderr)
        self.assertFalse(self.log.exists())

    def test_closed_input_does_not_submit(self):
        result = self.launch(["h100"], dry_run=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Input closed", result.stderr)
        self.assertFalse(self.log.exists())

    def test_submission_failure_is_not_reported_as_success(self):
        result = self.launch([""] * 16 + ["y"], dry_run=False, SUBMIT_TEST_FAIL="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Submitted job", result.stdout)


@unittest.skipUnless(os.name != "nt" and shutil.which("bash"), "Requires a POSIX shell")
class LocalRunnerTests(unittest.TestCase):
    def test_ppo_overrides_reach_local_trainer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            runner = root / "rosie/train-local.sh"
            runner.parent.mkdir(parents=True)
            shutil.copyfile(Path(__file__).resolve().parents[2] / "rosie/train-local.sh", runner)
            (root / "simulator/training").mkdir(parents=True)
            plan = root / "simulator/setups/curricula/shield-axe-curriculum.json"
            plan.parent.mkdir(parents=True)
            plan.write_text("{}")

            tools = Path(temporary) / "tools"
            tools.mkdir()
            cmake = tools / "cmake"
            cmake.write_text("#!/usr/bin/env bash\n"
                             "if [[ \"$1\" == --version ]]; then printf 'cmake version 3.24.1\\n'; exit; fi\n"
                             "while [[ \"$#\" -gt 0 ]]; do\n"
                             "    if [[ \"$1\" == -B ]]; then build_dir=\"$2\"; shift 2; else shift; fi\n"
                             "done\n"
                             "if [[ -n \"${build_dir:-}\" ]]; then\n"
                             "    mkdir -p \"$build_dir\"\n"
                             "    : > \"$build_dir/minecraft_sim_training.so\"\n"
                             "fi\n")
            cmake.chmod(0o700)
            for name in ("nvcc", "nvidia-smi"):
                tool = tools / name
                tool.write_text("#!/usr/bin/env bash\nexit 0\n")
                tool.chmod(0o700)

            venv_python = root / ".venv-rosie/bin/python"
            venv_python.parent.mkdir(parents=True)
            venv_python.write_text(
                f"#!{sys.executable}\nimport json, os, sys\nfrom pathlib import Path\n"
                "if sys.argv[1] == '-c':\n"
                "    print('PyTorch: mocked CUDA: 12.4')\n"
                "else:\n"
                "    Path(os.environ['LOCAL_TRAIN_ARGS']).write_text(json.dumps(sys.argv[1:]))\n"
            )
            venv_python.chmod(0o700)
            arguments_file = Path(temporary) / "trainer-args.json"
            environment = {
                **os.environ,
                "PATH": str(tools) + os.pathsep + os.environ["PATH"],
                "LOCAL_TRAIN_ARGS": str(arguments_file),
                "SIM_PLAN": str(plan),
                "SIM_ROLLOUT_BACKEND": "auto",
                "SIM_GAMMA": "0.9",
                "SIM_GAE_LAMBDA": "0.8",
                "SIM_CLIP_EPS": "0.1",
                "SIM_VF_COEF": "0.25",
                "SIM_ENT_COEF": "0.025",
                "SIM_MAX_GRAD_NORM": "1",
            }
            flags = ["--resolved-options", str(root / "options, with spaces.json"),
                     "--trusted-model-module", "trusted.model", "--trusted-trainer-module", "trusted.trainer",
                     "--trainer", "custom", "--trainer-version", "1", "--trainer-options", '{"label":"a,b"}']
            result = subprocess.run(["bash", str(runner), *flags], cwd=temporary, env=environment,
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            arguments = json.loads(arguments_file.read_text())
            for flag, value in zip(flags[::2], flags[1::2]):
                self.assertEqual(arguments[arguments.index(flag) + 1], value)
            self.assertEqual(arguments[arguments.index("--rollout-backend") + 1], "auto")
            for flag, value in (("--gamma", "0.9"), ("--gae-lambda", "0.8"), ("--clip-eps", "0.1"),
                                ("--vf-coef", "0.25"), ("--ent-coef", "0.025"), ("--max-grad-norm", "1")):
                self.assertEqual(arguments[arguments.index(flag) + 1], value)


@unittest.skipUnless(os.name != "nt" and shutil.which("bash"), "Requires a POSIX shell")
class DashboardConnectLocalTests(unittest.TestCase):
    def test_non_rosie_host_runs_dashboard_command_locally(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            (root / "rosie").mkdir(parents=True)
            (root / "simulator/training/runs").mkdir(parents=True)
            shutil.copyfile(Path(__file__).resolve().parents[2] / "rosie/dashboard-connect.sh",
                            root / "rosie/dashboard-connect.sh")
            tools = Path(temporary) / "tools"
            tools.mkdir()
            hostname = tools / "hostname"
            hostname.write_text("#!/usr/bin/env bash\nprintf 'local-wsl\\n'\n")
            hostname.chmod(0o700)
            python = tools / "python3"
            python.write_text(f"#!{sys.executable}\nimport json, os, sys\nfrom pathlib import Path\nPath(os.environ['LOCAL_DASHBOARD_ARGS']).write_text(json.dumps(sys.argv[1:]))\n")
            python.chmod(0o700)
            arguments_file = Path(temporary) / "python-args.json"
            environment = {**os.environ, "PATH": str(tools) + os.pathsep + os.environ["PATH"],
                           "LOCAL_DASHBOARD_ARGS": str(arguments_file), "ROSIE_SSH_JUMP": "",
                           "ROSIE_PROJECT_DIR": "", "ROSIE_JOB_ID": ""}
            result = subprocess.run(["bash", str(root / "rosie/dashboard-connect.sh")], cwd=temporary,
                                    env=environment, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Starting the dashboard from this local checkout", result.stdout)
            arguments = json.loads(arguments_file.read_text())
            self.assertEqual(arguments[:3], ["-B", "-m", "simulator.training.dashboard"])
            self.assertIn(str(root / "simulator/training/runs"), arguments)
            self.assertEqual(arguments[-2:], ["--port", "0"])
            self.assertNotIn("ssh", arguments)
            environment["ROSIE_PROJECT_DIR"] = "/remote/project"
            explicit = subprocess.run(["bash", str(root / "rosie/dashboard-connect.sh"), "--local"],
                                      cwd=temporary, env=environment, capture_output=True, text=True, timeout=10)
            self.assertEqual(explicit.returncode, 0, explicit.stderr)
            self.assertIn("Starting the dashboard from this local checkout", explicit.stdout)

    def test_remote_mode_requires_checkout_or_job_on_local_host(self):
        script = Path(__file__).resolve().parents[2] / "rosie/dashboard-connect.sh"
        with tempfile.TemporaryDirectory() as temporary:
            hostname = Path(temporary) / "hostname"
            hostname.write_text("#!/usr/bin/env bash\nprintf 'local-wsl\\n'\n")
            hostname.chmod(0o700)
            environment = {**os.environ, "PATH": temporary + os.pathsep + os.environ["PATH"],
                           "ROSIE_SSH_JUMP": "", "ROSIE_PROJECT_DIR": "", "ROSIE_JOB_ID": ""}
            result = subprocess.run(["bash", str(script), "--remote"], env=environment,
                                    capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ROSIE_PROJECT_DIR", result.stderr)
            self.assertNotIn("Starting the dashboard from this local checkout", result.stdout)

    def test_remote_mode_uses_ssh_with_explicit_checkout(self):
        script = Path(__file__).resolve().parents[2] / "rosie/dashboard-connect.sh"
        with tempfile.TemporaryDirectory() as temporary:
            for name, body in (("hostname", "printf 'local-wsl\\n'"),
                               ("ssh", "printf 'SSH_SELECTED\\n' >&2; exit 1")):
                tool = Path(temporary) / name
                tool.write_text("#!/usr/bin/env bash\n" + body + "\n")
                tool.chmod(0o700)
            environment = {**os.environ, "PATH": temporary + os.pathsep + os.environ["PATH"],
                           "ROSIE_SSH_JUMP": "2", "ROSIE_SSH_USER": "student",
                           "ROSIE_PROJECT_DIR": "/remote/project", "ROSIE_JOB_ID": ""}
            result = subprocess.run(["bash", str(script), "--remote"], env=environment,
                                    capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SSH_SELECTED", result.stderr)
            self.assertNotIn("Starting the dashboard from this local checkout", result.stdout)


@unittest.skipUnless(os.name != "nt" and shutil.which("bash"), "Requires a POSIX shell")
class DashboardDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.tools = Path(self.temporary.name)
        script = Path(__file__).resolve().parents[2] / "rosie/dashboard-connect.sh"
        self.discovery = script.read_text().split("<<'REMOTE'\n", 1)[1].split("\nREMOTE\n", 1)[0]
        self.project = self.tools / "project with spaces"
        dashboard = self.project / "simulator/training/dashboard.py"
        dashboard.parent.mkdir(parents=True)
        dashboard.write_text('"""Test dashboard marker."""\n', encoding="utf-8")
        self.calls = self.tools / "slurm-calls"
        self.jobs = {
            "77": {"name": "shield-axe-curriculum", "state": "RUNNING", "work_dir": "/project",
                   "command": "/project/rosie/train.sbatch", "node": "test-node"},
            "78": {"name": "axe-shield-fighting", "state": "RUNNING", "work_dir": "/project",
                   "command": "/project/rosie/train.sbatch", "node": "test-node"},
        }
        mock = f"#!{sys.executable}\n" + '''import json
import os
from pathlib import Path
import sys

with Path(os.environ["DASHBOARD_TEST_CALLS"]).open("a") as calls:
    calls.write(Path(sys.argv[0]).name + "\\n")
jobs = json.loads(os.environ["DASHBOARD_TEST_JOBS"])
arguments = sys.argv[1:]
if Path(sys.argv[0]).name == "squeue":
    assert "--states=RUNNING" in arguments
    selected = next((value.split("=", 1)[1] for value in arguments if value.startswith("--jobs=")), None)
    for job_id, job in jobs.items():
        if job["state"] != "RUNNING" or (selected is not None and job_id != selected):
            continue
        if "--format=%i" in arguments:
            print(job_id)
        else:
            print(f'{job_id}|{job["name"]}|{job["node"]}')
elif arguments[:2] == ["show", "job"]:
    job = jobs[arguments[-1]]
    print(f'JobId={arguments[-1]} Command={job["command"]} WorkDir={job["work_dir"]}')
elif arguments[:2] == ["show", "hostnames"]:
    print(arguments[-1])
else:
    raise SystemExit(2)
'''
        for name in ("squeue", "scontrol"):
            executable = self.tools / name
            executable.write_text(mock)
            executable.chmod(0o700)

    def discover(self, job_id="", project_dir=None, **settings):
        environment = {**os.environ, "PATH": str(self.tools) + os.pathsep + os.environ["PATH"],
                       "DASHBOARD_TEST_JOBS": json.dumps(self.jobs), "USER": "test-user",
                       "DASHBOARD_TEST_CALLS": str(self.calls), **settings}
        return subprocess.run(["bash", "-s", "--", job_id,
                               str(self.project) if project_dir is None else project_dir], input=self.discovery,
                              env=environment, capture_output=True, text=True, timeout=10)

    def test_default_uses_management_node_without_querying_jobs(self):
        self.jobs["76"] = {**self.jobs["77"], "command": "/other/job.sbatch"}
        result = self.discover()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().split("\t"), ["-", "-", str(self.project)])
        self.assertFalse(self.calls.exists())

    def test_no_jobs_are_required(self):
        self.jobs.clear()
        result = self.discover()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().split("\t"), ["-", "-", str(self.project)])
        self.assertFalse(self.calls.exists())

    def test_unspecified_remote_checkout_requires_explicit_path(self):
        result = self.discover(project_dir="", HOME=str(self.tools))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ROSIE_PROJECT_DIR", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertFalse(self.calls.exists())

    def test_home_relative_checkout(self):
        result = self.discover(project_dir="~/project with spaces", HOME=str(self.tools))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().split("\t"), ["-", "-", str(self.project)])

    def test_missing_checkout_reports_override(self):
        result = self.discover(project_dir=str(self.tools / "missing"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Dashboard not found", result.stderr)
        self.assertIn("ROSIE_PROJECT_DIR", result.stderr)
        self.assertFalse(self.calls.exists())

    def test_explicit_custom_named_job(self):
        result = self.discover("78", project_dir="")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().split("\t"), ["78", "test-node", "/project"])

    def test_default_name_still_works(self):
        self.jobs["77"]["name"] = "cambium-sim"
        result = self.discover("77")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_pending_jobs_are_not_selected(self):
        for job in self.jobs.values():
            job["state"] = "PENDING"
        self.assertEqual(self.discover().returncode, 0)
        result = self.discover("77")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("running", result.stderr)

    def test_non_training_job_is_rejected_even_with_default_name(self):
        self.jobs = {"77": {**self.jobs["77"], "name": "cambium-sim", "command": "/other/job.sbatch"}}
        self.assertEqual(self.discover().returncode, 0)
        result = self.discover("77")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("rosie/train.sbatch", result.stderr)

    def test_other_job_directories_do_not_affect_management_hosting(self):
        self.jobs["78"]["work_dir"] = "/other-project"
        result = self.discover()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().split("\t"), ["-", "-", str(self.project)])
        self.assertFalse(self.calls.exists())
        explicit = self.discover("78")
        self.assertEqual(explicit.returncode, 0, explicit.stderr)
        self.assertIn("/other-project", explicit.stdout)


class WorldDuelPolicyTests(unittest.TestCase):
    def test_runtime_world_scenario_accepts_explicit_loadouts(self):
        from simulator.training.contract import from_legacy
        from simulator.training.environment import SCHEMA
        from simulator.training.serve import DuelPolicy

        loadout_a = {"weapons": ["minecraft:diamond_sword", *(["minecraft:air"] * 8)],
                     "selected": 0, "offhand": "minecraft:shield",
                     "armor": {"helmet": "minecraft:diamond_helmet"}}
        loadout_b = {"weapons": ["minecraft:iron_sword", *(["minecraft:air"] * 8)],
                     "selected": 0, "offhand": "minecraft:air", "armor": {}}
        scenario = {"format": "minecraft_sim_environment", "version": 1, "minecraft": "26.3",
                    "profile": "configured", "bounds": {"min": [0, 0, 0], "size": [1, 1, 1]},
                    "blocks": [], "rules": {"simulate_food": False, "natural_regeneration": False},
                    "players": [{"position": [0.5, 1, 0.5], "velocity": [0, 0, 0], "yaw": 0, "pitch": 0,
                                 "on_ground": False, "loadout": loadout_a},
                                {"position": [0.5, 1, 0.5], "velocity": [0, 0, 0], "yaw": 0, "pitch": 0,
                                 "on_ground": False, "loadout": loadout_b}]}
        configuration = {"format": "minecraft_sim_duel", "version": 1, "policy": from_legacy(SCHEMA),
                         "environment": scenario, "max_ticks": 1200,
                         "fighters": [{"type": "scripted", "controller": "stationary_target"},
                                      {"type": "scripted", "controller": "stationary_target"}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "world-duel.json"
            path.write_text(json.dumps(configuration), encoding="utf-8")
            policy = DuelPolicy(path)

        self.assertEqual(policy.info["max_ticks"], 1200)
        self.assertEqual(policy.info["environment"]["players"][0]["loadout"]["offhand"], "minecraft:shield")
        self.assertEqual(policy.info["environment"]["players"][0]["loadout"]["armor"]["helmet"], "minecraft:diamond_helmet")
        self.assertEqual(len(policy.info["environment"]["players"][1]["loadout"]["weapons"]), 9)


class RosieTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.game = self.root / "Minecraft with spaces"
        self.remote = self.root / "remote runs"
        self.run = self.remote / "rosie-123"
        self.run.mkdir(parents=True)
        (self.run / "latest.pt").write_bytes(b"fake checkpoint\x00\xff")
        (self.run / "config.json").write_text('{"environment":"test"}', encoding="utf-8")
        (self.run / "replays").mkdir()
        (self.run / "replays" / "sample.jsonl").write_bytes(b'{"frame":0}\n')
        configure(self.game, "rosie-test", "student@ad.msoe.edu", str(self.remote))
        self.rosie = Rosie(self.game)

        def local_command(action, **values):
            request = {"action": action, "runs_directory": str(self.remote), **values}
            encoded = base64.b64encode(json.dumps(request).encode()).decode()
            return [sys.executable, "-c", REMOTE_SCRIPT, encoded]

        self.local_command = local_command
        self.command_patch = patch.object(self.rosie, "ssh_command", side_effect=local_command)
        self.command_patch.start()
        self.addCleanup(self.command_patch.stop)

    def test_list_select_and_replay(self):
        self.assertEqual(self.rosie.select("latest", checkpoint=True), "rosie-123")
        manifest = self.rosie.manifest("rosie-123")
        destination = self.rosie.replay("rosie-123", manifest)
        self.assertEqual(destination.parent, self.game / "sim-replays")
        self.assertEqual(destination.read_bytes(), b'{"frame":0}\n')
        with patch.object(self.rosie, "ssh_command", side_effect=AssertionError("cached transfer")):
            self.assertEqual(self.rosie.replay("rosie-123", manifest), destination)

    def test_checkpoint_refresh_and_offline(self):
        manifest = self.rosie.manifest("rosie-123")
        checkpoint = self.rosie.checkpoint("rosie-123", manifest)
        self.assertEqual(checkpoint.read_bytes(), (self.run / "latest.pt").read_bytes())
        (self.run / "latest.pt").write_bytes(b"new weights")
        manifest = self.rosie.manifest("rosie-123")
        self.rosie.checkpoint("rosie-123", manifest)
        offline = Rosie(self.game, offline=True)
        self.assertEqual(offline.select("latest", checkpoint=True), "rosie-123")
        self.assertEqual(offline.checkpoint("rosie-123", offline.manifest("rosie-123")).read_bytes(), b"new weights")
        with self.assertRaisesRegex(ValueError, "not cached"):
            offline.replay("rosie-123", manifest)

    def test_import_local_checkpoint_indexes_policy_and_environment(self):
        import torch
        from backend.fast_rl_model import ActorCritic
        from simulator.training.environment import ROOT, SCHEMA

        environment = json.loads((ROOT / "simulator/environments/duel.json").read_text())
        source = self.root / "my policy.pt"
        torch.save({"format": "minecraft_sim_ppo", "version": 1, "update": 42,
                    "metadata": {"schema": SCHEMA, "hidden_dim": 8, "max_ticks": 300,
                                 "players_per_environment": 2, "learner": "both_shared_policy",
                                 "environment": environment},
                    "model": ActorCritic(22, 8, 9).state_dict()}, source)
        with patch.object(self.rosie, "ssh_command", side_effect=AssertionError("import contacted Rosie")):
            library = self.rosie.import_checkpoint(source)
        self.assertEqual(len(library["policies"]), 1)
        self.assertEqual(library["policies"][0]["update"], 42)
        self.assertEqual(library["policies"][0]["name"], "my policy")
        self.assertEqual(library["runs"][0]["name"], "my policy")
        self.assertEqual(len(library["environments"]), 1)
        self.assertEqual(Path(library["policies"][0]["path"]).read_bytes(), source.read_bytes())
        before = (self.rosie.cache / "library.json").read_bytes()
        invalid = self.root / "invalid.pt"
        torch.save({"format": "other"}, invalid)
        with self.assertRaises(ValueError):
            self.rosie.import_checkpoint(invalid)
        self.assertEqual((self.rosie.cache / "library.json").read_bytes(), before)
        self.assertEqual(len(list(self.rosie.cache.glob("import-*"))), 1)

    def test_import_command_needs_no_rosie_configuration(self):
        import torch
        from backend.fast_rl_model import ActorCritic
        from simulator.training.environment import ROOT, SCHEMA

        environment = json.loads((ROOT / "simulator/environments/duel.json").read_text())
        source = self.root / "local policy.pt"
        torch.save({"format": "minecraft_sim_ppo", "version": 1,
                    "metadata": {"schema": SCHEMA, "hidden_dim": 8, "max_ticks": 300,
                                 "players_per_environment": 2, "learner": "both_shared_policy",
                                 "environment": environment},
                    "model": ActorCritic(22, 8, 9).state_dict()}, source)
        fresh_game = self.root / "fresh game"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = main(["import", "--checkpoint", str(source), "--minecraft-directory", str(fresh_game), "--json"])
        self.assertEqual(result, 0, output.getvalue())
        event = json.loads(output.getvalue().splitlines()[-1])
        self.assertEqual(event["event"], "imported")
        self.assertEqual(event["name"], "local policy")
        self.assertTrue((fresh_game / "sim-rosie-cache" / "library.json").is_file())

    def test_inference_build_command_uses_absolute_data_paths(self):
        from simulator.training.build_inference import ROOT, build_command, platform_name

        command = build_command()
        self.assertIn("--onefile", command)
        self.assertTrue(any(str(ROOT / "contracts/policy_catalogue.json") in item for item in command))
        self.assertTrue(any(str(ROOT / "contracts/bridge_observation_descriptors.json") in item for item in command))
        self.assertTrue(any(str(ROOT / "simulator/training/reward_weights.json") in item for item in command))
        self.assertRegex(platform_name(), r"^(windows|linux|macos)-(x86_64|arm64)$")

    def test_structured_bridge_sync_indexes_checkpoint_and_snapshot(self):
        import torch
        from backend.fast_rl_model import BridgeActorCritic
        from simulator.training.contract import bridge_observation_descriptor, from_legacy
        from simulator.training.environment import ROOT, SCHEMA

        contract = from_legacy(SCHEMA)
        descriptor = bridge_observation_descriptor(2)
        scenario = json.loads((ROOT / "simulator/tests/reset_environment.json").read_text())
        scenario["experimental_bridge"] = {
            "mode": {"name": "bridge", "version": 1},
            "goals": [{"min": [0, 1, 2.4], "max": [1, 3, 2.9]},
                      {"min": [0, 1, -1.1], "max": [1, 3, -0.8]}],
            "void_y": -2,
            "match": {"goals_to_win": 2, "max_ticks": 100, "cage_ticks": 0,
                      "persist_blocks_on_goal": True, "arrow_refill_ticks": 0},
            "task_rewards": {"score": 2.0, "win": 5.0, "loss": -3.0},
        }
        saved = {"format": "minecraft_sim_ppo", "version": 1, "update": 42,
                 "metadata": {"schema": contract, "contract": contract, "hidden_dim": 8, "max_ticks": 300,
                              "players_per_environment": 2, "learner": "opponent_pool", "scenario": scenario,
                              "bridge_observation": descriptor},
                 "model": BridgeActorCritic(contract["observation_dim"], descriptor, 8,
                          dict(zip(contract["action_names"], contract["action_sizes"]))).state_dict()}
        torch.save(saved, self.run / "latest.pt")
        (self.run / "snapshots").mkdir()
        torch.save({**saved, "update": 21}, self.run / "snapshots/bridge.pt")
        self.rosie.sync("rosie-123", self.rosie.manifest("rosie-123"))
        library = json.loads((self.rosie.cache / "library.json").read_text())
        self.assertEqual([entry["update"] for entry in library["policies"]], [42, 21])
        self.assertTrue(all(entry["protocol"] == 2 for entry in library["policies"]))
        self.assertEqual(library["environments"][0]["environment"]["experimental_bridge"], scenario["experimental_bridge"])

        output = io.StringIO()
        with patch.object(Rosie, "ssh_command", side_effect=self.local_command), \
                patch("http.server.ThreadingHTTPServer.serve_forever"), contextlib.redirect_stdout(output):
            self.assertEqual(main(["duel", "--run", "rosie-123", "--minecraft-directory", str(self.game), "--json"]), 0)
        event = json.loads(output.getvalue().splitlines()[-1])
        self.assertEqual((event["event"], event["protocol"]), ("policy", 2))

        checkpoint = self.rosie.cache / "rosie-123/snapshots/bridge.pt"
        output = io.StringIO()
        with patch("http.server.ThreadingHTTPServer.serve_forever"), contextlib.redirect_stdout(output):
            self.assertEqual(main(["local-bridge-duel", "--checkpoint", str(checkpoint),
                                   "--opponent-checkpoint", str(self.rosie.cache / "rosie-123/latest.pt"),
                                   "--minecraft-directory", str(self.game), "--json"]), 0)
        event = json.loads(output.getvalue().splitlines()[-1])
        self.assertEqual((event["event"], event["protocol"]), ("policy", 2))

        output = io.StringIO()
        checkpoint = self.rosie.cache / "rosie-123/snapshots/bridge.pt"
        with patch("http.server.ThreadingHTTPServer.serve_forever"), contextlib.redirect_stdout(output):
            self.assertEqual(main(["local-bridge", "--checkpoint", str(checkpoint),
                                   "--minecraft-directory", str(self.game), "--json"]), 0)
        event = json.loads(output.getvalue().splitlines()[-1])
        self.assertEqual((event["event"], event["protocol"]), ("policy", 2))

    def test_named_snapshot_sync_and_persistent_local_library(self):
        import torch
        from backend.fast_rl_model import ActorCritic
        from simulator.training.contract import from_legacy
        from simulator.training.environment import ROOT, SCHEMA

        environment = json.loads((ROOT / "simulator/environments/duel.json").read_text())
        saved = {"format": "minecraft_sim_ppo", "version": 1, "update": 100,
                 "metadata": {"schema": SCHEMA, "hidden_dim": 8, "max_ticks": 300,
                              "players_per_environment": 2, "learner": "both_shared_policy", "environment": environment},
                 "model": ActorCritic(22, 8, 9).state_dict()}
        torch.save(saved, self.run / "latest.pt")
        (self.run / "snapshots").mkdir()
        torch.save({**saved, "update": 50}, self.run / "snapshots/stage-50.pt")
        variant = json.loads(json.dumps(environment))
        variant["bounds"]["size"][0] += 2
        (self.run / "config.json").write_text(json.dumps({"experiment": {"policy": from_legacy(SCHEMA),
            "stages": [{"name": "practice", "scenario": {"arenas": [{"environment": environment},
                                                                   {"environment": environment},
                                                                   {"environment": variant}]}}]}}))
        manifest = self.rosie.manifest("rosie-123")
        self.assertEqual(manifest["snapshots"][0]["name"], "stage-50.pt")
        self.rosie.checkpoint("rosie-123", manifest)
        self.rosie.sync_snapshots("rosie-123", manifest)
        library = self.rosie.index_run("rosie-123")
        self.assertEqual([entry["update"] for entry in library["policies"]], [100, 50])
        source_groups = [{source["id"] for source in entry["sources"]} for entry in library["environments"]]
        self.assertEqual(len(library["environments"]), 3)
        self.assertEqual({source["id"] for entry in library["environments"] for source in entry["sources"]},
                 {"rosie-123:latest.pt", "rosie-123:snapshots/stage-50.pt",
                  "rosie-123:stage:0:0", "rosie-123:stage:0:1", "rosie-123:stage:0:2"})
        self.assertEqual(next(group for group in source_groups if "rosie-123:stage:0:0" in group),
                 next(group for group in source_groups if "rosie-123:stage:0:1" in group))
        self.assertNotEqual(next(group for group in source_groups if "rosie-123:stage:0:0" in group),
                    next(group for group in source_groups if "rosie-123:stage:0:2" in group))
        library["policies"][0]["name"] = "My reliable fighter"
        library["runs"] = [{"id": "rosie-123", "name": "My local run alias"}]
        library["environments"][0]["sources"].append(
            {"id": "other:stage:0:0", "name": "Other run / practice", "run": "other"})
        (self.rosie.cache / "library.json").write_text(json.dumps(library))
        with patch.object(self.rosie, "ssh_command", side_effect=AssertionError("offline library contacted Rosie")):
            refreshed = self.rosie.index_run("rosie-123")
            self.assertEqual(refreshed["policies"][0]["name"], "My reliable fighter")
            self.assertEqual(refreshed["runs"][0]["name"], "My local run alias")
            self.assertEqual(len(refreshed["environments"]), 3)
            self.assertEqual({source["id"] for entry in refreshed["environments"] for source in entry["sources"]},
                             {"rosie-123:latest.pt", "rosie-123:snapshots/stage-50.pt",
                              "rosie-123:stage:0:0", "rosie-123:stage:0:1", "rosie-123:stage:0:2",
                              "other:stage:0:0"})
            self.rosie.sync_snapshots("rosie-123", manifest)
        for invalid in ("snapshots/../outside.pt", "snapshots/a/b.pt", "snapshots/file.json"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.rosie.fetch("rosie-123", invalid, self.game / "outside", {})

    def test_truncated_transfer_does_not_replace_previous_file(self):
        manifest = self.rosie.manifest("rosie-123")
        checkpoint = self.rosie.checkpoint("rosie-123", manifest)
        before = checkpoint.read_bytes()
        broken = 'import sys;sys.stdout.buffer.write(b\'{"size":20,"mtime_ns":1,"sha256":"bad"}\\nshort\')'
        with patch.object(self.rosie, "ssh_command", return_value=[sys.executable, "-c", broken]):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                self.rosie.fetch("rosie-123", "latest.pt", checkpoint, {"size":20,"mtime_ns":1})
        self.assertEqual(checkpoint.read_bytes(), before)
        self.assertEqual(list(checkpoint.parent.glob("*.part")), [])

    def test_hash_mismatch_rejected(self):
        broken = 'import sys;sys.stdout.buffer.write(b\'{"size":3,"mtime_ns":1,"sha256":"bad"}\\nabc\')'
        destination = self.game / "bad.pt"
        with patch.object(self.rosie, "ssh_command", return_value=[sys.executable, "-c", broken]):
            with self.assertRaisesRegex(ValueError, "integrity"):
                self.rosie.fetch("rosie-123", "latest.pt", destination, {"size":3,"mtime_ns":1})
        self.assertFalse(destination.exists())

    def test_names_rejected(self):
        for name in ("../outside", "--option", "a/b", "..", "run;echo bad", "x\n"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                valid_name(name)

    def test_remote_symlink_escape_rejected(self):
        outside = self.root / "outside.pt"
        outside.write_bytes(b"secret")
        (self.run / "latest.pt").unlink()
        try:
            (self.run / "latest.pt").symlink_to(outside)
        except (OSError, NotImplementedError) as error:
            self.skipTest("Symlinks unavailable: " + str(error))
        with self.assertRaisesRegex(RuntimeError, "SSH failed"):
            self.rosie.request("manifest", run="rosie-123")

    def test_remote_error_leaves_no_partial_download(self):
        with patch.object(self.rosie, "ssh_command", return_value=[sys.executable, "-c", "raise SystemExit('denied')"]):
            with self.assertRaisesRegex(RuntimeError, "denied"):
                self.rosie.fetch("rosie-123", "latest.pt", self.game / "missing.pt", {})
        self.assertEqual(list(self.game.glob("*.part")), [])

    def test_ssh_request_is_encoded_and_batch_only(self):
        rosie = Rosie(self.game)
        command = rosie.ssh_command("manifest", run="rosie-123")
        self.assertIn("BatchMode=yes", command)
        self.assertEqual(command[-2], "rosie-test")
        self.assertNotIn(str(self.remote), command[-1])
        self.assertIn("student@ad.msoe.edu", command)

    def test_terminal_session_reuses_reader_and_requires_token(self):
        configuration = {"runs_directory": str(self.remote), "token": "test-session-token", "port": 0,
                         "reader": base64.b64encode(REMOTE_SCRIPT.encode()).decode()}
        encoded = base64.b64encode(json.dumps(configuration).encode()).decode()
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen([sys.executable, "-u", "-c", SESSION_SCRIPT],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors)
            try:
                process.stdin.write(encoded.encode() + b"\n")
                process.stdin.flush()
                ready = json.loads(process.stdout.readline())
                session = {"port": ready["port"], "token": configuration["token"]}
                with session_response(session, {"action": "runs"}) as response:
                    self.assertEqual(json.load(response)[0]["name"], "rosie-123")
                with session_response(session, {"action": "manifest", "run": "rosie-123"}) as response:
                    self.assertIn("latest.pt", json.load(response)["files"])
                with session_response(session, {"action": "fetch", "run": "rosie-123", "file": "latest.pt"}) as response:
                    header = json.loads(response.readline())
                    content = response.read()
                    self.assertEqual(header["size"], len(content))
                    self.assertEqual(content, (self.run / "latest.pt").read_bytes())
                with self.assertRaisesRegex(RuntimeError, "Unauthorized"):
                    with session_response({**session, "token": "incorrect"}):
                        self.fail("Unauthenticated request succeeded")
                with self.assertRaisesRegex(RuntimeError, "Unsupported"):
                    with session_response(session, {"action": "shell"}):
                        self.fail("Unexpected operation succeeded")
                with session_response(session, {"action": "runs", "runs_directory": "/wrong-root"}) as response:
                    self.assertEqual(json.load(response)[0]["name"], "rosie-123")
                session["connection_id"] = connection_id(self.rosie.configuration)
                session_path(self.game).write_text(json.dumps(session), encoding="utf-8")
                connected = Rosie(self.game)
                with patch.object(connected, "ssh_command", side_effect=AssertionError("new SSH connection")):
                    self.assertEqual(connected.select("latest"), "rosie-123")
                    manifest = connected.manifest("rosie-123")
                    checkpoint = connected.checkpoint("rosie-123", manifest)
                    self.assertEqual(checkpoint.read_bytes(), (self.run / "latest.pt").read_bytes())
                    self.assertEqual(connected.replay("rosie-123", manifest).read_bytes(), b'{"frame":0}\n')
                self.assertIsNone(Rosie(self.game, offline=True).session)
            finally:
                process.stdin.close()
                try:
                    process.wait(timeout=5)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                    process.stdout.close()
            self.assertEqual(process.returncode, 0)

    def test_closed_terminal_connection_does_not_silently_fall_back_to_ssh(self):
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            descriptor = {"port": reserved.getsockname()[1], "token": "expired",
                          "connection_id": connection_id(self.rosie.configuration)}
            session_path(self.game).write_text(json.dumps(descriptor), encoding="utf-8")
            connected = Rosie(self.game)
            with patch.object(connected, "ssh_command", side_effect=AssertionError("password fallback")):
                with self.assertRaisesRegex(RuntimeError, "-Connect"):
                    connected.runs()

    def test_terminal_connect_uses_interactive_ssh_and_cleans_descriptor(self):
        observed = []
        def wait(timeout=None):
            observed.append(json.loads(session_path(self.game).read_text(encoding="utf-8")))
            return 0

        with patch("sys.stdin.isatty", return_value=True), patch("simulator.training.rosie.secrets.randbelow", return_value=10000), \
                patch("simulator.training.rosie.session_response", return_value=contextlib.nullcontext()), \
                patch("simulator.training.rosie.subprocess.Popen") as spawn, contextlib.redirect_stdout(io.StringIO()):
            spawn.return_value.stdout.readline.return_value = b'{"ready":true,"port":30000}\n'
            spawn.return_value.wait.side_effect = wait
            connect_terminal(self.game)
        command = spawn.call_args.args[0]
        self.assertIn("BatchMode=no", command)
        self.assertIn("ExitOnForwardFailure=yes", command)
        self.assertIn("-L", command)
        self.assertNotIn("stderr", spawn.call_args.kwargs)
        self.assertTrue(observed)
        self.assertEqual(set(observed[0]), {"port", "token", "connection_id"})
        self.assertNotIn(observed[0]["token"], " ".join(command))
        payload = spawn.return_value.stdin.write.call_args.args[0]
        self.assertEqual(json.loads(base64.b64decode(payload))["token"], observed[0]["token"])
        self.assertFalse(session_path(self.game).exists())

    def test_terminal_connect_reports_inaccessible_runs_before_saving_session(self):
        with patch("sys.stdin.isatty", return_value=True), patch("simulator.training.rosie.secrets.randbelow", return_value=10000), \
                patch("simulator.training.rosie.session_response", side_effect=[contextlib.nullcontext(), RuntimeError("missing path")]), \
                patch("simulator.training.rosie.subprocess.Popen") as spawn, contextlib.redirect_stdout(io.StringIO()):
            spawn.return_value.stdout.readline.return_value = b'{"ready":true,"port":30000}\n'
            with self.assertRaisesRegex(RuntimeError, "configured Rosie runs directory"):
                connect_terminal(self.game)
        self.assertFalse(session_path(self.game).exists())

    def test_launcher_reuses_existing_terminal_connection(self):
        descriptor = {"port": 12345, "token": "test-token",
                      "connection_id": connection_id(self.rosie.configuration)}
        session_path(self.game).write_text(json.dumps(descriptor), encoding="utf-8")
        with patch("simulator.training.rosie.session_response", return_value=contextlib.nullcontext()), \
                patch("simulator.training.rosie.subprocess.Popen") as spawn:
            ensure_connection(self.game)
        spawn.assert_not_called()

    def test_launcher_opens_visible_terminal_and_waits_for_connection(self):
        descriptor = {"port": 12345, "token": "test-token",
                      "connection_id": connection_id(self.rosie.configuration)}

        def ready(timeout):
            session_path(self.game).write_text(json.dumps(descriptor), encoding="utf-8")
            raise subprocess.TimeoutExpired("login", timeout)

        with patch("simulator.training.rosie.sys.platform", "win32"), \
                patch("simulator.training.rosie.subprocess.CREATE_NEW_CONSOLE", 16, create=True), \
                patch("simulator.training.rosie.session_response", return_value=contextlib.nullcontext()), \
                patch("simulator.training.rosie.subprocess.Popen") as spawn:
            spawn.return_value.poll.return_value = None
            spawn.return_value.wait.side_effect = ready
            ensure_connection(self.game)
        command = spawn.call_args.args[0]
        self.assertEqual(command[0], self.rosie.configuration["python"])
        self.assertIn("connect", command)
        self.assertEqual(command[-1], str(self.game.resolve()))
        self.assertEqual(spawn.call_args.kwargs, {"cwd": self.rosie.configuration["repository"], "creationflags": 16})

    def test_launcher_reconnects_stale_terminal_session(self):
        descriptor = {"port": 12345, "token": "expired",
                      "connection_id": connection_id(self.rosie.configuration)}
        session_path(self.game).write_text(json.dumps(descriptor), encoding="utf-8")
        with patch("simulator.training.rosie.sys.platform", "win32"), \
                patch("simulator.training.rosie.subprocess.CREATE_NEW_CONSOLE", 16, create=True), \
                patch("simulator.training.rosie.session_response", side_effect=[RuntimeError("closed"), contextlib.nullcontext()]), \
                patch("simulator.training.rosie.subprocess.Popen") as spawn:
            ensure_connection(self.game)
        spawn.assert_called_once()

    def test_launcher_reports_closed_login_terminal(self):
        with patch("simulator.training.rosie.sys.platform", "win32"), \
                patch("simulator.training.rosie.subprocess.CREATE_NEW_CONSOLE", 16, create=True), \
                patch("simulator.training.rosie.subprocess.Popen") as spawn:
            spawn.return_value.poll.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "closed before connecting"):
                ensure_connection(self.game)

    def test_launcher_bounds_login_wait_without_closing_terminal(self):
        with patch("simulator.training.rosie.sys.platform", "win32"), \
                patch("simulator.training.rosie.subprocess.CREATE_NEW_CONSOLE", 16, create=True), \
                patch("simulator.training.rosie.time.monotonic", side_effect=[0, 121]), \
                patch("simulator.training.rosie.subprocess.Popen") as spawn:
            spawn.return_value.poll.return_value = None
            with self.assertRaisesRegex(RuntimeError, "Finish login"):
                ensure_connection(self.game)
        spawn.return_value.terminate.assert_not_called()

    def test_cli_connects_before_remote_requests_and_skips_offline(self):
        output = io.StringIO()
        with patch("simulator.training.rosie.ensure_connection") as connect, \
                patch.object(Rosie, "runs", return_value=[]), contextlib.redirect_stdout(output):
            self.assertEqual(main(["runs", "--minecraft-directory", str(self.game), "--connect", "--json"]), 0)
        connect.assert_called_once_with(str(self.game))
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([event["event"] for event in events], ["startup", "runs"])
        with patch("simulator.training.rosie.ensure_connection") as connect, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["runs", "--minecraft-directory", str(self.game), "--connect", "--offline", "--json"]), 0)
        connect.assert_not_called()

    @unittest.skipUnless(sys.platform == "win32", "Requires Windows console creation")
    def test_windows_login_console_has_terminal_handles_from_redirected_helper(self):
        code = (
            "import subprocess, sys\n"
            "process = subprocess.Popen([sys.executable, '-c', "
            "'import sys; sys.exit(0 if sys.stdin.isatty() and sys.stdout.isatty() and sys.stderr.isatty() else 1)'], "
            "creationflags=subprocess.CREATE_NEW_CONSOLE)\n"
            "sys.exit(process.wait(timeout=10))\n"
        )
        result = subprocess.run([sys.executable, "-c", code], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))

    def test_terminal_connect_rejects_nonterminal_invocation(self):
        with patch("sys.stdin.isatty", return_value=False):
            with self.assertRaisesRegex(ValueError, "not in Minecraft"):
                connect_terminal(self.game)

    def test_setup_keeps_virtual_environment_interpreter_path(self):
        interpreter = self.root / "venv" / "bin" / "python"
        interpreter.parent.mkdir(parents=True)
        try:
            interpreter.symlink_to(sys.executable)
        except (OSError, NotImplementedError) as error:
            self.skipTest("Symlinks unavailable: " + str(error))
        with patch("sys.executable", str(interpreter)):
            path = configure(self.game, "rosie-test", "student", str(self.remote))
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["python"], str(interpreter))

    def test_setup_requires_explicit_remote_runs_directory(self):
        with self.assertRaisesRegex(ValueError, "remote runs directory"):
            configure(self.game, "rosie-test", "student", None)
        with contextlib.redirect_stdout(io.StringIO()) as errors:
            self.assertEqual(main(["setup", "--minecraft-directory", str(self.game),
                                   "--host", "rosie-test", "--user", "student"]), 1)
        self.assertIn("--runs-directory", errors.getvalue())

    def test_ntfs_timestamp_precision_reuses_cache(self):
        timestamp = 1700000000123456789
        os.utime(self.run / "latest.pt", ns=(timestamp, timestamp))
        manifest = self.rosie.manifest("rosie-123")
        original_utime = os.utime

        def ntfs_utime(path, *, ns):
            original_utime(path, ns=tuple(value // 100 * 100 for value in ns))

        with patch("simulator.training.rosie.os.utime", side_effect=ntfs_utime):
            checkpoint = self.rosie.checkpoint("rosie-123", manifest)
        with patch.object(self.rosie, "ssh_command", side_effect=AssertionError("cached transfer")):
            self.assertEqual(self.rosie.checkpoint("rosie-123", manifest), checkpoint)

    def test_encoded_remote_command_executes_with_paths_containing_spaces(self):
        command = Rosie(self.game).ssh_command("runs")
        remote = shlex.split(command[-1])
        result = subprocess.run([sys.executable, *remote[1:]], capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout)[0]["name"], "rosie-123")

    def test_cli_sync_and_offline_replay(self):
        output = io.StringIO()
        with patch.object(Rosie, "ssh_command", side_effect=self.local_command), \
            patch.object(Rosie, "index_run"), contextlib.redirect_stdout(output):
            result = main(["sync", "--minecraft-directory", str(self.game), "--run", "rosie-123", "--scope", "all", "--json"])
        self.assertEqual(result, 0)
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(events[-1]["replays"], 1)
        self.assertEqual(events[0]["phase"], "manifest")
        self.assertEqual(events[-2]["phase"], "indexing")
        output = io.StringIO()
        with patch.object(Rosie, "ssh_command", side_effect=AssertionError("offline SSH")), contextlib.redirect_stdout(output):
            result = main(["replay", "--minecraft-directory", str(self.game), "--offline", "--json"])
        self.assertEqual(result, 0)
        self.assertTrue(Path(json.loads(output.getvalue())["path"]).is_file())

    def test_sync_scopes_progress_cache_and_bounded_parallel_downloads(self):
        import threading
        (self.run / "replays/older.jsonl").write_bytes(b"older replay")
        os.utime(self.run / "replays/older.jsonl", ns=(1, 1))
        (self.run / "snapshots").mkdir()
        (self.run / "snapshots/early.pt").write_bytes(b"snapshot")
        manifest = self.rosie.manifest("rosie-123")
        events = []
        with patch.object(self.rosie, "index_run"):
            self.assertEqual(self.rosie.sync("rosie-123", manifest, "policy", progress=lambda **event: events.append(event)), 0)
            self.assertFalse((self.game / "sim-replays").exists())
            self.assertTrue((self.rosie.cache / "rosie-123/snapshots/early.pt").is_file())
            self.assertEqual(events[-1]["completed"], events[-1]["total"])
            self.assertEqual(events[-1]["bytes_done"], events[-1]["bytes_total"])
            self.assertEqual(self.rosie.sync("rosie-123", manifest, "latest"), 1)
            self.assertTrue((self.game / "sim-replays/rosie-123--sample.jsonl").is_file())
            self.assertFalse((self.game / "sim-replays/rosie-123--older.jsonl").exists())
            self.assertEqual(self.rosie.sync("rosie-123", manifest, "all"), 2)
            events.clear()
            with patch.object(self.rosie, "ssh_command", side_effect=AssertionError("unchanged artifact downloaded again")):
                self.rosie.sync("rosie-123", manifest, "all", progress=lambda **event: events.append(event))
            self.assertEqual(events[-1]["cached"], events[-1]["total"])
        barrier = threading.Barrier(2)
        running = 0
        maximum = 0
        lock = threading.Lock()

        def fetch(*arguments, **keywords):
            nonlocal running, maximum
            with lock:
                running += 1
                maximum = max(maximum, running)
            barrier.wait(timeout=5)
            with lock:
                running -= 1

        two = {"files": {"latest.pt": manifest["files"]["latest.pt"], "config.json": manifest["files"]["config.json"]}, "replays": []}
        with patch.object(self.rosie, "index_run"), patch.object(self.rosie, "fetch", side_effect=fetch):
            self.rosie.sync("rosie-123", two, workers=2)
        self.assertEqual(maximum, 2)
        for workers in (0, 5, True):
            with self.assertRaises(ValueError):
                self.rosie.sync("rosie-123", manifest, workers=workers)

    def test_cli_emits_machine_readable_errors(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = main(["replay", "--minecraft-directory", str(self.root / "missing"), "--json"])
        self.assertEqual(result, 1)
        self.assertEqual(json.loads(output.getvalue())["event"], "error")

    def test_replays_only_run_and_empty_run_selection(self):
        (self.run / "latest.pt").unlink()
        self.assertEqual(self.rosie.select("latest"), "rosie-123")
        with self.assertRaisesRegex(ValueError, "No saved"):
            self.rosie.select("latest", checkpoint=True)


if __name__ == "__main__":
    unittest.main()