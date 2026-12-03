from copy import deepcopy
import unittest

from simulator.training import example_actor_critic
from simulator.training._test_plans import example_plan
from simulator.training.algorithm import resolve_algorithm, validate_algorithm_descriptor
from simulator.training.plans import plan_hash, resolve_plan
from simulator.training.submit_form import resolve_model_configuration


def example_algorithm(**options):
    return {"format": "minecraft_sim_algorithm", "version": 1, "name": "one_step_actor_critic",
            "algorithm_version": 1, "options": options}


class AlgorithmConfigurationChecks(unittest.TestCase):
    def test_authored_and_resolved_plans_preserve_explicit_identity_only(self):
        authored = example_plan()
        legacy = resolve_plan(authored)
        self.assertNotIn("algorithm", legacy)
        self.assertEqual(plan_hash(legacy), plan_hash(resolve_plan(legacy)))
        self.assertIsNone(resolve_model_configuration(legacy)["trainer"])
        authored["algorithm"] = example_algorithm(lr=0.001, gamma=0.7)
        compiled = resolve_plan(authored)
        self.assertEqual(compiled["algorithm"], authored["algorithm"])
        self.assertEqual(resolve_plan(compiled)["algorithm"], authored["algorithm"])
        self.assertNotEqual(plan_hash(legacy), plan_hash(compiled))
        unknown = deepcopy(authored)
        unknown["algorithm"]["name"] = "untrusted_algorithm_not_loaded"
        resolved = resolve_plan(unknown)
        with self.assertRaisesRegex(ValueError, "Not registered"):
            resolve_algorithm(resolved)

    def test_invalid_descriptors_rejected_without_imports(self):
        descriptor = example_algorithm()
        for change in ({"format": "other"}, {"version": True}, {"name": "_private"},
                       {"algorithm_version": 0}, {"options": {"lr": float("nan")}},
                       {"options": {1: "not JSON"}}, {"extra": "field"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_algorithm_descriptor({**descriptor, **change})

    def test_snapshot_resolves_schema_and_cli_precedence(self):
        authored = example_plan()
        authored["algorithm"] = example_algorithm(lr=0.001, gamma=0.7)
        plan = resolve_plan(authored)
        original = deepcopy(plan)
        snapshot = resolve_model_configuration(plan, trainer_options={"gamma": 0.9})
        algorithm = snapshot["trainer"]
        self.assertEqual(algorithm["name"], "one_step_actor_critic")
        self.assertEqual(algorithm["algorithm_version"], 1)
        self.assertEqual(algorithm["options"]["lr"], 0.001)
        self.assertEqual(algorithm["options"]["gamma"], 0.9)
        self.assertEqual(plan, original)
        replacement = resolve_model_configuration(plan, trainer_name="ppo", trainer_options={"gamma": 0.8})
        self.assertEqual(replacement["trainer"]["name"], "ppo")
        self.assertEqual(replacement["trainer"]["options"]["gamma"], 0.8)
        self.assertEqual(replacement["trainer"]["options"]["lr"], plan["learner"]["lr"])
        replacement_identity = {"name": "ppo", "version": 1, "options": replacement["trainer"]["options"]}
        self.assertEqual(resolve_algorithm(plan, saved_identity=replacement_identity)[0], replacement["trainer"])
        saved = {"name": algorithm["name"], "version": 1, "options": algorithm["options"]}
        self.assertEqual(resolve_algorithm(plan, saved_identity=saved)[0], algorithm)
        with self.assertRaisesRegex(ValueError, "trainer identity or options differ"):
            resolve_algorithm(plan, saved_identity=saved, options={"gamma": 0.5})
        with self.assertRaisesRegex(ValueError, "trainer identity or options differ"):
            resolve_algorithm(plan, saved_identity=saved, name="ppo")
        with self.assertRaises(ValueError):
            resolve_model_configuration(plan, trainer_options={"not_a_real_option": 1})
