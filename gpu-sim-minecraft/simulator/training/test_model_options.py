"""Focused tests for the model/trainer dataclass options contract."""

from copy import deepcopy
from dataclasses import InitVar, dataclass, field
import json
import math
import sys
import unittest
from typing import Annotated, Literal, Optional, Union

from simulator.training.model_options import discover_options, resolve_options


@dataclass
class NetworkOptions:
    width: int = field(default=32, metadata={"label": "Hidden width", "help": "Layer size", "min": 1, "max": 512})
    channels: list[int] = field(default_factory=lambda: [8, 16])
    activation: Literal["relu", "tanh"] = "relu"

    def validate_options(self):
        if sum(self.channels) > self.width:
            raise ValueError("channels exceed width")


@dataclass
class TrainingOptions:
    run_name: str
    network: NetworkOptions = field(default_factory=NetworkOptions)
    learning_rate: float = field(default=0.1, metadata={"min": 0.0, "max": 1.0})
    enabled: bool = True
    note: Optional[str] = None
    workers: list[NetworkOptions] = field(default_factory=list)
    weights: dict[str, list[float]] = field(default_factory=dict)
    mode: Literal[0, False, "auto", None] = "auto"

    def validate_options(self):
        if self.enabled and not self.run_name:
            raise ValueError("enabled runs require a name")


@dataclass
class RecursiveOptions:
    child: Optional["RecursiveOptions"] = None


@dataclass
class RequiredNested:
    width: int
    names: list[str] = field(default_factory=list)


@dataclass
class UsesRequiredNested:
    nested: RequiredNested


class ModelOptionsChecks(unittest.TestCase):
    def test_schema_describes_supported_fields_and_roundtrips(self):
        schema = discover_options(TrainingOptions)
        self.assertEqual(schema, json.loads(json.dumps(schema, allow_nan=False)))
        self.assertEqual(schema["type"], "object")
        entries = schema["fields"]
        self.assertEqual(entries["run_name"], {
            "type": "str", "required": True, "label": "Run name", "help": ""})
        network = entries["network"]
        self.assertEqual(network["default"], {"width": 32, "channels": [8, 16], "activation": "relu"})
        self.assertEqual(network["fields"]["width"], {
            "type": "int", "required": False, "default": 32,
            "label": "Hidden width", "help": "Layer size", "min": 1, "max": 512})
        self.assertEqual(network["fields"]["activation"]["choices"], ["relu", "tanh"])
        self.assertEqual(entries["learning_rate"]["min"], 0.0)
        self.assertEqual(entries["learning_rate"]["max"], 1.0)
        self.assertEqual(entries["note"]["type"], "optional")
        self.assertEqual(entries["note"]["value"]["type"], "str")
        self.assertEqual(entries["workers"]["items"]["type"], "object")
        self.assertEqual(entries["weights"]["values"]["items"]["type"], "float")
        self.assertEqual(entries["mode"]["choices"], [0, False, "auto", None])

    def test_resolves_nested_data_defaults_and_json_roundtrip(self):
        overrides = {
            "run_name": "run",
            "network": {"width": 64, "channels": [8, 32], "activation": "tanh"},
            "learning_rate": 1,
            "workers": [{"width": 12, "channels": [4, 8]}],
            "weights": {"z": [1, 0.5], "a": []},
            "mode": False,
        }
        original = deepcopy(overrides)
        options, resolved = resolve_options(TrainingOptions, overrides)
        self.assertEqual(overrides, original)
        self.assertIsInstance(options.network, NetworkOptions)
        self.assertIsInstance(options.workers[0], NetworkOptions)
        self.assertIs(type(options.learning_rate), float)
        self.assertIs(type(options.weights["z"][0]), float)
        self.assertEqual(resolved["learning_rate"], 1.0)
        self.assertEqual(list(resolved["weights"]), ["a", "z"])
        self.assertIs(resolved["mode"], False)
        restored, restored_json = resolve_options(
            TrainingOptions, json.loads(json.dumps(resolved, allow_nan=False)))
        self.assertEqual(restored, options)
        self.assertEqual(restored_json, resolved)
        overrides["network"]["channels"].append(100)
        options.network.channels.append(1)
        resolved["weights"]["z"].append(4)
        self.assertEqual(resolved["network"]["channels"], [8, 32])
        self.assertEqual(options.weights["z"], [1.0, 0.5])
        self.assertEqual(original["network"]["channels"], [8, 32])

    def test_required_nested_fields_and_default_replacement(self):
        @dataclass
        class Options:
            network: NetworkOptions = field(
                default_factory=lambda: NetworkOptions(width=64, channels=[1]))

        _, untouched = resolve_options(Options, {})
        _, overridden = resolve_options(Options, {"network": {"channels": [4]}})
        self.assertEqual(untouched["network"]["width"], 64)
        self.assertEqual(overridden["network"]["width"], 32)
        self.assertEqual(overridden["network"]["channels"], [4])
        with self.assertRaisesRegex(ValueError, "options.run_name.*required"):
            resolve_options(TrainingOptions, {})
        nested_schema = discover_options(UsesRequiredNested)["fields"]["nested"]
        self.assertTrue(nested_schema["required"])
        self.assertTrue(nested_schema["fields"]["width"]["required"])
        with self.assertRaisesRegex(ValueError, "options.nested.width.*required"):
            resolve_options(UsesRequiredNested, {"nested": {}})
        _, nested = resolve_options(UsesRequiredNested, {"nested": {"width": 10}})
        self.assertEqual(nested, {"nested": {"width": 10, "names": []}})

    def test_optional_lists_and_map_values(self):
        @dataclass
        class Options:
            values: Optional[list[dict[str, Optional[int]]]] = None

        _, result = resolve_options(Options, {"values": [{"a": 2, "b": None}]})
        self.assertEqual(result, {"values": [{"a": 2, "b": None}]})
        _, result = resolve_options(Options, {})
        self.assertEqual(result, {"values": None})
        with self.assertRaisesRegex(ValueError, r"values\[0\]\['a'\].*int"):
            resolve_options(Options, {"values": [{"a": True}]})

    def test_strict_input_types_and_unknown_keys(self):
        invalid = [
            (None, "object"),
            ([], "object"),
            ({1: "x"}, "keys"),
            ({"run_name": "x", "extra": 1}, "unknown"),
            ({"run_name": "x", "network": {"extra": 1}}, "unknown"),
            ({"run_name": "x", "network": {"width": True}}, "int"),
            ({"run_name": "x", "network": {"width": 32.0}}, "int"),
            ({"run_name": "x", "enabled": 1}, "bool"),
            ({"run_name": 5}, "str"),
            ({"run_name": "x", "workers": ()}, "list"),
            ({"run_name": "x", "workers": [NetworkOptions()]}, "object"),
            ({"run_name": "x", "weights": {1: [1]}}, "string keys"),
            ({"run_name": "x", "weights": {"a": [True]}}, "number"),
            ({"run_name": "x", "note": 1}, "str"),
        ]
        for value, error in invalid:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, error):
                resolve_options(TrainingOptions, value)

    def test_literals_use_exact_types(self):
        for choice in (0, False, "auto", None):
            with self.subTest(choice=choice):
                _, result = resolve_options(TrainingOptions, {"run_name": "x", "mode": choice})
                self.assertIs(type(result["mode"]), type(choice))
        for bad in (True, 0.0, "0"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "mode.*matching type"):
                resolve_options(TrainingOptions, {"run_name": "x", "mode": bad})
        with self.assertRaisesRegex(ValueError, "activation.*matching type"):
            resolve_options(TrainingOptions, {"run_name": "x", "network": {"activation": "gelu"}})

    def test_bounds_and_nonfinite_numbers(self):
        for width in (0, 513):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "network.width"):
                resolve_options(TrainingOptions, {"run_name": "x", "network": {"width": width}})
        for value in (float("nan"), float("inf"), float("-inf"), True, 10 ** 400):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "learning_rate"):
                resolve_options(TrainingOptions, {"run_name": "x", "learning_rate": value})
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "weights"):
                resolve_options(TrainingOptions, {"run_name": "x", "weights": {"a": [value]}})
        _, result = resolve_options(TrainingOptions, {
            "run_name": "x", "network": {"width": 1, "channels": [1]}, "learning_rate": 0})
        self.assertEqual(result["network"]["width"], 1)
        self.assertEqual(result["learning_rate"], 0.0)

    def test_optional_and_literal_numeric_bounds(self):
        @dataclass
        class Options:
            count: Optional[int] = field(default=None, metadata={"min": 1, "max": 3})
            selected: Literal[1, 2, 3] = field(default=2, metadata={"min": 2})

        _, result = resolve_options(Options, {})
        self.assertIsNone(result["count"])
        with self.assertRaisesRegex(ValueError, "count.*least"):
            resolve_options(Options, {"count": 0})
        with self.assertRaisesRegex(ValueError, "selected.*least"):
            resolve_options(Options, {"selected": 1})

    def test_cross_field_validation_at_all_levels(self):
        with self.assertRaisesRegex(ValueError, "enabled runs require a name"):
            resolve_options(TrainingOptions, {"run_name": ""})
        with self.assertRaisesRegex(ValueError, r"workers\[0\].*channels exceed width"):
            resolve_options(TrainingOptions, {"run_name": "x", "workers": [
                {"width": 5, "channels": [6]}]})
        _, result = resolve_options(TrainingOptions, {"run_name": "", "enabled": False})
        self.assertEqual(result["run_name"], "")

    def test_hook_mutation_and_bad_return_are_rejected(self):
        @dataclass
        class Mutating:
            values: list[int] = field(default_factory=list)

            def validate_options(self):
                self.values.append(1)

        @dataclass
        class Returning:
            def validate_options(self):
                return False

        source = {"values": [2]}
        with self.assertRaisesRegex(ValueError, "must not modify"):
            resolve_options(Mutating, source)
        self.assertEqual(source, {"values": [2]})
        with self.assertRaisesRegex(ValueError, "must return None"):
            resolve_options(Returning, {})

    def test_post_init_results_are_checked_and_do_not_mutate_input(self):
        @dataclass
        class Changing:
            values: list[int]

            def __post_init__(self):
                self.values.append(3)

        source = {"values": [1]}
        with self.assertRaisesRegex(ValueError, "must not modify"):
            resolve_options(Changing, source)
        self.assertEqual(source, {"values": [1]})

        @dataclass
        class Invalid:
            number: int = 1

            def __post_init__(self):
                self.number = True

        with self.assertRaisesRegex(ValueError, "number.*int"):
            resolve_options(Invalid, {})

        @dataclass(frozen=True)
        class Checked:
            count: int

            def __post_init__(self):
                if self.count < 0:
                    raise ValueError("negative count")

        self.assertEqual(resolve_options(Checked, {"count": 2})[1], {"count": 2})
        with self.assertRaisesRegex(ValueError, "negative count"):
            resolve_options(Checked, {"count": -1})

    def test_default_factories_are_independent_and_validated(self):
        _, first = resolve_options(TrainingOptions, {"run_name": "first"})
        options, second = resolve_options(TrainingOptions, {"run_name": "second"})
        options.network.channels.append(1)
        self.assertEqual(first["network"]["channels"], [8, 16])
        self.assertEqual(second["network"]["channels"], [8, 16])

        @dataclass
        class BadDefault:
            count: int = field(default_factory=lambda: True)

        for operation in (lambda: discover_options(BadDefault), lambda: resolve_options(BadDefault, {})):
            with self.assertRaisesRegex(ValueError, "count.*int"):
                operation()

    def test_unsupported_annotations_and_records(self):
        annotations = (bytes, tuple[int, ...], list, dict[int, str], Union[int, str],
                       Annotated[int, "note"], object, Literal[float("inf")])
        for annotation in annotations:
            @dataclass
            class Bad:
                value: annotation

            with self.subTest(annotation=annotation), self.assertRaisesRegex(ValueError, "unsupported|Literal|Optional"):
                discover_options(Bad)
            with self.subTest(annotation=annotation), self.assertRaises(ValueError):
                resolve_options(Bad, {"value": 1})
        with self.assertRaisesRegex(ValueError, "dataclass type"):
            discover_options(NetworkOptions())
        with self.assertRaisesRegex(ValueError, "dataclass type"):
            resolve_options(dict, {})

        @dataclass
        class Recursive:
            child: Optional["Recursive"] = None

        # Local forward references have no module binding.
        with self.assertRaisesRegex(ValueError, "resolve type annotations"):
            discover_options(Recursive)
        with self.assertRaisesRegex(ValueError, "recursive dataclass"):
            discover_options(RecursiveOptions)

        @dataclass
        class NotInit:
            value: int = field(default=1, init=False)

        @dataclass
        class HasInitVar:
            value: InitVar[int]

        for options_type in (NotInit, HasInitVar):
            with self.subTest(options_type=options_type), self.assertRaises(ValueError):
                discover_options(options_type)

    def test_metadata_is_validated(self):
        cases = [
            (int, {"unknown": 1}),
            (int, {"label": 3}),
            (int, {"help": None}),
            (int, {"min": True}),
            (int, {"min": math.inf}),
            (float, {"max": math.nan}),
            (int, {"min": 2, "max": 1}),
            (str, {"min": 0}),
            (Literal["a", "b"], {"max": 3}),
        ]
        for annotation, metadata in cases:
            @dataclass
            class Bad:
                value: annotation = field(metadata=metadata)

            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                discover_options(Bad)

    def test_serialized_strings_remain_data(self):
        payload = "__import__('math').sqrt(81)"
        _, result = resolve_options(TrainingOptions, {"run_name": payload})
        self.assertEqual(result["run_name"], payload)

    def test_schema_rejects_numbers_the_json_encoder_cannot_serialize(self):
        limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
        if not limit:
            self.skipTest("interpreter has no integer string conversion limit")

        @dataclass
        class Options:
            number: int = field(metadata={"min": 10 ** limit})

        with self.assertRaisesRegex(ValueError, "schema must be JSON-safe"):
            discover_options(Options)


if __name__ == "__main__":
    unittest.main()
