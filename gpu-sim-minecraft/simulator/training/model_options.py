"""Discover and resolve trusted model/trainer dataclass options.

``discover_options(Options)`` returns a JSON-safe schema. An object schema has
``type: "object"`` and a ``fields`` mapping keyed by field name. Each field
schema has ``type``, ``required``, ``label`` and ``help``; fields with a
default also have ``default``. Labels default to a humanized field name and
help defaults to an empty string. Nested object fields use the same schema.
Other types are ``bool``, ``int``, ``float``, ``str``, ``literal`` (with
``choices``), ``optional`` (with ``value``), ``list`` (with ``items``) and
``dict`` (with ``values``). String-keyed dictionaries are the only maps.

Dataclass field metadata supports only string ``label``/``help`` and inclusive
numeric ``min``/``max`` bounds. Bounds apply to int, float, their optional
forms, or numeric Literal choices; optional None bypasses bounds. Unknown
metadata, unsupported annotations, recursive records, InitVar and non-init
fields are rejected. Default factories are called during discovery to expose
their values and when an omitted field is resolved.

``resolve_options(Options, overrides)`` returns ``(instance, resolved_dict)``.
Overrides must be a plain JSON object; missing fields use their dataclass
defaults or factories, while missing required fields fail. A supplied nested
object replaces that field's default object; its omitted fields use defaults
declared on the nested class. No input containers are retained or modified.
Integers are accepted for float fields and normalized to floats; booleans are
never numbers. Other primitive types and Literal choices require exact types.
Returned dictionaries contain all fields in declaration order, with map keys
sorted. The instance and returned dictionary do not share mutable containers.

An optional ``validate_options(self)`` method may raise ValueError for
cross-field constraints and must return None without modifying the record.
It is called for every constructed nested and top-level record. Constructor
and hook results are checked, including after ``__post_init__``. Constructors
and ``__post_init__`` must not change fields, so resolving saved JSON does not
repeatedly transform the configuration; they may still reject invalid values.

These APIs do not import plugins or interpret code from overrides. Options
classes, their annotation expressions, constructors, default factories and
validation hooks must already be trusted Python code; this is not a sandbox.
Both functions raise ValueError for invalid declarations and option values.
"""

from dataclasses import MISSING, InitVar, dataclass, fields, is_dataclass
import json
import math
import types
import typing


@dataclass(frozen=True)
class _Field:
    definition: typing.Any
    spec: typing.Any
    label: str
    help: str
    minimum: typing.Any = None
    maximum: typing.Any = None


@dataclass(frozen=True)
class _Type:
    kind: str
    child: typing.Any = None
    record: typing.Any = None
    fields: tuple = ()
    choices: tuple = ()


def _fail(path, message):
    raise ValueError(f"{path}: {message}")


def _finite_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _spec(annotation, path, ancestors):
    if annotation in (bool, int, float, str):
        return _Type(annotation.__name__)

    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Literal:
        if not args or any(value is not None and
                           (type(value) not in (bool, int, float, str) or
                            (type(value) is float and not math.isfinite(value)))
                           for value in args):
            _fail(path, "Literal choices must be finite JSON primitives")
        return _Type("literal", choices=args)
    if origin in (typing.Union, types.UnionType):
        non_null = [arg for arg in args if arg is not type(None)]
        if len(non_null) != 1 or len(args) != 2:
            _fail(path, "only Optional[T] unions are supported")
        return _Type("optional", child=_spec(non_null[0], path, ancestors))
    if origin is list and len(args) == 1:
        return _Type("list", child=_spec(args[0], path, ancestors))
    if origin is dict and len(args) == 2 and args[0] is str:
        return _Type("dict", child=_spec(args[1], path, ancestors))
    if isinstance(annotation, type) and is_dataclass(annotation):
        if annotation in ancestors:
            _fail(path, "recursive dataclass options are not supported")
        try:
            hints = typing.get_type_hints(annotation, include_extras=True)
        except Exception as error:
            raise ValueError(f"{path}: cannot resolve type annotations: {error}") from error
        for name, hint in hints.items():
            if isinstance(hint, InitVar):
                _fail(f"{path}.{name}", "InitVar is not supported")
        result = []
        for definition in fields(annotation):
            field_path = f"{path}.{definition.name}"
            if not definition.init or definition.name == "validate_options":
                _fail(field_path, "fields must be init fields and cannot be named validate_options")
            if definition.name not in hints:
                _fail(field_path, "missing type annotation")
            metadata = definition.metadata
            unknown = set(metadata) - {"label", "help", "min", "max"}
            if unknown:
                _fail(field_path, f"unsupported metadata keys: {sorted(map(str, unknown))}")
            label = metadata.get("label", definition.name.replace("_", " ").capitalize())
            help_text = metadata.get("help", "")
            if type(label) is not str or type(help_text) is not str:
                _fail(field_path, "label and help must be strings")
            minimum, maximum = metadata.get("min"), metadata.get("max")
            for key, bound in (("min", minimum), ("max", maximum)):
                if key in metadata and not _finite_number(bound):
                    _fail(field_path, f"{key} must be a finite number")
            if minimum is not None and maximum is not None and minimum > maximum:
                _fail(field_path, "min must not exceed max")
            child = _spec(hints[definition.name], field_path, ancestors + (annotation,))
            numeric = child.child if child.kind == "optional" else child
            if (minimum is not None or maximum is not None) and not (
                    numeric.kind in ("int", "float") or
                    (numeric.kind == "literal" and
                     all(_finite_number(choice) for choice in numeric.choices))):
                _fail(field_path, "min and max require a numeric field")
            result.append(_Field(definition, child, label, help_text, minimum, maximum))
        return _Type("object", record=annotation, fields=tuple(result))
    _fail(path, f"unsupported annotation {annotation!r}")


def _options_spec(options_type):
    if not isinstance(options_type, type) or not is_dataclass(options_type):
        _fail("options", "options_type must be a dataclass type")
    return _spec(options_type, "options", ())


def _default(field, path):
    definition = field.definition
    if definition.default is not MISSING:
        return definition.default
    try:
        return definition.default_factory()
    except Exception as error:
        raise ValueError(f"{path}: default factory failed: {error}") from error


def _has_default(field):
    return field.definition.default is not MISSING or field.definition.default_factory is not MISSING


def _bound(field, value, path):
    if value is not None:
        if field.minimum is not None and value < field.minimum:
            _fail(path, f"must be at least {field.minimum}")
        if field.maximum is not None and value > field.maximum:
            _fail(path, f"must be at most {field.maximum}")


def _convert(spec, value, path, from_default=False):
    kind = spec.kind
    if kind == "optional":
        return None if value is None else _convert(spec.child, value, path, from_default)
    if kind == "object":
        if from_default and type(value) is spec.record:
            value = {field.definition.name: getattr(value, field.definition.name) for field in spec.fields}
        elif type(value) is not dict or from_default:
            _fail(path, f"must be {'a ' + spec.record.__name__ + ' instance' if from_default else 'an object'}")
        if any(type(key) is not str for key in value):
            _fail(path, "object keys must be strings")
        allowed = {field.definition.name for field in spec.fields}
        unknown = set(value) - allowed
        if unknown:
            _fail(path, f"unknown fields: {sorted(unknown)}")
        kwargs = {}
        for field in spec.fields:
            name = field.definition.name
            field_path = f"{path}.{name}"
            if name in value:
                item, is_default = value[name], from_default
            elif _has_default(field):
                item, is_default = _default(field, field_path), True
            else:
                _fail(field_path, "required field is missing")
            kwargs[name] = _convert(field.spec, item, field_path, is_default)
            _bound(field, kwargs[name], field_path)
        expected = {
            field.definition.name: _encode(field.spec, kwargs[field.definition.name],
                                           f"{path}.{field.definition.name}", False)
            for field in spec.fields
        }
        try:
            instance = spec.record(**kwargs)
        except Exception as error:
            raise ValueError(f"{path}: could not construct {spec.record.__name__}: {error}") from error
        actual = _encode(spec, instance, path, False)
        if json.dumps(expected, sort_keys=True, allow_nan=False) != json.dumps(actual, sort_keys=True, allow_nan=False):
            _fail(path, "constructor and __post_init__ must not modify options")
        return instance
    if kind == "list":
        if type(value) is not list:
            _fail(path, "must be a list")
        return [_convert(spec.child, item, f"{path}[{index}]", from_default)
                for index, item in enumerate(value)]
    if kind == "dict":
        if type(value) is not dict or any(type(key) is not str for key in value):
            _fail(path, "must be an object with string keys")
        return {key: _convert(spec.child, value[key], f"{path}[{key!r}]", from_default)
                for key in sorted(value)}
    if kind == "literal":
        if not any(type(value) is type(choice) and value == choice for choice in spec.choices):
            _fail(path, f"must be one of {list(spec.choices)!r} with the matching type")
        return value
    expected = {"bool": bool, "int": int, "float": float, "str": str}[kind]
    if kind == "float":
        if not _finite_number(value):
            _fail(path, "must be a finite number")
        try:
            value = float(value)
        except OverflowError as error:
            raise ValueError(f"{path}: must be a finite float") from error
        if not math.isfinite(value):
            _fail(path, "must be a finite float")
    elif type(value) is not expected:
        _fail(path, f"must be {kind}")
    return value


def _encode(spec, value, path, run_hooks):
    kind = spec.kind
    if kind == "optional":
        return None if value is None else _encode(spec.child, value, path, run_hooks)
    if kind == "object":
        if type(value) is not spec.record:
            _fail(path, f"must be a {spec.record.__name__} instance")
        result = {}
        for field in spec.fields:
            name = field.definition.name
            field_path = f"{path}.{name}"
            try:
                item = getattr(value, name)
            except AttributeError as error:
                raise ValueError(f"{field_path}: constructed field is missing") from error
            encoded = _encode(field.spec, item, field_path, run_hooks)
            _bound(field, encoded, field_path)
            result[name] = encoded
        hook = getattr(value, "validate_options", None)
        if run_hooks and hook is not None:
            if not callable(hook):
                _fail(path, "validate_options must be a method")
            try:
                returned = hook()
            except Exception as error:
                raise ValueError(f"{path}: validate_options failed: {error}") from error
            if returned is not None:
                _fail(path, "validate_options must return None")
            after = _encode(spec, value, path, False)
            if json.dumps(result, sort_keys=True, allow_nan=False) != json.dumps(after, sort_keys=True, allow_nan=False):
                _fail(path, "validate_options must not modify options")
        return result
    if kind == "list":
        if type(value) is not list:
            _fail(path, "must be a list")
        return [_encode(spec.child, item, f"{path}[{index}]", run_hooks)
                for index, item in enumerate(value)]
    if kind == "dict":
        if type(value) is not dict or any(type(key) is not str for key in value):
            _fail(path, "must be an object with string keys")
        return {key: _encode(spec.child, value[key], f"{path}[{key!r}]", run_hooks)
                for key in sorted(value)}
    if kind == "float" and type(value) is not float:
        _fail(path, "constructed value must be float")
    return _convert(spec, value, path)


def _schema(spec, path):
    result = {"type": spec.kind}
    if spec.kind == "object":
        result["fields"] = {}
        for field in spec.fields:
            name = field.definition.name
            field_path = f"{path}.{name}"
            entry = _schema(field.spec, field_path)
            entry.update(required=not _has_default(field), label=field.label, help=field.help)
            if field.minimum is not None:
                entry["min"] = field.minimum
            if field.maximum is not None:
                entry["max"] = field.maximum
            if _has_default(field):
                default = _convert(field.spec, _default(field, field_path), field_path, True)
                _bound(field, default, field_path)
                entry["default"] = _encode(field.spec, default, field_path, True)
            result["fields"][name] = entry
    elif spec.kind in ("optional", "list", "dict"):
        key = {"optional": "value", "list": "items", "dict": "values"}[spec.kind]
        result[key] = _schema(spec.child, path)
    elif spec.kind == "literal":
        result["choices"] = list(spec.choices)
    return result


def discover_options(options_type):
    """Return a JSON-safe schema for a trusted dataclass options type."""
    schema = _schema(_options_spec(options_type), "options")
    try:
        json.dumps(schema, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"options: schema must be JSON-safe: {error}") from error
    return schema


def resolve_options(options_type, overrides):
    """Return a validated options instance and independent resolved JSON dict."""
    spec = _options_spec(options_type)
    instance = _convert(spec, overrides, "options")
    resolved = _encode(spec, instance, "options", True)
    try:
        json.dumps(resolved, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"options: resolved values must be JSON-safe: {error}") from error
    return instance, resolved
