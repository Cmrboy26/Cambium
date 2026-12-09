"""Validate authored arena JSONs with the real repo compiler (torch-free build).

The training compiler imports torch-dependent sibling modules at import time.
This helper stubs the three it needs so the arena authoring checks can run
without a torch install, then invokes compiler._Authoring.arena on each file.

Usage:
    python smoke_compiler.py ARENA.json [ARENA.json ...]

Exit code 0 = every arena accepted, 1 = at least one rejected.
"""
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def stub(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module


class _Timer:  # minimal CollectionTimer stand-in
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __call__(self, *args, **kwargs):
        return self


stub("simulator.training.timing", CollectionTimer=_Timer)
stub("simulator.training.models", validate_model_descriptor=lambda *a, **k: None)
stub("simulator.training.policies", fixed_indices=lambda *a, **k: None)

from simulator.training import compiler  # noqa: E402


def main(argv):
    if len(argv) < 2:
        print("usage: python smoke_compiler.py arena.json [arena.json ...]")
        return 2
    failures = 0
    for text in argv[1:]:
        path = Path(text).resolve()
        try:
            arena = compiler._Authoring(path.parent).arena(path.name, path.parent)
        except Exception as exc:  # noqa: BLE001 - surface any compiler rejection
            failures += 1
            print(f"REJECTED {path.name}: {exc}")
            continue
        print(f"ACCEPTED {path.name}: name={arena['name']!r} fills={len(arena['blocks'])} "
              f"bounds min={arena['bounds']['min']} size={arena['bounds']['size']}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
