"""Capture the real argparse contract of a winding-field-cli checkout.

The module is executed in a subprocess by :mod:`studio_contracts.freeze` with the
CLI ``src`` directory on ``PYTHONPATH``.  It imports the real entry points and
intercepts ``ArgumentParser.parse_args`` so no command body ever runs.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import sys
import traceback


class Captured(Exception):
    def __init__(self, parser: argparse.ArgumentParser) -> None:
        self.parser = parser


class Harness:
    def __init__(self) -> None:
        self.captures: dict[str, object] = {}
        self.errors: dict[str, str] = {}
        self.modules: dict[str, str] = {}

    def capture(self, name: str, call) -> None:
        original = argparse.ArgumentParser.parse_args

        def intercepted(parser, args=None, namespace=None):  # noqa: ANN001
            raise Captured(parser)

        argparse.ArgumentParser.parse_args = intercepted
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                call()
        except Captured as captured:
            self.captures[name] = parser_dict(captured.parser)
        except SystemExit:
            self.errors[name] = "parser exited before capture"
        except BaseException as error:  # pragma: no cover - surfaced in the artifact
            self.errors[name] = f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=3)}"
        finally:
            argparse.ArgumentParser.parse_args = original

    def module(self, name: str) -> None:
        try:
            module = importlib.import_module("winding_field." + name)
            self.modules[name] = getattr(module, "__file__", "")
        except BaseException as error:  # pragma: no cover
            self.errors["module:" + name] = f"{type(error).__name__}: {error}"


def _jsonable(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return {"python": type(value).__name__, "repr": repr(value)}


def _type_name(value) -> str | None:
    if value is None:
        return None
    return getattr(value, "__name__", repr(value))


def _action_dict(action: argparse.Action, group: int | None) -> dict:
    data = {
        "dest": action.dest,
        "option_strings": list(action.option_strings),
        "required": bool(action.required),
        "nargs": _jsonable(action.nargs),
        "default": _jsonable(action.default),
        "const": _jsonable(action.const),
        "choices": _jsonable(list(action.choices)) if action.choices is not None else None,
        "type": _type_name(action.type),
        "metavar": _jsonable(action.metavar),
        "help": action.help,
        "action": type(action).__name__.lstrip("_").removesuffix("Action").lower(),
        "mutually_exclusive_group": group,
        "deprecated": bool(getattr(action, "deprecated", False)),
    }
    return data


def parser_dict(parser: argparse.ArgumentParser) -> dict:
    groups = {}
    for index, group in enumerate(parser._mutually_exclusive_groups):
        for action in group._group_actions:
            groups[id(action)] = index
    subparsers = {}
    actions: list[dict] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                aliases = [alias for alias, target in action.choices.items() if target is child and alias != name]
                subparsers[name] = {
                    "aliases": aliases,
                    "parser": parser_dict(child),
                }
            continue
        if isinstance(action, argparse._HelpAction):
            continue
        actions.append(_action_dict(action, groups.get(id(action))))
    return {
        "prog": parser.prog,
        "description": parser.description,
        "allow_abbrev": parser.allow_abbrev,
        "positionals": [item for item in actions if not item["option_strings"]],
        "options": [item for item in actions if item["option_strings"]],
        "mutually_exclusive_groups": [
            [action.dest for action in group._group_actions] for group in parser._mutually_exclusive_groups
        ],
        "subcommands": subparsers,
    }


def main() -> int:
    harness = Harness()
    import winding_field
    from winding_field import cli, field_workflow, surface_workflow

    harness.modules["winding_field"] = winding_field.__file__
    harness.capture("root", lambda: cli.main([]))
    harness.capture("prepared", lambda: field_workflow.main([]))
    harness.capture("prepared.surface", lambda: surface_workflow.main(["mesh"]))
    for tool in (
        "field-advice",
        "field-converge",
        "constant-sheet",
        "sheet-atlas",
        "surface-export",
        "surface-atlas",
        "surface-probe",
        "surface-geometry-check",
        "ct-visuals",
        "patch-visuals",
        "run-watch",
        "scroll",
    ):
        harness.capture(tool, lambda tool=tool: cli.main([tool]))

    # name in the capture -> importable module (CLI 2.0 keeps flattening code in winding_field.flattening)
    for module_name, dotted, argv in (
        ("patch_continue", "flattening.patch_continue", []),
        ("tifxyz_build", "tifxyz_build", []),
    ):
        try:
            module = importlib.import_module("winding_field." + dotted)
            harness.modules[module_name] = getattr(module, "__file__", "")
            old = sys.argv
            sys.argv = ["winding_field." + dotted, *argv]
            try:
                if module_name == "patch_continue":
                    harness.capture(module_name, module.main)
                else:
                    harness.capture(module_name, lambda module=module, argv=argv: module.main(argv or None))
            finally:
                sys.argv = old
        except BaseException as error:  # pragma: no cover
            harness.errors[module_name] = f"{type(error).__name__}: {error}"

    payload = {
        "schema": "winding-field-studio/cli-introspection/v1",
        "python": sys.version,
        "executable": sys.executable,
        "version": getattr(winding_field, "__version__", None),
        "modules": harness.modules,
        "captures": harness.captures,
        "errors": harness.errors,
    }
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
