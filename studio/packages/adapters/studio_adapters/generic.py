"""Typed parameter validation and argv compilation from the frozen parser."""

from __future__ import annotations

import math
from pathlib import PurePath
from typing import Any

from studio_contracts.digests import digest

from .base import CompiledCommand, Issue, OperationAdapter, PreflightResult
from .stages import FILE_OUTPUT_OPERATIONS

ENV_ALLOWLIST = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "WINDING_CT_ROOTS", "CUDA_VISIBLE_DEVICES")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_one(name: str, spec: dict, value: Any, errors: list[Issue]) -> Any:
    kind = spec.get("value_kind")
    path = name
    if value is None:
        return None
    if spec.get("choices") is not None:
        if value not in spec["choices"]:
            errors.append(Issue("INVALID_CHOICE", f"{name} must be one of {spec['choices']}", path))
        return value
    if kind == "bool":
        if not isinstance(value, bool):
            errors.append(Issue("INVALID_TYPE", f"{name} must be boolean", path))
        return value
    if kind == "int":
        if not _is_int(value):
            errors.append(Issue("INVALID_TYPE", f"{name} must be an integer", path))
        return value
    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            errors.append(Issue("INVALID_TYPE", f"{name} must be a finite number", path))
        return value
    if kind == "roi_zyx_half_open":
        if (
            not isinstance(value, (list, tuple))
            or len(value) != 6
            or not all(_is_int(item) for item in value)
            or any(item < 0 for item in value)
            or any(value[index] >= value[index + 1] for index in (0, 2, 4))
        ):
            errors.append(Issue("INVALID_ROI", f"{name} must be six non-negative half-open bounds", path))
        return value
    if kind in {"float_list", "int_list", "list"}:
        if not isinstance(value, (list, tuple)):
            errors.append(Issue("INVALID_TYPE", f"{name} must be a list", path))
            return value
        nargs = spec.get("nargs")
        if (
            kind == "float_list"
            and spec.get("action") == "append"
            and isinstance(nargs, int)
            and nargs > 0
            and len(value) % nargs
        ):
            errors.append(Issue("INVALID_TYPE", f"{name} takes groups of {nargs} values", path))
        if kind in {"float_list", "int_list"}:
            if (nargs == "+" and not value) or (
                isinstance(nargs, int) and spec.get("action") != "append" and len(value) != nargs
            ):
                errors.append(Issue("INVALID_TYPE", f"{name} has the wrong number of values", path))
            if kind == "int_list":
                if not all(_is_int(item) for item in value):
                    errors.append(Issue("INVALID_TYPE", f"{name} must contain integers", path))
                return list(value)
        item_kind = "float" if kind == "float_list" else "str"
        for index, item in enumerate(value):
            if item_kind == "float" and (
                isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item)
            ):
                errors.append(Issue("INVALID_TYPE", f"{name}[{index}] must be a finite number", f"{path}[{index}]"))
            if item_kind == "str" and not isinstance(item, str):
                errors.append(Issue("INVALID_TYPE", f"{name}[{index}] must be a string", f"{path}[{index}]"))
        return list(value)
    if kind == "path":
        if not isinstance(value, str) or not value.strip():
            errors.append(Issue("INVALID_PATH", f"{name} must be a non-empty path string", path))
        elif "\x00" in value:
            errors.append(Issue("INVALID_PATH", f"{name} contains a NUL byte", path))
        return value
    if not isinstance(value, str):
        errors.append(Issue("INVALID_TYPE", f"{name} must be a string", path))
    return value


def _requires_host_engine(adapter: OperationAdapter, request: dict) -> bool:
    if adapter.operation_id not in {"wf.prepared_build", "wf.prepared_resume", "wf.prepared_verify"}:
        return False
    return request.get("engine") == "native" or any(
        key in request and request[key] is not None
        for key in (
            "native_iterations",
            "native_block_size",
            "native_coarse_factor",
            "native_workers",
            "native_spill_rows",
        )
    )


def validate_parameters(adapter: OperationAdapter, request: dict) -> PreflightResult:
    result = PreflightResult()
    if not isinstance(request, dict):
        result.errors.append(Issue("INVALID_BODY", "parameters must be an object"))
        return result
    if _requires_host_engine(adapter, request):
        result.errors.append(
            Issue("NATIVE_ENGINE_UNAVAILABLE", "The native prepared engine is currently host-only.", "engine")
        )
    parameters = adapter.contract["parameters"]
    for name in request:
        if name not in parameters:
            result.errors.append(Issue("UNKNOWN_PARAMETER", f"{name} is not part of {adapter.operation_id}", name))
    present: set[str] = set()
    for name, spec in parameters.items():
        if name not in request or request[name] is None:
            if name == "action" and adapter.contract["invocation"][:1] == ["prepared"]:
                continue
            if spec.get("required") and spec.get("default") is None:
                result.errors.append(Issue("MISSING_PARAMETER", f"{name} is required", name))
            continue
        present.add(name)
        _validate_one(name, spec, request[name], result.errors)
    for index, group in enumerate(adapter.contract.get("mutually_exclusive_groups") or []):
        chosen = [name for name in group if name in present]
        if len(chosen) > 1:
            result.errors.append(
                Issue(
                    "MUTUALLY_EXCLUSIVE",
                    f"choose at most one of {chosen}",
                    chosen[0],
                    {"group": index, "members": group},
                )
            )
    result.effective_defaults = {
        name: spec.get("default") for name, spec in parameters.items() if spec.get("default") is not None
    }
    return result


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".17g")
    return str(value)


def compile_parameters(adapter: OperationAdapter, frozen_request: dict, stable_namespace: str) -> CompiledCommand:
    if _requires_host_engine(adapter, frozen_request):
        raise ValueError("The native prepared engine is currently host-only")
    contract = adapter.contract
    parameters = contract["parameters"]
    effective: dict[str, Any] = {}
    for name, spec in parameters.items():
        if name in {"action", "command"}:
            continue
        if spec.get("default") is not None:
            effective[name] = spec["default"]
    for name, value in frozen_request.items():
        if name in parameters and name not in {"action", "command"} and value is not None:
            effective[name] = value
    for name, spec in parameters.items():
        if name in {"action", "command"}:
            continue
        if spec.get("required") and name not in effective:
            raise ValueError(f"missing required parameter: {name}")

    executable = _executable(adapter)
    argv = [*executable, *contract["invocation"]] if contract["invocation"] else [*executable]
    for name in contract["positionals"]:
        if name in {"action", "command"}:
            continue
        if name not in effective:
            continue
        value = effective[name]
        if isinstance(value, (list, tuple)):
            argv.extend(_format_scalar(item) for item in value)
        else:
            argv.append(_format_scalar(value))
    for name in contract["options"]:
        if name not in frozen_request or frozen_request[name] is None:
            continue
        spec = parameters[name]
        value = frozen_request[name]
        flag = spec["flag"]
        action = spec.get("action")
        if spec.get("bool_flags") and isinstance(value, bool):
            # Paired --x / --no-x on one dest: state the requested value either way.
            chosen = spec["bool_flags"]["true" if value else "false"]
            if chosen:
                argv.append(chosen)
            continue
        if action == "booleanoptional":
            # --x / --no-x (argparse.BooleanOptionalAction): state the requested value.
            positive, negative = spec.get("option_strings") or [flag, "--no-" + flag[2:]]
            argv.append(positive if value is True else negative)
            continue
        if action in {"storetrue", "storefalse", "store_false"} or spec.get("value_kind") == "bool":
            # The contract spells argparse actions without underscores ("storefalse").
            if action in {"storefalse", "store_false"}:
                if value is False:
                    argv.append(flag)
            elif value is True:
                argv.append(flag)
            continue
        if action == "append" and isinstance(value, (list, tuple)):
            # argparse append: one flag per occurrence. A one-value flag (--set K=V) takes
            # one item each; an N-value flag (--w-range LO HI) takes the flat list in
            # groups of N, so one group is the same argv as before.
            nargs = spec.get("nargs")
            width = nargs if isinstance(nargs, int) and nargs > 0 else 1
            for start in range(0, len(value), width):
                argv.append(flag)
                argv.extend(_format_scalar(item) for item in value[start : start + width])
            continue
        if isinstance(value, (list, tuple)):
            argv.append(flag)
            argv.extend(_format_scalar(item) for item in value)
        else:
            argv.extend((flag, _format_scalar(value)))
    env = {name: str(value) for name in ENV_ALLOWLIST if (value := __import__("os").environ.get(name))}
    output = effective.get("output") or effective.get("run") or frozen_request.get("output")
    output_path = str(output) if output else None
    if output_path and adapter.operation_id in FILE_OUTPUT_OPERATIONS:
        output_path = str(PurePath(output_path).parent)
    writes = [output_path] if output_path else []
    return CompiledCommand(
        argv=argv,
        env=env,
        output_path=output_path,
        writes=writes,
        effective_parameters=effective,
        parameter_digest=digest({"operation": adapter.operation_id, "parameters": effective}),
        stable_namespace=stable_namespace,
        modules=[contract["module"]] if contract.get("module") else [],
        notes=["defaults materialized from the frozen parser"] if effective else [],
    )


def _executable(adapter: OperationAdapter) -> list[str]:
    """Logical CLI program; the worker maps it to ``docker run <CLI image>``.

    No host interpreter or console path is ever frozen into a command.
    """
    contract = adapter.contract
    if contract.get("execution") == "module":
        return ["python", "-m", contract["module"]]
    return ["winding-field"]
