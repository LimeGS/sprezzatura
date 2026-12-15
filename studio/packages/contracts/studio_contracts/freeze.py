"""Freeze the real winding-field-cli contract into Studio artifacts.

This is Gate 0.  It never imports the numerical package into the Studio control
plane: the capture happens in a subprocess whose only job is to build argument
parsers.  The artifact records the exact checkout, dirty worktree diff digest,
entry points, parameters, defaults and classifications.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "winding-field-studio/cli-contract/v1"
REFERENCE_TOOLS = ("tools/bench_solver.py",)
STUDIO_ROOT = Path(__file__).resolve().parents[3]

CLASSIFICATION = {
    "inspect": "user",
    "plan": "user",
    "run": "user",
    "resume": "user",
    "status": "user",
    "prepare": "user",
    "fibres": "user",
    "field": "user",
    "mesh": "user",
    "flatten": "user",
    "assemble": "user",
    "render": "user",
    "prepared.build": "user",
    "prepared.resume": "user",
    "prepared.verify": "validation",
    "prepared.mesh": "user",
    "prepared.render": "user",
    "prepared.surfaces": "user",
    "prepared.ranges": "user",
    "export-sheets": "user",
    "calibrate-spiral": "research",
    "correct-field": "research",
    "extract-spiral": "user",
    "cut-range": "user",
    "extract-range": "user",
    "join-ranges": "user",
    "export-uvw": "user",
    "export-spiral-crossings": "user",
    "tifxyz": "research",
    "verify-tifxyz": "validation",
    "constant-sheet.prepare": "user",
    "constant-sheet.flatten": "user",
    "constant-sheet.import-native": "user",
    "constant-sheet.validate": "validation",
    "constant-sheet.render": "user",
    "constant-sheet.status": "user",
    "sheet-atlas.build": "user",
    "sheet-atlas.query": "research",
    "sheet-atlas.verify": "validation",
    "surface-export": "research",
    "surface-probe": "research",
    "surface-atlas": "research",
    "surface-geometry-check": "validation",
    "ct-visuals": "research",
    "patch-visuals": "research",
    "run-watch": "wrapper",
    "scroll.plan": "user",
    "scroll.tiles": "user",
    "scroll.surface": "user",
    "scroll.merge": "user",
    "scroll.render-ct": "user",
    "scroll.site": "user",
    "scroll.counted-density": "user",
    "field-advice": "research",
    "field-converge": "research",
    "doctor": "admin",
    "demo": "research",
    "models": "admin",
    "patch_continue": "research",
    "tifxyz_build": "admin",
}

OPERATION_ID = {
    "constant-sheet": "constant_sheet",
    "sheet-atlas": "sheet_atlas",
    "surface-export": "surface_export",
    "surface-probe": "surface_probe",
    "surface-atlas": "surface_atlas",
    "surface-geometry-check": "surface_geometry_check",
    "ct-visuals": "ct_visuals",
    "patch-visuals": "patch_visuals",
    "run-watch": "run_watch",
    "verify-tifxyz": "verify_tifxyz",
    "export-sheets": "export_sheets",
    "export-uvw": "export_uvw",
    "export-spiral-crossings": "export_spiral_crossings",
    "extract-range": "extract_range",
    "join-ranges": "join_ranges",
}

# Console tools whose implementing module is named differently from the command.
TOOL_MODULES = {
    "field-advice": "field_advice",
    "field-converge": "field_convergence",
    "constant-sheet": "flattening.constant_sheet",
    "sheet-atlas": "flattening.sheet_atlas",
    "patch-visuals": "flattening.patch_visuals",
}


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _run(argv: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None, timeout: int = 120):
    return subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False)


def locate_cli(explicit: str | None = None) -> Path:
    candidates = [
        explicit,
        os.environ.get("WINDING_FIELD_CLI_ROOT"),
        str(STUDIO_ROOT.parent / "components" / "cli"),
        str(STUDIO_ROOT.parents[2] / "winding-field-cli"),
        str(STUDIO_ROOT.parent.parent / "winding-field-cli"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        root = Path(candidate).expanduser().resolve()
        if (root / "src" / "winding_field" / "cli.py").is_file():
            return root
    raise SystemExit("cannot locate winding-field-cli; set WINDING_FIELD_CLI_ROOT")


def git_state(root: Path) -> dict:
    def git(*args: str) -> str:
        result = _run(["git", *args], cwd=root)
        return result.stdout.strip() if result.returncode == 0 else ""

    head = git("rev-parse", "HEAD")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    status = git("status", "--porcelain=v1")
    diff = _run(["git", "diff", "--binary"], cwd=root).stdout.encode()
    staged = _run(["git", "diff", "--cached", "--binary"], cwd=root).stdout.encode()
    untracked: list[dict] = []
    for line in status.splitlines():
        if not line.startswith("?? "):
            continue
        path = root / line[3:].strip()
        if path.is_file():
            untracked.append(
                {"path": str(path.relative_to(root)), "sha256": _file_sha(path), "bytes": path.stat().st_size}
            )
        elif path.is_dir():
            for child in sorted(item for item in path.rglob("*") if item.is_file()):
                untracked.append(
                    {
                        "path": str(child.relative_to(root)),
                        "sha256": _file_sha(child),
                        "bytes": child.stat().st_size,
                    }
                )
    untracked.sort(key=lambda item: item["path"])
    clean = not status and not diff and not staged
    return {
        "commit": head,
        "branch": branch,
        "clean": clean,
        "dirty": not clean,
        "status_porcelain": status.splitlines(),
        "worktree_diff_sha256": _sha_bytes(diff),
        "worktree_diff_bytes": len(diff),
        "index_diff_sha256": _sha_bytes(staged),
        "untracked": untracked,
        "identity_sha256": _sha_bytes(
            json.dumps(
                {
                    "commit": head,
                    "worktree_diff": _sha_bytes(diff),
                    "index_diff": _sha_bytes(staged),
                    "untracked": untracked,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ),
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }


def provenance(root: Path) -> dict:
    result = {}
    for path in sorted((root / "provenance").glob("*.json")):
        data = json.loads(path.read_text())
        result[path.name] = {
            "sha256": _file_sha(path),
            "revision": data.get("revision") or data.get("commit") or data.get("url"),
        }
    for name in ("pyproject.toml", "README.md"):
        path = root / name
        if path.is_file():
            result[name] = {"sha256": _file_sha(path)}
    return result


def locate_core(explicit: str | None = None) -> Path:
    candidates = [
        explicit,
        os.environ.get("WINDING_FIELD_CORE_ROOT"),
        str(STUDIO_ROOT.parent / "components" / "core"),
        str(STUDIO_ROOT.parent / "winding-field-core-cli-separation"),
        str(STUDIO_ROOT.parent / "winding-field-gh"),
        str(STUDIO_ROOT.parents[2] / "winding-field"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        root = Path(candidate).expanduser().resolve()
        if (root / "src" / "field_runtime.py").is_file() and (root / "pyproject.toml").is_file():
            return root
    raise SystemExit("cannot locate winding-field-experiments core; set WINDING_FIELD_CORE_ROOT")


IMAGE_PYTHON = "/opt/winding-field/bin/python"
IMAGE_CONSOLE = "/opt/winding-field/bin/winding-field"
IMAGE_CONTRACTS = "/studio-contracts"


# Parser defaults computed from the machine that builds the parser, not from the CLI
# release: (capture, subcommand path, dest) -> how the CLI computes it. The snapshot
# records them unset, so the contract digest does not depend on the freezing host and
# the CLI resolves them on the host that runs the job.
HOST_DEPENDENT_DEFAULTS = {
    ("scroll", ("merge",), "workers"): "max(1, os.cpu_count() // 2) (winding_field.scroll)",
}


def normalize_host_defaults(captures: dict) -> list[dict]:
    normalized = []
    for (capture, path, dest), rule in HOST_DEPENDENT_DEFAULTS.items():
        parser = captures.get(capture)
        for name in path:
            parser = ((parser or {}).get("subcommands", {}).get(name) or {}).get("parser")
        for action in (parser or {}).get("options", []) + (parser or {}).get("positionals", []):
            if action.get("dest") == dest and action.get("default") is not None:
                normalized.append({"capture": capture, "path": list(path), "dest": dest, "rule": rule})
                action["default"] = None
    return normalized


def image_argv(image: str, entrypoint: str, *args: str, mounts: tuple[str, ...] = ()) -> list[str]:
    """One read-only, offline run of the pinned CLI image."""
    argv = ["docker", "run", "--rm", "--network", "none", "--entrypoint", entrypoint]
    for mount in mounts:
        argv += ["-v", mount]
    return [*argv, image, *args]


def check_host_matrix(path: Path, operations: list[dict], digest: str) -> None:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (
        not rows
        or sorted(row["operation_id"] for row in rows) != sorted(op["operation_id"] for op in operations)
        or any(row["host_digest"] != digest for row in rows)
    ):
        raise ValueError("installed CLI does not match the reviewed host operation matrix")


def introspection_program(contracts: str) -> str:
    """Use the same python -c entry point for installed wheels and images.

    Several parsers derive prog from sys.argv[0]. A script launcher would
    introduce a different program name into the frozen parser digest.
    """
    return (
        f"import sys; sys.path.insert(0, {contracts!r}); "
        "from studio_contracts.introspect import main; raise SystemExit(main())"
    )


def capture_contract(root: Path, core: Path, image: str) -> tuple[dict, dict]:
    """Introspect the CLI parsers inside the pinned image; the host never imports the CLI."""
    if not image:
        raise SystemExit(
            "set --image (or WINDING_FIELD_CLI_IMAGE) to the pinned CLI image; "
            "the contract is captured inside it, never on the host"
        )
    contracts = str(STUDIO_ROOT / "packages" / "contracts")
    argv = image_argv(
        image,
        IMAGE_PYTHON,
        "-c",
        introspection_program(IMAGE_CONTRACTS),
        mounts=(f"{contracts}:{IMAGE_CONTRACTS}:ro",),
    )
    result = _run(argv, timeout=600)
    if result.returncode != 0:
        raise SystemExit(f"introspection failed:\n{result.stderr[-4000:]}")
    introspection = json.loads(result.stdout)
    host_defaults = normalize_host_defaults(introspection.get("captures", {}))
    errors = introspection.get("errors") or {}
    required = {"root", "prepared", "prepared.surface", "constant-sheet", "sheet-atlas"}
    missing = sorted(required - set(introspection.get("captures", {})))
    if missing:
        raise SystemExit(f"introspection did not capture {missing}; errors={errors}")
    capture = {
        "captured_with_python": introspection["python"],
        "captured_with_executable": introspection["executable"],
        "cli_module_version": introspection["version"],
        "modules": introspection["modules"],
        "entrypoint_errors": errors,
        "host_dependent_defaults": host_defaults,
        "parsers": introspection["captures"],
        "pythonpath": [IMAGE_CONTRACTS],
        "image": image,
    }
    return introspection, capture


def _value_kind(name: str, spec: dict) -> str:
    if spec.get("action") in {"storetrue", "storefalse", "booleanoptional"}:
        return "bool"
    if name in {"roi"}:
        return "roi_zyx_half_open"
    if name in {"levels", "w_range", "seed_xyz"}:
        return "float_list"
    if spec.get("choices"):
        return "enum"
    type_name = (spec.get("type") or "").lower()
    if name.endswith(("_path",)) or name in {
        "source",
        "output",
        "run",
        "field_run",
        "config",
        "mesh",
        "centerline",
        "prepared",
        "native",
        "validated",
        "field",
        "metadata",
        "app_run",
        "atlas",
        "patch",
        "work",
        "input",
        "reference_sheet",
        "field_config",
        "mesh_bundle",
        "flattening_config",
        "tifxyz_config",
        "lasagna_input",
        "local",
        "cache",
        "model_path",
        "fibres",
        "fibres_geometry",
        "lasagna_python",
        "lasagna_model_path",
        "compiler",
        "host_compiler",
        "source_export",
        "source_identity_sha256",
    }:
        return "path"
    if spec.get("action") == "append" and spec.get("nargs") is None:
        # Repeated one-value flag (resume --set KEY=VALUE, scroll plan --run-arg): a list
        # of strings, one flag per item.
        return "list"
    if type_name in {"int", "float", "str"}:
        return type_name
    if spec.get("nargs") in {"+", "*"} or isinstance(spec.get("nargs"), int):
        return "list"
    return "string"


def parameters_from_parser(parser: dict) -> dict:
    parameters = {}
    group_membership: dict[str, int] = {}
    for index, group in enumerate(parser.get("mutually_exclusive_groups") or []):
        for dest in group:
            group_membership[dest] = index
    for spec in [*parser.get("positionals", []), *parser.get("options", [])]:
        name = spec["dest"]
        if name == "command":
            continue
        if name in parameters:
            # The CLI pairs flags with an explicit override on the same dest (--offline /
            # --no-offline, --native-cpus N / --auto-native-cpus). Keep both forms: the
            # first spelling is not enough to state every value.
            _merge_override(parameters[name], spec)
            continue
        item = dict(spec)
        item["value_kind"] = _value_kind(name, spec)
        item["mutually_exclusive_group"] = group_membership.get(name)
        item["flag"] = spec["option_strings"][0] if spec["option_strings"] else None
        parameters[name] = item
    return parameters


BOOL_ACTIONS = {"storetrue": True, "storefalse": False}


def _merge_override(item: dict, spec: dict) -> None:
    flag = spec["option_strings"][0] if spec["option_strings"] else None
    forms = {item.get("action"), spec.get("action")}
    if forms == {"storetrue", "storefalse"}:
        # value True -> the store_true flag, False -> the store_false flag.
        flags = {BOOL_ACTIONS[item["action"]]: item["flag"], BOOL_ACTIONS[spec["action"]]: flag}
        item["bool_flags"] = {"true": flags[True], "false": flags[False]}
        if item.get("default") in (None, "==SUPPRESS==") and spec.get("default") not in (None, "==SUPPRESS=="):
            item["default"] = spec["default"]
    elif spec.get("action") == "storeconst" and item.get("action") == "store":
        # --no-X stores a constant (None: unset an inherited config value).
        item["const_flag"] = {"flag": flag, "const": spec.get("const")}
    elif item.get("action") == "storeconst" and spec.get("action") == "store":
        override = {"flag": item["flag"], "const": item.get("const")}
        kept = {key: item[key] for key in ("value_kind", "mutually_exclusive_group")}
        item.clear()
        item.update(spec, **kept, flag=flag, const_flag=override)
        item["value_kind"] = _value_kind(spec["dest"], spec)
    else:
        item.setdefault("other_flags", []).append({"flag": flag, "action": spec.get("action")})


def _op(
    key: str,
    invocation: list[str],
    parser: dict,
    *,
    source: str,
    execution: str = "console",
    module: str | None = None,
    notes: list[str] | None = None,
) -> dict:
    parameters = parameters_from_parser(parser)
    if key == "prepared.build" or key == "prepared.resume":
        parameters.pop("action", None)
    if key.startswith("prepared.") and parser.get("prog", "").startswith("winding-field prepared"):
        parameters.pop("action", None)
    if key.startswith("constant-sheet.") or key.startswith("sheet-atlas.") or key.startswith("prepared."):
        parameters.pop("command", None)
    # The same names occur in the historical parser with a different wire type.
    # Keep its representation reproducible when re-reading the frozen capture.
    if key in {"calibrate-spiral", "correct-field", "extract-spiral", "cut-range"}:
        for name, spec in parameters.items():
            if name in {
                "range",
                "field_mask",
                "fibres_afv",
                "fibres_afv_geometry",
                "columns",
                "correction",
                "splice_patches",
                "verified_patches",
            }:
                spec["value_kind"] = "path"
            elif spec.get("nargs") and spec.get("type") in ("int", "float"):
                spec["value_kind"] = spec["type"] + "_list"
    for name in ("winding_tiles", "support_mask", "correction"):
        if name in parameters and key in {
            "doctor",
            "plan",
            "run",
            "scroll.plan",
            "export-spiral-crossings",
            "extract-range",
        }:
            parameters[name]["value_kind"] = "path"
    if key == "scroll.surface":
        parameters["plan"]["value_kind"] = "path"
    if "fibre_long_lags_um" in parameters:
        parameters["fibre_long_lags_um"]["value_kind"] = "float_list"
    operation_id = OPERATION_ID.get(key, key.replace("-", "_").replace(".", "_"))
    return {
        "operation_id": "wf." + operation_id,
        "key": key,
        "cli_path": invocation,
        "invocation": invocation,
        "execution": execution,
        "module": module,
        "source": source,
        "classification": CLASSIFICATION.get(key, "research"),
        "description": parser.get("description") or (parser.get("subcommands") or {}).get("description"),
        "allow_abbrev": parser.get("allow_abbrev", True),
        "parameters": parameters,
        "positionals": [name for name, spec in parameters.items() if not spec["option_strings"]],
        "options": [name for name, spec in parameters.items() if spec["option_strings"]],
        "mutually_exclusive_groups": parser.get("mutually_exclusive_groups") or [],
        "notes": notes or [],
    }


def build_operations(capture: dict) -> list[dict]:
    parsers = capture["parsers"]
    root = parsers["root"]["subcommands"]
    operations: list[dict] = []
    tool_roots = {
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
        "field-advice",
        "field-converge",
    }
    for name, entry in root.items():
        if name == "prepared" or name in tool_roots:
            continue
        parser = entry["parser"]
        operations.append(_op(name, [name], parser, source="winding_field.cli"))

    prepared = parsers["prepared"]
    prepared_surface = parsers["prepared.surface"]
    for action in ("build", "resume", "verify"):
        operations.append(
            _op(
                f"prepared.{action}",
                ["prepared", action],
                prepared,
                source="winding_field.field_workflow",
                notes=["action positional fixed by operation"],
            )
        )
    # Every action of the surface parser (mesh, render, surfaces, ranges, ...): a new
    # action becomes a new operation, which the parity test then requires a route for.
    surface_actions = next(
        (spec.get("choices") for spec in prepared_surface.get("positionals", []) if spec.get("dest") == "action"),
        None,
    ) or ("mesh", "render", "surfaces")
    for action in surface_actions:
        operations.append(
            _op(
                f"prepared.{action}",
                ["prepared", action],
                prepared_surface,
                source="winding_field.surface_workflow",
                notes=["dispatched by field_workflow before its own parser"],
            )
        )

    for root_name in tool_roots:
        entry = parsers.get(root_name) or root[root_name]["parser"]
        parser = entry
        subcommands = parser.get("subcommands") or {}
        if subcommands:
            for sub_name, sub_entry in subcommands.items():
                operations.append(
                    _op(
                        f"{root_name}.{sub_name}",
                        [root_name, sub_name],
                        sub_entry["parser"],
                        source=f"winding_field.{TOOL_MODULES.get(root_name, OPERATION_ID.get(root_name, root_name))}",
                    )
                )
        else:
            operations.append(
                _op(
                    root_name,
                    [root_name],
                    parser,
                    source=f"winding_field.{TOOL_MODULES.get(root_name, OPERATION_ID.get(root_name, root_name))}",
                )
            )

    operations.append(
        _op(
            "patch_continue",
            [],
            parsers["patch_continue"],
            source="winding_field.flattening.patch_continue",
            execution="module",
            module="winding_field.flattening.patch_continue",
        )
    )
    operations.append(
        _op(
            "tifxyz_build",
            [],
            parsers["tifxyz_build"],
            source="winding_field.tifxyz_build",
            execution="module",
            module="winding_field.tifxyz_build",
        )
    )
    operations.sort(key=lambda item: item["operation_id"])
    return operations


def runtime_capabilities(root: Path, image: str) -> dict:
    # Paths inside the pinned image: the science service and CLI jobs run there.
    python_candidates = [IMAGE_PYTHON]
    console = [IMAGE_CONSOLE]
    doctor = None
    if console:
        result = _run(image_argv(image, IMAGE_CONSOLE, "doctor"), timeout=300)
        doctor = {
            "argv": [console[0], "doctor"],
            "returncode": result.returncode,
            "stdout": result.stdout[-8000:],
            "stderr": result.stderr[-4000:],
        }
    native = {}
    for binary in ("c++", "nvcc", "nvidia-smi", "cc"):
        path = shutil.which(binary)
        native[binary] = {"path": path} if path else None
    models = []
    for path in sorted(root.rglob("*.pt")):
        if ".git" not in path.parts:
            models.append(
                {"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": _file_sha(path)}
            )
    tool_entries = []
    tools_root = root / "tools"
    if tools_root.is_dir():
        for path in sorted(tools_root.glob("*.py")):
            tool_entries.append(
                {
                    "path": str(path.relative_to(root)),
                    "sha256": _file_sha(path),
                    "classification": "dev",
                    "exposed": False,
                }
            )
    disk = shutil.disk_usage(root)
    return {
        "schema": "winding-field-studio/runtime-capabilities/v1",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cuda_available": False,
            "cuda_qualified": False,
            "cuda_note": "No CUDA qualification performed; macOS arm64 host.",
        },
        "cli": {
            "checkout": str(root),
            "image": image,
            "python_candidates": python_candidates,
            "console_candidates": console,
            "doctor": doctor,
            "python_requirement": ">=3.11,<3.13",
            "reader": "portable-zarr-v2",
        },
        "accelerators": {
            "cpu": {"available": True, "qualified": False, "note": "CPU path available; timing qualification pending."},
            "cuda": {"available": False, "qualified": False, "reason": "no NVIDIA device on this host"},
            "mps": {"available": platform.machine() == "arm64", "qualified": False, "reason": "CLI targets cpu/cuda"},
        },
        "native": native,
        "models": models,
        "external_tools": tool_entries,
        # Tools the reference inventory names, reported only when this checkout lacks them.
        "declared_but_absent": [
            {
                "path": path,
                "status": "NOT_PRESENT_IN_CHECKOUT",
                "note": "The reference inventory names it; this checkout has other benchmarks. Not exposed.",
            }
            for path in REFERENCE_TOOLS
            if not (root / path).is_file()
        ],
        "storage": {
            "filesystem": str(root.anchor),
            "total_bytes": disk.total,
            "free_bytes": disk.free,
            "used_bytes": disk.used,
        },
    }


def normalized_contract(operations: list[dict], capture: dict) -> dict:
    return {
        "schema": SCHEMA,
        "operations": operations,
        "parsers": capture["parsers"],
        "entrypoint_errors": capture["entrypoint_errors"],
        "cli_module_version": capture["cli_module_version"],
    }


def contract_digest(contract: dict) -> str:
    return _sha_bytes(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode())


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def write_coverage(operations: list[dict], path: Path | None = None) -> None:
    path = path or STUDIO_ROOT / "coverage-matrix.csv"
    columns = [
        "operation_id",
        "cli_path",
        "classification",
        "adapter",
        "endpoint",
        "screen",
        "tests",
        "evidence",
        "implementation_status",
        "runtime_qualification",
    ]
    default = {
        "adapter": "pending",
        "endpoint": "",
        "screen": "",
        "tests": "",
        "evidence": "adapter registry unavailable",
        "implementation_status": "PENDING",
        "runtime_qualification": "UNQUALIFIED",
    }
    try:
        from studio_adapters.registry import registry

        rows = {adapter.operation_id: adapter.coverage() for adapter in registry().adapters()}
    except Exception as error:  # before adapters exist, still emit the frozen scope
        rows = {}
        default["evidence"] = f"adapter registry unavailable: {type(error).__name__}"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for operation in operations:
            row = rows.get(operation["operation_id"], default)
            writer.writerow(
                {
                    "operation_id": operation["operation_id"],
                    "cli_path": " ".join(operation["invocation"]) or operation["module"],
                    "classification": operation["classification"],
                    "adapter": row.get("adapter", ""),
                    "endpoint": row.get("endpoint", ""),
                    "screen": row.get("screen", ""),
                    "tests": row.get("tests", ""),
                    "evidence": row.get("evidence", ""),
                    "implementation_status": row.get("implementation_status", "PENDING"),
                    "runtime_qualification": row.get("runtime_qualification", "UNQUALIFIED"),
                }
            )


def freeze(root: Path, output: Path, image: str = "") -> dict:
    core = locate_core()
    git = git_state(root)
    core_git = git_state(core)
    introspection, capture = capture_contract(root, core, image)
    operations = build_operations(capture)
    normalized = normalized_contract(operations, capture)
    pinned_core = json.loads((root / "provenance" / "core.json").read_text()).get("revision")
    snapshot = {
        "schema": SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cli": {
            "root": str(root),
            "image": image,
            "git": git,
            "provenance": provenance(root),
            "pyproject": (root / "pyproject.toml").read_text(),
        },
        "core": {
            "root": str(core),
            "git": core_git,
            "pinned_revision": pinned_core,
            "matches_pinned_revision": pinned_core == core_git["commit"],
            "dirty": core_git["dirty"],
            "note": "Core checkout used for parser import; the scientific runtime is qualified separately.",
        },
        "runtime": runtime_capabilities(root, image),
        "capture": capture,
        "operations": operations,
        "contract_digest": contract_digest(normalized),
        "counts": {
            "root_commands": len(capture["parsers"]["root"]["subcommands"]),
            "public_operations": len(operations),
            "by_classification": {
                name: sum(1 for op in operations if op["classification"] == name)
                for name in sorted({op["classification"] for op in operations})
            },
        },
        "inventory_reconciliation": {
            "reference_root_commands": 31,
            "reference_public_actions": 43,
            "observed_root_commands": len(capture["parsers"]["root"]["subcommands"]),
            "observed_public_operations": len(operations),
            "note": "Root dispatchers are executable commands; sub-actions add operations. The reference count is not treated as a guarantee.",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        STUDIO_ROOT / "workflow-inventory.json",
        {
            "schema": "winding-field-studio/workflow-inventory/v1",
            "created_at": snapshot["created_at"],
            "cli_commit": git["commit"],
            "cli_worktree_identity": git["identity_sha256"],
            "operations": operations,
            "external_tools": snapshot["runtime"]["external_tools"],
            "declared_but_absent": snapshot["runtime"]["declared_but_absent"],
        },
    )
    write_json(STUDIO_ROOT / "runtime-capabilities.json", snapshot["runtime"])
    write_json(STUDIO_ROOT / "cli-contract.snapshot.json", snapshot)
    write_coverage(operations)
    return snapshot


def check(root: Path, image: str = "") -> int:
    path = STUDIO_ROOT / "cli-contract.snapshot.json"
    if not path.exists():
        print("contract snapshot missing; run `make freeze-contract`", file=sys.stderr)
        return 2
    saved = json.loads(path.read_text())
    core = locate_core(saved.get("core", {}).get("root"))
    introspection, capture = capture_contract(root, core, image)
    operations = build_operations(capture)
    normalized = normalized_contract(operations, capture)
    digest = contract_digest(normalized)
    saved_git = saved["cli"]["git"]
    current_git = git_state(root)
    drift = []
    if saved["cli"].get("image") != image:
        drift.append(f"CLI image changed: {saved['cli'].get('image')} -> {image}")
    if digest != saved["contract_digest"]:
        drift.append(f"contract digest changed: {saved['contract_digest']} -> {digest}")
    if current_git["commit"] != saved_git["commit"]:
        drift.append(f"commit changed: {saved_git['commit']} -> {current_git['commit']}")
    if current_git["identity_sha256"] != saved_git["identity_sha256"]:
        drift.append("dirty worktree identity changed")
    core_git = git_state(core)
    saved_core = saved.get("core", {})
    if core_git["commit"] != saved_core.get("git", {}).get("commit"):
        drift.append("core checkout commit changed")
    if core_git["identity_sha256"] != saved_core.get("git", {}).get("identity_sha256"):
        drift.append("core checkout worktree identity changed")
    if drift:
        print("CLI contract drift detected:", file=sys.stderr)
        for item in drift:
            print(" - " + item, file=sys.stderr)
        print("Review adapters, recipes and the coverage matrix, then re-freeze.", file=sys.stderr)
        return 2
    print(f"contract is current ({digest})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="studio-freeze-contract")
    parser.add_argument("--cli-root")
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--image",
        default=os.environ.get("WINDING_FIELD_CLI_IMAGE", ""),
        help="pinned CLI image (image@sha256:...) to introspect; required",
    )
    args = parser.parse_args(argv)
    root = locate_cli(args.cli_root)
    if args.check:
        return check(root, args.image)
    snapshot = freeze(root, STUDIO_ROOT, args.image)
    print(json.dumps({"contract_digest": snapshot["contract_digest"], "counts": snapshot["counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
