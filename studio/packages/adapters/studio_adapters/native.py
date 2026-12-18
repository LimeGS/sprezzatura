"""Prepared NPY launch admission and independent native receipt checks."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
from pathlib import Path

from studio_contracts.digests import file_sha256

from .base import Issue, Observation, Publication

OPTIONS = ("native_iterations", "native_block_size", "native_workers", "native_coarse_factor", "native_spill_rows")
SHA = re.compile("[a-f0-9]{64}")
# The API runs outside the scientific runtime and cannot import its SDK.
SPILL_NODES = 256**3
SPILL_ROWS = 4 * SPILL_NODES


def _parse_json(data: bytes):
    """Do not normalize malformed inputs into a different, admissible recipe."""

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON member")
        return result

    def finite(raw):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("nonfinite JSON number")
        return value

    try:
        root = json.loads(data, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)
    except RecursionError as error:
        raise ValueError("excessive JSON nesting") from error
    # Python recursion limits vary across processes. Keep a consistent input bound.
    pending = [(root, 0)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, (dict, list)):
            if depth >= 128:
                raise ValueError("excessive JSON nesting")
            pending.extend((value, depth + 1) for value in (item.values() if isinstance(item, dict) else item))
    return root


def profile_ready(identity: dict | None) -> bool:
    if not identity:
        return False
    try:
        native = identity["native"]
        return (
            identity["platform"] == "linux/amd64"
            and identity["variant"] == "cuda"
            and re.fullmatch("sha256:[a-f0-9]{64}", identity["image_id"]) is not None
            and native["status"] == "PASS"
            and native["revision"] == identity["revision"]
            and native["sdk_sha256"] == identity["sdk"]["sha256"]
            and ("sdk_verifier_sha256" not in identity or SHA.fullmatch(identity["sdk_verifier_sha256"]) is not None)
            and all(
                SHA.fullmatch(key)
                for key in (
                    native["binary_sha256"],
                    native["sdk_sha256"],
                    identity["native_verifier_sha256"],
                    identity["sdk_inventory_sha256"],
                )
            )
        )
    except (KeyError, TypeError):
        return False


def native_issue(adapter, request: dict) -> Issue | None:
    if adapter.operation_id not in {"wf.prepared_build", "wf.prepared_resume", "wf.prepared_verify"}:
        return None
    native = request.get("engine") == "native"
    if not native and not any(
        request.get(key) is not None and not (key == "native_spill_rows" and request[key] is False) for key in OPTIONS
    ):
        return None
    if not profile_ready(adapter.runtime_identity):
        return Issue(
            "NATIVE_ENGINE_UNAVAILABLE",
            "The native prepared engine is host-only without a verified native image.",
            "engine",
        )
    if not native or not request.get("config"):
        return Issue("NATIVE_CONFIG", "Native options require engine=native and a prepared NPY config.", "engine")
    for key, value in request.items():
        if value is None or key in {"config", "output", "engine", *OPTIONS}:
            continue
        if key in {"prefetch", "supervised"} and value is False:
            continue
        return Issue("NATIVE_OVERRIDE", "Native runs require the unmodified prepared recipe.", key)
    if adapter.operation_id == "wf.prepared_verify" and request.get("native_iterations") is not None:
        return Issue("NATIVE_VERIFY_BUDGET", "Verification takes no budget.", "native_iterations")
    spill = request.get("native_spill_rows")
    if spill is not None and type(spill) is not bool:
        return Issue("NATIVE_PARAMETER", "native_spill_rows requires a boolean.", "native_spill_rows")
    for key, minimum, maximum in (
        ("native_iterations", 0, 1_000_000),
        ("native_block_size", 1, SPILL_NODES if spill else 65536),
        ("native_workers", 1, 32),
        ("native_coarse_factor", 2, 65536),
    ):
        value = request.get(key)
        if value is None and (key != "native_iterations" or adapter.operation_id == "wf.prepared_verify"):
            continue
        if type(value) is not int or not minimum <= value <= maximum:
            return Issue("NATIVE_PARAMETER", f"{key} requires an integer in [{minimum}, {maximum}].", key)
    if request.get("native_block_size") is None and (
        request.get("native_coarse_factor") is not None or (request.get("native_workers") or 1) > 1
    ):
        return Issue(
            "NATIVE_PARTITION", "Parallel workers and coarse correction require native_block_size.", "native_block_size"
        )
    return None


def _nonnegative(value: object) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _valid_metrics(receipt: dict, config: Path) -> bool:
    check = receipt["verification"]
    if not all(_nonnegative(check[k]) for k in ("rtol", "fixed_storage_max_error", "residual_l2", "rhs_l2")) or not all(
        _nonnegative(receipt[k]) for k in ("relative_residual", "residual_norm", "energy")
    ):
        return False
    rtol = check["rtol"]
    passed = check["fixed_storage_max_error"] == 0 and check["residual_l2"] <= rtol * check["rhs_l2"]
    plan = receipt["plan"]
    modules = receipt["implementation_sha256"]
    recipe = _parse_json(config.read_bytes())
    axes = recipe["grid"]["shape_zyx"]
    if (
        not isinstance(axes, list)
        or len(axes) != 3
        or any(type(n) is not int or not 1 <= n <= SPILL_NODES for n in axes)
    ):
        return False
    nodes = math.prod(axes)
    edges = sum(nodes - nodes // n for n in axes)
    return (
        isinstance(plan, dict)
        and {"nodes", "rows", "rtol", "method", "backend", "precision", "problem_sha256"} <= set(plan)
        and all(receipt[key] == value for key, value in plan.items())
        and plan["rtol"] == 1e-12
        and plan["method"] in ("jacobi-pcg", "multiplicative-schwarz", "amg-pcg")
        and type(plan["nodes"]) is int
        and nodes == plan["nodes"] <= SPILL_NODES
        and type(plan["rows"]) is int
        and edges <= plan["rows"] <= SPILL_ROWS
        and SHA.fullmatch(plan["problem_sha256"]) is not None
        and isinstance(modules, dict)
        and "sprezzatura.prepared" in modules
        and all(SHA.fullmatch(v) for v in modules.values())
        and rtol > 0
        and rtol == recipe.get("solver", {}).get("rtol", 1e-5)
        and check["physical_acceptance"] is False
        and check["status"] == ("VERIFIED" if passed else "NONCONVERGED")
        and check["global_converged"] is passed
        and (
            not receipt["converged"]
            or (passed and receipt["relative_residual"] <= math.nextafter(plan["rtol"], math.inf))
        )
    )


def _check_generation(state: Path, generation: str) -> None:
    current = state / "CURRENT"
    checkpoint = state / generation
    if (
        current.is_symlink()
        or not current.is_file()
        or current.stat().st_size != 64
        or current.read_bytes() != generation.encode()
        or checkpoint.is_symlink()
        or not checkpoint.is_file()
        or file_sha256(checkpoint) != generation
    ):
        raise ValueError("invalid native checkpoint")


def observe(output: Path, stdout: Path, config: Path, identity: dict, exit_code: int | None) -> Observation:
    """Use the current attempt's stdout only. Reject partial or stale generations."""
    fd = None
    try:
        if (
            exit_code != 0
            or output.is_symlink()
            or config.is_symlink()
            or not config.is_file()
            or config.stat().st_size > 1 << 20
            or stdout.is_symlink()
            or not stdout.is_file()
            or stdout.stat().st_size > 1 << 20
        ):
            raise ValueError("native attempt did not return a bounded success receipt")
        receipt = _parse_json(stdout.read_bytes())
        source = output / "native-source.json"
        if source.is_symlink() or not source.is_file() or source.stat().st_size > 1 << 20:
            raise ValueError("invalid native source")
        bound = _parse_json(source.read_bytes())
        generation = receipt["generation_sha256"]
        converged = receipt["converged"]
        if (
            not profile_ready(identity)
            or bound != {k: receipt[k] for k in ("plan", "config_sha256", "implementation_sha256", "binary_sha256")}
            or receipt["binary_sha256"] != identity["native"]["binary_sha256"]
            or receipt["config_sha256"] != file_sha256(config)
            or not SHA.fullmatch(generation)
            or type(receipt["iterations"]) is not int
            or not 0 <= receipt["iterations"] <= 1_000_000
            or receipt.get("physical_review") != "unassessed"
            or receipt["backend"] != "cpu"
            or receipt["precision"] != "float64"
            or type(converged) is not bool
            or receipt["reason"] != ("converged" if converged else "maxiter")
            or not _valid_metrics(receipt, config)
        ):
            raise ValueError("native receipt does not match the prepared run")
        state = output / "state"
        fd = os.open(state, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        _check_generation(state, generation)
        publications = []
        if converged:
            for descriptor, suffix, kind in (
                (receipt["field"], ".npy", "native_field"),
                (receipt["field"]["mask"], ".mask.npy", "native_mask"),
            ):
                path = output / (generation + suffix)
                if (
                    descriptor["path"] != str(path)
                    or path.is_symlink()
                    or not path.is_file()
                    or descriptor["sha256"] != file_sha256(path)
                ):
                    raise ValueError("native publication changed")
                publications.append(Publication(path.name, descriptor["sha256"], path.stat().st_size, kind, None, True))
        return Observation(
            "COMPLETE" if converged else "PAUSED",
            "prepared field",
            "PUBLISHED" if converged else "NONE",
            "VERIFIED" if converged else "NOT_CONVERGED",
            "UNVALIDATED",
            {"iterations": receipt["iterations"]},
            publications,
            {"native": receipt},
        )
    except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError, RecursionError) as error:
        return Observation(
            "FAILED", "prepared field", "UNVERIFIED", "UNMEASURED", "UNVALIDATED", {}, [], {}, str(error)
        )
    finally:
        if fd is not None:
            os.close(fd)


def bind_config(resolved: dict) -> dict:
    """Rebind all recipe paths to private, read-only input mounts by revision."""
    config = Path(resolved["config"]["path"])
    if config.is_symlink() or not config.is_file() or config.stat().st_size > 1 << 20:
        raise ValueError("select a bounded local prepared JSON file")
    recipe = _parse_json(config.read_bytes())
    if not isinstance(recipe, dict) or recipe.get("schema") != "winding-field-run-v1" or "order" in recipe:
        raise ValueError("native prepared builds need an original winding-field-run-v1 recipe without custom order")
    required = {"target", "weights", "observed"}
    if not isinstance(recipe.get("observations"), dict) or set(recipe["observations"]) != required:
        raise ValueError("select prepared target, weights and observed arrays")
    inputs = {**recipe["observations"], **{k: recipe[k] for k in ("constraints", "fixed") if k in recipe}}
    if set(resolved) != {"config", *inputs}:
        raise ValueError("select one resource revision per declared array and the config")
    for name, entry in inputs.items():
        path = Path(resolved[name]["path"])
        suffix = ".npz" if name == "constraints" else ".npy"
        if (
            not isinstance(entry, dict)
            or set(entry) != {"path", "sha256"}
            or not isinstance(entry["sha256"], str)
            or not SHA.fullmatch(entry["sha256"])
            or path.is_symlink()
            or not path.is_file()
        ):
            raise ValueError(f"invalid prepared resource {name}")
        # The scientific CLI and SDK recheck each source hash in the container.
        entry["path"] = f"/studio-prepared/{name}{suffix}"
    return recipe
