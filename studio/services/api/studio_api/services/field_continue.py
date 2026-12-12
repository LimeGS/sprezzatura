"""Field-only continuation: availability, receipt and the CLI resume command.

The installed-API/budget check runs in the CLI image (science service
``probe.field_continuation``); this module never imports the CLI.
"""

from __future__ import annotations

from functools import lru_cache

MAX_SWEEPS = 2**20


def validate_additional(value):
    from studio_api.errors import ApiError

    if type(value) is not int or not 0 < value < MAX_SWEEPS:
        raise ApiError(422, "INVALID_ADDITIONAL_SWEEPS", "Additional sweeps must be a positive integer below 1048576.")
    return value


@lru_cache(maxsize=16)
def probe(python, root, run_sha, checkpoint_sha):
    """No solver call: the CLI image checks the installed API, identity and extension history."""
    from studio_api.services import science

    value = science.call("probe.field_continuation", run=root)
    if type(value.get("budget")) is not int or not 0 < value["budget"] < MAX_SWEEPS:
        raise ValueError("Invalid effective sweep budget.")
    return value


def availability(session, run, reader, result):
    from studio_api.errors import ApiError
    from studio_api.services.capabilities import build_capabilities

    try:
        if (
            run.state != "PAUSED"
            or not result
            or result["global_converged"]
            or not (run.frozen_request or {}).get("bounded_preparation")
        ):
            raise ValueError("Additional sweeps require a finished, bounded, unpublished field.")
        if (run.frozen_request or {}).get("until") != "field":
            raise ValueError("Only field-only runs support this continuation.")
        for name in ("FIELD.json", "MESHES.json", "meshes", "flat", "original", "surfaces", "tifxyz"):
            if (reader.root / name).exists():
                raise ValueError("Published or downstream products prevent sweep extension.")
        capabilities = build_capabilities(session)
        if not capabilities.python_executable or not capabilities.cuda_available:
            raise ValueError("The configured CUDA Python runtime is unavailable; no CPU fallback.")
        saved = reader.read("RUN.json")
        if saved.get("config", {}).get("device") != "cuda":
            raise ValueError("This continuation requires the original explicit CUDA device.")
        value = probe(
            capabilities.python_executable,
            str(reader.root),
            reader.sha256["RUN.json"],
            reader.sha256["field/CHECKPOINT.json"],
        )
        if value["budget"] != result["sweep_budget"]:
            raise ValueError("Effective checkpoint budget changed.")
        return dict(
            available=True,
            reason=None,
            budget=value["budget"],
            max_total=MAX_SWEEPS,
            python=capabilities.python_executable,
        )
    except (ValueError, OSError, ApiError) as error:
        return dict(available=False, reason=str(error)[:500])


def prepare(session, run, additional):
    from studio_api.errors import ApiError
    from studio_api.services.monitoring import Metadata, monitoring
    from studio_api.services.paths import run_output_path

    validate_additional(additional)
    data = monitoring(session, run)
    result = next((s.get("field_monitor", {}).get("result") for s in data["stages"] if s["id"] == "field"), None)
    support = result.get("continuation", {}) if result else {}
    if not support.get("available"):
        raise ApiError(
            409, "FIELD_CONTINUATION_UNAVAILABLE", support.get("reason") or "No current finished field result."
        )
    target = support["budget"] + additional
    if target > MAX_SWEEPS:
        raise ApiError(422, "INVALID_ADDITIONAL_SWEEPS", "The resulting total exceeds 1048576 sweeps.")
    reader = Metadata(run_output_path(run.id))
    reader.read("field/CHECKPOINT.json")
    reader.read("RUN.json")
    return dict(
        target=target,
        checkpoint_sha256=reader.sha256["field/CHECKPOINT.json"],
        run_sha256=reader.sha256["RUN.json"],
        python=support["python"],
    )


def compile_continuation(compiled, receipt, root, previous):
    from studio_api.errors import ApiError
    from studio_api.services.monitoring import Metadata

    reader = Metadata(root)
    reader.read("field/CHECKPOINT.json")
    reader.read("RUN.json")
    if (
        reader.sha256.get("field/CHECKPOINT.json") != receipt["checkpoint_sha256"]
        or reader.sha256.get("RUN.json") != receipt["run_sha256"]
    ):
        raise ApiError(409, "FIELD_CHECKPOINT_CHANGED", "Field checkpoint or configuration changed after submission.")
    probe(receipt["python"], str(root), receipt["run_sha256"], receipt["checkpoint_sha256"])
    compiled.argv = [
        receipt["python"],
        "-m",
        "winding_field",
        "resume",
        str(root),
        "--field-sweeps",
        str(receipt["target"]),
    ]
    if compiled.effective_parameters.get("offline"):
        compiled.argv.append("--offline")
    compiled.env.update(
        {k: v for k, v in (previous or {}).get("env", {}).items() if k in {"CUDA_VISIBLE_DEVICES", "WINDING_CT_ROOTS"}}
    )
    compiled.effective_parameters = {
        **compiled.effective_parameters,
        "field_sweeps": receipt["target"],
        "until": "field",
    }
    from studio_contracts.digests import digest

    compiled.parameter_digest = digest(compiled.effective_parameters)
    compiled.notes.append("CLI field-only continuation via python -m winding_field resume")
    return compiled
