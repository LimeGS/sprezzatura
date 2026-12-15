"""Publication discovery and verification without guessing success."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .base import Observation, OperationAdapter, Publication
from .module_receipts import MODULE_OPERATIONS, observe_module
from .scroll_receipts import SCROLL_OPERATIONS, observe_scroll

MAX_RECEIPT_BYTES = 64 << 20
RECEIPT_NAMES = {
    "RUN.json": "run_receipt",
    "FIELD.json": "field_receipt",
    "GLOBAL_RESIDUAL.json": "global_residual_receipt",
    "CHECKPOINT.json": "field_checkpoint",
    "CURRENT.json": "progress_receipt",
    "STATUS.json": "progress_receipt",
    "PREPARED.json": "prepared_receipt",
    "FIBRES.json": "fibres_receipt",
    "MESHES.json": "meshes_receipt",
    "FLAT.json": "flatten_receipt",
    "SURFACES.json": "surfaces_receipt",
    "NATIVE.json": "native_receipt",
    "LEVELS.json": "levels_receipt",
    "LEVEL.json": "level_receipt",
    "ORIGINAL.json": "original_receipt",
    "READY.json": "tifxyz_marker",
    "PARTIAL.json": "tifxyz_marker",
    "TIFXYZ.json": "tifxyz_receipt",
    "PATCHES.json": "patches_receipt",
    "FAILED.json": "failure_receipt",
    "RANGE.json": "range_receipt",
    "SPIRAL-CALIBRATION.json": "spiral_calibration",
    "CORRECTION.json": "field_correction",
    "SPIRAL.json": "spiral_turns",
    "PIECES.json": "range_pieces",
    "UVW.json": "uvw_receipt",
    "ATLAS.json": "atlas_receipt",
    "SHEET.json": "sheet_receipt",
    "VALIDATED.json": "validated_sheet_receipt",
    "RENDER.json": "render_receipt",
    "VERIFIED.json": "verification_receipt",
    "MANIFEST.json": "manifest_receipt",
    "QUALITY.json": "quality_receipt",
    "EXPORT.json": "export_request",
    "IMPORTED.json": "native_import_receipt",
    "MESH.json": "mesh_receipt",
    "IDENTITY.json": "identity_receipt",
    "LASAGNA.json": "lasagna_receipt",
}
REQUIRED_KEYS = {
    "run_receipt": {"status", "config", "stages"},
    "field_receipt": {"status", "geometry"},
    "tifxyz_marker": {"status"},
    "tifxyz_receipt": {"levels"},
    "range_receipt": {"status"},
    "spiral_calibration": {"schema", "settings", "umbilicus", "apply_estimates"},
    "field_correction": {"schema", "status", "binding", "score", "sha256"},
    "spiral_turns": {"status", "version", "recipe_sha256", "turns_requested", "turns_written", "per_turn"},
    "range_pieces": {"schema", "status", "faces", "pieces"},
    "uvw_receipt": {"status"},
    "atlas_receipt": {"files"},
    "sheet_receipt": {"w"},
    "prepared_receipt": {"status"},
    "failure_receipt": {"error"},
}
SKIP_DIRS = {"field", "maps", "coarse", "pairs", "cache", "scratch", "node_modules", ".git"}


def _valid_shape(name: str, payload) -> bool:
    if not isinstance(payload, dict):
        return False
    if name not in {"RUN.json", "FIELD.json"}:
        return True
    # Older receipts may have only a status. They still provide diagnostics.
    if "status" in payload and (not isinstance(payload["status"], str) or not payload["status"].strip()):
        return False
    keys = ("config", "stages") if name == "RUN.json" else ("geometry",)
    return all(key not in payload or isinstance(payload[key], dict) for key in keys)


def _classify(name: str, payload) -> str:
    declared = RECEIPT_NAMES.get(name)
    if not _valid_shape(name, payload):
        return "unknown_receipt"
    if declared == "run_receipt" and {"status", "config", "stages"} <= set(payload):
        return declared
    if declared == "field_receipt" and {"status", "geometry"} <= set(payload):
        return declared
    if declared in {"tifxyz_marker", "range_receipt", "uvw_receipt", "atlas_receipt", "sheet_receipt"}:
        return declared
    if declared == "prepared_receipt" and "status" in payload:
        return declared
    if declared and declared not in {"run_receipt", "field_receipt"}:
        return declared
    # Content beats filename for structurally recognizable receipts.
    if {"status", "config", "stages"} <= set(payload):
        return "run_receipt"
    if "geometry" in payload and "status" in payload and "checkpoint_sha256" in payload:
        return "field_receipt"
    return "unknown_receipt"


def _read_candidate(path: Path, root: Path) -> Publication | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        size = path.stat().st_size
        if size > MAX_RECEIPT_BYTES:
            return Publication(
                relative_path=str(path.relative_to(root)),
                sha256="",
                bytes=size,
                kind=RECEIPT_NAMES.get(path.name, "unknown_receipt"),
                schema=None,
                verified=False,
                reason="receipt exceeds read budget; raw file preserved",
            )
        raw = path.read_bytes()
        size = len(raw)
        sha = hashlib.sha256(raw).hexdigest()
    except OSError:
        return None
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return Publication(
            relative_path=str(path.relative_to(root)),
            sha256=sha,
            bytes=size,
            kind="unparsed_receipt",
            schema=None,
            verified=False,
            reason="receipt is not valid JSON; raw bytes preserved",
        )
    kind = _classify(path.name, payload)
    required = REQUIRED_KEYS.get(kind)
    verified = kind != "unknown_receipt" and (required is None or required <= set(payload))
    if verified and kind == "spiral_calibration":
        verified = payload["schema"] == "winding-spiral-calibration-v1" and isinstance(payload["umbilicus"], dict)
    if verified and kind == "field_correction":
        verified = payload["schema"] == "winding-field-correction-v1" and payload["status"] in ("GAIN", "NO_GAIN")
    if verified and kind == "spiral_turns":
        verified = (
            payload["version"] == "spiral-grid-v1"
            and payload["status"] in ("SPIRAL_READY", "EMPTY")
            and isinstance(payload["per_turn"], list)
            and len(payload["per_turn"]) == payload["turns_written"]
        )
    if verified and kind == "range_pieces":
        verified = (
            payload["schema"] == "winding-range-pieces-v1"
            and payload["status"] in ("PIECES_READY", "EMPTY")
            and isinstance(payload["pieces"], list)
        )
    raw_meta = None
    if not verified:
        raw_meta = {"payload": payload, "note": "unknown schema preserved raw; interpretation blocked"}
    return Publication(
        relative_path=str(path.relative_to(root)),
        sha256=sha,
        bytes=size,
        kind=kind,
        schema=payload["schema"] if isinstance(payload, dict) and isinstance(payload.get("schema"), str) else None,
        verified=verified,
        raw_interpretation=raw_meta,
        reason=None if verified else f"missing required keys for {kind}",
    )


def discover(workspace: Path, max_depth: int = 2) -> list[Publication]:
    workspace = Path(workspace)
    if not workspace.is_dir():
        return []
    found: list[Publication] = []
    seen: set[Path] = set()

    def walk(directory: Path, depth: int) -> None:
        try:
            entries = sorted(directory.iterdir(), key=lambda item: item.name)
        except OSError:
            return
        for entry in entries:
            if entry.name.startswith(".") or entry.name in SKIP_DIRS:
                continue
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if depth < max_depth:
                    walk(entry, depth + 1)
                continue
            if entry.name not in RECEIPT_NAMES:
                continue
            resolved = entry.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            candidate = _read_candidate(entry, workspace)
            if candidate is not None:
                found.append(candidate)

    walk(workspace, 0)
    return found


def verify(candidate: Publication) -> Publication:
    path = Path(candidate.relative_path)
    if path.is_absolute() or ".." in path.parts:
        return Publication(**{**candidate.__dict__, "verified": False, "reason": "unsafe relative path"})
    return candidate


def _load(path: Path) -> dict | None:
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_RECEIPT_BYTES:
            return None
        payload = json.loads(path.read_bytes())
        return payload if _valid_shape(path.name, payload) else None
    except (OSError, ValueError):
        return None


def observe_workspace(workspace: Path, adapter: OperationAdapter | None, attempt: dict) -> Observation:
    """Inspect legacy workspaces without an adapter. Module receipts require a bound operation."""
    workspace = Path(workspace)
    if adapter is not None and adapter.operation_id in SCROLL_OPERATIONS:
        return observe_scroll(workspace, adapter.operation_id, attempt)
    if adapter is not None and adapter.operation_id in MODULE_OPERATIONS:
        result = observe_module(workspace, adapter.operation_id, attempt)
        if result.execution_state == "FAILED" and not workspace.is_symlink():
            failure = _read_candidate(workspace / "FAILED.json", workspace)
            if failure is not None:
                result.publications.append(failure)
        return result
    publications = discover(workspace)
    run = _load(workspace / "RUN.json")
    field = _load(workspace / "FIELD.json")
    failure = _load(workspace / "FAILED.json")
    progress = {}
    if run:
        progress = {
            "active_stage": run.get("active_stage"),
            "stages": sorted((run.get("stages") or {}).keys()),
            "updated": run.get("updated"),
            "terminal_goal": (run.get("plan") or {}).get("terminal") if isinstance(run.get("plan"), dict) else None,
        }
    surfaces = _load(workspace / "surfaces" / "STATUS.json")
    if surfaces:
        progress["native"] = {
            "status": surfaces.get("status"),
            "phase": surfaces.get("phase"),
            "active_level": surfaces.get("active_level"),
            "elapsed_s": surfaces.get("elapsed_s"),
        }
    execution = "EXITED"
    if attempt.get("status") in {"RUNNING", "DISPATCHED", "STARTING"}:
        execution = "RUNNING"
    status = (run or {}).get("status") or (field or {}).get("status")
    if status in {"STARTING", "RUNNING"} and attempt.get("status") != "EXITED":
        execution = "RUNNING"
    elif status in {"STARTING", "RUNNING"}:
        execution = "EXITED"
    elif status in {"PAUSED"}:
        execution = "PAUSED"
    elif status in {"FAILED"} or failure:
        execution = "FAILED"
    elif status in {"COMPLETE"}:
        execution = "COMPLETE"
    elif status in {"PARTIAL"}:
        execution = "PARTIAL"
    elif status in {"BLOCKED"}:
        execution = "BLOCKED"
    elif status:
        execution = str(status)
    requested_goal = None
    if run and isinstance(run.get("config"), dict):
        requested_goal = run["config"].get("until") or "terminal"
    publication_state = "NONE"
    verified = [item for item in publications if item.verified]
    if verified:
        publication_state = "PUBLISHED"
    elif publications:
        publication_state = "UNVERIFIED"
    if status in {"RUNNING", "STARTING"} and publication_state == "NONE":
        publication_state = "PENDING"
    numerical = "UNMEASURED"
    residual = _load(workspace / "GLOBAL_RESIDUAL.json")
    if field:
        field_status = field.get("status")
        if field_status == "FIELD_READY":
            numerical = "RECORDED"
        elif field_status in {"PAUSED", "BLOCKED"}:
            numerical = "INCOMPLETE"
        if isinstance(residual, dict) and residual.get("global_converged") is True:
            numerical = "VERIFIED"
        elif isinstance(residual, dict) and residual.get("global_converged") is False:
            numerical = "NOT_CONVERGED"
    local = (field or {}).get("solver") or _load(workspace / "field" / "STATUS.json")
    if isinstance(local, dict):
        progress["field"] = {
            key: local.get(key)
            for key in (
                "nonconvergence_policy",
                "nonconverged_solves",
                "local_solves_converged",
                "solver",
                "failed_solve",
            )
        }
        progress["field"]["global_converged"] = (residual or {}).get("global_converged")
        if local.get("local_solves_converged") is False:
            numerical = "NOT_CONVERGED"
    return Observation(
        execution_state=execution,
        requested_goal=requested_goal,
        publication_state=publication_state,
        numerical_state=numerical,
        physical_review="UNVALIDATED",
        progress=progress,
        publications=publications,
        receipts={"run": run, "field": field, "failure": failure} if run or field or failure else {},
        reason=(failure or {}).get("error") if isinstance(failure, dict) else None,
    )
