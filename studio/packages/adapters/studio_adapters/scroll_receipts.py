"""Bind scroll inference to a completed plan and verify its committed tile inventory.

The API never executes scientific Python or unpacks worker arrays. Scientific
comparison is independent of this byte, frame and grid integrity check.
"""

import hashlib
import re
from pathlib import Path

from studio_contracts.digests import digest

from .base import Observation
from .module_receipts import _file_sha, _publication, _read
from .native import _parse_json

SCROLL_OPERATIONS = {"wf.scroll_plan", "wf.scroll_surface"}
MODEL_SHA = "812916b7b79d3755b71c7185bc6e80f5b454dcc01baed17cad4da55a0db8afb9"
RECIPE = "atlas-winding-scroll-reduced-v1"
SECTION = "winding-surface/PLAN.json"
MANIFEST = "winding-surface/winding_tiles.json"
INVALID = (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError)


def _document(root, name, kind, schema):
    raw = _read(root / name, 64 << 20)
    data = _parse_json(raw)
    if data["schema"] != schema:
        raise ValueError("unexpected scroll receipt schema")
    return data, _publication(name, raw, kind, schema)


def _plan(root, parameters):
    if root.is_symlink() or (root / "winding-surface").is_symlink():
        raise ValueError("invalid scroll output")
    plan, receipt = _document(root, "TILES.json", "scroll_plan", "winding-scroll-plan-v1")
    ct, grid = plan["ct"], plan["grid"]
    ratio = grid["ratio"]
    winding = parameters.get("surface_model") == "winding-surface"
    needs_windows = (
        winding and not parameters.get("winding_tiles") and parameters.get("winding_inference", "scroll") == "scroll"
    )
    if not (
        ct["source"] == parameters["source"]
        and re.fullmatch("[0-9a-f]{64}", ct["identity_sha256"])
        and type(ratio) is int
        and ratio > 0
        and ct["level_spacing_um"] > 0
        and grid["spacing_um"] == ratio * ct["level_spacing_um"]
        and isinstance(plan["tiles"], list)
        and plan["tiles"]
        and plan.get("surface_model", "lasagna") == ("winding-surface" if winding else "lasagna")
        and ("winding_surface" in plan) == needs_windows
    ):
        raise ValueError("invalid scroll plan")
    identity = {"plan_sha256": receipt.sha256}
    if not needs_windows:
        return identity, [receipt], None
    windows, publication = _document(root, SECTION, "scroll_windows", "winding-surface-scroll-v1")
    if not (
        windows["recipe"] == RECIPE
        and windows["ratio"] == ratio
        and windows["voxel_spacing_um"] == ct["level_spacing_um"]
        and windows["model_path"] == parameters.get("winding_model_path")
        and re.fullmatch("[0-9a-f]{64}", windows["frame"])
        and len(windows["origin_xyz"]) == 3
        and isinstance(windows["windows"], list)
        and windows["windows"]
        and plan["winding_surface"] == {"plan": SECTION, "manifest": MANIFEST, "windows": len(windows["windows"])}
    ):
        raise ValueError("invalid scroll window inventory")
    seen = set()
    for window in windows["windows"]:
        name, lo, shape = window["id"], window["lo_zyx"], window["shape_zyx"]
        if not (
            re.fullmatch(r"w[0-9]{4,}_[0-9]{4,}_[0-9]{4,}", name)
            and name not in seen
            and len(lo) == len(shape) == 3
            and all(type(n) is int and n > 0 for n in shape)
            and all(type(n) is int and n >= 0 for n in lo)
        ):
            raise ValueError("unsafe or duplicate scroll window")
        seen.add(name)
    identity["windows_sha256"] = publication.sha256
    return identity, [receipt, publication], windows


def verify_scroll_plan(root, parameters, expected):
    """Reject a stale or unbound CT/model plan before running the worker."""
    try:
        identity, _, section = _plan(root, parameters)
        if section is not None and expected == identity:
            return identity
    except INVALID:
        pass
    raise ValueError("scroll inference requires its original, published whole-scroll plan")


def scroll_gpus(parameters):
    """Keep CPU or an explicit CUDA device local to the worker's visible devices."""
    device = parameters.get("device", "cuda")
    if device in {"auto", "cuda"}:
        return None
    if device == "cpu":
        return ""
    if re.fullmatch(r"cuda:[0-9]+", device):
        return device.split(":")[1]
    raise ValueError("unsupported scroll inference device")


def _surface(root, section, plans, parameters):
    gpus = scroll_gpus(parameters)
    expected_device = "cpu" if gpus == "" else "cuda"

    manifest, receipt = _document(root, MANIFEST, "scroll_surface", "winding-tiles-v1")
    proof, publication = _document(
        root, "winding-surface/winding_receipt.json", "scroll_inference", "winding-python-receipt-v2"
    )
    identity = proof["identity"]
    if not (
        identity["schema"] == "winding-python-run-v2"
        and identity["plan_sha256"] == plans["windows_sha256"]
        and identity["tiles_plan_sha256"] == plans["plan_sha256"]
        and identity["checkpoint_sha256"] == MODEL_SHA
        and identity["volume_sha256"] == section["frame"]
        and re.fullmatch("[0-9a-f]{64}", identity["implementation_sha256"])
        and re.fullmatch("[0-9a-f]{64}", identity["interpreter_sha256"])
        and proof["manifest_sha256"] == receipt.sha256
    ):
        raise ValueError("scroll inference does not match the plan")
    records = hashlib.sha256()
    run_sha = digest(identity)
    ratio, voxel = section["ratio"], section["voxel_spacing_um"]
    windows, tiles, signs = section["windows"], manifest["tiles"], manifest["tile_signs"]
    folder = root / "winding-surface"
    if not (
        not (folder / "tiles").is_symlink()
        and manifest["model"] == RECIPE
        and manifest["checkpoint_sha256"] == MODEL_SHA
        and manifest["frame"] == section["frame"]
        and manifest["spacing_xyz"] == [voxel * ratio] * 3
        and manifest["voxel_um"] == voxel * ratio
        and len(tiles) == len(windows) == len(signs)
        and all(type(s) is int and abs(s) == 1 for s in signs)
    ):
        raise ValueError("invalid scroll surface manifest")
    for tile, window in zip(tiles, windows, strict=True):
        name, lo, shape = window["id"], window["lo_zyx"], window["shape_zyx"]
        path = f"tiles/{name}.npz"
        raw = _read(folder / f"tiles/{name}.json", 65536)
        records.update(hashlib.sha256(raw).hexdigest().encode())
        sidecar = _parse_json(raw)
        if not (
            tile["id"] == name
            and tile["path"] == path
            and tile["shape_zyx"] == [-(-n // ratio) for n in shape]
            and tile["origin_xyz"] == [v + n * voxel for v, n in zip(section["origin_xyz"], reversed(lo), strict=True)]
            and sidecar["id"] == name
            and sidecar["schema"] == "winding-python-window-v2"
            and sidecar["run_sha256"] == run_sha
            and sidecar["profile"]["device"] in {"cpu", "cuda"}
            and (parameters.get("device") == "auto" or sidecar["profile"]["device"] == expected_device)
            and (not gpus or sidecar["profile"]["visible_devices"] == gpus)
            and sidecar["lo_zyx"] == lo
            and sidecar["shape_zyx"] == shape
            and re.fullmatch("[0-9a-f]{64}", sidecar["ct_sha256"])
            and tile["sha256"] == sidecar["sha256"] == _file_sha(folder / path)
        ):
            raise ValueError("scroll tile does not match the plan")
    if (
        records.hexdigest() != proof["records_sha256"]
        or _file_sha(root / MANIFEST) != receipt.sha256
        or _file_sha(root / publication.relative_path) != publication.sha256
    ):
        raise ValueError("scroll publication changed")
    return [receipt, publication]


def observe_scroll(root: Path, operation: str, attempt: dict) -> Observation:
    try:
        if attempt.get("exit_code") != 0 or attempt.get("killed") or (root / "FAILED.json").exists():
            raise ValueError("scroll attempt did not succeed")
        identity, publications, section = _plan(root, attempt["parameters"])
        receipts = {"scroll_plan": identity}
        if operation == "wf.scroll_surface":
            if section is None or attempt["scroll_plan"] != identity:
                raise ValueError("plan changed")
            publications = _surface(root, section, identity, attempt["parameters"])
            verify_scroll_plan(root, attempt["parameters"], identity)
            receipts["scroll_surface"] = {
                "manifest_sha256": publications[0].sha256,
                "receipt_sha256": publications[1].sha256,
                "tiles": len(section["windows"]),
            }
        return Observation("COMPLETE", operation, "PUBLISHED", "UNMEASURED", "UNVALIDATED", {}, publications, receipts)
    except INVALID:
        return Observation(
            "FAILED",
            operation,
            "UNVERIFIED",
            "UNMEASURED",
            "UNVALIDATED",
            {},
            [],
            {},
            "missing or invalid scroll product",
        )
