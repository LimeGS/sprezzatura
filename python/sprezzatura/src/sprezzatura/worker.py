"""Private local queue client for the isolated C++ workflow worker (v1)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys
import threading
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal, get_args

from ._queue_catalogue import (
    CATALOGUE_SHA256,
    INLINE_TYPES,
    PROJECT_FILES,
    ROUTES,
    Operation,
)


class QueueError(Exception):
    """Stable diagnostic code for a refused request or unverifiable result."""

    def __init__(self, code: str, message: str, field_path: str | None = None):
        self.code = code
        self.field_path = field_path
        super().__init__(message)


def invalid(message: str, field_path: str | None = None) -> QueueError:
    return QueueError("ENGINE_INPUT", message, field_path)


INFERENCE = ("infer", "infer-tiles", "fibres", "winding")
VOLUME_SOURCE_OPS = (
    "extract-sheet",
    "fibres",
    "winding",
    "calibrate-spiral",
    "audit-surface",
)
PREDICTION_PINS = ("provider_sha256", "checkpoint_sha256", "precision_profile_sha256")
SURFACE_PINS = ("surface_cuda_sha256", "cudss_sha256")
LOG_LEVELS = {"DEBUG": 0, "INFO": 1, "WARN": 2, "ERROR": 3, "CRITICAL": 4}
_PUBLIC_STAGES = frozenset(
    {
        "prepare",
        "field",
        "mesh",
        "flatten",
        "render",
        "sweeps",
        "windows",
        "fetch",
        "extract-sheet",
        "reconstruct",
        "benchmark",
        "calibration",
        "audit",
        "surfaces",
        "fibres",
        "winding",
        "multi-turn",
        "calibrate-spiral",
        "correct-field",
        "audit-surface",
        "spiral-quality",
        "splice-turns",
        "extract-range",
        "join-ranges",
        "cut-range",
        "recover-field",
        "decimate-obj",
        "cut-handles",
        "build-pyramid",
    }
)


def capabilities() -> list[dict]:
    """Return only workflows admitted by the private queue contract."""
    return [
        {
            "invocation": name,
            "summary": ROUTES[name]["summary"],
            "budget": budget(name),
            "stages": "until" in ROUTES[name]["options"],
            "resume": "resume" in ROUTES[name],
            "resume_stages": "resume" in ROUTES[name]
            and "until" in ROUTES[ROUTES[name]["resume"]]["options"],
            "keep_sweeps": "keep-sweeps" in ROUTES[name]["options"],
            "verify": "verify" in ROUTES[name],
            "requires_provider": name in INFERENCE,
            "inline_options": INLINE_TYPES.copy() if name in ("run", "plan") else None,
            "input_fields": list(PROJECT_FILES[name]["inputs"])
            if name in PROJECT_FILES
            else None,
        }
        for name in get_args(Operation)
    ]


def budget(op: str) -> str | None:
    return next(
        (key for key in ("iterations", "sweeps") if key in ROUTES[op]["options"]), None
    )


@dataclass(frozen=True)
class Controls:
    iterations: int | None = None
    until: str | None = None
    chunk: int | None = None
    keep_sweeps: int | None = None

    def arguments(self, op: str) -> list[str]:
        args = []
        if op not in ROUTES:
            raise invalid("Unknown queue operation")
        if self.until is not None:
            if "until" not in ROUTES[op]["options"] or self.until not in (
                "prepare",
                "field",
                "mesh",
                "flatten",
                "render",
            ):
                raise invalid("A stage requires a workflow")
            args.extend(["--until", self.until])
        if self.iterations is not None:
            flag = budget(op)
            if (
                not flag
                or type(self.iterations) is not int
                or not 0 <= self.iterations <= 1_000_000
            ):
                raise invalid("Invalid iteration budget for this operation")
            args.extend(["--" + flag, str(self.iterations)])
        if self.chunk is not None:
            if (
                not op.endswith("verify")
                or type(self.chunk) is not int
                or not 1 <= self.chunk <= 65536
            ):
                raise invalid("A chunk requires verification")
            args.extend(["--chunk", str(self.chunk)])
        if self.keep_sweeps is not None:
            if (
                "keep-sweeps" not in ROUTES[op]["options"]
                or type(self.keep_sweeps) is not int
                or not 1 <= self.keep_sweeps <= 2**53 - 1
            ):
                raise invalid("Invalid sweep retention for this operation")
            args.extend(["--keep-sweeps", str(self.keep_sweeps)])
        return args


def _input_root(name: str) -> str:
    if (
        not isinstance(name, str)
        or "\0" in name
        or any(part in ("", ".", "..") for part in name.split("/"))
    ):
        raise invalid("Expected a relative project input")
    root = name.partition("/")[0]
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,131}", root) or root.lower() in (
        "recipe.json",
        "source.json",
        "product.events.jsonl",
        "product",
        "stop",
    ):
        raise invalid("Expected an input revision name")
    return root


def _inline_options(recipe: dict) -> dict:
    """Check the envelope. Only the native worker reads the CT and expands it."""
    if (
        not {"source", "voxel-um", "sheet-step", "frame", "calibration"}
        <= recipe.keys()
    ):
        raise invalid("Missing inline CT, spacing, sheet step, frame or calibration")
    surface_only = {
        "pitch-um",
        "flattening",
        "extractor",
        "sheet-lock",
        "slab-cells",
        "surface-cuda",
        "surface-precision",
        "cudss",
        "tiff-compression-level",
    }
    if surface_only.intersection(recipe) and "level" not in recipe:
        raise invalid("Surface options require a level")
    if "fibres-geometry" in recipe and "fibres" not in recipe:
        raise invalid("Fibre geometry requires fibres")
    for key, value in recipe.items():
        if key == "schema":
            continue
        kind = INLINE_TYPES.get(key)
        if kind == "flag":
            if type(value) is not bool:
                raise invalid("Invalid inline flag")
        elif kind in ("path", "string"):
            if (
                not isinstance(value, str)
                or not value
                or value.startswith("--")
                or "\0" in value
            ):
                raise invalid("Invalid inline string")
            if kind == "path":
                _input_root(value)
        elif kind == "integer":
            if type(value) is not int or not 0 <= value < 2**64:
                raise invalid("Invalid inline integer")
        elif kind != "number" or type(value) not in (int, float):
            raise invalid("Unknown inline option or invalid number")
    surface = dict(recipe)
    if "surface-cuda" in recipe:
        surface["surface_cuda"] = recipe["surface-cuda"]
    if "surface-precision" in recipe:
        surface["surface_precision"] = recipe["surface-precision"]
    return {
        "ct": recipe["source"],
        "solver": recipe,
        "surface": surface,
    }


def _workflow_controls(recipe: dict, controls: Controls) -> None:
    solver = recipe.get("solver", {})
    imported = {"field", "mesh", "tifxyz", "merge"}.intersection(recipe)
    if controls.chunk is not None and imported:
        raise invalid("Streamed verification requires a solved grid")
    session = (
        recipe.get("schema") == "winding-field-run-v1"
        or solver.get("mode") == "session"
    )
    if controls.iterations is not None and not session:
        raise invalid("Absolute iteration budget requires a CPU session")
    if controls.until is None:
        return
    surface = recipe.get("surface", {})
    if not isinstance(surface, dict):
        raise invalid("Expected a surface object")
    stages = set()
    if not imported:
        stages.add("prepare")
    if not {"mesh", "tifxyz"}.intersection(recipe) and not (
        "field" in recipe and "slab_cells" in surface
    ):
        stages.add("field")
    if "mesh" in recipe or "level" in surface:
        stages.update(("mesh", "flatten"))
        if "ct" in recipe:
            stages.add("render")
    elif "tifxyz" in recipe:
        stages.add("render")
    if controls.until not in stages:
        raise invalid("Stage is not in the selected route")


def _rows_options(recipe: dict) -> None:
    action = recipe.get("action")
    advance = action in ("solve", "resume", "resume-to")
    existing = action in ("resume", "resume-to", "restart", "verify", "snapshot")
    required = {"schema", "action", "input"}
    options = {"spill_rows", "amg", "block_size", "workers", "coarse_factor"}
    if advance:
        required.add("iterations")
        options.add("events")
    if existing:
        required.add("session")
    if action == "restart":
        required.add("generation")
    if action == "seed":
        required.add("seed")
    if (
        recipe.get("schema") != "wfrows-v1"
        or not (
            advance
            or existing
            or action in ("inspect", "plan", "schedule", "canonical", "seed")
        )
        or not required <= recipe.keys() <= required | options
        or any(not isinstance(recipe[k], str) for k in required - {"iterations"})
        or any(
            type(recipe[k]) is not bool
            for k in ("spill_rows", "amg", "events")
            if k in recipe
        )
        or any(
            type(recipe[k]) is not int or not low <= recipe[k] <= high
            for k, low, high in (
                ("iterations", 0, 1_000_000),
                ("workers", 1, 32),
                ("block_size", 1, 1 << 24),
                ("coarse_factor", 2, 65536),
            )
            if k in recipe
        )
        or (
            action == "restart"
            and not re.fullmatch("[0-9a-f]{64}", recipe["generation"])
        )
        or (recipe.get("amg") and (recipe.get("spill_rows") or "block_size" in recipe))
        or (
            ("coarse_factor" in recipe or "workers" in recipe or action == "schedule")
            and "block_size" not in recipe
        )
    ):
        raise invalid("Invalid wfrows-v1 action or settings")


def _geometry_inputs(operation: str, recipe: dict, spec: dict) -> set[str]:
    fields = spec["geometry"]
    required = {key for key in fields if not key.endswith("?")}
    allowed = {key.removesuffix("?") for key in fields}
    if (
        recipe.get("schema") != operation + "-v1"
        or not required <= recipe.keys() - {"schema"} <= allowed
    ):
        raise invalid("Invalid geometry schema or options")

    def unsigned(value):
        return type(value) is int and 0 <= value < 2**64

    def triple(value, valid):
        return isinstance(value, list) and len(value) == 3 and all(map(valid, value))

    def number(value):
        return type(value) in (int, float) and abs(value) <= sys.float_info.max

    def strings(value):
        return isinstance(value, list) and all(isinstance(v, str) for v in value)

    for key, value in recipe.items():
        if key.endswith("_zyx") and not triple(value, unsigned):
            raise invalid("Expected three unsigned ZYX indices")
        if key in ("shape_zyx", "chunk_zyx") and not all(value):
            raise invalid("Expected positive dimensions")
        if key.endswith("_xyz") and not triple(value, number):
            raise invalid("Expected three finite XYZ coordinates")
        if key == "spacing_xyz" and min(value) <= 0:
            raise invalid("Expected positive spacing")
        if key == "voxel_um" and (not number(value) or value <= 0):
            raise invalid("Expected a positive voxel size")
        if key == "umbilicus" and (
            not isinstance(value, list) or not all(triple(p, number) for p in value)
        ):
            raise invalid("Expected a list of XYZ points")
        if key == "directories" and not strings(value):
            raise invalid("Expected chart labels")
        if key == "owners" and (
            not isinstance(value, list) or not all(map(unsigned, value))
        ):
            raise invalid("Expected face owners")
        if key == "margin" and not unsigned(value):
            raise invalid("Expected a voxel margin")
        if key == "batch" and (not unsigned(value) or not 1 <= value <= 65536):
            raise invalid("Expected 1..65536 triangles per batch")
        if key == "receipt_sha256" and (
            not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
        ):
            raise invalid("Expected a receipt SHA-256")
    if "tiles" not in recipe:
        return {_input_root(recipe[k]) for k in spec["inputs"] if k in recipe}
    tiles = recipe["tiles"]
    if not isinstance(tiles, list) or not tiles:
        raise invalid("Expected at least one tile")
    mesh = operation == "mesh-store"
    fields = {"mesh", "keys"} if mesh else {"offset_zyx", "probabilities", "support"}
    names = set()
    for tile in tiles:
        if (
            not isinstance(tile, dict)
            or set(tile) != fields
            or (mesh and not strings(tile["keys"]))
            or (not mesh and not triple(tile["offset_zyx"], unsigned))
        ):
            raise invalid("Invalid geometry tile")
        names.update(_input_root(tile[k]) for k in spec["inputs"])
    return names


def _relative_cache_dir(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.startswith("/")
        or "\0" in value
        or "//" in value
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise invalid("Expected a relative cache_dir inside workspace")
    return value


def _volume_online_requested(operation: str, recipe: dict) -> bool:
    if operation == "fetch-zarr":
        return bool(recipe.get("online", False))
    if operation not in VOLUME_SOURCE_OPS:
        return False
    owner = recipe.get("config", {}) if operation in ("fibres", "winding") else recipe
    if not isinstance(owner, dict):
        return False
    top_online = bool(owner.get("online", False))
    for key in PROJECT_FILES[operation]["inputs"]:
        val = owner.get(key)
        if (
            isinstance(val, dict)
            and "url" in val
            and bool(val.get("online", top_online))
        ):
            return True
    return top_online


def surface_plugin_pins(
    operation: str,
    recipe: dict,
    source: dict | None,
    *,
    surface_cuda_sha256: str | None = None,
    cudss_sha256: str | None = None,
) -> tuple[str | None, str | None]:
    """Validate GPU surface plugin / cuDSS requests and return required SHA-256 pins."""
    if recipe.get("schema") == "sprezzatura-inline-v1":
        recipe = _inline_options(recipe)
    need_surf: str | None = None
    need_cudss: str | None = None
    containers: list[tuple[dict, str]] = []
    for doc in (recipe, source):
        if not isinstance(doc, dict):
            continue
        containers.append((doc, ""))
        if isinstance(doc.get("surface"), dict):
            containers.append((doc["surface"], "surface."))
        if isinstance(doc.get("config"), dict):
            containers.append((doc["config"], "config."))
            if isinstance(doc["config"].get("surface"), dict):
                containers.append((doc["config"]["surface"], "config.surface."))
    for obj, prefix in containers:
        if "cudss" in obj:
            val = obj["cudss"]
            if not cudss_sha256:
                raise invalid(
                    "CUDA SLIM is disabled on this queue (surface.cudss)",
                    prefix + "cudss",
                )
            if not isinstance(val, str) or not re.fullmatch("[0-9a-f]{64}", val):
                raise invalid(
                    "Expected a lowercase SHA-256 digest for cudss", prefix + "cudss"
                )
            if val != cudss_sha256:
                raise invalid(
                    "CUDA SLIM plugin digest does not match authorized queue pin",
                    prefix + "cudss",
                )
            need_cudss = val
        if "surface_cuda" in obj:
            val = obj["surface_cuda"]
            if not surface_cuda_sha256:
                raise invalid(
                    "GPU surface plugin is disabled on this queue (surface_cuda)",
                    prefix + "surface_cuda",
                )
            if not isinstance(val, str) or not re.fullmatch("[0-9a-f]{64}", val):
                raise invalid(
                    "Expected a lowercase SHA-256 digest for surface_cuda",
                    prefix + "surface_cuda",
                )
            if val != surface_cuda_sha256:
                raise invalid(
                    "GPU surface plugin digest does not match authorized queue pin",
                    prefix + "surface_cuda",
                )
            need_surf = val
        flat = obj.get("flattening") or obj.get("flatten")
        if flat == "cuda-slim" and not need_cudss and not need_surf:
            if not cudss_sha256 and not surface_cuda_sha256:
                raise invalid(
                    "CUDA SLIM is disabled on this queue (surface.cudss)",
                    prefix + "cudss",
                )
            raise invalid(
                "cuda-slim requires an authorized cudss or surface_cuda SHA-256 pin",
                prefix + "flattening",
            )
    return need_surf, need_cudss


def project_inputs(operation: str, recipe: dict) -> set[str] | None:
    """Return the exact revision roots for inline or terminal project operations."""
    if recipe.keys() & {"args", "argv", "output", "provider", "cuda_solver"}:
        raise invalid("Worker arguments, output and provider are managed by the queue")
    if recipe.get("schema") == "sprezzatura-inline-v1":
        return {
            _input_root(recipe[key])
            for key in ("source", "fibres", "fibres-geometry")
            if key in recipe
        }
    if operation not in PROJECT_FILES:
        return _terminal_inputs(operation, recipe)
    if "geometry" in PROJECT_FILES[operation]:
        return _geometry_inputs(operation, recipe, PROJECT_FILES[operation])
    if operation in ("demo", "doctor", "resources inspect") and recipe:
        raise invalid("Expected an empty recipe")
    if operation == "wfrows":
        _rows_options(recipe)
    if operation == "multi-turn" and (
        recipe.get("schema") != "sprezzatura-multi-turn-v1"
        or recipe.get("action")
        not in ("turn-maps", "track-3d", "ct-surfaces", "hybrid")
        or not isinstance(recipe.get("manifest"), str)
    ):
        raise invalid("Invalid sprezzatura-multi-turn-v1 configuration")
    if operation == "reconstruct" and (
        recipe.get("schema") != "sprezzatura-reconstruct-v1"
        or not isinstance(recipe.get("ct"), str)
        or type(recipe.get("voxel_um")) not in (int, float)
        or recipe["voxel_um"] <= 0
    ):
        raise invalid("Invalid sprezzatura-reconstruct-v1 configuration")
    if operation == "benchmark":
        seconds = recipe.get("seconds", 120.0)
        if (
            recipe.get("schema") != "sprezzatura-benchmark-v1"
            or recipe.get("mode", "synthetic") not in ("synthetic", "real")
            or type(seconds) not in (int, float)
            or not 0 < seconds <= 600
        ):
            raise invalid("Invalid sprezzatura-benchmark-v1 configuration")
    if operation == "fetch-zarr":
        online = recipe.get("online", False)
        if (
            type(online) is not bool
            or not isinstance(recipe.get("config"), dict)
            or set(recipe) - {"config", "online", "cache"}
            or ("cache" in recipe) == online
            or (not online and not isinstance(recipe["cache"], str))
        ):
            raise invalid("Bind a verified cache or explicitly request an online fetch")
        if online:
            return set()
    if operation in ("decimate-obj", "cut-handles", "build-pyramid"):
        required = {"component"} if operation == "build-pyramid" else {"input"}
        if operation == "decimate-obj":
            required.add("factor")
        optional = {"collar"} if operation == "cut-handles" else set()
        if not required <= recipe.keys() <= required | optional:
            raise invalid("Invalid project options")
    objects = [recipe]
    if operation in INFERENCE:
        stream = operation in ("fibres", "winding")
        required = {"checkpoint", "config"}
        if not stream:
            required.add("model")
        if operation == "winding":
            required.add("plan")
        optional = {"device", "precision_profile"} if stream else {"device"}
        models = (
            ("winding-surface", "sd2", "fibre-maps")
            if operation == "infer-tiles"
            else ("winding-surface", "sd2")
        )
        config = recipe.get("config")
        device = recipe.get("device", "cpu")
        if (
            not required <= recipe.keys() <= required | optional
            or not isinstance(config, dict)
            or not isinstance(config.get("ct"), (str, dict))
            or any(not isinstance(recipe[k], str) for k in recipe.keys() - {"config"})
            or (not stream and recipe["model"] not in models)
            or (not stream and "," in device)
            or not (
                (stream and device == "auto")
                or re.fullmatch(
                    r"(?:cpu|cuda:(?:0|[1-9][0-9]{0,8}))(?:,(?:cpu|cuda:(?:0|[1-9][0-9]{0,8}))){0,15}",
                    device,
                )
            )
        ):
            raise invalid("Invalid inference configuration, model or device")
        objects.extend((config, config.get("surface", {})))
    if operation in ("query-uvw", "export-uvw"):
        reference = recipe.get("reference")
        if not isinstance(reference, dict) or (
            "original" in reference
            and (
                operation != "export-uvw"
                or set(reference) != {"original"}
                or not isinstance(reference["original"], str)
                or "/" not in reference["original"]
            )
        ):
            raise invalid("Bind a reference mesh or a pinned map")
        objects.append(reference)
    if operation == "recover-field":
        objects.append(recipe.get("inputs", {}))
        solver = recipe.get("restart_solver", {})
        if not isinstance(solver, dict) or solver.get("device", "cpu") != "cpu":
            raise invalid("Expected CPU restart")
    if operation in ("spiral-quality", "splice-turns"):
        for key in ("turns", "patches"):
            entries = recipe.get(key, [])
            if not isinstance(entries, list):
                raise invalid("Expected a list of turn inputs")
            objects.extend(entries)
    is_vol_op = operation in VOLUME_SOURCE_OPS
    vol_owner = (
        recipe.get("config", {}) if operation in ("fibres", "winding") else recipe
    )
    top_online = False
    top_cache_dir = None
    if is_vol_op and isinstance(vol_owner, dict):
        if "online" in vol_owner:
            if type(vol_owner["online"]) is not bool:
                raise invalid("Expected boolean online setting")
            top_online = vol_owner["online"]
        if "cache_dir" in vol_owner:
            top_cache_dir = _relative_cache_dir(vol_owner["cache_dir"])
    names = set()
    has_remote_volume = False
    for item in objects:
        if not isinstance(item, dict):
            raise invalid("Expected an input object")
        for key in PROJECT_FILES[operation]["inputs"]:
            if key not in item:
                continue
            value = item[key]
            if key in ("c_parallel", "c_perp") and type(value) in (int, float):
                continue
            for entry in value if isinstance(value, list) else [value]:
                if is_vol_op and isinstance(entry, dict) and "url" in entry:
                    url = entry.get("url")
                    if not isinstance(url, str) or not url:
                        raise invalid("Expected a non-empty remote Zarr URL")
                    entry_online = entry.get("online", top_online)
                    if type(entry_online) is not bool:
                        raise invalid("Expected boolean online setting")
                    cache_dir = (
                        _relative_cache_dir(entry["cache_dir"])
                        if "cache_dir" in entry
                        else top_cache_dir
                    )
                    if not cache_dir:
                        raise invalid(
                            "Remote VolumeSource requires a relative cache_dir"
                        )
                    has_remote_volume = True
                    if not entry_online:
                        names.add(_input_root(cache_dir))
                    continue
                name = entry.get("path") if isinstance(entry, dict) else entry
                root = _input_root(name)
                if operation == "recover-tiles" and root == name:
                    raise invalid("Bind the complete tile project")
                names.add(root)
    if (
        PROJECT_FILES[operation]["inputs"]
        and not names
        and not has_remote_volume
        and operation != "benchmark"
    ):
        raise invalid("Missing input revisions")
    return names


def _terminal_inputs(operation: str, recipe: dict) -> set[str] | None:
    if operation == "scroll plan":
        return set()
    if operation in ("hash", "inspect", "verify-tifxyz"):
        if set(recipe) != {"source"}:
            raise invalid("Specify one registered source")
        return {_input_root(recipe["source"])}
    if operation == "classify-predicates":
        if (
            set(recipe) != {"schema", "mode", "rows"}
            or recipe["schema"] != "predicates-v1"
            or recipe["mode"] not in ("coverage", "orientation", "contact")
        ):
            raise invalid("Specify a predicates-v1 batch and mode")
        return {_input_root(recipe["rows"])}
    if operation == "orient-grid":
        ranges = recipe.get("column_ranges", [])
        if (
            set(recipe)
            - {
                "schema",
                "grid",
                "spiral_outward_sense",
                "z_direction_is_top_to_bottom",
                "left_handed_coordinates",
                "column_ranges",
            }
            or recipe.get("schema") != "grid-orientation-v1"
            or not isinstance(recipe.get("grid"), str)
            or recipe.get("spiral_outward_sense") not in ("CW", "ACW")
            or any(
                recipe.get(key) is not None and type(recipe[key]) is not bool
                for key in ("z_direction_is_top_to_bottom", "left_handed_coordinates")
            )
            or not isinstance(ranges, list)
            or any(
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(i) is not int for i in pair)
                or not 0 <= pair[0] <= pair[1] < 2**64
                for pair in ranges
            )
        ):
            raise invalid(
                "Specify a grid-orientation-v1 grid, sense and valid column ranges"
            )
        return {_input_root(recipe["grid"])}
    if operation == "scroll site":
        if (
            set(recipe) != {"schema", "renders", "title"}
            or recipe["schema"] != "scroll-site-v1"
            or not isinstance(recipe["title"], str)
        ):
            raise invalid("Specify scroll-site-v1 renders and title")
        return {_input_root(recipe["renders"])}
    if operation == "assemble-patches":
        charts = recipe.get("charts")
        scale = recipe.get("world_unit_um", 1)
        if (
            set(recipe) - {"schema", "charts", "world_unit_um"}
            or recipe.get("schema") != "patch-assembly-v1"
            or type(scale) not in (int, float)
            or not 0 < scale <= sys.float_info.max
            or not isinstance(charts, list)
            or not 1 <= len(charts) <= 256
            or any(
                not isinstance(chart, dict)
                or set(chart) != {"mesh", "source_ids"}
                or not isinstance(chart["mesh"], str)
                or not isinstance(chart["source_ids"], list)
                or any(
                    type(i) is not int or not 0 <= i < 2**64
                    for i in chart["source_ids"]
                )
                for chart in charts
            )
        ):
            raise invalid("Expected patch-assembly-v1 charts with original vertex IDs")
        return {_input_root(chart["mesh"]) for chart in charts}
    if operation == "consensus":
        required = {"schema", "field", "constraints"}
        if recipe.get(
            "schema"
        ) != "consensus-v1" or not required <= recipe.keys() <= required | {
            "center_weights"
        }:
            raise invalid(
                "Expected a consensus-v1 field, constraints and optional center_weights"
            )
        return {_input_root(value) for key, value in recipe.items() if key != "schema"}
    return None


def validate(
    operation: Operation,
    recipe: dict,
    source: dict | None,
    controls: Controls,
    *,
    surface_cuda_sha256: str | None = None,
    cudss_sha256: str | None = None,
) -> bool:
    """Check the submission envelope and return whether a CUDA pin is required."""
    if operation not in get_args(Operation):
        raise invalid("Unknown start operation")
    controls.arguments(operation)
    project_inputs(operation, recipe)
    surface_plugin_pins(
        operation,
        recipe,
        source,
        surface_cuda_sha256=surface_cuda_sha256,
        cudss_sha256=cudss_sha256,
    )
    if recipe.get("schema") == "sprezzatura-inline-v1":
        if operation not in ("run", "plan"):
            raise invalid("Inline options require run or plan")
        recipe = _inline_options(recipe)
    if operation == "prepared build":
        observations = recipe.get("observations")
        if not isinstance(observations, dict) or set(observations) != {
            "target",
            "weights",
            "observed",
        }:
            raise invalid("Prepared build requires target, weights and observed")
    if operation == "scroll merge":
        merge = recipe.get("merge")
        tiles = merge.get("tiles") if isinstance(merge, dict) else None
        if not isinstance(tiles, list) or not tiles:
            raise invalid("Scroll merge requires a nonempty merge.tiles list")
    if (operation == "scroll run") != (source is not None):
        raise invalid("Supply a source recipe only for scroll run")
    if source is not None and recipe.get("source") != "source.json":
        raise invalid("The volume source must be source.json")
    sweep = operation in ("scroll prepare", "scroll solve", "scroll run")
    for document, field in (
        (recipe, "solver"),
        (source, "solver"),
        (recipe if operation == "scroll tiles" else None, "refinement_solver"),
    ):
        if document is None:
            continue
        if field not in document:
            continue
        settings = document[field]
        if not isinstance(settings, dict):
            raise invalid("Expected a solver object")
        if document is source and settings.get("device", "cpu") != "cpu":
            raise invalid("The volume source requires a CPU solver")
        if field == "refinement_solver" and settings.get("device", "cpu") != "cpu":
            raise invalid("Tile refinement requires a CPU solver")
        for key in (
            "maxiter",
            "workers",
            "outer_iterations",
            "local_maxiter",
            "block_size",
            "chunk",
            "halo",
            "direct_coarse_limit",
            "reserve_bytes",
            "coarse_factor",
        ):
            if key in settings and (
                type(settings[key]) is not int or not 0 <= settings[key] < 2**64
            ):
                raise invalid(
                    f"Expected an unsigned integer for {field}.{key}", f"{field}.{key}"
                )
        if not 1 <= settings.get("workers", 1) <= (8 if sweep else 32):
            raise invalid("Invalid solver worker count")
        if not sweep and settings.get("method") == "schwarz":
            chunk = settings.get("chunk", 32)
            grid = document.get("grid")
            shape = grid.get("shape_zyx") if isinstance(grid, dict) else None
            if (
                not chunk
                or settings.get("coarse_factor") == 1
                or settings.get("coarse_kind", "trilinear")
                not in ("trilinear", "aggregation")
                or settings.get("preconditioner") == "spectral"
                or settings.get("mode", "resident") != "resident"
                or settings.get("dtype", "float64") != "float64"
                or {
                    "constraints",
                    "reference",
                    "afv",
                    "qual",
                    "fibre_pairs",
                }.intersection(document)
                or (
                    settings.get("halo") == 0
                    and (
                        not isinstance(shape, list)
                        or len(shape) != 3
                        or any(type(n) is not int or not 1 <= n <= chunk for n in shape)
                    )
                )
            ):
                raise invalid("Incompatible Schwarz solver settings")
        if settings.get("maxiter", 0) > 1_000_000:
            raise invalid(
                f"Invalid iteration budget for {field}.maxiter", f"{field}.maxiter"
            )
        if not 1 <= settings.get("outer_iterations", 1) <= 1_000_000:
            raise invalid(
                f"Invalid iteration budget for {field}.outer_iterations",
                f"{field}.outer_iterations",
            )
        if sweep and not 1 <= settings.get("local_maxiter", 1) <= 1_000_000:
            raise invalid(
                f"Invalid iteration budget for {field}.local_maxiter",
                f"{field}.local_maxiter",
            )
        if sweep and (
            settings.get("halo", 1) != 1
            or not 1 <= settings.get("chunk", 1) <= 64 << 20
        ):
            raise invalid("Invalid sweep halo or chunk")
    solver = recipe.get("solver")
    if operation in ("run", "prepared build"):
        _workflow_controls(recipe, controls)
    if operation in ("reconstruct", "benchmark"):
        sdev = recipe.get("solver_device", "cpu")
        if sdev == "cuda:0":
            return True
        if sdev != "cpu":
            raise invalid("Expected solver_device cpu or cuda:0")
        return False
    cuda = isinstance(solver, dict) and solver.get("device", "cpu") != "cpu"
    if cuda and (
        operation != "run"
        or solver.get("device") != "cuda:0"
        or solver.get("mode") != "resident"
        or solver.get("method", "pcg") != "pcg"
        or solver.get("dtype", "float64") != "float64"
        or solver.get("preconditioner", "jacobi") not in ("jacobi", "geometric")
    ):
        raise invalid(
            "CUDA requires run with resident FP64 Jacobi or geometric PCG on cuda:0"
        )
    return cuda


PRODUCTS = {
    "mesh.obj": "mesh/data/mesh.obj",
    "field.npy": "field/data/field.npy",
    "inner_history.npy": "field/data/inner_history.npy",
    "observed.npy": "prepare/data/observed.npy",
    "uv.obj": "flatten/data/uv.obj",
    "xyz.npy": "flatten/data/xyz.npy",
    "mask.npy": "flatten/data/mask.npy",
    "normals.npy": "flatten/data/normals.npy",
    "target.npy": "prepare/data/target.npy",
    "weights.npy": "prepare/data/weights.npy",
    "map_support.npy": "prepare/data/map_support.npy",
    "parent.npy": "flatten/data/parent.npy",
}
_ALIASES = {path: name for name, path in PRODUCTS.items()}
_TIFXYZ = r"tifxyz/(((normal-)?[xyz]|mask|layers/[0-9]{4}(-mask)?)\.tif|(meta|VERIFIED)\.json)"


def _product_name(operation: str, path: str) -> str:
    """Validate the worker's allowlist again before exposing any file."""
    if "resume" not in ROUTES[operation]:
        if (
            operation in PROJECT_FILES
            and path.startswith("data/")
            and re.fullmatch(PROJECT_FILES[operation]["products"], path[5:])
        ):
            return path.replace("/", "~")
        if operation == "consensus" and path == "residual.npy":
            return path
        if operation == "classify-predicates" and path == "codes.npy":
            return path
        if operation == "orient-grid" and path == "grid.npy":
            return path
        if operation == "assemble-patches" and re.fullmatch(
            r"assembly\.json|chart-[0-9]+\.obj", path
        ):
            return path
        if operation == "scroll site" and re.fullmatch(
            r"site/(index\.html|levels\.json|dzi/[0-9]+/(w\.dzi|w_files/[0-9]+/[0-9]+_[0-9]+\.png))",
            path,
        ):
            return path.replace("/", "~")
        raise ValueError("unexpected evaluation product")
    stage = path
    volume = operation == "scroll run"
    if volume:
        stage = path.removeprefix("products/")
    if operation in ("scroll prepare", "scroll solve", "scroll run"):
        prep = "prepare/" if volume else ""
        solve = "solve/" if volume else ""
        if operation != "scroll solve" and re.fullmatch(
            prep + r"complete/(target|weights|observed)\.npy", path
        ):
            return path.replace("/", "~")
        if operation != "scroll prepare" and re.fullmatch(
            solve + r"sweep-[0-9]+/field\.npy", path
        ):
            return path.replace("/", "~")
        if not volume or stage == path:
            raise ValueError("unexpected grid product")
    if operation == "scroll tiles":
        prefix = re.match(
            r"(merged|refined|tile-[0-9]{3,}-[0-9]{3,}-[0-9]{3,})/", stage
        )
    elif operation == "sheets" or volume:
        if re.fullmatch(r"complete/stitched/(mesh\.obj|" + _TIFXYZ + ")", stage):
            return path.replace("/", "~")
        prefix = re.match(r"(source|sheet-[0-9]{4,})/", stage)
    else:
        prefix = None
    if prefix:
        stage = stage[prefix.end() :]
    elif operation in ("sheets", "scroll tiles"):
        raise ValueError("missing product workspace")
    if (
        stage not in _ALIASES
        and stage != "field/data/observed.npy"
        and not re.fullmatch("render/data/" + _TIFXYZ, stage)
    ):
        raise ValueError("unexpected stage product")
    return _ALIASES.get(path, path.replace("/", "~"))


def _product_stage(operation: str, path: str) -> str:
    if operation in ("extract-range", "join-ranges"):
        return operation
    if "/data/" in path:
        return path.partition("/data/")[0].rsplit("/", 1)[-1]
    if "complete/stitched/" in path:
        return "stitch"
    if operation in ("scroll prepare", "scroll solve", "scroll run"):
        return "solve" if "sweep-" in path else "prepare"
    return operation


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def decode_json(raw: bytes, *, receipt: bool = False):
    """Decode UTF-8 before duplicate keys or negative integer zero can be lost."""

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON member")
        return result

    def finite(token):
        if len(token) > 256:
            raise ValueError("JSON number too long")
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
        if value == 0 and re.search("[1-9]", token.lower().partition("e")[0]):
            raise ValueError("JSON number underflow")
        return value

    def integer(token):
        if len(token) > 256:
            raise ValueError("JSON number too long")
        if token == "-0" and not receipt:
            raise ValueError("negative integer zero")
        return int(token)

    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=unique,
        parse_int=integer,
        parse_float=finite,
        parse_constant=finite,
    )


def _record(raw: bytes) -> dict:
    record = decode_json(raw, receipt=True)
    if not isinstance(record, dict):
        raise TypeError("expected a JSON object")
    return record


def encode(value) -> bytes:
    try:
        data = json.dumps(
            value, allow_nan=False, ensure_ascii=False, separators=(",", ":")
        ).encode()
    except (RecursionError, ValueError) as exc:
        raise invalid("Invalid native JSON") from exc
    if len(data) > 1 << 20:
        raise invalid("Native JSON exceeds 1 MiB")
    return data


def private(path: Path) -> Path:
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise QueueError("ENGINE_ROOT", "Expected an owned private queue directory")
    return path


def sync_dir(folder: Path):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path: Path, data: bytes):
    stream = path.open("xb")
    try:
        with stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _publish(source: Path, target: Path) -> None:
    """Publish one single-link file with the same exclusion as the consumer."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(target)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rc = libc.renameat2(-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rc = libc.renamex_np(src, dst, 4)  # RENAME_EXCL
    else:
        raise QueueError("ENGINE_ROOT", "Exclusive rename unavailable")
    if rc:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target)


def read_bytes(path: Path) -> bytes:
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise QueueError("ENGINE_RECEIPT", "Expected a private regular file")
    with path.open("rb") as stream:
        data = stream.read((16 << 20) + 1)
    if len(data) > 16 << 20:
        raise QueueError("ENGINE_RECEIPT", "Receipt too large")
    return data


_verified_products: deque[tuple] = deque(maxlen=128)


def _identity(stream: BinaryIO) -> tuple:
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _diagnostic(result: dict) -> dict[str, str]:
    # Native messages can contain absolute paths and user-controlled input.
    if result.get("verification_refused") is True:
        if result["error"] == "worker: workspace digest mismatch":
            return {
                "category": "manifest_mismatch",
                "field": "manifest_sha256",
                "hint": "Ask the operator to restore the verified manifest before retrying.",
            }
        return {
            "category": "verification_refused",
            "field": "chunk",
            "hint": "Retry without a chunk override for resident verification.",
        }
    if result["status"] == "RECONCILIATION_REQUIRED":
        return {
            "category": "interrupted",
            "field": "attempt_id",
            "hint": "Ask the operator to inspect the claim before retrying.",
        }
    message = result["error"].lower()
    if message.startswith("field failed convergence or independent verification:"):
        return {
            "category": "convergence",
            "field": "solver",
            "hint": "Check solver settings and the independent residual before retrying.",
        }
    # Publish only known names. Never echo arbitrary paths from the native error.
    if message == "ct differs from original reference":
        return {
            "category": "input",
            "field": "ct",
            "hint": "Match the CT level, origin and spacing to the Original reference.",
        }
    missing = re.fullmatch(
        r"missing JSON member ([a-zA-Z_][a-zA-Z_0-9]{0,63})", result["error"]
    )
    if missing:
        return {
            "category": "input",
            "field": missing[1],
            "hint": "Missing JSON member.",
        }
    if result["error"] in {
        "expected JSON array",
        "expected JSON number",
        "expected JSON string",
        "expected nonnegative integer",
        "expected JSON object",
        "expected JSON boolean",
        "expected JSON integer",
        "tile canvas or format mismatch",
        "no supported samples on even chains or verified patches",
        "missing Lasagna inputs",
        "invalid checkpoint recipe",
        "recover-field: historical input inventory differs",
        "invalid tile recipe",
        "expected mesh or SHA-256 pinned Original map",
        "invalid AFV export schema",
        "unexpected record fields",
        "NO_GAIN cannot be applied without allow_no_gain",
        "cannot open historical lock",
        "recover-field: unfinished sweep requires committed_seed",
        "spiral calibration: slab_um too large for two planes",
        "no lattice cell with eight supported corners",
        "invalid source index",
        "invalid fibre identity",
        "unknown development id",
        "invalid number of splice inputs",
        "surface audit: projection error exceeds sheet tolerance",
        "surface audit: insufficient observed field support",
        "spiral calibration: fibres_geometry needs fibres_afv",
        "spiral calibration: invalid pitch interval",
        "correction settings must be positive",
        "fibres_geometry requires fibres_afv",
        "missing fit support mask",
        "fetch receipt mismatch",
        "incomplete chunk inventory",
    }:
        return {"category": "input", "field": "recipe", "hint": result["error"]}
    if message in {
        "surface.width must be at least 2",
        "surface.height must be at least 2",
        "surface.pitch_um conflicts with pixel dimensions",
        "surface.width times surface.height exceeds raster limit",
    }:
        return {"category": "input", "field": message.split()[0], "hint": message}
    if message == "expected pages array":
        return {"category": "input", "field": "pages", "hint": message}
    if message in {
        "count: expected nonnegative integer",
        "count: missing json member count",
    }:
        return {"category": "input", "field": "count", "hint": result["error"]}
    for token, field in (
        ("expected afv path", "fibres.afv"),
        ("expected geometry path", "fibres.geometry"),
        ("unsupported preparation input: geometry", "fibres.geometry"),
        ("ambiguous afv geometry", "fibres.geometry"),
        ("solver.dtype", "solver.dtype"),
        ("surface.width:", "surface.width"),
        ("surface.height:", "surface.height"),
        ("jump_guard_turns", "surface.jump_guard_turns"),
        ("max_sheet_fraction", "surface.max_sheet_fraction"),
        ("surface.level conflicts", "surface.level"),
    ):
        if token in message:
            return {
                "category": "input",
                "field": field,
                "hint": "Check this input field.",
            }
    page = re.match(r"invalid winding (pages\[[0-9]{1,3}\])", message)
    if page:
        return {"category": "input", "field": page[1], "hint": "Supply a page digest."}
    for token, field, hint in (
        (
            "csr",
            "constraints",
            "Check integer offsets and strictly increasing columns.",
        ),
        ("reference", "reference", "Supply both the reference and its weights."),
        ("afv", "fibres", "Check the AFV frame, source and pair limit."),
        ("solver", "solver", "Check the method, mode and precision."),
        ("digest", "inputs", "Check the pinned revisions and executable."),
    ):
        if token in message:
            return {"category": "input", "field": field, "hint": hint}
    return {
        "category": "failure",
        "field": "attempt_id",
        "hint": "Ask the operator to inspect the private diagnostic for this attempt.",
    }


def _sanitize_public_text(text: str, limit: int = 512) -> str:
    cleaned = re.sub(r"/(?:[A-Za-z0-9_.~+-]+/)+[A-Za-z0-9_.~+-]*", "<path>", text)
    cleaned = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in cleaned)
    return cleaned[:limit]


def _public_event(raw: bytes) -> dict:
    event = _record(raw)
    kind = event["event"]
    if kind not in (
        "run.start",
        "run.end",
        "stage.start",
        "stage.end",
        "progress",
        "log",
        "error",
        "warning",
        "heartbeat",
        "recovery",
        "recovered",
        "crash",
    ):
        kind = "other"
    public: dict[str, Any] = {"event": kind}
    stage = event.get("stage")
    if isinstance(stage, str) and stage in _PUBLIC_STAGES:
        public["stage"] = stage
    for key in ("seq", "done", "total", "exit_code"):
        if type(event.get(key)) is int:
            public[key] = event[key]
    for key in ("elapsed_s", "residual"):
        if type(event.get(key)) in (float, int):
            public[key] = event[key]
    ts = event.get("ts")
    if isinstance(ts, str) and 8 <= len(ts) <= 64:
        public["ts"] = ts
    level = event.get("level")
    if isinstance(level, str) and level in LOG_LEVELS:
        public["level"] = level
    component = event.get("component")
    if isinstance(component, str) and component:
        public["component"] = _sanitize_public_text(component, 64)
    # Never expose raw exception messages from error/crash events; use diagnostic instead.
    message = event.get("message")
    if kind == "log" and isinstance(message, str) and message:
        public["message"] = _sanitize_public_text(message, 512)
    return public


def _validate_page_bounds(cursor: int, limit: int, kind: str) -> None:
    if (
        type(limit) is not int
        or not 1 <= limit <= 100
        or type(cursor) is not int
        or not 0 <= cursor < 2**63
    ):
        raise invalid(f"Invalid {kind} cursor or limit")


@contextmanager
def _event_history_errors() -> Iterator[None]:
    try:
        yield
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RecursionError,
        AttributeError,
    ) as exc:
        raise QueueError("ENGINE_RECEIPT", "Invalid native event history") from exc


def _iter_public_events(
    stream: BinaryIO, *, terminal: bool
) -> Iterator[tuple[dict[str, Any], int]]:
    while True:
        line = stream.readline(65537)
        if len(line) > 65536:
            raise ValueError("oversize event")
        if not line.endswith(b"\n"):
            if line and terminal:
                raise ValueError("truncated event")
            break
        yield _public_event(line), stream.tell()


_ATTEMPT_REPORT_CACHE_MAXSIZE = 256


@dataclass(frozen=True)
class _AttemptReportEntry:
    st_dev: int
    st_ino: int
    st_size: int
    st_mtime_ns: int
    offset: int
    event_count: int
    stages: tuple[str, ...]
    counts_by_level: dict[str, int]
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    elapsed_s: float | None
    exit_code: int | None


class _AttemptReportCache:
    """Thread-safe bounded LRU cache for incremental attempt_report aggregation."""

    def __init__(self, maxsize: int = _ATTEMPT_REPORT_CACHE_MAXSIZE) -> None:
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._entries: OrderedDict[Path, _AttemptReportEntry] = OrderedDict()

    def get_fresh(self, key: Path, st: os.stat_result) -> _AttemptReportEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            if (
                entry is not None
                and entry.st_dev == st.st_dev
                and entry.st_ino == st.st_ino
                and entry.st_size == st.st_size
                and entry.st_mtime_ns == st.st_mtime_ns
                and entry.offset == st.st_size
            ):
                self._entries.move_to_end(key)
                return entry
            return None

    def get(self, key: Path) -> _AttemptReportEntry | None:
        with self._lock:
            return self._entries.get(key)

    def put(self, key: Path, entry: _AttemptReportEntry) -> None:
        with self._lock:
            existing = self._entries.get(key)
            if (
                existing is not None
                and existing.st_dev == entry.st_dev
                and existing.st_ino == entry.st_ino
                and entry.st_mtime_ns <= existing.st_mtime_ns
                and (
                    entry.st_size < existing.st_size
                    or (
                        entry.st_size == existing.st_size
                        and entry.st_mtime_ns == existing.st_mtime_ns
                        and entry.offset < existing.offset
                    )
                )
            ):
                self._entries.move_to_end(key)
                return
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)

    def invalidate(self, key: Path) -> None:
        with self._lock:
            self._entries.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_ATTEMPT_REPORT_CACHE = _AttemptReportCache()


def _format_attempt_report(
    attempt: str,
    state: dict[str, Any],
    terminal: bool,
    entry: _AttemptReportEntry,
) -> dict[str, Any]:
    exit_code = (
        entry.exit_code if entry.exit_code is not None else state.get("exit_code")
    )
    return {
        "attempt_id": attempt,
        "status": state["status"],
        "terminal": terminal,
        "event_count": entry.event_count,
        "stages": list(entry.stages),
        "counts_by_level": dict(entry.counts_by_level),
        "warnings": list(entry.warnings),
        "errors": list(entry.errors),
        "elapsed_s": entry.elapsed_s,
        "exit_code": exit_code,
        "diagnostic": state.get("diagnostic"),
    }


@dataclass(frozen=True)
class WorkerQueue:
    """A server-owned queue. Run directories live under the private root."""

    root: Path
    binary_sha256: str
    cuda_sha256: str | None = None
    provider_sha256: str | None = None
    inference_cuda: bool = False
    online_fetch: bool = False
    surface_cuda_sha256: str | None = None
    cudss_sha256: str | None = None

    def __post_init__(self):
        private(self.root)
        if self.root.resolve() != self.root or not re.fullmatch(
            "[0-9a-f]{64}", self.binary_sha256
        ):
            raise QueueError("ENGINE_ROOT", "Invalid queue root or engine identity")

    def check_runtime(self) -> dict:
        """Compare the last consumer identity with the pinned executable and SDK."""
        runtime, _ = self._runtime()
        return runtime

    def _runtime(self) -> tuple[dict, list[str]]:
        try:
            queue = private(self.root / "pending")
            identity = _record(read_bytes(queue / "runtime.json"))
            online = identity.pop("online_fetch_compiled", None)
            probe = identity.pop("cuda_probe_sha256", None)
            surface_probe = identity.pop("surface_cuda_probe_sha256", None)
            policy = identity.pop("policy", {})
            if not isinstance(policy, dict) or set(policy) - {
                "provider_sha256",
                "checkpoints",
                "inference_cuda",
                "inference_cuda_count",
                "online_fetch",
                "surface_cuda_sha256",
                "cudss_sha256",
            }:
                raise ValueError("Invalid worker policy")
            provider = policy.get("provider_sha256")
            pins = policy.get("checkpoints", [])
            visible = policy.get("inference_cuda_count", 0)
            policy_surf = policy.get("surface_cuda_sha256")
            policy_cudss = policy.get("cudss_sha256")
            if type(visible) is not int or visible < 0:
                raise ValueError("Invalid CUDA device count")
            if (
                (provider is not None and not re.fullmatch("[0-9a-f]{64}", provider))
                or (
                    policy_surf is not None
                    and not re.fullmatch("[0-9a-f]{64}", policy_surf)
                )
                or (
                    policy_cudss is not None
                    and not re.fullmatch("[0-9a-f]{64}", policy_cudss)
                )
                or not isinstance(pins, list)
                or any(not re.fullmatch("[0-9a-f]{64}", pin) for pin in pins)
                or any(
                    type(policy.get(k, False)) is not bool
                    for k in ("inference_cuda", "online_fetch")
                )
            ):
                raise ValueError("Invalid inference identity")
            provider_matches = provider is not None and provider == self.provider_sha256
            authorized = bool(pins and provider_matches)
            if online is not None and type(online) is not bool:
                raise ValueError("Invalid online capability")
            if probe is not None and not re.fullmatch("[0-9a-f]{64}", probe):
                raise ValueError("Invalid CUDA probe")
            if surface_probe is not None and not re.fullmatch(
                "[0-9a-f]{64}", surface_probe
            ):
                raise ValueError("Invalid GPU surface probe")
            surface_cuda_auth = bool(
                self.surface_cuda_sha256 is not None
                and policy_surf == self.surface_cuda_sha256
            )
            surface_cuda_probe_ok = bool(
                surface_probe is not None and surface_probe == self.surface_cuda_sha256
            )
            cudss_auth = bool(
                self.cudss_sha256 is not None and policy_cudss == self.cudss_sha256
            )
            if identity == {
                "schema": "sprezzatura-queue-runtime-v1",
                "binary_sha256": self.binary_sha256,
                "catalogue_sha256": CATALOGUE_SHA256,
            }:
                return {
                    "online_fetch_compiled": online,
                    "online_fetch_authorized": bool(
                        online and self.online_fetch and policy.get("online_fetch")
                    ),
                    "inference_authorized": authorized,
                    "inference_cuda_count": visible,
                    "provider_identity_matches": provider_matches,
                    "inference_cuda_authorized": bool(
                        authorized
                        and self.inference_cuda
                        and policy.get("inference_cuda")
                    ),
                    "cuda_authorized": self.cuda_sha256 is not None,
                    "cuda_slim_authorized": bool(
                        cudss_auth or (surface_cuda_auth and surface_cuda_probe_ok)
                    ),
                    "cuda_probe_succeeded": probe is not None,
                    "cuda_probe_matches": probe is not None
                    and probe == self.cuda_sha256,
                    "surface_cuda_authorized": surface_cuda_auth,
                    "surface_cuda_probe_matches": surface_cuda_probe_ok,
                    "cudss_authorized": cudss_auth,
                    "release_qualified": False,
                }, pins
        except (OSError, ValueError, TypeError, RecursionError, QueueError):
            pass
        raise QueueError(
            "ENGINE_INCOMPATIBLE", "Missing or incompatible worker identity"
        )

    def _policy_inputs(self, work: Path, operation: str, recipe: dict) -> dict:
        pins: dict[str, Any] = {}
        if operation == "fetch-zarr":
            pins["online"] = recipe.get("online", False)
            return pins
        if operation in VOLUME_SOURCE_OPS and _volume_online_requested(
            operation, recipe
        ):
            pins["online"] = True
        if operation not in INFERENCE:
            return pins
        device = recipe.get("device", "cpu")
        pins.update(
            {
                "inference_cuda": device == "auto" or "cuda:" in device,
                "provider_sha256": self.provider_sha256,
            }
        )
        for key in ("checkpoint", "precision_profile"):
            if key not in recipe:
                continue
            path = work / recipe[key]
            if (
                path.resolve() != path
                or not path.is_file()
                or path.stat().st_nlink != 1
                or (key == "precision_profile" and path.stat().st_size > 16 << 20)
            ):
                raise invalid("Expected a staged checkpoint or precision profile")
            with path.open("rb") as stream:
                pins[key + "_sha256"] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
        return pins

    @staticmethod
    def _run_pin_matches(meta: dict, raw: bytes) -> bool:
        # Verification options belong to verify, not to the original run.
        controls = Controls()
        if meta["command"] != "verify" and "controls" in meta:
            controls = Controls(**meta["controls"])
        cuda = validate(
            "run",
            _record(raw),
            None,
            controls,
            surface_cuda_sha256=meta.get("surface_cuda_sha256"),
            cudss_sha256=meta.get("cudss_sha256"),
        )
        if not cuda:
            return "cuda_sha256" not in meta
        pin = meta.get("cuda_sha256")
        return isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin) is not None

    def _admit(self, meta: dict, work: Path | None = None, *, recipe=None) -> None:
        runtime, pins = self._runtime()
        if os.path.lexists(self.root / "pending/STOP"):
            raise QueueError("ENGINE_BUSY", "The worker queue is draining")
        operation = meta["operation"]
        if "cuda_sha256" in meta:
            if operation not in ("run", "reconstruct", "benchmark"):
                raise invalid(
                    "Only run, reconstruct or benchmark can pin a CUDA field plugin"
                )
            if not self.cuda_sha256 or meta["cuda_sha256"] != self.cuda_sha256:
                raise QueueError(
                    "ENGINE_CHANGED", "The original CUDA plugin is required"
                )
            if (
                meta["command"] != "verify"
                and meta["controls"]["until"] != "prepare"
                and not runtime["cuda_probe_matches"]
            ):
                raise invalid(
                    "The worker has no successful probe for this CUDA field plugin"
                )
        if "surface_cuda_sha256" in meta:
            if (
                not runtime["surface_cuda_authorized"]
                or meta["surface_cuda_sha256"] != self.surface_cuda_sha256
            ):
                raise QueueError(
                    "ENGINE_CHANGED", "The original GPU surface plugin is required"
                )
            if not runtime["surface_cuda_probe_matches"]:
                raise invalid(
                    "The worker has no successful probe for this GPU surface plugin"
                )
        if "cudss_sha256" in meta and (
            not runtime["cudss_authorized"] or meta["cudss_sha256"] != self.cudss_sha256
        ):
            raise QueueError("ENGINE_CHANGED", "The original cuDSS plugin is required")
        if work is not None:
            raw = read_bytes(private(work) / "recipe.json")
            if digest(raw) != meta["config_sha256"]:
                raise invalid("Staged recipe changed")
            if operation == "run" and not self._run_pin_matches(meta, raw):
                raise invalid("CUDA pin does not match the staged recipe")
            if (
                operation == "scroll run"
                and digest(read_bytes(work / "source.json")) != meta["source_sha256"]
            ):
                raise invalid("Staged source changed")
        if work is not None and (operation in INFERENCE or operation == "fetch-zarr"):
            recipe = _record(raw)
            project_inputs(operation, recipe)
            expected = self._policy_inputs(work, operation, recipe)
            for key in (*PREDICTION_PINS, "inference_cuda", "online"):
                if (key in expected) != (key in meta) or (
                    key in expected
                    and (
                        type(expected[key]) is not type(meta[key])
                        or expected[key] != meta[key]
                    )
                ):
                    raise invalid("Staged inputs or permissions changed")
        if meta.get("online") and not runtime["online_fetch_authorized"]:
            raise invalid("Online fetch is unavailable on this queue")
        if meta["operation"] in INFERENCE and (
            not runtime["inference_authorized"]
            or meta.get("provider_sha256") != self.provider_sha256
            or meta.get("checkpoint_sha256") not in pins
            or (meta.get("inference_cuda") and not runtime["inference_cuda_authorized"])
        ):
            raise invalid("Unauthorized inference provider, checkpoint or device")
        if operation in INFERENCE and meta.get("inference_cuda"):
            visible = runtime["inference_cuda_count"]
            device = recipe["device"]
            if (device == "auto" and not 1 <= visible <= 16) or any(
                int(part[5:]) >= visible
                for part in device.split(",")
                if part.startswith("cuda:")
            ):
                raise invalid("Selection exceeds visible CUDA devices")

    def _check(self, folder: Path) -> None:
        if (
            folder.resolve() != folder
            or not folder.is_relative_to(self.root)
            or folder == self.root
        ):
            raise QueueError("ENGINE_ROOT", "Expected a private run directory")
        private(folder)

    def prepare(
        self,
        folder: Path,
        operation: Operation,
        recipe: dict,
        source: dict | None,
        controls: Controls,
        *,
        recipe_bytes: bytes | None = None,
    ) -> dict:
        self._check(folder)
        work = private(folder / "work")
        if (work / "STOP").is_dir():
            raise invalid("STOP is reserved for the worker")
        cuda = validate(
            operation,
            recipe,
            source,
            controls,
            surface_cuda_sha256=self.surface_cuda_sha256,
            cudss_sha256=self.cudss_sha256,
        )
        need_surf, need_cudss = surface_plugin_pins(
            operation,
            recipe,
            source,
            surface_cuda_sha256=self.surface_cuda_sha256,
            cudss_sha256=self.cudss_sha256,
        )
        if cuda and not self.cuda_sha256:
            raise invalid("This queue has no authorized CUDA field plugin")
        data = encode(recipe)
        if recipe_bytes is not None:
            if (
                operation != "export-afv"
                or type(recipe_bytes) is not bytes
                or len(recipe_bytes) > 1 << 20
            ):
                raise invalid("Invalid native recipe bytes")
            try:
                document = decode_json(recipe_bytes)
            except (ValueError, RecursionError) as error:
                raise invalid("Invalid native recipe JSON") from error
            if encode(document) != data:
                raise invalid("Recipe bytes do not match the validated recipe")
            data = recipe_bytes
        meta = {
            "operation": operation,
            "config_sha256": digest(data),
            "controls": asdict(controls),
        }
        meta.update(self._policy_inputs(work, operation, recipe))
        if cuda:
            meta["cuda_sha256"] = self.cuda_sha256
        if need_surf:
            meta["surface_cuda_sha256"] = need_surf
        if need_cudss:
            meta["cudss_sha256"] = need_cudss
        if operation in INFERENCE or meta.get("online") or need_surf or need_cudss:
            self._admit(meta, recipe=recipe)
        write(work / "recipe.json", data)
        if source is not None:
            data = encode(source)
            write(work / "source.json", data)
            meta["source_sha256"] = digest(data)
        sync_dir(work)
        sync_dir(folder)
        sync_dir(folder.parent)
        return meta

    def submit(
        self,
        folder: Path,
        metadata: dict,
        controls: Controls | None = None,
        *,
        action: Literal["resume", "verify"] | None = None,
        before_publish=None,
        commit_intent=None,
    ) -> dict:
        import fcntl

        self._check(folder)
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if action is None:
                if os.path.lexists(folder / "current.json"):
                    raise QueueError("ENGINE_BUSY", "Run already submitted")
                if "controls" in metadata:
                    prepared = Controls(**metadata["controls"])
                    if controls is not None:
                        controls.arguments(metadata["operation"])
                        if prepared != controls:
                            raise invalid("Submission controls differ from preparation")
                    controls = prepared
            else:
                current = self._read_status(folder)
                if metadata != current:
                    raise QueueError("ENGINE_BUSY", "Run changed before submission")
                metadata = current
            return self._submit(
                folder,
                metadata.copy(),
                controls if controls is not None else Controls(),
                action,
                before_publish,
                commit_intent,
            )
        finally:
            os.close(fd)

    def recover(self, folder: Path, intent: dict) -> None:
        """Finish a trusted committed intent. Never reconstruct a consumed assignment."""
        import fcntl

        self._check(folder)
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self._deliver(folder, intent)
        finally:
            os.close(fd)

    @staticmethod
    def _argv(meta: dict) -> list[str]:
        op = meta["command"]
        controls = Controls(**meta["controls"])
        argv = ["sprezzatura", *op.split(), "--output", "product"]
        argv.extend(controls.arguments(op))
        if op.startswith("prepared "):
            argv.extend(["--engine", "native"])
        if op == meta["operation"] or (
            op == "scroll verify" and meta["operation"] == "scroll solve"
        ):
            argv.extend(["--config", "recipe.json"])
        return argv

    def _matches_assignment(self, folder: Path, meta: dict, raw: bytes) -> bool:
        if digest(raw) != meta["assignment_sha256"]:
            return False
        job = _record(raw)
        if ("cuda_sha256" in job) != ("cuda_sha256" in meta):
            return False
        if meta["operation"] == "run":
            path = folder / "work/recipe.json"
            # Historical receipts may have neither controls nor a staged recipe.
            if "controls" in meta or os.path.lexists(path):
                recipe = read_bytes(path)
                if digest(recipe) != meta["config_sha256"] or not self._run_pin_matches(
                    meta, recipe
                ):
                    return False
        elif "cuda_sha256" in meta and meta["operation"] not in (
            "reconstruct",
            "benchmark",
        ):
            return False
        command = meta["command"].split()
        return (
            job["workspace"] == str((folder / "work").relative_to(self.root))
            and job["attempt_id"] == meta["attempt_id"]
            and job["binary_sha256"] == meta["binary_sha256"]
            and job["argv"][: len(command) + 1] == ["sprezzatura", *command]
            and ("controls" not in meta or job["argv"] == self._argv(meta))
            and digest("\0".join(job["argv"]).encode()) == meta["argv_sha256"]
            and all(
                job.get(k) == meta.get(k)
                for k in ("cuda_sha256", *SURFACE_PINS, *PREDICTION_PINS)
            )
            and (
                "--config" not in job["argv"]
                or job.get("config_sha256") == meta["config_sha256"]
            )
            and (
                meta["command"] != "scroll run"
                or job.get("source_sha256") == meta["source_sha256"]
            )
        )

    def _deliver(self, folder, intent):
        meta = intent["metadata"]
        attempt = meta["attempt_id"]
        conflict = QueueError("ENGINE_CONFLICT", "Inspect interrupted publication")
        if not re.fullmatch("[0-9a-f]{32}", attempt) or intent["workspace"] != str(
            folder.relative_to(self.root)
        ):
            raise conflict
        queue = private(self.root / "pending")
        inbox = private(queue / "inbox")
        staged = inbox / ("." + attempt)
        current = folder / "current.json"
        prior = read_bytes(current) if os.path.lexists(current) else None
        same = prior is not None and _record(prior) == meta
        if not os.path.lexists(staged):
            if not same:
                raise conflict
            for visible in (
                inbox / (attempt + ".json"),
                queue / "claimed" / (attempt + ".json"),
                queue / "rejected" / attempt / "entry",
            ):
                if not os.path.lexists(visible):
                    continue
                try:
                    raw = read_bytes(visible)
                except (FileNotFoundError, QueueError):
                    if os.path.lexists(visible):
                        raise
                    continue
                if not self._matches_assignment(folder, meta, raw):
                    raise conflict
                sync_dir(visible.parent)
                sync_dir(inbox)
                return
            raise conflict
        if (
            not same
            and (digest(prior) if prior is not None else None) != intent["previous"]
        ):
            raise conflict
        if not isinstance(meta.get("controls"), dict):
            raise conflict
        self._admit(meta, folder / "work")
        raw = read_bytes(staged)
        if (
            not self._matches_assignment(folder, meta, raw)
            or meta["binary_sha256"] != self.binary_sha256
            or any(
                os.path.lexists(queue / name / leaf)
                for name, leaf in (
                    ("claimed", attempt + ".json"),
                    ("results", attempt),
                    ("events", attempt),
                    ("rejected", attempt),
                    ("inbox", attempt + ".json"),
                )
            )
        ):
            raise conflict
        if not same:
            record = folder / ("." + uuid.uuid4().hex)
            write(record, encode(meta))
            os.replace(record, current)
        sync_dir(folder)
        _publish(staged, inbox / (attempt + ".json"))
        sync_dir(inbox)

    def _submit(
        self, folder, metadata, controls, action, before_publish, commit_intent
    ) -> dict:
        original = metadata["operation"]
        if original not in get_args(Operation):
            raise invalid("Unknown operation")
        manifest = None
        op = original
        if action is not None:
            if action not in ("verify", "resume") or action not in ROUTES[original]:
                raise invalid("Unsupported continuation")
            if (
                "manifest_sha256" not in metadata
                or self.binary_sha256 != metadata["binary_sha256"]
            ):
                raise QueueError(
                    "ENGINE_BUSY", "A valid completion from this engine is required"
                )
            if original == "scroll solve" and controls.chunk is not None:
                raise invalid("A sweep audit uses its saved chunk size")
            if original == "scroll merge" and controls.iterations is not None:
                raise invalid("A merge has no solver iteration budget")
            tile_audit = original == "scroll tiles" and action == "verify"
            if tile_audit or (
                original in ("run", "prepared build", "scroll merge")
                and (
                    controls.until is not None
                    or controls.iterations is not None
                    or controls.chunk is not None
                )
            ):
                raw = read_bytes(folder / "work/recipe.json")
                if digest(raw) != metadata["config_sha256"]:
                    raise QueueError(
                        "ENGINE_RECEIPT", "Recipe changed before continuation"
                    )
                recipe = _record(raw)
                if tile_audit:
                    if (
                        metadata["status"] == "PAUSED"
                        or not recipe.get("merge", True)
                        or "observations" not in recipe
                    ):
                        raise invalid(
                            "Tile verification requires a completed merge with global observations"
                        )
                else:
                    if recipe.get("schema") == "sprezzatura-inline-v1":
                        recipe = _inline_options(recipe)
                    _workflow_controls(recipe, controls)
            op = ROUTES[original][action]
            if action == "resume":
                controls.arguments(op)
                if controls.until != "prepare" and "session_cursor" in metadata:
                    cursor = metadata["session_cursor"]
                    target = controls.iterations
                    if target is None:
                        target = cursor["default_iterations"]
                    if target < cursor["iterations"]:
                        raise invalid("Cannot rewind a committed session")
                if (
                    original in ("scroll solve", "scroll run")
                    and controls.iterations is not None
                    and controls.iterations < metadata["sweep_cursor"]
                ):
                    raise invalid("Cannot rewind a committed sweep")
            manifest = metadata["manifest_sha256"]
            # Only a read-only verification can retain an earlier generation.
            if action == "verify" and metadata["status"] in (
                "SUCCEEDED",
                "PAUSED",
                "FAILED",
            ):
                prior = _record(read_bytes(folder / "current.json"))
                if metadata["status"] == "FAILED":
                    prior = prior["verified_base"]
                metadata["verified_base"] = {
                    k: prior[k]
                    for k in (
                        "attempt_id",
                        "assignment_sha256",
                        "argv_sha256",
                        "command",
                    )
                }
            metadata = {
                k: v
                for k, v in metadata.items()
                if k
                not in (
                    "run_id",
                    "result",
                    "status",
                    "products",
                    "partial",
                    "diagnostic",
                    "manifest_sha256",
                    "publication_attempt_id",
                    "verification_refused",
                    "exit_code",
                    "stop_requested",
                    "session_cursor",
                    "sweep_cursor",
                )
            }
        metadata.update(controls=asdict(controls), command=op)
        self._admit(metadata, folder / "work")
        root = self.root
        queue = private(root / "pending")
        inbox = private(queue / "inbox")
        work = folder / "work"
        attempt = uuid.uuid4().hex
        argv = self._argv(metadata)
        assignment = {
            "schema": "sprezzatura-attempt-v1",
            "attempt_id": attempt,
            "workspace": str(work.relative_to(root)),
            "workspace_only": True,
            "output_path": "product",
            "binary_sha256": self.binary_sha256,
            "argv": argv,
        }
        for key in ("cuda_sha256", *SURFACE_PINS, *PREDICTION_PINS):
            if key in metadata:
                assignment[key] = metadata[key]
        if "--config" in argv:
            assignment["config_sha256"] = metadata["config_sha256"]
            if op == "scroll run":
                assignment["source_sha256"] = metadata["source_sha256"]
        if manifest:
            assignment["manifest_sha256"] = manifest
        raw = encode(assignment)
        metadata.update(
            attempt_id=attempt,
            binary_sha256=self.binary_sha256,
            assignment_sha256=digest(raw),
            argv_sha256=digest("\0".join(argv).encode()),
        )
        response = {"run_id": folder.name, "attempt_id": attempt, "status": "QUEUED"}
        tmp = inbox / ("." + attempt)
        record = folder / ("." + attempt)
        current = folder / "current.json"
        previous = read_bytes(current) if action else None
        final = inbox / (attempt + ".json")
        if commit_intent is not None:
            if before_publish is not None:
                raise invalid("Choose one publication callback")
            intent = {
                "metadata": metadata,
                "workspace": str(folder.relative_to(root)),
                "previous": digest(previous) if previous is not None else None,
            }
            # A lost COMMIT acknowledgement is ambiguous. Leave the hidden file
            # for recovery; only an independent database read permits delivery.
            write(tmp, raw)
            try:
                sync_dir(inbox)
                sync_dir(folder.parent)
                sync_dir(root)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
            commit_intent(intent, response.copy())
            self._deliver(folder, intent)
            return response
        write(tmp, raw)
        try:
            if before_publish:
                before_publish(metadata.copy(), response.copy())
                self._admit(metadata, work)
            write(record, encode(metadata))
            os.replace(record, current)
            try:
                sync_dir(folder)
                _publish(tmp, final)
            except Exception:
                if previous is None:
                    current.unlink()
                else:
                    write(record, previous)
                    os.replace(record, current)
                sync_dir(folder)
                raise
        except FileExistsError as exc:
            raise QueueError("ENGINE_CONFLICT", "Attempt already published") from exc
        finally:
            tmp.unlink(missing_ok=True)
        sync_dir(inbox)
        return response

    def request_stop(self, folder: Path, expected_attempt_id: str) -> dict:
        """Signal only the current assignment. A receipt confirms the actual outcome."""
        import fcntl

        self._check(folder)
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            state = self._read_status(folder)
            if (
                state["attempt_id"] != expected_attempt_id
                or state["binary_sha256"] != self.binary_sha256
            ):
                raise QueueError("ENGINE_CHANGED", "Attempt or worker changed")
            if state.get("cuda_sha256") and state["cuda_sha256"] != self.cuda_sha256:
                raise QueueError(
                    "ENGINE_CHANGED", "The original CUDA plugin is required"
                )
            if state["status"] not in ("QUEUED", "RUNNING"):
                return state
            if (
                state["command"].endswith("verify")
                or "resume" not in ROUTES[state["operation"]]
            ):
                raise invalid("This operation cannot be paused")
            self.check_runtime()
            identity = state["assignment_sha256"]
            if not re.fullmatch("[0-9a-f]{64}", identity):
                raise QueueError("ENGINE_RECEIPT", "Invalid assignment digest")
            work = private(folder / "work")
            marker = work / (".stop-" + identity)
            try:
                write(marker, b"")
            except FileExistsError:
                if read_bytes(marker):
                    raise QueueError("ENGINE_RECEIPT", "Invalid stop marker") from None
            sync_dir(work)
            return {
                "run_id": folder.name,
                "attempt_id": expected_attempt_id,
                "status": "STOP_REQUESTED",
            }
        finally:
            os.close(fd)

    def status(self, folder: Path) -> dict[str, Any]:
        import fcntl

        if not folder.exists():
            raise QueueError("ENGINE_NOT_FOUND", "Unknown native run")
        self._check(folder)
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            return self._read_status(folder)
        finally:
            os.close(fd)

    def _read_status(self, folder: Path) -> dict[str, Any]:
        try:
            return self._status(folder)
        except (
            OSError,
            ValueError,
            KeyError,
            AttributeError,
            TypeError,
            RecursionError,
        ) as exc:
            raise QueueError("ENGINE_RECEIPT", "Unreadable native receipt") from exc

    def _status(self, folder: Path) -> dict[str, Any]:
        if not folder.exists() or not (private(folder) / "current.json").is_file():
            raise QueueError("ENGINE_NOT_FOUND", "Unknown native run")
        self._check(folder)
        meta = _record(read_bytes(folder / "current.json"))
        prior = meta.pop("verified_base", None)
        if {
            "verification_refused",
            "publication_attempt_id",
            "products",
            "partial",
            "diagnostic",
            "stop_requested",
            "exit_code",
            "manifest_sha256",
            "session_cursor",
            "session_sha256",
            "sweep_cursor",
        } & meta.keys():
            raise QueueError("ENGINE_RECEIPT", "Unexpected completion metadata")
        state = self._attempt(folder, meta)
        if state["status"] in ("QUEUED", "RUNNING"):
            marker = folder / "work" / (".stop-" + state["assignment_sha256"])
            if os.path.lexists(marker):
                if read_bytes(marker):
                    raise QueueError("ENGINE_RECEIPT", "Invalid stop marker")
                state["stop_requested"] = True
        if prior is None or not state.get("verification_refused"):
            return state
        mismatch = QueueError("ENGINE_RECEIPT", "Invalid verification base")
        if meta["command"] != ROUTES[meta["operation"]].get("verify") or set(prior) != {
            "attempt_id",
            "assignment_sha256",
            "argv_sha256",
            "command",
        }:
            raise mismatch
        # The verification controls belong to this attempt. The base pins its own argv digest.
        base = {**meta, **prior}
        base.pop("controls", None)
        previous = self._attempt(folder, base)
        if previous["status"] not in ("SUCCEEDED", "PAUSED"):
            raise mismatch
        claimed = self.root / "pending/claimed" / (meta["attempt_id"] + ".json")
        raw = read_bytes(claimed)
        if (
            digest(raw) != meta["assignment_sha256"]
            or _record(raw).get("manifest_sha256") != previous["manifest_sha256"]
        ):
            raise mismatch
        key = {"scroll tiles": "SCROLL.json", "scroll solve": "receipt.json"}.get(
            meta["operation"], "RUN.json"
        )
        if (
            digest(read_bytes(folder / "work/product" / key))
            != previous["manifest_sha256"]
        ):
            raise mismatch
        state["manifest_sha256"] = previous["manifest_sha256"]
        for key in ("session_cursor", "sweep_cursor"):
            if key in previous:
                state[key] = previous[key]
        if previous["status"] == "SUCCEEDED" or previous["products"]:
            state["publication_attempt_id"] = previous["attempt_id"]
            state["products"] = previous["products"]
            state["partial"] = previous["status"] == "PAUSED"
        return state

    def _attempt(self, folder: Path, meta: dict) -> dict[str, Any]:
        attempt = meta["attempt_id"]
        if not re.fullmatch("[0-9a-f]{32}", attempt):
            raise ValueError("attempt")
        queue = self.root / "pending"
        results = queue / "results" / attempt
        response = {**meta, "run_id": folder.name}
        mismatch = QueueError(
            "ENGINE_RECEIPT", "Native receipt failed integrity checks"
        )
        claimed = queue / "claimed" / (attempt + ".json")
        if not results.exists():
            # Inspect the source before the destinations of the worker's
            # atomic moves. The run lock excludes an active publisher.
            inbox = queue / "inbox" / (attempt + ".json")
            if os.path.lexists(inbox):
                try:
                    raw = read_bytes(inbox)
                except (FileNotFoundError, QueueError):
                    if os.path.lexists(inbox):
                        raise
                else:
                    if not self._matches_assignment(folder, meta, raw):
                        raise mismatch
                    return {**response, "status": "QUEUED"}
            rejection = queue / "rejected" / attempt / "event.json"
            if rejection.exists():
                event = _record(read_bytes(rejection))
                if (
                    not self._matches_assignment(
                        folder, meta, read_bytes(rejection.parent / "entry")
                    )
                    or event.get("status") != "REJECTED"
                    or event.get("schema") != "sprezzatura-queue-event-v1"
                    or type(event.get("exit_code")) is not int
                    or event["exit_code"] != 6
                    or not isinstance(event.get("error"), str)
                    or event.get("entry") != attempt + ".json"
                ):
                    raise QueueError("ENGINE_RECEIPT", "Invalid queue rejection")
                return {
                    **response,
                    "status": "REJECTED",
                    "exit_code": 6,
                    "diagnostic": _diagnostic(event),
                }
            if os.path.lexists(claimed):
                if not self._matches_assignment(folder, meta, read_bytes(claimed)):
                    raise mismatch
                return {**response, "status": "RUNNING"}
            return {**response, "status": "RECONCILIATION_REQUIRED"}
        if not self._matches_assignment(folder, meta, read_bytes(claimed)):
            raise mismatch
        event = _record(read_bytes(results / "event.json"))
        raw = read_bytes(results / "result.json")
        if event.get("schema") != "sprezzatura-queue-event-v1" or digest(
            raw
        ) != event.get("result_sha256"):
            raise mismatch
        result = _record(raw)
        for record in (event, result):
            if (
                record.get("attempt_id") != attempt
                or record.get("assignment_sha256") != meta["assignment_sha256"]
            ):
                raise mismatch
        status = event["status"]
        if type(event.get("exit_code")) is not int:
            raise mismatch
        response["exit_code"] = event["exit_code"]
        if status in ("FAILED", "RECONCILIATION_REQUIRED"):
            if (
                result.get("status") != status
                or result.get("schema") != "sprezzatura-queue-event-v1"
                or not isinstance(result.get("error"), str)
                or event["exit_code"] != (1 if status == "FAILED" else 5)
            ):
                raise mismatch
            if status == "FAILED" and result.get("verification_refused") is True:
                response["verification_refused"] = True
            return {**response, "status": status, "diagnostic": _diagnostic(result)}
        identity = result.get("process_identity", {})
        if (
            result.get("schema") != "sprezzatura-completion-v1"
            or identity.get("binary_sha256") != meta["binary_sha256"]
            or result.get("cuda_sha256") != meta.get("cuda_sha256")
            or any(
                result.get(k) != meta.get(k) for k in (*SURFACE_PINS, *PREDICTION_PINS)
            )
            or identity.get("argv_sha256") != meta["argv_sha256"]
            or type(result.get("exit_code")) is not int
            or result.get("exit_code") != event.get("exit_code")
            or {0: "SUCCEEDED", 3: "PAUSED", 4: "AUDIT_FAILED"}.get(event["exit_code"])
            != status
            or not re.fullmatch("[0-9a-f]{64}", result.get("manifest_sha256", ""))
        ):
            raise mismatch
        products = result.get("products", {})
        if "session_sha256" in result:
            if meta["operation"] != "wfrows" or not re.fullmatch(
                "[0-9a-f]{64}", result["session_sha256"]
            ):
                raise mismatch
            response["session_sha256"] = result["session_sha256"]
        if type(result.get("stop_requested", False)) is not bool:
            raise mismatch
        if not isinstance(products, dict) or any(
            not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
            for path, value in products.items()
        ):
            raise mismatch
        if meta["operation"] in ("scroll solve", "scroll run"):
            progress = result.get("result")
            if not isinstance(progress, dict):
                raise mismatch
            if meta["operation"] == "scroll solve":
                count = progress.get("sweeps")
            elif status == "PAUSED" and progress.get("stage") == "prepare":
                count = 0
            else:
                count = progress.get("solve_sweeps")
            if type(count) is not int or not 0 <= count <= 1_000_000:
                raise mismatch
            response["sweep_cursor"] = count
        if status == "PAUSED":
            progress = result["result"]
            cursor = progress.get("progress", progress).get("session_cursor")
            if cursor is not None:
                if not isinstance(cursor, dict) or any(
                    type(cursor.get(k)) is not int or not 0 <= cursor[k] <= 1_000_000
                    for k in ("iterations", "default_iterations")
                ):
                    raise mismatch
                response["session_cursor"] = cursor
        if status == "AUDIT_FAILED":
            response["diagnostic"] = {
                "category": "audit_failed",
                "field": "solver",
                "hint": "Check the global residual and convergence settings.",
            }
        return {
            **response,
            "status": status,
            "stop_requested": result.get("stop_requested", False),
            "manifest_sha256": result["manifest_sha256"],
            "result": result["result"],
            "products": {
                _product_name(meta["operation"], path): value
                for path, value in products.items()
            },
            "partial": status == "PAUSED",
        }

    def _resolve_attempt_log(
        self, folder: Path, metadata: dict
    ) -> tuple[dict, str, bool, Path | None]:
        state = self._attempt(folder, metadata)
        sha = metadata["assignment_sha256"]
        attempt = metadata["attempt_id"]
        if not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError("assignment identity")
        terminal = state["status"] not in ("QUEUED", "RUNNING")
        log = folder / "work" / (".events-" + sha + ".jsonl")
        if not os.path.lexists(log):
            return state, attempt, terminal, None
        if log.resolve() != log or not log.is_file() or log.stat().st_nlink != 1:
            raise ValueError("event log")
        return state, attempt, terminal, log

    def _page_attempt_events(
        self,
        folder: Path,
        metadata: dict,
        *,
        cursor: int,
        limit: int,
        items_key: Literal["events", "logs"],
        predicate: Callable[[dict[str, Any]], bool] | None = None,
    ) -> dict:
        with _event_history_errors():
            state, attempt, terminal, log = self._resolve_attempt_log(folder, metadata)
            items: list[dict[str, Any]] = []
            more = False
            if log is not None:
                with log.open("rb") as stream:
                    if cursor:
                        stream.seek(cursor - 1)
                        if stream.read(1) != b"\n":
                            raise invalid("Cursor must follow a complete event")
                    for ev, next_offset in _iter_public_events(
                        stream, terminal=terminal
                    ):
                        cursor = next_offset
                        if predicate is None or predicate(ev):
                            items.append(ev)
                            if len(items) >= limit:
                                break
                    more = bool(stream.read(1))
            elif cursor:
                raise invalid(f"No {items_key} at this cursor")
            return {
                "attempt_id": attempt,
                "status": state["status"],
                "terminal": terminal,
                items_key: items,
                "next_cursor": cursor if more or not terminal else None,
                "diagnostic": state.get("diagnostic"),
            }

    def attempt_events(
        self, folder: Path, metadata: dict, *, cursor: int = 0, limit: int = 50
    ) -> dict:
        """Page a server-owned submission's complete JSON lines, excluding private fields."""
        self._check(folder)
        _validate_page_bounds(cursor, limit, "event")
        return self._page_attempt_events(
            folder, metadata, cursor=cursor, limit=limit, items_key="events"
        )

    def attempt_logs(
        self,
        folder: Path,
        metadata: dict,
        *,
        level: str | None = None,
        stage: str | None = None,
        component: str | None = None,
        heartbeats: bool = False,
        cursor: int = 0,
        limit: int = 50,
    ) -> dict:
        """Read filtered structured logs for one attempt without leaking private paths."""
        self._check(folder)
        _validate_page_bounds(cursor, limit, "log")
        min_rank = 0
        if level is not None:
            if level not in LOG_LEVELS:
                raise invalid("Expected level in DEBUG, INFO, WARN, ERROR, CRITICAL")
            min_rank = LOG_LEVELS[level]

        def _matches(ev: dict[str, Any]) -> bool:
            if not heartbeats and ev["event"] == "heartbeat":
                return False
            if level is not None:
                ev_level = ev.get("level")
                if ev_level is None:
                    ev_rank = (
                        3
                        if ev["event"] in ("error", "crash")
                        else 2
                        if ev["event"] == "warning"
                        else 1
                    )
                else:
                    ev_rank = LOG_LEVELS[ev_level]
                if ev_rank < min_rank:
                    return False
            if stage is not None and ev.get("stage") != stage:
                return False
            return component is None or ev.get("component", "").startswith(component)

        return self._page_attempt_events(
            folder,
            metadata,
            cursor=cursor,
            limit=limit,
            items_key="logs",
            predicate=_matches,
        )

    def attempt_report(self, folder: Path, metadata: dict) -> dict:
        """Summarise an attempt's event log into stage counts, severities and warnings."""
        self._check(folder)
        with _event_history_errors():
            state, attempt, terminal, log = self._resolve_attempt_log(folder, metadata)
            if log is None:
                _ATTEMPT_REPORT_CACHE.invalidate(
                    folder
                    / "work"
                    / (".events-" + metadata["assignment_sha256"] + ".jsonl")
                )
                return {
                    "attempt_id": attempt,
                    "status": state["status"],
                    "terminal": terminal,
                    "event_count": 0,
                    "stages": [],
                    "counts_by_level": dict.fromkeys(LOG_LEVELS, 0),
                    "warnings": [],
                    "errors": [],
                    "elapsed_s": None,
                    "exit_code": state.get("exit_code"),
                    "diagnostic": state.get("diagnostic"),
                }

            stat_res = log.stat()
            fresh = _ATTEMPT_REPORT_CACHE.get_fresh(log, stat_res)
            if fresh is not None:
                return _format_attempt_report(attempt, state, terminal, fresh)

            cached = _ATTEMPT_REPORT_CACHE.get(log)
            with log.open("rb") as stream:
                open_stat = os.fstat(stream.fileno())
                resumed = False
                if (
                    cached is not None
                    and cached.st_dev == open_stat.st_dev
                    and cached.st_ino == open_stat.st_ino
                    and cached.offset > 0
                    and (
                        open_stat.st_size > cached.st_size
                        or (
                            open_stat.st_size == cached.st_size
                            and open_stat.st_mtime_ns == cached.st_mtime_ns
                            and open_stat.st_size > cached.offset
                        )
                    )
                ):
                    stream.seek(cached.offset - 1)
                    if stream.read(1) == b"\n":
                        resumed = True
                    else:
                        _ATTEMPT_REPORT_CACHE.invalidate(log)
                        stream.seek(0)
                elif cached is not None:
                    _ATTEMPT_REPORT_CACHE.invalidate(log)

                if resumed and cached is not None:
                    counts = dict(cached.counts_by_level)
                    stages_seen = list(cached.stages)
                    warnings = list(cached.warnings)
                    errors = list(cached.errors)
                    event_count = cached.event_count
                    elapsed_s = cached.elapsed_s
                    log_exit_code = cached.exit_code
                    offset = cached.offset
                else:
                    counts = dict.fromkeys(LOG_LEVELS, 0)
                    stages_seen = []
                    warnings = []
                    errors = []
                    event_count = 0
                    elapsed_s = None
                    log_exit_code = None
                    offset = 0

                for ev, next_offset in _iter_public_events(stream, terminal=terminal):
                    offset = next_offset
                    event_count += 1
                    if "elapsed_s" in ev:
                        elapsed_s = float(ev["elapsed_s"])
                    if "exit_code" in ev:
                        log_exit_code = int(ev["exit_code"])
                    st = ev.get("stage")
                    if st and st not in stages_seen:
                        stages_seen.append(st)
                    lvl = ev.get("level")
                    if lvl in counts:
                        counts[lvl] += 1
                    elif ev["event"] in ("error", "crash"):
                        counts["ERROR"] += 1
                    elif ev["event"] == "warning":
                        counts["WARN"] += 1
                    else:
                        counts["INFO"] += 1
                    if ev["event"] == "warning" and len(warnings) < 50:
                        warnings.append(
                            ev.get("stage") or ev.get("component") or "warning"
                        )
                    if ev["event"] in ("error", "crash") and len(errors) < 50:
                        errors.append(
                            ev.get("stage") or ev.get("component") or ev["event"]
                        )

                final_stat = os.fstat(stream.fileno())
                entry = _AttemptReportEntry(
                    st_dev=final_stat.st_dev,
                    st_ino=final_stat.st_ino,
                    st_size=final_stat.st_size,
                    st_mtime_ns=final_stat.st_mtime_ns,
                    offset=offset,
                    event_count=event_count,
                    stages=tuple(stages_seen),
                    counts_by_level=dict(counts),
                    warnings=tuple(warnings),
                    errors=tuple(errors),
                    elapsed_s=elapsed_s,
                    exit_code=log_exit_code,
                )
                _ATTEMPT_REPORT_CACHE.put(log, entry)

            return _format_attempt_report(attempt, state, terminal, entry)

    def product(self, folder: Path, name: str) -> tuple[Path, str]:
        stream, expected = self.open_product(folder, name)
        with stream:
            return Path(stream.name), expected

    def list_products(
        self, folder: Path, *, cursor: str | None = None, limit: int = 25
    ) -> dict:
        state = self.status(folder)
        attempt = state.get("publication_attempt_id", state["attempt_id"])
        if type(limit) is not int or not 1 <= limit <= 100:
            raise invalid("Expected a product limit between 1 and 100")
        products = state.get("products", {})
        start = ""
        if cursor is not None:
            revision, _, start = cursor.partition(":")
            if revision != attempt or start not in products:
                raise QueueError(
                    "ENGINE_CHANGED", "Restart product listing for this attempt"
                )
        names = sorted(name for name in products if name > start)
        items = []
        for name in names[:limit]:
            path = PRODUCTS.get(name, name.replace("~", "/"))
            stream, _ = self._open_product(folder, name, state)
            with stream:
                size = os.fstat(stream.fileno()).st_size
            items.append(
                {
                    "name": name,
                    "bytes": size,
                    "sha256": products[name],
                    "format": "zarr"
                    if ".ome.zarr/" in path or state["operation"] == "fetch-zarr"
                    else name.rsplit(".", 1)[1],
                    "stage": _product_stage(state["operation"], path),
                }
            )
        return {
            "attempt_id": attempt,
            "partial": state.get("partial", False),
            "items": items,
            "next_cursor": attempt + ":" + names[limit - 1]
            if len(names) > limit
            else None,
        }

    def open_product(self, folder: Path, name: str) -> tuple[BinaryIO, str]:
        return self._open_product(folder, name, self.status(folder))

    @staticmethod
    def _open_product(folder: Path, name: str, state: dict) -> tuple[BinaryIO, str]:
        if (
            state["status"] not in ("SUCCEEDED", "PAUSED")
            and not (
                state["status"] == "AUDIT_FAILED" and state["operation"] == "wfrows"
            )
            and "publication_attempt_id" not in state
        ) or name not in state.get("products", {}):
            raise QueueError("ENGINE_PRODUCT_UNKNOWN", "Unknown product")
        path = folder / "work" / "product" / PRODUCTS.get(name, name.replace("~", "/"))
        expected = state["products"][name]
        mismatch = QueueError(
            "ENGINE_PRODUCT", "Product no longer matches the worker receipt"
        )
        if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
            raise mismatch
        stream = path.open("rb")
        try:
            key = (expected, _identity(stream))
            if key not in tuple(_verified_products):
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest() != expected
                    or _identity(stream) != key[1]
                ):
                    raise mismatch
                stream.seek(0)
                _verified_products.append(key)
            return stream, expected
        except BaseException:
            stream.close()
            raise
