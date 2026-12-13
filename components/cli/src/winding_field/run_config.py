"""Resolve new scientific requests without parsing a command line or launching a job."""

import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .run_options import add_run_options


class _Options:
    """Collect declarations without building parsers or parsing synthetic argv."""

    def __init__(self, *, default=None):
        self.default = default
        self.options = {}
        self.defaults = {}

    def add_argument_group(self, name, *, argument_default=None):
        child = _Options(default=argument_default)
        child.options = self.options
        child.defaults = self.defaults
        return child

    def add_argument(self, flag, *aliases, **kwargs):
        dest = kwargs.get("dest", flag.removeprefix("--").replace("-", "_"))
        kind = kwargs.get("action", "store")
        implicit = {"store_true": False, "store_false": True}.get(kind, None)
        default = kwargs.get("default", self.default if self.default is not None else implicit)
        if default != argparse.SUPPRESS:
            self.defaults.setdefault(dest, default)
        option = SimpleNamespace(
            dest=dest,
            required=kwargs.get("required", False),
            choices=kwargs.get("choices"),
            type=kwargs.get("type"),
            nargs=kwargs.get("nargs"),
            action=kind,
        )
        self.options.setdefault(dest, option)
        return option

    def set_defaults(self, **values):
        self.defaults.update(values)


def resolve_run(values: dict[str, Any]) -> dict[str, Any]:
    """Validate sparse JSON options and return the same persisted config as a new CLI run."""
    from .cli_settings import convert_setting
    from .io import resolve_source

    schema = _Options()
    add_run_options(schema)
    if not isinstance(values, dict) or not all(isinstance(k, str) for k in values):
        raise ValueError("run options must be a mapping with string keys")
    supplied = deepcopy(values)
    unsupported = set(supplied) - (set(schema.options) - {"until"})
    if unsupported:
        raise ValueError("unknown run option(s): " + ", ".join(sorted(unsupported)))
    settings = schema.defaults.copy()
    for key, option in schema.options.items():
        if key in supplied:
            if supplied[key] is None and schema.defaults.get(key) is not None:
                raise ValueError(key + " cannot be null")
            try:
                settings[key] = convert_setting(option, supplied[key])
            except (TypeError, OverflowError) as error:
                raise ValueError("invalid value for " + key) from error
        elif option.required:
            raise ValueError(key + " is required")
    settings.pop("until", None)
    return normalize_run(settings, source_resolver=resolve_source, device_resolver=resolve_device)


def resolve_device(device: str) -> str:
    """Freeze automatic selection before starting; explicit and saved devices are never replaced."""
    if device != "auto":
        return device
    import torch

    for name, available in (
        ("cuda", torch.cuda.is_available),
        ("mps", torch.backends.mps.is_available),
    ):
        if not available():
            continue
        try:
            # The core's norm reduces in FP64 even for float32 fields (unsupported by current MPS).
            float(torch.linalg.vector_norm(torch.ones(1, device=name), dtype=torch.float64))
        except (RuntimeError, TypeError):
            continue
        return name
    return "cpu"


def normalize_run(values, *, source_resolver, device_resolver):
    """Apply scientific defaults once to a typed request from either interface."""
    from .config import field_defaults, validate_config
    from .export_settings import tifxyz_request, pop_tifxyz_options, output_frame_overrides
    from .cli_settings import merge_explicit, read_settings
    from .util import digest
    from .input_settings import import_requests, IMPORT_OPTIONS

    args = SimpleNamespace(**values)
    config = field_defaults(dict(values))
    declarations = import_requests(args)
    for key in IMPORT_OPTIONS:
        config.pop(key, None)
    config.update(declarations)
    config["device"] = device_resolver(config["device"])
    if config["flattening_method"] is None:
        from .flattening.flatboi import supported_platform

        # Native SLIM uses CUDA on Linux x86_64. Other platforms default to LSCM.
        config["flattening_method"] = (
            "slim" if config["surface_output"] == "native" and supported_platform() else "default"
        )
    scope = config.pop("flattening_scope", None)
    native_slim = config["surface_output"] == "native" and config["flattening_method"] == "slim"
    if scope == "sheet" and not native_slim:
        raise ValueError(
            "--flattening-scope sheet requires --surface-output native and --flattening-method slim"
        )
    if scope is None and native_slim:
        scope = "sheet"
    if scope == "sheet":
        # Recorded only for sheet, so chart-scope identities and resumes are unchanged.
        config["flattening_scope"] = "sheet"
    original = config.pop("flattening_config")
    original_flags = {
        key: config.pop(flag)
        for flag, key in (("pitch", "pitch"), ("original_memory_gib", "memory_gib"))
        if flag in config
    }
    if config["flattening_method"] == "original":
        from .flattening.original_pipeline import settings

        if any(
            name in config
            for name in (
                "output_frame",
                "output_shape_zyx",
                "output_source_identity_sha256",
            )
        ):
            raise ValueError(
                "direct TIFXYZ frame selection/shape/source pin is not an original-mapping setting"
            )
        frame = output_frame_overrides(args)
        if frame:
            original_flags["output_frame"] = frame
        config["original_request"] = settings(
            merge_explicit(read_settings(original) if original else {}, original_flags)
        )
    elif original or original_flags:
        raise ValueError("--flattening-config requires --flattening-method original")
    if config.get("ct_texture") is False:
        # The mesh-only output is the TIFXYZ, so the flag implies it.
        config["export_tifxyz"] = True
    request = config.pop("tifxyz_config")
    has_tifxyz = any(name.startswith("tifxyz_") for name in config) or request is not None
    if config["surface_output"] == "tifxyz":
        config["tifxyz_request"] = tifxyz_request(args, path=request, prefix="tifxyz-")
        config["tifxyz_request_sha256"] = digest(config["tifxyz_request"])
    elif has_tifxyz:
        raise ValueError("--tifxyz settings require --surface-output tifxyz")
    elif config["flattening_method"] != "original" and any(
        name.startswith("output_") for name in config
    ):
        raise ValueError("output frame flags require original mapping or direct TIFXYZ")
    pop_tifxyz_options(config, prefix="tifxyz-")
    validate_config(config)
    config["output"] = str(Path(config["output"]).expanduser().absolute())
    for key in (
        "local",
        "cache",
        "model_path",
        "fibres",
        "fibres_geometry",
        "lasagna_model_path",
        "lasagna_geometry",
        "winding_model_path",
        "winding_tiles",
    ):
        if config.get(key) and not isinstance(config[key], dict):
            config[key] = str(Path(config[key]).expanduser().resolve())
    if config.get("lasagna_input") and not isinstance(config["lasagna_input"], dict):
        from .lasagna_stream import location

        config["lasagna_input"] = location(config["lasagna_input"])
    if config.get("reuse_from"):
        config["reuse_from"] = str(Path(config["reuse_from"]).expanduser().absolute())
    if config.get("lasagna_python"):
        # Resolving the venv executable symlink would select the base interpreter.
        config["lasagna_python"] = str(Path(config["lasagna_python"]).expanduser().absolute())
    for key in ("cache", "reserve", "bounded"):
        value = config.pop(key + "_gib")
        if type(value) not in (int, float) or not 0 <= value <= 1e6:
            raise ValueError("invalid storage budget")
        config[key + "_bytes"] = int(value * 2**30)
    roi = config.pop("roi")
    if roi:
        config.update(roi_lo=roi[::2], roi_hi=roi[1::2])
    validate_config(config)
    selected = source_resolver(
        config.pop("scroll"),
        config.get("source"),
        config.pop("scan"),
        cache=config.get("cache"),
        offline=config["offline"],
    )
    config["source"] = selected["source"]
    if config.get("voxel_um") is None:
        config["voxel_um"] = selected.get("voxel_um")
    if not config["source"].startswith(("http://", "https://", "s3://")):
        config["source"] = str(Path(config["source"]).expanduser().resolve())
    return config
