"""Check stage selection and resume controls before opening any writable path."""

import math


from .config import (
    validate_config,
)
from .workflow_stages import stage_path


def validate_run(
    config,
    resume=False,
    until=None,
    extra_surface_seconds=0,
    field_sweeps=None,
    offline=False,
    device=None,
    execution=None,
):
    validate_config(config)
    from .input_settings import check_recipe_sources

    check_recipe_sources(config)
    if type(offline) is not bool or offline and not resume:
        raise ValueError("offline transport override requires a resumed run")
    if device is not None and (type(device) is not str or not device or not resume):
        raise ValueError("device override requires a resumed run and a device name")
    if execution and (not isinstance(execution, dict) or not resume):
        raise ValueError("execution settings change only on a resumed run (resume --set)")
    if field_sweeps is not None and (
        type(field_sweeps) is not int or field_sweeps < 1 or not resume
    ):
        raise ValueError("field sweep target requires a resume and a positive integer")
    if config.get("flattening_method") == "original":
        from .flattening.original_pipeline import settings

        settings(config.get("original_request"))
    path = stage_path(config)
    terminal = path[-1][0]
    until = until or terminal
    native_until = "render"
    if terminal == "surfaces" and until in ("mesh", "flatten", "assemble", "render"):
        native_until = until
        until = terminal
    if (
        type(extra_surface_seconds) not in (int, float)
        or not math.isfinite(extra_surface_seconds)
        or extra_surface_seconds < 0
        or extra_surface_seconds
        and (not resume or terminal != "surfaces")
    ):
        raise ValueError(
            "extra surface seconds require a native resume and a finite nonnegative allowance"
        )
    if until not in dict(path):
        raise ValueError("invalid final stage for selected surface output")
    if terminal == "surfaces":
        from .native_pipeline import _settings

        # Validate the recipe here. The native worker pins CUDA only when flattening is due.
        _settings(config, resolve_runtime=False)
    return path, terminal, until, native_until
