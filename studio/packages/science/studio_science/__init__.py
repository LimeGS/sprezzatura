"""Studio's scientific functions.

Imported only by the science service (``studio_preview``), which runs inside the
pinned CLI image.  The API reaches these over HTTP through
``studio_api.services.science`` and must never import this package.
"""

from __future__ import annotations

from importlib import import_module

from .errors import ScienceError

# Public name -> (module, function, returns_bytes)
REGISTRY = {
    "coverage.compute": ("geometry", "coverage", False),
    "geometry.ct_frame": ("geometry", "ct_frame", False),
    "geometry.lasagna_boxes": ("geometry", "lasagna_boxes", False),
    "geometry.ome": ("geometry", "ome_geometry", False),
    "geometry.channel": ("geometry", "channel_array", False),
    "geometry.zarr_inventory": ("geometry", "zarr_inventory", False),
    "field.range": ("field", "field_range", False),
    "mesh.describe": ("mesh", "describe", False),
    "mesh.describe_batch": ("mesh", "describe_batch", False),
    "mesh.render": ("mesh", "render", True),
    "probe.runtime": ("probes", "runtime", False),
    "probe.flatten_settings": ("probes", "flatten_settings", False),
    "probe.lasagna": ("probes", "lasagna", False),
    "probe.field_continuation": ("probes", "field_continuation", False),
    "stream.inspect": ("stream", "inspect", False),
}


def resolve(name: str):
    module, function, binary = REGISTRY[name]
    return getattr(import_module(f"{__name__}.{module}"), function), binary


__all__ = ["REGISTRY", "ScienceError", "resolve"]
