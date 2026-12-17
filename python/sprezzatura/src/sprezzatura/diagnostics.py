"""Inspect selected local Python distributions without loading their runtimes."""

from __future__ import annotations

from collections.abc import Iterable

_SCIENCE = ("numpy", "scipy")
# These are local capabilities of the current products, not installable SDK extras.
# Include direct markers for the selected route, never every CLI dependency.
_PACKAGES = {
    "prepared": (),
    "ct": (*_SCIENCE, "vc-reader", "numcodecs"),
    "inference": (*_SCIENCE, "torch", "dynamic-network-architectures"),
    "fibres": (*_SCIENCE, "avf-spline-generator", "numba"),
    "geometry": (*_SCIENCE, "libigl", "scikit-image"),
    "visualization": (*_SCIENCE, "Pillow", "tifffile"),
    "cuda": (
        *_SCIENCE,
        "nvidia-cudss-cu12",
        "nvidia-cublas-cu12",
        "nvidia-cuda-nvrtc-cu12",
        "nvidia-cuda-runtime-cu12",
        "nvidia-cuda-nvcc-cu12",
    ),
    "studio": (
        "winding-field-studio",
        "fastapi",
        "pydantic",
        "sqlalchemy",
        "alembic",
        "uvicorn",
    ),
}
PROFILE_NAMES = ("solver", *_PACKAGES, "all")


def inventory(requested: Iterable[str]) -> dict[str, dict]:
    """Report metadata in this interpreter. Never import the scientific stack."""
    from importlib import metadata

    names = dict.fromkeys(requested)
    if "all" in names:
        names = dict.fromkeys(_PACKAGES)
    result = {}
    versions: dict[str, str | None] = {}
    for name in names:
        if name == "solver":
            continue  # The command checks the actual executable separately.
        packages = _PACKAGES[name]
        for package in packages:
            if package not in versions:
                try:
                    versions[package] = metadata.version(package) or None
                except metadata.PackageNotFoundError:
                    versions[package] = None
        missing = [package for package in packages if not versions[package]]
        entry = {
            "status": "MISSING" if missing else "DETECTED",
            "runtime": "NOT_RUN",
            "distributions": {p: versions[p] for p in packages},
            "missing": missing,
        }
        if name == "prepared":
            from . import EngineError, workflow

            try:
                entry["native_library"] = str(workflow.library_path())
            except (EngineError, OSError):
                entry.update(
                    status="MISSING",
                    install="Set SPREZZATURA_LIBRARY to the matching libsprezzatura.",
                )
        if name == "cuda":
            import platform

            if platform.system() != "Linux" or platform.machine().lower() not in (
                "x86_64",
                "amd64",
            ):
                entry.update(
                    status="UNSUPPORTED", requires="Linux x86_64 for CUDA SLIM"
                )
        if missing:
            if name == "studio":
                entry["install"] = "Use the separate private Studio host environment."
            elif name == "cuda":
                entry["install"] = (
                    "Use the pinned CUDA runtime for the C++ field and cuDSS libraries."
                )
            else:
                entry["install"] = "Use the locked scientific reference environment."
        result[name] = entry
    return result
