"""In-process GPU surface extraction, sheet-locking, flattening, overlap & rasterization.

Wraps the C ABI of ``libwf_surface_cuda.so`` declared in ``engine/include/wf/surface_cuda.h``.
Set ``WF_SURFACE_CUDA_LIBRARY`` (or pass ``library=`` explicitly) to load the plugin.
"""

from __future__ import annotations

import ctypes as ct
import os
from functools import cache
from pathlib import Path
from typing import Any, Literal

from . import EngineError

__all__ = [
    "SurfacePrecision",
    "fibre_slim_cuda",
    "lscm_cuda",
    "overlap_check_cuda",
    "rasterize_cuda",
    "sheet_lock_cuda",
    "slim_v2_cuda",
    "surface_cuda_info",
    "surface_cuda_library_path",
    "surface_nets_cuda",
]

SurfacePrecision = Literal["auto", "fp64", "mixed"]
_PRECISION_CODES = {"auto": 0, "fp64": 1, "mixed": 2}
_ERR_BUF = 512


class _InfoV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("device", ct.c_int32),
        ("cc_major", ct.c_int32),
        ("cc_minor", ct.c_int32),
        ("fp32_to_fp64_ratio", ct.c_int32),
        ("has_cudss", ct.c_int32),
        ("recommended_precision", ct.c_int32),
        ("device_name", ct.c_char * 128),
    ]


class _SurfaceNetsInV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("device", ct.c_int32),
        ("nz", ct.c_uint64),
        ("ny", ct.c_uint64),
        ("nx", ct.c_uint64),
        ("field", ct.POINTER(ct.c_double)),
        ("mask", ct.POINTER(ct.c_double)),
        ("origin", ct.c_double * 3),
        ("spacing", ct.c_double * 3),
        ("level", ct.c_double),
        ("newton_steps", ct.c_uint32),
        ("normal_smooth_passes", ct.c_uint32),
        ("require_mask", ct.c_uint32),
        ("max_vertices", ct.c_uint64),
        ("max_faces", ct.c_uint64),
    ]


class _SurfaceNetsOutV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("num_vertices", ct.c_uint64),
        ("num_faces", ct.c_uint64),
        ("vertices", ct.POINTER(ct.c_double)),
        ("normals", ct.POINTER(ct.c_double)),
        ("observed_support", ct.POINTER(ct.c_double)),
        ("faces", ct.POINTER(ct.c_int32)),
        ("kernel_ms", ct.c_double),
    ]


class _SheetLockInV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("device", ct.c_int32),
        ("nv", ct.c_uint64),
        ("nf", ct.c_uint64),
        ("vertices", ct.POINTER(ct.c_double)),
        ("normals", ct.POINTER(ct.c_double)),
        ("faces", ct.POINTER(ct.c_int32)),
        ("f_nz", ct.c_uint64),
        ("f_ny", ct.c_uint64),
        ("f_nx", ct.c_uint64),
        ("field", ct.POINTER(ct.c_double)),
        ("f_origin", ct.c_double * 3),
        ("f_spacing", ct.c_double * 3),
        ("sheet_step", ct.c_double),
        ("ct_nz", ct.c_uint64),
        ("ct_ny", ct.c_uint64),
        ("ct_nx", ct.c_uint64),
        ("ct", ct.POINTER(ct.c_double)),
        ("ct_origin", ct.c_double * 3),
        ("ct_spacing", ct.c_double * 3),
        ("pr_nz", ct.c_uint64),
        ("pr_ny", ct.c_uint64),
        ("pr_nx", ct.c_uint64),
        ("prob", ct.POINTER(ct.c_double)),
        ("pr_origin", ct.c_double * 3),
        ("pr_spacing", ct.c_double * 3),
        ("max_shift_sheets", ct.c_double),
        ("max_shift_um", ct.c_double),
        ("min_pitch_um", ct.c_double),
        ("max_pitch_um", ct.c_double),
        ("ct_sigma_um", ct.c_double),
        ("sample_step_um", ct.c_double),
        ("ct_weight", ct.c_double),
        ("prob_weight", ct.c_double),
        ("smoothness", ct.c_double),
        ("huber_um", ct.c_double),
        ("irls_iterations", ct.c_uint32),
        ("anchor_weight", ct.c_double),
        ("side_offset_um", ct.c_double),
        ("anti_fold_min_cos", ct.c_double),
        ("mesh_max_stretch", ct.c_double),
        ("has_target_level", ct.c_uint32),
        ("target_level", ct.c_double),
    ]


class _SheetLockOutV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("out_vertices", ct.POINTER(ct.c_double)),
        ("out_normals", ct.POINTER(ct.c_double)),
        ("out_shifts", ct.POINTER(ct.c_double)),
        ("out_ct_gain", ct.POINTER(ct.c_double)),
        ("out_ct_hit", ct.POINTER(ct.c_uint8)),
        ("out_clamped", ct.POINTER(ct.c_uint8)),
        ("max_abs_delta_sheets", ct.c_double),
        ("pcg_converged", ct.c_uint32),
        ("kernel_ms", ct.c_double),
    ]


class _RasterizeInV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("device", ct.c_int32),
        ("nv", ct.c_uint64),
        ("nf", ct.c_uint64),
        ("vertices", ct.POINTER(ct.c_double)),
        ("normals", ct.POINTER(ct.c_double)),
        ("uv", ct.POINTER(ct.c_double)),
        ("faces", ct.POINTER(ct.c_int32)),
        ("min_u", ct.c_double),
        ("min_v", ct.c_double),
        ("pitch_um", ct.c_double),
        ("width", ct.c_uint64),
        ("height", ct.c_uint64),
    ]


class _RasterizeOutV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("out_xyz", ct.POINTER(ct.c_double)),
        ("out_normals", ct.POINTER(ct.c_double)),
        ("out_mask", ct.POINTER(ct.c_double)),
        ("covered_pixels", ct.c_uint64),
        ("kernel_ms", ct.c_double),
    ]


class _OverlapInV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("device", ct.c_int32),
        ("nv", ct.c_uint64),
        ("nf", ct.c_uint64),
        ("faces", ct.POINTER(ct.c_int32)),
        ("uv", ct.POINTER(ct.c_double)),
        ("pair_budget", ct.c_uint64),
    ]


class _OverlapOutV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("has_overlap", ct.c_int32),
        ("budget_exceeded", ct.c_int32),
        ("total_pairs", ct.c_uint64),
        ("kernel_ms", ct.c_double),
    ]


class _LscmInV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("device", ct.c_int32),
        ("precision_mode", ct.c_int32),
        ("nv", ct.c_uint64),
        ("nf", ct.c_uint64),
        ("vertices", ct.POINTER(ct.c_double)),
        ("faces", ct.POINTER(ct.c_int32)),
        ("num_pins", ct.c_uint32),
        ("pin_vertices", ct.POINTER(ct.c_int32)),
        ("pin_uv", ct.POINTER(ct.c_double)),
    ]


class _LscmOutV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("out_uv", ct.POINTER(ct.c_double)),
        ("used_cudss", ct.c_int32),
        ("used_mixed_precision", ct.c_int32),
        ("relative_residual", ct.c_double),
        ("kernel_ms", ct.c_double),
    ]


class _FibreSlimInV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("device", ct.c_int32),
        ("precision_mode", ct.c_int32),
        ("nv", ct.c_uint64),
        ("nf", ct.c_uint64),
        ("faces", ct.POINTER(ct.c_int32)),
        ("grad", ct.POINTER(ct.c_double)),
        ("area2", ct.POINTER(ct.c_double)),
        ("seed_uv", ct.POINTER(ct.c_double)),
        ("align_weight", ct.c_double),
        ("max_iterations", ct.c_uint32),
        ("rtol", ct.c_double),
    ]


class _FibreSlimOutV1(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("out_uv", ct.POINTER(ct.c_double)),
        ("iterations", ct.c_uint32),
        ("converged", ct.c_int32),
        ("used_poisson_seed", ct.c_int32),
        ("used_cudss", ct.c_int32),
        ("used_mixed_precision", ct.c_int32),
        ("initial_energy", ct.c_double),
        ("final_energy", ct.c_double),
        ("kernel_ms", ct.c_double),
    ]


class _SlimInV2(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("device", ct.c_int32),
        ("precision_mode", ct.c_int32),
        ("max_iterations", ct.c_int32),
        ("tolerance", ct.c_double),
        ("timeout_s", ct.c_double),
        ("xyz", ct.POINTER(ct.c_double)),
        ("faces", ct.POINTER(ct.c_int32)),
        ("seed", ct.POINTER(ct.c_double)),
        ("xyz_count", ct.c_uint64),
        ("face_index_count", ct.c_uint64),
        ("seed_count", ct.c_uint64),
    ]


class _SlimOutV2(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("iterations", ct.c_int32),
        ("converged", ct.c_int32),
        ("nnz", ct.c_int32),
        ("used_cudss", ct.c_int32),
        ("used_mixed_precision", ct.c_int32),
        ("uv", ct.POINTER(ct.c_double)),
        ("history", ct.POINTER(ct.c_double)),
        ("uv_capacity", ct.c_uint64),
        ("history_capacity", ct.c_uint64),
        ("backtracks", ct.c_uint64),
        ("accepted", ct.c_uint64),
        ("clipped", ct.c_uint64),
        ("seconds", ct.c_double),
    ]


def surface_cuda_library_path(
    library: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve libwf_surface_cuda.so from explicit path or WF_SURFACE_CUDA_LIBRARY."""
    configured = (
        os.fspath(library)
        if library is not None
        else os.environ.get("WF_SURFACE_CUDA_LIBRARY")
    )
    if not configured:
        raise EngineError(
            "set WF_SURFACE_CUDA_LIBRARY or pass library= to load libwf_surface_cuda"
        )
    path = Path(configured).resolve(strict=True)
    if not path.is_file():
        raise EngineError("WF_SURFACE_CUDA_LIBRARY must name a regular file")
    return path


@cache
def _load_surface_cuda(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    try:
        lib.wf_surface_cuda_info.argtypes = [
            ct.c_int,
            ct.POINTER(_InfoV1),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.wf_surface_cuda_info.restype = ct.c_int
        lib.wf_surface_cuda_free.argtypes = [ct.c_void_p]
        lib.wf_surface_cuda_free.restype = None
        lib.wf_cuda_surface_nets_v1.argtypes = [
            ct.POINTER(_SurfaceNetsInV1),
            ct.POINTER(_SurfaceNetsOutV1),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.wf_cuda_surface_nets_v1.restype = ct.c_int
        lib.wf_cuda_sheet_lock_v1.argtypes = [
            ct.POINTER(_SheetLockInV1),
            ct.POINTER(_SheetLockOutV1),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.wf_cuda_sheet_lock_v1.restype = ct.c_int
        lib.wf_cuda_rasterize_v1.argtypes = [
            ct.POINTER(_RasterizeInV1),
            ct.POINTER(_RasterizeOutV1),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.wf_cuda_rasterize_v1.restype = ct.c_int
        lib.wf_cuda_overlap_check_v1.argtypes = [
            ct.POINTER(_OverlapInV1),
            ct.POINTER(_OverlapOutV1),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.wf_cuda_overlap_check_v1.restype = ct.c_int
        lib.wf_cuda_lscm_v1.argtypes = [
            ct.POINTER(_LscmInV1),
            ct.POINTER(_LscmOutV1),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.wf_cuda_lscm_v1.restype = ct.c_int
        lib.wf_cuda_fibre_slim_v1.argtypes = [
            ct.POINTER(_FibreSlimInV1),
            ct.POINTER(_FibreSlimOutV1),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.wf_cuda_fibre_slim_v1.restype = ct.c_int
        lib.wf_cuda_slim_v2.argtypes = [
            ct.POINTER(_SlimInV2),
            ct.POINTER(_SlimOutV2),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.wf_cuda_slim_v2.restype = ct.c_int
    except AttributeError as exc:
        raise EngineError(
            "library is not a valid libwf_surface_cuda v1 plugin"
        ) from exc
    return lib


def _prec(precision: SurfacePrecision) -> int:
    if precision not in _PRECISION_CODES:
        raise ValueError("precision must be 'auto', 'fp64', or 'mixed'")
    return _PRECISION_CODES[precision]


def _check_status(status: int, err: ct.Array[ct.c_char], op: str) -> None:
    if status != 0:
        msg = err.value.decode(errors="replace").strip()
        raise EngineError(
            f"{op} failed (status {status}): {msg or 'unknown GPU surface error'}"
        )


def _np():
    import numpy as np

    return np


def _f64(arr: Any, ndim: int | None = None, name: str = "array"):
    np = _np()
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {out.shape}")
    return out


def _i32(arr: Any, ndim: int | None = None, name: str = "array"):
    np = _np()
    out = np.ascontiguousarray(arr, dtype=np.int32)
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {out.shape}")
    return out


def _dbl_ptr(arr: Any):
    return arr.ctypes.data_as(ct.POINTER(ct.c_double))


def _i32_ptr(arr: Any):
    return arr.ctypes.data_as(ct.POINTER(ct.c_int32))


def _u8_ptr(arr: Any):
    return arr.ctypes.data_as(ct.POINTER(ct.c_uint8))


def surface_cuda_info(
    device: int = 0, *, library: str | os.PathLike[str] | None = None
) -> dict[str, Any]:
    """Query CUDA device capabilities, cuDSS availability and recommended precision."""
    lib = _load_surface_cuda(surface_cuda_library_path(library))
    out = _InfoV1(struct_size=ct.sizeof(_InfoV1))
    err = ct.create_string_buffer(_ERR_BUF)
    _check_status(
        lib.wf_surface_cuda_info(int(device), ct.byref(out), err, _ERR_BUF),
        err,
        "wf_surface_cuda_info",
    )
    rec_map = {0: "auto", 1: "fp64", 2: "mixed"}
    return {
        "device": int(out.device),
        "cc_major": int(out.cc_major),
        "cc_minor": int(out.cc_minor),
        "fp32_to_fp64_ratio": int(out.fp32_to_fp64_ratio),
        "has_cudss": bool(out.has_cudss),
        "recommended_precision": rec_map.get(int(out.recommended_precision), "auto"),
        "device_name": out.device_name.decode(errors="replace"),
    }


def surface_nets_cuda(
    field: Any,
    mask: Any | None = None,
    *,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    level: float,
    newton_steps: int = 4,
    normal_smooth_passes: int = 2,
    require_mask: bool = False,
    max_vertices: int = 16_000_000,
    max_faces: int = 32_000_000,
    device: int = 0,
    library: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run GPU Surface Nets extraction and return vertices, normals, observed_support, faces, kernel_ms."""
    np = _np()
    f = _f64(field, 3, "field")
    m = _f64(mask, 3, "mask") if mask is not None else None
    if m is not None and m.shape != f.shape:
        raise ValueError("mask shape must match field shape")
    lib = _load_surface_cuda(surface_cuda_library_path(library))
    inp = _SurfaceNetsInV1(
        struct_size=ct.sizeof(_SurfaceNetsInV1),
        device=int(device),
        nz=f.shape[0],
        ny=f.shape[1],
        nx=f.shape[2],
        field=_dbl_ptr(f),
        mask=_dbl_ptr(m) if m is not None else None,
        origin=(ct.c_double * 3)(*origin),
        spacing=(ct.c_double * 3)(*spacing),
        level=float(level),
        newton_steps=int(newton_steps),
        normal_smooth_passes=int(normal_smooth_passes),
        require_mask=1 if require_mask else 0,
        max_vertices=int(max_vertices),
        max_faces=int(max_faces),
    )
    out = _SurfaceNetsOutV1(struct_size=ct.sizeof(_SurfaceNetsOutV1))
    err = ct.create_string_buffer(_ERR_BUF)
    try:
        _check_status(
            lib.wf_cuda_surface_nets_v1(ct.byref(inp), ct.byref(out), err, _ERR_BUF),
            err,
            "wf_cuda_surface_nets_v1",
        )
        nv, nf = int(out.num_vertices), int(out.num_faces)
        vertices = (
            np.ctypeslib.as_array(out.vertices, shape=(nv, 3)).copy()
            if nv
            else np.empty((0, 3), dtype=np.float64)
        )
        normals = (
            np.ctypeslib.as_array(out.normals, shape=(nv, 3)).copy()
            if nv
            else np.empty((0, 3), dtype=np.float64)
        )
        support = (
            np.ctypeslib.as_array(out.observed_support, shape=(nv,)).copy()
            if nv
            else np.empty((0,), dtype=np.float64)
        )
        faces = (
            np.ctypeslib.as_array(out.faces, shape=(nf, 3)).copy()
            if nf
            else np.empty((0, 3), dtype=np.int32)
        )
        return {
            "vertices": vertices,
            "normals": normals,
            "observed_support": support,
            "faces": faces,
            "kernel_ms": float(out.kernel_ms),
        }
    finally:
        for ptr in (out.vertices, out.normals, out.observed_support, out.faces):
            if ptr:
                lib.wf_surface_cuda_free(ct.cast(ptr, ct.c_void_p))


def sheet_lock_cuda(
    vertices: Any,
    normals: Any,
    faces: Any,
    field: Any,
    *,
    field_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    field_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    sheet_step: float = 1.0,
    ct_volume: Any | None = None,
    ct_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ct_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    prob: Any | None = None,
    prob_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    prob_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    max_shift_sheets: float = 0.35,
    max_shift_um: float = 120.0,
    min_pitch_um: float = 40.0,
    max_pitch_um: float = 600.0,
    ct_sigma_um: float = 14.0,
    sample_step_um: float = 0.0,
    ct_weight: float = 1.0,
    prob_weight: float = 1.0,
    smoothness: float = 4.0,
    huber_um: float = 15.0,
    irls_iterations: int = 4,
    anchor_weight: float = 1e-3,
    side_offset_um: float = 0.0,
    anti_fold_min_cos: float = 0.35,
    mesh_max_stretch: float = 1.45,
    target_level: float | None = None,
    device: int = 0,
    library: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run GPU CT/probability ray-marching and screened-Poisson sheet locking."""
    np = _np()
    v = _f64(vertices, 2, "vertices")
    n = _f64(normals, 2, "normals")
    fa = _i32(faces, 2, "faces")
    f = _f64(field, 3, "field")
    ct_arr = _f64(ct_volume, 3, "ct_volume") if ct_volume is not None else None
    pr_arr = _f64(prob, 3, "prob") if prob is not None else None
    nv, nf = v.shape[0], fa.shape[0]
    out_v = np.empty((nv, 3), dtype=np.float64)
    out_n = np.empty((nv, 3), dtype=np.float64)
    out_s = np.empty((nv,), dtype=np.float64)
    out_g = np.empty((nv,), dtype=np.float64)
    out_hit = np.empty((nv,), dtype=np.uint8)
    out_clamp = np.empty((nv,), dtype=np.uint8)
    lib = _load_surface_cuda(surface_cuda_library_path(library))
    inp = _SheetLockInV1(
        struct_size=ct.sizeof(_SheetLockInV1),
        device=int(device),
        nv=nv,
        nf=nf,
        vertices=_dbl_ptr(v),
        normals=_dbl_ptr(n),
        faces=_i32_ptr(fa),
        f_nz=f.shape[0],
        f_ny=f.shape[1],
        f_nx=f.shape[2],
        field=_dbl_ptr(f),
        f_origin=(ct.c_double * 3)(*field_origin),
        f_spacing=(ct.c_double * 3)(*field_spacing),
        sheet_step=float(sheet_step),
        ct_nz=ct_arr.shape[0] if ct_arr is not None else 0,
        ct_ny=ct_arr.shape[1] if ct_arr is not None else 0,
        ct_nx=ct_arr.shape[2] if ct_arr is not None else 0,
        ct=_dbl_ptr(ct_arr) if ct_arr is not None else None,
        ct_origin=(ct.c_double * 3)(*ct_origin),
        ct_spacing=(ct.c_double * 3)(*ct_spacing),
        pr_nz=pr_arr.shape[0] if pr_arr is not None else 0,
        pr_ny=pr_arr.shape[1] if pr_arr is not None else 0,
        pr_nx=pr_arr.shape[2] if pr_arr is not None else 0,
        prob=_dbl_ptr(pr_arr) if pr_arr is not None else None,
        pr_origin=(ct.c_double * 3)(*prob_origin),
        pr_spacing=(ct.c_double * 3)(*prob_spacing),
        max_shift_sheets=float(max_shift_sheets),
        max_shift_um=float(max_shift_um),
        min_pitch_um=float(min_pitch_um),
        max_pitch_um=float(max_pitch_um),
        ct_sigma_um=float(ct_sigma_um),
        sample_step_um=float(sample_step_um),
        ct_weight=float(ct_weight),
        prob_weight=float(prob_weight),
        smoothness=float(smoothness),
        huber_um=float(huber_um),
        irls_iterations=int(irls_iterations),
        anchor_weight=float(anchor_weight),
        side_offset_um=float(side_offset_um),
        anti_fold_min_cos=float(anti_fold_min_cos),
        mesh_max_stretch=float(mesh_max_stretch),
        has_target_level=1 if target_level is not None else 0,
        target_level=float(target_level) if target_level is not None else 0.0,
    )
    out = _SheetLockOutV1(
        struct_size=ct.sizeof(_SheetLockOutV1),
        out_vertices=_dbl_ptr(out_v),
        out_normals=_dbl_ptr(out_n),
        out_shifts=_dbl_ptr(out_s),
        out_ct_gain=_dbl_ptr(out_g),
        out_ct_hit=_u8_ptr(out_hit),
        out_clamped=_u8_ptr(out_clamp),
    )
    err = ct.create_string_buffer(_ERR_BUF)
    _check_status(
        lib.wf_cuda_sheet_lock_v1(ct.byref(inp), ct.byref(out), err, _ERR_BUF),
        err,
        "wf_cuda_sheet_lock_v1",
    )
    return {
        "vertices": out_v,
        "normals": out_n,
        "shifts": out_s,
        "ct_gain": out_g,
        "ct_hit": out_hit.astype(bool),
        "clamped": out_clamp.astype(bool),
        "max_abs_delta_sheets": float(out.max_abs_delta_sheets),
        "pcg_converged": bool(out.pcg_converged),
        "kernel_ms": float(out.kernel_ms),
    }


def rasterize_cuda(
    vertices: Any,
    normals: Any,
    uv: Any,
    faces: Any,
    *,
    min_u: float,
    min_v: float,
    pitch_um: float,
    width: int,
    height: int,
    device: int = 0,
    library: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run GPU UV-to-grid rasterization."""
    np = _np()
    v = _f64(vertices, 2, "vertices")
    n = _f64(normals, 2, "normals")
    u = _f64(uv, 2, "uv")
    fa = _i32(faces, 2, "faces")
    w, h = int(width), int(height)
    out_xyz = np.empty((h, w, 3), dtype=np.float64)
    out_n = np.empty((h, w, 3), dtype=np.float64)
    out_m = np.empty((h, w), dtype=np.float64)
    lib = _load_surface_cuda(surface_cuda_library_path(library))
    inp = _RasterizeInV1(
        struct_size=ct.sizeof(_RasterizeInV1),
        device=int(device),
        nv=v.shape[0],
        nf=fa.shape[0],
        vertices=_dbl_ptr(v),
        normals=_dbl_ptr(n),
        uv=_dbl_ptr(u),
        faces=_i32_ptr(fa),
        min_u=float(min_u),
        min_v=float(min_v),
        pitch_um=float(pitch_um),
        width=w,
        height=h,
    )
    out = _RasterizeOutV1(
        struct_size=ct.sizeof(_RasterizeOutV1),
        out_xyz=_dbl_ptr(out_xyz),
        out_normals=_dbl_ptr(out_n),
        out_mask=_dbl_ptr(out_m),
    )
    err = ct.create_string_buffer(_ERR_BUF)
    _check_status(
        lib.wf_cuda_rasterize_v1(ct.byref(inp), ct.byref(out), err, _ERR_BUF),
        err,
        "wf_cuda_rasterize_v1",
    )
    return {
        "xyz": out_xyz,
        "normals": out_n,
        "mask": out_m,
        "covered_pixels": int(out.covered_pixels),
        "kernel_ms": float(out.kernel_ms),
    }


def overlap_check_cuda(
    faces: Any,
    uv: Any,
    *,
    pair_budget: int = 10_000_000,
    device: int = 0,
    library: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run GPU LBVH 2D triangle overlap check."""
    fa = _i32(faces, 2, "faces")
    u = _f64(uv, 2, "uv")
    lib = _load_surface_cuda(surface_cuda_library_path(library))
    inp = _OverlapInV1(
        struct_size=ct.sizeof(_OverlapInV1),
        device=int(device),
        nv=u.shape[0],
        nf=fa.shape[0],
        faces=_i32_ptr(fa),
        uv=_dbl_ptr(u),
        pair_budget=int(pair_budget),
    )
    out = _OverlapOutV1(struct_size=ct.sizeof(_OverlapOutV1))
    err = ct.create_string_buffer(_ERR_BUF)
    _check_status(
        lib.wf_cuda_overlap_check_v1(ct.byref(inp), ct.byref(out), err, _ERR_BUF),
        err,
        "wf_cuda_overlap_check_v1",
    )
    return {
        "has_overlap": bool(out.has_overlap),
        "budget_exceeded": bool(out.budget_exceeded),
        "total_pairs": int(out.total_pairs),
        "kernel_ms": float(out.kernel_ms),
    }


def lscm_cuda(
    vertices: Any,
    faces: Any,
    pin_vertices: Any,
    pin_uv: Any,
    *,
    precision: SurfacePrecision = "auto",
    device: int = 0,
    library: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run GPU two-pin LSCM parameterization."""
    np = _np()
    v = _f64(vertices, 2, "vertices")
    fa = _i32(faces, 2, "faces")
    pv = _i32(pin_vertices, 1, "pin_vertices")
    puv = _f64(pin_uv, 2, "pin_uv")
    if puv.shape != (pv.shape[0], 2):
        raise ValueError("pin_uv must have shape (num_pins, 2)")
    out_uv = np.empty((v.shape[0], 2), dtype=np.float64)
    lib = _load_surface_cuda(surface_cuda_library_path(library))
    inp = _LscmInV1(
        struct_size=ct.sizeof(_LscmInV1),
        device=int(device),
        precision_mode=_prec(precision),
        nv=v.shape[0],
        nf=fa.shape[0],
        vertices=_dbl_ptr(v),
        faces=_i32_ptr(fa),
        num_pins=pv.shape[0],
        pin_vertices=_i32_ptr(pv),
        pin_uv=_dbl_ptr(puv),
    )
    out = _LscmOutV1(struct_size=ct.sizeof(_LscmOutV1), out_uv=_dbl_ptr(out_uv))
    err = ct.create_string_buffer(_ERR_BUF)
    _check_status(
        lib.wf_cuda_lscm_v1(ct.byref(inp), ct.byref(out), err, _ERR_BUF),
        err,
        "wf_cuda_lscm_v1",
    )
    return {
        "uv": out_uv,
        "used_cudss": bool(out.used_cudss),
        "used_mixed_precision": bool(out.used_mixed_precision),
        "relative_residual": float(out.relative_residual),
        "kernel_ms": float(out.kernel_ms),
    }


def fibre_slim_cuda(
    faces: Any,
    grad: Any,
    area2: Any,
    *,
    nv: int,
    seed_uv: Any | None = None,
    align_weight: float = 0.25,
    max_iterations: int = 80,
    rtol: float = 1e-6,
    precision: SurfacePrecision = "auto",
    device: int = 0,
    library: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run GPU fibre-aligned SLIM (with optional GPU Real Poisson seed)."""
    np = _np()
    fa = _i32(faces, 2, "faces")
    g = _f64(grad, None, "grad")
    a2 = _f64(area2, 1, "area2")
    s_uv = _f64(seed_uv, 2, "seed_uv") if seed_uv is not None else None
    out_uv = np.empty((int(nv), 2), dtype=np.float64)
    lib = _load_surface_cuda(surface_cuda_library_path(library))
    inp = _FibreSlimInV1(
        struct_size=ct.sizeof(_FibreSlimInV1),
        device=int(device),
        precision_mode=_prec(precision),
        nv=int(nv),
        nf=fa.shape[0],
        faces=_i32_ptr(fa),
        grad=_dbl_ptr(g),
        area2=_dbl_ptr(a2),
        seed_uv=_dbl_ptr(s_uv) if s_uv is not None else None,
        align_weight=float(align_weight),
        max_iterations=int(max_iterations),
        rtol=float(rtol),
    )
    out = _FibreSlimOutV1(
        struct_size=ct.sizeof(_FibreSlimOutV1), out_uv=_dbl_ptr(out_uv)
    )
    err = ct.create_string_buffer(_ERR_BUF)
    _check_status(
        lib.wf_cuda_fibre_slim_v1(ct.byref(inp), ct.byref(out), err, _ERR_BUF),
        err,
        "wf_cuda_fibre_slim_v1",
    )
    return {
        "uv": out_uv,
        "iterations": int(out.iterations),
        "converged": bool(out.converged),
        "used_poisson_seed": bool(out.used_poisson_seed),
        "used_cudss": bool(out.used_cudss),
        "used_mixed_precision": bool(out.used_mixed_precision),
        "initial_energy": float(out.initial_energy),
        "final_energy": float(out.final_energy),
        "kernel_ms": float(out.kernel_ms),
    }


def slim_v2_cuda(
    xyz: Any,
    faces: Any,
    seed: Any,
    *,
    max_iterations: int = 200,
    tolerance: float = 1e-6,
    timeout_s: float = 0.0,
    precision: SurfacePrecision = "auto",
    device: int = 0,
    library: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run GPU mixed-precision or FP64 SLIM v2 refinement."""
    np = _np()
    v = _f64(xyz, 2, "xyz")
    fa = _i32(faces, 2, "faces")
    sd = _f64(seed, 2, "seed")
    nv = v.shape[0]
    out_uv = np.empty((nv, 2), dtype=np.float64)
    hist_cap = max(int(max_iterations) + 2, 16)
    out_hist = np.empty((hist_cap,), dtype=np.float64)
    lib = _load_surface_cuda(surface_cuda_library_path(library))
    inp = _SlimInV2(
        struct_size=ct.sizeof(_SlimInV2),
        device=int(device),
        precision_mode=_prec(precision),
        max_iterations=int(max_iterations),
        tolerance=float(tolerance),
        timeout_s=float(timeout_s),
        xyz=_dbl_ptr(v),
        faces=_i32_ptr(fa),
        seed=_dbl_ptr(sd),
        xyz_count=v.size,
        face_index_count=fa.size,
        seed_count=sd.size,
    )
    out = _SlimOutV2(
        struct_size=ct.sizeof(_SlimOutV2),
        uv=_dbl_ptr(out_uv),
        history=_dbl_ptr(out_hist),
        uv_capacity=out_uv.size,
        history_capacity=hist_cap,
    )
    err = ct.create_string_buffer(_ERR_BUF)
    _check_status(
        lib.wf_cuda_slim_v2(ct.byref(inp), ct.byref(out), err, _ERR_BUF),
        err,
        "wf_cuda_slim_v2",
    )
    steps = int(out.iterations)
    return {
        "uv": out_uv,
        "iterations": steps,
        "converged": bool(out.converged),
        "nnz": int(out.nnz),
        "used_cudss": bool(out.used_cudss),
        "used_mixed_precision": bool(out.used_mixed_precision),
        "history": out_hist[: min(steps + 1, hist_cap)].copy(),
        "backtracks": int(out.backtracks),
        "accepted": int(out.accepted),
        "clipped": int(out.clipped),
        "seconds": float(out.seconds),
    }
