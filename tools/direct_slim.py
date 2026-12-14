"""Private ctypes bridge to the independently built C++ cuDSS comparison."""

from __future__ import annotations

import ctypes as ct
import math
import os
import subprocess
from importlib.metadata import distribution
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "engine/backends/cuda/slim"
FLAGS = ("-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off", "-fPIC", "-shared")


def build(binary: Path, kernels: bytes) -> None:
    def locate(name: str, path: str) -> str:
        return str(
            distribution("nvidia-" + name + "-cu12")
            .locate_file("nvidia/" + path)
            .resolve(strict=True)
        )

    packages = (
        ("cuda-runtime", "cuda_runtime"),
        ("cuda-nvcc", "cuda_nvcc"),
        ("cuda-nvrtc", "cuda_nvrtc"),
        ("cudss", "cu12"),
    )
    source = kernels + b"\n" + (SOURCE / "reduce.cu").read_bytes()
    if not kernels or b"\0" in source or b')wf_probe"' in source:
        raise ValueError("invalid kernel source")
    (binary.parent / "wf_slim_kernels.h").write_bytes(
        b'constexpr char wf_slim_kernels[] = R"wf_probe(' + source + b')wf_probe";\n'
    )
    cmd = [
        os.environ.get("CXX", "c++"),
        *FLAGS,
        f"-I{binary.parent}",
        *(f"-I{locate(name, path + '/include')}" for name, path in packages),
        str(SOURCE / "step.cpp"),
        str(SOURCE / "solver.cpp"),
        str(SOURCE / "factor.cpp"),
        locate("cudss", "cu12/lib/libcudss.so.1"),
        locate("cuda-nvrtc", "cuda_nvrtc/lib/libnvrtc.so.12"),
        locate("cuda-runtime", "cuda_runtime/lib/libcudart.so.12"),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)


class Chart(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("max_iterations", ct.c_int32),
        ("tolerance", ct.c_double),
        ("timeout_s", ct.c_double),
        ("xyz", ct.c_void_p),
        ("faces", ct.c_void_p),
        ("seed", ct.c_void_p),
        ("xyz_count", ct.c_uint64),
        ("face_index_count", ct.c_uint64),
        ("seed_count", ct.c_uint64),
    ]


COUNTERS = (
    "backtracks",
    "accepted",
    "clipped",
    "analyses",
    "factorizations",
    "array_bytes",
    "upload_bytes",
    "download_bytes",
    "sampled_device_delta_bytes",
)
TIMINGS = (
    "host_setup_s",
    "compile_s",
    "setup_s",
    "assembly_s",
    "factor_s",
    "search_s",
    "iteration_s",
    "seconds",
)


class Output(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("iterations", ct.c_int32),
        ("converged", ct.c_int32),
        ("nnz", ct.c_int32),
        ("uv", ct.c_void_p),
        ("history", ct.c_void_p),
        ("trace", ct.c_void_p),
        ("uv_capacity", ct.c_uint64),
        ("history_capacity", ct.c_uint64),
        ("trace_capacity", ct.c_uint64),
        *((key, ct.c_uint64) for key in COUNTERS),
        *((key, ct.c_double) for key in TIMINGS),
    ]


def bind(binary: Path):
    solve = ct.CDLL(str(binary)).wf_slim_solve_v1
    solve.argtypes = [
        ct.POINTER(Chart),
        ct.POINTER(Output),
        ct.POINTER(ct.c_char),
        ct.c_size_t,
    ]
    solve.restype = ct.c_int
    return solve


def direct(
    solve,
    xyz: np.ndarray,
    faces: np.ndarray,
    seed: np.ndarray,
    *,
    iterations: int,
    tolerance: float,
    trace_nnz: int = 0,
    timeout_s: float = 1800.0,
) -> dict:
    if (
        type(iterations) is not int
        or not 0 < iterations <= np.iinfo(np.int32).max
        or not (tolerance >= 0 and math.isfinite(tolerance))
        or not (timeout_s > 0 and math.isfinite(timeout_s))
        or type(trace_nnz) is not int
        or not 0 <= trace_nnz <= np.iinfo(np.int32).max
        or (trace_nnz and iterations != 1)
    ):
        raise ValueError("invalid direct SLIM controls")
    for array, columns, dtype in (
        (xyz, 3, np.float64),
        (faces, 3, np.int32),
        (seed, 2, np.float64),
    ):
        if (
            not isinstance(array, np.ndarray)
            or array.ndim != 2
            or array.shape[1] != columns
            or array.dtype != dtype
            or not array.flags.c_contiguous
            or not array.flags.aligned
        ):
            raise ValueError("invalid direct SLIM buffers")
    query = Chart(
        ct.sizeof(Chart),
        iterations,
        tolerance,
        timeout_s,
        xyz.ctypes.data,
        faces.ctypes.data,
        seed.ctypes.data,
        xyz.size,
        faces.size,
        seed.size,
    )
    uv = np.full_like(seed, np.nan)
    history = np.full(iterations + 1, np.nan)
    trace = np.full(trace_nnz + 3 * seed.size + len(faces) if trace_nnz else 0, np.nan)
    out = Output(
        struct_size=ct.sizeof(Output),
        uv=uv.ctypes.data,
        history=history.ctypes.data,
        trace=trace.ctypes.data if trace.size else None,
        uv_capacity=uv.size,
        history_capacity=history.size,
        trace_capacity=trace.size,
    )
    error = ct.create_string_buffer(512)
    if solve(ct.byref(query), ct.byref(out), error, len(error)):
        raise RuntimeError(error.value.decode(errors="replace"))
    if (
        not 0 < out.iterations <= iterations
        or out.converged not in (0, 1)
        or (trace_nnz and out.nnz != trace_nnz)
    ):
        raise ValueError("invalid direct SLIM result")
    return {
        "uv": uv,
        "energies": history[: out.iterations + 1],
        "iterations": out.iterations,
        "converged": bool(out.converged),
        "nnz": out.nnz,
        **{key: getattr(out, key) for key in (*COUNTERS, *TIMINGS)},
        "trace": np.split(trace, [trace_nnz + i * seed.size for i in range(4)])
        if trace.size
        else None,
    }
