"""Compare one direct C++ cuDSS step to the installed CuPy SLIM and a dense oracle."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import check_slim_cuda as baseline
from tools import gpu_environment

SOURCE = ROOT / "engine/backends/cuda/slim"
XYZ = np.array([[0, 0, 0], [1, 0, 0], [0.9, 1.1, 0.2], [0, 1.3, 0]])
FACES = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
SEED = np.array([[0, 0], [1.38, 0.1], [1.2, 0.6], [0.05, 1.0]])


def dense():
    # Independent local SVD and dense normal equations without the CSR maps.
    normal = np.eye(8) * 1e-4
    rhs = SEED.ravel() * 1e-4
    for face in FACES:
        a, b, c = XYZ[face]
        first, second = b - a, c - a
        area = np.linalg.norm(np.cross(first, second))
        length = np.linalg.norm(first)
        basis = np.array([[length, 0.0], [first @ second / length, area / length]])
        gradients = np.linalg.solve(
            basis, np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
        ).T
        jacobian = SEED[face].T @ gradients
        u, s, vt = np.linalg.svd(jacobian)
        w = np.where(abs(s - 1) < 1e-8, 1, 1 + 1 / s + 1 / s**2 + 1 / s**3)
        q = (u * w) @ u.T
        target = q @ u @ vt
        dof = (face[:, None] * 2 + np.arange(2)).ravel()
        normal[np.ix_(dof, dof)] += area * np.kron(gradients @ gradients.T, q)
        rhs[dof] += (area * gradients @ target.T).ravel()
    return normal, rhs


def check_geometry(geometry):
    grad, area, offsets, refs, rows, cols, ptr, rhs_offsets, rhs_refs = geometry
    for arr, shape in zip(
        geometry,
        ((2, 6), (2,), (33,), (50,), (32,), (32,), (9,), (5,), (6,)),
        strict=True,
    ):
        if (
            arr.shape != shape
            or arr.dtype != (np.float64 if arr is grad or arr is area else np.int32)
            or not arr.flags.c_contiguous
        ):
            raise ValueError("invalid probe buffers")
    if not np.isfinite(grad).all() or not np.isfinite(area).all() or (area <= 0).any():
        raise ValueError("invalid face geometry")
    # Enumerate the upper triangle by scalar degree of freedom. Check all
    # references, including the sentinel for the proximal diagonal.
    links = {}
    for i in range(6):
        for j in range(6):
            for f, face in enumerate(FACES):
                r = 2 * face[i // 2] + i % 2
                c = 2 * face[j // 2] + j % 2
                if r <= c:
                    links.setdefault((r, c), []).append(9 * f + 3 * (i // 2) + j // 2)
    for i in range(8):
        links[(i, i)].append(-1)
    pairs = sorted(links)
    if list(zip(rows, cols, strict=True)) != pairs:
        raise ValueError("invalid upper triangle")
    if not np.array_equal(ptr, np.searchsorted(rows, np.arange(9))):
        raise ValueError("invalid row pointers")
    expected = [v for pair in pairs for v in links[pair]]
    starts = np.cumsum([0] + [len(links[pair]) for pair in pairs])
    if not np.array_equal(offsets, starts) or not np.array_equal(refs, expected):
        raise ValueError("invalid matrix references")
    ordered = sorted(range(6), key=FACES.ravel().__getitem__)
    if not np.array_equal(rhs_refs, ordered) or not np.array_equal(
        rhs_offsets, np.searchsorted(np.sort(FACES.ravel()), np.arange(5))
    ):
        raise ValueError("invalid RHS references")


class Chart(ct.Structure):
    _fields_ = [
        (key, ct.c_void_p)
        for key in (
            "indices",
            "uv",
            "grad",
            "area",
            "offsets",
            "refs",
            "rows",
            "cols",
            "ptr",
            "rhs_offsets",
            "rhs_refs",
            "values",
            "rhs",
            "solution",
            "trial",
            "energies",
        )
    ]


def direct(binary: Path, kernels: bytes, geometry):
    check_geometry(geometry)
    output = [np.full(k, np.nan) for k in (32, 8, 8, 8, 2)]
    buffers = (FACES, SEED, *geometry, *output)
    chart = Chart(*(a.ctypes.data for a in buffers))
    # Resolve libcuda against the host driver. The pinned wheel libraries
    # have already been loaded by the reference's package checks.
    driver = ct.CDLL("libcuda.so.1", mode=ct.RTLD_GLOBAL)
    step = ct.CDLL(str(binary)).wf_slim_step
    step.argtypes = [ct.c_char_p, ct.POINTER(Chart), ct.POINTER(ct.c_char)]
    step.restype = ct.c_int
    error = ct.create_string_buffer(512)
    if step(kernels, ct.byref(chart), error):
        raise RuntimeError(error.value.decode(errors="replace"))
    del driver
    return output


def validate(geometry, output, reference):
    check_geometry(geometry)
    values, rhs, solution, trial, energies = output
    if any(
        a.shape != (k,) or a.dtype != np.float64 or not np.isfinite(a).all()
        for a, k in zip(output, (32, 8, 8, 8, 2), strict=True)
    ):
        raise ValueError("invalid direct solution")
    rows, cols = geometry[4:6]
    expected, b = dense()
    matrix = np.zeros_like(expected)
    matrix[rows, cols] = matrix[cols, rows] = values
    if not np.allclose(matrix, expected, atol=1e-11, rtol=1e-11) or not np.allclose(
        rhs, b, atol=1e-11, rtol=1e-11
    ):
        raise ValueError("SLIM assembly mismatch")
    scale = np.linalg.norm(matrix) * np.linalg.norm(solution) + np.linalg.norm(rhs)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid cuDSS backward error scale")
    residual = np.linalg.norm(matrix @ solution - rhs) / scale
    if not math.isfinite(residual) or residual > 1e-10:
        raise ValueError("cuDSS backward error")
    if not np.allclose(trial, solution, atol=1e-12, rtol=0):
        raise ValueError("unexpected clipped step")
    uv = trial.reshape(4, 2)
    uv = uv - uv.min(axis=0)
    initial = baseline.mesh_energy(XYZ, FACES, SEED)
    final = baseline.mesh_energy(XYZ, FACES, uv)
    observed = 2 * energies.sum() / geometry[1].sum()
    if not final < initial or not math.isclose(final, observed, rel_tol=1e-10):
        raise ValueError("invalid decoded UV objective")
    if (
        reference["iterations"] != 1
        or reference["backtracks"] != 0
        or reference["nnz"] != 32
        or len(reference["energies"]) != 2
        or not math.isclose(initial, float(reference["energies"][0]), rel_tol=1e-8)
        or reference["uv"].shape != uv.shape
        or reference["uv"].dtype != np.float64
        or not np.isfinite(reference["uv"]).all()
        or not math.isclose(final, float(reference["energies"][-1]), rel_tol=1e-8)
    ):
        raise ValueError("CuPy reference disagrees")
    difference = float(np.max(np.abs(uv - reference["uv"])))
    if difference > 1e-8:
        raise ValueError("CuPy UV mismatch")
    return {
        "initial_energy": initial,
        "final_energy": final,
        "inverted": 0,
        "max_uv_difference": difference,
        "backward_error": float(residual),
        "max_matrix_difference": float(np.max(np.abs(matrix - expected))),
        "max_rhs_difference": float(np.max(np.abs(rhs - b))),
    }


def build(binary: Path):
    def locate(name, path):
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
    cmd = [
        os.environ.get("CXX", "c++"),
        "-std=c++20",
        "-O2",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fPIC",
        "-shared",
        *(f"-I{locate(name, path + '/include')}" for name, path in packages),
        str(SOURCE / "step.cpp"),
        str(SOURCE / "factor.cpp"),
        locate("cudss", "cu12/lib/libcudss.so.1"),
        locate("cuda-nvrtc", "cuda_nvrtc/lib/libnvrtc.so.12"),
        locate("cuda-runtime", "cuda_runtime/lib/libcudart.so.12"),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)


def run():
    import torch

    revision = baseline.clean_revision()
    gpu_environment.verify(torch.version.cuda)
    backend, identity, hashes = baseline.installed_backend()
    geometry = backend.prepare(XYZ, FACES)
    check_geometry(geometry)
    kernels = baseline.pinned_bytes(
        Path(backend.__file__).with_name("slim_cuda.cu"), hashes["slim_cuda.cu"]
    )
    reference = backend.solve(XYZ, FACES, SEED, iterations=1)
    with tempfile.TemporaryDirectory(prefix="direct-cudss-") as tmp:
        binary = Path(tmp) / "probe.so"
        build(binary)
        sha = hashlib.sha256(binary.read_bytes()).hexdigest()
        output = direct(binary, kernels, geometry)
    return {
        "status": "PASS",
        "candidate": revision,
        "case": "two-triangles-one-step",
        "reference_runtime": identity,
        "candidate_backend": "cpp-cudss-direct",
        "reference_sha256": hashes,
        "binary_sha256": sha,
        "metrics": validate(geometry, output, reference),
    }


if __name__ == "__main__":
    try:
        print(json.dumps(run(), sort_keys=True, allow_nan=False))
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        print(json.dumps({"status": "FAIL", "reason": str(error)}))
        raise SystemExit(1)
