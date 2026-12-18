"""Compare iterative C++ cuDSS SLIM to the installed CuPy solver and a dense oracle."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.ci import check_slim_cuda as baseline
from tools.ci import direct_slim as native

XYZ = np.array([[0, 0, 0], [1, 0, 0], [0.9, 1.1, 0.2], [0, 1.3, 0]])
FACES = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
SEED = np.array([[0, 0], [1.38, 0.1], [1.2, 0.6], [0.05, 1.0]])


def dense(seed=SEED):
    # Independent local SVD and dense normal equations without the CSR maps.
    normal = np.eye(8) * 1e-4
    rhs = seed.ravel() * 1e-4
    for face in FACES:
        a, b, c = XYZ[face]
        first, second = b - a, c - a
        area = np.linalg.norm(np.cross(first, second))
        length = np.linalg.norm(first)
        basis = np.array([[length, 0.0], [first @ second / length, area / length]])
        gradients = np.linalg.solve(
            basis, np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
        ).T
        jacobian = seed[face].T @ gradients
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


def sheet(height: int, width: int, *, perforated: bool = False, warped: bool = False):
    """A rolled strip, optionally with a through-hole and nonzero intrinsic curvature."""
    y, x = np.indices((height, width), dtype=np.float64).reshape(2, -1)
    i = np.arange(height * width).reshape(height, width)[:-1, :-1].ravel()
    if perforated:
        hole = (abs(x[i] - width // 2) <= 2) & (abs(y[i] - height // 2) <= 1)
        i = i[~hole]
    faces = np.vstack(
        [
            np.column_stack(tri)
            for tri in ((i, i + 1, i + width), (i + 1, i + width + 1, i + width))
        ]
    )
    used, compact = np.unique(faces.ravel(), return_inverse=True)
    faces = compact.reshape(-1, 3).astype(np.int32)
    x, y = x[used], y[used]
    radius = width / 3
    angle = x / radius
    radial = radius + (0.48 * np.sin(0.35 * x) * np.cos(0.54 * y) if warped else 0)
    xyz = np.column_stack([radial * np.sin(angle), y, radial * np.cos(angle)])
    seed = np.column_stack([1.21 * x + 0.09 * y, 0.83 * y + 0.07 * np.sin(0.8 * x)])
    return xyz, faces, seed


CLIPPED = np.array([[-0.105, 1.529], [-1.179, 2.044], [-1.680, 2.142], [0.292, -2.477]])
BACKTRACK = np.array([[1.315, 1.972], [2.39, 1.842], [-1.151, 2.699], [2.344, 1.422]])


def fixtures():
    yield "two-triangles-one-step", (XYZ, FACES, SEED), 1, 0.0
    yield "two-triangles-converged", (XYZ, FACES, SEED), 200, 1e-6
    yield "flip-bound", (XYZ, FACES, CLIPPED), 5, 0.0
    yield "backtrack", (XYZ, FACES, BACKTRACK), 5, 0.0
    yield "cylinder", sheet(17, 18), 200, 1e-6
    yield "perforated", sheet(19, 23, perforated=True, warped=True), 12, 0.0
    yield "rolled-sheet", sheet(97, 97, warped=True), 12, 0.0


def frozen(path: Path, sha256: str):
    xyz, faces, seed = baseline.seed_mesh(baseline.pinned_bytes(path, sha256))
    seed = np.asarray(seed, dtype=np.float64)
    return (
        np.asarray(xyz, dtype=np.float64),
        np.asarray(faces, dtype=np.int32),
        seed - seed.min(axis=0),
    )


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes()).hexdigest()


def quality(mesh, result, limit: int, tolerance: float) -> dict:
    xyz, faces, seed = mesh
    uv, history = result["uv"], result["energies"]
    steps = result["iterations"]
    if (
        type(steps) is not int
        or not 1 <= steps <= limit
        or uv.shape != seed.shape
        or uv.dtype != np.float64
        or not np.isfinite(uv).all()
        or np.any(uv.min(axis=0) != 0)
        or history.shape != (steps + 1,)
        or history.dtype != np.float64
        or not np.isfinite(history).all()
        or np.any(history <= 0)
        or np.any(np.diff(history) > 0)
        or not 0 <= result["backtracks"] <= 12 * steps
    ):
        raise ValueError("invalid SLIM history or UV support")
    # Apply the reference stopping rule independently, including the minimum of two steps.
    stops = np.flatnonzero(-np.diff(history)[1:] / history[1:-1] < tolerance) + 2
    if (
        (steps < limit and not len(stops))
        or (len(stops) and steps != stops[0])
        or result["converged"] is not bool(len(stops))
    ):
        raise ValueError("invalid SLIM stopping decision")
    initial = baseline.mesh_energy(xyz, faces, seed)
    final = baseline.mesh_energy(xyz, faces, uv)
    if not (
        final < initial
        and math.isclose(initial, history[0], rel_tol=1e-10)
        and math.isclose(final, history[-1], rel_tol=1e-10)
    ):
        raise ValueError("invalid decoded SLIM objective")
    edges = uv[faces[:, 1:]] - uv[faces[:, :1]]
    det = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 1, 0] * edges[:, 0, 1]
    return {
        "uv_sha256": digest(uv),
        "initial_energy": initial,
        "final_energy": final,
        "inverted": 0,
        "min_signed_area": float(det.min()) / 2,
        "energies": history.tolist(),
        "iterations": steps,
        "converged": result["converged"],
        "nnz": result["nnz"],
        "backtracks": result["backtracks"],
    }


def compare(name, mesh, direct, reference, limit, tolerance, atol=None):
    measured = quality(mesh, direct, limit, tolerance)
    expected = quality(mesh, reference, limit, tolerance)
    if any(
        measured[k] != expected[k]
        for k in ("iterations", "converged", "nnz", "backtracks")
    ):
        raise ValueError(f"{name}: CuPy and direct solve decisions differ")
    if (
        direct["analyses"] != 1
        or direct["factorizations"] != direct["iterations"]
        or direct["accepted"] != np.count_nonzero(np.diff(direct["energies"]) < 0)
        or direct["clipped"] > direct["iterations"]
        or (name == "flip-bound" and not direct["clipped"])
        or (name == "backtrack" and not direct["backtracks"])
        or (name in ("two-triangles-converged", "cylinder") and not direct["converged"])
    ):
        raise ValueError(f"{name}: unexpected solver counters")
    extent = float(np.max(np.ptp(reference["uv"], axis=0)))
    if atol is None:
        atol = 1e-8 * max(1.0, extent)
    errors = np.linalg.norm(direct["uv"] - reference["uv"], axis=1)
    relative = np.abs(direct["energies"] / reference["energies"] - 1.0)
    if not (0 <= errors.max() <= atol and relative.max() <= 1e-8):
        raise ValueError(
            f"{name}: UV or history mismatch ({errors.max():.6g}, {relative.max():.6g})"
        )
    xyz, faces, seed = mesh
    return {
        "case": name,
        "vertices": len(xyz),
        "faces": len(faces),
        "input_sha256": {
            "xyz": digest(xyz),
            "faces": digest(faces),
            "seed": digest(seed),
        },
        "limit": limit,
        "tolerance": tolerance,
        "max_uv_difference": float(errors.max()),
        "rms_uv_difference": math.sqrt(float(np.mean(errors**2))),
        "p99_uv_difference": float(np.quantile(errors, 0.99)),
        "max_relative_energy_difference": float(relative.max()),
        "uv_bound": atol,
        "direct": measured,
        "reference": expected,
    }


def counters(n: int, nf: int, result: dict) -> None:
    """Check the expected bytes of user buffers, independent of CUDA's allocator."""
    nnz, steps = result["nnz"], result["iterations"]
    upload = 4 * (27 * nf + 5 * n + 3 * nnz + 3) + 8 * (2 * n + 7 * nf)
    arrays = upload + 8 * (9 * nf + nnz + 6 * n + 2 * ((nf + 255) // 256))
    # One initial objective, one flip bound per step, one objective per trial,
    # final UVs and (only in the one-step oracle) the system and raw solution.
    trials = result["accepted"] + result["backtracks"]
    diagnostic = (
        (nnz + 4 * n + (2 * n + nf) * trials) if result["trace"] is not None else 0
    )
    download = 8 * (1 + steps + trials + 2 * n + diagnostic)
    if (
        result["upload_bytes"] != upload
        or result["download_bytes"] != download
        or result["array_bytes"] != arrays
        or result["sampled_device_delta_bytes"] < 0
        or any(not 0 <= result[key] < math.inf for key in native.TIMINGS)
        or not 0 < result["compile_s"] <= result["setup_s"] <= result["seconds"]
        or not 0 < result["iteration_s"] <= result["seconds"]
    ):
        raise ValueError("invalid direct timings, buffers or transfers")


def same_result(first, repeat) -> None:
    for key in ("uv", "energies"):
        if first[key].tobytes() != repeat[key].tobytes():
            raise ValueError("nonrepeatable direct SLIM output")
    for key in ("nnz", "iterations", "converged", *native.COUNTERS):
        if key != "sampled_device_delta_bytes" and first[key] != repeat[key]:
            raise ValueError("nonrepeatable direct SLIM execution")


def check_case(solve, backend, name, mesh, limit, tolerance, atol=None):
    import cupy as cp
    from winding_field.native_patches import admit_memory

    xyz, faces, _seed = mesh
    admit_memory(1536 * len(faces) + 128 * len(xyz), phase="direct SLIM comparison")
    trace = name == "two-triangles-one-step"
    before = tuple(map(digest, mesh))
    options = {"iterations": limit, "tolerance": tolerance}
    free = cp.cuda.runtime.memGetInfo()[0]
    sampled = [0]

    def sample():
        sampled.append(free - cp.cuda.runtime.memGetInfo()[0])

    reference = backend.solve(*mesh, **options, profile=True, check=sample)
    sample()
    if before != tuple(map(digest, mesh)):
        raise ValueError("CuPy modified the inputs")
    direct = native.direct(solve, *mesh, **options, trace_nnz=32 if trace else 0)
    counters(len(xyz), len(faces), direct)
    report = compare(name, mesh, direct, reference, limit, tolerance, atol)
    if trace:
        geometry = backend.prepare(xyz, faces)
        report["dense_oracle"] = validate(geometry, direct["trace"], reference)
    repeat = native.direct(solve, *mesh, **options, trace_nnz=32 if trace else 0)
    counters(len(xyz), len(faces), repeat)
    same_result(direct, repeat)
    if before != tuple(map(digest, mesh)):
        raise ValueError("direct solver modified the inputs")
    report["direct"].update(
        {key: direct[key] for key in (*native.COUNTERS, *native.TIMINGS)}
    )
    report["direct"].update(repeat_identical=True, repeat_seconds=repeat["seconds"])
    profile = {
        key: float(reference[key])
        for key in ("host_setup_s", "setup_s", "iteration_s", "seconds")
    }
    phases = {k: float(v) for k, v in reference["phases_s"].items()}
    if set(phases) != {"local_and_assembly", "factor_and_solve", "line_search"} or any(
        not 0 <= t < math.inf for t in (*profile.values(), *phases.values())
    ):
        raise ValueError("invalid CuPy timings")
    report["reference"].update(
        profile,
        phases_s=phases,
        sampled_device_delta_bytes=int(max(sampled)),
    )
    return report


def run(
    seed: Path | None = None,
    seed_sha256: str | None = None,
    atol_um: float | None = None,
):
    import torch

    revision = baseline.clean_revision()
    subprocess.run(
        [
            "bash",
            ROOT / "tools/ci/gpu_environment.sh",
            sys.executable,
            "--verify",
            torch.version.cuda or "",
        ],
        check=True,
    )
    backend, identity, hashes = baseline.installed_backend()
    kernels = baseline.pinned_bytes(
        Path(backend.__file__).with_name("slim_cuda.cu"), hashes["slim_cuda.cu"]
    )
    # Resolve driver symbols in the candidate independently of the pinned
    # runtime, NVRTC and cuDSS shared libraries loaded by the reference.
    driver = ct.CDLL("libcuda.so.1", mode=ct.RTLD_GLOBAL)
    with tempfile.TemporaryDirectory(prefix="direct-cudss-") as tmp:
        binary = Path(tmp) / "probe.so"
        native.build(binary, kernels)
        sha = hashlib.sha256(binary.read_bytes()).hexdigest()
        solve = native.bind(binary)
        cases = [check_case(solve, backend, *case) for case in fixtures()]
        if seed is not None:
            cases.append(
                check_case(
                    solve,
                    backend,
                    "frozen-obj",
                    frozen(seed, seed_sha256),
                    200,
                    1e-6,
                    atol_um,
                )
            )
    del driver
    if baseline.clean_revision() != revision:
        raise ValueError("candidate changed during comparison")
    return {
        "status": "PASS",
        "candidate": revision,
        "reference_runtime": identity,
        "candidate_backend": "cpp-cudss-direct-v1",
        "reference_sha256": hashes,
        "binary_sha256": sha,
        "seed_sha256": seed_sha256,
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path)
    parser.add_argument("--seed-sha256")
    parser.add_argument("--atol-um", type=float)
    args = parser.parse_args()
    if any(x is not None for x in vars(args).values()) and not (
        args.seed
        and args.seed_sha256
        and args.atol_um is not None
        and 0 <= args.atol_um < math.inf
    ):
        parser.error(
            "frozen replay requires --seed, --seed-sha256 and finite nonnegative --atol-um"
        )
    try:
        print(json.dumps(run(**vars(args)), sort_keys=True, allow_nan=False))
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        print(json.dumps({"status": "FAIL", "reason": str(error)}))
        raise SystemExit(1)
