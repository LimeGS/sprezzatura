"""Run the installed native CUDA solver on a planar chart or replay a frozen scroll crop."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path


def planar_energy(uv):
    """Twice the symmetric Dirichlet energy on a unit right triangle, per CLI convention."""
    (u0, v0), (u1, v1), (u2, v2) = uv
    a, b, c, d = u1 - u0, u2 - u0, v1 - v0, v2 - v0
    determinant = a * d - b * c
    if not math.isfinite(determinant) or determinant <= 0:
        raise ValueError("nonpositive or nonfinite signed UV area")
    return 2 * (a * a + b * b + c * c + d * d) * (1 + 1 / determinant**2)


def validate(seed, uv, receipt):
    initial, final = planar_energy(seed), planar_energy(uv)
    if not (
        receipt["backend"] == "cuda-resident"
        and receipt["precision"] == "float64"
        and receipt["converged"] is True
        and receipt["steps"] >= 2
        and math.isclose(initial, receipt["energy_first"], rel_tol=1e-8)
        and math.isclose(final, receipt["energy_last"], rel_tol=1e-8)
        and final < initial
        and math.isclose(final, 8.0, rel_tol=1e-6)
    ):
        raise ValueError("GPU receipt or decoded planar objective failed")
    return {"initial_energy": initial, "final_energy": final, "inverted": 0}


def check_files(source, installed, names):
    hashes = {}
    for name in names:
        expected = (source / name).read_bytes()
        if (installed / name).read_bytes() != expected:
            raise ValueError(f"installed CLI differs from the candidate at {name}")
        hashes[name] = hashlib.sha256(expected).hexdigest()
    return hashes


ROOT = Path(__file__).resolve().parents[1]


def installed_backend():
    if "WINDING_SLIM_BACKEND" in os.environ:
        raise ValueError("unset WINDING_SLIM_BACKEND before verifying the default")
    from winding_field.flattening import slim_cuda

    source = ROOT / "components/cli/src/winding_field/flattening"
    installed = Path(slim_cuda.__file__).resolve().parent
    hashes = check_files(
        source,
        installed,
        [
            "native_charts.py",
            "native_global.py",
            "slim_cuda.py",
            "slim_cuda.cu",
            "_cudss.py",
        ],
    )
    identity = slim_cuda.identity()
    if not (
        identity["recipe"] == slim_cuda.RECIPE == "cuda-resident-fp64-v1"
        and identity["backend"] == "cuda-resident"
        and identity["precision"] == "float64"
    ):
        raise ValueError("unexpected runtime identity")
    return slim_cuda, identity, hashes


def solve_chart(
    solver, identity, vertices, faces, seed, *, iterations=200, tolerance=1e-6
):
    """Use the resident solver directly, in the chart's original coordinate frame."""
    import numpy as np
    from winding_field.native_patches import admit_memory

    admit_memory(
        1536 * len(faces) + 128 * len(vertices), phase="CUDA SLIM host topology"
    )
    seed = np.asarray(seed, dtype=np.float64)
    origin = seed.min(axis=0)
    result = solver.solve(
        vertices, faces, seed - origin, iterations=iterations, tolerance=tolerance
    )
    # Restoring the origin can silently promote FP32 or broadcast a missing column.
    uv = result["uv"]
    if (
        not isinstance(uv, np.ndarray)
        or uv.dtype != np.float64
        or uv.shape != seed.shape
    ):
        raise ValueError("CUDA output changed support or precision")
    history = result["energies"]
    if len(history) != result["iterations"] + 1 or not np.isfinite(history).all():
        raise ValueError("invalid CUDA energy history")
    return uv + origin, {
        "backend": identity["backend"],
        "precision": identity["precision"],
        "steps": result["iterations"],
        "converged": result["converged"],
        "charts": 1,
        "faces": len(faces),
        "energy_first": float(history[0]),
        "energy_last": float(history[-1]),
        "setup_seconds": result["setup_s"],
        "iteration_seconds": result["iteration_s"],
    }


def run():
    backend, identity, hashes = installed_backend()
    import numpy as np
    from winding_field.flattening import slim_cuda

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    seed = np.array([[0, 0], [1.3, 0], [0, 0.7]], dtype=np.float64)
    uv, receipt = solve_chart(backend, identity, vertices, faces, seed)
    quality = validate(seed.tolist(), uv.tolist(), receipt)
    return {
        "status": "PASS",
        "case": "unit-right-triangle",
        "runtime": identity,
        "candidate_files_sha256": hashes,
        "receipt": receipt,
        "metrics": quality,
        "uv": uv.tolist(),
        "uv_sha256": hashlib.sha256(uv.astype("<f8").tobytes()).hexdigest(),
        "module": str(Path(slim_cuda.__file__).resolve()),
    }


def seed_mesh(raw):
    """Accept exactly the one-UV-per-vertex triangles from flattening.obj.write_obj."""
    vertices, seed, faces = [], [], []
    for line in raw.decode("ascii").splitlines():
        fields = line.split()
        if not fields:
            continue
        kind, *values = fields
        if kind == "f" and len(values) == 3:
            face = []
            for corner in values:
                vertex, texture = corner.split("/")
                if vertex != texture or not 1 <= int(vertex) <= len(vertices):
                    raise ValueError("unexpected seed vertex or UV correspondence")
                face.append(int(vertex) - 1)
            faces.append(face)
        elif (kind, len(values)) in (("v", 3), ("vt", 2)):
            point = tuple(map(float, values))
            if not all(map(math.isfinite, point)):
                raise ValueError("nonfinite seed")
            (vertices if kind == "v" else seed).append(point)
        else:
            raise ValueError("expected a native seed OBJ")
    if (
        not faces
        or len(seed) != len(vertices)
        or len({i for f in faces for i in f}) != len(vertices)
    ):
        raise ValueError("incomplete seed support")
    return vertices, faces, seed


def mesh_energy(vertices, faces, uv):
    """Area-weighted symmetric Dirichlet energy in an intrinsic basis per face."""
    if len(uv) != len(vertices):
        raise ValueError("UV support changed")
    total = area = 0.0
    for i, j, k in faces:
        x, y, z = (a - b for a, b in zip(vertices[j], vertices[i], strict=True))
        u, v, w = (a - b for a, b in zip(vertices[k], vertices[i], strict=True))
        weight = math.hypot(y * w - z * v, z * u - x * w, x * v - y * u)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("invalid source face")
        length = math.hypot(x, y, z)
        proj = (x * u + y * v + z * w) / length
        height = weight / length
        a, b = ((uv[j][c] - uv[i][c]) / length for c in (0, 1))
        c, d = (
            (uv[k][axis] - uv[i][axis] - q * proj) / height
            for axis, q in enumerate((a, b))
        )
        det = a * d - b * c
        if not math.isfinite(det) or det <= 0:
            raise ValueError("inverted or collapsed UV triangle")
        total += weight * (a * a + b * b + c * c + d * d) * (1 + 1 / det**2)
        area += weight
    energy = 2 * total / area
    if not math.isfinite(energy):
        raise ValueError("nonfinite mesh energy")
    return energy


def compare_mesh(vertices, faces, uv, expected, atol, receipt, recorded):
    energy = mesh_energy(vertices, faces, uv)
    if not (
        receipt["backend"] == "cuda-resident"
        and receipt["precision"] == "float64"
        and receipt["faces"] == len(faces)
        and receipt["charts"] == 1
        and receipt["converged"] is recorded["converged"]
        and receipt["steps"] == recorded["steps"]
        and math.isclose(
            receipt["energy_first"], recorded["energy_first"], rel_tol=1e-8
        )
        and math.isclose(receipt["energy_last"], energy, rel_tol=1e-8)
        and math.isclose(energy, recorded["energy_last"], rel_tol=1e-8)
    ):
        raise ValueError("CUDA solve or decoded energy differs from the recorded crop")
    errors = [
        abs(x - y)
        for a, b in zip(uv, expected, strict=True)
        for x, y in zip(a, b, strict=True)
    ]
    if not all(map(math.isfinite, errors)):
        raise ValueError("nonfinite UV difference")
    worst = max(range(len(errors)), key=errors.__getitem__)
    ordered = sorted(errors)
    return {
        "energy": energy,
        "inverted": 0,
        "max_abs_uv_um": errors[worst],
        "worst_vertex_axis": divmod(worst, 2),
        "rms_um": math.sqrt(math.fsum(e**2 for e in errors) / len(errors)),
        "p99_um": ordered[math.ceil(0.99 * len(errors)) - 1],
        "outside": sum(e > atol for e in errors),
    }


def pinned_bytes(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"frozen input changed: {path.name}")
    return raw


def clean_revision():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError("use a clean checkout")
    return git("rev-parse", "HEAD")


def replay(args):
    import numpy as np

    head = clean_revision()
    if not math.isfinite(args.atol_um) or args.atol_um < 0:
        raise ValueError("expected a finite nonnegative UV tolerance")
    vertices, faces, seed = seed_mesh(pinned_bytes(args.seed, args.seed_sha256))
    reference = np.load(
        io.BytesIO(pinned_bytes(args.reference, args.reference_sha256)),
        allow_pickle=False,
    )
    if (
        not isinstance(reference, np.ndarray)
        or reference.dtype != np.float64
        or reference.shape != (len(vertices), 2)
    ):
        raise ValueError("expected one reference FP64 UV per vertex")
    expected = reference.tolist()
    path = ROOT / "components/cli/tools/flatboi-recovery/slim-cuda-observations.json"
    observation = path.read_bytes()
    crop = json.loads(observation)["final"]["native_solve"][args.case]
    recorded = next(
        row["receipt"] for row in crop["rows"] if row["backend"] == "historical"
    )
    if not (
        len(vertices) == crop["vertices"]
        and len(faces) == crop["faces"]
        and math.isclose(
            mesh_energy(vertices, faces, seed), recorded["energy_first"], rel_tol=1e-8
        )
        and math.isclose(
            mesh_energy(vertices, faces, expected),
            recorded["energy_last"],
            rel_tol=1e-8,
        )
    ):
        raise ValueError("input mesh, seed or reference does not match recorded case")
    result = {
        "candidate": head,
        "case": args.case,
        "scope": "native-slim-crop",
        "seed_sha256": args.seed_sha256,
        "reference_sha256": args.reference_sha256,
        "observations_sha256": hashlib.sha256(observation).hexdigest(),
        "atol_um": args.atol_um,
        "iteration_limit": 200,
        "tolerance": 1e-6,
        "status": "NOT_RUN",
    }
    if args.preflight:
        return result
    backend, runtime, hashes = installed_backend()
    import cupy as cp

    trials = []
    for _ in range(2):
        cp.cuda.runtime.deviceSynchronize()
        start = time.perf_counter()
        uv, receipt = solve_chart(
            backend,
            runtime,
            vertices,
            faces,
            seed,
            iterations=result["iteration_limit"],
            tolerance=result["tolerance"],
        )
        cp.cuda.runtime.deviceSynchronize()
        seconds = time.perf_counter() - start
        if uv.dtype != np.float64 or uv.shape != reference.shape:
            raise ValueError("CUDA output changed support or precision")
        metrics = compare_mesh(
            vertices, faces, uv.tolist(), expected, args.atol_um, receipt, recorded
        )
        trials.append(
            {
                "receipt": receipt,
                "seconds": seconds,
                "metrics": metrics,
                "cupy_pool_reserved_bytes": cp.get_default_memory_pool().total_bytes(),
                "uv_sha256": hashlib.sha256(uv.astype("<f8").tobytes()).hexdigest(),
            }
        )
    if clean_revision() != head:
        raise ValueError("candidate changed during comparison")
    repeatable = trials[0]["uv_sha256"] == trials[1]["uv_sha256"]
    passed = repeatable and not any(row["metrics"]["outside"] for row in trials)
    return dict(
        result,
        runtime=runtime,
        candidate_files_sha256=hashes,
        trials=trials,
        repeatable=repeatable,
        status="PASS" if passed else "FAIL",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if len(sys.argv) > 1:
        parser.add_argument(
            "--case",
            choices=("1447", "1447-native", "0306B", "0306B-native"),
            required=True,
        )
        parser.add_argument("--seed", type=Path, required=True)
        parser.add_argument("--seed-sha256", required=True)
        parser.add_argument("--reference", type=Path, required=True)
        parser.add_argument("--reference-sha256", required=True)
        parser.add_argument("--atol-um", type=float, required=True)
        parser.add_argument("--preflight", action="store_true")
        options = parser.parse_args()
    else:
        options = None
    try:
        result = replay(options) if options else run()
    except (
        ArithmeticError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        subprocess.CalledProcessError,
    ) as error:
        result = {"status": "FAIL", "reason": str(error), "requested": "cuda"}
    print(json.dumps(result, allow_nan=False))
    sys.exit(int(result["status"] not in ("PASS", "NOT_RUN")))
