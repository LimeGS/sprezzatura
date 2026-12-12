"""Run one prepared planar chart through the installed exporter and record its GPU identity."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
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


def run():
    if "WINDING_SLIM_BACKEND" in os.environ:
        raise ValueError("unset WINDING_SLIM_BACKEND before verifying the default")
    import numpy as np
    from winding_field.flattening import flatboi, slim_cuda

    root = Path(__file__).resolve().parents[1]
    source = root / "components/cli/src/winding_field/flattening"
    installed = Path(flatboi.__file__).resolve().parent
    hashes = check_files(
        source,
        installed,
        [
            "flatboi.py",
            "native_charts.py",
            "native_global.py",
            "slim_cuda.py",
            "slim_cuda.cu",
            "_cudss.py",
        ],
    )
    recipe = flatboi.native_slim_recipe()
    if recipe != slim_cuda.RECIPE:
        raise ValueError(f"SLIM selected {recipe!r}, expected {slim_cuda.RECIPE!r}")
    backend = flatboi.native_slim_app(None, recipe, offline=True)
    if not isinstance(backend, slim_cuda.Backend):
        raise TypeError("unexpected backend for CUDA SLIM")
    identity = slim_cuda.identity()
    if identity["recipe"] != recipe or identity["backend"] != "cuda-resident":
        raise ValueError("unexpected runtime identity")
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    seed = np.array([[0, 0], [1.3, 0], [0, 0.7]], dtype=np.float64)
    fields, receipt = flatboi.solve_batch([(vertices, faces, seed.copy())], backend)
    (uv,) = fields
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


if __name__ == "__main__":
    try:
        result = run()
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
        result = {"status": "FAIL", "reason": str(error), "requested": "cuda"}
    print(json.dumps(result, allow_nan=False))
    sys.exit(int(result["status"] != "PASS"))
