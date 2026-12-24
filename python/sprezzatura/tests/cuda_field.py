"""Exercise the actual CUDA field library via the installed SDK. Requires a GPU."""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import Constraints
from scipy.sparse import csr_matrix
from sprezzatura import EngineError
from sprezzatura.field import (
    CELL_NONE,
    FieldCells,
    Precision,
    cuda_identity,
    library_digest,
    solve_field,
)


def problem() -> tuple[dict, np.ndarray, np.ndarray]:
    # Multiple reduction blocks, all three grid directions and shared columns
    # between grouped rows. Assemble independently as weighted differences.
    shape = (3, 7, 13)
    nodes = np.arange(np.prod(shape)).reshape(shape)
    n = nodes.size
    weights = (4 + nodes % 9) / 8
    spacing = (0.5, 1.25, 2.0)
    target = np.stack([(nodes + i) % 7 - 3 for i in range(3)], axis=-1) / 8
    fixed = np.full(shape, np.nan)
    fixed.flat[[0, n - 1]] = (3.0, -1.25)
    reference = (nodes % 17 - 9) / 4
    penalty = (nodes % 5) / 16
    pairs = np.array([[3, 137], [3, 137], [42, 42], [137, 13], [0, 91], [20, 0]])
    lam = 0.375

    matrix = np.zeros((8, n))
    matrix[0, [0, 3]] = (0.25, 0.75)
    matrix[1, [3, 5, 9]] = (0.25, 0.5, 0.25)
    matrix[2, [5, 91]] = (-1, 1)
    matrix[3, [8, 97]] = (0.5, 0.5)
    # Row 4 has no local columns, but its target changes the group's offset.
    matrix[5, [1, 137]] = (0.5, -0.5)
    matrix[6, 3] = 1
    matrix[7, 27] = 1
    rows = SimpleNamespace(
        matrix=csr_matrix(matrix),
        groups=np.array([37, 37, 6, -1, 37, 6, 99, 10]),
        targets=np.array([0.5, 3, 1, -0.5, 2.25, 2, 0, 7]),
        weights=np.array([1.0, 1, 3, 2, 2, 1, 0, 1]),
    )
    normal = np.diag(penalty.ravel())
    rhs = (penalty * reference).ravel()

    def edge(lo: int, hi: int, w: float, delta: float) -> None:
        normal[lo, lo] += w
        normal[hi, hi] += w
        normal[hi, lo] -= w
        normal[lo, hi] -= w
        rhs[lo] -= w * delta
        rhs[hi] += w * delta

    for coord in np.ndindex(shape):
        for axis in range(3):
            if coord[axis] + 1 == shape[axis]:
                continue
            other = list(coord)
            other[axis] += 1
            hi = tuple(other)
            g = target[..., 2 - axis]
            edge(
                nodes[coord],
                nodes[hi],
                (weights[coord] + weights[hi]) / 2,
                (g[coord] + g[hi]) * spacing[2 - axis] / 2,
            )
    for lo, hi in pairs:
        edge(lo, hi, lam, 0.0)
    # Pair expansion of each fitted offset avoids using the solver's centering.
    for i, group in enumerate(rows.groups):
        if group == -1:
            normal += rows.weights[i] * np.outer(matrix[i], matrix[i])
            rhs += rows.weights[i] * rows.targets[i] * matrix[i]
            continue
        members = np.flatnonzero(rows.groups == group)
        for j in members[members < i]:
            w = rows.weights[i] * rows.weights[j] / rows.weights[members].sum()
            row = matrix[i] - matrix[j]
            normal += w * np.outer(row, row)
            rhs += w * (rows.targets[i] - rows.targets[j]) * row

    args = {
        "target_xyz": target,
        "weights": weights,
        "spacing_xyz": spacing,
        "fixed": fixed,
        "pairs": pairs,
        "lam": lam,
        "reference": reference,
        "reference_weight": penalty,
        "constraints": rows,
        "initial": (nodes % 3) / 2,
        "rtol": 1e-11,
    }
    return args, normal, rhs


def check_dense(device: str, digest: str, dtype: Precision) -> None:
    args, normal, rhs = problem()
    args["dtype"] = dtype
    if dtype == "float32":
        args["rtol"] = 2e-6
    fixed = args["fixed"].ravel()
    free = np.isnan(fixed)
    reduced = normal[np.ix_(free, free)]
    b = (rhs - normal @ np.nan_to_num(fixed))[free]
    expected = np.linalg.solve(reduced, b)
    if library_digest(device, dtype=dtype) != digest:
        raise AssertionError(f"unexpected {dtype} library")
    for budget in (0, 1, 500):
        x, info = solve_field(**args, device=device, maxiter=budget)
        if (
            info["backend"] != "native"
            or info["kernel"] != "native-cuda-v1"
            or info["device"] != device
            or info["dtype"] != dtype
            or "kernel_fallback" in info
            or info["library_sha256"] != digest
            or x.dtype != np.float64
            or x.shape != args["fixed"].shape
        ):
            raise AssertionError(info)
        np.testing.assert_array_equal(x.ravel()[~free], fixed[~free])
        result = x.ravel()[free]
        if dtype == "float32":
            np.testing.assert_array_equal(result, result.astype(np.float32))
        norm = np.linalg.norm(b - reduced @ result)
        scale = np.linalg.norm(b)
        np.testing.assert_allclose(info["residual_norm"], norm, rtol=2e-13, atol=2e-13)
        np.testing.assert_allclose(info["residual_scale"], scale, rtol=2e-13)
        if info["converged"] != (norm <= args["rtol"] * scale):
            raise AssertionError(info)
        if budget <= 1:
            if info["converged"] or info["iterations"] != budget:
                raise AssertionError(info)
            if not budget:
                np.testing.assert_array_equal(result, args["initial"].ravel()[free])
        else:
            if not info["converged"]:
                raise AssertionError(info)
            # This fixture has lambda_min > 0.14 and ||b|| < 11, giving
            # ||x - x*|| < 1.58e-4 at rtol 2e-6 from its true residual.
            atol = 1e-9 if dtype == "float64" else 1.58e-4
            np.testing.assert_allclose(result, expected, rtol=0, atol=atol)
            repeat, again = solve_field(**args, device=device, maxiter=budget)
            np.testing.assert_array_equal(x, repeat)
            for key in ("iterations", "residual_norm", "residual_scale"):
                if info[key] != again[key]:
                    raise AssertionError((info, again))


def check_fp32(device: str) -> None:
    # A float32 recurrence and a rounded system both see a zero residual
    # after one step. The original free equation has no exact float32 solution.
    target = np.zeros((1, 1, 2, 3))
    target[..., 0] = 1
    weights = np.ones((1, 1, 2))
    fixed = np.array([[[3 + 2.0**-30, np.nan]]])
    for budget in (1, 2):
        x, info = solve_field(
            target,
            weights,
            fixed=fixed,
            dtype="float32",
            device=device,
            rtol=1e-12,
            maxiter=budget,
        )
        np.testing.assert_array_equal(x.ravel(), [fixed.flat[0], 4.0])
        if (
            info["converged"]
            or info["reason"] != "maxiter"
            or info["iterations"] != budget
            or info["residual_norm"] != 2.0**-30
            or info["residual_scale"] != 4 + 2.0**-30
        ):
            raise AssertionError(info)
    # A constraint that provides the only absolute gauge in FP64 becomes
    # a pure difference after rounding. A zero-step solve must reject it.
    lost = Constraints(np.array([[1.0, -1 + 2.0**-30]]))
    with np.testing.assert_raises_regex(EngineError, "FP32 constraint gauge"):
        solve_field(
            target, weights, constraints=lost, device=device, dtype="float32", maxiter=0
        )
    oversized = SimpleNamespace(
        matrix=csr_matrix(np.eye(2)),
        weights=np.full(2, 2.0**127),
        targets=np.zeros(2),
        groups=np.zeros(2, dtype=np.int64),
    )
    with np.testing.assert_raises_regex(EngineError, "FP32 group mass"):
        solve_field(
            target,
            weights,
            fixed=fixed,
            constraints=oversized,
            device=device,
            dtype="float32",
            maxiter=0,
        )
    # The recurrence step fits FP32 but its square needs the FP64 reduction.
    target[..., 0] = 2.0**-76
    x, info = solve_field(target, weights, dtype="float32", device=device, maxiter=1)
    np.testing.assert_array_equal(x.ravel(), [0.0, 2.0**-76])
    if not info["converged"] or info["residual_scale"] != 2.0**-76:
        raise AssertionError(info)
    for bad in (2.0**-150, 2.0**128):
        with np.testing.assert_raises_regex(EngineError, "normal float32 range"):
            solve_field(
                target, weights, dtype="float32", initial=weights * bad, device=device
            )
    # A true residual below the FP32 range can still be reported at budget
    # zero. Reject the attempted restart if it would round that value to zero.
    target[..., 0] = 2.0**-150
    _, info = solve_field(target, weights, dtype="float32", device=device, maxiter=0)
    if info["converged"] or info["residual_norm"] != 2.0**-150:
        raise AssertionError(info)
    with np.testing.assert_raises(EngineError):
        solve_field(target, weights, dtype="float32", device=device, maxiter=1)
    with np.testing.assert_raises(EngineError):
        solve_field(target, weights, dtype="float32", device="cuda:2147483647")


def check_cells_and_identity(device: str, digest: str) -> None:
    # SDK-106: the device identity and the cell description of CSR rows.
    found = cuda_identity(device)
    if len(found["uuid"]) != 32 or found["compute_capability"][0] < 3:
        raise AssertionError(found)
    if found["library_sha256"] != digest or found["device"] != device:
        raise AssertionError(found)
    shape = (2, 2, 3)
    n = int(np.prod(shape))
    corners = [(c >> 2 & 1) * 6 + (c >> 1 & 1) * 3 + (c & 1) for c in range(8)]
    base = np.array([0, 1, 0])
    cell_weights = np.array(
        [[(c + 1) / 8 for c in range(8)], [(8 - c) / 16 for c in range(8)], [0.5] * 8]
    )
    dense = np.zeros((2, n))
    for corner, offset in enumerate(corners):
        dense[0, base[0] + offset] += cell_weights[0, corner]
        dense[0, base[1] + offset] -= cell_weights[1, corner]
        dense[1, base[2] + offset] += cell_weights[2, corner]
    rows = Constraints(
        matrix=dense,
        groups=np.array([-1, -1]),
        targets=np.array([0.25, -0.5]),
        weights=np.array([2.0, 1.0]),
    )
    cells = FieldCells(base, cell_weights, [0, 2], [1, CELL_NONE])
    weights = np.ones(shape)
    target = np.zeros((*shape, 3))
    target[..., 0] = 0.125
    for dtype in ("float64", "float32"):
        plain, info = solve_field(
            target, weights, device=device, constraints=rows, rtol=1e-6, dtype=dtype
        )
        described, cell_info = solve_field(
            target,
            weights,
            device=device,
            constraints=rows,
            rtol=1e-6,
            dtype=dtype,
            cells=cells,
        )
        if not (info["converged"] and cell_info["converged"]):
            raise AssertionError((info, cell_info))
        np.testing.assert_allclose(described, plain, rtol=0, atol=1e-5)
    wrong = FieldCells(base, cell_weights * 2, [0, 2], [1, CELL_NONE])
    with np.testing.assert_raises(EngineError):
        solve_field(target, weights, device=device, constraints=rows, cells=wrong)


def check_graph(device: str) -> None:
    # Include both sides of the eight-iteration polling boundary.
    for dtype, rtol in (("float64", 1e-11), ("float32", 2e-6)):
        args, _, _ = problem()
        args.update(device=device, dtype=dtype, rtol=rtol)
        for budget in (0, 1, 7, 8, 9, 500):
            with patch.dict(os.environ, WF_CUDA_PCG_GRAPH="0"):
                reference, before = solve_field(**args, maxiter=budget)
            with patch.dict(os.environ, WF_CUDA_PCG_GRAPH="1"):
                candidate, after = solve_field(**args, maxiter=budget)
            np.testing.assert_array_equal(candidate, reference)
            for key in ("converged", "iterations", "residual_norm", "residual_scale"):
                if before[key] != after[key]:
                    raise AssertionError((dtype, budget, key, before[key], after[key]))
    with patch.dict(os.environ, WF_CUDA_PCG_GRAPH="1"):
        check_cells_and_identity(device, library_digest(device))
        target = np.zeros((1, 1, 2, 3))
        target[..., 0] = 1
        x, info = solve_field(
            target,
            np.ones((1, 1, 2)),
            device=device,
            initial=np.array([[[0.0, 2.0**54]]]),
            maxiter=2,
        )
        np.testing.assert_array_equal(x.ravel(), [0, 1])
        if info["iterations"] != 2 or not info["converged"]:
            raise AssertionError(info)


def check_geometric(device: str) -> None:
    shape = (9, 13, 17)
    k = np.arange(np.prod(shape)).reshape(shape)
    target = np.zeros((*shape, 3))
    target[..., 0] = 1
    fixed = np.full(shape, np.nan)
    fixed.flat[0] = 3
    x, info = solve_field(
        target,
        0.25 + k % 7,
        fixed=fixed,
        preconditioner="geometric",
        device=device,
        rtol=1e-10,
    )
    if not info["converged"] or info["relative_residual"] > 1e-10:
        raise AssertionError(info)
    np.testing.assert_allclose(x, 3 + k % shape[2], rtol=0, atol=1e-6)


def check(library: Path, ordinal: int) -> None:
    os.environ["WF_CUDA_LIBRARY"] = str(library)
    device = f"cuda:{ordinal}"
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    check_dense(device, digest, "float64")
    check_dense(device, digest, "float32")
    check_fp32(device)
    check_graph(device)
    check_geometric(device)
    check_cells_and_identity(device, digest)
    weights = np.ones((1, 1, 4))
    target = np.zeros((*weights.shape, 3))
    x, info = solve_field(target, weights, initial=weights, device=device, rtol=1e-12)
    if not info["converged"] or info["residual_scale"] != 1:
        raise AssertionError(info)
    np.testing.assert_allclose(x, 0, atol=1e-12)
    x, info = solve_field(target, weights, fixed=weights, device=device)
    np.testing.assert_array_equal(x, weights)
    if not info["converged"] or info["iterations"] or info["residual_norm"]:
        raise AssertionError(info)
    with np.testing.assert_raises(EngineError):
        solve_field(target, weights, device="cuda:2147483647")
    # A rejected device selection must not affect subsequent valid calls.
    ref, info = solve_field(
        target, weights, reference=weights, reference_weight=0.25, device=device
    )
    if not info["converged"]:
        raise AssertionError(info)
    np.testing.assert_allclose(ref, weights, rtol=0, atol=1e-12)
    huge = np.array([0.0, 1.7e308, -1.7e308, 0.0]).reshape(weights.shape)
    with np.testing.assert_raises_regex(EngineError, "nonfinite arithmetic"):
        solve_field(target, weights, initial=huge, device=device)
    # The squared RHS is unrepresentable. Never silently substitute zero.
    tiny = target.copy()
    tiny[..., 0] = 1e-200
    with np.testing.assert_raises_regex(EngineError, "nonfinite arithmetic"):
        solve_field(tiny, weights, device=device)
    # A weighted mean correction can underflow only on an exterior-only row.
    exterior = SimpleNamespace(
        matrix=csr_matrix([[0.0, 1.0, 0.0, 0.0], [0.0] * 4]),
        groups=np.array([3, 3]),
        targets=np.zeros(2),
        weights=np.array([1.0, 1e-300]),
    )
    with np.testing.assert_raises_regex(EngineError, "nonfinite arithmetic"):
        solve_field(
            target,
            weights,
            device=device,
            constraints=exterior,
            fixed=np.array([0.0, np.nan, np.nan, np.nan]).reshape(weights.shape),
            initial=weights * 1e-20,
            maxiter=0,
        )

    # The first update rounds the recurrent residual to zero. The true
    # residual is one and must trigger a restart on the second iteration.
    ramp = np.zeros((1, 1, 2, 3))
    ramp[..., 0] = 1
    for budget in (1, 2):
        x, info = solve_field(
            ramp,
            np.ones((1, 1, 2)),
            device=device,
            initial=np.array([[[0.0, 2.0**54]]]),
            maxiter=budget,
        )
        np.testing.assert_array_equal(x.ravel(), [0, budget - 1])
        if info["converged"] != (budget == 2) or info["residual_norm"] != 2 - budget:
            raise AssertionError(info)
    print(
        f"Verified native FP64 and FP32 field solves on {device} with SHA-256 {digest}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--device", type=int, default=0)
    options = parser.parse_args()
    check(options.library.resolve(strict=True), options.device)
