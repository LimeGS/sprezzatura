"""Exercise the actual CUDA field library via the installed SDK. Requires a GPU."""

import argparse
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from sprezzatura import EngineError
from sprezzatura.field import solve_field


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


def check(library: Path, ordinal: int) -> None:
    os.environ["WF_CUDA_LIBRARY"] = str(library)
    device = f"cuda:{ordinal}"
    args, normal, rhs = problem()
    fixed = args["fixed"].ravel()
    free = np.isnan(fixed)
    reduced = normal[np.ix_(free, free)]
    b = (rhs - normal @ np.nan_to_num(fixed))[free]
    expected = np.linalg.solve(reduced, b)
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    for budget in (0, 1, 500):
        x, info = solve_field(**args, device=device, maxiter=budget)
        if (
            info["backend"] != "native"
            or info["kernel"] != "native-cuda-v1"
            or info["device"] != device
            or info["library_sha256"] != digest
            or x.dtype != np.float64
            or x.shape != args["fixed"].shape
        ):
            raise AssertionError(info)
        np.testing.assert_array_equal(x.ravel()[~free], fixed[~free])
        result = x.ravel()[free]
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
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)
            repeat, again = solve_field(**args, device=device, maxiter=budget)
            np.testing.assert_array_equal(x, repeat)
            for key in ("iterations", "residual_norm", "residual_scale"):
                if info[key] != again[key]:
                    raise AssertionError((info, again))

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
    print(f"Verified native FP64 field solve on {device} with SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--device", type=int, default=0)
    options = parser.parse_args()
    check(options.library.resolve(strict=True), options.device)
