"""Compare native grids and consensus with independent dense calculations."""

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import Constraints
from sprezzatura import EngineError
from sprezzatura.consensus import ConsensusOperator
from sprezzatura.grid import GridOperator, PhysicalGrid


def check_consensus(library):
    op = ConsensusOperator(
        2, [0, 1, 2], [0, 1], [1, 1], [2, 1], [0, 0], [0, 0], library=library
    )
    for center_weights, expected in (
        (None, (-1, 2)),
        ([1, 1], (-1.5, 1.5)),
        ([0, 0], (1, 4)),
    ):
        assert op.residual([1, 4], center_weights) == expected
        assert op.energy([1, 4]) == 6
    for field, weights in (
        ([1], [1, 1]),
        ([1, 4], []),
        ([1, 4], [1, -1]),
        ([1, 4], [float("inf"), 1]),
    ):
        with np.testing.assert_raises((EngineError, ValueError)):
            op.residual(field, weights)

    # Dyadic data and power-of-two group masses keep the entire comparison exact.
    matrix = np.array(
        [
            [0.5, 0.5, 0, 0],
            [0, 0.25, 0, 0.75],
            [0, 0, 1, 0],
            [0, -1, 0, 1],
            [1, 0, -1, 0],
            [0, 0, 0, 1],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
        ]
    )
    weights = np.array([1, 1, 2, 3, 1, 2, 0, 4], dtype=np.float64)
    targets = np.array([2, -1, 0.5, 3, -2, 1, 7, -4])
    groups = [19, 19, 19, 5, 5, -1, 8, 42]
    rows = Constraints(matrix, weights, targets, groups)
    native = ConsensusOperator.from_constraints(rows, library=library)

    # Independent pair form: each unordered pair contributes w_i w_j / mass
    # times the squared difference. Only row 5 has an absolute offset.
    center = np.zeros((8, 8))
    unit = np.eye(8)
    for i, j, factor in ((0, 1, 0.25), (0, 2, 0.5), (1, 2, 0.5), (3, 4, 0.75)):
        center += factor * np.outer(unit[i] - unit[j], unit[i] - unit[j])
    center[5, 5] = 2
    normal = matrix.T @ center @ matrix
    rhs = matrix.T @ center @ targets
    values = np.arange(8, dtype=np.float64) - 3
    equal = np.testing.assert_array_equal

    def compare(op, nodes, exterior, field):
        reduced = normal[np.ix_(nodes, nodes)]
        shifted = (rhs - normal @ exterior)[nodes]
        full = exterior.copy()
        full[nodes] = field
        errors = matrix @ full - targets
        columns = matrix[:, nodes]
        equal(op.shape, (matrix.shape[0], len(nodes)))
        equal(op.apply(field), columns @ field)
        equal(op.adjoint(values), columns.T @ values)
        equal(op.center_weight(values), center @ values)
        equal(op.matvec(field), reduced @ field)
        equal(op.rhs(), shifted)
        equal(op.diagonal(), np.diag(reduced))
        for basis, column in zip(np.eye(len(nodes)), reduced.T, strict=True):
            equal(op.matvec(basis), column)
        equal(op.residual(field), rows.residual(full))
        equal(op.energy(field), errors @ center @ errors)

    previous = np.array([3.5, -1, 2, 0.25])
    compare(native, np.arange(4), np.zeros(4), previous)
    # Row 2 has no local columns. Its value still changes the local RHS.
    nodes = np.array([3, 0])
    for offset in (0, 4):
        old = previous.copy()
        old[2] += offset
        exterior = old.copy()
        exterior[nodes] = 0
        compare(
            native.restrict(nodes, old),
            nodes,
            exterior,
            np.array([-2.0, 0.75]),
        )
    with np.testing.assert_raises(EngineError):
        native.restrict([0, 0], previous)
    with np.testing.assert_raises(EngineError):
        native.restrict(nodes, previous[:-1])
    print("Native FP64 consensus and restrictions match the dense pair form.")


def _edges(shape):
    nodes = np.arange(np.prod(shape)).reshape(shape)
    edges = []
    for axis in range(3):
        left = [slice(None)] * 3
        right = [slice(None)] * 3
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        for lo, hi in zip(
            nodes[tuple(left)].flat, nodes[tuple(right)].flat, strict=True
        ):
            edges.append((int(lo), int(hi), axis))
    return edges


def _dense_operator(shape, weights, pairs, pair_weight, field, target, spacing):
    flat_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    field = np.asarray(field, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    n = field.size
    edges = _edges(shape)
    edge_weights = np.array(
        [(flat_weights[lo] + flat_weights[hi]) / 2 for lo, hi, _ in edges]
    )
    gradient = np.array(
        [field[hi] - field[lo] for lo, hi, _ in edges], dtype=np.float64
    )
    diagonal = np.zeros(n)
    adjoint_matrix = np.zeros((n, len(edges)))
    for e, (lo, hi, _) in enumerate(edges):
        diagonal[lo] += edge_weights[e]
        diagonal[hi] += edge_weights[e]
        adjoint_matrix[lo, e] = -1.0
        adjoint_matrix[hi, e] = 1.0
    matvec = adjoint_matrix @ (edge_weights * gradient)
    for p, q in pairs:
        if p == q:
            continue
        delta = field[p] - field[q]
        matvec[p] += pair_weight * delta
        matvec[q] -= pair_weight * delta
        diagonal[p] += pair_weight
        diagonal[q] += pair_weight
    rhs = np.zeros(n)
    spacing = np.asarray(spacing, dtype=np.float64)
    for e, (lo, hi, axis) in enumerate(edges):
        component = 2 - axis
        mean_gradient = (target[lo, component] + target[hi, component]) / 2
        value = edge_weights[e] * mean_gradient * spacing[component]
        rhs[lo] -= value
        rhs[hi] += value
    return gradient, edge_weights, diagonal, matvec, rhs


def _physical_stencils(shape, origin, spacing, point):
    origin = np.asarray(origin, dtype=np.float64)
    spacing = np.asarray(spacing, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)
    base = np.empty(3, dtype=np.int64)
    fraction = np.empty(3, dtype=np.float64)
    for axis in range(3):
        extent = shape[2 - axis]
        last = float(extent - 1)
        grid = (point[axis] - origin[axis]) / spacing[axis]
        nearest = float(np.rint(grid))
        world = origin[axis] + nearest * spacing[axis]
        if point[axis] == world:
            grid = nearest
        elif grid == nearest:
            grid = float(
                np.nextafter(nearest, -np.inf if point[axis] < world else np.inf)
            )
        grid = float(np.clip(grid, 0.0, last))
        base[axis] = min(int(grid), extent - 2)
        fraction[axis] = grid - base[axis]
    indices = []
    weights = []
    for corner in range(8):
        index = 0
        stride = 1
        weight = 1.0
        for axis in range(3):
            high = (corner >> (2 - axis)) & 1
            index += (int(base[axis]) + high) * stride
            stride *= shape[2 - axis]
            weight *= fraction[axis] if high else 1.0 - fraction[axis]
        indices.append(index)
        weights.append(weight)
    scale = 1 << 53
    units = []
    remainder = scale
    largest = 0
    for i, weight in enumerate(weights):
        if weight > weights[largest]:
            largest = i
        unit = int(np.rint(weight * scale))
        if weight and not unit:
            unit = 1
        units.append(unit)
        remainder -= unit
    units[largest] += remainder
    constrained = [unit / scale for unit in units]
    return indices, weights, constrained


def main(binary):
    output = subprocess.check_output([binary, "--fixture"], text=True).splitlines()
    lines = iter(output)

    def line():
        return np.asarray(next(lines).split(), dtype=np.float64)

    def check(actual, expected, *, exact=False):
        if exact:
            np.testing.assert_array_equal(actual, np.asarray(expected).ravel())
        else:
            np.testing.assert_allclose(
                actual, np.asarray(expected).ravel(), rtol=0, atol=1e-13
            )

    shape = (3, 2, 4)
    i = np.arange(24, dtype=np.float64).reshape(shape)
    field = ((i * i).astype(np.int64) % 23 - 7) / 13
    weights = (i + 1) / 7
    target = np.stack([i / 9, (3 - i) / 8, (i % 5) - 1.5], axis=-1)
    pairs = [[0, 23], [13, 5], [13, 5], [9, 9]]
    library = Path(binary).with_name(
        "libwf_solver.dylib" if sys.platform == "darwin" else "libwf_solver.so"
    )
    op = GridOperator(
        shape, weights.ravel(), pairs=pairs, pair_weight=0.375, library=library
    )
    expected_values = _dense_operator(
        shape,
        weights,
        pairs,
        0.375,
        field,
        target,
        [2.5, 0.125, 4.75],
    )
    native_values = (
        op.gradient(field.ravel()),
        op.edge_weights,
        op.diagonal(),
        op.matvec(field.ravel()),
        op.rhs(target.reshape(-1, 3), [2.5, 0.125, 4.75]),
    )
    for actual, expected, sdk in zip(
        [line() for _ in range(5)], expected_values, native_values, strict=True
    ):
        check(actual, expected)
        check(sdk, expected)

    origin = [52375.68, 34888.32, 12985.92]
    spacing = [8.64, 5.21, 14.3]
    grid = PhysicalGrid(shape, origin, spacing, library=library)
    for _ in range(3):
        point = np.asarray(next(lines).split(), dtype=np.float64).reshape(3)
        stencil = grid.point_stencil(point)
        constraint = grid.constraint_stencil(point)
        if stencil is None or constraint is None:
            raise AssertionError("fixture outside physical grid")
        indices, coefficients, constrained = _physical_stencils(
            shape, origin, spacing, point
        )
        check(line(), indices)
        check(line(), coefficients)
        check(line(), constrained)
        check([index for index, _ in stencil], indices)
        check([coefficient for _, coefficient in stencil], coefficients)
        check([coefficient for _, coefficient in constraint], constrained)
    if list(lines):
        raise AssertionError("unexpected extra native results")
    print("Native FP64 grid, pairs and point stencils match independent dense checks.")
    check_consensus(library)


if __name__ == "__main__":
    main(sys.argv[1])
