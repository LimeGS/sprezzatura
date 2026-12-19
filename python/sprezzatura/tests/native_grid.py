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


def main(binary):
    output = subprocess.check_output([binary, "--fixture"], text=True).splitlines()
    lines = iter(output)

    def check(expected):
        actual = np.asarray(next(lines).split(), dtype=np.float64)
        np.testing.assert_array_equal(actual, np.asarray(expected).ravel())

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
    check(op.gradient(field.ravel()))
    check(op.edge_weights)
    check(op.diagonal())
    check(op.matvec(field.ravel()))
    check(op.rhs(target.reshape(-1, 3), [2.5, 0.125, 4.75]))

    origin = [52375.68, 34888.32, 12985.92]
    spacing = [8.64, 5.21, 14.3]
    grid = PhysicalGrid(shape, origin, spacing, library=library)
    for _ in range(3):
        point = np.asarray(next(lines).split(), dtype=np.float64).reshape(3)
        stencil = grid.point_stencil(point)
        constraint = grid.constraint_stencil(point)
        if stencil is None or constraint is None:
            raise AssertionError("fixture outside physical grid")
        check([index for index, _ in stencil])
        check([coefficient for _, coefficient in stencil])
        check([coefficient for _, coefficient in constraint])
    if list(lines):
        raise AssertionError("unexpected extra native results")
    print("Native FP64 grid, pairs and point stencils match the fixture.")
    check_consensus(library)


if __name__ == "__main__":
    main(sys.argv[1])
