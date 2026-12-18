"""Compare native grids and consensus against Core in the installed runtime."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from field_constraints import QuadraticConstraints
from field_solver import _FieldOperator
from physical_grid import constraint_stencils, point_stencils
from sprezzatura import EngineError
from sprezzatura.consensus import ConsensusOperator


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
    core = QuadraticConstraints(matrix, weights, targets, groups)
    native = ConsensusOperator.from_core(core, library=library)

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

    def compare(op, reference, nodes, exterior, field):
        reduced = normal[np.ix_(nodes, nodes)]
        shifted = (rhs - normal @ exterior)[nodes]
        full = exterior.copy()
        full[nodes] = field
        errors = matrix @ full - targets
        torch_op = reference.operator("cpu", dtype=np.float64)
        equal(op.shape, reference.matrix.shape)
        equal(op.apply(field), reference.matrix @ field)
        equal(op.adjoint(values), reference.matrix.T @ values)
        equal(
            op.center_weight(values), torch_op.center_weight(torch.from_numpy(values))
        )
        equal(op.center_weight(values), center @ values)
        equal(op.matvec(field), torch_op.matvec(torch.from_numpy(field)))
        equal(op.rhs(), torch_op.rhs())
        equal(op.diagonal(), reference.diagonal)
        equal(op.rhs(), shifted)
        equal(op.diagonal(), np.diag(reduced))
        for basis, column in zip(np.eye(len(nodes)), reduced.T, strict=True):
            equal(op.matvec(basis), column)
        equal(op.residual(field), reference.residual(field))
        equal(op.residual(field), core.residual(full))
        equal(op.energy(field), errors @ center @ errors)

    previous = np.array([3.5, -1, 2, 0.25])
    compare(native, core, np.arange(4), np.zeros(4), previous)
    # Row 2 has no local columns. Its value still changes the local RHS.
    nodes = np.array([3, 0])
    for offset in (0, 4):
        old = previous.copy()
        old[2] += offset
        exterior = old.copy()
        exterior[nodes] = 0
        compare(
            native.restrict(nodes, old),
            core.restrict(nodes, old),
            nodes,
            exterior,
            np.array([-2.0, 0.75]),
        )
    with np.testing.assert_raises(EngineError):
        native.restrict([0, 0], previous)
    with np.testing.assert_raises(EngineError):
        native.restrict(nodes, previous[:-1])
    print(
        "Native FP64 consensus and two restrictions match Core and the dense pair form."
    )


def main(binary):
    output = subprocess.check_output([binary, "--fixture"], text=True).splitlines()
    rows = iter(output)

    def check(expected):
        actual = np.asarray(next(rows).split(), dtype=np.float64)
        np.testing.assert_array_equal(actual, np.asarray(expected).ravel())

    shape = (3, 2, 4)
    i = torch.arange(24, dtype=torch.float64).reshape(shape)
    field = (i.square().remainder(23) - 7) / 13
    weights = (i + 1) / 7
    target = torch.stack([i / 9, (3 - i) / 8, i.remainder(5) - 1.5], dim=-1)
    pairs = torch.tensor([[0, 23], [13, 5], [13, 5], [9, 9]])
    op = _FieldOperator(weights, pairs, 0.375)
    check(torch.cat([(field[hi] - field[lo]).ravel() for lo, hi, _ in op.edges]))
    check(torch.cat([weight.ravel() for _, _, weight in op.edges]))
    check(op.diagonal)
    check(op.matvec(field))
    check(op.rhs(target, [2.5, 0.125, 4.75]))

    origin = [52375.68, 34888.32, 12985.92]
    spacing = [8.64, 5.21, 14.3]
    for _ in range(3):
        point = np.asarray(next(rows).split(), dtype=np.float64).reshape(1, 3)
        nodes, coefficients, valid = point_stencils(point, origin, spacing, shape)
        _, constraint, supported = constraint_stencils(point, origin, spacing, shape)
        if not (valid[0] and supported[0]):
            raise AssertionError("fixture outside physical grid")
        check(nodes)
        check(coefficients)
        check(constraint)
    if list(rows):
        raise AssertionError("unexpected extra native results")
    print("Native FP64 grid, pairs and point stencils match Core.")
    extension = "dylib" if sys.platform == "darwin" else "so"
    check_consensus(Path(binary).with_name(f"libwf_solver.{extension}"))


if __name__ == "__main__":
    main(sys.argv[1])
