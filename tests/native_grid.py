"""Compare C++ grid outputs against Core in the installed scientific runtime."""

import subprocess
import sys

import numpy as np
import torch
from field_solver import _FieldOperator
from physical_grid import constraint_stencils, point_stencils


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


if __name__ == "__main__":
    main(sys.argv[1])
