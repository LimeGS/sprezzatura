"""Independent checks of the installed CPU Schwarz path using frozen rational systems."""

import argparse
import hashlib
import itertools
import json
import math
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.oracles import oracle


def require(ok, diagnostic):
    if not ok:
        raise ValueError(diagnostic)


def block_solution(reference, field, indices):
    """Dense elimination of a restricted global system with exterior values fixed."""
    rows = []
    for i in indices:
        rhs = reference.rhs[i] - sum(
            c * field[node]
            for j, (c, node) in enumerate(
                zip(reference.matrix[i], reference.free, strict=True)
            )
            if j not in indices
        )
        rows.append([reference.matrix[i][j] for j in indices] + [rhs])
    eliminate(rows)
    for i, row in zip(indices, rows, strict=True):
        field[reference.free[i]] = row[-1]


def eliminate(rows):
    for j, row in enumerate(rows):
        pivot = row[j]
        rows[j] = [v / pivot for v in row]
        for k, other in enumerate(rows):
            if j != k:
                rows[k] = [
                    v - other[j] * a for v, a in zip(other, rows[j], strict=True)
                ]


def coarse_solution(problem, ref, field, factor):
    """Evaluate tensor hat functions exactly and project the full normal matrix."""
    axes = [sorted(set(range(0, n, factor)) | {n - 1}) for n in problem.shape]
    points = list(itertools.product(*map(range, problem.shape)))

    def hat(x, axis, k):
        center = axis[k]
        if x == center:
            return Fraction(1)
        edge = axis[k + (1 if x > center else -1)]
        return max(Fraction(0), Fraction(edge - x, edge - center))

    basis = []
    for knot in itertools.product(*map(range, map(len, axes))):
        column = [
            math.prod(
                hat(x, a, k) for x, a, k in zip(points[i], axes, knot, strict=True)
            )
            for i in ref.free
        ]
        if any(column):
            basis.append(column)

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    x = [field[i] for i in ref.free]
    residual = [b - dot(row, x) for row, b in zip(ref.matrix, ref.rhs, strict=True)]
    images = [[dot(row, col) for row in ref.matrix] for col in basis]
    system = [
        [dot(col, image) for image in images] + [dot(col, residual)] for col in basis
    ]
    eliminate(system)
    for col, row in zip(basis, system, strict=True):
        for node, value in zip(ref.free, col, strict=True):
            field[node] += value * row[-1]


def sweep_error(field, free, expected):
    errors = [abs(field[i] - v) for i, v in zip(free, expected, strict=True)]
    require(all(map(math.isfinite, errors)), "nonfinite transfer comparison")
    return max(errors)


def python_sweep(core, problem, ref, factor):
    # Reuse the pin and import isolation checks before loading the legacy transfer.
    oracle.core_result(core, oracle.case("ramp"))
    import field_block_coarse
    import numpy as np
    import scipy.sparse as sp

    require(
        Path(field_block_coarse.__file__).resolve()
        == core.resolve() / "src" / "field_block_coarse.py",
        "unexpected transfer module",
    )
    space = field_block_coarse.CoarseSpace(problem.shape, factor)
    points = np.stack(np.unravel_index(ref.free, problem.shape), axis=-1)
    transfer = space.rows(points)
    matrix = sp.csr_matrix(np.asarray(ref.matrix, dtype=float))
    space.matrix = transfer.T @ matrix @ transfer
    solve, _ = space.solver(direct_limit=64)
    values = transfer @ solve(transfer.T @ np.asarray(ref.rhs, dtype=float))
    for i, b in enumerate(ref.rhs):
        values[i] += (float(b) - (matrix.getrow(i) @ values).item()) / matrix[i, i]
    return values


def run(exe, name, width, root, factor=None):
    source = oracle.FIXTURES / f"{name}.rows"
    problem, ref, manifest = oracle.frozen(name)
    run_dir = root / "split"
    whole = root / "whole"

    def invoke(action, folder, *args):
        return json.loads(
            subprocess.check_output(
                [
                    exe,
                    "--block-size",
                    str(width),
                    *(["--coarse-factor", str(factor)] if factor else []),
                    action,
                    source,
                    folder,
                    *map(str, args),
                ]
            )
        )

    field = [Fraction(0)] * len(ref.field)
    for i, v in problem.anchors:
        field[i] = Fraction(v)
    report = invoke("solve", run_dir, 0)
    steps = []
    while len(steps) < 4 and not report["converged"]:
        if factor:
            coarse_solution(problem, ref, field, factor)
        for start in range(0, len(field), width):
            indices = [
                i for i, node in enumerate(ref.free) if start <= node < start + width
            ]
            block_solution(ref, field, indices)
        prior = report["energy"]
        report = invoke("resume", run_dir, 1)
        require(report["energy"] <= prior, "increased energy")
        error = max(
            abs(Fraction(a) - b) for a, b in zip(report["field"], field, strict=True)
        )
        require(error <= manifest["field_atol"], "restricted dense solution differs")
        steps.append(float(error))
    # Lose an unpublished temporary write and recover from the committed pointer.
    (run_dir / ".stage").write_text("incomplete")
    final = invoke("resume", run_dir, 256 - len(steps))
    require(final == invoke("solve", whole, 256), "initial sweep budget changed result")
    if not final["converged"]:
        require(final["iterations"] == 256, "incomplete pause cursor")
        final = invoke("resume", run_dir, 256)
        whole = root / "long"
        require(
            final == invoke("solve", whole, 512), "extended sweep budget changed result"
        )
    require(
        final == invoke("verify", run_dir),
        "restart changed result",
    )
    pointer = (run_dir / "CURRENT").read_text()
    require(pointer == (whole / "CURRENT").read_text(), "restart changed generation")
    require(
        final["method"] == "multiplicative-schwarz"
        and final["block_size"] == width
        and final.get("coarse_factor") == factor
        and final["converged"],
        "method mismatch or incomplete",
    )
    result = oracle.compare(
        problem,
        ref,
        manifest,
        final["field"],
        shape=problem.shape,
        units="turns",
        mask=manifest["mask"],
    )
    require(result["status"] == "PASS", "global residual or field failed")
    return dict(
        case=name,
        width=width,
        factor=factor,
        sweeps=final["iterations"],
        first_sweep_errors=steps,
        generation=pointer,
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--core", type=Path)
    args = parser.parse_args()
    exe = args.binary.resolve(strict=True)
    results = []
    for name, width in (("constant", 3), ("ramp", 5), ("coupled", 4), ("coupled", 5)):
        with tempfile.TemporaryDirectory() as folder:
            results.append(run(exe, name, width, Path(folder)))
        with tempfile.TemporaryDirectory() as folder:
            results.append(run(exe, name, width, Path(folder), 2))
    # Interior interpolation on all axes and a shortened last X interval.
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        problem = oracle.Problem(
            (3, 3, 5),
            (2, 3, 5),
            (0.25, -0.5, 0.75),
            ((0, 1.25), (44, -1.75)),
            ((1, 43), (6, 30)),
        )
        source = root / "grid.rows"
        source.write_bytes(problem.prepared())
        ref = oracle.exact(problem)
        field = [Fraction(0)] * 45
        for node, value in problem.anchors:
            field[node] = Fraction(value)
        coarse_solution(problem, ref, field, 3)
        for i in range(len(ref.free)):
            block_solution(ref, field, [i])
        report = json.loads(
            subprocess.check_output(
                [
                    exe,
                    "--spill-rows",
                    "--workers",
                    "4",
                    "--coarse-factor",
                    "3",
                    "--block-size",
                    "1",
                    "solve",
                    source,
                    root / "out",
                    "1",
                ]
            )
        )
        error = max(
            abs(Fraction(a) - b) for a, b in zip(report["field"], field, strict=True)
        )
        require(error < Fraction(1, 10**11), "trilinear projection differs")
        comparison = {}
        if args.core:
            expected = python_sweep(args.core, problem, ref, 3)
            diff = sweep_error(report["field"], ref.free, expected)
            require(diff < 1e-11, "legacy coarse transfer differs")
            comparison = {
                "python_sweep_error": float(diff),
                "core_tree": oracle.CORE_TREE,
            }
    print(
        json.dumps(
            {
                "binary_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
                **comparison,
                "cases": results,
                "interior_sweep_error": float(error),
                "status": "PASS",
            }
        )
    )
