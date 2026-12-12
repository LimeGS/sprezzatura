"""Independent checks of the installed CPU Schwarz path using frozen rational systems."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import oracle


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
    for j, row in enumerate(rows):
        pivot = row[j]
        rows[j] = [v / pivot for v in row]
        for k, other in enumerate(rows):
            if j != k:
                rows[k] = [
                    v - other[j] * a for v, a in zip(other, rows[j], strict=True)
                ]
    for i, row in zip(indices, rows, strict=True):
        field[reference.free[i]] = row[-1]


def run(exe, name, width, root):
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
        for start in range(0, len(field), width):
            indices = [
                i for i, node in enumerate(ref.free) if start <= node < start + width
            ]
            block_solution(ref, field, indices)
        report = invoke("resume", run_dir, 1)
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
        sweeps=final["iterations"],
        first_sweep_errors=steps,
        generation=pointer,
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    exe = parser.parse_args().binary.resolve(strict=True)
    results = []
    for name, width in (("constant", 3), ("ramp", 5), ("coupled", 4), ("coupled", 5)):
        with tempfile.TemporaryDirectory() as folder:
            results.append(run(exe, name, width, Path(folder)))
    print(
        json.dumps(
            {
                "binary_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
                "cases": results,
                "status": "PASS",
            }
        )
    )
