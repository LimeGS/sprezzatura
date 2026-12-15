"""Independent exact normal equations for the small, full-support WFROWS1 cases."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction as Q
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "oracle"
CASES = ("ramp", "coupled", "constant")
CORE_TREE = "cf323dfb88c853c37ab8455d35453526a6cca561"
RTOL = 1e-12


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Problem:
    shape: tuple[int, int, int]
    spacing: tuple[int, int, int]
    gradient: tuple[float, float, float]
    anchors: tuple[tuple[int, float], ...]
    pairs: tuple[tuple[int, int], ...]

    @property
    def weights(self) -> list[int]:
        return [
            1 + x + 2 * y + z for z, y, x in itertools.product(*map(range, self.shape))
        ]

    def rows(self):
        """Emit incidence rows in physical XYZ order, independently of PCG stencils."""
        nz, ny, nx = self.shape
        weights = self.weights
        for i in range(len(weights)):
            coords = (i % nx, i // nx % ny, i // (nx * ny))
            for axis, stride in enumerate((1, nx, nx * ny)):
                if coords[axis] + 1 < (nx, ny, nz)[axis]:
                    j = i + stride
                    target = self.gradient[axis] * self.spacing[axis]
                    yield (weights[i] + weights[j]) / 2, target, {i: -1, j: 1}
        for i, j in self.pairs:
            yield 2.5, 0.0, {i: 1, j: -1}

    def prepared(self) -> bytes:
        rows = list(self.rows())
        lines = [("WFROWS1", *self.shape, len(self.anchors), len(rows)), *self.anchors]
        for weight, target, terms in rows:
            entries = itertools.chain.from_iterable(terms.items())
            lines.append((weight, target, len(terms), *entries))
        return "".join(" ".join(map(str, line)) + "\n" for line in lines).encode(
            "ascii"
        )


def case(name: str) -> Problem:
    if name not in CASES:
        raise ValueError("unknown fixture")
    zero = name == "constant"
    coupled = name == "coupled"
    return Problem(
        (2, 2, 3),
        (2, 3, 5),
        (0, 0, 0) if zero else (0.25, -0.5, 0.75),
        ((0, 1.25), (11, -1.75)) if coupled else ((0, 0.0 if zero else 1.25),),
        ((1, 10), (4, 6), (1, 10)) if coupled else (),
    )


@dataclass(frozen=True)
class Exact:
    field: list[Q]
    matrix: list[list[Q]]
    rhs: list[Q]
    free: list[int]
    inverse_norm: Q


def exact(problem: Problem) -> Exact:
    """Small analytical reference only. All input numbers in these fixtures are dyadic."""
    anchors = dict(problem.anchors)
    size = math.prod(problem.shape)
    if not 1 <= size <= 64 or len(anchors) != len(problem.anchors):
        raise ValueError("invalid dimensions or conflicting anchors")
    if any(not 0 <= i < size for i in anchors):
        raise ValueError("invalid anchor")
    free = [i for i in range(size) if i not in anchors]
    n = len(free)
    matrix = [[Q(0)] * n for _ in free]
    rhs = [Q(0)] * n
    for w, target, terms in problem.rows():
        adjusted = Q(target) - sum(c * Q(anchors.get(i, 0)) for i, c in terms.items())
        for i, p in enumerate(free):
            if p in terms:
                scale = Q(w) * terms[p]
                rhs[i] += scale * adjusted
                for j, q in enumerate(free):
                    matrix[i][j] += scale * terms.get(q, 0)

    # Exact Gauss-Jordan elimination also gives a case-specific residual-to-error bound.
    aug = [
        row + [Q(i == j) for j in range(n)] + [rhs[i]] for i, row in enumerate(matrix)
    ]
    for i, row in enumerate(aug):
        pivot = row[i]
        if pivot <= 0:
            raise ValueError("normal matrix is not positive definite")
        aug[i] = [v / pivot for v in row]
        for j, other in enumerate(aug):
            if i != j:
                aug[j] = [v - other[i] * a for v, a in zip(other, aug[i], strict=True)]
    field = [Q(anchors.get(i, 0)) for i in range(size)]
    for i, row in zip(free, aug, strict=True):
        field[i] = row[-1]
    inverse_norm = max((sum(map(abs, row[n:-1])) for row in aug), default=Q(0))
    return Exact(field, matrix, rhs, free, inverse_norm)


def norm(values: list[Q]) -> float:
    return math.sqrt(sum(v * v for v in values))


def reference(problem: Problem, ref: Exact) -> dict:
    return {
        "schema": "oracle/1",
        "prepared_sha256": sha(problem.prepared()),
        "shape_zyx": problem.shape,
        "spacing_xyz_um": problem.spacing,
        "gradient_xyz_turns_per_um": problem.gradient,
        "anchors": problem.anchors,
        "pairs": problem.pairs,
        "units": "turns",
        "mask": [True] * len(ref.field),
        "exact_field": list(map(str, ref.field)),
        "solver_rtol": RTOL,
        "field_atol": float(ref.inverse_norm) * RTOL * (norm(ref.rhs) or 1.0),
        "field_rtol": 0.0,
    }


def frozen(name: str) -> tuple[Problem, Exact, dict]:
    problem = case(name)
    ref = exact(problem)
    expected = reference(problem, ref)
    raw = (FIXTURES / f"{name}.json").read_bytes()
    if raw != (json.dumps(expected, indent=2, sort_keys=True) + "\n").encode():
        raise ValueError(f"{name}: oracle manifest drift")
    if sha((FIXTURES / f"{name}.rows").read_bytes()) != expected["prepared_sha256"]:
        raise ValueError(f"{name}: prepared input drift")
    return problem, ref, expected


def compare(
    problem: Problem,
    ref: Exact,
    manifest: dict,
    values: list[float],
    *,
    shape: tuple[int, int, int],
    units: str,
    mask: list[bool],
) -> dict:
    """Compare on the declared domain, with exact binary64 inputs for the free residual."""
    size = len(ref.field)
    if shape != problem.shape or units != manifest["units"] or len(values) != size:
        raise ValueError("shape or units mismatch")
    if len(mask) != size or any(type(value) is not bool for value in mask):
        raise ValueError("invalid mask")
    support = manifest["mask"]
    stats = {
        "union": sum(a or b for a, b in zip(mask, support, strict=True)),
        "lost": sum(b and not a for a, b in zip(mask, support, strict=True)),
        "gained": sum(a and not b for a, b in zip(mask, support, strict=True)),
    }
    if mask != support or not all(mask):
        raise ValueError(f"full-support mask mismatch: {stats}")
    if not all(type(v) in (float, int) and math.isfinite(v) for v in values):
        raise ValueError("invalid field")
    if any(values[i] != v for i, v in problem.anchors):
        raise ValueError("hard anchor differs")
    field = list(map(Q, values))
    errors = [abs(v - r) for v, r in zip(field, ref.field, strict=True)]
    worst = errors.index(max(errors))
    z, yx = divmod(worst, shape[1] * shape[2])
    y, x = divmod(yx, shape[2])
    ordered = sorted(errors)
    violations = sum(
        err > manifest["field_atol"] + manifest["field_rtol"] * abs(r)
        for err, r in zip(errors, ref.field, strict=True)
    )
    residual = [
        rhs - sum(a * field[i] for a, i in zip(row, ref.free, strict=True))
        for row, rhs in zip(ref.matrix, ref.rhs, strict=True)
    ]
    relative = norm(residual) / (norm(ref.rhs) or 1.0)
    energy = sum(
        Q(w) * (sum(c * field[i] for i, c in terms.items()) - Q(t)) ** 2
        for w, t, terms in problem.rows()
    )
    return {
        "status": "PASS"
        if not violations and relative <= manifest["solver_rtol"]
        else "FAIL",
        "support": stats,
        "max": float(errors[worst]),
        "worst_zyx": [z, y, x],
        "rms": norm(errors) / math.sqrt(size),
        **{
            f"p{p}": float(ordered[math.ceil(size * p / 100) - 1]) for p in (50, 95, 99)
        },
        "out_of_range": violations,
        "residual_norm": norm(residual),
        "relative_residual": relative,
        "energy": float(energy),
    }


def core_result(path: Path, problem: Problem) -> dict:
    """Require an isolated checkout at the API tree, with no substituted modules."""
    path = path.resolve()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", path, *args], text=True).strip()

    if git("rev-parse", "HEAD^{tree}") != CORE_TREE or git("status", "--porcelain"):
        raise ValueError("expected clean, frozen core checkout")
    sys.dont_write_bytecode = True
    if sys.path[0] != str(path / "src"):
        sys.path.insert(0, str(path / "src"))
    import field_solver
    import numpy as np
    import torch

    for module in (
        field_solver,
        field_solver.field_kernels,
        sys.modules["field_accuracy"],
    ):
        expected = path / "src" / (module.__name__ + ".py")
        if Path(module.__file__).resolve() != expected:
            raise ValueError(f"unexpected module path: {module.__file__}")
    fixed = np.full(problem.shape, np.nan)
    for i, value in problem.anchors:
        fixed.flat[i] = value
    field, info = field_solver.solve_field(
        np.broadcast_to(problem.gradient, (*problem.shape, 3)).astype(float),
        np.array(problem.weights, dtype=float).reshape(problem.shape),
        spacing_xyz=problem.spacing,
        pairs=list(problem.pairs),
        lam=2.5,
        fixed=fixed,
        dtype="float64",
        device="cpu",
        preconditioner="jacobi",
        kernel="eager",
        rtol=RTOL,
        maxiter=100,
    )
    # This tree only emits a kernel key on a non-eager request.
    if (
        field.shape != problem.shape
        or field.dtype != np.float64
        or "kernel" in info
        or "kernel_fallback" in info
    ):
        raise ValueError("unexpected historical backend or field")
    return dict(
        info,
        field=field.ravel().tolist(),
        commit=git("rev-parse", "HEAD"),
        torch=torch.__version__,
        numpy=np.__version__,
        module=str(field_solver.__file__),
    )


def decoded(
    root: Path,
    identity: str,
    size: int,
    *,
    iterations: int,
    budget: int,
    anchors: tuple[tuple[int, float], ...],
) -> tuple[bytes, list[float]]:
    digest = (root / "CURRENT").read_text()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid checkpoint pointer")
    data = (root / digest).read_bytes()
    if sha(data) != digest:
        raise ValueError("corrupt checkpoint")
    lines = data.decode("ascii").splitlines()
    if type(iterations) is not int or not 0 <= iterations <= budget:
        raise ValueError("invalid iteration cursor")
    if len(lines) != 4 or lines[0] != f"WFPCG1 {identity} {iterations}":
        raise ValueError("checkpoint identity mismatch")
    if any(len(line.split()) != size for line in lines[1:]):
        raise ValueError("checkpoint dimensions differ")
    if not all(
        math.isfinite(float(value)) for row in lines[1:] for value in row.split()
    ):
        raise ValueError("non-finite checkpoint value")
    field, residual, direction = [list(map(float, line.split())) for line in lines[1:]]
    if any(field[i] != v or residual[i] != 0 or direction[i] != 0 for i, v in anchors):
        raise ValueError("invalid checkpoint anchor")
    return data, field


def native_result(binary: Path, name: str) -> dict:
    from tempfile import TemporaryDirectory

    binary = binary.resolve()
    source = FIXTURES / f"{name}.rows"
    with TemporaryDirectory(prefix="sp-oracle-") as tmp:
        root = Path(tmp)
        data = root / "input.rows"
        raw = source.read_bytes()
        data.write_bytes(raw)
        # All fixture numbers are small dyadics, C++ general format at precision 17.
        canonical = (
            "\n".join(
                " ".join(
                    v if v == "WFROWS1" else format(float(v), ".17g")
                    for v in line.split()
                )
                for line in raw.decode().splitlines()
            )
            + "\n"
        )
        identity = sha(canonical.encode())
        size = math.prod(case(name).shape)

        def run(action: str, run_id: str, *args: str) -> dict:
            output = subprocess.check_output(
                [binary, action, data, root / run_id, *args], cwd=root, text=True
            )
            if data.read_bytes() != raw:
                raise ValueError("input changed")
            receipt = json.loads(output)
            json.dumps(receipt, allow_nan=False)
            expected = {
                "backend": "cpu",
                "method": "jacobi-pcg",
                "precision": "float64",
                "nodes": size,
                "rtol": RTOL,
                "problem_sha256": identity,
            }
            if receipt["reason"] != (
                "converged" if receipt["converged"] else "maxiter"
            ):
                raise ValueError("inconsistent native stop reason")
            if any(receipt[k] != v for k, v in expected.items()):
                raise ValueError("native identity mismatch")
            return receipt

        def saved(run_id: str, receipt: dict, budget: int) -> bytes:
            payload, field = decoded(
                root / run_id,
                identity,
                size,
                iterations=receipt["iterations"],
                budget=budget,
                anchors=case(name).anchors,
            )
            if receipt["field"] != field:
                raise ValueError("checkpoint and reported field differ")
            return payload

        solved = run("solve", "continuous", "100")
        verified = run("verify", "continuous")
        payload = saved("continuous", verified, 100)
        results = [solved]
        if name != "constant":
            partial = run("solve", "resumed", "1")
            if partial["converged"] is not False or partial["iterations"] != 1:
                raise ValueError("expected a single, incomplete iteration")
            saved("resumed", partial, 1)
            results.extend([run("resume", "resumed", "99"), run("verify", "resumed")])
            if saved("resumed", results[-1], 100) != payload:
                raise ValueError("restart changed checkpoint bytes")
        for result in results:
            if any(
                result[k] != verified[k] for k in ("field", "iterations", "converged")
            ):
                raise ValueError("restart or persisted field differs")
        return dict(
            verified,
            checkpoint_sha256=sha(payload),
            binary_sha256=sha(binary.read_bytes()),
            resumed=name != "constant",
        )


def run_case(name: str, core: Path | None, native: Path | None) -> dict:
    problem, ref, manifest = frozen(name)
    checks = {}
    for label, output in (
        ("core", core_result(core, problem) if core else None),
        ("native", native_result(native, name) if native else None),
    ):
        if output is None:
            continue
        metrics = compare(
            problem,
            ref,
            manifest,
            output["field"],
            shape=problem.shape,
            mask=[True] * len(output["field"]),
            units="turns",
        )
        if (
            output["converged"] is not True
            or not 0 <= output["relative_residual"] <= RTOL
        ):
            metrics["status"] = "FAIL"
        if label == "native" and not math.isclose(
            metrics["energy"], output["energy"], abs_tol=1e-20, rel_tol=1e-12
        ):
            metrics["status"] = "FAIL"
        checks[label] = {"metrics": metrics, "receipt": output}
    delta = location = None
    if core and native:
        gaps = [
            abs(a - b)
            for a, b in zip(
                checks["core"]["receipt"]["field"],
                checks["native"]["receipt"]["field"],
                strict=True,
            )
        ]
        delta = max(gaps)
        z, yx = divmod(gaps.index(delta), math.prod(problem.shape[1:]))
        location = [z, *divmod(yx, problem.shape[-1])]
    return {
        "max_native_vs_core": delta,
        "worst_native_vs_core_zyx": location,
        "case": name,
        "input_sha256": manifest["prepared_sha256"],
        "manifest_sha256": sha((FIXTURES / f"{name}.json").read_bytes()),
        "frozen": "PASS",
        "checks": checks,
        "status": "FAIL"
        if any(v["metrics"]["status"] == "FAIL" for v in checks.values())
        else "PASS"
        if checks
        else "NOT_RUN",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--core", type=Path, help="clean historical checkout")
    parser.add_argument("--native", type=Path, help="path to sprezzatura-native")
    args = parser.parse_args()
    results = []
    for name in [args.case] if args.case else CASES:
        try:
            results.append(run_case(name, args.core, args.native))
        except (
            ValueError,
            KeyError,
            TypeError,
            ImportError,
            ArithmeticError,
            OSError,
            subprocess.CalledProcessError,
        ) as e:
            results.append({"case": name, "status": "FAIL", "error": str(e)})
    print(json.dumps(results, sort_keys=True, allow_nan=False))
    return int(any(row["status"] == "FAIL" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
