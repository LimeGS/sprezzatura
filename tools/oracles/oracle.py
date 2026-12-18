"""Compatibility adapter for Python evidence, benchmarks and explicit Core runs."""

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path
from types import SimpleNamespace

RUN = Path(__file__).resolve().with_name("run.sh")
FIXTURES = RUN.parents[2] / "tests" / "fixtures" / "oracle"
CASES = ("ramp", "coupled", "constant")
CORE_TREE = "cf323dfb88c853c37ab8455d35453526a6cca561"
RTOL = 1e-12


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@cache
def _adapter():
    path = subprocess.check_output(["bash", RUN, "oracle_adapter"], text=True).strip()
    evaluate = ctypes.CDLL(path).oracle_evaluate
    evaluate.argtypes = [ctypes.c_char_p]
    evaluate.restype = ctypes.c_char_p
    return evaluate


def evaluate(op, **kwargs):
    data = json.dumps(dict(op=op, **kwargs), allow_nan=False).encode()
    result = json.loads(_adapter()(data))
    if isinstance(result, dict) and "error" in result:
        raise ValueError(result["error"])
    return result


@dataclass(frozen=True)
class Problem:
    name: str
    shape: tuple
    spacing: tuple
    gradient: tuple
    anchors: tuple
    pairs: tuple

    def prepared(self):
        return (FIXTURES / f"{self.name}.rows").read_bytes()

    @property
    def weights(self):
        return [
            1 + x + 2 * y + z for z, y, x in itertools.product(*map(range, self.shape))
        ]


def frozen(name):
    manifest = evaluate("frozen", name=name)
    problem = Problem(
        name,
        tuple(manifest["shape_zyx"]),
        tuple(manifest["spacing_xyz_um"]),
        tuple(manifest["gradient_xyz_turns_per_um"]),
        tuple(map(tuple, manifest["anchors"])),
        tuple(map(tuple, manifest["pairs"])),
    )
    ref = SimpleNamespace(field=list(map(Fraction, manifest["exact_field"])))
    return problem, ref, manifest


def compare(problem, ref, manifest, values, *, shape, units, mask):
    if [str(q) for q in ref.field] != manifest["exact_field"]:
        raise ValueError("reference mismatch")
    return evaluate(
        "compare", name=problem.name, field=values, shape=shape, units=units, mask=mask
    )


def decoded(root, identity, size, *, iterations, budget, anchors):
    state = evaluate(
        "decode",
        root=str(root),
        identity=identity,
        size=size,
        iterations=iterations,
        budget=budget,
        anchors=anchors,
    )
    return state["payload"].encode("ascii"), state["field"]


def core_result(path: Path, problem: Problem) -> dict:
    """Require an isolated checkout at the API tree, with no substituted modules."""
    path = path.resolve()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", path, *args], text=True).strip()

    if git("rev-parse", "HEAD^{tree}") != CORE_TREE or git("status", "--porcelain"):
        raise ValueError("expected clean, frozen core checkout")
    sys.dont_write_bytecode = True
    if str(path / "src") not in sys.path[:1]:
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


def run_case(name, core, native):
    command = ["bash", RUN, "oracle", "--case", name]
    if native:
        command.extend(["--native", native])
    (result,) = json.loads(subprocess.check_output(command))
    if not core:
        return result
    problem, ref, manifest = frozen(name)
    output = core_result(core, problem)
    field = output["field"]
    metrics = compare(
        problem,
        ref,
        manifest,
        field,
        shape=problem.shape,
        units="turns",
        mask=manifest["mask"],
    )
    if output["converged"] is not True or not 0 <= output["relative_residual"] <= RTOL:
        metrics["status"] = "FAIL"
    result["checks"]["core"] = {"metrics": metrics, "receipt": output}
    result["status"] = metrics["status"]
    if native:
        other = result["checks"]["native"]["receipt"]["field"]
        gaps = [abs(a - b) for a, b in zip(field, other, strict=True)]
        delta = max(gaps)
        z, yx = divmod(gaps.index(delta), math.prod(problem.shape[1:]))
        result["max_native_vs_core"] = delta
        result["worst_native_vs_core_zyx"] = [z, *divmod(yx, problem.shape[-1])]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--core", type=Path, help="clean historical checkout")
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    if not args.core:
        command = ["bash", RUN, "oracle"]
        if args.case:
            command.extend(["--case", args.case])
        if args.native:
            command.extend(["--native", args.native])
        return subprocess.call(command)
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
