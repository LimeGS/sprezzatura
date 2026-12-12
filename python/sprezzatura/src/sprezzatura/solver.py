"""In-process CPU solver for prepared inputs. No workspace or checkpoint writes."""

import ctypes as ct
from pathlib import Path

from . import AMGReport, EngineError, FieldProblem, SchwarzReport, VerificationReport


class _Report(ct.Structure):
    _fields_ = [
        ("nodes", ct.c_size_t),
        ("rows", ct.c_size_t),
        ("iterations", ct.c_size_t),
        ("amg_levels", ct.c_size_t),
        ("residual_norm", ct.c_double),
        ("relative_residual", ct.c_double),
        ("energy", ct.c_double),
        ("rtol", ct.c_double),
        ("converged", ct.c_int),
        ("problem_sha256", ct.c_char * 65),
        ("error", ct.c_char * 256),
    ]


def solve_rows(
    problem: FieldProblem | bytes,
    iterations: int,
    *,
    library: str | Path,
    block_size: int | None = None,
    workers: int = 1,
    coarse_factor: int | None = None,
    amg: bool = False,
) -> VerificationReport:
    """Use the matching installed libwf_solver, releasing the GIL during the solve."""
    if isinstance(problem, FieldProblem):
        problem = problem.prepared()
    if not isinstance(problem, bytes):
        raise TypeError("expected FieldProblem or WFROWS1 bytes")
    if type(iterations) is not int or not 0 <= iterations <= 1_000_000:
        raise ValueError("invalid iteration budget")
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("invalid worker count")
    if type(amg) is not bool:
        raise ValueError("expected a boolean amg setting")
    if block_size is None:
        if coarse_factor is not None or workers != 1:
            raise ValueError("coarse_factor and parallel workers require Schwarz")
    elif amg or type(block_size) is not int or not 1 <= block_size <= 65536:
        raise ValueError("invalid Schwarz block size or incompatible AMG")
    if coarse_factor is not None and (
        type(coarse_factor) is not int or not 2 <= coarse_factor <= 65536
    ):
        raise ValueError("invalid coarse factor")
    try:
        solve = ct.CDLL(str(Path(library).resolve(strict=True))).wf_solve_rows_v1
    except (OSError, AttributeError) as exc:
        raise EngineError(f"cannot load the native v1 solver from {library}") from exc
    solve.argtypes = [
        ct.c_char_p,
        *([ct.c_size_t] * 5),
        ct.c_int,
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        ct.POINTER(_Report),
    ]
    solve.restype = ct.c_int
    # The resident parser accepts at most 65536 nodes. Never size allocations
    # from a count in an unvalidated caller-supplied header.
    field = (ct.c_double * 65536)()
    report = _Report()
    if solve(
        problem,
        len(problem),
        iterations,
        block_size or 0,
        workers,
        coarse_factor or 0,
        amg,
        field,
        len(field),
        ct.byref(report),
    ):
        raise EngineError(report.error.decode("utf-8", errors="replace"))
    if (
        report.nodes > len(field)
        or report.converged not in (0, 1)
        or report.iterations > iterations
    ):
        raise EngineError("incompatible native solver response")
    values = {
        "backend": "cpu",
        "precision": "float64",
        "nodes": report.nodes,
        "rows": report.rows,
        "iterations": report.iterations,
        "field": tuple(field[: report.nodes]),
        "residual_norm": report.residual_norm,
        "relative_residual": report.relative_residual,
        "energy": report.energy,
        "converged": bool(report.converged),
        "reason": "converged" if report.converged else "maxiter",
        "problem_sha256": report.problem_sha256.decode("ascii"),
        "rtol": report.rtol,
        "physical_review": "unassessed",
    }
    if block_size:
        return SchwarzReport(
            **values,
            method="multiplicative-schwarz",
            block_size=block_size,
            blocks=(report.nodes + block_size - 1) // block_size,
            coarse_factor=coarse_factor,
        )
    if amg:
        return AMGReport(**values, method="amg-pcg", amg_levels=report.amg_levels)
    return VerificationReport(**values, method="jacobi-pcg")
