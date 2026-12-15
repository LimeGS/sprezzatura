"""Prepared CPU sessions and opt-in workflows for installed scientific profiles."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from dataclasses import field as _field
from pathlib import Path
from typing import Literal

from .prepared import PreparedRun as PreparedRun
from .problem import SPILL_NODES, SPILL_ROWS
from .problem import FieldProblem as FieldProblem
from .science import GlobalField as GlobalField
from .science import Reconstruction as Reconstruction
from .science import RunOptions as RunOptions


class EngineError(RuntimeError):
    """Engine unavailable, execution failed, or response incompatible."""


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass(frozen=True)
class SolvePlan:
    backend: Literal["cpu"]
    precision: Literal["float64"]
    method: Literal["jacobi-pcg", "multiplicative-schwarz", "amg-pcg"]
    problem_sha256: str
    nodes: int
    rows: int
    rtol: float

    def __post_init__(self) -> None:
        if (
            self.backend != "cpu"
            or self.precision != "float64"
            or self.method not in ("jacobi-pcg", "multiplicative-schwarz", "amg-pcg")
            or self.rtol != 1e-12
            or not re.fullmatch("[0-9a-f]{64}", self.problem_sha256)
            or type(self.nodes) is not int
            or not 1 <= self.nodes <= SPILL_NODES
            or type(self.rows) is not int
            or not 0 <= self.rows <= SPILL_ROWS
        ):
            raise ValueError("unexpected native plan")


@dataclass(frozen=True)
class _ReportSummary(SolvePlan):
    iterations: int
    residual_norm: float
    relative_residual: float
    energy: float
    converged: bool
    reason: Literal["converged", "maxiter"]
    physical_review: Literal["unassessed"]

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            type(self.iterations) is not int
            or not 0 <= self.iterations <= 1_000_000
            or type(self.converged) is not bool
            or self.reason != ("converged" if self.converged else "maxiter")
            or self.physical_review != "unassessed"
            or not all(
                _number(v) and v >= 0
                for v in (self.residual_norm, self.relative_residual, self.energy)
            )
        ):
            raise ValueError("invalid native report")
        # Native checks norm <= rtol * scale, then rounds norm / scale for reporting.
        if self.converged and self.relative_residual > math.nextafter(
            self.rtol, math.inf
        ):
            raise ValueError("convergence contradicts reported residual")


@dataclass(frozen=True)
class VerificationReport(_ReportSummary):
    field: tuple[float, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.field) != self.nodes or not all(map(_number, self.field)):
            raise ValueError("invalid native report")


@dataclass(frozen=True)
class AMGPlan(SolvePlan):
    amg_levels: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.method != "amg-pcg"
            or type(self.amg_levels) is not int
            or not 1 <= self.amg_levels <= 12
            or self.nodes > 8192
            or self.rows > 32768
        ):
            raise ValueError("invalid AMG plan")
        # Every free degree has an independent row. The native hierarchy
        # ends at 64 unknowns and every transition removes at least 10%.
        remaining = min(self.nodes, self.rows)
        for _ in range(self.amg_levels - 1):
            if remaining <= 64:
                raise ValueError("impossible AMG hierarchy depth")
            remaining = 9 * remaining // 10


@dataclass(frozen=True)
class AMGReport(VerificationReport, AMGPlan):
    """Committed PCG iterations with an algebraic multigrid preconditioner."""


@dataclass(frozen=True)
class SchwarzPlan(SolvePlan):
    block_size: int
    blocks: int
    coarse_factor: int | None = _field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.method != "multiplicative-schwarz"
            or type(self.block_size) is not int
            or not 1 <= self.block_size <= self.nodes
            or (
                self.coarse_factor is not None
                and (
                    type(self.coarse_factor) is not int
                    or not 2 <= self.coarse_factor <= 65536
                )
            )
            or type(self.blocks) is not int
            or self.blocks != (self.nodes + self.block_size - 1) // self.block_size
        ):
            raise ValueError("invalid Schwarz partition")


@dataclass(frozen=True)
class _SchwarzSummary(_ReportSummary, SchwarzPlan):
    """Scalar receipt for the scientific adapter's separately streamed field."""


@dataclass(frozen=True)
class SchwarzReport(VerificationReport, SchwarzPlan):
    """The iteration cursor counts committed full sweeps."""


@dataclass(frozen=True)
class Snapshot(VerificationReport):
    generation_sha256: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if not re.fullmatch("[0-9a-f]{64}", self.generation_sha256):
            raise ValueError("invalid generation digest")


@dataclass(frozen=True)
class AMGSnapshot(Snapshot, AMGPlan):
    """Verified AMG-PCG field and its committed generation."""


@dataclass(frozen=True)
class SchwarzSnapshot(Snapshot, SchwarzPlan):
    """Verified field and generation identity under one shared lock."""


@dataclass(frozen=True)
class SweepCommitted:
    """Durable Schwarz publication. Cursor zero denotes the initial field."""

    snapshot: SchwarzSnapshot
    policy_sha256: str


@dataclass(frozen=True)
class SweepResult:
    snapshot: SchwarzSnapshot
    reason: Literal["converged", "policy_stop", "budget", "cancelled"]


def _unique(items: list[tuple[str, object]]) -> dict:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON field")
    return result


def _call(
    binary: Path,
    action: str,
    problem: Path,
    *args: str,
    block_size: int | None = None,
    workers: int = 1,
    coarse_factor: int | None = None,
    spill_rows: bool = False,
    amg: bool = False,
    reader=None,
    pass_fds: tuple[int, ...] = (),
) -> dict:
    options = [] if block_size is None else ["--block-size", str(block_size)]
    if coarse_factor is not None:
        if (
            block_size is None
            or type(coarse_factor) is not int
            or not 2 <= coarse_factor <= 65536
        ):
            raise ValueError(
                "coarse_factor requires Schwarz and an integer in [2,65536]"
            )
        options.extend(["--coarse-factor", str(coarse_factor)])
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("workers must be an integer in [1,32]")
    if workers != 1:
        if block_size is None:
            raise ValueError("parallel workers require a Schwarz partition")
        options.extend(["--workers", str(workers)])
    if type(spill_rows) is not bool:
        raise TypeError("spill_rows must be boolean")
    if spill_rows:
        options.append("--spill-rows")
    if type(amg) is not bool or (amg and options):
        raise ValueError("AMG requires resident PCG without a partition")
    if amg:
        options.append("--amg")
    command: list[str | Path] = [binary, *options, action, problem, *args]
    if reader is None:
        proc = subprocess.run(
            command, check=False, text=True, capture_output=True, pass_fds=pass_fds
        )
        return _response(
            proc, action, lambda: json.loads(proc.stdout, object_pairs_hook=_unique)
        )
    with tempfile.TemporaryFile() as output:
        proc = subprocess.run(
            command,
            check=False,
            text=True,
            stdout=output,
            stderr=subprocess.PIPE,
            pass_fds=pass_fds,
        )
        output.seek(0)
        return _response(proc, action, lambda: reader(output))


def _response(proc, action, decode):
    # 128+N: a cooperative stop after signal N. The engine committed its
    # checkpoint and printed a valid result, so return it marked as stopped.
    stopped = 128 < proc.returncode < 160 and action in {
        "solve",
        "resume",
        "resume-to",
        "seed",
        "restart",
    }
    if (
        proc.returncode != 0
        and not stopped
        and not (action == "verify" and proc.returncode == 2)
    ):
        raise EngineError(proc.stderr.strip() or f"{action} exited {proc.returncode}")
    try:
        data = decode()
        if not isinstance(data, dict):
            raise TypeError("expected JSON object")
        if stopped:
            data["stopped_by_signal"] = proc.returncode - 128
        if action == "verify" and data.get("converged") is not (proc.returncode == 0):
            raise ValueError("verify status and receipt disagree")
        return data
    except (ValueError, TypeError, OverflowError) as exc:
        raise EngineError("invalid engine response") from exc


def _resolve(executable: str | Path, backend: str) -> Path:
    if backend != "cpu":
        raise ValueError("WFROWS1 requires backend='cpu'")
    path = shutil.which(str(executable))
    if not path:
        raise EngineError(
            f"install sprezzatura-native or provide its path: {executable}"
        )
    return Path(path).resolve()


def inspect(
    problem: str | Path,
    *,
    backend: Literal["cpu"],
    executable: str | Path = "sprezzatura-native",
    block_size: int | None = None,
    workers: int = 1,
    coarse_factor: int | None = None,
    spill_rows: bool = False,
    amg: bool = False,
) -> SolvePlan:
    """Inspect without creating a run directory."""
    binary = _resolve(executable, backend)
    try:
        if block_size is not None and (
            type(block_size) is not int
            or not 1 <= block_size <= (SPILL_NODES if spill_rows else 65536)
        ):
            raise ValueError("invalid block size")
        data = _call(
            binary,
            "inspect",
            Path(problem),
            block_size=block_size,
            workers=workers,
            coarse_factor=coarse_factor,
            spill_rows=spill_rows,
            amg=amg,
        )
        if not spill_rows and (data["nodes"] > 65536 or data["rows"] > 131072):
            raise ValueError("unexpected oversized resident plan")
        if amg:
            return AMGPlan(**data)
        if block_size is None:
            if data.get("method") != "jacobi-pcg":
                raise ValueError("unexpected solver")
            return SolvePlan(**data)
        result = SchwarzPlan(**data)
        if result.block_size != block_size or result.coarse_factor != coarse_factor:
            raise ValueError("unexpected partition")
        return result
    except (ValueError, TypeError, KeyError) as exc:
        raise EngineError("incompatible engine or problem") from exc


class Session:
    """Bind one immutable prepared input and installed binary to a native workspace."""

    def __init__(
        self,
        problem: str | Path,
        workspace: str | Path,
        *,
        backend: Literal["cpu"],
        executable: str | Path = "sprezzatura-native",
        block_size: int | None = None,
        workers: int = 1,
        coarse_factor: int | None = None,
        spill_rows: bool = False,
        amg: bool = False,
    ) -> None:
        self._binary = _resolve(executable, backend)
        self._problem = Path(problem).absolute()
        # Bind the parent once so namespace locks and native writes use
        # the same directory, including on macOS where /tmp is an alias.
        path = Path(workspace).absolute()
        self._workspace = path.parent.resolve() / path.name
        self._binary_sha = _sha(self._binary)
        self._plan = inspect(
            self._problem,
            backend=backend,
            executable=self._binary,
            block_size=block_size,
            workers=workers,
            coarse_factor=coarse_factor,
            spill_rows=spill_rows,
            amg=amg,
        )
        self._workers = workers
        self._coarse_factor = coarse_factor
        self._amg = amg
        self._spill_rows = spill_rows
        self._block_size = block_size
        self._input_sha = _sha(self._problem)

    @property
    def plan(self) -> SolvePlan:
        return self._plan

    @property
    def binary_sha256(self) -> str:
        return self._binary_sha

    def _request(self, action: str, *args: str, reader=None, pass_fds=()) -> dict:
        if (
            _sha(self._binary) != self._binary_sha
            or _sha(self._problem) != self._input_sha
        ):
            raise EngineError("binary or problem changed after inspection")
        data = _call(
            self._binary,
            action,
            self._problem,
            str(self._workspace),
            *args,
            block_size=self._block_size,
            workers=self._workers,
            coarse_factor=self._coarse_factor,
            spill_rows=self._spill_rows,
            amg=self._amg,
            reader=reader,
            pass_fds=pass_fds,
        )
        if any(data.get(key) != value for key, value in vars(self.plan).items()):
            raise EngineError("receipt differs from plan")
        return data

    def _execute(self, action: str, *args: str, pass_fds=()) -> VerificationReport:
        data = self._request(action, *args, pass_fds=pass_fds)
        try:
            if not isinstance(data.get("field"), list):
                raise TypeError("expected flat field")
            data["field"] = tuple(data["field"])
            report: type[VerificationReport] = (
                SchwarzReport if self._block_size else VerificationReport
            )
            if action == "snapshot":
                report = SchwarzSnapshot if self._block_size else Snapshot
            if self._amg:
                report = AMGSnapshot if action == "snapshot" else AMGReport
            return report(**data)
        except (TypeError, ValueError, OverflowError) as exc:
            raise EngineError("invalid or incompatible engine receipt") from exc

    @staticmethod
    def _budget(value: int) -> str:
        if type(value) is not int or not 0 <= value <= 1_000_000:
            raise ValueError("iterations must be an integer from 0 to 1000000")
        return str(value)

    @property
    def _journal(self) -> Path:
        return self._workspace.with_name(f".{self._workspace.name}.sweeps")

    def run_policy(
        self,
        target_iterations: int,
        *,
        policy_sha256: str,
        decide: Callable[[SweepCommitted], bool],
        cancelled: Callable[[], bool] | None = None,
    ) -> SweepResult:
        """Reconcile and advance a managed Schwarz run to an absolute budget.

        Use a fresh workspace. A pure decision returning True stops the run
        permanently. Cancellation pauses it. Reuse the same policy digest on
        restart. See docs/explanation/recovery.md for the durability contract.
        """
        from .sweeps import run

        self._budget(target_iterations)
        if not isinstance(self.plan, SchwarzPlan):
            raise TypeError("policy execution requires Schwarz")
        if not isinstance(policy_sha256, str) or not re.fullmatch(
            "[0-9a-f]{64}", policy_sha256
        ):
            raise ValueError("invalid policy SHA-256")
        if not callable(decide) or (cancelled is not None and not callable(cancelled)):
            raise TypeError("invalid policy callbacks")
        return run(self, target_iterations, policy_sha256, decide, cancelled)

    @contextmanager
    def _unmanaged_writer(self) -> Iterator[tuple[int, ...]]:
        import fcntl

        from .sweeps import _lock

        # Existing workspaces already exclude journal creation. Otherwise
        # hold a shared namespace lock from the ownership check through the
        # native write. An orphaned child must retain the same reservation.
        guard = (
            nullcontext()
            if self._workspace.exists()
            else _lock(self._workspace.parent, fcntl.LOCK_SH)
        )
        with guard as parent:
            if (self._journal / "history.sqlite").exists() or (
                self._journal / "managed"
            ).exists():
                raise EngineError("managed session requires run_policy")
            yield () if parent is None else (parent,)

    def _update(self, action: str, iterations: int) -> VerificationReport:
        budget = self._budget(iterations)
        with self._unmanaged_writer() as fds:
            return self._execute(action, budget, pass_fds=fds)

    def solve(self, iterations: int) -> VerificationReport:
        return self._update("solve", iterations)

    def resume(self, additional_iterations: int) -> VerificationReport:
        return self._update("resume", additional_iterations)

    def extend_budget(self, target_iterations: int) -> VerificationReport:
        """Advance to an absolute cursor under one exclusive lock."""
        return self._update("resume-to", target_iterations)

    def snapshot(self) -> Snapshot:
        result = self._execute("snapshot")
        if not isinstance(result, Snapshot):
            raise EngineError("invalid snapshot")
        return result

    def verify(self) -> VerificationReport:
        return self._execute("verify")
