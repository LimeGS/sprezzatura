"""Private prepared CPU pilot. Only the native executable writes the workspace."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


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
    method: Literal["jacobi-pcg"]
    problem_sha256: str
    nodes: int
    rows: int
    rtol: float

    def __post_init__(self) -> None:
        if (
            self.backend != "cpu"
            or self.precision != "float64"
            or self.method != "jacobi-pcg"
            or self.rtol != 1e-12
            or not re.fullmatch("[0-9a-f]{64}", self.problem_sha256)
            or type(self.nodes) is not int
            or not 1 <= self.nodes <= 65536
            or type(self.rows) is not int
            or not 0 <= self.rows <= 131072
        ):
            raise ValueError("unexpected native plan")


@dataclass(frozen=True)
class VerificationReport(SolvePlan):
    iterations: int
    residual_norm: float
    relative_residual: float
    energy: float
    converged: bool
    reason: Literal["converged", "maxiter"]
    physical_review: Literal["unassessed"]
    field: tuple[float, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            type(self.iterations) is not int
            or not 0 <= self.iterations <= 1_000_000
            or type(self.converged) is not bool
            or self.reason != ("converged" if self.converged else "maxiter")
            or self.physical_review != "unassessed"
            or len(self.field) != self.nodes
            or not all(map(_number, self.field))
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


def _unique(items: list[tuple[str, object]]) -> dict:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON field")
    return result


def _call(binary: Path, action: str, problem: Path, *args: str) -> dict:
    proc = subprocess.run(
        [binary, action, problem, *args], check=False, text=True, capture_output=True
    )
    if proc.returncode != 0 and not (action == "verify" and proc.returncode == 2):
        raise EngineError(proc.stderr.strip() or f"{action} exited {proc.returncode}")
    try:
        data = json.loads(proc.stdout, object_pairs_hook=_unique)
        if not isinstance(data, dict):
            raise TypeError("expected JSON object")
        if action == "verify" and data.get("converged") is not (proc.returncode == 0):
            raise ValueError("verify status and receipt disagree")
        return data
    except (ValueError, TypeError) as exc:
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
) -> SolvePlan:
    """Inspect without creating a run directory."""
    binary = _resolve(executable, backend)
    try:
        return SolvePlan(**_call(binary, "inspect", Path(problem)))
    except (ValueError, TypeError) as exc:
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
    ) -> None:
        self._binary = _resolve(executable, backend)
        self._problem = Path(problem).absolute()
        self._workspace = Path(workspace).absolute()
        self._binary_sha = _sha(self._binary)
        self._plan = inspect(self._problem, backend=backend, executable=self._binary)
        self._input_sha = _sha(self._problem)

    @property
    def plan(self) -> SolvePlan:
        return self._plan

    @property
    def binary_sha256(self) -> str:
        return self._binary_sha

    def _execute(self, action: str, *args: str) -> VerificationReport:
        if (
            _sha(self._binary) != self._binary_sha
            or _sha(self._problem) != self._input_sha
        ):
            raise EngineError("binary or problem changed after inspection")
        data = _call(self._binary, action, self._problem, str(self._workspace), *args)
        try:
            if not isinstance(data.get("field"), list):
                raise TypeError("expected flat field")
            data["field"] = tuple(data["field"])
            result = VerificationReport(**data)
            if any(
                getattr(result, key) != value for key, value in vars(self.plan).items()
            ):
                raise ValueError("receipt differs from plan")
            return result
        except (TypeError, ValueError, OverflowError) as exc:
            raise EngineError("invalid or incompatible engine receipt") from exc

    @staticmethod
    def _budget(value: int) -> str:
        if type(value) is not int or not 0 <= value <= 1_000_000:
            raise ValueError("iterations must be an integer from 0 to 1000000")
        return str(value)

    def solve(self, iterations: int) -> VerificationReport:
        return self._execute("solve", self._budget(iterations))

    def resume(self, additional_iterations: int) -> VerificationReport:
        return self._execute("resume", self._budget(additional_iterations))

    def verify(self) -> VerificationReport:
        return self._execute("verify")
