"""Stateful handles over the in-process C++ workflow SDK.

The scientific contract is the native recipe. Paths in it are relative to
the recipe file. The C++ library performs all validation and computation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

PathLike = str | Path
Receipt = dict[str, Any]
Stage = Literal["prepare", "field", "mesh", "flatten", "render"]


class RunOptions(TypedDict):
    source: PathLike
    output: PathLike


def _receipt(result) -> Receipt:
    from . import EngineError

    # Never present an interrupted or failed audit as a successful publication.
    if result.code not in (0, 3) or not isinstance(result.data, dict):
        raise EngineError(result.error or f"Unexpected engine outcome ({result.code})")
    return result.data


def _directory(path: PathLike) -> Path:
    base = Path(path).expanduser().absolute()
    if base.is_symlink():
        raise ValueError("Use a workspace without symbolic links")
    return base


def _confirm(config: Path, workspace: Path) -> Receipt:
    from . import commands

    state = json.loads((workspace / "RUN.json").read_bytes())
    if state.get("schema") != "sprezzatura-workspace-v1" or state.get("base") != str(
        config.parent
    ):
        raise ValueError("Workspace belongs to a different recipe")
    # Python object equality conflates JSON booleans and numbers.
    plan = _receipt(commands.plan(config=config))
    if state.get("recipe_sha256") != plan["recipe_sha256"]:
        raise ValueError("Workspace belongs to a different recipe")
    return plan


def _check_cursor(workspace: Path, iterations: int | None, until: str | None) -> None:
    from . import commands

    if (
        until == "prepare"
        or not (workspace / "state").exists()
        or (workspace / "field").exists()
    ):
        return
    # Ask the native reader before resume opens the log or clears staging.
    cursor = _receipt(commands.verify(output=workspace))["session_cursor"]
    target = cursor["default_iterations"] if iterations is None else iterations
    if target < cursor["iterations"]:
        raise ValueError("Cannot rewind a committed session")


class Reconstruction:
    """A native recipe filename and its output directory."""

    def __init__(self, source: PathLike, output: PathLike):
        self._source: Path | None = Path(source).expanduser().resolve(strict=True)
        self._workspace = _directory(output)

    @classmethod
    def from_options(cls, values: RunOptions) -> Reconstruction:
        if set(values) != {"source", "output"}:
            raise ValueError(
                "Specify source and output. Put solver settings in the recipe."
            )
        return cls(**values)

    @classmethod
    def load(cls, workspace: PathLike) -> Reconstruction:
        """Reopen a committed native workspace without recreating a lost recipe."""
        obj = cls.__new__(cls)
        obj._workspace = _directory(workspace)
        obj._source = None
        obj.verify()
        return obj

    @property
    def config(self) -> Receipt:
        if self._source is not None:
            return json.loads(self._source.read_bytes())
        return json.loads((self.workspace / "RUN.json").read_bytes())["recipe"]

    @property
    def workspace(self) -> Path:
        return self._workspace

    def plan(self) -> Receipt:
        from . import commands

        if self._source is None:
            raise ValueError("Planning requires the original recipe file")
        return _receipt(commands.plan(config=self._source))

    def run(
        self,
        *,
        resume: bool = False,
        until: Stage | None = None,
        iterations: int | None = None,
    ) -> Receipt:
        from . import commands

        if resume:
            if self._source is not None:
                _confirm(self._source, self.workspace)
            _check_cursor(self.workspace, iterations, until)
            return _receipt(
                commands.resume(
                    output=self.workspace, until=until, iterations=iterations
                )
            )
        if self._source is None:
            raise ValueError("Use resume=True for a loaded workspace")
        return _receipt(
            commands.run(
                config=self._source,
                output=self.workspace,
                until=until,
                iterations=iterations,
            )
        )

    def prepare(self, *, resume: bool = False) -> Receipt:
        return self.run(resume=resume, until="prepare")

    def verify(self, *, chunk: int | None = None) -> Receipt:
        from . import commands

        if self._source is not None:
            _confirm(self._source, self.workspace)
        return _receipt(commands.verify(output=self.workspace, chunk=chunk))


@dataclass(frozen=True)
class GlobalField:
    """Run and independently verify global Schwarz sweeps on prepared data."""

    workspace: PathLike

    def solve(
        self,
        observations: PathLike,
        *,
        max_sweeps: int | None = None,
        keep_sweeps: int | None = None,
    ) -> Receipt:
        from . import commands

        return _receipt(
            commands.scroll_solve(
                config=Path(observations).resolve(strict=True),
                output=_directory(self.workspace),
                sweeps=max_sweeps,
                keep_sweeps=keep_sweeps,
            )
        )

    def _original(self) -> Path:
        path = _directory(self.workspace) / "receipt.json"
        saved = json.loads(path.read_bytes())
        if saved.get("schema") != "sprezzatura-sweep-run-v1":
            raise ValueError("Expected a native global sweep workspace")
        return Path(saved["config"]).resolve(strict=True)

    def resume(
        self, *, max_sweeps: int | None = None, keep_sweeps: int | None = None
    ) -> Receipt:
        return self.solve(
            self._original(), max_sweeps=max_sweeps, keep_sweeps=keep_sweeps
        )

    def verify(self) -> Receipt:
        from . import commands

        return _receipt(
            commands.scroll_verify(
                config=self._original(), output=_directory(self.workspace)
            )
        )
