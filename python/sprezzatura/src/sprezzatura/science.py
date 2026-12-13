"""Scientific workflows over the installed Core and CLI, without a command parser.

Imports stay local so the standalone prepared profile needs only the standard library.
The CLI owns request resolution, admission, stage identity and file formats.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack

if TYPE_CHECKING:
    from winding_field.io import Volume

PathLike = str | Path
Receipt = dict[str, Any]
Stop = Callable[[], bool] | None
Stage = Literal[
    "prepare",
    "fibres",
    "field",
    "mesh",
    "flatten",
    "assemble",
    "render",
    "surfaces",
    "tifxyz",
    "original",
]


class RunOptions(TypedDict, total=False):
    """Sparse typed options. Omitted values use the installed CLI defaults."""

    local: PathLike
    cache: PathLike
    cache_gib: float
    reserve_gib: float
    offline: bool
    ct_mode: Literal["auto", "download", "stream"]
    voxel_um: float
    level: int
    roi: tuple[int, int, int, int, int, int]
    stride: int
    prediction: Literal["classical", "sd2", "qual-v2", "winding-surface"]
    model_path: PathLike
    fibres: PathLike
    fibres_geometry: PathLike
    surface_model: Literal["winding-surface", "lasagna"]
    winding_tiles: PathLike
    winding_model_path: PathLike
    lasagna_input: PathLike
    lasagna_geometry: PathLike
    lasagna_model_path: PathLike
    lasagna_python: PathLike
    afv_clip_backend: Literal["auto", "native", "numpy", "reference"]
    reuse_from: PathLike
    reuse_from_sha256: str
    bounded_preparation: bool
    bounded_gib: float
    import_workers: int
    seed_stride: int
    device: str
    threads: int
    field_chunk: int
    field_halo: int
    field_spacing_um: float
    field_kernel: Literal["native", "eager", "fused"]
    field_dtype: Literal["float32", "float64"]
    preconditioner: Literal["jacobi", "amg"]
    field_advice: bool
    prepared_cache_bytes: int
    field_pair_scope: Literal["block", "global"]
    field_coarse_factor: int
    field_colours: Literal[0, 8]
    field_local_workers: int
    field_local_devices: str
    sweeps: int
    maxiter: int
    rtol: float
    fibre_weight: float
    levels: list[float]
    surface_output: Literal["native", "atlas", "tifxyz"]
    flattening_method: Literal["slim", "default", "original"]
    flattening_scope: Literal["sheet", "charts"]
    flattening_config: PathLike
    tifxyz_config: PathLike
    ct_texture: bool


def _encode(value: Mapping[str, Any]) -> str:
    def convert(obj: object) -> str:
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"unsupported request value {type(obj).__name__}")

    return json.dumps(dict(value), allow_nan=False, default=convert)


class Reconstruction:
    """A resolved CT request. Each invocation receives a separate JSON copy."""

    def __init__(
        self, source: PathLike, output: PathLike, **options: Unpack[RunOptions]
    ):
        self._request = self._resolve(dict(options, source=source, output=output))

    @staticmethod
    def _resolve(values: Mapping[str, Any]) -> str:
        try:
            from winding_field.run_config import resolve_run
        except ImportError as exc:
            from . import EngineError

            raise EngineError(
                "install the matching scientific Core and CLI wheels"
            ) from exc
        return _encode(resolve_run(json.loads(_encode(values))))

    @classmethod
    def from_options(cls, values: Mapping[str, Any]) -> Reconstruction:
        """Resolve any supported run options, including a catalog scroll and scan."""
        obj = cls.__new__(cls)
        obj._request = cls._resolve(values)
        return obj

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Reconstruction:
        """Open an already resolved run config without reapplying current defaults."""
        from winding_field.config import validate_config

        obj = cls.__new__(cls)
        obj._request = _encode(config)
        values = obj.config
        for key in ("source", "output"):
            if not isinstance(values.get(key), str) or not values[key]:
                raise ValueError(f"missing {key} in run config")
        validate_config(values)
        return obj

    @classmethod
    def load(cls, workspace: PathLike) -> Reconstruction:
        """Read an existing request. The workflow verifies its artifacts on resume."""
        from winding_field.cli_settings import read_settings

        root = Path(workspace).expanduser().resolve()
        state = read_settings(root / "RUN.json")
        if state.get("schema") != "winding-field-run-v1":
            raise ValueError("expected a CT workflow RUN.json")
        job = cls.from_config(state["config"])
        if job.workspace != root:
            raise ValueError("saved request names a different workspace")
        return job

    @property
    def config(self) -> Receipt:
        return json.loads(self._request)

    @property
    def workspace(self) -> Path:
        return Path(self.config["output"])

    @contextmanager
    def open_volume(self) -> Iterator[Volume]:
        """Open a scoped CT reader in the exact frame selected for this request."""
        from winding_field.workflow import open_volume

        volume = open_volume(self.config)
        try:
            yield volume
        finally:
            volume.close()

    def plan(self) -> Receipt:
        from winding_field.workflow import plan

        return plan(self.config)

    def run(
        self,
        until: Stage | None = None,
        *,
        resume: bool = False,
        extra_surface_seconds: float = 0,
        field_sweeps: int | None = None,
        offline: bool = False,
        device: str | None = None,
        execution: Mapping[str, Any] | None = None,
    ) -> Receipt:
        """Use the ordinary CT workflow. Local solver success is not global convergence."""
        from winding_field.workflow import run

        if type(resume) is not bool:
            raise TypeError("resume must be boolean")
        return run(
            self.config,
            resume=resume,
            until=until,
            extra_surface_seconds=extra_surface_seconds,
            field_sweeps=field_sweeps,
            offline=offline,
            device=device,
            execution=None if execution is None else dict(execution),
        )

    def prepare(self, *, resume: bool = False) -> Receipt:
        """Commit both observation maps and fibres. A stage boundary reports PAUSED."""
        return self.run("fibres", resume=resume)


@dataclass(frozen=True)
class GlobalField:
    """One globally verified generation, separate from the observation workspace.

    The automatic solver uses global arclength pairs, a fixed gauge and Jacobi.
    Arithmetic follows the prepared field_dtype when supplied and defaults to
    FP64. Its policy is distinct from the ordinary CT workflow sweep schedule.
    """

    workspace: PathLike

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "workspace", Path(self.workspace).expanduser().absolute()
        )

    def solve(
        self,
        observations: Reconstruction | PathLike,
        *,
        max_sweeps: int,
        kernel: Literal["native", "eager", "fused"],
        global_rtol: float = 1e-6,
        device: str | None = None,
        stop: Stop = None,
    ) -> Receipt:
        """Fork committed observations. No existing field or output may be replaced."""
        from winding_field.field_convergence import converge

        if kernel not in ("native", "eager", "fused"):
            raise ValueError("expected native, eager or fused kernel")
        if stop is not None and not callable(stop):
            raise TypeError("stop must be callable")
        source: PathLike
        if isinstance(observations, Reconstruction):
            source = observations.workspace
            if Reconstruction.load(source).config != observations.config:
                raise ValueError(
                    "observation request differs from the prepared workspace"
                )
        else:
            source = observations
        config: dict[str, str] = {"field_kernel": kernel}
        if device is not None:
            if not isinstance(device, str) or not device or device == "auto":
                raise ValueError(
                    "supply an explicit device or inherit it from preparation"
                )
            config["device"] = device
        return converge(
            source,
            self.workspace,
            max_sweeps=max_sweeps,
            global_rtol=global_rtol,
            config=config,
            stop=stop,
        )

    def resume(self, *, stop: Stop = None) -> Receipt:
        """Resume the current checkpoint without changing its convergence policy."""
        from winding_field.field_convergence import converge

        if stop is not None and not callable(stop):
            raise TypeError("stop must be callable")
        return converge(self.workspace, resume=True, stop=stop)

    def extend_budget(
        self, output: PathLike, *, max_sweeps: int, stop: Stop = None
    ) -> Receipt:
        """Continue an exhausted generation in a new directory, preserving its parent."""
        from winding_field.field_convergence import converge

        if stop is not None and not callable(stop):
            raise TypeError("stop must be callable")
        return converge(self.workspace, output, max_sweeps=max_sweeps, stop=stop)

    def verify(self) -> Receipt:
        """Check the committed residual receipt and all bound artifacts, read-only."""
        from winding_field.field_convergence import verify_convergence

        return verify_convergence(self.workspace)
