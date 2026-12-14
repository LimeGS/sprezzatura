"""Opt-in, single-writer block solves with durable progress and immutable prefetch."""

import contextlib
import hashlib
import importlib
import io
import itertools
import json
import math
import os
import re
import sys
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
import torch
from numpy.typing import ArrayLike

from constraint_templates import StencilConstraints
from field_accuracy import declared_float64, decoded_energy_change_upper
from field_block_batches import _BatchExecution
from field_block_coarse import (
    CoarseSpace,
    _current_residual,
    local_stencil_energy_rows,
)
from field_block_coarse import block_residual as block_residual
from field_block_layout import plan_layout
from field_block_level import reduce_level, solve_level
from field_block_local import _LocalSolver
from field_block_prepare import _ObservationStream, fixed_crop
from field_block_progress import pending_progress, record_update, restore_cursor
from field_block_verification import _check_provider, _verification_stencil, _verify_checkpoint
from field_block_workspace import _WorkspaceCache
from field_constraints import QuadraticConstraints
from field_prefetch import ObservationPrefetch
from field_runtime import ResourceUnavailable, check_resources
from field_solver import solve_field
from field_store import BlockStore, CheckpointSnapshot, NativeBlockStore, _sync_directory, atomic_json, json_bytes

# Keep the CLI source manifest and native checkpoint identity on the same implementation.
BLOCK_PHASE_MODULES = (
    "field_block_batches",
    "field_block_coarse",
    "field_block_layout",
    "field_block_level",
    "field_block_local",
    "field_block_prepare",
    "field_block_progress",
    "field_block_verification",
    "field_block_workspace",
)

_EXACT_VERIFY_NODES = 4096
_EXACT_VERIFY_SLOTS = 8192


@dataclass(frozen=True)
class SweepCommitted:
    """Initial state (sweep zero) or a fully published sweep under the writer lease.

    The checkpoint hash identifies the exact generation, including its budget.
    The scientific hash omits the budget so policy journals can follow extensions.
    """

    sweep: int
    scientific_sha256: str
    snapshot: CheckpointSnapshot


class AdvisoryIntegrityError(RuntimeError):
    """An observer's verified scientific reader found real corruption."""


def _new_advice(sweep, block, scientific_sha):
    return dict(
        schema="field-observer-v1",
        scientific_sha256=scientific_sha,
        measurement_scope="pre_encoding_owned_observed",
        sweep=sweep,
        next_block=block,
        observed_max_update=None,
        observed_sum_sq=0.0,
        observed_count=0,
        complete=block == 0,
        candidates=[],
        work_s=0.0,
        control_s=0.0,
        timing_complete=block == 0,
    )


def _restore_advice(saved, sweep, block, scientific_sha):
    if saved is None:
        return _new_advice(sweep, block, scientific_sha)
    saved = deepcopy(saved)
    if (
        saved.get("schema") != "field-observer-v1"
        or saved.get("scientific_sha256") != scientific_sha
        or saved.get("sweep") != sweep
        or saved.get("next_block") != block
        or type(saved.get("observed_count")) is not int
        or saved["observed_count"] < 0
        or type(saved.get("complete")) is not bool
        or not isinstance(saved.get("candidates"), list)
        or len(saved["candidates"]) > 32
    ):
        raise ValueError("incompatible advisory accumulator")
    for key in ("observed_sum_sq", "work_s", "control_s"):
        if type(saved.get(key)) not in (int, float) or not math.isfinite(saved[key]) or saved[key] < 0:
            raise ValueError("invalid advisory accumulator")
    maximum = saved.get("observed_max_update")
    if maximum is not None and (type(maximum) not in (int, float) or not math.isfinite(maximum) or maximum < 0):
        raise ValueError("invalid advisory maximum")
    saved["timing_complete"] = False  # The unrecorded last-commit tail cannot be invented after a restart.
    return saved


def default_coarse_workers() -> int:
    """Threads for the coarse residual pass: three quarters of the CPUs, at most 8.

    A worker holds one block's crop arrays; past a few the calling thread's in-order reads
    and constraint rows set the pace.
    """
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(8, math.ceil(count * 0.75)))


def _integer(value, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError("integer run setting outside bounds")
    return int(value)


def _vector(value, name, positive=False):
    if np.iscomplexobj(value):
        raise ValueError(name + " must be real XYZ")
    result = declared_float64(value, name)
    if result.shape != (3,) or not np.isfinite(result).all() or (positive and (result <= 0).any()):
        raise ValueError("invalid " + name)
    # Keep the durable identity and the numerical grid identical across callbacks.
    return result.copy()


def _numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save_coarse_generation(root, correction):
    """Publish a complete, durable NPY before any checkpoint can reference it."""
    temporary = root / f".coarse-correction.{uuid.uuid4().hex}.pending"
    try:
        with temporary.open("xb") as stream:
            np.save(stream, correction, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        digest = _file_sha(temporary)
        path = root / f"COARSE_CORRECTION.{digest}.npy"
        if path.exists():
            if path.is_symlink() or _file_sha(path) != digest:
                raise ValueError("coarse correction generation differs from its hash")
        else:
            os.link(temporary, path)
        _sync_directory(root)
        return path
    finally:
        temporary.unlink(missing_ok=True)


def _prune_coarse_generations(root, state):
    """Called with the writer lease, after all previous manifest flushes are durable."""
    retained = (state or {}).get("correction_file") if isinstance(state, dict) else None
    for path in root.glob("COARSE_CORRECTION.*.npy"):
        if path.name != retained and re.fullmatch(r"COARSE_CORRECTION\.[0-9a-f]{64}\.npy", path.name):
            path.unlink()
    for path in root.glob(".coarse-correction.*.pending"):
        if re.fullmatch(r"\.coarse-correction\.[0-9a-f]{32}\.pending", path.name):
            path.unlink()
    if retained:
        (root / "COARSE_CORRECTION.npy").unlink(missing_ok=True)


def _observations(value, shape):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("observation loader must return target, weights, observed, receipts")
    for array, expected, scalar in zip(value[:3], ((*shape, 3), shape, shape), ("float32", "float32", "bool")):
        if isinstance(array, torch.Tensor):
            valid = tuple(array.shape) == tuple(expected) and array.dtype == getattr(torch, scalar)
            finite = bool(torch.isfinite(array).all())
        elif isinstance(array, np.ndarray):
            valid = array.shape == tuple(expected) and array.dtype == np.dtype(scalar)
            finite = bool(np.isfinite(array).all())
        else:
            valid = finite = False
        if not valid or not finite:
            raise ValueError("observation shape/dtype/finite values differ")
    if not bool((value[1] > 0).all()):
        raise ValueError("observation weights must be strictly positive")
    receipts = value[3]
    if not isinstance(receipts, dict) or any(
        not isinstance(k, str) or not k or not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
        for k, v in receipts.items()
    ):
        raise ValueError("observation receipts must contain named SHA256 digests")
    return value


def _record_sources(seen, receipts):
    for name, digest in receipts.items():
        if name in seen and seen[name] != digest:
            raise ValueError("observation source changed: " + name)
        seen[name] = digest


def _order_array(order):
    raw = np.asarray(order, dtype=object)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("order must be Nx3 integer chunk keys")
    try:
        return np.array([_integer(n) for n in raw.flat], np.int64).reshape(raw.shape)
    except OverflowError as error:
        raise ValueError("order keys exceed integer indexing capacity") from error


def _block_order(order, shape, chunk, partial=False):
    ordered = _order_array(order)
    grid_shape = (np.asarray(shape) + chunk - 1) // chunk
    if (
        (len(ordered) != math.prod(map(int, grid_shape)) if not partial else not len(ordered))
        or (ordered >= grid_shape).any()
        or len(np.unique(ordered, axis=0)) != len(ordered)
    ):
        raise ValueError(
            "partial order must list distinct in-grid chunks"
            if partial
            else "order must contain each owned chunk exactly once"
        )
    return ordered


def _native_device(device: str) -> str:
    if (
        not isinstance(device, str)
        or not re.fullmatch(r"cpu|cuda(?::(?:0|[1-9][0-9]*))?", device)
        or (device.startswith("cuda:") and int(device[5:]) > 2**31 - 1)
    ):
        raise ValueError("native solver device must be cpu, cuda or cuda:<index>")
    return "cuda:0" if device == "cuda" else device


def _implementation_digest(adapters: tuple[str, ...]) -> str:
    """Bind every executed phase to the session, even after splitting the coordinator."""
    digest = hashlib.sha256()
    for name in BLOCK_PHASE_MODULES:
        path = importlib.import_module(name).__file__
        if path is None:
            raise RuntimeError(f"missing source for block solver phase {name}")
        digest.update(bytes.fromhex(_file_sha(Path(path))))
    for source in adapters:
        digest.update(bytes.fromhex(_file_sha(Path(source))))
    return digest.hexdigest()


def _native_dispatch(
    device: str, local_devices: Sequence[str] | None, *, probe: bool, dtype: Literal["float32", "float64"] = "float64"
) -> tuple[dict[str, str], Callable[..., Any]]:
    primary = _native_device(device)
    if local_devices is not None and (isinstance(local_devices, str) or not local_devices):
        raise ValueError("local_devices must name at least one device")
    devices = tuple(dict.fromkeys(_native_device(d) for d in local_devices)) if local_devices else (primary,)
    family = devices[0].split(":")[0]
    if any(d.split(":")[0] != family for d in devices):
        raise ValueError("native local solves require all CPU or all CUDA devices")
    try:
        import sprezzatura._engine as _engine
        from sprezzatura.field import __file__ as adapter
        from sprezzatura.field import library_digest
        from sprezzatura.field import solve_field as solve_native

        import constraint_templates
        import field_store
    except ImportError as error:
        raise RuntimeError("kernel='native' requires the Sprezzatura SDK with field solver support") from error
    # One implementation even when several CUDA ordinals run the local solves.
    digests = {library_digest(d, probe=probe, dtype=dtype) for d in devices}
    if len(digests) != 1:
        raise ValueError("native solver library differs across local devices")
    digest = digests.pop()
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid native solver library SHA-256")
    identity = dict(
        backend="native", kernel=f"native-{family}-v1", library_sha256=digest, adapter_sha256=_file_sha(Path(adapter))
    )
    identity.update(_engine.identity(probe=probe))
    if family == "cpu" and identity["engine_sha256"] != digest:
        raise ValueError("native checkpoint identity requires matching CPU field and host libraries")
    # Bind callback orchestration and container serialization as well as the
    # arithmetic. An interrupted sweep cannot continue on different adapters.
    identity["core_sha256"] = _implementation_digest((__file__, field_store.__file__, constraint_templates.__file__))
    return identity, solve_native


def native_solver_identity(
    device: str,
    local_devices: Sequence[str] | None = None,
    *,
    probe: bool = True,
    dtype: Literal["float32", "float64"] = "float64",
) -> dict[str, str]:
    """Return the native workers' shared identity. Use probe=False to hash files before device admission."""
    if dtype not in ("float32", "float64"):
        raise ValueError("unknown native precision")
    return _native_dispatch(device, local_devices, probe=probe, dtype=dtype)[0]


def solve_blocks(
    root: str | Path,
    shape: Sequence[int],
    chunk: int,
    identity: dict[str, Any],
    load_observations: Callable[..., Any],
    *,
    origin_xyz: ArrayLike,
    spacing_xyz: ArrayLike,
    order: Sequence[Sequence[int]],
    partial_order: bool = False,
    constraints: StencilConstraints | Callable[..., QuadraticConstraints | None] | None = None,
    fixed: Callable[..., ArrayLike] | None = None,
    halo: int = 1,
    sweeps: int = 1,
    rtol: float = 1e-5,
    maxiter: int = 4000,
    dtype: Literal["float32", "float64"] = "float64",
    preconditioner: Literal["jacobi", "amg"] = "jacobi",
    nonconvergence_policy: Literal["fail", "continue"] = "fail",
    device: str = "cpu",
    kernel: Literal["eager", "fused", "native"] = "eager",
    cache_bytes: int = 0,
    prepared_cache_bytes: int = 0,
    status_policy: Literal["all", "checkpoints"] = "all",
    read_workers: int = 1,
    max_bytes: int | None = None,
    reserve_bytes: int = 0,
    resume: bool = False,
    stop: Callable[[], bool] | None = None,
    admit: Callable[[], Any] | None = None,
    prefetch: ObservationPrefetch | None = None,
    observer: Any = None,
    coarse_factor: int | None = None,
    coarse_direct_limit: int = 20_000,
    coarse_workers: int | None = None,
    coarse_floor: float = 1e-3,
    coarse_step: bool = True,
    coarse_divergence_sweeps: int = 2,
    local_step: bool | Literal["auto"] = "auto",
    checkpoint: Literal["block", "sweep"] = "block",
    memory_report: dict[str, Any] | None = None,
    colours: int = 0,
    local_workers: int = 1,
    local_devices: Sequence[str] | None = None,
    verify_final_residual: bool = False,
    on_sweep: Callable[[SweepCommitted], bool] | None = None,
) -> dict[str, Any]:
    """Solve each explicit owned core, persisting its exact next-block cursor.

    The caller's nonempty JSON identity must pin source/provider/code identity,
    coordinate frame, calibration and boundary policy. Geometry, traversal,
    stencil digest and numerical settings are additionally bound automatically.
    Readers are immutable; constraint targets/fixed/exterior values are never prefetched.
    Only immutable gradient observations may be prepared on a secondary device.

    Internal solve faces read the current shared field; global faces are natural
    except caller-supplied exact fixed values. The first node is pinned to zero
    only when neither prescribed values nor the original weighted rows fix the
    offset. An all-NaN provider supplies no pins. A constraint callback can
    declare its boolean ``anchors_constant`` for the original problem. Without
    a declaration, or to check a positive declaration in float32, a whole-domain
    geometry query determines the gauge if there are no prescribed pins. ``order`` lists every chunk once;
    with ``partial_order`` it lists only the owned chunks, the others are never
    solved or stored, and the required ``fixed`` provider must supply the values
    their nodes take inside an owned block's halo (unset nodes there read as 0).
    Stop/admission are checked at block boundaries and immediately before solve
    and commit. A long solver call is not a hard real-time interruption point.

    Optional on_sweep runs synchronously on the initial committed state and
    each durable sweep including the last. Return True to stop before more work.
    Resuming a boundary replays its event, so deduplicate by generation in the
    policy journal. A partial sweep resumes without an extra decision. A callback
    exception propagates with its committed checkpoint available for recovery.

    Local convergence applies before core quantization, not to the decoded core
    or assembled field. Budget exhaustion is explicitly not global convergence.
    New chunks preserve prescribed binary64 anchor values exactly. When centered
    float32 deltas lose an anchor, the codec changes offset or stores unshifted float64.
    For arbitrary dense anchors, budget these chunks with ``plan_memory(wide_anchor_chunks=None)``.
    Set ``verify_final_residual=True`` for a separate read-only pass at budget
    exhaustion. This measures free-node residuals and exact anchor error on the
    decoded field. Partial orders check only owned equations and require a halo
    with finite fixed values at unowned samples and remote stencil endpoints.
    Their ``final_residual.converged`` never implies ``global_converged``.
    A custom constraint provider may expose a complete ``verification_stencil``
    (an immutable StencilConstraints), or be its bound ``restrict`` method.
    Each restriction must match this pinned objective, including shifted targets.
    The relative tolerance is ``rtol``. For a zero reference norm the
    residual must be zero. Small problems use exact binary-input arithmetic. Larger
    runs enclose the rounding error for grid and original stencil rows, retaining
    O(original stencil slots) geometry and flux arrays in addition to one crop.
    A precision-limited result keeps global convergence unconfirmed. This numerical
    check does not establish physical accuracy.
    Cache/workers/storage budgets may change on resume; the numerical problem may
    not. The caller budgets observations, solver workspace and optional prefetch
    in ``admit``. This function closes a supplied prefetch client on exit.
    Large fibre archives can supply ``constraints(lo, hi, read_nodes)`` selecting
    complete groups per block. Pin that provider/geometry in ``identity``; it must
    return local QuadraticConstraints and read current exterior values each time.

    Optional prepared_cache_bytes bounds retained CPU/device workspaces, not peak
    memory or allocator reservation. Stable first-fit admission avoids thrashing.
    Callables opt in with prepared_key(lo, hi) returning an immutable string token
    for the static observations/row structure; return None to bypass. Change the
    token when those inputs change. A retained token still checks structural and
    observation equality; targets and fixed values are refreshed every visit.
    Cache state is released on exit, never checkpointed, and may change on resume.
    Nonadmission decisions cost 4096 bytes each from the same budget when room
    remains. Remembered keys solve cold without new snapshots; forgetting a
    decision affects performance only, since no numerical operator is retained.
    ``status_policy='checkpoints'`` publishes the first RUNNING, every committed
    checkpoint and every terminal status, suppressing later observation/solve
    notices. This advisory policy may change on resume. Jacobi (default) and the
    algebraic multigrid ``'amg'`` support the partial fixed-face
    masks used by block solves. Jacobi is an implicit invariant of the v1 run identity;
    ``'amg'`` is recorded in the identity, so a run cannot switch policy on resume.
    The AMG hierarchy is built per block and retained with the prepared workspace.
    Spectral preconditioning is rejected before opening the store.

    ``kernel="native"`` runs the block scheduler, transfers, field solves,
    energy checks, persistence and verification through the C++20 engine.
    The optional host cache reuses validated FP64 observation buffers only.
    Use FP32 or FP64 Jacobi on either device, CPU FP64 AMG,
    and the matching host library. The checkpoint binds both libraries,
    all native adapters and the kernel version. A missing library fails before opening
    the store. If ``admit`` controls a device lease the library is first loaded
    after admission. Native solves never fall back to PyTorch.

    ``coarse_factor`` (an integer >= 2) turns the sweeps into two-level multiplicative Schwarz:
    each sweep starts with a pass that gathers the global residual, restricts it with the
    trilinear prolongation from every ``coarse_factor``-th node, solves the Galerkin coarse
    system in memory and adds the prolonged correction to every owned core (see
    :mod:`field_block_coarse`). The coarse operator is assembled once, during the first pass,
    and saved next to the checkpoint. The factor is part of the run identity; a stop inside the
    coarse phase resumes there. Not available with ``partial_order``. Up to
    ``coarse_direct_limit`` unknowns the coarse system is factorized (a sparse LU, paid by every
    process and growing steeply with the size); above it, it is solved by AMG-preconditioned CG
    to 1e-8, whose iterations and convergence each sweep records. The residual pass reads
    observations, fixed values and constraint rows in block order on the calling thread and
    computes each block's residual and restriction on ``coarse_workers`` threads (default
    three quarters of the CPUs, at most 8); parts are added in block order, so the coarse
    right-hand side has the same bytes for any worker count. An execution choice, not part of
    the identity. The relative residual uses the fine-grid residual norm at zero free values
    and exact prescribed values as its fixed denominator. The first residual pass computes
    this norm on owned nodes and saves it for later sweeps and resumes.

    Three safeguards keep the coarse correction from feeding a divergence (PHerc0175A, 34.56 um,
    November 2026: the relative residual fell to 6.8 by sweep 5, then rose 1.35x and 1.49x per
    sweep while the correction grew at unsupported nodes on the ROI edge). ``coarse_floor``
    leaves coarse nodes whose diagonal is below that fraction of the median out of the coarse
    system (see :meth:`field_block_coarse.CoarseSpace.solver`). ``coarse_step`` scales the
    correction by the energy-optimal step ``alpha = (P^T r)^T e / e^T M e`` clipped to [0, 1]
    with the assembled operator ``M``; with an exact Galerkin operator and solve it is 1, so it
    only acts when the coarse system is inconsistent with the block solves. Both are part of
    the identity. ``coarse_divergence_sweeps`` (an execution choice; 0 disables it) stops with an
    error when the relative residual has risen that many sweeps in a row to above 100 x ``rtol``;
    rises closer to ``rtol`` are the roundoff floor of the local solves. Exterior constraint
    terms of fixed nodes leave the coarse operator, so it is the Galerkin product of the free
    problem with a ``fixed`` provider too.

    For ``halo > 1``, ``local_step`` scales each proposed core
    update that would raise the energy by its energy-optimal length (updates that lower it are
    committed whole). A crop is solved with its halo free but
    only its core is committed, and that truncated update is not an energy step: with stiff pairs
    across the core face it can raise the energy, which near-free unsupported regions amplify
    sweep after sweep. Two crop residuals per block give the length; a halo of 1 skips it. The
    shortening also slows sweeps that converge without it, so the
    default ``"auto"`` (two-level runs only; off without ``coarse_factor``) turns it on from the
    first sweep whose coarse relative residual exceeds the previous sweep's and keeps it on;
    ``True`` checks storage rounding from the first sweep at every halo width. At halo 0
    or 1 it skips the preliminary line search. Each guarded sweep records ``local_step_active``,
    ``min_local_step`` and ``damped_local_steps``.

    ``nonconvergence_policy='fail'`` (default) stops at the first local solve that
    does not reach ``rtol``. ``'continue'`` commits a local solve that only exhausted
    ``maxiter`` and keeps the sweep budget; numerical breakdowns always fail. The
    cumulative ``nonconverged_solves`` count is checkpointed with progress and every
    status reports it with ``local_solves_converged``. The policy is an execution
    choice, not part of the checkpoint identity, and may change on resume.

    ``checkpoint='sweep'`` keeps committed cores in memory and publishes them once per
    sweep, in the background while the next sweep runs, and before every
    ``CHECKPOINTED_STOP`` or ``SWEEP_BUDGET_REACHED`` status. A crash then resumes from the
    last published sweep instead of the last block. Memory must hold the whole field
    (see :mod:`field_memory`); ``cache_bytes`` should cover it too, or published chunks
    are read back from disk. Not available with an observer. ``memory_report`` is shown
    verbatim as ``STATUS.json["memory"]``. Neither is part of the run identity.

    ``colours=8`` (opt-in; 0 keeps the caller's sequential order) solves the blocks in eight
    colour batches by the parity of their chunk key along each axis (2 x 2 x 2), keeping the
    caller's order inside a batch. Blocks of one colour never read each other's cores through a
    crop (``halo`` must not exceed ``chunk``), so every block of a batch reads the field as it
    was before the batch, pairs and coarse correction included, and the batch commits in block
    order afterwards. When the committed-core energy guard is active, a colour whose
    cores share a fibre row or consensus group instead solves sequentially against each
    committed core. An opaque constraint provider is conservatively treated as coupled.
    The active local guard previews the saved core including storage quantization. A
    binary64 outward-rounded bound on the change in the unhalved quadratic must
    be nonpositive. If necessary it tries the lossless proposal, then retains the
    feasible starting values exactly. Each local commit records the decision and
    its bound. Original stencil slots and complete groups are checked for built-in
    stencils. A callback supplies the conditional rows checked on its crop. The
    baseline enforces prescribed anchors and includes the pending coarse correction:
    acceptance of the global coarse step is separate, and its partial on-disk
    materialization need not be monotone between checkpoints.
    Between colours the sweep stays multiplicative. The colouring changes the
    iteration and is part of the run identity; it may need more sweeps than the sequential
    order. It requires ``checkpoint='sweep'`` (a crash resumes from the last published sweep,
    a stop takes effect between batches) and holds one owned core per block of the open batch.
    ``local_workers`` runs that many local solves of a batch at once on threads, each with its
    own CUDA stream, while the main thread prepares the next blocks; ``local_devices`` (for
    example ``["cuda:0", "cuda:1"]``) assigns workers to devices round robin. Neither is part
    of the run identity: the field does not depend on them beyond the device's own rounding.
    Under the energy guard a colour whose cores can share a constraint row is solved in block
    order, every block reading the commits of the ones before it. Blocks that read nothing
    from the cores still being solved run on the workers at once; the field is unchanged.
    """
    if observer is not None and not all(
        callable(getattr(observer, name, None)) for name in ("restore", "prepare", "complete")
    ):
        raise ValueError("observer requires restore/prepare/complete")
    observer_requested = observer is not None
    observer_errors: list[str] = []
    advice_state = None
    kernel_counts: dict[str, int] = {}
    workspaces = _WorkspaceCache()
    prepared_stats = workspaces.stats
    release_prepared = workspaces.clear
    try:
        if preconditioner not in ("jacobi", "amg"):
            raise ValueError(
                "block solves require preconditioner='jacobi' or 'amg'; spectral partial block masks are unsupported"
            )
        if nonconvergence_policy not in ("fail", "continue"):
            raise ValueError("nonconvergence_policy must be fail or continue")
        if kernel not in ("eager", "fused", "native"):
            raise ValueError("kernel must be eager or fused for PyTorch, or native for the C++ solver")
        if status_policy not in ("all", "checkpoints"):
            raise ValueError("status_policy must be all or checkpoints")
        prepared_cache_bytes = _integer(prepared_cache_bytes)
        if kernel == "native" and dtype == "float32" and preconditioner != "jacobi":
            raise ValueError("native float32 blocks require the jacobi preconditioner")
        prepared_stats["budget"] = prepared_cache_bytes
        shape = tuple(_integer(n, 1) for n in shape)
        if len(shape) != 3 or math.prod(shape) > np.iinfo(np.intp).max:
            raise ValueError("invalid ZYX run shape")
        chunk, halo, sweeps, maxiter = _integer(chunk, 1), _integer(halo), _integer(sweeps, 1), _integer(maxiter)
        if kernel == "native" and (maxiter > np.iinfo(np.uintp).max or isinstance(rtol, bool)):
            raise ValueError("invalid native solver maxiter or rtol")
        if kernel == "native" and isinstance(rtol, int):
            rtol = float(declared_float64(rtol, "rtol"))
        origin, spacing = _vector(origin_xyz, "origin"), _vector(spacing_xyz, "spacing", True)
        if (
            dtype not in ("float32", "float64")
            or not isinstance(rtol, (int, float))
            or not math.isfinite(rtol)
            or rtol <= 0
        ):
            raise ValueError("invalid dtype or positive solver tolerance")
        if not isinstance(identity, dict) or not identity or not callable(load_observations):
            raise ValueError("nonempty source identity and observation loader required")
        if type(verify_final_residual) is not bool:
            raise ValueError("verify_final_residual must be boolean")
        if fixed is not None and not callable(fixed):
            raise ValueError("fixed must be a bounds callable")
        if on_sweep is not None and not callable(on_sweep):
            raise ValueError("on_sweep must be callable")
        for callback in (stop, admit):
            if callback is not None and not callable(callback):
                raise ValueError("stop/admit must be callable")
        ordered = _order_array(order) if kernel == "native" else _block_order(order, shape, chunk, partial_order)
        if coarse_factor is not None:
            coarse_factor = _integer(coarse_factor, 2)
            coarse_direct_limit = _integer(coarse_direct_limit)
            if coarse_workers is None:
                coarse_workers = default_coarse_workers()
            coarse_workers = _integer(coarse_workers, 1)
            coarse_divergence_sweeps = _integer(coarse_divergence_sweeps)
            if type(coarse_floor) not in (int, float) or not 0 <= coarse_floor < 1:
                raise ValueError("coarse_floor must be a number in [0, 1)")
            coarse_floor = float(coarse_floor)
            if type(coarse_step) is not bool:
                raise ValueError("coarse_step must be a bool")
            if partial_order:
                raise ValueError("coarse correction needs the full block order")
        if type(local_step) is not bool and local_step != "auto":
            raise ValueError("local_step must be a bool or 'auto'")
        if local_step == "auto" and coarse_factor is None:
            local_step = False  # "auto" watches the coarse residual, which needs a coarse level.
        guard_requested = local_step is True or bool(local_step and halo > 1)
        if checkpoint not in ("block", "sweep"):
            raise ValueError("checkpoint must be block or sweep")
        if type(colours) is not int or colours not in (0, 8):
            raise ValueError("colours must be 0 (sequential order) or 8")
        local_workers = _integer(local_workers, 1)
        if local_devices is not None:
            local_devices = list(local_devices) if kernel == "native" else [str(torch.device(d)) for d in local_devices]
            if not local_devices:
                raise ValueError("local_devices must name at least one device")
        if colours and checkpoint != "sweep":
            raise ValueError("colour batches require checkpoint='sweep'")
        if colours and halo > chunk:
            raise ValueError("colour batches require halo <= chunk")
        if not colours and (local_workers > 1 or local_devices):
            raise ValueError("parallel local solves require colour batches (colours=8)")
        if checkpoint == "sweep" and observer_requested:
            raise ValueError("sweep checkpoints do not support a field observer")
        if memory_report is not None:
            memory_report = json.loads(json.dumps(memory_report, allow_nan=False))
        if partial_order and fixed is None:
            raise ValueError("partial_order requires a fixed provider for unowned halo nodes")
        if halo == 0 and len(ordered) > 1:
            raise ValueError("a positive halo is required between multiple owned cores")
        constraint_identity = None
        provider_stencil = None
        if isinstance(constraints, StencilConstraints):
            if kernel == "native" and type(constraints) is not StencilConstraints:
                raise ValueError("native stencils require an exact StencilConstraints object or a callable provider")
            if constraints.shape != shape:
                raise ValueError("constraint/grid identity differs")
            constraint_identity = constraints.digest
        elif constraints is not None:
            if not callable(constraints):
                raise ValueError("constraints must be static stencils or a block provider")
            provider_stencil = _verification_stencil(constraints, shape)
            constraint_identity = "caller-bound-provider"
            if provider_stencil is not None:
                constraint_identity = f"provider-stencil-v1:{provider_stencil.digest}"
        if prefetch is not None and tuple(prefetch.shape) != shape:
            raise ValueError("prefetch/grid identity differs")
        native_solver = None
        native_plan = None
        probe_pending = kernel == "native" and admit is not None
        if kernel == "native":
            if preconditioner == "amg" and any(d != "cpu" for d in local_devices or [device]):
                raise ValueError("native CUDA blocks require the jacobi preconditioner")
            native_solver, solve_native = _native_dispatch(device, local_devices, probe=not probe_pending, dtype=dtype)
            from sprezzatura.plan import Plan

            native_plan = Plan(ordered, shape, chunk, halo, partial_order, colours)

        def bounds(key):
            if native_plan is not None:
                return native_plan.bounds(key)
            low = key * chunk
            high = np.minimum(low + chunk, shape)
            return low, high, np.maximum(low - halo, 0), np.minimum(high + halo, shape)

        def read_fixed(lo, hi):
            declared = declared_float64(fixed(lo, hi), "fixed")
            if declared.shape != tuple(hi - lo) or declared.dtype.kind not in "iuf" or np.isinf(declared).any():
                raise ValueError("invalid fixed-value observation")
            return np.array(declared, dtype=np.float64, order="C", copy=True)

        # A proper subdomain has Dirichlet data in its unowned halo. For a
        # whole domain, the presence of any prescribed value fixes its offset.
        missing_cores = len(ordered) < math.prod((n + chunk - 1) // chunk for n in shape)
        anchor_sources = {}
        physical_pin = missing_cores
        if fixed is not None and not physical_pin:
            for key in ordered:
                low, high, lo, hi = bounds(key)
                declared = read_fixed(lo, hi)
                anchor_sources["fixed:" + ",".join(map(str, (*lo, *hi)))] = hashlib.sha256(declared).hexdigest()
                owned = tuple(slice(a - o, b - o) for a, b, o in zip(low, high, lo))
                if np.isfinite(declared[owned]).any():
                    physical_pin = True
                    break
        row_anchor = False
        if not physical_pin and constraints is not None:
            if native_solver is not None and type(constraints) is StencilConstraints:
                from sprezzatura.restrict import constant_gauge

                row_anchor = constant_gauge(constraints, np.dtype(dtype))
            elif isinstance(constraints, StencilConstraints):
                row_anchor = constraints.constant_gauge(np.dtype(dtype))
            else:
                declaration = getattr(constraints, "anchors_constant", None)
                if declaration is not None and not isinstance(declaration, (bool, np.bool_)):
                    raise ValueError("constraint provider anchors_constant must be boolean")
                if declaration is None or (declaration and dtype == "float32"):
                    # A positive declaration for the original problem cannot show
                    # that the offset survives narrowing into the local solve.
                    lo = np.zeros(3, np.int64)
                    read_zeros = lambda nodes: np.zeros(np.shape(nodes), np.float64)
                    rows = constraints(lo.copy(), np.asarray(shape), read_zeros)
                    if rows is not None and (
                        not isinstance(rows, QuadraticConstraints) or rows.matrix.shape[1] != math.prod(shape)
                    ):
                        raise ValueError("constraint provider must return global QuadraticConstraints for full bounds")
                    if provider_stencil is not None:
                        _check_provider(constraints, provider_stencil, lo, np.asarray(shape), read_zeros, rows, False)
                    if native_solver is not None and type(rows) is QuadraticConstraints:
                        from sprezzatura.restrict import constant_gauge

                        row_anchor = constant_gauge(rows, np.dtype(dtype))
                    else:
                        row_anchor = rows is not None and rows.constant_gauge(np.dtype(dtype))
                    if declaration and not row_anchor:
                        raise ValueError(
                            "constraint provider declared an absolute gauge without a representable witness"
                        )
                else:
                    row_anchor = bool(declaration)
                if provider_stencil is not None:
                    if native_solver is not None:
                        from sprezzatura.restrict import constant_gauge

                        expected_anchor = constant_gauge(provider_stencil, np.dtype(dtype))
                    else:
                        expected_anchor = provider_stencil.constant_gauge(np.dtype(dtype))
                    if expected_anchor != row_anchor:
                        raise ValueError("constraint gauge differs from the verification stencil")
        zero_gauge = not (physical_pin or row_anchor)
        if fixed is None:
            boundary = "natural-zero-gauge" if zero_gauge else "natural-constraint-offset"
        else:
            boundary = "caller-fixed-auto-zero-gauge" if zero_gauge else "caller-fixed"
        problem = dict(
            schema="winding-block-solve-v1",
            source_identity=deepcopy(identity),
            shape=list(shape),
            chunk=chunk,
            origin_xyz=origin.tolist(),
            spacing_xyz=spacing.tolist(),
            order_sha256=hashlib.sha256(ordered.astype("<i8").tobytes()).hexdigest(),
            **({"order_scope": "partial"} if partial_order else {}),
            constraints=constraint_identity,
            boundary=boundary,
            halo=halo,
            sweeps=sweeps,
            rtol=float(rtol),
            maxiter=maxiter,
            dtype=dtype,
            device=str(device),
            # Jacobi stays implicit so v1 identities (and their checkpoints) are unchanged.
            **({} if preconditioner == "jacobi" else {"preconditioner": preconditioner}),
            # Local kernels round differently, so a run never resumes across kernels.
            **({} if kernel == "eager" else {"kernel": kernel}),
            **({"native_solver": native_solver} if native_solver is not None else {}),
            **(
                {}
                if coarse_factor is None
                else {
                    "coarse": dict(
                        kind="trilinear",
                        factor=coarse_factor,
                        # Revision 2: fixed exterior nodes leave the operator, support floor, step.
                        revision=2,
                        **({"direct_limit": coarse_direct_limit} if native_solver is not None else {}),
                        floor=coarse_floor,
                        step="energy" if coarse_step else "unit",
                    )
                }
            ),
            **({"colours": colours} if colours else {}),
            # A crop solved with a halo but committed on its core alone is not an energy step.
            **({"local_step": "energy" if local_step is True else "auto"} if guard_requested else {}),
        )
        if guard_requested:
            problem["decoded_local_energy_revision"] = 1
        # Revision 2: a chunk holding an exact anchor stores its float32 deltas about the anchor
        # moved toward the chunk mean, not about the anchor itself. Older checkpoints would mix
        # both encodings on resume, so they start over.
        problem["checkpoint_codec_revision"] = 2
        # Old checkpoints can contain local updates and coarse corrections made with
        # stored values at exterior anchors, or residual ratios with moving denominators.
        if constraints is not None and (
            np.any(ordered.max(axis=0) * chunk > halo) or np.any((ordered.min(axis=0) + 1) * chunk + halo < shape)
        ):
            problem["exterior_constraints_revision"] = 2
        json.dumps(problem, allow_nan=False)
        layout = plan_layout(ordered, shape, chunk, colours, guard_requested, constraints, native_plan)
        ordered, visit = layout.ordered, layout.visit
        batch_starts, coupled_batches, coupled_mask = layout.batch_starts, layout.coupled_batches, layout.coupled_mask
        if layout.coupled:
            problem["coupled_colour_guard_revision"] = 1
        native_blocks = None
        if native_solver is not None:
            import sprezzatura._engine as _engine
            from sprezzatura.blocks import Blocks, advance, gather_fixed

            native_blocks = Blocks(shape, chunk, visit, zero_gauge)
        root, started = Path(root), time.perf_counter()
        observations = _ObservationStream(
            prefetch=prefetch,
            ordered=ordered,
            bounds=bounds,
            load=load_observations,
            validate=validate_observations,
            to_numpy=_numpy,
            record_sources=_record_sources,
        )
        store_type = NativeBlockStore if native_solver is not None else BlockStore
        lease = (
            _engine.session(native_solver["engine_sha256"]) if native_solver is not None else contextlib.nullcontext()
        )
        with (
            lease,
            store_type(
                root,
                shape,
                chunk,
                problem,
                resume=resume,
                cache_bytes=cache_bytes,
                workers=read_workers,
                max_bytes=max_bytes,
                reserve_bytes=reserve_bytes,
                write_back=checkpoint == "sweep",
            ) as store,
        ):
            manifest = store.manifest
            progress = manifest["progress"]
            unavailable = None
            if partial_order and missing_cores and not halo:
                unavailable = "partial_domain"
            elif constraints is not None and type(constraints) is not StencilConstraints and provider_stencil is None:
                unavailable = "partial_domain" if partial_order else "custom_constraint_provider"
            residual_check = dict(
                requested=verify_final_residual,
                available=unavailable is None,
                status=unavailable or ("pending" if verify_final_residual else "not_requested"),
            )
            cursor = restore_cursor(store, manifest, sweeps, len(ordered), batch_starts, native_plan)
            first_sweep, first_block = cursor.sweep, cursor.next_block
            maximum, nonconverged = cursor.maximum, cursor.nonconverged
            anchors_checked, first_exact_sweep = cursor.anchors_checked, cursor.first_exact_sweep
            completed, seen, progress = cursor.completed, cursor.seen, cursor.progress

            _record_sources(seen, anchor_sources)
            scientific_problem = {k: v for k, v in problem.items() if k != "sweeps"}
            scientific_sha = hashlib.sha256(
                json.dumps(scientific_problem, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()

            def snapshot():
                path = root / "CHECKPOINT.json"
                try:
                    raw = path.read_bytes()
                except OSError as error:
                    raise AdvisoryIntegrityError("cannot read scientific checkpoint") from error
                return dict(
                    checkpoint_path=str(path.resolve()),
                    checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
                    scientific_sha256=scientific_sha,
                    manifest=store.manifest,
                )

            boundary_s = 0.0

            def policy_stopped() -> bool:
                nonlocal boundary_s
                if on_sweep is None:
                    return False
                before_policy = time.perf_counter()
                event = SweepCommitted(len(completed), scientific_sha, store.snapshot())
                decision = on_sweep(event)
                boundary_s += time.perf_counter() - before_policy
                if type(decision) is not bool:
                    raise TypeError("on_sweep must return a boolean")
                return decision

            def observer_error(error):
                message = f"{type(error).__name__}: {error}"
                if len(observer_errors) < 16:
                    observer_errors.append(message)
                    warnings.warn("field advice unavailable: " + message, RuntimeWarning, stacklevel=2)

            running_published = False

            def emit(status, **extra):
                nonlocal running_published
                if (
                    status == "RUNNING"
                    and running_published
                    and status_policy == "checkpoints"
                    and extra.get("phase") in ("observations", "solving")
                ):
                    return None
                if status != "RUNNING":
                    release_prepared()
                    if checkpoint == "sweep" and status in ("CHECKPOINTED_STOP", "SWEEP_BUDGET_REACHED"):
                        store.flush(wait=True)  # The terminal status names a published checkpoint.
                report = dict(residual_check)
                if status != "RUNNING" and report["status"] == "pending":
                    report["status"] = "not_completed"
                result = dict(
                    status=status,
                    pid=os.getpid(),
                    updated_epoch=time.time(),
                    checkpoint=str(root / "CHECKPOINT.json"),
                    sweep=progress["sweep"],
                    next_block=progress["next_block"],
                    total_blocks=len(ordered),
                    completed_sweeps=completed,
                    global_converged=not partial_order and residual_check.get("converged", False),
                    physical_acceptance=False,
                    stored_local_residual=None,
                    final_residual=report,
                    decoded_fixed_value_error_max=residual_check.get(
                        "max_anchor_error", 0.0 if anchors_checked else None
                    ),
                    stored_bytes=store.stored_bytes,
                    cache_stats=dict(store.stats),
                    prepared_cache_stats=dict(prepared_stats),
                    **({} if kernel == "eager" else {"solver_kernels": dict(kernel_counts)}),
                    **({"native_solver": native_solver} if native_solver is not None else {}),
                    prefetched_blocks=observations.prefetched,
                    prefetch_parity=observations.parity,
                    nonconvergence_policy=nonconvergence_policy,
                    nonconverged_solves=nonconverged,
                    local_solves_converged=nonconverged == 0,
                    elapsed_s=time.perf_counter() - started,
                    **({"coarse": dict(coarse_status)} if coarse_factor is not None else {}),
                    checkpoint_policy=dict(policy=checkpoint, pending_chunks=store.pending_chunks, **store.flush_stats),
                    **({} if memory_report is None else {"memory": memory_report}),
                    **extra,
                )
                if isinstance(store, NativeBlockStore) and status in ("FAILED", "RESOURCE_UNAVAILABLE"):
                    # An interrupted colour may have staged updates. Only the durable
                    # cursor, after joining any previous flush, is safe to advertise.
                    durable = store._failure_snapshot()
                    manifest = durable.manifest if durable is not None else None
                    saved = manifest["progress"] if manifest is not None else {}
                    failures = saved.get("nonconverged_solves", 0) if saved else None
                    result.update(
                        checkpoint_sha256=durable.checkpoint_sha256 if durable is not None else None,
                        sweep=saved.get("sweep"),
                        next_block=saved.get("next_block"),
                        completed_sweeps=saved.get("completed_sweeps"),
                        nonconverged_solves=failures,
                        local_solves_converged=failures == 0 if failures is not None else None,
                        stored_bytes=store.stored_bytes if manifest is not None else None,
                        checkpoint_policy=dict(policy=checkpoint, pending_chunks=0, **store.flush_stats),
                    )
                if native_blocks is not None:
                    store._atomic_bytes("STATUS.json", json_bytes(result))
                else:
                    atomic_json(root / "STATUS.json", result)
                if observer_requested and status != "RUNNING":
                    result.update(advisory=advice_state, advisory_errors=observer_errors)
                if status == "RUNNING":
                    running_published = True
                return result

            def stopped():
                nonlocal boundary_s
                if not observer_requested:
                    return (root / "STOP").exists() or (stop is not None and bool(stop()))
                before_boundary = time.perf_counter()
                try:
                    return (root / "STOP").exists() or (stop is not None and bool(stop()))
                finally:
                    boundary_s += time.perf_counter() - before_boundary

            def admitted():
                nonlocal probe_pending
                check_resources(root, reserve_bytes=reserve_bytes)
                if admit is not None:
                    admit()
                if probe_pending:
                    if native_solver_identity(device, local_devices, dtype=dtype) != native_solver:
                        raise RuntimeError("native solver identity changed during admission")
                    probe_pending = False

            def global_fixed(lo, hi, crop_shape):
                """Exact global fixed values of a crop (NaN where free), as the block solve uses them."""
                if fixed is None:
                    values = np.full(crop_shape, np.nan)
                    if zero_gauge and not lo.any():
                        values[0, 0, 0] = 0.0
                    return values
                declared = read_fixed(lo, hi)
                label = "fixed:" + ",".join(map(str, (*lo, *hi)))
                _record_sources(seen, {label: hashlib.sha256(declared).hexdigest()})
                if zero_gauge and not lo.any():
                    declared[0, 0, 0] = 0.0
                return declared

            if (
                resume
                and manifest["chunks"]
                and (first_block or completed)
                and "exact_anchors_on_committed_chunks" not in progress
            ):
                # A legacy quantized pin can already have affected a subsequent local
                # solve. Silently repairing it cannot reproduce the new trajectory.
                # Check durable chunks before publishing even a status or migrating coarse files.
                for label in manifest["chunks"]:
                    key = np.asarray(tuple(map(int, label.split("-"))))
                    if fixed is None and key.any():
                        continue
                    low, high, lo, hi = bounds(key)
                    owned = tuple(slice(int(a), int(b)) for a, b in zip(low - lo, high - lo))
                    prescribed = global_fixed(lo, hi, tuple(hi - lo))[owned]
                    anchor = np.isfinite(prescribed)
                    if anchor.any():
                        decoded = store.read(low, high)[anchor]
                        if not np.array_equal(decoded, prescribed[anchor]):
                            raise ValueError(
                                "legacy checkpoint contains rounded fixed values; finish with its original "
                                "version or start a new run to preserve exact anchors"
                            )

            if observer is not None:
                try:
                    initial_snapshot = snapshot()
                    advice_state = _restore_advice(
                        observer.restore(initial_snapshot), first_sweep, first_block, scientific_sha
                    )
                except AdvisoryIntegrityError:
                    raise
                except Exception as error:
                    observer_error(error)
                    observer = None

            def local_rows(lo, hi, reader=None):
                reader = physical_nodes if reader is None else reader
                # Keep the verification bounds independent of user-owned callback arguments.
                box = (lo.copy(), hi.copy()) if provider_stencil is not None else (lo, hi)
                if constraints is None:
                    rows = None
                elif native_solver is not None and type(constraints) is StencilConstraints:
                    from sprezzatura.restrict import restrict

                    return restrict(constraints, lo, hi, reader)
                elif native_solver is not None and callable(getattr(constraints, "native", None)):
                    from sprezzatura.restrict import Rows

                    rows = constraints.native(*box, reader)
                    if rows is not None and not isinstance(rows, (Rows, QuadraticConstraints)):
                        raise ValueError("constraint provider must return local QuadraticConstraints or native rows")
                else:
                    provider = constraints.restrict if isinstance(constraints, StencilConstraints) else constraints
                    rows = provider(*box, reader)
                    if rows is not None and not isinstance(rows, QuadraticConstraints):
                        raise ValueError("constraint provider must return local QuadraticConstraints")
                if provider_stencil is not None:
                    _check_provider(constraints, provider_stencil, lo, hi, reader, rows, native_solver is not None)
                return rows

            def exterior_terms(lo, hi, rows):
                """Terms the constraint provider moved out of the crop, when it can name them."""
                if rows is None:
                    return None
                if native_solver is not None and hasattr(rows, "_exterior"):
                    terms = rows._exterior
                elif isinstance(constraints, StencilConstraints):
                    template = constraints.prepare(lo, hi)
                    terms = None if template is None else template.exterior()
                elif callable(getattr(constraints, "exterior", None)):
                    terms = constraints.exterior(lo, hi)
                else:
                    return None
                if terms is None:
                    return None
                row, node, coeff = (np.asarray(a) for a in terms)
                return row, node, exterior_free(node), coeff

            fixed_chunks: dict[tuple[int, ...], tuple[np.ndarray | None, np.ndarray, int]] = {}
            fixed_chunk_bytes = 0
            fixed_chunk_budget = 64 << 20

            def fixed_chunk(key):
                """Retain immutable declarations only, densely or as sparse flat indices/values."""
                nonlocal fixed_chunk_bytes
                if key in fixed_chunks:
                    return fixed_chunks[key]
                lo = np.asarray(key) * chunk
                hi = np.minimum(lo + chunk, shape)
                declared = global_fixed(lo, hi, tuple(hi - lo)).ravel()
                finite = np.isfinite(declared)
                if 2 * np.count_nonzero(finite) < declared.size:
                    indices = np.flatnonzero(finite)
                    values = declared[indices]
                else:
                    indices, values = None, declared
                # Include container/array overhead, even for an all-free chunk.
                size = 512 + values.nbytes + (0 if indices is None else indices.nbytes)
                entry = indices, values, size
                if size <= fixed_chunk_budget:
                    while fixed_chunk_bytes + size > fixed_chunk_budget or len(fixed_chunks) >= 64:
                        fixed_chunk_bytes -= fixed_chunks.pop(next(iter(fixed_chunks)))[2]
                    fixed_chunks[key] = entry
                    fixed_chunk_bytes += size
                return entry

            def exterior_fixed(plan):
                """Gather prescribed values into request order, leaving NaNs for free nodes."""
                declared = np.full(plan.result_shape, np.nan)
                for key, a, b in zip(plan.keys, plan.starts[:-1], plan.starts[1:]):
                    indices, values, _ = fixed_chunk(key)
                    order, local = plan.order[a:b], plan.local[a:b]
                    if native_blocks is not None:
                        gather_fixed(declared, indices, values, local, order)
                    elif indices is None:
                        declared.flat[order] = values[local]
                    elif indices.size:
                        pos = np.minimum(np.searchsorted(indices, local), len(indices) - 1)
                        match = indices[pos] == local
                        declared.flat[order[match]] = values[pos[match]]
                return declared

            def exterior_free(node):
                if fixed is None:
                    return np.asarray(node) != 0 if zero_gauge else np.ones(np.shape(node), bool)
                return np.isnan(exterior_fixed(store.prepare_nodes(node)))

            def reference_nodes(flat, *, plan=None):
                """The reference field is prescribed at anchors and zero at free nodes."""
                if fixed is None:
                    if plan is None and type(constraints) is not StencilConstraints:
                        store.prepare_nodes(flat)  # Validate indices provided by an arbitrary callback.
                    return np.zeros(np.shape(flat), np.float64)
                if plan is None:
                    plan = store.prepare_nodes(flat)
                values = exterior_fixed(plan)
                values[np.isnan(values)] = 0.0
                return values

            if isinstance(constraints, StencilConstraints) and constraints.max_cache_bytes:
                setattr(reference_nodes, "_plan_store", store)

            space = None
            coarse_status: dict[str, Any] = {}
            operator_path = root / "COARSE_OPERATOR.npz"
            recover_coarse_files = resume

            correction = None

            def pending_correction(lo, hi, block, declared):
                """``P e`` on the crop nodes whose chunk this sweep has not committed yet (else 0).

                ``block`` is the visit index of the reading block: its position, or its colour batch.
                """
                out = np.zeros(tuple(map(int, hi - lo)))
                pending = False
                for key in itertools.product(*(range(a // chunk, (b - 1) // chunk + 1) for a, b in zip(lo, hi))):
                    if visit[key] < block:
                        continue
                    a = np.maximum(np.array(key) * chunk, lo)
                    b = np.minimum((np.array(key) + 1) * chunk, hi)
                    out[tuple(slice(int(x - o), int(y - o)) for x, y, o in zip(a, b, lo))] = 1.0
                    pending = True
                if pending:
                    if declared is not None:
                        out[np.isfinite(declared)] = 0.0
                    elif zero_gauge and not lo.any():
                        out[0, 0, 0] = 0.0
                    if local_steps["active"]:
                        # Use the exterior reader's very same sparse interpolation order.
                        # Dense tensor contractions can change a pending nodal value by an ulp.
                        slab = max(1, (1 << 16) // (out.shape[1] * out.shape[2]))
                        for z in range(0, out.shape[0], slab):
                            section = out[z : z + slab]
                            ids = np.nonzero(section)
                            if len(ids[0]):
                                zyx = np.column_stack(ids) + lo + [z, 0, 0]
                                section[ids] = space.rows(zyx) @ correction
                    else:
                        out *= space.prolong_box(lo, hi, correction)
                return out

            def exterior_reader(stamp=None, *, locked=False, reads=None):
                """Read the physical field, applying the pending correction only to free nodes.

                ``reads``, when given, collects the flat nodes of every call.
                """

                def read(flat, *, plan=None):
                    if reads is not None:
                        reads.append(np.asarray(flat, np.intp).flatten())
                    with store_lock if locked else contextlib.nullcontext():
                        if plan is None:
                            plan = store.prepare_nodes(flat)
                        values = store.read_nodes_plan(plan)
                    flat = np.asarray(flat, np.intp)
                    if native_blocks is not None:
                        declared = None if fixed is None else exterior_fixed(plan)
                        return native_blocks.exterior(flat, values, declared, stamp, space, correction)
                    if fixed is None:
                        anchored = flat == 0 if zero_gauge else np.zeros(flat.shape, bool)
                        values[anchored] = 0.0
                    else:
                        declared = exterior_fixed(plan)
                        anchored = np.isfinite(declared)
                        np.copyto(values, declared, where=anchored)
                    if stamp is not None:
                        zyx = np.column_stack(np.unravel_index(flat.ravel(), shape))
                        late = (visit[tuple((zyx // chunk).T)] >= stamp) & ~anchored.ravel()
                        if late.any():
                            values.ravel()[late] += space.rows(zyx[late]) @ correction
                    return values

                read._plan_store = store
                return read

            physical_nodes = exterior_reader()

            def verify_checkpoint():
                nonlocal fixed_chunk_bytes
                # A cached exterior value from the solve would hide a source
                # change from the independently checked fixed-value receipts.
                fixed_chunks.clear()
                fixed_chunk_bytes = 0

                def begin(block):
                    if stopped():
                        return False
                    admitted()
                    emit("RUNNING", phase="verify-final-residual", active_block=block)
                    return True

                def inputs(lo, hi):
                    crop = tuple(hi - lo)
                    target, weights, _, receipts = validate_observations(load_observations(lo, hi), crop)
                    _record_sources(seen, receipts)
                    # Providers may reuse buffers on any subsequent read.
                    return _numpy(target).copy(), _numpy(weights).copy(), global_fixed(lo, hi, crop)

                def check_provider(lo, hi):
                    # Check both conditional restrictions even for a small exact
                    # pass, which computes the norm directly from global rows.
                    local_rows(lo, hi, physical_nodes)
                    local_rows(lo, hi, reference_nodes)

                return _verify_checkpoint(
                    residual_check,
                    store=store,
                    shape=shape,
                    ordered=ordered,
                    bounds=bounds,
                    partial=partial_order,
                    visit=visit,
                    stencil=provider_stencil if provider_stencil is not None else constraints,
                    spacing=spacing,
                    rtol=rtol,
                    device=device,
                    native=native_solver is not None,
                    exact_nodes=_EXACT_VERIFY_NODES,
                    exact_slots=_EXACT_VERIFY_SLOTS,
                    begin=begin,
                    inputs=inputs,
                    declared_nodes=lambda nodes: exterior_fixed(store.prepare_nodes(nodes)),
                    reference_nodes=reference_nodes,
                    check_provider=check_provider if provider_stencil is not None else None,
                )

            def coarse_phase(sweep):
                """Prepare the coarse correction of ``sweep``; a returned status ends the run.

                The correction is not written in a separate pass: every block read of the sweep adds
                ``P e`` to the chunks the sweep has not committed yet, so the sweep's own commits
                apply it. A resume inside the sweep reloads the saved correction.
                """
                nonlocal space, progress, correction, recover_coarse_files
                state = progress.get("coarse")
                recorded = progress.get("coarse_operator")
                reference_norm = None
                if recorded is not None:
                    if not isinstance(recorded, dict):
                        raise ValueError("invalid persisted coarse operator")
                    if "reference_residual_norm" in recorded:
                        reference_norm = recorded["reference_residual_norm"]
                        if (
                            type(reference_norm) not in (int, float)
                            or not math.isfinite(reference_norm)
                            or reference_norm < 0
                        ):
                            raise ValueError("invalid persisted coarse reference residual norm")
                if space is None:
                    if native_solver is not None:
                        from sprezzatura.coarse import CoarseSpace as NativeCoarseSpace

                        space = NativeCoarseSpace(shape, coarse_factor)
                    else:
                        space = CoarseSpace(shape, coarse_factor)
                    if recorded is not None:
                        if native_blocks is not None:
                            raw = store._verified_file(operator_path.name, recorded.get("sha256"))
                            space.matrix = sp.load_npz(io.BytesIO(raw)).tocsr()
                        else:
                            if not operator_path.is_file() or _file_sha(operator_path) != recorded.get("sha256"):
                                raise ValueError("coarse operator file differs from the checkpoint")
                            space.matrix = sp.load_npz(operator_path).tocsr()
                    space.assembled = recorded is not None
                if isinstance(state, dict) and state.get("sweep") == sweep:
                    digest = state.get("correction_sha256")
                    generation = state.get("correction_file")
                    if generation is not None and (
                        not isinstance(digest, str)
                        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                        or generation != f"COARSE_CORRECTION.{digest}.npy"
                    ):
                        raise ValueError("invalid coarse correction generation")
                    # A checkpoint from earlier releases names only the SHA of the fixed filename.
                    path = root / (generation or "COARSE_CORRECTION.npy")
                    if native_blocks is not None:
                        raw = store._verified_file(path.name, digest)
                        correction = np.load(io.BytesIO(raw), allow_pickle=False)
                        if (
                            correction.shape != (space.size,)
                            or correction.dtype != np.float64
                            or not np.isfinite(correction).all()
                        ):
                            raise ValueError("invalid coarse correction generation")
                    else:
                        if path.is_symlink() or not path.is_file() or _file_sha(path) != digest:
                            raise ValueError("coarse correction file differs from the checkpoint")
                        correction = np.load(path, allow_pickle=False)
                    if recover_coarse_files:
                        _prune_coarse_generations(root, state)
                        recover_coarse_files = False
                    coarse_status.update(state, factor=coarse_factor)
                    return None
                phase_started = time.perf_counter()
                assemble = not space.assembled
                need_reference = reference_norm is None
                # Before the first commit the free field is zero, so its residual already is the reference.
                cold_reference = need_reference and sweep == 1 and first_block == 0 and not manifest["chunks"]
                rhs = np.zeros(space.size)

                def coarse_rows(lo, hi, reader):
                    rows = local_rows(lo, hi, reader)
                    if rows is not None and type(constraints) is not StencilConstraints:
                        # A callable may reuse one target buffer on its next restriction or block.
                        rows = rows.with_targets(rows.targets)
                    return rows

                def provide(block):
                    """Keep provider calls on the coordinator in original traversal order."""
                    if stopped():
                        return None
                    admitted()
                    coarse_status.update(stage="residual", sweep=sweep, next_block=block)
                    emit("RUNNING", phase="coarse-residual", active_sweep=sweep, active_block=block)
                    low, high, lo, hi = bounds(ordered[block])
                    crop_shape = tuple(map(int, hi - lo))
                    target, weights, _, receipts = validate_observations(load_observations(lo, hi), crop_shape)
                    _record_sources(seen, receipts)
                    target, weights = _numpy(target), _numpy(weights)
                    declared = global_fixed(lo, hi, crop_shape)
                    rows = coarse_rows(lo, hi, reference_nodes if cold_reference else None)
                    reference_rows = None
                    if need_reference and not cold_reference:
                        reference_rows = coarse_rows(lo, hi, reference_nodes)
                    exterior = exterior_terms(lo, hi, rows) if assemble else None
                    return lo, hi, low, high, target, weights, declared, rows, reference_rows, exterior

                totals = reduce_level(
                    space,
                    rhs,
                    provide,
                    len(ordered),
                    store=store,
                    spacing=spacing,
                    native=native_solver is not None,
                    need_reference=need_reference,
                    cold_reference=cold_reference,
                    assemble=assemble,
                    coarse_workers=coarse_workers,
                    device=device,
                    residual=_current_residual,
                )
                if totals is None:
                    return emit("CHECKPOINTED_STOP")
                norm, norm0 = totals
                if assemble:
                    if native_blocks is not None:
                        with io.BytesIO() as buf:
                            sp.save_npz(buf, space.matrix, compressed=False)
                            store._atomic_bytes(operator_path.name, buf.getvalue())
                    else:
                        temporary = operator_path.with_suffix(".pending")
                        with temporary.open("wb") as stream:
                            sp.save_npz(stream, space.matrix, compressed=False)
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(temporary, operator_path)
                        _sync_directory(root)
                    space.assembled = True
                    recorded = dict(sha256=_file_sha(operator_path))
                if need_reference:
                    reference_norm = norm0
                    progress = dict(progress, coarse_operator=dict(recorded, reference_residual_norm=reference_norm))
                    store.save_progress(progress)
                if space.info is None:
                    coarse_status.update(stage="solve")
                    emit("RUNNING", phase="coarse-solve", active_sweep=sweep)
                    if native_solver is not None:
                        space.setup(coarse_direct_limit, coarse_floor)
                    else:
                        space.solve, space.info = space.solver(coarse_direct_limit, coarse_floor)
                if stopped():
                    return emit("CHECKPOINTED_STOP")
                correction, step, relative, local_active, solve_s = solve_level(
                    space,
                    rhs,
                    norm,
                    reference_norm,
                    progress.get("completed_sweeps") or [],
                    native=native_solver is not None,
                    coarse_divergence_sweeps=coarse_divergence_sweeps,
                    rtol=rtol,
                    local_step=local_step,
                    halo=halo,
                    coarse_step=coarse_step,
                )
                generation = (
                    store._save_correction(correction)
                    if native_blocks is not None
                    else _save_coarse_generation(root, correction)
                )
                previous = state
                state = dict(
                    sweep=sweep,
                    stage="apply",
                    correction_sha256=generation.name.split(".")[1],
                    correction_file=generation.name,
                    residual_norm=norm,
                    reference_residual_norm=reference_norm,
                    relative_residual=relative,
                    local_step_active=local_active,
                    step=step,
                    solve_s=solve_s,
                    seconds=time.perf_counter() - phase_started,
                    **(space.last or {}),
                )
                progress = dict(progress, coarse=state)
                store.save_progress(progress)
                # The preceding generation stays live until durable publication has
                # joined the older flush. A crashed process may also leave unreferenced
                # generations: scan for those once on resume, never once per sweep.
                if recover_coarse_files:
                    _prune_coarse_generations(root, state)
                    recover_coarse_files = False
                elif previous:
                    old = previous.get("correction_file") or "COARSE_CORRECTION.npy"
                    if old != generation.name:
                        if old != "COARSE_CORRECTION.npy" and not re.fullmatch(
                            r"COARSE_CORRECTION\.[0-9a-f]{64}\.npy", old
                        ):
                            raise ValueError("invalid previous coarse correction generation")
                        (root / old).unlink(missing_ok=True)
                coarse_status.update(state, **(space.info or {}), factor=coarse_factor, next_block=0)
                return None

            segment_started = time.perf_counter()
            segment_boundary_start = boundary_s
            segment_prefix = advice_state["work_s"] if advice_state is not None else 0.0

            def completed_advice():
                nonlocal observer, advice_state
                if observer is None or advice_state is None:
                    return
                started_observer = time.perf_counter()
                try:
                    event = snapshot()
                    metrics = deepcopy(advice_state)
                    count = metrics["observed_count"]
                    metrics["observed_rms_update"] = math.sqrt(metrics["observed_sum_sq"] / count) if count else None
                    metrics["active_wall_s"] = (
                        segment_prefix + time.perf_counter() - segment_started - (boundary_s - segment_boundary_start)
                    )
                    metrics["timing_scope"] = "active sweep including commits/observer; stop callbacks excluded"
                    event["metrics"] = metrics
                    observer.complete(event)  # Void: never a stop/sweep/publication decision.
                except AdvisoryIntegrityError:
                    raise
                except Exception as error:
                    observer_error(error)
                    observer = None
                    advice_state = None
                    return
                advice_state["control_s"] += time.perf_counter() - started_observer
                advice_state["active_wall_s"] = (
                    segment_prefix + time.perf_counter() - segment_started - (boundary_s - segment_boundary_start)
                )

            def block_rows(lo, hi, reader):
                """The conditional rows of a crop and, for stencils under the guard, its energy rows."""
                rows = local_rows(lo, hi, reader)
                guard_rows = None
                if local_steps["active"] and rows is not None and type(constraints) is StencilConstraints:
                    # Native restrictions already retain the exact exterior values of the original slots.
                    guard_rows = (
                        constraints
                        if native_solver is not None
                        else local_stencil_energy_rows(constraints, rows._source_rows, lo, hi, reader)
                    )
                if pool is not None and rows is not None and type(constraints) is not StencilConstraints:
                    rows = rows.with_targets(rows.targets)  # A callback may reuse its targets on the next block.
                return rows, guard_rows

            def prepare_block(sweep, block, stamp, gate, reads=None):
                """Read everything one local solve needs (main thread); a returned str is a stop.

                ``stamp`` is the visit index the coarse correction compares against: the block itself,
                or its colour batch, whose blocks all read the field as it was before the batch.
                ``gate`` checks stop requests here; colour batches check them between batches only.
                ``reads`` collects the flat nodes the constraint rows read outside the crop.
                """
                if gate and stopped():
                    return "stop"
                admitted()
                key = ordered[block]
                low, high, lo, hi = bounds(key)
                crop_shape = tuple(map(int, hi - lo))
                emit("RUNNING", phase="observations", active_sweep=sweep, active_block=block)
                target, weights, observed = observations.read(
                    block,
                    lo,
                    hi,
                    crop_shape,
                    seen,
                    native=native_solver is not None,
                    parallel=pool is not None,
                )
                # A custom fixed provider and its receipt/cache bookkeeping stay on the caller.
                guarded = local_steps["active"]
                deferred = (
                    pool is not None and fixed is None and type(constraints) is StencilConstraints and not guarded
                )
                with store_lock:
                    current = store.read(lo, hi)
                reader = exterior_reader(stamp if correction is not None else None, locked=deferred, reads=reads)
                declared = None if fixed is None else global_fixed(lo, hi, crop_shape)
                if native_blocks is not None:
                    fixed_values = native_blocks.prepare(lo, hi, current, declared, stamp, space, correction)
                elif correction is not None:
                    current += pending_correction(lo, hi, stamp, declared)
                if correction is not None:
                    coarse_status.update(stage="apply", next_block=block)
                rows, guard_rows = (None, None) if deferred else block_rows(lo, hi, reader)
                if native_blocks is None:
                    fixed_values = fixed_crop(current, declared, lo, hi, shape, zero_gauge)
                if gate and stopped():
                    return "stop"
                admitted()
                emit("RUNNING", phase="solving", active_sweep=sweep, active_block=block)
                prepared_key, prepared, target, weights = workspaces.acquire(
                    constraints, lo, hi, target, weights, native=native_solver is not None
                )
                job = dict(
                    block=block,
                    key=key,
                    low=low,
                    lo=lo,
                    hi=hi,
                    rows_reader=reader if deferred else None,
                    guard_rows=guard_rows,
                    owned=tuple(slice(int(a), int(b)) for a, b in zip(low - lo, high - lo)),
                    target=target,
                    weights=weights,
                    observed=observed,
                    current=current,
                    rows=rows,
                    fixed_values=fixed_values,
                    prepared=prepared,
                    prepared_key=prepared_key,
                )

                return job

            local_steps = dict(minimum=1.0, damped=0, active=local_step is True)

            worker_state = threading.local()
            local = _LocalSolver(
                device=device,
                local_devices=local_devices,
                local_rows=local_rows,
                worker_state=worker_state,
                local_workers=local_workers,
                dtype=dtype,
                preconditioner=preconditioner,
                maxiter=maxiter,
                rtol=rtol,
                kernel=kernel,
                native_solver=native_solver,
                shape=shape,
                spacing=spacing,
                halo=halo,
                solve_native=solve_native if native_solver is not None else None,
                solve_field=solve_field,
                to_numpy=_numpy,
                native_device=_native_device,
                residual=_current_residual,
                upper=decoded_energy_change_upper,
            )

            def solve_block(job, slot=0):
                return local.solve(
                    job,
                    slot,
                    corrected=correction is not None,
                    observe=observer is not None,
                    guarded=local_steps["active"],
                )

            def commit_block(sweep, job, solved, block_started, block_boundary_start):
                """Account for and commit one solved block (main thread, in block order)."""
                nonlocal maximum, progress, completed, nonconverged, observer, advice_state, anchors_checked
                block, key, prepared_key = job["block"], job["key"], job["prepared_key"]
                solver = solved["solver"]
                workspaces.retain(prepared_key, job["prepared"])
                job["prepared"] = None
                if kernel != "eager":
                    used = solver.get("kernel", "eager")
                    kernel_counts[used] = kernel_counts.get(used, 0) + 1
                core, owned_observed = solved["core"], solved["owned_observed"]
                pending = pending_progress(
                    sweep=sweep,
                    block=block,
                    blocks=len(ordered),
                    solved=solved,
                    progress=progress,
                    nonconverged=nonconverged,
                    nonconvergence_policy=nonconvergence_policy,
                    maximum=maximum,
                    first_exact_sweep=first_exact_sweep,
                    anchors_checked=anchors_checked,
                    local_steps=local_steps,
                    guard_requested=guard_requested,
                    completed=completed,
                    seen=seen,
                    coarse_factor=coarse_factor,
                    advance=advance if native_blocks is not None else None,
                )
                if observer is not None:
                    try:
                        record_update(
                            advice_state,
                            solved,
                            owned_observed,
                            core,
                            job,
                            key,
                            block,
                            shape,
                            block_started,
                            boundary_s,
                            block_boundary_start,
                        )
                    except Exception as error:
                        observer_error(error)
                        advice_state = None
                        observer = None

                admitted()
                if observer is None:
                    commit = store.commit(key, core, pending, owned_observed, exact_mask=solved["exact_mask"])
                else:

                    def prepare(event):
                        observed_at = time.perf_counter()
                        try:
                            observer.prepare(event, deepcopy(advice_state))
                        finally:
                            advice_state["control_s"] += time.perf_counter() - observed_at

                    commit = store.commit(
                        key, core, pending, owned_observed, prepare=prepare, exact_mask=solved["exact_mask"]
                    )
                    if commit["prepare_error"]:
                        observer_error(RuntimeError(commit["prepare_error"]))
                progress, completed = pending, pending["completed_sweeps"]
                maximum, anchors_checked = pending["sweep_max_update"], pending["exact_anchors_on_committed_chunks"]
                nonconverged = pending["nonconverged_solves"]
                if block + 1 == len(ordered):
                    completed_advice()
                    if coarse_factor is not None:
                        coarse_status.update(stage="done", next_block=len(ordered))
                    # Publish the finished sweep while the next one starts from memory.
                    store.flush(wait=on_sweep is not None)
                emit("RUNNING", phase="checkpointed")

            store_lock = threading.Lock()

            worker_slots = itertools.count()

            pool = ThreadPoolExecutor(local_workers, thread_name_prefix="block-solve") if local_workers > 1 else None

            def worker(job):
                slot = getattr(worker_state, "slot", None)
                if slot is None:
                    slot = worker_state.slot = next(worker_slots)
                return solve_block(job, slot)

            finished = None

            def begin_sweep(sweep, begin):
                nonlocal maximum, advice_state, segment_started, segment_prefix, segment_boundary_start, finished
                if not begin:
                    maximum = 0.0
                if observer is not None and (advice_state is None or advice_state["sweep"] != sweep):
                    advice_state = _new_advice(sweep, 0, scientific_sha)
                    segment_started, segment_prefix = time.perf_counter(), 0.0
                    segment_boundary_start = boundary_s
                if coarse_factor is not None:
                    finished = coarse_phase(sweep)
                    if finished is not None:
                        return None
                    if local_step == "auto":
                        local_steps["active"] = bool((progress.get("coarse") or {}).get("local_step_active"))
                return local_steps["active"]

            batches = _BatchExecution(
                chunk=chunk,
                shape=shape,
                ordered=ordered,
                visit=visit,
                local_workers=local_workers,
                pool=pool,
                bounds=bounds,
                exterior_reader=exterior_reader,
                block_rows=block_rows,
                prepare_block=prepare_block,
                solve_block=solve_block,
                commit_block=commit_block,
                stopped=stopped,
                worker=worker,
                boundary_time=lambda: boundary_s,
                corrected=lambda: correction is not None,
                observed=lambda: observer is not None,
            )

            try:
                if first_block == len(ordered):
                    completed_advice()
                if native_plan is not None:
                    if not batches.run_native_plan(
                        native_plan,
                        sweeps,
                        first_sweep,
                        first_block,
                        coupled_mask,
                        colours,
                        begin_sweep,
                        policy_stopped if on_sweep is not None else None,
                    ):
                        return finished if finished is not None else emit("CHECKPOINTED_STOP")
                else:
                    if stopped():
                        return emit("CHECKPOINTED_STOP")
                    if first_block in (0, len(ordered)) and policy_stopped():
                        return emit("CHECKPOINTED_STOP")
                    if first_block == len(ordered):
                        first_sweep, first_block, maximum = first_sweep + 1, 0, 0.0
                    for sweep in range(first_sweep, sweeps + 1):
                        begin = first_block if sweep == first_sweep else 0
                        if begin_sweep(sweep, begin) is None:
                            if finished is None:
                                raise RuntimeError("coarse phase stopped without a terminal status")
                            return finished
                        if colours:
                            for index, (start, end) in enumerate(zip(batch_starts[:-1], batch_starts[1:])):
                                if end <= begin:
                                    continue
                                if stopped():
                                    return emit("CHECKPOINTED_STOP")
                                if local_steps["active"] and index in coupled_batches:
                                    # Different cores of the same colour can share a fibre row or
                                    # eliminated group centre. Their individual step estimates at
                                    # a frozen field omit the cross term. Each solve reads the
                                    # commits of the blocks before it.
                                    batches.guarded_batch(sweep, start, end)
                                    continue
                                if batches.colour_batch(sweep, start, end) == "stop":
                                    return emit("CHECKPOINTED_STOP")
                        else:
                            for block in range(begin, len(ordered)):
                                block_started = time.perf_counter() if observer is not None else None
                                block_boundary_start = boundary_s
                                job = prepare_block(sweep, block, block, gate=True)
                                if isinstance(job, str):
                                    return emit("CHECKPOINTED_STOP")
                                solved = solve_block(job)
                                if stopped():
                                    return emit("CHECKPOINTED_STOP")
                                commit_block(sweep, job, solved, block_started, block_boundary_start)
                                del job, solved
                        if on_sweep is not None and (stopped() or policy_stopped()):
                            return emit("CHECKPOINTED_STOP")
                if verify_final_residual and residual_check["available"] and not verify_checkpoint():
                    return emit("CHECKPOINTED_STOP")
                return emit("SWEEP_BUDGET_REACHED")
            except Exception as error:
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)  # No solve outlives the failure.
                try:
                    status = "RESOURCE_UNAVAILABLE" if isinstance(error, ResourceUnavailable) else "FAILED"
                    emit(status, error=str(error))
                except Exception as reporting_error:
                    error.add_note(f"Could not publish failure status: {reporting_error}")
                raise
            finally:
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)
    finally:
        release_prepared()
        if prefetch is not None:
            prefetch.close()


# Supported cross-package names retain the original callable identities.
restore_advice = _restore_advice
block_order = _block_order
validate_observations = _observations


def solver_profile_sites() -> tuple[tuple[object, str, str], ...]:
    """Live module hooks for the CLI's opt-in, single-process phase profiler.

    Return the owner, attribute and phase label. Instrument the attributes used
    inside the solver so diagnostic runs measure the actual calls.
    """
    import field_solver

    return (
        (field_solver, "_array", "input_validation_transfer"),
        (field_solver, "_norm", "reductions"),
        (sys.modules[__name__], "_numpy", "output_transfer"),
    )
