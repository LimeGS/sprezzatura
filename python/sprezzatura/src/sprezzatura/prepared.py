"""Bridge the scientific NPY recipe to the installed CPU solver.

Only the explicit prepared-data path imports scientific dependencies. Each
invocation reconstructs the operator from verified inputs and checks the
decoded field against the original, unexpanded stencil constraints.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import tempfile
from contextlib import ExitStack, nullcontext
from copy import copy
from dataclasses import asdict, dataclass
from io import StringIO
from itertools import combinations, product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from .problem import SPILL_MIB, _grid_budget, _scalar, edge_rows


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _implementation():
    modules = (
        __name__,
        __package__,
        __package__ + ".problem",
        __package__ + "._constraint_spill",
        __package__ + ".sweeps",
        "winding_field.field_workflow",
        "winding_field.global_residual",
        "field_sources",
        "block_solver",
        "field_solver",
        "constraint_templates",
        "field_constraints",
    )
    return {name: _digest(importlib.import_module(name).__file__) for name in modules}


def _confirm_inputs(path, config):
    sources = [
        *config["observations"].values(),
        *(config[k] for k in ("constraints", "fixed") if k in config),
    ]
    if _digest(path) != config["config_sha256"] or any(
        _digest(src["path"]) != src["sha256"] for src in sources
    ):
        raise ValueError("recipe or prepared input changed during solve")


_MAX_STENCIL_TERMS = 65536


def _stencils(rows, max_rows, *, spill=False):
    """Eliminate weighted means by pair differences, never by clipping a group."""
    if rows is None:
        return
    import numpy as np

    from ._constraint_spill import SpillConstraints

    matrix = None if isinstance(rows, SpillConstraints) else rows.matrix
    # Core already maps dense group IDs to weighted source rows in CSR order.
    # Count the pairs before allocating even a single group's index tuple.
    members = rows.members
    pending = _storage(members.shape[0], bool, spill)
    pending.fill(False)
    count = 0
    for group, weight in zip(rows.groups, rows.weights, strict=True):
        if not weight:
            continue
        if group < 0:
            count += 1
        elif not pending[group]:
            pending[group] = True
            start, end = members.indptr[group : group + 2]
            size = np.count_nonzero(members.data[start:end])
            count += size * (size - 1) // 2
        if count > max_rows:
            raise ValueError(
                f"expanded constraint row budget exceeded: at least {count} > {max_rows}"
            )

    def terms(i):
        if matrix is None:
            yield from rows.terms(i)
            return
        start, end = matrix.indptr[i : i + 2]
        for k, c in zip(matrix.indices[start:end], matrix.data[start:end], strict=True):
            yield int(k), float(c)

    def contrast(i, j):
        if not spill or (matrix is not None and not matrix.has_canonical_format):
            coeff = dict(terms(i))
            for k, c in terms(j):
                coeff[k] = coeff.get(k, 0.0) - c
            yield from coeff.items()
            return

        # WFROWS1 retains left-row order followed by right-only columns.
        # Two forward scans avoid a dictionary as large as the union even
        # when almost all shared columns cancel.
        for source, other, right_only in ((i, j, False), (j, i, True)):
            opposite = terms(other)
            entry = next(opposite, None)
            for k, c in terms(source):
                while entry is not None and entry[0] < k:
                    entry = next(opposite, None)
                if entry is not None and entry[0] == k:
                    if not right_only:
                        yield k, c - entry[1]
                else:
                    yield k, -c if right_only else c

    def encode(weight, target, coefficients):
        entries = StringIO()
        width = 0
        for k, c in coefficients:
            if not c:
                continue
            if width >= _MAX_STENCIL_TERMS:
                raise ValueError("unsupported constraint width or weight")
            entries.write(f" {k} {_scalar(c):.17g}")
            width += 1
        if not width:
            if target:
                raise ValueError(
                    "constant nonzero constraint cannot be encoded losslessly"
                )
            return None
        if _scalar(weight) <= 0:
            raise ValueError("unsupported constraint width or weight")
        return (
            width,
            f"{weight:.17g} {_scalar(target):.17g} {width}{entries.getvalue()}",
        )

    for i, group in enumerate(rows.groups):
        if group < 0 and rows.weights[i]:
            record = encode(float(rows.weights[i]), float(rows.targets[i]), terms(i))
            if record:
                yield record
    if not len(pending):
        return

    # Preserve the first positive-weight encounter order, which can differ
    # from numeric group order. CSR columns are the original row positions.
    for group, weight in zip(rows.groups, rows.weights, strict=True):
        if group < 0 or not weight or not pending[group]:
            continue
        pending[group] = False
        start, end = members.indptr[group : group + 2]
        indices = tuple(int(i) for i in members.indices[start:end] if rows.weights[i])
        total = math.fsum(float(rows.weights[i]) for i in indices)
        for i, j in combinations(indices, 2):
            low, high = sorted((float(rows.weights[i]), float(rows.weights[j])))
            weight = low * (high / total)
            record = encode(
                weight, float(rows.targets[i]) - float(rows.targets[j]), contrast(i, j)
            )
            if record:
                yield record


_CROP_NODES = 8192


def _batches(shape, spill):
    """Partition C order. Only one axis can be partial after the leading singleton axes."""
    step = [1, 1, 1]
    budget = _CROP_NODES if spill else math.prod(shape)
    for axis in (2, 1, 0):
        step[axis] = min(budget, shape[axis])
        budget = max(1, budget // step[axis])
    first = 0
    for lo in product(*(range(0, n, k) for n, k in zip(shape, step, strict=True))):
        hi = tuple(min(a + k, n) for a, k, n in zip(lo, step, shape, strict=True))
        count = math.prod(b - a for a, b in zip(lo, hi, strict=True))
        yield first, count, lo, hi
        first += count


def _anchors(fixed, shape, spill):
    import numpy as np

    if fixed is None:
        yield 0, 0.0
        return
    for first, _, lo, hi in _batches(shape, spill):
        data = fixed(lo, hi).ravel()
        for i in np.flatnonzero(np.isfinite(data)):
            yield first + int(i), float(data[i])


def _storage(count, dtype, spill):
    import numpy as np

    if not spill or not count:
        return np.empty(count, dtype=dtype)
    # On POSIX the mapping owns the unlinked temporary file after close.
    with tempfile.TemporaryFile() as file:
        # Allocate the backing store before mmap writes so an exhausted
        # temporary volume raises OSError instead of faulting the process.
        remaining = count * np.dtype(dtype).itemsize
        zeros = bytes(min(remaining, 65536))
        while remaining:
            remaining -= file.write(zeros[:remaining])
        file.flush()
        return np.memmap(file, dtype=dtype, mode="r+", shape=count)


def _observations(stream, loader, shape, spacing, spill):
    observed = _storage(math.prod(shape), bool, spill)
    for first, count, lo, hi in _batches(shape, spill):
        # A full suffix after the split axis keeps the interior at the
        # beginning of the crop, followed by any forward neighbours.
        high = tuple(min(n, b + 1) for n, b in zip(shape, hi, strict=True))
        target, weights, mask, _ = loader(lo, high)
        observed[first : first + count] = mask.ravel()[:count]
        for line in edge_rows(
            shape,
            target.reshape(-1, 3).astype(float),
            weights.ravel().astype(float),
            spacing,
            first=first,
            count=count,
            storage_shape=weights.shape,
        ):
            stream.write((line + "\n").encode("ascii"))
    return observed.reshape(shape)


def _byte_cap(spill):
    return (SPILL_MIB if spill else 24) << 20


def _admit_constraints(stream, spill):
    """Bound both the archive payload and Core's expanded 64-bit row inputs."""
    import numpy as np

    from ._constraint_spill import BoundedArchive, map_payload

    expected = {"nodes", "coefficients", "shape_zyx", "weights", "targets", "groups"}
    cap = _byte_cap(spill)
    shapes = {}
    headers = {}
    arrays = {}
    try:
        with ZipFile(BoundedArchive(stream)) as archive:
            members = archive.infolist()
            if len(members) != len(expected) or set(archive.namelist()) != {
                name + ".npy" for name in expected
            }:
                raise ValueError("expected six constraint NPZ members")
            if sum(info.file_size for info in members) > cap:
                raise ValueError("constraint NPZ exceeds uncompressed byte budget")
            for info in members:
                if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
                    raise ValueError("unsupported constraint NPZ compression")
                with archive.open(info) as src:
                    version = np.lib.format.read_magic(src)
                    if version not in ((1, 0), (2, 0)):
                        raise ValueError("unsupported constraint NPZ header")
                    # NumPy checks its header limit only after requesting the
                    # declared byte count from the decompressor.
                    offset = src.tell()
                    if int.from_bytes(src.read(2 * version[0]), "little") > 10000:
                        raise ValueError("oversized constraint NPZ header")
                    src.seek(offset)
                    if version == (1, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_1_0(src)
                    else:
                        shape, fortran, dtype = np.lib.format.read_array_header_2_0(src)
                    if (
                        dtype.kind not in "iuf"
                        or any(type(n) is not int or n < 0 for n in shape)
                        or src.tell() + math.prod(shape) * dtype.itemsize
                        != info.file_size
                    ):
                        raise ValueError("invalid constraint NPZ array")
                    name = info.filename.removesuffix(".npy")
                    shapes[name] = shape
                    headers[name] = (info, src.tell(), shape, fortran, dtype)
            nodes = shapes["nodes"]
            if (
                len(nodes) != 2
                or not nodes[1]
                or shapes["coefficients"] != nodes
                or shapes["shape_zyx"] != (3,)
                or shapes["groups"] != (nodes[0],)
                or any(
                    shapes[key] not in ((), (1,), (nodes[0],))
                    for key in ("weights", "targets")
                )
            ):
                raise ValueError("invalid constraint NPZ dimensions")
            # Admit up to two native rows of raw slots, allowing cancellation before
            # the 65,536-term output limit without unbounded per-row validation.
            if spill and nodes[1] > 131072:
                raise ValueError("constraint NPZ exceeds raw slot limit")
            # Core broadcasts weights and targets and normalizes all six inputs.
            if 8 * (2 * math.prod(nodes) + 3 * nodes[0] + 3) > cap:
                raise ValueError("constraint NPZ exceeds normalized byte budget")
            if spill:
                for name, (info, start, shape, fortran, dtype) in headers.items():
                    with archive.open(info) as src:
                        src.seek(start)
                        arrays[name] = map_payload(src, shape, fortran, dtype)
    except BadZipFile as exc:
        raise ValueError("invalid constraint NPZ") from exc
    stream.seek(0)
    return arrays


def _load(config, spill):
    import numpy as np
    from field_sources import NpyFixedValues, NpyObservations

    solver = config["solver"]
    execution = config["execution"]
    if (
        solver["device"] != "cpu"
        or solver["dtype"] != "float64"
        or solver.get("preconditioner", "jacobi") not in ("jacobi", "amg")
        or solver.get("kernel", "eager") != "eager"
    ):
        raise ValueError("native requires CPU float64 Jacobi or AMG and eager input")
    if (
        "order" in config
        or execution.get("field_advice")
        or execution.get("max_bytes") is not None
        or execution.get("reserve_bytes")
    ):
        raise ValueError(
            "native cannot honor a custom block order, advice or legacy resource limits"
        )
    shape = tuple(config["grid"]["shape_zyx"])
    _grid_budget(shape, spill)
    inputs = config["observations"]
    loader = NpyObservations(
        *(inputs[k]["path"] for k in ("target", "weights", "observed")),
        {k: v["sha256"] for k, v in inputs.items()},
    )
    if loader.shape != shape:
        raise ValueError("prepared observations/grid shape differs")
    fixed = None
    if "fixed" in config:
        entry = config["fixed"]
        fixed = NpyFixedValues(entry["path"], entry["sha256"], shape)
        if next(_anchors(fixed, shape, spill), None) is None:
            fixed = None
    constraints = None
    if "constraints" in config:
        from constraint_templates import StencilConstraints

        entry = config["constraints"]
        with Path(entry["path"]).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError("constraint source hash differs")
            arrays = _admit_constraints(src, spill)
            if spill:
                from ._constraint_spill import SpillConstraints

                constraints = SpillConstraints(
                    arrays, shape, _grid_budget(shape, spill)[1]
                )
            else:
                constraints = StencilConstraints.load(src)
        if constraints.shape != shape:
            raise ValueError("constraint/grid shape differs")
    if (
        fixed is None
        and constraints is not None
        and constraints.constant_gauge(np.dtype(np.float64))
    ):
        # An absolute stencil is the gauge. Explicit NaNs suppress the
        # independent verifier's implicit pin at the origin.
        def unpinned(lo, hi):
            return np.full(np.subtract(hi, lo), np.nan)

        fixed = unpinned
    return shape, loader, fixed, constraints


def _write(stream, inputs, spacing, spill):
    shape, loader, fixed, constraints = inputs
    lo = (0, 0, 0)
    edges, available = _grid_budget(shape, spill)
    byte_cap = _byte_cap(spill)
    remaining = 2 * available

    def exterior(_):
        raise ValueError("unexpected exterior read on full grid")

    from ._constraint_spill import SpillConstraints

    rows = constraints
    if rows is not None and not isinstance(rows, SpillConstraints):
        rows = constraints.restrict(lo, shape, exterior)
    count = 0
    with tempfile.TemporaryFile() as extra:
        for width, line in _stencils(rows, available, spill=spill):
            remaining -= width
            if remaining < 0:
                raise ValueError("prepared term budget exceeded")
            extra.write((line + "\n").encode("ascii"))
            count += 1
            if extra.tell() > byte_cap:
                raise ValueError("prepared constraint byte limit exceeded")
        # Release the full-grid CSR and diagonal before processing NPY crops.
        del rows
        anchors = sum(1 for _ in _anchors(fixed, shape, spill))
        stream.write(
            f"WFROWS1 {shape[0]} {shape[1]} {shape[2]} {anchors} {edges + count}\n".encode(
                "ascii"
            )
        )
        for i, value in _anchors(fixed, shape, spill):
            stream.write(f"{i} {value:.17g}\n".encode("ascii"))
        observed = _observations(stream, loader, shape, spacing, spill)
        if stream.tell() + extra.tell() > byte_cap:
            raise ValueError("prepared input byte limit exceeded")
        extra.seek(0)
        while chunk := extra.read(65536):
            stream.write(chunk)
    stream.flush()
    return observed


def _publish_array(path, values, read_only):
    import numpy as np

    with tempfile.NamedTemporaryFile(dir=None if read_only else path.parent) as temp:
        np.save(temp.file, values, allow_pickle=False)
        temp.flush()
        sha = _digest(temp.name)
        if not read_only:
            os.fsync(temp.fileno())
            try:
                os.link(temp.name, path)
            except FileExistsError:
                pass
        if path.is_symlink() or _digest(path) != sha:
            raise ValueError("stored generation product differs")
        return {"path": str(path), "sha256": sha}


_FIELD_BATCH_BYTES = 65536


def _decode_report(stream, values, compare):
    """Decode the native writer's flat, final field array in bounded batches."""
    import numpy as np

    from . import EngineError, _number, _unique

    prefix, marker, _ = stream.read(4096).partition(b',"field":[')
    if not marker:
        raise ValueError("missing native field")
    header = json.loads(prefix + b',"field":null}', object_pairs_hook=_unique)
    del header["field"]
    start = len(prefix) + len(marker)
    end = stream.seek(0, os.SEEK_END) - 3
    if end <= start:
        raise ValueError("empty native field")
    stream.seek(end)
    if stream.read(3) != b"]}\n":
        raise ValueError("invalid native field terminator")
    stream.seek(start)
    count = 0
    while stream.tell() < end:
        raw = stream.read(min(end - stream.tell(), _FIELD_BATCH_BYTES))
        if stream.tell() < end:
            # Leave the (possibly partial) last number for the next batch.
            raw, comma, tail = raw.rpartition(b",")
            if not comma:
                raise ValueError("oversized native field token")
            stream.seek(-len(tail), os.SEEK_CUR)
        batch = json.loads(b"[" + raw + b"]")
        stop = count + len(batch)
        if not batch or stop > len(values) or not all(map(_number, batch)):
            raise ValueError("invalid native field")
        if compare:
            if not np.array_equal(values[count:stop], batch):
                raise EngineError("native generation advanced during verification")
        else:
            values[count:stop] = batch
        count = stop
    if count != len(values):
        raise ValueError("native field length differs from plan")
    return header


def _spilled_receipt(session, action, values, iterations=None, *, seed_path=None):
    from . import EngineError, SchwarzPlan, _ReportSummary, _SchwarzSummary

    args = ()
    if action in ("solve", "resume-to"):
        args = (session._budget(iterations),)

    if action == "seed":
        args = (os.fspath(seed_path),)

    def read(stream):
        return _decode_report(stream, values, action == "snapshot")

    with session._unmanaged_writer() if args else nullcontext(()) as fds:
        data = session._request(action, *args, reader=read, pass_fds=fds)
    summary = (
        _SchwarzSummary if isinstance(session.plan, SchwarzPlan) else _ReportSummary
    )
    try:
        if action == "snapshot":
            generation = data.pop("generation_sha256")
            if not re.fullmatch("[0-9a-f]{64}", generation):
                raise ValueError("invalid generation digest")
        result = asdict(summary(**data))
        if action == "snapshot":
            result["generation_sha256"] = generation
        return result
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise EngineError("invalid or incompatible engine receipt") from exc


def _initialize(session, encoded, field, initial=None):
    """Publish the prepared identity with a complete, resumable generation zero."""
    from .sweeps import _publish

    root = session._workspace.parent
    if os.path.lexists(root):
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".prepared-init-") as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir(mode=0o700)
        with (stage / "native-source.json").open("xb") as dst:
            dst.write(encoded)
            dst.flush()
            os.fsync(dst.fileno())
        seed = copy(session)
        seed._workspace = stage / "state"
        if initial is not None:
            import numpy as np

            with tempfile.NamedTemporaryFile(dir=tmp) as warm:
                warm.write(f"WFSEED1 {session.plan.problem_sha256}\n".encode("ascii"))
                warm.flush()
                np.asarray(initial, dtype="<f8").tofile(warm.file)
                if field is None:
                    with seed._unmanaged_writer() as fds:
                        report = vars(
                            seed._execute("seed", warm.name, pass_fds=fds)
                        ).copy()
                else:
                    report = _spilled_receipt(seed, "seed", field, seed_path=warm.name)
        elif field is None:
            report = vars(seed.solve(0)).copy()
        else:
            report = _spilled_receipt(seed, "solve", field, 0)
        _sync(stage)
        _publish(stage, root)
        return report


@dataclass(frozen=True)
class PreparedRun:
    """Build, resume and verify resident or spilled sessions with libsprezzatura.

    Solver controls belong to the native recipe. Budgets are absolute.
    """

    config: str | Path
    workspace: str | Path

    def execute(self, action: str, iterations: int | None = None) -> dict:
        from . import commands
        from .science import _confirm, _directory, _receipt

        if action not in ("build", "resume", "verify"):
            raise ValueError("unknown prepared action")
        if action == "verify":
            if iterations is not None:
                raise ValueError("verification takes no budget")
        elif type(iterations) is not int or not 0 <= iterations <= 1_000_000:
            raise ValueError("provide an absolute iteration budget in [0,1000000]")
        workspace = _directory(self.workspace)
        config = Path(self.config).expanduser().resolve(strict=True)
        if action == "build":
            return _receipt(
                commands.prepared_build(
                    config=config, output=workspace, iterations=iterations
                )
            )
        _confirm(config, workspace)
        if action == "resume":
            return _receipt(
                commands.prepared_resume(output=workspace, iterations=iterations)
            )
        return _receipt(commands.prepared_verify(output=workspace))


@dataclass(frozen=True)
class _HistoricalPreparedRun:
    """An opt-in CPU run bound to a winding-field-run-v1 recipe.

    Native budgets are absolute. Local sweep/halo settings in the recipe
    belong to the Python reference. Its rtol is checked independently.
    """

    config: str | Path
    workspace: str | Path
    block_size: int | None = None
    coarse_factor: int | None = None
    workers: int = 1
    spill_rows: bool = False
    executable: str | Path = "sprezzatura-native"

    def execute(self, action: str, iterations: int | None = None) -> dict:
        return self._execute(action, iterations)

    def _execute(self, action, iterations, *, initial=None, problem_path=None) -> dict:
        from . import EngineError, Session

        if action not in ("build", "resume", "verify"):
            raise ValueError("unknown prepared action")
        if action == "verify":
            if iterations is not None:
                raise ValueError("verification takes no budget")
        elif type(iterations) is not int or not 0 <= iterations <= 1_000_000:
            raise ValueError("provide --native-iterations in [0,1000000]")
        try:
            import numpy as np
            from winding_field.field_workflow import load_run_config
            from winding_field.global_residual import verify
        except ImportError as exc:
            raise EngineError(
                "install the matching scientific core and CLI distributions"
            ) from exc
        config = load_run_config(self.config)
        raw = Path(self.config).read_bytes()
        if (
            hashlib.sha256(raw).hexdigest() != config["config_sha256"]
            or json.loads(raw).get("schema") != "winding-field-run-v1"
        ):
            raise ValueError("provide the original prepared JSON recipe")
        if config["solver"].get("preconditioner") == "amg" and (
            self.spill_rows
            or self.block_size is not None
            or self.coarse_factor is not None
            or self.workers != 1
            or math.prod(config["grid"]["shape_zyx"]) > 8192
        ):
            raise ValueError("native AMG requires resident PCG with at most 8192 nodes")
        root = Path(self.workspace).absolute()
        if root.is_symlink() or (root / "state").is_symlink():
            raise ValueError("refusing symlinked workspace")
        inputs = _load(config, self.spill_rows)
        shape, loader, fixed, rows = inputs
        spacing = tuple(map(float, config["grid"]["spacing_xyz"]))
        identity_file = root / "native-source.json"
        with ExitStack() as resources:
            stream = (
                resources.enter_context(tempfile.NamedTemporaryFile())
                if problem_path is None
                else resources.enter_context(problem_path.open("xb"))
            )
            observed = _write(stream, inputs, spacing, self.spill_rows)
            if problem_path is not None:
                os.fsync(stream.fileno())
            session = Session(
                stream.name,
                root / "state",
                backend="cpu",
                executable=self.executable,
                block_size=self.block_size,
                workers=self.workers,
                coarse_factor=self.coarse_factor,
                spill_rows=self.spill_rows,
                amg=config["solver"].get("preconditioner") == "amg",
            )
            identity = {
                "config_sha256": config["config_sha256"],
                "binary_sha256": session.binary_sha256,
                "implementation_sha256": _implementation(),
                "plan": asdict(session.plan),
            }
            encoded = (
                json.dumps(identity, sort_keys=True, allow_nan=False) + "\n"
            ).encode()
            field = (
                _storage(math.prod(shape), np.float64, True)
                if self.spill_rows
                else None
            )
            if action == "build":
                report = _initialize(session, encoded, field, initial)
            elif (
                identity_file.is_symlink()
                or not identity_file.is_file()
                or identity_file.stat().st_size != len(encoded)
                or identity_file.read_bytes() != encoded
            ):
                raise ValueError(
                    "native source, implementation, binary or plan changed"
                )
            if action != "build" or iterations:
                if self.spill_rows:
                    command = "verify" if action == "verify" else "resume-to"
                    report = _spilled_receipt(session, command, field, iterations)
                else:
                    if action == "verify":
                        receipt = session.verify()
                    elif iterations is not None:
                        receipt = session.extend_budget(iterations)
                    else:
                        raise ValueError("missing iteration budget")
                    report = vars(receipt).copy()
            if not self.spill_rows:
                field = report.pop("field")
            # Keep CURRENT stable across the independent residual and both
            # immutable publications. Native writers require LOCK_EX on state.
            import fcntl

            fd = os.open(root / "state", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            resources.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise EngineError("native generation is being updated") from exc
            if self.spill_rows:
                result = _spilled_receipt(session, "snapshot", field)
                if field is None:
                    raise EngineError("missing spill storage")
                values = field.reshape(shape)
            else:
                result = vars(session.snapshot()).copy()
                snapshot = result.pop("field")
                if snapshot != field:
                    raise EngineError("native generation advanced during verification")
                values = np.array(snapshot, dtype=np.float64).reshape(shape)
            if result != report | {"generation_sha256": result["generation_sha256"]}:
                raise EngineError("native generation advanced during verification")

            if initial is not None:
                if result["iterations"] != 0 or initial.shape != shape:
                    raise EngineError("invalid seeded cursor or dimensions")
                for _, _, lo, hi in _batches(shape, self.spill_rows):
                    region = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
                    if not np.array_equal(values[region], initial[region]):
                        raise EngineError("seeded field differs from source")

            def read(lo, hi):
                return values[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))]

            from ._constraint_spill import SpillConstraints

            chunk = config["execution"]["chunk"]
            normal = None
            if isinstance(rows, SpillConstraints):
                normal = rows.verifier(values, _anchors(fixed, shape, True), chunk)
            check = verify(
                shape,
                chunk,
                spacing,
                read,
                loader,
                fixed=fixed,
                constraints=rows.restrict if rows and normal is None else None,
                constraint_normal=normal,
                rtol=config["solver"]["rtol"],
            )
            if not math.isfinite(check["residual_l2"]) or not math.isfinite(
                check["rhs_l2"]
            ):
                raise EngineError("nonfinite independent residual")
            _confirm_inputs(self.config, config)
            if _implementation() != identity["implementation_sha256"]:
                raise ValueError("implementation changed during solve")
            result.update(
                identity,
                verification=check,
                geometry={
                    **config["grid"],
                    **{
                        k: config[k]
                        for k in ("frame", "voxel_um", "sheet_step", "calibration")
                    },
                },
            )
            if result["converged"] and not check["global_converged"]:
                raise EngineError("native convergence rejected by global residual")
            if result["converged"]:
                # Downstream readers use only an immutable, verified generation.
                prefix = root / result["generation_sha256"]
                read_only = action == "verify"
                mask = _publish_array(
                    prefix.with_suffix(".mask.npy"), observed, read_only
                )
                field = _publish_array(prefix.with_suffix(".npy"), values, read_only)
                if not read_only:
                    _sync(root)
                result["field"] = {"kind": "npy", **field, "mask": mask}
            return result
