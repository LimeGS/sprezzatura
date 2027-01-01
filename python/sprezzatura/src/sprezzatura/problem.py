"""Convert full-support XYZ gradient samples on a ZYX grid into prepared rows."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from collections.abc import Sequence, Sized
from dataclasses import dataclass
from pathlib import Path

XYZ = tuple[float, float, float]

# Keep these admission ceilings in lockstep with wf/prepared.hpp. The native
# reader checks each independently, including aggregate term and byte counts.
SPILL_NODES = 256**3
SPILL_ROWS = 4 * SPILL_NODES
SPILL_TERMS = 2 * SPILL_ROWS
SPILL_MIB = 8704


def _scalar(x: float) -> float:
    if isinstance(x, bool) or not isinstance(x, (float, int)):
        raise TypeError("expected a real scalar")
    try:
        value = float(x)
    except OverflowError as exc:
        raise ValueError("expected a finite scalar") from exc
    if not math.isfinite(value):
        raise ValueError("expected a finite scalar")
    if 0 < abs(value) < sys.float_info.min:
        raise ValueError("subnormal observation")
    return value


def _mean(a: float, b: float) -> float:
    total = a + b
    # Halving each near-minimum normal first can erase a nonzero difference.
    mean = total * 0.5 if math.isfinite(total) else a * 0.5 + b * 0.5
    if mean == 0 and a != -b:
        raise ValueError("unrepresentable observation mean")
    return _scalar(mean)


def _index(i: int, n: int) -> int:
    if type(i) is not int or not 0 <= i < n:
        raise ValueError("index outside prepared grid")
    return i


def _grid_budget(shape: tuple[int, ...], spill: bool) -> tuple[int, int]:
    """Count WFROWS1 forward edges and remaining rows before opening samples."""
    if len(shape) != 3 or any(type(axis) is not int or axis < 1 for axis in shape):
        raise ValueError("expected positive ZYX dimensions")
    nodes = math.prod(shape)
    node_cap, row_cap = (SPILL_NODES, SPILL_ROWS) if spill else (65536, 131072)
    if nodes > node_cap:
        raise ValueError(f"native node limit exceeded: {nodes} > {node_cap}")
    edges = sum(nodes - nodes // axis for axis in shape)
    if edges > row_cap:
        raise ValueError(f"prepared edge row budget exceeded: {edges} > {row_cap}")
    return edges, row_cap - edges


@dataclass(frozen=True)
class FieldProblem:
    """Immutable full-support observations, in flattened ZYX order."""

    shape_zyx: tuple[int, int, int]
    spacing_xyz_um: XYZ
    gradients_xyz: tuple[XYZ, ...]
    weights: tuple[float, ...]
    anchors: tuple[tuple[int, float], ...]
    pairs: tuple[tuple[int, int, float], ...] = ()

    def __post_init__(self) -> None:
        shape = tuple(self.shape_zyx)
        _, available = _grid_budget(shape, False)
        n = math.prod(shape)
        if len(self.gradients_xyz) != n or len(self.weights) != n:
            raise ValueError("invalid sample count")
        spacing = tuple(map(_scalar, self.spacing_xyz_um))
        if len(spacing) != 3 or min(spacing) <= 0:
            raise ValueError("invalid XYZ spacing")
        gradients = tuple(tuple(map(_scalar, g)) for g in self.gradients_xyz)
        if any(len(g) != 3 for g in gradients):
            raise ValueError("expected XYZ gradient triples")
        weights = tuple(map(_scalar, self.weights))
        if min(weights) <= 0:
            raise ValueError("full-support weights must be positive")
        anchors = tuple(
            sorted((_index(i, n), _scalar(value)) for i, value in self.anchors)
        )
        if not anchors or len(dict(anchors)) != len(anchors):
            raise ValueError("at least one hard anchor and unique indices required")
        pairs = tuple(
            (_index(i, n), _index(j, n), _scalar(w)) for i, j, w in self.pairs
        )
        if any(i == j or w <= 0 for i, j, w in pairs):
            raise ValueError("pairs require distinct nodes and positive weights")
        if len(pairs) > available:
            raise ValueError("prepared row limit exceeded")
        for name, value in (
            ("shape_zyx", shape),
            ("spacing_xyz_um", spacing),
            ("gradients_xyz", gradients),
            ("weights", weights),
            ("anchors", anchors),
            ("pairs", pairs),
        ):
            object.__setattr__(self, name, value)

    @classmethod
    def from_observations(
        cls,
        gradients_xyz: Sequence[XYZ],
        weights: Sequence[float],
        *,
        shape_zyx: tuple[int, int, int],
        spacing_xyz_um: XYZ,
        anchors: Sequence[tuple[int, float]],
        pairs: Sequence[tuple[int, int, float]] = (),
    ) -> FieldProblem:
        # Sequences can be backed by large or remote arrays. Reject an
        # impossible request before materializing even the first sample.
        _, available = _grid_budget(shape_zyx, False)
        if isinstance(pairs, Sized) and len(pairs) > available:
            raise ValueError("prepared row limit exceeded")
        return cls(
            shape_zyx,
            spacing_xyz_um,
            tuple(gradients_xyz),
            tuple(weights),
            tuple(anchors),
            tuple(pairs),
        )

    def prepared(self) -> bytes:
        """Emit FP64 row values in turns. Keep duplicate pair observations."""
        nz, ny, nx = self.shape_zyx
        edges, _ = _grid_budget(self.shape_zyx, False)
        count = edges + len(self.pairs)
        parts = [f"WFROWS1 {nz} {ny} {nx} {len(self.anchors)} {count}\n".encode("ascii")]
        if self.anchors:
            parts.append(
                "".join(f"{i} {v:.17g}\n" for i, v in self.anchors).encode("ascii")
            )
        parts.extend(
            _edge_bytes_chunks(
                self.shape_zyx,
                self.gradients_xyz,
                self.weights,
                self.spacing_xyz_um,
                validated=True,
            )
        )
        if self.pairs:
            parts.append(
                "".join(
                    f"{w:.17g} 0 2 {i} 1 {j} -1\n" for i, j, w in self.pairs
                ).encode("ascii")
            )
        return b"".join(parts)

    def write(self, path: str | Path) -> Path:
        """Publish a complete prepared input at a new path without replacing an existing run."""
        target = Path(path)
        with tempfile.NamedTemporaryFile(dir=target.parent) as staged:
            staged.write(self.prepared())
            staged.flush()
            os.fsync(staged.fileno())
            os.link(staged.name, target)
        return target


_EDGE_CHUNK_SIZE = 8192


def _numpy():
    try:
        import numpy as np
    except ImportError:
        return None
    return np


def _vec_mean(np, a, b, min_normal: float):
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        total = a + b
        finite_total = np.isfinite(total)
        if finite_total.all():
            mean = total * 0.5
        else:
            mean = np.where(finite_total, total * 0.5, a * 0.5 + b * 0.5)
    if np.any((mean == 0.0) & (a != -b)):
        raise ValueError("unrepresentable observation mean")
    if not np.isfinite(mean).all():
        raise ValueError("expected a finite scalar")
    abs_mean = np.abs(mean)
    if np.any((abs_mean > 0.0) & (abs_mean < min_normal)):
        raise ValueError("subnormal observation")
    return mean


def _edge_arrays_numpy(
    np,
    shape,
    gradients,
    weights,
    spacing,
    *,
    first: int = 0,
    count: int | None = None,
    storage_shape=None,
    validated: bool = False,
):
    n = len(gradients) if count is None else count
    if n <= 0:
        return None
    if validated:
        g = np.asarray(gradients, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        sp = np.asarray(spacing, dtype=np.float64)
    else:
        try:
            g = np.asarray(gradients)
            w = np.asarray(weights)
            sp = np.asarray(spacing)
        except (TypeError, ValueError):
            return False
        if (
            g.ndim != 2
            or g.shape[1] != 3
            or g.dtype.kind not in ("f", "i", "u")
            or w.ndim != 1
            or w.dtype.kind not in ("f", "i", "u")
            or sp.shape != (3,)
            or sp.dtype.kind not in ("f", "i", "u")
        ):
            return False
        g = g.astype(np.float64, copy=False)
        w = w.astype(np.float64, copy=False)
        sp = sp.astype(np.float64, copy=False)

    nz, ny, nx = shape
    _, sy, sx = storage_shape or shape

    local_idx = np.arange(n, dtype=np.int64)
    global_idx = local_idx + first
    x = global_idx % nx
    q = global_idx // nx
    y = q % ny
    z = (q // ny) % nz

    mask = np.empty((n, 3), dtype=np.bool_)
    mask[:, 0] = x < nx - 1
    mask[:, 1] = y < ny - 1
    mask[:, 2] = z < nz - 1

    src_local, axes = np.nonzero(mask)
    if src_local.size == 0:
        return None

    offsets = np.array((1, sx, sx * sy), dtype=np.int64)
    strides = np.array((1, nx, nx * ny), dtype=np.int64)
    dst_local = src_local + offsets[axes]
    src_global = src_local + first
    dst_global = src_global + strides[axes]

    min_normal = sys.float_info.min
    edge_weight = _vec_mean(np, w[src_local], w[dst_local], min_normal)
    edge_mean = _vec_mean(np, g[src_local, axes], g[dst_local, axes], min_normal)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        edge_target = edge_mean * sp[axes]
    if not np.isfinite(edge_target).all():
        raise ValueError("expected a finite scalar")
    abs_target = np.abs(edge_target)
    if np.any((abs_target > 0.0) & (abs_target < min_normal)):
        raise ValueError("subnormal observation")
    if np.any((edge_mean != 0.0) & (edge_target == 0.0)):
        raise ValueError("unrepresentable observation")

    return edge_weight, edge_target, src_global, dst_global


def _edge_rows_python(
    shape, gradients, weights, spacing, *, first=0, count=None, storage_shape=None
):
    nz, ny, nx = shape
    _, sy, sx = storage_shape or shape
    n = len(gradients) if count is None else count
    if n <= 0:
        return

    isfinite = math.isfinite
    min_normal = sys.float_info.min
    x_end = nx - 1
    y_end = ny - 1
    z_end = nz - 1
    stride_y = nx
    stride_z = nx * ny
    offset_y = sx
    offset_z = sx * sy
    sp0 = spacing[0]
    sp1 = spacing[1]
    sp2 = spacing[2]

    x = first % nx
    q = first // nx
    y = q % ny
    z = (q // ny) % nz

    def _validated_mean(a: float, b: float) -> float:
        total = a + b
        mean = total * 0.5 if isfinite(total) else a * 0.5 + b * 0.5
        if mean == 0 and a != -b:
            raise ValueError("unrepresentable observation mean")
        if type(mean) is not float:
            return _scalar(mean)
        if not isfinite(mean):
            raise ValueError("expected a finite scalar")
        if 0.0 < abs(mean) < min_normal:
            raise ValueError("subnormal observation")
        return mean

    def _validated_target(mean: float, sp: float) -> float:
        target = mean * sp
        if type(target) is not float:
            target = _scalar(target)
        else:
            if not isfinite(target):
                raise ValueError("expected a finite scalar")
            if 0.0 < abs(target) < min_normal:
                raise ValueError("subnormal observation")
        if mean != 0 and target == 0:
            raise ValueError("unrepresentable observation")
        return target

    for local in range(n):
        i = first + local
        gradient = gradients[local]
        w_local = weights[local]
        if x < x_end:
            other = local + 1
            weight = _validated_mean(w_local, weights[other])
            mean = _validated_mean(gradient[0], gradients[other][0])
            target = _validated_target(mean, sp0)
            yield f"{weight:.17g} {target:.17g} 2 {i} -1 {i + 1} 1"
        if y < y_end:
            other = local + offset_y
            weight = _validated_mean(w_local, weights[other])
            mean = _validated_mean(gradient[1], gradients[other][1])
            target = _validated_target(mean, sp1)
            yield f"{weight:.17g} {target:.17g} 2 {i} -1 {i + stride_y} 1"
        if z < z_end:
            other = local + offset_z
            weight = _validated_mean(w_local, weights[other])
            mean = _validated_mean(gradient[2], gradients[other][2])
            target = _validated_target(mean, sp2)
            yield f"{weight:.17g} {target:.17g} 2 {i} -1 {i + stride_z} 1"
        x += 1
        if x == nx:
            x = 0
            y += 1
            if y == ny:
                y = 0
                z += 1
                if z == nz:
                    z = 0


_EDGE_BYTES_ROW = b"%.17g %.17g 2 %d -1 %d 1\n"
_EDGE_STR_ROW = "%.17g %.17g 2 %d -1 %d 1\n"


def _interleave_chunk(edge_weight, edge_target, src_global, dst_global, start, stop):
    k = stop - start
    flat = [None] * (k * 4)
    flat[0::4] = edge_weight[start:stop].tolist()
    flat[1::4] = edge_target[start:stop].tolist()
    flat[2::4] = src_global[start:stop].tolist()
    flat[3::4] = dst_global[start:stop].tolist()
    return k, tuple(flat)


def _edge_bytes_chunks(
    shape,
    gradients,
    weights,
    spacing,
    *,
    first: int = 0,
    count: int | None = None,
    storage_shape=None,
    validated: bool = False,
    chunk_size: int = _EDGE_CHUNK_SIZE,
):
    np = _numpy()
    if np is not None:
        arrays = _edge_arrays_numpy(
            np,
            shape,
            gradients,
            weights,
            spacing,
            first=first,
            count=count,
            storage_shape=storage_shape,
            validated=validated,
        )
        if arrays is None:
            return
        if arrays is not False:
            edge_weight, edge_target, src_global, dst_global = arrays
            total = edge_weight.size
            full_template = _EDGE_BYTES_ROW * chunk_size
            for start in range(0, total, chunk_size):
                stop = min(start + chunk_size, total)
                k, values = _interleave_chunk(
                    edge_weight, edge_target, src_global, dst_global, start, stop
                )
                template = full_template if k == chunk_size else _EDGE_BYTES_ROW * k
                yield template % values
            return

    batch: list[str] = []
    for line in _edge_rows_python(
        shape,
        gradients,
        weights,
        spacing,
        first=first,
        count=count,
        storage_shape=storage_shape,
    ):
        batch.append(line)
        if len(batch) >= chunk_size:
            yield ("\n".join(batch) + "\n").encode("ascii")
            batch = []
    if batch:
        yield ("\n".join(batch) + "\n").encode("ascii")


def edge_rows(
    shape, gradients, weights, spacing, *, first=0, count=None, storage_shape=None
):
    """Emit forward edges in global ZYX order from a contiguous run and its positive halo."""
    np = _numpy()
    if np is not None:
        arrays = _edge_arrays_numpy(
            np,
            shape,
            gradients,
            weights,
            spacing,
            first=first,
            count=count,
            storage_shape=storage_shape,
        )
        if arrays is None:
            return
        if arrays is not False:
            edge_weight, edge_target, src_global, dst_global = arrays
            total = edge_weight.size
            full_template = _EDGE_STR_ROW * _EDGE_CHUNK_SIZE
            for start in range(0, total, _EDGE_CHUNK_SIZE):
                stop = min(start + _EDGE_CHUNK_SIZE, total)
                k, values = _interleave_chunk(
                    edge_weight, edge_target, src_global, dst_global, start, stop
                )
                template = (
                    full_template if k == _EDGE_CHUNK_SIZE else _EDGE_STR_ROW * k
                )
                yield from (template % values).splitlines()
            return

    yield from _edge_rows_python(
        shape,
        gradients,
        weights,
        spacing,
        first=first,
        count=count,
        storage_shape=storage_shape,
    )
