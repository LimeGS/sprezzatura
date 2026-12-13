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
        lines = [f"WFROWS1 {nz} {ny} {nx} {len(self.anchors)} {count}"]
        lines.extend(f"{i} {v:.17g}" for i, v in self.anchors)
        lines.extend(
            edge_rows(
                self.shape_zyx, self.gradients_xyz, self.weights, self.spacing_xyz_um
            )
        )
        lines.extend(f"{w:.17g} 0 2 {i} 1 {j} -1" for i, j, w in self.pairs)
        return ("\n".join(lines) + "\n").encode("ascii")

    def write(self, path: str | Path) -> Path:
        """Publish a complete prepared input at a new path without replacing an existing run."""
        target = Path(path)
        with tempfile.NamedTemporaryFile(dir=target.parent) as staged:
            staged.write(self.prepared())
            staged.flush()
            os.fsync(staged.fileno())
            os.link(staged.name, target)
        return target


def edge_rows(
    shape, gradients, weights, spacing, *, first=0, count=None, storage_shape=None
):
    """Emit forward edges in global ZYX order from a contiguous run and its positive halo."""
    nz, ny, nx = shape
    _, sy, sx = storage_shape or shape
    strides = ((1, nx, 1), (nx, ny, sx), (nx * ny, nz, sx * sy))
    for local in range(len(gradients) if count is None else count):
        i = first + local
        gradient = gradients[local]
        for axis, (stride, length, offset) in enumerate(strides):
            if i // stride % length == length - 1:
                continue
            other = local + offset
            weight = _mean(weights[local], weights[other])
            mean = _mean(gradient[axis], gradients[other][axis])
            target = _scalar(mean * spacing[axis])
            if mean != 0 and target == 0:
                raise ValueError("unrepresentable observation")
            yield f"{weight:.17g} {target:.17g} 2 {i} -1 {i + stride} 1"
