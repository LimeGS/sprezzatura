"""Bounded conversion and independent checks of prepared stencil archives."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np

# A validation or restriction batch holds at most this many source slots.
# Wider source rows, including slots that later cancel, are processed alone.
_SLOTS = 65536
_INDEX_BATCH = 65536


class BoundedArchive:
    """Bound central-directory reads before zipfile allocates member objects."""

    def __init__(self, stream: BinaryIO):
        self.stream = stream
        self.size = stream.seek(0, os.SEEK_END)

    def seek(self, *args):
        return self.stream.seek(*args)

    def seekable(self):
        return self.stream.seekable()

    def tell(self):
        return self.stream.tell()

    def read(self, size=-1):
        if (size if size >= 0 else self.size - self.tell()) > (1 << 20):
            raise ValueError("oversized constraint NPZ metadata")
        return self.stream.read(size)


def map_payload(src: BinaryIO, shape, fortran: bool, dtype):
    """Stream the validated member into an anonymous, read-only mapping."""
    remaining = math.prod(shape) * dtype.itemsize
    with tempfile.TemporaryFile() as tmp:
        while remaining:
            block = src.read(min(remaining, 65536))
            if not block:
                raise ValueError("short constraint NPZ array")
            tmp.write(block)
            remaining -= len(block)
        if src.read(1):
            raise ValueError("overlong constraint NPZ array")
        if not tmp.tell():
            return np.empty(shape, dtype=dtype)
        tmp.flush()
        return np.memmap(
            tmp, dtype=dtype, mode="r", shape=shape, order="F" if fortran else "C"
        )


def _windows(n: int, length: int = _INDEX_BATCH):
    for start in range(0, n, length):
        yield slice(start, min(start + length, n))


def _disk(n: int, dtype):
    from .prepared import _storage

    return _storage(n, dtype, True)


@dataclass
class _Interior:
    """Nonzero slots of a single page in CSR traversal order."""

    rows: np.ndarray
    indices: np.ndarray
    data: np.ndarray


@dataclass
class _Members:
    """Source row numbers, sorted by label and then by original position."""

    indices: np.ndarray
    indptr: np.ndarray
    data: np.ndarray

    @property
    def shape(self):
        return (len(self.indptr) - 1,)


def _index(groups, weights, touched):
    """Renumber labels without a resident argsort or a label-sized dictionary."""
    n = len(groups)
    count = sum(int(np.count_nonzero(groups[sl] >= 0)) for sl in _windows(n))
    order = _disk(count, [("label", "i8"), ("row", "i8")])
    pos = 0
    for sl in _windows(n):
        ids = np.flatnonzero(groups[sl] >= 0) + sl.start
        stop = pos + len(ids)
        order["label"][pos:stop] = groups[ids]
        order["row"][pos:stop] = ids
        pos = stop
        # Untouched plain rows are absent from Core's full-grid restriction.
        crop = weights[sl]
        crop[(groups[sl] < 0) & ~touched[sl]] = 0

    # A unique (label,row) key keeps the sort deterministic without the
    # auxiliary array required by a stable sort. No index depends on label size.
    order.sort(kind="quicksort")
    labels = order["label"]
    indices = order["row"]
    starts = _disk(count + 1, np.int64)
    active = _disk(count, bool)
    ng = 0
    for sl in _windows(count):
        block = labels[sl]
        first = np.empty(len(block), bool)
        first[0] = not sl.start or labels[sl.start - 1] != block[0]
        first[1:] = block[1:] != block[:-1]
        offsets = np.flatnonzero(first)
        starts[ng : ng + len(offsets)] = offsets + sl.start
        dense = np.cumsum(first) + (ng - 1)
        groups[indices[sl]] = dense
        np.logical_or.at(active, dense, touched[indices[sl]])
        ng += len(offsets)
    starts[ng] = count

    positive = _disk(count, bool)
    for sl in _windows(count):
        ids = indices[sl]
        # Even a zero-weight member can cause its whole group to be selected.
        weights[ids[~active[groups[ids]]]] = 0.0
        positive[sl] = weights[ids] > 0
    return _Members(indices, starts[: ng + 1], positive)


class SpillConstraints:
    """File-backed immutable operands shared by conversion and the reference."""

    def __init__(self, arrays: dict, shape: tuple[int, ...], max_rows: int):
        from .restrict import StencilConstraints

        self.nodes = arrays["nodes"]
        n, width = self.nodes.shape
        self.step = min(8192, max(1, _SLOTS // width))
        self.shape = shape
        self.coefficients = _disk(n * width, np.float64).reshape(n, width)
        self.weights = _disk(n, np.float64)
        self.targets = _disk(n, np.float64)
        self.groups = _disk(n, np.int64)
        touched = _disk(n, bool)
        weights = np.broadcast_to(arrays["weights"], (n,))
        targets = np.broadcast_to(arrays["targets"], (n,))
        for start in range(0, max(1, n), self.step):
            sl = slice(start, start + self.step)
            coeff = arrays["coefficients"][sl]
            source = StencilConstraints(
                self.nodes[sl],
                coeff,
                arrays["shape_zyx"],
                weights=weights[sl] if n else arrays["weights"],
                targets=targets[sl] if n else arrays["targets"],
                groups=arrays["groups"][sl],
            )
            if source.shape != shape:
                raise ValueError("constraint/grid shape differs")
            self.coefficients[sl] = source._coeff
            self.weights[sl] = source._weights
            self.targets[sl] = source._targets
            self.groups[sl] = source._groups
            touched[sl] = np.any(coeff != 0, axis=1)
        self.members = _index(self.groups, self.weights, touched)
        self._check_counts(max_rows)
        self._check_diagonal()
        for array in (self.coefficients, self.weights, self.targets, self.groups):
            array.setflags(write=False)

    def _check_counts(self, max_rows):
        """Reject excessive pair expansions before building any complete group."""
        members = self.members
        ng = members.shape[0]
        counts = _disk(ng, np.int64)
        total = _disk(ng, np.float64)
        count = 0
        for sl in _windows(len(self.groups)):
            labels, weights = self.groups[sl], self.weights[sl]
            grouped = labels >= 0
            count += int(np.count_nonzero((weights > 0) & ~grouped))
            np.add.at(counts, labels[grouped], weights[grouped] > 0)
            np.add.at(total, labels[grouped], weights[grouped])
        for sl in _windows(ng):
            if not np.isfinite(total[sl]).all():
                raise ValueError("nonfinite constraint group weight")
            sizes = counts[sl]
            count += int(np.sum(sizes * (sizes - 1) // 2))
        if count > max_rows:
            raise ValueError(
                f"expanded constraint row budget exceeded: at least {count} > {max_rows}"
            )
        self.total = total

    def _gauge_windows(self):
        for sl in _windows(len(self.groups), self.step):
            ids = np.flatnonzero((self.groups[sl] < 0) & (self.weights[sl] > 0))
            if len(ids):
                yield ids + sl.start
        yield from self._group_windows()

    def _group_windows(self):
        # Windows end only between groups. Each single positive group is
        # bounded by the pair budget, including groups with many zero weights.
        pending = []
        members = self.members
        for sl in _windows(len(members.indices), self.step):
            active = members.indices[sl][members.data[sl]]
            if not len(active):
                continue
            labels = self.groups[active]
            if pending:
                cut = np.searchsorted(labels, self.groups[pending[-1]], side="right")
                pending.extend(active[:cut])
                if cut == len(active):
                    continue
                yield np.array(pending)
                pending.clear()
                active, labels = active[cut:], labels[cut:]
            stop = np.searchsorted(labels, labels[-1])
            if stop:
                yield active[:stop]
            pending.extend(active[stop:])
        if pending:
            yield np.array(pending)

    def _check_diagonal(self):
        """Retain Core's overflow and invalid Schur diagonal guard out of core."""
        size = math.prod(self.shape)
        diagonal = _disk(size, np.float64)
        for sl in _windows(len(self.weights), self.step):
            c = self.coefficients[sl]
            row, slot = np.nonzero(c)
            np.add.at(
                diagonal,
                self.nodes[sl][row, slot],
                np.square(c[row, slot]) * self.weights[sl][row],
            )
        removed = _disk(size, np.float64) if len(self.total) else None
        scratch = None
        for ids in self._group_windows():
            if len(ids) <= self.step:
                row, slot = np.nonzero(self.coefficients[ids])
                rows = ids[row]
                keys = self.groups[rows] * size + self.nodes[rows, slot].astype(
                    np.int64
                )
                unique, inverse = np.unique(keys, return_inverse=True)
                cols = unique % size
                sums = np.zeros(len(unique))
                np.add.at(
                    sums, inverse, self.coefficients[rows, slot] * self.weights[rows]
                )
                np.add.at(removed, cols, sums * (sums / self.total[unique // size]))
                continue
            # A single large group can cross windows. Flush each column once.
            if scratch is None:
                scratch = _disk(size, np.float64)
            total = self.total[self.groups[ids[0]]]
            for sl in _windows(len(ids), self.step):
                rows = ids[sl]
                np.add.at(
                    scratch,
                    self.nodes[rows],
                    self.coefficients[rows] * self.weights[rows, None],
                )
            for sl in _windows(len(ids), self.step):
                cols = np.unique(self.nodes[ids[sl]])
                sums = scratch[cols]
                removed[cols] += sums * (sums / total)
                scratch[cols] = 0
        for sl in _windows(size):
            values = diagonal[sl] if removed is None else diagonal[sl] - removed[sl]
            if not np.isfinite(values).all() or np.any(values < -1e-8):
                raise ValueError("invalid quadratic diagonal")

    def constant_gauge(self, precision):
        from .restrict import UnreliableGauge, _gauge

        uncertain = None
        width = self.coefficients.shape[1]
        for ids in self._gauge_windows():
            # A consensus group can span several pages. Keep it intact on disk.
            if len(ids) > self.step:
                data = _disk(len(ids) * width, np.float64).reshape(len(ids), width)
                for sl in _windows(len(ids), self.step):
                    data[sl] = self.coefficients[ids[sl]]
            else:
                data = self.coefficients[ids]
            try:
                if _gauge(
                    precision, data, self.weights[ids], self.groups[ids], len(ids)
                ):
                    return True
            except UnreliableGauge as exc:
                # An independent absolute row in a later window takes priority.
                uncertain = exc.with_traceback(None)
        if uncertain is not None:
            raise uncertain
        return False

    def terms(self, i):
        """Sorted, coalesced nonzero terms in Core CSR order."""
        coeff = self.coefficients[i]
        slots = np.flatnonzero(coeff)
        nodes = self.nodes[i, slots]
        for pos in np.argsort(nodes):
            yield int(nodes[pos]), float(coeff[slots[pos]])

    def verifier(self, values, anchors, chunk):
        """Index the original (unexpanded) rows once by owned verification core."""
        field = values.reshape(-1)
        pins = _disk(field.size, np.float64)
        for index, value in anchors:
            pins[index] = value
        blocks = tuple((n + chunk - 1) // chunk for n in self.shape)
        n = len(self.weights)
        # A row may touch several nodes in one core. Unique packed pairs per
        # batch preserve source order, including interleaved consensus groups.
        keys = _disk(self.nodes.size, np.int64)
        used = 0
        for sl in _windows(n, self.step):
            row, slot = np.nonzero(
                (self.coefficients[sl] != 0) & (self.weights[sl, None] > 0)
            )
            coords = np.unravel_index(self.nodes[sl][row, slot], self.shape)
            owner = np.ravel_multi_index(
                tuple(axis // chunk for axis in coords), blocks
            )
            pairs = np.unique(owner * n + row + sl.start)
            keys[used : used + len(pairs)] = pairs
            used += len(pairs)
        keys = keys[:used]
        keys.sort(kind="quicksort")

        def normal(core, end, lo, hi, is_anchor):
            key = int(np.ravel_multi_index(tuple(core // chunk), blocks))
            a, b = np.searchsorted(keys, [n * key, n * (key + 1)])
            result = np.zeros(tuple(end - core))
            current = pins if is_anchor else field
            for sl in _windows(b - a, self.step):
                ids = keys[a + sl.start : a + sl.stop] - n * key
                matrix, residual = self._project(ids, lo, hi, current)
                grouped = self.groups[ids] >= 0
                if grouped.any():
                    labels, inverse = np.unique(
                        self.groups[ids][grouped], return_inverse=True
                    )
                    residual[grouped] -= self._means(labels, lo, hi, current)[inverse]
                score = self.weights[ids] * residual
                coords = np.column_stack(np.unravel_index(matrix.indices, self.shape))
                owned = ((coords >= core) & (coords < end)).all(axis=1)
                # Accumulate one row at a time in original CSR order, also
                # across window boundaries, before adding the flux residual.
                np.add.at(
                    result,
                    tuple((coords[owned] - core).T),
                    matrix.data[owned] * score[matrix.rows[owned]],
                )
            return result

        return normal

    def _project(self, ids, lo, hi, field):
        """Evaluate a restriction with Core's slot-order exterior sum and sorted interior."""
        nodes, coeff = self.nodes[ids], self.coefficients[ids]
        coords = np.unravel_index(nodes, self.shape)
        inside = np.ones(nodes.shape, bool)
        for axis, low, high in zip(coords, lo, hi, strict=True):
            inside &= (axis >= low) & (axis < high)
        active = coeff != 0
        outer = ~inside & active
        terms = np.zeros_like(coeff, order="C")
        terms[outer] = field[nodes[outer]] * coeff[outer]
        shifted = self.targets[ids] - terms.sum(axis=1)
        del coords, axis, outer, terms

        # A consensus group can bring in pages entirely outside this crop.
        # Keep their exterior contributions without sorting unused slots.
        inside &= active
        projected = np.zeros(len(ids), dtype=np.result_type(coeff, field))
        if not inside.any():
            empty = np.empty(0, dtype=np.intp)
            return _Interior(
                empty, empty, np.empty(0, dtype=coeff.dtype)
            ), projected - shifted

        # canonical_rows already folded each repeated node into its first
        # nonzero slot. Sorting columns within each row preserves the order
        # of the requested rows and bounds the workspace to this page.
        order = np.argsort(nodes, axis=1)
        row, rank = np.nonzero(np.take_along_axis(inside, order, axis=1))
        slot = order[row, rank]
        columns = nodes[row, slot].astype(np.intp, copy=False)
        matrix = _Interior(row, columns, coeff[row, slot])
        # CSR matvec accumulates left to right, including across cancellation.
        # A grouped reduction can reassociate those additions. Empty rows stay zero.
        np.add.at(projected, row, matrix.data * field[matrix.indices])
        return matrix, projected - shifted

    def _means(self, labels, lo, hi, field):
        """Gather each touched group's complete support, including exterior-only rows."""
        starts = self.members.indptr[labels]
        sizes = self.members.indptr[labels + 1] - starts
        offsets = np.cumsum(sizes)
        sums = np.zeros(len(labels))
        for sl in _windows(int(offsets[-1]), self.step):
            positions = np.arange(sl.start, sl.stop)
            owner = np.searchsorted(offsets, positions, side="right")
            rows = self.members.indices[
                starts[owner] + positions + sizes[owner] - offsets[owner]
            ]
            _, residual = self._project(rows, lo, hi, field)
            np.add.at(sums, owner, residual * self.weights[rows])
        return sums / self.total[labels]
