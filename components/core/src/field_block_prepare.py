"""Validate prefetched observations and construct the reference Dirichlet crop."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from field_prefetch import ObservationPrefetch


@dataclass(slots=True, kw_only=True)
class _ObservationStream:
    """One coordinator owns source ordering, parity and the single look-ahead slot."""

    prefetch: ObservationPrefetch | None
    ordered: np.ndarray
    bounds: Callable[..., Any]
    load: Callable[..., Any]
    validate: Callable[..., Any]
    to_numpy: Callable[..., Any]
    record_sources: Callable[..., None]
    parity: bool = field(default=False, init=False)
    prefetched: int = field(default=0, init=False)

    def read(self, block: int, lo, hi, crop_shape, seen, *, native: bool, parallel: bool):
        prefetch, load_observations = self.prefetch, self.load
        validate, to_numpy, record_sources = self.validate, self.to_numpy, self.record_sources
        fetched = None
        if prefetch is not None and prefetch.available:
            if prefetch.pending is None:
                prefetch.submit(lo, hi)
            fetched = prefetch.receive(lo, hi)
        if fetched is None:
            values = validate(load_observations(lo, hi), crop_shape)
        else:
            values = validate(fetched, crop_shape)
            if not self.parity:
                primary = validate(load_observations(lo, hi), crop_shape)
                if (
                    any(not np.array_equal(to_numpy(a), to_numpy(b)) for a, b in zip(values[:3], primary[:3]))
                    or values[3] != primary[3]
                ):
                    raise ValueError("primary/secondary observation parity failed")
                self.parity = True
                del primary
            self.prefetched += 1
        target, weights, observed, receipts = values
        if native:
            target, weights, observed = to_numpy(target), to_numpy(weights), to_numpy(observed)
            # Providers may recycle a crop when the next call starts.
            if parallel or prefetch is not None:
                target, weights, observed = (a.copy(order="C") for a in (target, weights, observed))
        record_sources(seen, receipts)
        if prefetch is not None and prefetch.available and block + 1 < len(self.ordered):
            _, _, next_lo, next_hi = self.bounds(self.ordered[block + 1])
            prefetch.submit(next_lo, next_hi)
        return target, weights, observed


def fixed_crop(
    current: np.ndarray,
    declared: np.ndarray | None,
    lo: np.ndarray,
    hi: np.ndarray,
    shape: tuple[int, ...],
    zero_gauge: bool,
) -> np.ndarray:
    """Fix internal halo faces, then apply the exact anchors even where a face intersects one."""
    fixed_values = np.full(current.shape, np.nan)
    for axis in range(3):
        for side, internal in ((0, lo[axis] > 0), (-1, hi[axis] < shape[axis])):
            if internal:
                plane: list[slice | int] = [slice(None)] * 3
                plane[axis] = side
                fixed_values[tuple(plane)] = current[tuple(plane)]
    if declared is None:
        if zero_gauge and not lo.any():
            fixed_values[0, 0, 0] = 0.0
    else:
        np.copyto(fixed_values, declared, where=np.isfinite(declared))
    return fixed_values
