"""Block traversal and dependency stamps shared by the solve and recovery checks."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from constraint_templates import StencilConstraints


@dataclass(frozen=True, slots=True)
class _Layout:
    ordered: np.ndarray
    visit: np.ndarray
    batch_starts: list[int]
    coupled_batches: set[int]
    coupled_mask: int

    @property
    def coupled(self) -> bool:
        return bool(self.coupled_batches or self.coupled_mask)


def plan_layout(
    ordered: np.ndarray,
    shape: tuple[int, ...],
    chunk: int,
    colours: int,
    guard_requested: bool,
    constraints: Any,
    native_plan: Any,
) -> _Layout:
    """Preserve stable colour order. The native engine owns its own batch offsets."""
    batch_starts: list[int] = []
    coupled_batches = set()
    coupled_mask = 0
    if native_plan is not None:
        # Bind the user's order to the identity before applying the stable colour permutation.
        ordered, visit = native_plan.ordered, native_plan.visit
        if colours and guard_requested and constraints is not None:
            coupled_mask = native_plan.coupled(constraints if type(constraints) is StencilConstraints else None)
    else:
        if colours:
            colour = (ordered[:, 0] % 2) * 4 + (ordered[:, 1] % 2) * 2 + ordered[:, 2] % 2
            ordered = ordered[np.argsort(colour, kind="stable")]
            batch = np.unique(np.sort(colour), return_inverse=True)[1].astype(np.int64)
            batch_starts = [*np.flatnonzero(np.diff(batch, prepend=-1)).tolist(), len(ordered)]
        else:
            batch = np.arange(len(ordered), dtype=np.int64)
            batch_starts = list(range(len(ordered) + 1))
        grid_shape = tuple(int(n) for n in (np.asarray(shape) + chunk - 1) // chunk)
        visit = np.full(grid_shape, -1, np.int64)
        visit[tuple(ordered.T)] = batch
        if colours and guard_requested and constraints is not None:
            if type(constraints) is StencilConstraints:
                coupled_batches = constraints._coupled_batches(visit, chunk)
            else:
                coupled_batches = {i for i, (a, b) in enumerate(zip(batch_starts, batch_starts[1:])) if b - a > 1}
        # Each frozen batch shares its first block's coarse-correction timestamp.
        # Guarded serial batches below assign individual timestamps instead.
        frozen_stamps = np.asarray(batch_starts[:-1], dtype=np.int64)[batch]
        visit[tuple(ordered.T)] = frozen_stamps
    return _Layout(ordered, visit, batch_starts, coupled_batches, coupled_mask)
