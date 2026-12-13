"""Combine complete stencil groups with dynamic exterior reads."""

import numpy as np

from field_constraints import combine_constraints
from .util import digest


def _native_combined(primary, extra, lo, hi, read_nodes):
    """Keep each provider's group labels separate and retain cut terms from both."""
    from constraint_templates import StencilConstraints
    from sprezzatura.restrict import combine, restrict

    first = (
        restrict(primary, lo, hi, read_nodes)
        if isinstance(primary, StencilConstraints)
        else primary.native(lo, hi, read_nodes)
    )
    return combine(first, restrict(extra, lo, hi, read_nodes))


class _CombinedStencilProvider:
    anchors_constant = False

    def __init__(self, primary, extra):
        self.primary = primary
        self.extra = extra
        self.digest = digest([getattr(primary, "digest", "callable"), extra.digest])
        self._last_primary_rows = {}

    def prepared_key(self, lo, hi):
        token = None
        key_fn = getattr(self.primary, "prepared_key", None)
        if callable(key_fn):
            token = key_fn(lo, hi)
        elif hasattr(self.primary, "digest"):
            token = getattr(self.primary, "digest")
        if token is None:
            return None
        return digest([token, self.extra.digest])

    def native(self, lo, hi, read_nodes):
        return _native_combined(self.primary, self.extra, lo, hi, read_nodes)

    def _primary_rows(self, lo, hi, read_nodes):
        from constraint_templates import StencilConstraints

        if isinstance(self.primary, StencilConstraints):
            return self.primary.restrict(lo, hi, read_nodes)
        return self.primary(lo, hi, read_nodes)

    def __call__(self, lo, hi, read_nodes):
        r1 = self._primary_rows(lo, hi, read_nodes)
        self._last_primary_rows[tuple(map(int, (*lo, *hi)))] = (
            0 if r1 is None else int(r1.matrix.shape[0])
        )
        r2 = self.extra.restrict(lo, hi, read_nodes)
        return combine_constraints([r1, r2])

    def exterior(self, lo, hi):
        from constraint_templates import StencilConstraints

        t1 = None
        n1 = None
        if isinstance(self.primary, StencilConstraints) or callable(
            getattr(self.primary, "prepare", None)
        ):
            tmp1 = self.primary.prepare(lo, hi)
            n1 = 0 if tmp1 is None else int(tmp1.matrix.shape[0])
            t1 = None if tmp1 is None else tmp1.exterior()
        elif callable(getattr(self.primary, "exterior", None)):
            t1 = self.primary.exterior(lo, hi)
            n1 = self._last_primary_rows.get(tuple(map(int, (*lo, *hi))), 0)
        if n1 is None:
            n1 = self._last_primary_rows.get(tuple(map(int, (*lo, *hi))), 0)
        tmp2 = self.extra.prepare(lo, hi)
        t2 = None if tmp2 is None else tmp2.exterior()
        if t1 is None and t2 is None:
            return None
        if t1 is None:
            r2, nod2, cof2 = t2
            return np.asarray(r2, dtype=np.int64) + n1, nod2, cof2
        if t2 is None:
            return t1
        r1, nod1, cof1 = t1
        r2, nod2, cof2 = t2
        return (
            np.concatenate([np.asarray(r1, dtype=np.int64), np.asarray(r2, dtype=np.int64) + n1]),
            np.concatenate([np.asarray(nod1, dtype=np.int64), np.asarray(nod2, dtype=np.int64)]),
            np.concatenate(
                [np.asarray(cof1, dtype=np.float64), np.asarray(cof2, dtype=np.float64)]
            ),
        )
