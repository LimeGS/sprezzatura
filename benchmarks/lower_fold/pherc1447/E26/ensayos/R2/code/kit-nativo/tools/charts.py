"""Read an E21 UV chart in the original XYZ grid using exact source indices."""

from pathlib import Path

import numpy as np


class Atlas:
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as a:
            self.segments = a["segments"]
            self.shape = tuple(a["shape_yx"].tolist())
            self.offsets = a["offsets"]
            self.pitch = float(a["pitch_um"])
            self.uv = a.get("uv_um", None)
            self.ct = a.get("ct", None)
        if not np.array_equal(
            self.offsets, np.r_[0, np.cumsum(2 * (self.segments[:, 3] + 1))]
        ):
            raise ValueError("Bad station offsets")

    def chart(self, k):
        """Return flat source grid IDs and original-oriented charts (local numbering)."""
        r, c, vertical, n = self.segments[k].astype("i8")
        s = slice(self.offsets[k], self.offsets[k + 1])
        step, cross = (self.shape[1], 1) if vertical else (1, self.shape[1])
        start = r * self.shape[1] + c
        index = (
            start + step * np.arange(n + 1)[:, None] + np.array([0, cross])
        ).ravel()
        ids = np.array([2, 0, 1, 2, 1, 3] if vertical else [1, 0, 2, 1, 2, 3])
        tri = (np.arange(n)[:, None] * 2 + ids).reshape(-1, 3)
        return (
            index,
            tri,
            None if self.uv is None else self.uv[s],
            None if self.ct is None else self.ct[s],
        )

    def expand(self):
        """Recover the usual E21 index, uv, tri, chart arrays for a small audit."""
        n = int(self.segments[:, 3].sum())
        index = np.empty(self.offsets[-1], "i4")
        tri = np.empty((2 * n, 3), "i4")
        chart = np.empty(2 * n, "i4")
        order = np.empty(n, "i4")
        b = 0
        for k in range(len(self.segments)):
            ids, f, _, _ = self.chart(k)
            lo = self.offsets[k]
            index[lo : self.offsets[k + 1]] = ids
            count = len(f) // 2
            tri[2 * b : 2 * (b + count)] = lo + f
            chart[2 * b : 2 * (b + count)] = k
            order[b : b + count] = ids[f[::2, 1]]
            b += count
        idx = (np.argsort(order)[:, None] * 2 + np.array([0, 1])).ravel()
        return index, self.uv, tri[idx], chart[idx]
