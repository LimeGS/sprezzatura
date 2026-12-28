"""Read paired E26 R2 OBJ meshes. Measure independent sections within the common core."""

import itertools
import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

R = Path(os.environ["R"])
sys.path.insert(0, str(R / "code"))
from campaign import block, digest, read, require, save
from join import split
from metrics import closest, compile_kernel, geom, intersect
from stages import obj

__all__ = [
    "KEYS",
    "MID",
    "ORIGIN",
    "WIDTH",
    "R",
    "Tile",
    "block",
    "closest",
    "compile_kernel",
    "digest",
    "directional",
    "geom",
    "intersect",
    "obj",
    "read",
    "reciprocal",
    "require",
    "save",
    "split",
    "tiles",
]


class Tile(NamedTuple):
    p: np.ndarray
    t: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    sha: str
    path: Path


ORIGIN = np.array([2560, 4576, 21504])
WIDTH = np.array([512, 512, 128])
MID = ORIGIN + WIDTH
KEYS = list(itertools.product(range(2), repeat=3))


def tiles(group: str, n: int) -> list[Tile]:
    out = []
    for k in KEYS:
        coord = tuple(np.array([168, 8, 5]) + k[::-1])
        name = block(coord)
        root = (
            R / ("h14" + group) / name
            if coord == (168, 9, 5)
            else R / "merged/pilot" / name / group / name
        )
        meta = read(root / "done.json")
        level = meta["levels"][str(-n)]
        a, b = [
            (np.array(meta["core_" + tag + "_zyx"]) * 2 + [0, 480, 0])[::-1]
            for tag in ("start", "stop")
        ]
        require(np.all(a == ORIGIN + k * WIDTH) and np.all(b == a + WIDTH), "bounds")
        path = root / f"turn_-0{n}"
        file = path / "sheet/mesh.obj"
        sha = ""
        if level["status"] == "empty_surface":
            require(not file.exists(), "empty")
            p, t = np.empty((0, 3)), np.empty((0, 3), dtype="i4")
        else:
            require(
                level["converged"] and level["status"] in ("halo_only", "atlas"),
                "status",
            )
            sha = digest(file)
            require(sha == meta["output_sha256"][str(file.relative_to(root))], file)
            p, t = obj(path)
        out.append(Tile(p, t, a, b, sha, path))
    return out


def section(tile: Tile, axis: int, plane: float) -> np.ndarray:
    """Return the nonzero intersection segments clipped to the shared rectangle."""
    p, t, a, b, *_ = tile
    d = p[:, axis] - plane
    lo, hi = d[t].min(1), d[t].max(1)
    require(not ((lo == 0) & (hi == 0)).any(), "coplanar")
    q = t[(lo < 0) & (hi >= 0)]
    i, j = np.where((d[q] < 0) != (d[np.roll(q, -1, axis=1)] < 0))
    s, r = q[i, j], q[i, (j + 1) % 3]
    v = (p[s] + (p[r] - p[s]) * (d[s] / (d[s] - d[r]))[:, None]).reshape(-1, 2, 3)
    v[:, :, axis] = plane
    beg, end = np.zeros(len(v)), np.ones(len(v))
    vec = v[:, 1] - v[:, 0]
    for h in range(3):
        if h == axis:
            continue
        u = v[:, 0, h]
        dx = vec[:, h]
        flat = dx == 0
        beg[flat & ((u < a[h]) | (u > b[h]))] = 2
        l = (a[h] - u) / np.where(flat, 1, dx)
        r = (b[h] - u) / np.where(flat, 1, dx)
        beg = np.maximum(beg, np.where(flat, 0, np.minimum(l, r)))
        end = np.minimum(end, np.where(flat, 1, np.maximum(l, r)))
    idx = (end > beg) & (np.linalg.norm(vec, axis=1) > 0)
    return (
        v[idx, :1]
        + vec[idx, None, :] * np.stack([beg[idx], end[idx]], axis=1)[:, :, None]
    )


def lengths(seg: np.ndarray) -> np.ndarray:
    return np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)


def directional(src: np.ndarray, dst: np.ndarray) -> dict:
    w = lengths(src)
    out = {"segments": len(src), "length_vox": float(w.sum())}
    if src.size == 0 or dst.size == 0:
        return out
    x = src.mean(1)
    # Exhaustive exact point-to-segment distances, sampled at source midpoints.
    a = dst[:, 0]
    v = dst[:, 1] - a
    squared = np.sum(v * v, axis=1)
    outd = []
    for k in range(0, len(x), 64):
        dx = x[k : k + 64, None] - a
        u = np.clip(np.einsum("ijk,jk->ij", dx, v) / squared, 0, 1)
        outd.append(np.linalg.norm(dx - u[:, :, None] * v, axis=2).min(1))
    d = np.concatenate(outd)
    idx = np.argsort(d)
    return {
        **out,
        "p95_vox": float(d[idx[np.searchsorted(np.cumsum(w[idx]), w.sum() * 0.95)]]),
        "max_vox": float(d.max()),
        "length_over_2vox": float(w[d > 2].sum()),
    }


def reciprocal(
    a: np.ndarray, b: np.ndarray, limit: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    if not len(a) or not len(b):
        return np.empty(0, int), np.empty(0, int)
    d, j = cKDTree(b).query(a, k=2)
    e, i = cKDTree(a).query(b, k=2)
    # Reject ties in either direction.
    ok = (
        (d[:, 0] <= limit)
        & (d[:, 1] > d[:, 0])
        & (e[j[:, 0], 1] > e[j[:, 0], 0])
        & (i[j[:, 0], 0] == np.arange(len(a)))
    )
    return np.flatnonzero(ok), j[ok, 0]


def measure(data: list[Tile]) -> list[dict]:
    out = []
    for i, k in enumerate(KEYS):
        for axis in range(3):
            if k[axis]:
                continue
            j = KEYS.index(tuple(np.array(k) + np.eye(3, dtype=int)[axis]))
            a, b = data[i], data[j]
            sa, sb = [section(q, axis, MID[axis]) for q in (a, b)]
            exact = lambda edges: {tuple(sorted(map(tuple, t))) for t in edges}
            l, r = [
                np.flatnonzero(np.abs(x.p[:, axis] - MID[axis]) <= 12) for x in (a, b)
            ]
            u, v = reciprocal(a.p[l], b.p[r])
            w = np.abs(a.p[l, axis] - MID[axis]) < 6
            y = np.abs(b.p[r, axis] - MID[axis]) < 6
            out.append(
                {
                    "axis": "XYZ"[axis],
                    "plane": int(MID[axis]),
                    "lo": i,
                    "hi": j,
                    "a": directional(sa, sb),
                    "b": directional(sb, sa),
                    "exact": len(exact(sa) & exact(sb)),
                    "vertices_within_6": [int(w.sum()), int(y.sum())],
                    "unpaired_within_6": [
                        int(w.sum() - w[u].sum()),
                        int(y.sum() - y[v].sum()),
                    ],
                }
            )
    return out


if __name__ == "__main__":
    for g, n in itertools.product(("AB", "CD"), (90, 91)):
        data = tiles(g, n)
        rows = measure(data)
        save(
            Path(f"baseline-{g}{n}.json"),
            {
                "rows": rows,
                "sha256": [t.sha for t in data],
                "zyx": [t.path.parent.name for t in data],
            },
        )
        for r in rows:
            print(
                g,
                n,
                r["axis"],
                r["lo"],
                r["hi"],
                r["a"]["segments"],
                r["b"]["segments"],
                r["exact"],
                round(r["a"].get("max_vox", 0), 4),
                r["vertices_within_6"],
                r["unpaired_within_6"],
                flush=True,
            )
