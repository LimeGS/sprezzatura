"""E25 matched ray audit of all owned baseline triangles."""

import ctypes as C
import json
import mmap
import sys
from pathlib import Path

import numpy as np
from edge_check import T, detect
from scipy.ndimage import map_coordinates


def sample(vol, coords):
    return map_coordinates(
        vol, np.moveaxis(coords[..., ::-1], -1, 0), order=1, output="d", cval=np.nan
    )


def mesh(folder):
    own = np.load(folder / "owned.npy")
    y, x = np.nonzero(own)
    v = np.load(folder / "sheet/xyz.npy", "r")
    ids = (y * (own.shape[1] + 1) + x).astype("i4")
    b = ids + 1
    c = ids + own.shape[1] + 1
    t = np.concatenate((np.stack((ids, b, c), 1), np.stack((c + 1, c, b), 1)))
    used, t = np.unique(t.ravel(), return_inverse=True)
    return np.ascontiguousarray(
        v.reshape(-1, 3)[used], dtype="d"
    ) / 8.64, np.ascontiguousarray(t.reshape(-1, 3), dtype="i8")


def hits(points, dirs, v, t):
    lib = C.CDLL("./rays.so").recto_hits
    lib.argtypes = [
        C.c_int64,
        C.c_void_p,
        C.c_void_p,
        C.c_int64,
        C.c_void_p,
        C.c_int64,
        C.c_void_p,
        C.c_void_p,
    ]
    lib.restype = C.c_int
    out = np.empty((len(points), 2), dtype="d")
    for a in (points, dirs, v, t, out):
        assert a.flags.c_contiguous
    if lib(
        len(points),
        points.ctypes.data,
        dirs.ctypes.data,
        len(v),
        v.ctypes.data,
        len(t),
        t.ctypes.data,
        out.ctypes.data,
    ):
        raise ValueError("ray failure")
    return out


def audit(data, which, k):
    old = (
        data / ("Dbase" if which == "D" else "base100/b_0100_0005_0004") / f"turn_-0{k}"
    )
    new = data / ("D" if which == "D" else "block100/b_0100_0005_0004") / f"turn_-0{k}"
    base = old.parent / "inputs" if which == "D" else Path.cwd().parent
    vol = np.load(base / "ct.npy", "r")
    field = np.load(base / ("W.npy" if which == "D" else "field.npy"), "r")
    config = json.loads((old / "config.json").read_text())
    co = np.rint(np.array(config["ct_grid"]["origin_xyz"]) / 8.64)
    fo = np.rint(np.array(config["grid"]["origin_xyz"]) / 8.64)
    assert co[0] % 2 == 0
    v, t = mesh(old)
    tri = v[t[::1]]
    p = tri.mean(1)
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    g = np.ascontiguousarray(
        np.stack(
            [
                sample(field, (p - fo + axis) / 2) - sample(field, (p - fo - axis) / 2)
                for axis in np.eye(3)
            ],
            1,
        )
    )
    norm = np.linalg.norm(g, axis=1)
    valid = (norm > 0.001) & np.isfinite(norm)
    g[valid] /= norm[valid, None]
    g[~valid] = [1.0, 0.0, 0.0]
    field._mmap.madvise(mmap.MADV_DONTNEED)
    before = hits(p, g, v, t)
    del v, t
    after = hits(p, g, *mesh(new))

    def unique(d):
        return np.isfinite(d).all(1) & ((d[:, 1] - d[:, 0]) <= 0.0001)

    ok0 = unique(before) & valid & (abs(before[:, 0]) < 0.0001)
    ok1 = unique(after)
    df = after[:, 0]
    both = ok0 & ok1 & (abs(df) <= 2)
    pos = p[both]
    n = g[both]
    shift = df[both]
    a = area[both]
    src = vol[:, :, 1::2]

    def odd(q):
        return sample(src, (q - co - [1, 0, 0]) / [2, 1, 1])

    ct0 = odd(pos)
    ct1 = odd(pos + n * shift[:, None])
    assert np.isfinite(ct0).all() and np.isfinite(ct1).all()
    vol._mmap.madvise(mmap.MADV_DONTNEED)
    edges = []
    why = []
    for i in range(0, len(pos), 1200):
        j = slice(i, i + 1200)
        profiles = odd(pos[j, None] + T[None, :, None] * n[j, None])
        e, w = detect(profiles)
        edges.append(e)
        why.append(w)
        vol._mmap.madvise(mmap.MADV_DONTNEED)
    e = np.concatenate(edges)
    w = np.concatenate(why)

    def stats(keep):
        edge = (w == 0) & keep
        z = {
            "matched": int(keep.sum()),
            "edges": int(edge.sum()),
            "why": np.bincount(w[keep], minlength=5).tolist(),
        }
        for stage, ct, offset in [("base", ct0, -e), ("corrected", ct1, shift - e)]:
            d = offset[edge]
            z[stage] = {
                "ct80": float(np.average(ct[keep] >= 80, weights=a[keep])),
                "ctmean": float(np.average(ct[keep], weights=a[keep])),
                "edge_mae": float(np.mean(abs(d))),
                "edge_signed": float(np.mean(d)),
                "edge_p50": float(np.median(abs(d))),
                "edge_p95": float(np.percentile(abs(d), 95)),
                "half": int((abs(d) <= 0.5).sum()),
            }
        return z

    r = {
        "n": len(p),
        "old_unique": int(ok0.sum()),
        "new_unique": int(ok1.sum()),
        "matched": int(both.sum()),
        "matched_area_fraction": float(area[both].sum() / area.sum()),
        "R2": stats(abs(shift) <= 2),
        "R1": stats(abs(shift) <= 1),
    }
    tag = f"{which}{k}"
    np.savez(
        tag + ".npz",
        p=p,
        g=g,
        area=area,
        before=before,
        after=after,
        matched=both,
        ct0=ct0,
        ct1=ct1,
        edge=e,
        why=w,
    )
    Path(tag + ".json").write_text(json.dumps(r, indent=2, allow_nan=False))
    print(tag, r["n"], r["matched"], r["R2"], flush=True)


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
