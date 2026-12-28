"""Coverage at a unit UV pitch and supplemental CT anchors.

Use the same PREFIX, E20 profiles, signed update and chart folder as patch_ct.
Run patch_audit first. A raster sample has integer (u,v) inside its own
chart, including negative coordinates. Translate each domain by an integer
when cropping. Only strict triangle interiors count. Near-edge samples
within floating point tolerance do not establish coverage.

Each face without a confirmed interior sample gets one sidecar entry at
barycentric coordinates (1/3,1/3,1/3). Entries carry original face and
chart IDs, chart UV, CT XYZ, and 27 estimates for depths -13 through 13.
Each estimate averages three depth-corrected original CT ray values. The
stack is interpolated. A new dense CT render can also use the saved XYZ.
This is a face representation check. It does not establish ink visibility.
"""

import argparse
import json
import mmap
from pathlib import Path

import numpy as np
from patch_ct import blocks, digest, profile


def covered(uv):
    """Test the integer lattice inside each positive triangle by scanlines."""
    if uv.ndim != 3 or uv.shape[1:] != (3, 2) or not np.isfinite(uv).all():
        raise ValueError("Expected finite triangular UV")
    span = np.ptp(uv, axis=1)
    if (span.min(1) > 65536).any() or (abs(uv) > 2**30).any():
        raise ValueError("Outside the raster test domain")
    # Scan along the shorter dimension. The rotation preserves orientation.
    q = uv.astype(float, copy=True)
    rotate = span[:, 0] < span[:, 1]
    q[rotate] = q[rotate, :, ::-1] * [1, -1]
    x, y = q.transpose(2, 0, 1)
    dx, dy = np.roll(x, -1, axis=1) - x, np.roll(y, -1, axis=1) - y
    if (dx[:, 0] * dy[:, 1] - dy[:, 0] * dx[:, 1] <= 0).any():
        raise ValueError("Nonpositive triangle")
    eps = 128 * np.finfo(float).eps * np.maximum(1, abs(q).max(axis=(1, 2))) ** 2
    row = np.floor(y.min(1)) + 1
    end = y.max(1)
    hit = np.zeros(len(q), bool)
    ids = np.flatnonzero(row < end)
    while len(ids):
        # At a given row, the three directed half planes define an open
        # interval in x. Try the integer nearest the interval midpoint.
        d = dy[ids]
        h = dx[ids] * (row[ids, None] - y[ids])
        bound = x[ids] + h / np.where(d == 0, 1, d)
        lo = np.where(d < 0, bound, -np.inf).max(1)
        hi = np.where(d > 0, bound, np.inf).min(1)
        u = np.rint(0.5 * (lo + hi))
        inside = (h - d * (u[:, None] - x[ids])) > eps[ids, None]
        hit[ids] = inside.all(1)
        row[ids] += 1
        ids = ids[(~hit[ids]) & (row[ids] < end[ids])]
    return hit


def evict(*arrays):
    if hasattr(mmap, "MADV_DONTNEED"):
        for a in arrays:
            a._mmap.madvise(mmap.MADV_DONTNEED)


def supplement(prefix, ct_file, shift_file, folder, out):
    paths = {k: prefix.with_suffix("." + k) for k in ("pos", "rays", "tri")}
    paths.update(ct=ct_file, shift=shift_file)

    def read(k, width, dt="<f8"):
        return np.memmap(paths[k], mode="r", dtype=dt).reshape(-1, width)

    def patch(k):
        paths["patch_" + k] = folder / (k + ".npy")
        return np.load(paths["patch_" + k], mmap_mode="r", allow_pickle=False)

    index, uv, tri, charts = [patch(k) for k in ("index", "uv", "tri", "chart")]
    x = read("pos", 3)
    n = read("rays", 6)[:, :3]
    faces = read("tri", 3, "<i4")
    shift = np.load(shift_file, mmap_mode="r", allow_pickle=False)
    ct = read("ct", 31, "<f4")
    if not (
        len(x) == len(n) == len(ct)
        and shift.shape == x.shape
        and len(faces)
        and index.ndim == 1
        and uv.shape == (len(index), 2)
        and uv.dtype.kind == "f"
        and all(z.dtype.kind in "iu" for z in (tri, charts, index))
        and tri.shape == faces.shape
        and charts.shape == (len(faces),)
        and tri.min() >= 0
        and tri.max() < len(index)
        and index.min() >= 0
        and index.max() < len(x)
        and charts.min() >= 0
        and len(faces) < 2**31
    ):
        raise ValueError("Invalid source or atlas layout")

    def xyz(f):
        return x[f] + shift[f, 0, None] * n[f]

    covered_area = area = 0.0
    needs = np.empty(len(faces), bool)
    for i, s in enumerate(blocks(len(faces), 32768)):
        t = tri[s]
        f = faces[s]
        if not np.array_equal(index[t], f):
            raise ValueError("Face correspondence mismatch")
        hit = covered(uv[t])
        a, b, c = xyz(f).transpose(1, 0, 2)
        size = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        if not np.isfinite(size).all() or not (size > 0).all():
            raise ValueError("Invalid physical face")
        area += float(size.sum())
        covered_area += float(size[hit].sum())
        needs[s] = ~hit
        if i % 8 == 7:
            evict(x, n, shift, faces, tri, uv, index)
    evict(x, n, shift, faces, tri, uv, index)
    ids = np.flatnonzero(needs).astype(np.int32)
    points = np.empty((len(ids), 3))
    coords = np.empty((len(ids), 2))
    stack = np.empty((len(ids), 27), dtype="<f4")
    for s in blocks(len(ids), 4096):
        f = faces[ids[s]]
        points[s] = xyz(f).mean(1)
        coords[s] = uv[tri[ids[s]]].mean(1)
        stack[s] = (
            profile(ct[f.ravel()], shift[f.ravel(), 0]).reshape(-1, 3, 27).mean(1)
        )
        evict(x, n, shift, faces, tri, uv, ct)
    if not np.isfinite(stack).all():
        raise ValueError("Nonfinite CT sample")
    with out.open("xb") as stream:
        np.savez_compressed(
            stream,
            face=ids,
            chart=charts[ids],
            uv=coords,
            xyz=points,
            stack=stack,
            depth_vox=np.arange(-13, 14),
        )
    with np.load(out, allow_pickle=False) as saved:
        for key, value in (
            ("face", ids),
            ("chart", charts[ids]),
            ("uv", coords),
            ("xyz", points),
            ("stack", stack),
            ("depth_vox", np.arange(-13, 14)),
        ):
            if not np.array_equal(saved[key], value):
                raise ValueError("Incorrect supplemental data")
        needs[saved["face"]] = False
    if needs.any():
        raise ValueError("Missing CT anchors")
    return {
        "faces": len(faces),
        "center_hits": len(faces) - len(ids),
        "anchors": len(ids),
        "center_hit_area_fraction": covered_area / area,
        "unrepresented_faces_after_supplement": int(needs.sum()),
        "pitch_vox": 1,
        "origin_uv": [0, 0],
        "strict_interior": True,
        "sha256": {k: digest(p) for k, p in (paths | {"anchors": out}).items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("prefix", "ct_file", "shift_file", "folder", "out", "report"):
        parser.add_argument(field, type=Path)
    opts = vars(parser.parse_args())
    path = opts.pop("report")
    if path.exists() or path == opts["out"]:
        raise ValueError("Use a fresh report path")
    report = supplement(**opts)
    with path.open("x") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
        fp.write("\n")
