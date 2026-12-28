"""Insert native CT samples inside their source OBJ faces. Retain all original edges and triangles' support."""

import tempfile
from pathlib import Path

import numpy as np

from campaign import require, save
from metrics import compile_kernel, geom, intersect
from overlap import root


def refine(z):
    f = z["tri"].astype("i4")
    v = z["xyz_vox"]
    x = z["sample_xyz_vox"]
    src = z["source_face"]
    w = int(z["shape_yx"][1])
    pixel = np.repeat(np.arange(len(z["offsets"]) - 1), np.diff(z["offsets"]))
    uv0 = z["uv_um"]
    coords = uv0.min(0) + 8.64 * np.c_[pixel % w, pixel // w]
    ids = np.argsort(src, kind="stable")
    count = np.bincount(src, minlength=len(f))
    starts = np.cumsum(count) - count
    xyz = np.vstack((v, x))
    uv = np.vstack((uv0, coords))
    tracks = np.full(len(x), -1, "i4")
    parts = []
    parent = []
    for m in np.unique(count):
        selected = np.flatnonzero(count == m)
        bucket = f[selected, None, :].copy()
        row = np.arange(len(bucket))
        for j in range(int(m)):
            index = ids[starts[selected] + j]
            point = len(v) + index
            a, b, c = uv[bucket].transpose(2, 0, 1, 3)

            def det(p, q):
                return p[:, :, 0] * q[:, :, 1] - p[:, :, 1] * q[:, :, 0]

            denominator = det(b - a, c - a)
            d = uv[point, None] - a
            u = det(d, c - a) / denominator
            l = det(b - a, d) / denominator
            s = np.minimum(np.minimum(u, l), 1 - u - l)
            winner = s.argmax(1)
            margin = s[row, winner]
            require((margin > 1e-9).all(), "on-edge point requires shared edge split")
            old = bucket[row, winner]
            w0 = u[row, winner]
            w1 = l[row, winner]
            p, q, r = xyz[old].transpose(1, 0, 2)
            require(
                np.max(
                    np.abs(
                        (1 - w0 - w1)[:, None] * p
                        + w0[:, None] * q
                        + w1[:, None] * r
                        - xyz[point]
                    )
                )
                < 1e-7,
                "XYZ interpolation",
            )
            tracks[index] = point
            bucket[row, winner, 2] = point
            new = np.stack((old[:, [1, 2]], old[:, [2, 0]]), 1)
            bucket = np.concatenate(
                (
                    bucket,
                    np.concatenate(
                        (
                            new,
                            np.broadcast_to(point[:, None, None], (len(point), 2, 1)),
                        ),
                        2,
                    ),
                ),
                1,
            )
        parts.append(bucket.reshape(-1, 3))
        parent.append(np.repeat(selected, 1 + 2 * m))
    t = np.vstack(parts).astype("i4")
    parent = np.concatenate(parent)
    require(
        len(t) == len(f) + 2 * len(x)
        and (tracks >= 0).all()
        and np.array_equal(np.unique(t), np.arange(len(xyz))),
        "lost support",
    )
    _, area, n = geom(v, f)
    _, a, normal = geom(xyz, t)
    delta = np.abs(np.bincount(parent, weights=a) - area)
    dot = (normal * n[parent]).sum(1)
    require((dot > 0).all() and delta.max() < 1e-7, "orientation / area")
    qa = {
        "original_faces": len(f),
        "refined_faces": len(t),
        "samples": len(x),
        "source_area_mm2": float(area.sum() * 8.64**2 / 1e6),
        "max_abs_area_error_vox2": float(delta.max()),
        "min_normal_dot": float(dot.min()),
        "min_face_area_vox2": float(a.min()),
        "min_fraction_of_parent": float((a / area[parent]).min()),
    }
    return xyz, t, uv, parent, tracks, qa


def main():
    with tempfile.TemporaryDirectory() as temp:
        lib = compile_kernel(Path(temp))
        result = {}
        for g in ("CD", "AB"):
            pair = []
            for n in ("90", "91"):
                tag = g + n
                with np.load(root / f"layers-{tag}.npz") as z:
                    p, t, uv, parent, idx, stats = refine(z)
                    pair.extend((p, t))
                    ids, _ = intersect(lib, p, t, p, t)
                    a, b = ids[ids[:, 0] < ids[:, 1]].T
                    keep = ~(t[a, :, None] == t[b, None, :]).any((1, 2))
                    stats["self"] = int(keep.sum())
                    print(tag, stats, flush=True)
                    result[tag] = stats
                    np.savez_compressed(
                        root / f"refined-{tag}.npz",
                        xyz_vox=p,
                        tri=t,
                        uv_um=uv,
                        parent_face=parent,
                        sample_vertex=idx,
                        sample_ct=z["ct"],
                    )
            result[g + "_crossings"] = len(intersect(lib, *pair)[0])
            save(root / "refined.json", result)


if __name__ == "__main__":
    main()
