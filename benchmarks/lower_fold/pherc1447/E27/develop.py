"""Auxiliary, bounded-strain chart construction on the selected A faces."""

import ctypes as C
import sys
import time

import numpy as np
from PIL import Image

from assembly import SEAMS, render
from local27 import BASE, digest, parent, read, require, save
from topology import collisions, pack


def graph(p, t, twins):
    # Share only the already verified twin coordinates in the chart constructor.
    require(np.array_equal(p[twins[:, 0]], p[twins[:, 1, ::-1]]), "XYZ twins")
    ids = np.unique(twins)
    _, first, alias = np.unique(p[ids], axis=0, return_index=True, return_inverse=True)
    rep = np.arange(len(p), dtype="i4")
    rep[ids] = ids[first[alias.ravel()]]
    e = t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    key = e[:, 0].astype("i8") * len(p) + e[:, 1]
    target = twins[:, :, 0].astype("i8") * len(p) + twins[:, :, 1]
    sort = np.argsort(key)
    match = sort[np.searchsorted(key[sort], target)]
    require((key[match] == target).all(), "missing twin edge")
    index = rep[t]
    require(np.array_equal(p[t], p[index]), "coordinate change")
    lookup = np.sort(e, axis=1)
    k = lookup[:, 0].astype("i8") * len(p) + lookup[:, 1]
    order = np.argsort(k)
    items = k[order]
    require(not (items[2:] == items[:-2]).any(), "nonmanifold input")
    same = np.flatnonzero(items[1:] == items[:-1])
    a, b = order[same], order[same + 1]
    adj = np.full(len(e), -1, "i4")
    adj[a] = b
    adj[b] = a
    require((adj[match] < 0).all(), "twin is interior")
    adj[match] = match[:, ::-1]
    e = rep[e]
    valid = adj >= 0
    require(np.array_equal(e[valid], e[adj[valid], ::-1]), "orientation")
    return index, adj, match


def unfold(p, t, twins):
    same, adj, pairs = graph(p, t, twins)
    first = np.unique(pairs // 3)
    seeds = np.r_[
        first, np.setdiff1d(np.arange(len(t)), first, assume_unique=True)
    ].astype("i4")
    out = np.empty((len(t), 3, 2))
    labels = np.empty(len(t), "i4")
    fn = C.CDLL(str(BASE / "develop_kernel.so")).develop
    fn.argtypes = [C.c_int] * 2 + [C.c_void_p] * 6
    arrays = (p, same, adj, seeds, out, labels)
    require(
        p.dtype == np.float64
        and t.dtype == np.int32
        and all(a.flags.c_contiguous for a in arrays),
        "native arguments",
    )
    k = fn(len(t), len(p), *[a.ctypes.data for a in arrays])
    require(k > 0 and labels.min() == 0 and labels.max() == k - 1, ("development", k))
    offset, size = pack(out, labels)
    tri = out + offset[labels, None] + 0.5
    require(not len(collisions(tri)), "overlap")
    i = np.flatnonzero(adj > np.arange(len(adj)))
    cut = labels[i // 3] != labels[adj[i] // 3]
    sameside = labels[pairs[:, 0] // 3] == labels[pairs[:, 1] // 3]
    origin = tri.reshape(-1, 2)
    ext = tri[:, [1, 2, 0]].reshape(-1, 2)
    require(
        np.array_equal(origin[i[~cut]], ext[adj[i[~cut]]])
        and np.array_equal(ext[i[~cut]], origin[adj[i[~cut]]]),
        "chart gap",
    )
    length = np.linalg.norm(origin[pairs] - ext[pairs], axis=2)
    return (
        tri,
        labels,
        size,
        {
            "cuts": int(cut.sum()),
            "edges": len(i),
            "twin_joined": int(sameside.sum()),
            "twin_total": len(pairs),
            "twin_length_difference_p95_px": float(
                np.percentile(abs(length[:, 0] - length[:, 1]), 95)
            ),
        },
    )


def metric(p, t, plane):
    x = p[t]
    a, b = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    d = np.linalg.norm(a, axis=1)
    area = np.linalg.norm(np.cross(a, b), axis=1) * 0.5
    uv = plane[:, 1:] - plane[:, :1]
    first = uv[:, 0] / d[:, None]
    second = (uv[:, 1] - first * ((a * b).sum(1) / d)[:, None]) * (d / (2 * area))[
        :, None
    ]
    jac = np.stack([first, second], axis=2)
    require((np.linalg.det(jac) > 0).all(), "inverted")
    err = abs(np.linalg.svd(jac, compute_uv=False) - 1).max(1)
    return {
        "area_rms": float(np.sqrt(np.average(err**2, weights=area))),
        "peak": float(err.max()),
        "over1": int((err > 0.01).sum()),
    }


def run(key):
    started = time.monotonic()
    src = BASE / "ensemble" / key
    target = BASE / "intrinsic" / key
    target.mkdir(exist_ok=False, parents=True)
    require(
        digest(src / "mesh.npz") == read(src / "report.json")["outputs"]["mesh.npz"],
        "source",
    )
    z = np.load(src / "mesh.npz")
    p, t = z["xyz_vox"], z["tri"]
    tri, label, size, result = unfold(p, t, z["twin_vertices"])
    after = metric(p, t, tri)
    require(after["over1"] == 0, "1 percent")
    result.update(
        before=metric(p, t, z["uv_px"]),
        after=after,
        charts=int(label.max() + 1),
        wh=size.tolist(),
        faces=len(t),
    )
    print(key, result, flush=True)
    owner = z["source_tile"]
    starts = z["tile_vertex_offsets"]
    parts = []
    names = read(SEAMS / f"stitch-{key[:4]}.json")["blocks"]
    for i, name in enumerate(names):
        srcdir = parent(tuple(map(int, name.split("_")[1:])), key[:2])
        parts.append(
            (
                i,
                srcdir,
                p[starts[i] : starts[i + 1]],
                t[owner == i] - starts[i],
                None,
                None,
                None,
            )
        )
    require(np.all(owner[1:] >= owner[:-1]), "ordering")
    img, hits, missed, delta = render(parts, tri, size)
    Image.fromarray(img).save(target / "CT0.png")
    np.savez_compressed(target / "metric.npz", uv_px=tri, label=label)
    result.update(
        source_sha256=digest(src / "mesh.npz"),
        missed=missed,
        samples=hits,
        occupied=int((img[:, :, 1] > 0).sum()),
        ct_error=delta,
        wall_s=time.monotonic() - started,
        outputs={f.name: digest(f) for f in target.iterdir()},
    )
    save(target / "report.json", result)


if __name__ == "__main__":
    run(sys.argv[1])
