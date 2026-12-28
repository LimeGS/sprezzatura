"""Build a compact native CT support set for the entire face strip on both sides."""

import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

from reference import KEYS, R, load, require, save
from sampler import STRIDE, keys


def locate(m):
    # Keep exact source vertex and triangle identity. Only reverse the second half-edge.
    labels = (m["source_tile"].astype("i8") << 32) + m["source_face"]
    require((np.diff(labels) > 0).all(), "source order")
    wanted = (m["twin_tiles"].astype("i8") << 32) + m["twin_faces"]
    face = np.searchsorted(labels, wanted)
    require(np.array_equal(labels[face], wanted), "source incidence")
    q = m["tri"][face]
    e = m["twin_vertices"].copy()
    e[:, 1] = e[:, 1, ::-1]
    eq = e[:, :, :, None] == q[:, :, None, :]
    require((eq.sum(3) == 1).all(), "vertex incidence")
    c = np.argmax(eq, axis=3)
    corners = np.concatenate((c, 3 - c.sum(2, keepdims=True)), axis=2).astype("i1")
    require((np.sort(corners, 2) == [0, 1, 2]).all(), "corner order")
    uv = np.take_along_axis(m["uv_px"][face], c[:, :, :, None], axis=2)
    old = m["twin_uv_px"].copy()
    old[:, 1] = old[:, 1, ::-1]
    require(np.array_equal(uv, old), "UV correspondence")
    require(np.array_equal(m["xyz_vox"][e[:, 0]], m["xyz_vox"][e[:, 1]]), "paired XYZ")
    mark = np.zeros(len(m["xyz_vox"]), bool)
    mark[q] = True
    return face, corners, mark


def stencil(m, mark):
    use = mark[m["tri"]]
    selected = use.any(1)
    x = m["xyz_vox"][m["tri"][selected]]
    low = np.floor(x.min(1) - 1e-8).astype("i8")
    high = np.floor(x.max(1) + 1e-8).astype("i8") + 1
    dims = high - low + 1
    n = dims.prod(1)
    require(n.sum() < 30_000_000, "unexpected native support")
    idx = np.repeat(np.arange(len(low)), n)
    r = np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n)
    dx, dy, _ = dims[idx].T
    offset = np.stack((r % dx, r // dx % dy, r // (dx * dy)), axis=1)
    return (
        np.unique(keys(low[idx] + offset)),
        int(use.all(1).sum()),
        int((selected & ~use.all(1)).sum()),
    )


def receipts(tag):
    proofs = {}
    for z in [168, 169]:
        for y in [8, 9]:
            for x in [5, 6]:
                name = f"b_{z:04}_{y:04}_{x:04}"
                folder = (
                    R / ("h14" + tag[:2]) / name
                    if (z, y, x) == (168, 9, 5)
                    else R / "run/pilot" / name / tag[:2] / name
                )
                d = json.loads((folder / "done.json").read_text())
                for key, value in d["ct_sources"].items():
                    require(
                        proofs.setdefault(key, value) == value, "conflicting CT sources"
                    )
    return proofs


def voxels(addresses, proofs):
    xyz = (addresses[:, None] // STRIDE) % 65536
    chunk = keys(xyz // 128)
    order = np.argsort(chunk)
    bounds = np.r_[0, np.flatnonzero(np.diff(chunk[order])) + 1, len(order)]
    values = np.zeros(len(xyz), np.uint8)
    used = {}
    cache = R / "run/cache/698c5b1a32434e07d31ded3a70ec3e6a"
    for a, b in itertools.pairwise(bounds):
        idx = order[a:b]
        key = "_".join(map(str, (xyz[idx[0]] // 128)[::-1]))
        digest = proofs[key]
        used[key] = digest
        if digest == "sparse-fill":
            continue
        raw = (cache / (key + ".bin")).read_bytes()
        require(digest == raw[:32].hex() == hashlib.sha256(raw[32:]).hexdigest(), key)
        volume = np.frombuffer(raw, "u1", offset=32).reshape(128, 128, 128)
        x, y, z = (xyz[idx] % 128).T
        values[idx] = volume[z, y, x]
    return values, used


def build(tag, kind="band"):
    start = time.monotonic()
    m, _, d = load(tag)
    face, corners, mark = locate(m)
    extra = {}
    if kind == "full":
        from edges import incidence, separate

        links, open_pairs, _unpaired = incidence(m)
        splits = links[separate(m, links)]
        owner = m["source_tile"][open_pairs // 3]
        heritage = open_pairs[owner[:, 0] == owner[:, 1]]
        require(len(open_pairs) - len(heritage) == len(face), "boundary twins")
        split_edges = np.vstack([splits, heritage])
        mark[m["tri"][split_edges // 3]] = True
        extra = {"chart_halfedge_ids": splits, "original_halfedge_ids": heritage}
    codes, primary, transition = stencil(m, mark)
    values, used = voxels(codes, receipts(tag))
    path = Path(f"{kind}-{tag}.npz")
    require(not path.exists(), "use a new output directory")
    np.savez_compressed(
        path,
        **extra,
        face=face,
        corners=corners,
        mark=mark,
        addresses=codes,
        intensity=values,
        mesh_sha256=d["outputs"]["mesh.npz"],
        png_sha256=d["outputs"]["CT0.png"],
    )
    report = {
        "inputs": d["outputs"],
        "ct_sources": used,
        "pairs_with_guard": len(face),
        "primary_faces": primary,
        "transition_faces": transition,
        "source_voxels": len(codes),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "seconds": time.monotonic() - start,
    }
    save(Path(f"{kind}-{tag}.json"), report)
    print(
        tag,
        {
            k: v
            for k, v in report.items()
            if k not in ("ct_sources", "inputs", "sha256")
        },
        flush=True,
    )


if __name__ == "__main__":
    for tag in KEYS:
        build(tag)
