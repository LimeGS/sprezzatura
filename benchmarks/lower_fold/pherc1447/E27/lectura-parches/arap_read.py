"""Rebuild native CT support for the unweighted ARAP atlas of the E27 pilot."""

import json
import resource
import time
from pathlib import Path

import numpy as np
from build_band import locate, receipts, stencil, voxels
from edges import incidence, separate
from PIL import Image
from reference import INTERIOR, SITES, E, load, measure, require, save, sha
from sampler import SeamSampler


def data(tag):
    require(tag in ("AB90", "AB91"), "primary A only")
    m, _, src = load(tag)
    root = E / "parches" / tag
    r = json.loads((root / "report.json").read_text())
    pins = {name: sha(root / name) for name in ("CT0.png", "metric.npz")}
    require(all(v == r["outputs"][k] for k, v in pins.items()), "patch inputs")
    pins["mesh.npz"] = r["source_sha256"]
    require(r["source_sha256"] == src["outputs"]["mesh.npz"], "geometry")
    im = Image.open(root / "CT0.png")
    require(im.mode == "LA" and list(im.size) == r["wh"], "image")
    with np.load(root / "metric.npz") as z:
        uv = z["uv_px"]
        labels = z["labels"]
        require(
            labels.shape == (len(uv),) and len(np.unique(labels)) == r["charts"],
            "ARAP chart count",
        )
    require(uv.shape == m["uv_px"].shape and np.isfinite(uv).all(), "corners")
    return m, uv, np.asarray(im), pins, r, labels


def oriented(m, ids):
    v = (ids[..., None] % 3 + np.array([0, 1])) % 3
    e = m["tri"][(ids // 3)[..., None], v]
    xyz = m["xyz_vox"][e]
    require(np.array_equal(xyz[:, 0], xyz[:, 1, ::-1]), "edge XYZ")
    return xyz[:, 0]


def build(tag):
    start = time.monotonic()
    m, uv, _, pins, rec, _ = data(tag)
    face, corners, _ = locate(m)
    links, boundary, _ = incidence(m)
    tiles = m["source_tile"][boundary // 3]
    same = tiles[:, 0] == tiles[:, 1]
    old = boundary[same]
    # The first endpoint of side 0 and second endpoint of side 1 follow face order.
    twin = 3 * face + np.column_stack((corners[:, 0, 0], corners[:, 1, 1]))
    require(
        np.array_equal(
            np.sort(np.sort(twin, axis=1)[:, 0]),
            np.sort(np.sort(boundary[~same], axis=1)[:, 0]),
        )
        and set(map(tuple, np.sort(twin, axis=1)))
        == set(map(tuple, np.sort(boundary[~same], axis=1))),
        "explicit twins",
    )
    all_edges = np.vstack((links, twin))
    require(len(all_edges) == rec["edges"], "adjacencies")
    previous = separate(m, all_edges)
    m["uv_px"] = uv
    split = separate(m, all_edges)
    cuts = all_edges[split]
    new = ~previous[split]
    block = np.flatnonzero(split) >= len(links)
    require(
        len(cuts) == rec["cuts"] and block.sum() == len(twin) - rec["twin_joined"],
        "cut count",
    )
    oriented(m, cuts)
    oriented(m, old)
    mark = np.zeros(len(m["xyz_vox"]), bool)
    mark[m["tri"][np.vstack((cuts, old, twin)) // 3]] = True
    codes, primary, transition = stencil(m, mark)
    intensity, proofs = voxels(codes, receipts(tag))
    p = Path(tag + ".npz")
    require(not p.exists(), "use a fresh folder")
    np.savez_compressed(
        p,
        chart_halfedge_ids=cuts,
        original_halfedge_ids=old,
        face=face,
        corners=corners,
        mark=mark,
        addresses=codes,
        intensity=intensity,
        is_new=new,
        interblock=block,
    )
    save(
        p.with_suffix(".json"),
        {
            "inputs": pins,
            "sha256": sha(p),
            "source": proofs,
            "primary_faces": primary,
            "transition_faces": transition,
            "voxels": len(codes),
            "seconds": time.monotonic() - start,
        },
    )
    print(tag, len(codes), len(cuts), new.sum(), block.sum(), len(old), flush=True)


def reader(tag):
    m, uv, image, pins, _, labels = data(tag)
    m["labels"] = labels
    m.pop("shift_xy", None)
    m["uv_px"] = uv
    original = m["uv_px"][locate_arap(m)]
    m["twin_uv_px"] = original
    p = Path(tag + ".npz")
    desc = json.loads(p.with_suffix(".json").read_text())
    require(sha(p) == desc["sha256"] and desc["inputs"] == pins, "band identity")
    with np.load(p) as z:
        patch = dict(z)
    cuts = patch["chart_halfedge_ids"] // 3
    require(
        (labels[cuts[:, 0]] != labels[cuts[:, 1]]).all(),
        "cut within one chart",
    )
    return SeamSampler(m, image, patch)


def locate_arap(m):
    # Use the true ARAP coordinates for inter-block UVs, too.
    labels = (m["source_tile"].astype("i8") << 32) + m["source_face"]
    f = np.searchsorted(labels, (m["twin_tiles"].astype("i8") << 32) + m["twin_faces"])
    v = m["twin_vertices"]
    eq = m["tri"][f][:, :, None, :] == v[:, :, :, None]
    require((eq.sum(3) == 1).all(), "twin membership")
    return f[..., None], np.argmax(eq, axis=3)


def check(tag):
    from verify import truth

    start = time.monotonic()
    eng = reader(tag)
    proofs = receipts(tag)
    results = {}
    for kind in ("chart", "original"):
        ids = eng.patch[kind + "_halfedge_ids"]
        sites = np.r_[SITES, INTERIOR]
        xyz = oriented(eng.mesh, ids)
        points = (
            xyz[:, 0, None, :] * (1 - sites[:, None])
            + xyz[:, 1, None, :] * sites[:, None]
        )
        b = eng.cut(
            kind, np.arange(len(ids))[:, None, None], np.array([0, 1])[:, None], sites
        )
        require(
            np.array_equal(
                b["xyz_vox"], np.broadcast_to(points[:, None], b["xyz_vox"].shape)
            ),
            "paired XYZ",
        )
        require(
            (b["ct_fraction"] == 1).all()
            and np.isfinite(b["value"]).all()
            and np.array_equal(b["value"][:, 0], b["value"][:, 1]),
            "CT closure",
        )
        gray = truth(points, proofs)
        error = np.abs(gray - b["value"][:, 0])
        require(np.max(error) < 1e-6, "native samples")
        groups = {kind: np.ones(len(ids), bool)}
        if kind == "chart":
            groups.update(
                new=eng.patch["is_new"],
                between=eng.patch["interblock"],
                internal=~eng.patch["interblock"],
            )
        for name, sel in groups.items():
            results[name] = {
                "edges": int(sel.sum()),
                "max_error": float(error[sel].max()),
                "png": measure(b["png_gray"][sel]),
                "ct": measure(b["value"][sel]),
            }
    save(
        Path("check-" + tag + ".json"),
        {
            "groups": results,
            "check_s": time.monotonic() - start,
            "rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )
    print(tag, results["new"], flush=True)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        build(name)
        check(name)
