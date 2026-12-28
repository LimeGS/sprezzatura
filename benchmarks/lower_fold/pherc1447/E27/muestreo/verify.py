"""Check edge closure and errors using an independently gathered native CT stencil."""

import hashlib
import itertools
import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from build_band import receipts
from reference import (
    INTERIOR,
    KEYS,
    SITES,
    E,
    R,
    core,
    measure,
    positions,
    require,
    save,
    sha,
    summary,
)
from sampler import SeamSampler


def truth(xyz, proofs):
    # Independent raw byte offsets in ZYX order. Pack one 2^3 neighbourhood per query.
    q = xyz.reshape(-1, 3)[:, ::-1]
    start = np.floor(q).astype(int)
    offsets = np.indices((2, 2, 2)).reshape(3, -1).T
    k = (start[:, None] + offsets).reshape(-1, 3)
    require(
        (k[:, :1] < 32768).all() and (k[:, 1:] < 16384).all() and (k >= 0).all(),
        "reference address",
    )
    chunk = np.ravel_multi_index((k // 128).T, (256, 128, 128))
    order = np.argsort(chunk)
    cuts = np.r_[0, np.flatnonzero(np.diff(chunk[order])) + 1, len(order)]
    raw = np.zeros(len(k), "u1")
    root = R / "run/cache/698c5b1a32434e07d31ded3a70ec3e6a"
    for a, b in itertools.pairwise(cuts):
        i = order[a:b]
        label = "_".join(map(str, k[i[0]] // 128))
        digest = proofs[label]
        if digest == "sparse-fill":
            continue
        buf = (root / (label + ".bin")).read_bytes()
        require(
            hashlib.sha256(buf[32:]).hexdigest() == digest == buf[:32].hex(),
            "native bytes",
        )
        j = np.ravel_multi_index((k[i] % 128).T, (128, 128, 128))
        raw[i] = np.frombuffer(buf, dtype="u1")[32 + j]
    coords = np.vstack((np.arange(len(q)), (q - start).T))
    out = map_coordinates(
        raw.reshape(-1, 2, 2, 2),
        coords,
        order=1,
        output=float,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
    require(np.isfinite(out).all(), "outside CT neighbourhood")
    return out.reshape(xyz.shape[:-1])


def direct(m, pairs, sites, h):
    # Direct source triangle lookup from global vertex IDs, without cached corner weights.
    e = m["twin_vertices"][pairs].copy()
    e[:, 1] = e[:, 1, ::-1]
    xy = m["xyz_vox"][e]
    curve = xy[:, :, :1] + (xy[:, :, 1:] - xy[:, :, :1]) * sites[:, None]
    if h == 0:
        return curve
    target = (m["twin_tiles"][pairs].astype("i8") << 32) + m["twin_faces"][pairs]
    ids = np.searchsorted(
        (m["source_tile"].astype("i8") << 32) + m["source_face"], target
    )
    q = m["tri"][ids]
    third = q.sum(2) - e.sum(2)
    return curve + h * (m["xyz_vox"][third][:, :, None] - curve)


def compare(sample, ref):
    old = sample["png_gray"]
    new = sample["value"]
    return {
        "sites": new.size,
        "png_missing": int(np.isnan(old).sum()),
        "query_missing": int(np.isnan(new).sum()),
        "png_error": summary(old - ref),
        "query_error": summary(new - ref),
        "query_error_same_support": summary((new - ref)[np.isfinite(old)]),
    }


def verify(tag, kind="band"):
    start = time.monotonic()
    desc = json.loads(Path(f"{kind}-{tag}.json").read_text())
    patch = Path(f"{kind}-{tag}.npz")
    require(sha(patch) == desc["sha256"], "patch hash")
    engine = SeamSampler.open(E / "ensemble" / tag, patch)
    m = engine.mesh
    pairs = core(m)
    faces = engine.patch["face"][pairs]

    def take(sites, h=0.0):
        return engine.edge(pairs[:, None, None], np.arange(2)[None, :, None], sites, h)

    row = {"pairs": len(pairs), "sha256": desc["sha256"]}
    controls = [
        ("control", SITES, 0.0),
        ("interior", INTERIOR, 0.0),
        ("off_edge_0173", INTERIOR, 0.173),
        ("off_edge_0583", INTERIOR, 0.583),
    ]
    points = []
    for _, s, h in controls:
        points.append(direct(m, pairs, s, h))
    mark = engine.patch["mark"][m["tri"]]
    collar = np.flatnonzero(mark.any(1) & ~mark.all(1))
    w = np.broadcast_to([0.197, 0.311, 0.492], (len(collar), 3))
    points.append(np.einsum("ij,ijk->ik", w, m["xyz_vox"][m["tri"][collar]]))
    raw = truth(np.vstack([p.reshape(-1, 3) for p in points]), receipts(tag))
    references = np.split(raw, np.cumsum([p.size // 3 for p in points[:-1]]))
    for j, (name, s, h) in enumerate(controls):
        dist = points[j]
        sample = take(s, h)
        expected = references[j].reshape(dist.shape[:-1])
        stats = compare(sample, expected)
        stats["max_xyz"] = float(np.max(abs(sample["xyz_vox"] - dist)))
        require(
            stats["query_missing"] == 0
            and stats["max_xyz"] < 1e-8
            and stats["query_error"]["maximum"] <= 1e-7,
            "CT error",
        )
        if h == 0.0:
            stats["gap_native"] = measure(sample["png_gray"])
            stats["gap_query"] = measure(sample["value"])
            require(stats["gap_query"]["gap"]["maximum"] <= 1e-7, "edge gap")
            addr = positions(m, pairs, s)
            require(np.max(abs(sample["uv_px"] - addr)) < 1e-9, "UV identity")
        row[name] = stats
    band = engine.face(collar, w)
    row["transition"] = compare(band, references[-1])
    require(row["transition"]["query_missing"] == 0, "collar coverage")
    row["limit"] = {}
    for h in (1e-3, 1e-6, 1e-9):
        sample = take(np.array([0.419]), h)
        row["limit"][str(h)] = measure(sample["value"])
    site = np.array([0.419])
    q = positions(m, pairs, site)[:, :, 0]
    by_uv = engine.uv(faces, q)
    baseline = take(site)["value"][:, :, 0]
    row["uv_crosscheck"] = summary(baseline - by_uv["value"])
    require(row["uv_crosscheck"]["maximum"] < 1e-7, "UV conversion")
    outside = np.flatnonzero(~mark.any(1))[::101]
    other = engine.face(outside, np.broadcast_to([0.25, 0.25, 0.5], (len(outside), 3)))
    require(
        np.allclose(
            other["png_gray"], other["value"], rtol=0, atol=1e-12, equal_nan=True
        ),
        "PNG changed outside",
    )
    row["outside"] = {
        "sites": len(outside),
        "unsupported": int(np.isnan(other["value"]).sum()),
    }
    row["seconds"] = time.monotonic() - start
    row["max_rss_platform"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    prefix = "verification" if kind == "band" else "verification-" + kind
    save(Path(f"{prefix}-{tag}.json"), row)
    print(
        tag,
        row["control"]["gap_native"],
        row["interior"]["gap_query"],
        row["transition"],
        flush=True,
    )


if __name__ == "__main__":
    import sys

    for tag in sys.argv[1:] or KEYS:
        verify(tag)
