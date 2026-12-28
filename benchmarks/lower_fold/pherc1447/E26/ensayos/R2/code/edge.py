"""Reuse E25 rays with freshly verified field and CT crops. Frozen odd-X holdout."""

import hashlib
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from campaign import KIT, PILOT, block, read, require, save

sys.path.insert(0, str(KIT / "tools"))
from full import T, detect, hits, mesh, sample
from native_sources import CT, FIELD, CTStore, Field


def matched(tiff, vol, co, pos, axis, d, keep):
    owned = np.load(tiff / "owned.npy").astype(bool)
    y, x = np.nonzero(owned)
    require(2 * len(x) == len(keep), "ownership")
    both = keep.reshape(2, -1).all(0)
    origin = [y.min(), x.min()]
    target = tiff.parents[2]
    for arm, points in [("A", pos), ("C", pos + axis * d[:, None])]:
        values = sample(vol, points - co)
        require(np.isfinite(values).all(), "CT support")
        samples = np.zeros(len(keep))
        samples[keep] = values
        gray = np.zeros((*owned.shape, 2), dtype="u1")
        gray[y[both], x[both], 0] = np.rint(samples.reshape(2, -1).mean(0)[both]).clip(
            0, 255
        )
        gray[y[both], x[both], 1] = 255
        Image.fromarray(gray[y.min() : y.max() + 1, x.min() : x.max() + 1]).save(
            target / f"{arm}{tiff.name[-2:]}-matched.png"
        )
    return {
        "complete_cells": int(both.sum()),
        "owned_cells": len(x),
        "origin_yx": list(map(int, origin)),
    }


def rays(field, vol, fo, co, base, other, tiff=None):
    v, t = base
    p = np.ascontiguousarray(v[t].mean(1))
    g = np.ascontiguousarray(
        np.stack(
            [
                sample(field, (p - fo + a) / 2) - sample(field, (p - fo - a) / 2)
                for a in np.eye(3)
            ],
            1,
        )
    )
    norm = np.linalg.norm(g, axis=1)
    good = np.isfinite(norm) & (norm > 0.001)
    g[good] /= norm[good, None]
    g[~good] = [1, 0, 0]
    old = hits(p, g, v, t)
    new = hits(p, g, *other)

    def unique(d):
        return np.isfinite(d).all(1) & ((d[:, 1] - d[:, 0]) <= 0.0001)

    keep = (
        good
        & unique(old)
        & (abs(old[:, 0]) < 0.0001)
        & unique(new)
        & (abs(new[:, 0]) <= 2)
    )
    accepted = np.ones(len(p), dtype=bool)
    rejected = {}
    for key, valid in [
        ("gradient", good),
        ("base_ray", unique(old)),
        ("base_offset", abs(old[:, 0]) < 0.0001),
        ("candidate_ray", unique(new)),
        ("shift", abs(new[:, 0]) <= 2),
    ]:
        rejected[key] = int((accepted & ~valid).sum())
        accepted &= valid
    require(np.array_equal(accepted, keep), "ray classification")
    require(int(co[0]) % 2 == 0, "CT parity")
    d = new[keep, 0]
    pos, axis = p[keep], g[keep]
    errors = []
    why = np.zeros(5, dtype=int)
    for i in range(0, len(pos), 1200):
        s = slice(i, i + 1200)
        q = pos[s, None] + T[None, :, None] * axis[s, None]
        e, w = detect(sample(vol[:, :, 1::2], (q - co - [1, 0, 0]) / [2, 1, 1]))
        why += np.bincount(w, minlength=5)
        errors.append(np.column_stack((-e, d[s] - e))[w == 0])
    result = {
        "total": len(p),
        "rejected": rejected,
        "matched": len(d),
        "valid": int(why[0]),
        "reasons": why.tolist(),
    }
    if tiff is not None:
        result.update(matched(tiff, vol, co, pos, axis, d, keep))
    if why[0]:
        a = np.abs(np.vstack(errors))
        result.update(
            p95_vox=np.percentile(a, 95, axis=0).tolist(), mae_vox=a.mean(0).tolist()
        )
    return result


def npy_hash(a):
    buf = io.BytesIO()
    np.save(buf, a)
    return hashlib.sha256(buf.getbuffer()).hexdigest()


def run(root):
    field = Field(FIELD, root / "cache")
    ct = CTStore(CT, root / "cache", sparse=True)
    result = {}
    for c in sorted(PILOT):
        name = block(c)
        a, b = [root / "pilot" / name / group / name for group in ("AB", "CD")]
        base, other = [read(path / "done.json") for path in (a, b)]
        for n in (-90, -91):
            key = f"{name}/{n}"
            if any(d["levels"][str(n)]["status"] != "atlas" for d in (base, other)):
                result[key] = {"missing_pair": True}
                continue
            if not any(
                k.startswith(name + "/") and "total" in x for k, x in result.items()
            ):
                lo = np.array(base["input_lo_zyx"])
                low = np.array(base["ct_lo_zyx"])
                w = field.read(lo, np.array(base["input_hi_zyx"]))
                v = ct.read(low, np.array(base["ct_hi_zyx"]))
                require(
                    npy_hash(w) == base["field_sha256"]
                    and npy_hash(v) == base["ct_sha256"],
                    name,
                )
                fo = np.rint(field.origin / 8.64) + lo[::-1] * 2
                co = (
                    np.rint(
                        np.array(field.meta["attributes"]["ct_origin_xyz_um"]) / 8.64
                    )
                    + low[::-1]
                )
            result[key] = rays(
                w,
                v,
                fo,
                co,
                mesh(a / f"turn_{n:04d}"),
                mesh(b / f"turn_{n:04d}"),
                a / f"turn_{n:04d}",
            )
        save(root / "edges.partial.json", result)
    save(root / "edges.json", result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
