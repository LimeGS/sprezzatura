"""Measure native PNG bilinear values in the exported pixel-centre coordinate convention."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

KEYS = ("AB90", "AB91", "CD90", "CD91")
SITES = np.array([0.0, 0.5, 1.0])
INTERIOR = np.array([0.071, 0.263, 0.419, 0.677, 0.931])
E = Path(os.environ.get("E", "."))
R = Path(os.environ.get("R", "."))


def require(check, detail):
    if not check:
        raise ValueError(str(detail))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, d):
    path.write_text(json.dumps(d, sort_keys=True, allow_nan=False, indent=2) + "\n")


def load(tag):
    base = E / "ensemble" / tag
    report = json.loads((base / "report.json").read_text())
    for name in ("mesh.npz", "CT0.png"):
        require(sha(base / name) == report["outputs"][name], name)
    image = Image.open(base / "CT0.png")
    require(image.mode == "LA" and list(image.size) == report["size_wh"], "PNG")
    with np.load(base / "mesh.npz") as src:
        mesh = dict(src)
    require(mesh["pitch_um"] == 8.64, "pitch")
    return mesh, np.asarray(image), report


def core(mesh):
    xyz = mesh["xyz_vox"][mesh["twin_vertices"]]
    require(np.array_equal(xyz[:, 0], xyz[:, 1, ::-1]), "geometric seam")
    x = xyz[:, 0].mean(1)
    return np.flatnonzero(
        ((x >= [2560, 4576, 21504]) & (x < [3584, 5600, 21760])).all(1)
    )


def bilinear(img, query):
    q = query.reshape(-1, 2)
    base = np.floor(q).astype(int)
    d = q - base
    alpha = np.zeros(len(q))
    gray = np.zeros(len(q))
    for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        weight = (d[:, 0] if x else 1.0 - d[:, 0]) * (d[:, 1] if y else 1.0 - d[:, 1])
        u, v = (base + [x, y]).T
        ok = (u >= 0) & (v >= 0) & (u < img.shape[1]) & (v < img.shape[0])
        sample = img[v[ok], u[ok]]
        w = weight[ok] * (sample[:, 1] / 255.0)
        alpha[ok] += w
        gray[ok] += w * sample[:, 0]
    value = np.divide(gray, alpha, out=np.full(len(q), np.nan), where=alpha > 1e-6)
    return value.reshape(query.shape[:-1]), alpha.reshape(query.shape[:-1])


def positions(mesh, pairs, sites):
    uv = mesh["twin_uv_px"][pairs].copy()
    uv[:, 1] = uv[:, 1, ::-1]
    return uv[:, :, :1, :] * (1 - sites[:, None]) + uv[:, :, 1:, :] * sites[:, None]


def summary(data):
    x = np.abs(data.ravel())
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "maximum": float(x.max()),
    }


def measure(gray):
    a, b = gray[:, 0], gray[:, 1]
    return {
        "samples_per_side": a.size,
        "missing_left": int(np.isnan(a).sum()),
        "missing_right": int(np.isnan(b).sum()),
        "missing_both": int(np.isnan(a + b).sum() - (np.isnan(a) ^ np.isnan(b)).sum()),
        "missing_either": int(np.isnan(a + b).sum()),
        "gap": summary(a - b),
    }


if __name__ == "__main__":
    for tag in KEYS:
        mesh, image, report = load(tag)
        pairs = core(mesh)
        result = {"pairs": len(pairs), "inputs": report["outputs"]}
        for name, sites in [("endpoints_and_midpoint", SITES), ("interior", INTERIOR)]:
            q = positions(mesh, pairs, sites)
            gray, alpha = bilinear(image, q)
            result[name] = measure(gray)
        save(Path(f"reference-{tag}.json"), result)
        print(tag, result["endpoints_and_midpoint"], flush=True)
