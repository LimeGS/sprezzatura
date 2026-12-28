"""Private offline inference. Diagnostic only. No solver feedback."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

root = Path(__file__).resolve().parents[1] / "fibres"
sys.path.insert(
    0, str(root / "atlas-fiber-2D-825f03472aac55d4537c592f906599806e69e647")
)
from atlas_fiber import export, model, splines


def project(xy, v, valid, own):
    x, y = xy.T
    r, c = np.floor(y).astype(int), np.floor(x).astype(int)
    inside = (r >= 0) & (r < v.shape[0] - 1) & (c >= 0) & (c < v.shape[1] - 1)
    c = np.clip(c, 0, v.shape[1] - 2)
    r = np.clip(r, 0, v.shape[0] - 2)
    use = (
        inside
        & own[r, c].astype(bool)
        & valid[r, c]
        & valid[r + 1, c]
        & valid[r, c + 1]
        & valid[r + 1, c + 1]
    )
    u, w = (x - c)[:, None], (y - r)[:, None]
    a, b, d, e = v[r, c], v[r, c + 1], v[r + 1, c], v[r + 1, c + 1]
    p = np.where(
        u + w <= 1,
        a + u * (b - a) + w * (d - a),
        e + (1 - u) * (d - e) + (1 - w) * (b - e),
    )
    return p, use


def predict(tag, net):
    out = root / tag
    z = np.load(out / "input.npz")
    image = z["image"]
    cv2.imwrite(str(out / "CT.png"), image)
    sets = []
    data = []
    for k in (0, 1):
        img = np.ascontiguousarray(np.rot90(image, k))
        fields = model.predict(net, img, views=1)
        traces = splines.trace(fields, img > 0, **net.thresholds)
        export.export(
            out / f"rot{k * 90}",
            img,
            fields,
            traces,
            settings={
                "weights_sha256": net.weights_sha256,
                "views": 1,
                "device": "cpu",
                "pitch_um": 8.64,
            },
        )
        samples = []
        n = 0
        across = 0
        long = 0
        for i, f in enumerate(traces):
            for j, span in enumerate(f["spans"]):
                x = np.asarray(span["points"])[:, :2]
                if k:
                    x = np.c_[image.shape[1] - 1 - x[:, 1], x[:, 0]]
                p, use = project(x, z["xyz_vox"], z["mask"], z["owned"])
                ok = use[1:] & use[:-1]
                dx = p[:, 0] - 3072
                cross = (dx[1:] * dx[:-1] <= 0) & ok
                across += int(cross.any())
                long += int((np.linalg.norm(np.diff(p, axis=0), axis=1)[ok] > 8).sum())
                samples.extend(
                    np.column_stack(
                        (
                            x[use],
                            p[use],
                            np.full((use.sum(), 2), (i, j)),
                            np.flatnonzero(use),
                        )
                    )
                )
                n += 1
        s = np.array(samples).reshape(-1, 8)
        sets.append(s[:, :2])
        np.save(out / f"rot{k * 90}/trace_xy_xyz_fiber_span_idx.npy", s)
        data.append(
            {
                "traces": len(traces),
                "spans": n,
                "links": sum(len(f["links"]) for f in traces),
                "points_owned": len(s),
                "spans_across_plane": across,
                "steps_over_8vox": long,
            }
        )
    for i in (0, 1):
        if len(sets[i]):
            data[i]["within3px_other_rotation"] = float(
                (cKDTree(sets[1 - i]).query(sets[i])[0] <= 3).mean()
            )
    print(tag, data, flush=True)
    return data


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net = model.load(root / "model.safetensors", device="cpu")
    if (
        net.weights_sha256
        != json.loads((root / "test.json").read_text())["weights_sha256"]
    ):
        raise ValueError("weights")
    results = {}
    for tag in ("AB90", "AB91", "CD90", "CD91"):
        results[tag] = predict(tag, net)
        (root / "results.json").write_text(json.dumps(results, indent=2))
