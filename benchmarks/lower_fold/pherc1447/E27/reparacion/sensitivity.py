"""Auxiliary sensitivity of margin, neighboring faces and float32 representation."""

import numpy as np
from campaign import require, save
from metrics import geom

from assembled27 import BASE
from separate27 import clearance, local, options, proper


def sensitive():
    with np.load(BASE / "base90.npz") as data:
        p, f, idx, fr = [data[k] for k in ("p", "f", "pair", "frozen")]
    verts = f[idx[0]].ravel()
    require(not np.isin(verts, fr).any(), "frozen")
    nearby, active = local(p, f, verts)
    fixed = p[verts].copy()
    _, a0, n0 = geom(p, nearby[active])
    report = {}
    for margin in (0.01, 0.005, 0.002, 0.001, 0.0005):
        p[verts] = fixed
        for rank, delta in enumerate(options(*p[f[idx[0]]], margin)):
            if np.linalg.norm(delta, axis=1).max() > 1:
                continue
            p[verts] = fixed + delta
            _, a1, n1 = geom(p, nearby[active])
            dot = (n0 * n1).sum(1)
            if dot.min() <= 0:
                continue
            count, gap = proper(p, nearby, active)
            if count or gap < 1e-8:
                continue
            local_clearance = float(clearance(*p[f[idx[0]]]))
            if local_clearance < margin - 1e-10:
                continue
            row = {
                "rank": rank,
                "max_change_deg": float(
                    np.degrees(np.arccos(np.clip(dot.min(), -1, 1)))
                ),
                "min_ratio": float((a1 / a0).min()),
                "max_ratio": float((a1 / a0).max()),
                "min_gap": gap,
                "pair_gap": local_clearance,
                "max_shift": float(np.linalg.norm(delta, axis=1).max()),
            }
            use = np.unique(nearby)
            for key, scale in (("vox", 1.0), ("um", 8.64)):
                candidate = p[use].copy()
                p[use] = (candidate * scale).astype("f4").astype(float) / scale
                errors, distance = proper(p, nearby, active)
                row["f32_" + key] = {"directed_hits": errors, "min_gap": distance}
                p[use] = candidate
            keys = verts[np.any(delta != 0, axis=1)]
            np.savez(
                BASE / f"margin-{margin}.npz",
                indices=keys,
                xyz_vox=p[keys],
                original_vox=fixed[np.any(delta != 0, axis=1)],
                rank=np.int64(rank),
                pair=idx,
                local_separation=np.float64(gap),
            )
            print(margin, row, flush=True)
            report[str(margin)] = row
            break
    save(BASE / "sensitivity.json", report)


if __name__ == "__main__":
    sensitive()
