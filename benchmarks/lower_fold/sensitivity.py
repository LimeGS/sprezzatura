"""Exploratory scale check inside the native CT crop, after the primary analysis.

Use only 64px children of the original 128px test partition. Keep the same
confidence and support thresholds. Compare two definitions of crop membership
and resample parent windows to reveal instability. Do not use these to fit UV.
"""

import json
import sys
from pathlib import Path

import numpy as np

import flat as f


def effects(angles, blocks):
    groups, remap = np.unique(blocks, return_inverse=True)
    rng = np.random.default_rng(1447)
    boot = rng.multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=3000
    )
    weights = np.vstack([np.ones(len(groups)), boot])[:, remap]

    def rms(a):
        z = np.exp(4j * a)
        means = weights @ z.mean(1)
        r = np.angle(z[None, :, :] * means[:, None, None].conj(), deg=True) / 4
        return np.sqrt(np.sum(weights * (r**2).mean(-1), axis=1) / weights.sum(1))

    summaries = {key: rms(value) for key, value in angles.items()}
    delta = summaries["all"] - summaries["original"]
    return {
        "windows": len(blocks),
        "parent_blocks": len(groups),
        "rms_deg": {key: float(v[0]) for key, v in summaries.items()},
        "change_deg": float(delta[0]),
        "block_bootstrap_percentiles_2_5_97_5_deg": np.percentile(
            delta[1:], [2.5, 97.5]
        ).tolist(),
    }


def evaluate(base, out, joint, n):
    _, mask, g = f.source(base, n)
    support = np.zeros_like(mask, dtype=bool)
    with np.load(joint / f"{n}.npz") as a:
        support[a["row"] - f.Y0, a["col"]] = True
    guided = np.load(out / f"guided{n}.npz")
    ids = guided["ids"]
    reference = np.load(out / f"ref{n}.npz")
    uv = np.load(out / f"native{n}.npy", "r")
    result = {}
    for width in (128, 64):
        samples = []
        for y0 in range(0, len(mask) - width + 1, width):
            for x0 in range(0, mask.shape[1] - width + 1, width):
                x, y = x0 + width // 2, y0 + width // 2
                if not support[y, x] or (x // 128 + y // 128) % 2 != 1:
                    continue
                s = np.s_[y0 : y0 + width, x0 : x0 + width]
                if (mask[s] > 0).mean() < 0.995:
                    continue
                k = ids[y // 64, x // 64]
                if not (
                    ids[
                        (y - 24) // 64 : (y + 24) // 64 + 1,
                        (x - 24) // 64 : (x + 24) // 64 + 1,
                    ]
                    == k
                ).all():
                    continue
                if (
                    not mask[y - 24 : y + 25, x].all()
                    or not mask[y, x - 24 : x + 25].all()
                ):
                    continue
                z = f.spectrum(np.array(g[s], dtype="f4"))
                if abs(z) < 0.09:
                    continue
                samples.append(
                    (
                        x,
                        y,
                        np.angle(z) / 4,
                        k,
                        (y // 128) * 1000 + x // 128,
                        support[s].mean(),
                    )
                )
        if not samples:
            raise ValueError("Empty CT region")
        x, y, a, k, blocks, fraction = np.array(samples).T
        x, y, k = x.astype(int), y.astype(int), k.astype(int)
        M = (
            np.stack(
                [uv[y, x + 24] - uv[y, x - 24], uv[y + 24, x] - uv[y - 24, x]], axis=-1
            )
            / 48
        )
        values = {}
        for name, J in [
            ("original", f.matrix(a)),
            ("continuous", M @ f.matrix(a)),
            ("cut_only", f.matrix(reference["rot"][k]) @ f.matrix(a)),
            ("all", f.matrix(guided["rot"][k]) @ M @ f.matrix(a)),
        ]:
            values[name] = np.arctan2(J[:, 1, :], J[:, 0, :])
        for region, keep in [("centre", fraction > 0), ("fully_inside", fraction == 1)]:
            if keep.sum() >= 2:
                result[f"{width}_{region}"] = effects(
                    {key: v[keep] for key, v in values.items()}, blocks[keep]
                )
    return result


if __name__ == "__main__":
    base, out, joint = map(Path, sys.argv[1:4])
    data = {n: evaluate(base, out, joint, n) for n in (90, 91)}
    (out / "sensitivity.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    print(data, flush=True)
