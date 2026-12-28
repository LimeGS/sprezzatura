"""Sample CT profiles across proper paired-turn crossings. Use after audit_crossings."""

import argparse
import json
import mmap
import resource
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


class Volume:
    """CT and W in native, global CT voxel coordinates."""

    def __init__(self, volumes, axis):
        self.frame = json.loads((volumes / "frame.json").read_text())
        self.arrays = {
            k: np.load(volumes / f"{k}.npy", mmap_mode="r") for k in ("ct", "field")
        }
        self.axis = (
            np.asarray(json.loads(axis.read_text()), float) / self.frame["voxel_um"]
        )
        if not np.all(np.diff(self.axis[:, 2]) > 0):
            raise ValueError("Axis must be sorted in Z")

    def sample(self, key, p):
        v = self.arrays[key]
        q = (p - np.asarray(self.frame[key + "_origin_xyz"])) / self.frame[
            key + "_spacing_xyz"
        ]
        x = map_coordinates(
            v,
            np.moveaxis(q[..., ::-1], -1, 0),
            order=1,
            prefilter=False,
            output=np.float32,
            cval=np.nan,
        )
        v._mmap.madvise(mmap.MADV_DONTNEED)
        return x

    def phase(self, p):
        x, y = (np.interp(p[..., 2], self.axis[:, 2], self.axis[:, i]) for i in (0, 1))
        return ((np.arctan2(p[..., 1] - y, p[..., 0] - x) / (2 * np.pi)) % 1).astype(
            "f4"
        )


def probes(z, volumes):
    if not len(z["xyz"]):
        return {
            "n": 0,
            "root_within_32": 0,
            "distinct_ct_peaks": 0,
            "distinct_and_six_vertices_bright": 0,
            "examples": [],
        }

    sample = volumes.sample
    phase = volumes.phase
    p = z["xyz"]
    r = z["level"] + 90.0
    toward = np.where(r < -0.5, 1.0, -1.0)
    target = np.where(r < -0.5, 0.0, -1.0)
    step = np.arange(-12, 32.01, 0.5)
    field = []
    values = []
    normals = []
    for j in range(0, len(p), 64):
        sl = slice(j, j + 64)
        q = p[sl]
        offs = np.eye(3) * 2
        diff = sample("field", q[:, None] + offs) - sample("field", q[:, None] - offs)
        axis = (
            diff
            / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-8)
            * toward[sl, None]
        )
        pts = q[:, None] + axis[:, None] * step[None, :, None]
        field.append(sample("field", pts) / 1.016 + phase(pts) + 90.0)
        values.append(sample("ct", pts))
        normals.append(axis)
    f = np.concatenate(field)
    v = np.concatenate(values)
    axis = np.concatenate(normals)
    diff = (f - target[:, None]) * toward[:, None]
    roots = (diff[:, :-1] < 0) & (diff[:, 1:] >= 0) & (step[:-1] >= 0)
    ids = np.flatnonzero(roots.any(1))
    j = roots[ids].argmax(1)
    t = -diff[ids, j] / (diff[ids, j + 1] - diff[ids, j])
    d = step[j] + 0.5 * t
    root = p[ids] + d[:, None] * axis[ids]
    probe = sample("ct", root)
    minimum = np.min(
        np.where((step[None, :] >= 0) & (step[None, :] <= d[:, None]), v[ids], np.inf),
        axis=1,
    )
    monotonic = (
        np.min(
            np.where(
                (step[1:][None, :] > 0) & (step[1:][None, :] <= d[:, None]),
                np.diff(diff[ids], axis=1),
                np.inf,
            ),
            axis=1,
        )
        >= -0.001
    )
    clear = (
        (d >= 4) & (minimum < 60) & (z["ct"][ids] >= 100) & (probe >= 100) & monotonic
    )
    support = clear & (z["ct90"][ids].min(1) >= 80) & (z["ct91"][ids].min(1) >= 80)
    report = {
        "n": len(r),
        "root_within_32": len(ids),
        "distinct_ct_peaks": int(clear.sum()),
        "distinct_and_six_vertices_bright": int(support.sum()),
        "examples": [],
    }
    for u in np.argsort(
        np.where(support, minimum - np.minimum(probe, z["ct"][ids]), np.inf)
    ):
        if len(report["examples"]) >= 8 or not support[u]:
            break
        i = ids[u]
        if any(np.linalg.norm(p[i] - e["xyz"]) < 20 for e in report["examples"]):
            continue

        def vals(x):
            return [round(float(a), 4) if np.isfinite(a) else None for a in x]

        report["examples"].append(
            {
                "xyz": p[i].tolist(),
                "uv90": z["uv90"][i].tolist(),
                "uv91": z["uv91"][i].tolist(),
                "level": float(z["level"][i]),
                "ct": float(z["ct"][i]),
                "axis": axis[i].tolist(),
                "min_ct": float(minimum[u]),
                "nominal_shift_vox": float(d[u]),
                "other_nominal_xyz": root[u].tolist(),
                "other_nominal_level": float(target[i] - 90),
                "other_nominal_ct": float(probe[u]),
                "ct_from_minus12_to_32": vals(v[i, ::2]),
                "res90_from_minus12_to_32": vals(f[i, ::2]),
            }
        )
    report["peak_mib"] = resource.getrusage(0).ru_maxrss / 1024
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("volumes", "axis", "pairs", "result"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    with np.load(args.pairs) as pairs:
        scores = probes(dict(pairs), Volume(args.volumes, args.axis))
    args.result.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in scores.items() if k != "examples"})
