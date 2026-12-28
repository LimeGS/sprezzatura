"""Replay selected local CT crossings on the E22 crop.

Usage: python bridges.py INPUTS REPLAY OUTPUT.json
INPUTS is the directory from stage.py. REPLAY contains jointout/ and out/.
Coordinates are zero-based, XYZ in global CT voxels, row/column in the
original TIFXYZ grid. These sites were selected after exploratory screening.
They cannot estimate prevalence or determine global sheet identity.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label, map_coordinates

# turn, original row, original column, half length in UV rows
SITES = [(90, 24301, 3058, 8), (91, 24414, 3375, 8), (91, 24406, 3386, 12)]
CONTACT = {90: (23586, 2812), 91: (23452, 2587)}


def runs(mask):
    change = np.diff(np.r_[0, mask.astype(int), 0])
    return [
        (a, b)
        for a, b in zip(np.where(change == 1)[0], np.where(change == -1)[0])
        if b - a >= 2
    ]


def profiles(cube):
    """Inspect the 81 unfiltered native Z lines in nine neighboring XZ slices."""
    radius = len(cube) // 2
    widths = []
    counts = []
    for y in range(radius - 4, radius + 5):
        last = len(widths)
        for x in range(radius - 4, radius + 5):
            v = cube[::-1, y, x]
            bands = runs(v > 100)
            for (_, b), (c, _) in itertools.pairwise(bands):
                if b > radius + 2 or c < radius - 1 or c - b > 14:
                    continue
                gaps = runs(v[b:c] < 60)
                if gaps:
                    widths.append(int(max(f - e for e, f in gaps)))
                    break
        counts.append(len(widths) - last)
    return {
        "tested": 81,
        "paired": len(widths),
        "paired_by_y": counts,
        "median_dark_run_vox": float(np.median(widths)) if widths else None,
        "central_increasing_z": cube[:, radius, radius].tolist(),
    }


def components(cube, endpoints, threshold):
    """Connectivity uses all 26 neighbors. Nearest raw voxels classify endpoints."""
    lab, _ = label(cube >= threshold, np.ones((3, 3, 3), dtype=bool))
    pos = np.rint(endpoints).astype(int)[:, ::-1] + len(cube) // 2
    if np.any((pos < 0) | (pos >= len(cube))):
        raise ValueError("central endpoints outside cube")
    a, b = map(int, lab[tuple(pos.T)])
    return {
        "separate": a > 0 and b > 0 and a != b,
        "occupied": [a > 0, b > 0],
        "sizes": [int((lab == t).sum()) if t else 0 for t in (a, b)],
    }


def load(replay, n):
    with np.load(replay / "jointout" / f"{n}.npz") as archive:
        r, c, orig = [archive[k] for k in ("row", "col", "old_xyz")]
    r0, c0 = r.min(), c.min()
    index = np.full((np.ptp(r) + 1, np.ptp(c) + 1), -1, dtype="i4")
    index[r - r0, c - c0] = np.arange(len(r), dtype="i4")
    xyz = orig.copy()
    with np.load(replay / "out" / f"accepted{n}.npz") as patch:
        ids = index[patch["row"] - r0, patch["col"] - c0]
        if (ids < 0).any() or not np.array_equal(orig[ids], patch["old_xyz"]):
            raise ValueError("patch does not correspond to the archived surface")
        xyz[ids] = patch["new_xyz"]

    def point(row, col):
        y, x = row - r0, col - c0
        if np.any((y < 0) | (y >= len(index))) or np.any(
            (x < 0) | (x >= index.shape[1])
        ):
            raise ValueError("outside mesh crop")
        ids = index[y, x]
        valid = (ids >= 0).all(1)
        valid &= np.r_[valid[1:], False] | np.r_[False, valid[:-1]]
        if not valid[len(valid) // 2]:
            raise ValueError("incomplete central lane")
        # Exclude incomplete lanes and rows without an adjacent strip of quads.
        safe = ids.clip(min=0)
        return xyz[safe], orig[safe], valid

    return point


def sample(ct, origin, xyz):
    return map_coordinates(
        ct,
        np.moveaxis((xyz - origin)[..., ::-1], -1, 0),
        output=np.float32,
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )


def audit(ct, origin, point, site):
    n, row, col, d = site
    q, old, valid = point(row + np.arange(-d, d + 1), col + np.arange(-6, 7)[:, None])
    mid = q[6, d]
    center = np.rint(mid).astype(int)
    offset = center - origin
    rel = q - center
    signal = sample(ct, origin, q)
    sizes = {}
    for radius in (11, 13, 15, 17, 21, 25):
        cube = ct[tuple(slice(j - radius, j + radius + 1) for j in offset[::-1])]
        if cube.shape != (radius * 2 + 1,) * 3:
            raise ValueError("incomplete CT cube")
        by_t = {}
        for t in (60, 70, 80, 90, 100):
            ends = rel[6, [0, -1]]
            if np.abs(np.rint(ends)).max() > radius:
                continue
            check = components(cube, ends, t)
            if radius == 13 and check["separate"]:
                lab, _ = label(cube >= t, np.ones((3, 3, 3)))
                co = np.rint(rel[:, [0, -1]]).astype(int) + radius
                inside = np.abs(rel).max(axis=(1, 2)) <= radius
                labels = lab[
                    tuple(co[..., ::-1].clip(0, radius * 2).transpose(2, 0, 1))
                ]
                good = (
                    inside
                    & valid
                    & (labels == labels[6]).all(1)
                    & (signal.min(1) < 60)
                    & (signal[:, [0, -1]].min(1) > 85)
                )
                check["same_crossing_column_offsets"] = (
                    np.flatnonzero(good) - 6
                ).tolist()
            by_t[str(t)] = check
        sizes[str(2 * radius + 1)] = by_t
        if radius == 13:
            lines = profiles(cube)
    return {
        "turn": -n,
        "row_col": [row, col],
        "half_rows": d,
        "center_xyz": center.tolist(),
        "original_xyz": old[6].tolist(),
        "final_xyz": q[6].tolist(),
        "original_ct": sample(ct, origin, old[6]).tolist(),
        "final_ct": signal[6].tolist(),
        "changed_centerline": int((q[6] != old[6]).any(1).sum()),
        "complete_lanes": int(valid.sum()),
        "changed_over_complete_lanes": int((q[valid] != old[valid]).any(2).sum()),
        "native_z": lines,
        "raw_components_by_side_threshold": sizes,
    }


def contact(ct, origin, point, n):
    row, col = CONTACT[n]
    q, old, valid = point(row + np.arange(-10, 11), col + np.arange(-3, 4)[:, None])
    signal = sample(ct, origin, q)
    if not valid.all():
        raise ValueError("incomplete contact strip")
    edges = np.linalg.norm(np.diff(q[:, 10:], axis=1), axis=2)
    return {
        "turn": -n,
        "row_col": [row, col],
        "xyz": q[3, 10].tolist(),
        "changed": int((q != old).any(2).sum()),
        "profile": signal[3].tolist(),
        "xyz_line": q[3].tolist(),
        "max_step_next_10_by_col": edges.max(1).tolist(),
        "row_before_step_by_col": (edges.argmax(1) + row).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "replay", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    origin = np.array(
        json.loads((args.inputs / "frame.json").read_text())["ct_origin_xyz"]
    )
    ct = np.load(args.inputs / "ct.npy", mmap_mode="r")
    sites = []
    pair = []
    for n in (90, 91):
        point = load(args.replay, n)
        sites.extend(audit(ct, origin, point, s) for s in SITES if s[0] == n)
        pair.append(contact(ct, origin, point, n))
        del point
    distance = float(np.linalg.norm(np.subtract(pair[0]["xyz"], pair[1]["xyz"])))
    report = {
        "scope": "Selected local CT crossings. Not unique sheet identities or a prevalence estimate.",
        "sites": sites,
        "near_contact": pair,
        "contact_distance_vox": distance,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
