"""Locate the five distant roots. Vary only field smoothing in the ray diagnostic."""

from pathlib import Path

import numpy as np
from edge import npy_hash, sample
from local27 import BASE, inputs, parent, read, require, save
from scipy.ndimage import gaussian_filter

from probe import root


def check():
    z = dict(np.load("profile.npz"))
    d = dict(np.load(BASE / "identidad/anchors.npz"))
    query = z["xyz"]
    direction = z["gradient"] / np.linalg.norm(z["gradient"], axis=1)[:, None]
    ix = z["anchor_row"]
    require(np.array_equal(query, d["xyz"][ix]), "ordering")
    idx = z["root_to_A"] > 2.0
    block = parent((169, 9, 5), "AB")
    rec = read(block / "done.json")
    field = inputs(rec, False)
    require(npy_hash(field) == rec["field_sha256"], "source")
    axis = np.array(read(block / "turn_-090/config.json")["turn"]["umbilicus"]) / 8.64
    low = (np.array(rec["input_lo_zyx"]) * 2 + [0, 480, 0])[::-1]
    sensitivity = []
    for sigma in (0.0, 1.0):
        w = field if sigma == 0 else gaussian_filter(field.astype(float), sigma)

        def level(p, w=w):
            x, y = (np.interp(p[..., 2], axis[:, 2], axis[:, i]) for i in [0, 1])
            angle = (np.arctan2(p[..., 1] - y, p[..., 0] - x) / (2 * np.pi)) % 1
            return sample(w, (p - low) / 2) / 1.016 + angle + 90

        count, offset = root(query, direction, level)
        c2, s2 = root(query, direction, level, 769)
        require(
            np.array_equal(count, c2)
            and np.allclose(offset, s2, atol=1e-8, rtol=0, equal_nan=True),
            "resolution",
        )
        if not sigma:
            require(
                np.array_equal(count, z["root_count"])
                and np.allclose(offset, z["nearest_root_signed"], equal_nan=True),
                "root control",
            )
        sensitivity.append(
            {
                "sigma": sigma,
                "counts": np.bincount(count).tolist(),
                "five_counts": count[idx].tolist(),
                "five_nearest": offset[idx].tolist(),
                "five_residual": level(query[idx]).tolist(),
                "five_gap_to_obj_hit": abs(z["ray"][idx, 0] - offset[idx]).tolist(),
            }
        )
    old = {
        name: d[name][ix[idx], 0].tolist()
        for name in ("raw", "smooth", "joint", "A", "A_before", "C", "C_before")
    }
    ray = np.select(
        [~np.isfinite(z["ray"]).all(1), abs(z["ray"][:, 1] - z["ray"][:, 0]) <= 1e-4],
        [0, 1],
        2,
    )
    matrix = np.zeros((4, 3), int)
    np.add.at(matrix, (z["root_count"], ray), 1)
    out = {
        "matrix": matrix.tolist(),
        "sensitivity": sensitivity,
        "nearest_root_beyond_2_and_far_from_A": int(
            ((abs(z["nearest_root_signed"]) > 2) & idx).sum()
        ),
        "five_indices": d["index"][ix[idx]].tolist(),
        "five_row_col": np.column_stack(
            (d["row"][ix[idx]], d["col"][ix[idx]])
        ).tolist(),
        "xyz": query[idx].tolist(),
        "five_distances": old,
        "anchor_ct": d["ct"][ix[idx]].tolist(),
        "obj_hit_ct": z["ct_hit"][idx].tolist(),
        "obj_signed": z["ray"][idx, 0].tolist(),
    }
    save(Path("smooth.json"), out)
    print(out)


if __name__ == "__main__":
    check()
