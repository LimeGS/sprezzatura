"""Repeat each prior transfer and its original on the same rotated native CT patch."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile

import audit
import controls
import dataset
import multiscale as ms
import recovery as rc
import wsm


def remeasure(
    ct: np.ndarray,
    curve: np.ndarray,
    origin: np.ndarray,
    band: np.ndarray,
    phase: np.ndarray,
) -> dict:
    local = curve - origin
    b = wsm.sample(band, local)
    p = wsm.sample(phase, local)
    inside = ((local >= 0) & (local <= len(phase) - 1)).all(1)
    b[~inside] = 0
    p[~inside] = np.nan
    normal = rc.sample_normals(curve, tuple(origin), len(phase), phase)
    raw = ct[::8, ::8, ::8]
    mean, sd = float(raw.mean()), float(raw.std())
    z = (wsm.sample(ct, curve) - mean) / sd
    mid = np.array([len(curve) // 2])
    ev = ms.evaluate(ct, mean, sd, curve, mid, mid, normal, b, p, z)
    return {key: int(value[0]) for key, value in vars(ev).items()}


def revisit(
    ct: np.ndarray,
    points: np.ndarray,
    offsets: np.ndarray,
    i: int,
    j: int,
    sign: int,
    predict,
) -> dict:
    trial, mid = ms.extend(points, offsets, i, j, sign, "gradual")
    original, _ = ms.extend(points, offsets, i, j, sign, "original")
    start = np.clip(np.rint(trial[mid]).astype(int) - 48, 0, len(ct) - 96)
    patch = ct[tuple(slice(t, t + 96) for t in start)]
    band, phase = (
        np.rot90(grid, -1, axes=(1, 2))
        for grid in predict(np.rot90(patch, axes=(1, 2)))
    )
    row = {}
    for kind, curve in (("trial", trial), ("original", original)):
        values = remeasure(ct, curve, start, band, phase)
        row.update({kind + "_" + k: v for k, v in values.items()})
    return row


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "checkpoint", "mlx-exporter", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    if dataset.digest(args.checkpoint) != wsm.PIN:
        cli.error("wrong model digest")
    import apple

    apple.load(args.mlx_exporter, args.checkpoint)
    with (args.run / "prior_cases.csv").open() as stream:
        focus = list(csv.DictReader(stream))
    rows = []
    for file, _, _ in dataset.cases(args.data):
        cases = [r for r in focus if r["cube"] == file.stem]
        if not cases:
            continue
        with np.load(args.run / (file.stem + ".npz"), allow_pickle=False) as labels:
            points, offsets, trees = (
                labels["local_zyx"],
                labels["offsets"],
                labels["tree_id"],
            )
        signs = {(i, j): s for i, j, s in controls.pairs(points, offsets, trees)}
        ct = tifffile.memmap(file, mode="r")
        for case in cases:
            i, j = int(case["first_index"]), int(case["second_index"])
            row = revisit(ct, points, offsets, i, j, signs[i, j], apple.predict)
            rows.append(dict(cube=file.stem, first_index=i, second_index=j, **row))
            print(
                file.stem,
                i,
                j,
                row["trial_conflict"],
                row["original_conflict"],
                flush=True,
            )
    if not rows or len(rows) != len(focus):
        raise ValueError("missing prior cases")
    audit.write_csv(args.out, rows)


if __name__ == "__main__":
    main()
