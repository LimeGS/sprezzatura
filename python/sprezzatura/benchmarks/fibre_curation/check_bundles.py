"""Repeat the bundle vote on a rotated, independently cropped WSM prediction."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, zoom
import tifffile

import audit
import bundles as b
import controls
import dataset
import multiscale
import wsm


def sample(grid: np.ndarray, points: np.ndarray, start: np.ndarray) -> np.ndarray:
    coords = (points - start + 0.5) * (len(grid) / 160) - 0.5
    values = wsm.sample(grid, coords)
    values[((coords < 0) | (coords > len(grid) - 1)).any(1)] = np.nan
    return values


def remeasure(
    ct: np.ndarray,
    bank: b.Bank,
    z: np.ndarray,
    path: np.ndarray,
    exclude: np.ndarray,
    predict,
) -> dict:
    # Preserve space for all witnesses up to 48 voxels away from the trace.
    centre = path[2]
    start = np.clip(np.rint(centre).astype(int) - 80, 0, len(ct) - 160)
    patch = ct[tuple(slice(t, t + 160) for t in start)]
    raw = gaussian_filter(patch, sigma=0.65, output=np.float32)
    crop = (
        zoom(raw, 96 / 160, order=1, mode="nearest", grid_mode=True)
        .round()
        .astype("u1")
    )
    band, phase = (
        np.rot90(grid, -1, axes=(1, 2)) for grid in predict(np.rot90(crop, axes=(1, 2)))
    )
    w = sample(band, bank.points, start)
    p = sample(phase, bank.points, start)
    ev = b.follow(
        bank,
        path[None],
        exclude[None],
        b.Samples(z, w, p),
        sample(phase, centre[None], start),
    )
    result = {k: v[0].item() if np.isfinite(v[0]) else "" for k, v in vars(ev).items()}
    return dict(
        assessed=int(ev.assessed()[0]), conflict=int(ev.conflict()[0]), **result
    )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "checkpoint", "mlx-exporter", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    if dataset.digest(args.checkpoint) != wsm.PIN:
        cli.error("wrong model digest")
    import apple

    apple.load(args.mlx_exporter, args.checkpoint)

    def key(r):
        return r["cube"], int(r["first_index"]), int(r["second_index"]), r["kind"]

    with (args.run / "prior_cases.csv").open() as stream:
        prior = {key(r) for r in csv.DictReader(stream)}
    with (args.run / "controls.csv").open() as stream:
        changed = {
            key(r) for r in csv.DictReader(stream) if r["seg_keep"] != r["bundle_keep"]
        }
    focus = changed | prior
    rows = []
    for f, _, _ in dataset.cases(args.data):
        cases = sorted(k for k in focus if k[0] == f.stem)
        if not cases:
            continue
        with np.load(args.run / (f.stem + ".npz"), allow_pickle=False) as d:
            points, offsets, trees = d["local_zyx"], d["offsets"], d["tree_id"]
        bank = b.Bank.build(points, offsets, trees)
        signs = {(i, j): s for i, j, s in controls.pairs(points, offsets, trees)}
        ct = tifffile.memmap(f, mode="r")
        raw = ct[::8, ::8, ::8]
        z = (wsm.sample(ct, points) - float(raw.mean())) / float(raw.std())
        for case in cases:
            name, i, j, kind = case
            curve, mid = multiscale.segment(points, offsets, i, j, signs[i, j], kind)
            exclude = trees[np.searchsorted(offsets[1:], [i, j], side="right")]
            row = remeasure(
                ct, bank, z, curve[mid + b.STATIONS], exclude, apple.predict
            )
            rows.append(
                dict(
                    cube=name,
                    first_index=i,
                    second_index=j,
                    kind=kind,
                    prior=int(case in prior),
                    changed=int(case in changed),
                    **row,
                )
            )
            print(name, i, j, kind, row["assessed"], row["conflict"], flush=True)
    if len(rows) != len(focus):
        raise ValueError("missing trial")
    if rows:
        audit.write_csv(args.out, rows)


if __name__ == "__main__":
    main()
