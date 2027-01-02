"""Repeat the identity test on rotated native CT crops. Do not change masks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import audit
import controls
import dataset
import multiscale as ms
import numpy as np
import tifffile
import wsm
from detector import KEEP
from identity import RADII, Field, solve


def remeasure(ct: np.ndarray, curves: dict[str, np.ndarray], predict) -> dict:
    # Compare the transfer and its unchanged source with exactly one prediction.
    centre = next(iter(curves.values()))
    start = np.clip(np.rint(centre[len(centre) // 2]).astype(int) - 48, 0, len(ct) - 96)
    patch = ct[tuple(slice(t, t + 96) for t in start)]
    band, phase = (
        np.rot90(grid, -1, axes=(1, 2))
        for grid in predict(np.rot90(patch, axes=(1, 2)))
    )
    raw = ct[::8, ::8, ::8]
    field = Field(ct, float(raw.mean()), float(raw.std()), start, 96, band, phase)
    row = {}
    for label, curve in curves.items():
        mid = np.array([len(curve) // 2])
        ev = solve(field, curve, mid, mid)
        row[label + "_supported"] = int(np.isfinite(ev.margin).sum())
        row[label + "_wins"] = int(ev.wins().sum())
        row[label + "_conflict"] = int(ev.conflict()[0])
        for j, r in enumerate(RADII):
            for key, values in vars(ev).items():
                v = values[0, j]
                row[f"{label}_{key}_{r}"] = float(v) if np.isfinite(v) else ""
    return row


def sample_paths(labels, seed: int):
    """One centre per nonempty stratum per cube. Keep both on the source chain."""
    rng = np.random.default_rng(seed)
    offsets, points = labels["offsets"], labels["local_zyx"]
    for label, mask in (
        ("withdrawn", labels["removed"]),
        ("retained", (labels["status"] == KEEP) & labels["assessed"]),
    ):
        indices = np.flatnonzero(mask)
        if indices.size:
            i = int(rng.choice(indices))
            k = np.searchsorted(offsets[1:], i, side="right")
            m = min(i - offsets[k], offsets[k + 1] - 1 - i, ms.LIMIT)
            yield label, i, points[i - m : i + m + 1]


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "checkpoint", "mlx-exporter", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument(
        "--originals-only",
        action="store_true",
        help="Repeat every assessable previously kept original",
    )
    args = cli.parse_args()
    if dataset.digest(args.checkpoint) != wsm.PIN:
        cli.error("wrong model digest")
    import apple

    apple.load(args.mlx_exporter, args.checkpoint)

    def read_cases(filename: str, select) -> set:
        with (args.run / filename).open() as stream:
            return {
                (r["cube"], int(r["first_index"]), int(r["second_index"]), r["kind"])
                for r in csv.DictReader(stream)
                if select(r)
            }

    prior = read_cases("prior_cases.csv", lambda r: True)
    changed = read_cases("controls.csv", lambda r: r["ms_keep"] != r["identity_keep"])
    if args.originals_only:
        focus = read_cases(
            "controls.csv",
            lambda r: (
                r["kind"] == "original"
                and r["ms_keep"] == "1"
                and int(r["supported"]) >= 2
            ),
        )
    else:
        focus = prior | changed
    trials, sample = [], []
    for seed, (file, _, _) in enumerate(dataset.cases(args.data)):
        name = file.stem
        ct = tifffile.memmap(file, mode="r")
        with np.load(args.run / (name + ".npz"), allow_pickle=False) as labels:
            points, offsets = labels["local_zyx"], labels["offsets"]
            if not args.originals_only:
                for group, i, curve in sample_paths(labels, seed):
                    scores = remeasure(ct, {"path": curve}, apple.predict)
                    sample.append(dict(cube=name, index=i, group=group, **scores))
            cases = sorted(k for k in focus if k[0] == name)
            if cases:
                signs = {
                    (i, j): s
                    for i, j, s in controls.pairs(points, offsets, labels["tree_id"])
                }
                for key in cases:
                    _, i, j, kind = key
                    paths = [("original", "original")]
                    if not args.originals_only:
                        paths.insert(0, ("trial", kind))
                    curves = {
                        label: ms.extend(points, offsets, i, j, signs[i, j], k)[0]
                        for label, k in paths
                    }
                    scores = remeasure(ct, curves, apple.predict)
                    trials.append(
                        dict(
                            cube=name,
                            first_index=i,
                            second_index=j,
                            kind=kind,
                            prior=int(key in prior),
                            changed=int(key in changed),
                            **scores,
                        )
                    )
        print(name, len(trials), len(sample), flush=True)
    if len(trials) != len(focus):
        raise ValueError("missing controls")
    args.out.mkdir(parents=True, exist_ok=False)
    if trials:
        audit.write_csv(args.out / "controls.csv", trials)
    if sample:
        audit.write_csv(args.out / "annotations.csv", sample)


if __name__ == "__main__":
    main()
