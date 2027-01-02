"""Test sensitivity to CT scale and orientation on a fixed sample from each cube."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import audit
import dataset
import numpy as np
import recheck
import recovery
import tifffile
import wsm
from detector import KEEP, RADIUS


def sample(labels, rng: np.random.Generator, *, tracking: bool = False):
    """Draw up to two bins per stratum per cube with probability by length."""
    offsets = labels["offsets"]
    ix = recovery.interior(offsets, RADIUS)
    steps = np.repeat(labels["step_um"], np.diff(offsets))
    if tracking:
        groups = (
            ("added", labels["added"]),
            ("removed", labels["removed"]),
            (
                "retained",
                (labels["previous"] == KEEP)
                & (labels["status"] == KEEP)
                & labels["assessed"],
            ),
        )
    else:
        groups = (
            ("recovered", labels["recovered"]),
            ("retained", (labels["baseline"] == KEEP) & (labels["status"] == KEEP)),
        )
    for name, mask in groups:
        valid = ix[mask[ix]]
        if len(valid):
            p = steps[valid]
            for i in rng.choice(
                valid, min(2, len(valid)), replace=False, p=p / p.sum()
            ):
                yield name, int(i)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "checkpoint", "mlx-exporter", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument(
        "--tracking", action="store_true", help="sample the two-way tracking strata"
    )
    args = cli.parse_args()
    if dataset.digest(args.checkpoint) != wsm.PIN:
        cli.error("wrong model digest")
    import apple

    apple.load(args.mlx_exporter, args.checkpoint)
    extra = []
    if not args.tracking:
        with (args.run / "additional.csv").open() as source:
            extra = list(csv.DictReader(source))
    rng = np.random.default_rng(40031)
    results = []
    for file, _, _ in dataset.cases(args.data):
        cube = file.stem
        ct = tifffile.memmap(file, mode="r")
        with np.load(args.run / (cube + ".npz"), allow_pickle=False) as labels:
            offsets, points = labels["offsets"], labels["local_zyx"]
            cases = list(sample(labels, rng, tracking=args.tracking))
        cases.extend(
            ("exchange", int(row["bin_index"])) for row in extra if row["cube"] == cube
        )
        for group, i in cases:
            cid = np.searchsorted(offsets[1:], i, side="right")
            event = {"cube": cube, "bin_index": i, "chain": cid}
            if min(i - offsets[cid], offsets[cid + 1] - 1 - i) < RADIUS:
                row = {
                    "cube": cube,
                    "bin_index": i,
                    "assessed": 0,
                    "repeated": 0,
                    "priority_again": 0,
                    "peak_turns": "",
                }
                row["short"] = 1
            else:
                row = recheck.revisit(event, offsets, points, ct, apple.predict)
                row["short"] = 0
            results.append(dict(group=group, **row))
        print(cube, len(results), flush=True)
    if sum(row["group"] == "exchange" for row in results) != len(extra):
        raise ValueError("unknown exchange cube")
    audit.write_csv(args.out, results)


if __name__ == "__main__":
    main()
