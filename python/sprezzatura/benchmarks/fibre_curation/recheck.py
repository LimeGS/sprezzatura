"""Recheck priority events using a rotated native-resolution CT patch."""

from __future__ import annotations

import argparse
import csv
from functools import partial
from pathlib import Path

import dataset
import numpy as np
import tifffile
import wsm
from audit import write_csv
from detector import INNER, RADIUS, classify, score_window


def revisit(
    event: dict, offsets: np.ndarray, points: np.ndarray, ct: np.ndarray, predict
) -> dict:
    cid, i = int(event["chain"]), int(event["bin_index"])
    a = max(offsets[cid], i - RADIUS - INNER)
    b = min(offsets[cid + 1], i + RADIUS + INNER + 1)
    if i - a < RADIUS or b - i <= RADIUS:
        raise ValueError("invalid event window")
    lower = np.clip(np.rint(points[i]).astype(int) - 48, 0, len(ct) - 96)
    patch = ct[tuple(slice(t, t + 96) for t in lower)]
    band, phase = predict(np.rot90(patch, axes=(1, 2)))
    samples = points[a:b] - lower
    if np.any((samples < 0) | (samples > 95)):
        raise ValueError("window outside CT")
    support, p = [
        wsm.sample(np.rot90(grid, -1, axes=(1, 2)), samples) for grid in (band, phase)
    ]
    raw = ct[::8, ::8, ::8]
    z = (wsm.sample(ct, points[a:b]) - float(raw.mean())) / float(raw.std())
    scores = score_window(p, support, z)
    _, hits = classify(scores)
    return {
        "cube": event["cube"],
        "bin_index": i,
        "assessed": int(scores.valid.any()),
        "repeated": int(bool(hits)),
        "priority_again": int(any(high for _, high in hits)),
        "peak_turns": float(scores.delta[scores.valid].max())
        if scores.valid.any()
        else "",
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "audit", "worker", "checkpoint", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    args = cli.parse_args()
    if dataset.digest(args.checkpoint) != wsm.PIN:
        cli.error("wrong model digest")
    predict = partial(
        wsm.native, worker=args.worker, checkpoint=args.checkpoint, device="cpu"
    )
    with (args.audit / "events.csv").open() as table:
        events = [r for r in csv.DictReader(table) if int(r["priority"])]
    rows = []
    for ct_path, _, _ in dataset.cases(args.data):
        selected = [e for e in events if e["cube"] == ct_path.stem]
        if not selected:
            continue
        ct = tifffile.memmap(ct_path, mode="r")
        with np.load(
            args.audit / (ct_path.stem + ".npz"), allow_pickle=False
        ) as labels:
            offsets, points = labels["offsets"], labels["local_zyx"]
        for event in selected:
            rows.append(revisit(event, offsets, points, ct, predict))
    if len(rows) != len(events):
        raise ValueError("unknown cube")
    write_csv(
        args.out,
        rows,
        ["cube", "bin_index", "assessed", "repeated", "priority_again", "peak_turns"],
    )


if __name__ == "__main__":
    main()
