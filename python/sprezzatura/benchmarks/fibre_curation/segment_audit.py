"""Audit full-segment texture against the fixed Dataset004 identity benchmark."""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import audit
import controls
import dataset
import identity_audit as previous
import multiscale
import numpy as np
import scale_audit as ms
import tifffile
import wsm
from detector import KEEP, REVIEW, UNKNOWN
from segments import Evidence, Volume, follow


def trace(
    volume: Volume, points: np.ndarray, offsets: np.ndarray, status: np.ndarray
) -> Evidence:
    result = Evidence.empty(len(points))
    for start, stop in itertools.pairwise(offsets):
        ix = np.flatnonzero(status[start:stop] == KEEP)
        ev = follow(volume, points[start:stop], ix)
        result.assign(start + ix, ev)
    return result


def measure_trials(
    volume: Volume,
    points: np.ndarray,
    offsets: np.ndarray,
    trees: np.ndarray,
    trials: list[dict],
) -> None:
    index = {(r["first_index"], r["second_index"], r["kind"]): r for r in trials}
    if len(index) != len(trials):
        raise ValueError("duplicate directed trial")
    for i, j, sign in controls.pairs(points, offsets, trees):
        for kind in ("original", "switched", "gradual", "extended"):
            row = index.pop((i, j, kind))
            ev = Evidence.empty(1)
            if row["identity_keep"]:
                curve, mid = multiscale.segment(points, offsets, i, j, sign, kind)
                ev = follow(volume, curve, np.array([mid]))
            for key, values in vars(ev).items():
                row["seg_" + key] = float(values[0]) if np.isfinite(values[0]) else ""
            row.update(
                seg_assessed=int(ev.assessed()[0]),
                seg_spatial=int(ev.spatial()[0]),
                seg_texture=int(ev.texture()[0]),
                seg_keep=int(row["identity_keep"] and not ev.conflict()[0]),
            )
    if index:
        raise ValueError("unmatched control")


def evaluate(
    ct: np.ndarray, prior: Path, trials: list[dict], out: Path, radius: float = 2.5
) -> dict:
    with np.load(prior, allow_pickle=False) as labels:
        points, offsets, trees = (
            labels["local_zyx"],
            labels["offsets"],
            labels["tree_id"],
        )
        before, steps = labels["status"], labels["step_um"]
        source = {key: labels[key] for key in ("nodes", "origin_zyx")}
    volume = Volume.from_ct(ct, radius)
    ev = trace(volume, points, offsets, before)
    measure_trials(volume, points, offsets, trees, trials)
    status = ev.decide(before)
    removed = (before == KEEP) & (status == UNKNOWN)
    if np.any(status[before != KEEP] != before[before != KEEP]) or np.any(
        removed & ~ev.assessed()
    ):
        raise ValueError("invalid texture withdrawal")
    weights = np.repeat(steps, np.diff(offsets))

    def length(mask):
        return float(weights[mask].sum())

    metrics = {
        "cube": prior.stem,
        "in_box_um": float(weights.sum()),
        "previous_keep_um": length(before == KEEP),
        "keep_um": length(status == KEEP),
        "review_um": length(status == REVIEW),
        "unknown_um": length(status == UNKNOWN),
        "assessed_um": length(ev.assessed()),
        "withdrawn_um": length(removed),
        "spatial_um": length(ev.spatial()),
        "texture_um": length(ev.texture()),
    }
    if not np.isclose(
        sum(metrics[key + "_um"] for key in ("keep", "review", "unknown")),
        weights.sum(),
        rtol=1e-10,
    ):
        raise ValueError("invalid length partition")
    np.savez_compressed(
        out / prior.name,
        local_zyx=points,
        tree_id=trees,
        offsets=offsets,
        step_um=steps,
        previous=before,
        status=status,
        assessed=ev.assessed(),
        removed=removed,
        **vars(ev),
        **source,
    )
    print(
        prior.stem, "withdrawn mm", round(metrics["withdrawn_um"] / 1000, 3), flush=True
    )
    return metrics


def comparison(pairs: list[dict], kind: str) -> dict:
    results = {}
    for label in ("matched", "all_same_tile"):
        group = [
            p
            for p in pairs
            if p[kind]["tile"] == p["original"]["tile"]
            and (label == "all_same_tile" or ms.matched(p, kind))
        ]
        record = {"n": len(group)}
        for key in ("original", kind):
            sample = [p[key] for p in group]
            record[key] = {
                "previous": sum(r["identity_keep"] for r in sample),
                "keep": sum(r["seg_keep"] for r in sample),
                "withdrawn": sum(r["identity_keep"] - r["seg_keep"] for r in sample),
                "assessed": sum(r["seg_assessed"] for r in sample),
                "spatial": sum(r["seg_spatial"] for r in sample),
                "texture": sum(r["seg_texture"] for r in sample),
            }
        results[label] = record
    return results


def report(
    metrics: list[dict], trials: list[dict], out: Path, radius: float = 2.5
) -> None:
    pairs = ms.groups(trials)
    focus = [
        p["gradual"]
        for p in pairs
        if previous.pending(p) and p["gradual"]["identity_keep"]
    ]
    totals = {key: sum(r[key] for r in metrics) for key in metrics[0] if key != "cube"}
    summary = dict(
        cubes=len(metrics),
        wsm=wsm.PIN,
        texture_radius_voxels=radius,
        physical_false_positive_rate=None,
        totals=totals,
        prior_cases=len(focus),
        **{
            kind: comparison(pairs, kind)
            for kind in ("switched", "gradual", "extended")
        },
    )
    audit.write_csv(out / "cubes.csv", metrics)
    audit.write_csv(out / "controls.csv", trials)
    audit.write_csv(out / "prior_cases.csv", focus, list(trials[0]))
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def cube(job: tuple[Path, Path, str, Path, Path, dict[float, Path]]) -> tuple:
    ct, nml, digest, fields, out, runs = job
    reference = out / "identity"
    baseline = previous.cube((ct, nml, digest, fields, reference))
    volume = tifffile.memmap(ct, mode="r")
    results = {}
    for radius, directory in runs.items():
        trials = [dict(r) for r in baseline[2]]
        metrics = evaluate(
            volume, reference / (ct.stem + ".npz"), trials, directory, radius
        )
        results[radius] = metrics, trials
    return baseline, results


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "fields", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    cli.add_argument(
        "--sensitivity",
        action="store_true",
        help="Repeat at radii 1.5 and 3.5 CT voxels",
    )
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    reference = args.out / "identity"
    (reference / "multiscale" / "reference" / "recovery" / "baseline").mkdir(
        parents=True
    )
    runs = {2.5: args.out}
    if args.sensitivity:
        for radius in (1.5, 3.5):
            runs[radius] = args.out / f"radius-{radius}"
            runs[radius].mkdir()
    jobs = [
        (c, n, h, args.fields, args.out, runs) for c, n, h in dataset.cases(args.data)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        batch = list(pool.map(cube, jobs))
    reports(batch, args.out, runs)


def reports(batch: list[tuple], out: Path, runs: dict[float, Path]) -> None:
    reference = out / "identity"
    base, results = zip(*batch)
    replay, stats, old = zip(*base)
    ms.reports(list(replay), reference / "multiscale")
    previous.report(list(stats), [t for group in old for t in group], reference)
    for radius, directory in runs.items():
        metrics, trials = zip(*(result[radius] for result in results))
        report(list(metrics), [t for group in trials for t in group], directory, radius)


if __name__ == "__main__":
    main()
