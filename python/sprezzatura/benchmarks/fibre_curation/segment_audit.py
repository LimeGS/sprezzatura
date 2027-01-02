"""Audit full-segment texture against the fixed Dataset004 identity benchmark."""

from __future__ import annotations

import itertools
from pathlib import Path

import controls
import harness
import identity_audit as previous
import multiscale
import numpy as np
import scale_audit as ms
import tifffile
from detector import KEEP, UNKNOWN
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
        **harness.length_partition(weights, status),
        "assessed_um": length(ev.assessed()),
        "withdrawn_um": length(removed),
        "spatial_um": length(ev.spatial()),
        "texture_um": length(ev.texture()),
    }
    harness.write_archive(
        out / prior.name,
        local_zyx=points,
        offsets=offsets,
        tree_id=trees,
        step_um=steps,
        previous=before,
        status=status,
        source=source,
        assessed=ev.assessed(),
        removed=removed,
        **vars(ev),
    )
    print(
        prior.stem, "withdrawn mm", round(metrics["withdrawn_um"] / 1000, 3), flush=True
    )
    return metrics


def comparison(pairs: list[dict], kind: str) -> dict:
    def summarize(sample: list[dict]) -> dict:
        return {
            "previous": sum(r["identity_keep"] for r in sample),
            "keep": sum(r["seg_keep"] for r in sample),
            "withdrawn": sum(r["identity_keep"] - r["seg_keep"] for r in sample),
            "assessed": sum(r["seg_assessed"] for r in sample),
            "spatial": sum(r["seg_spatial"] for r in sample),
            "texture": sum(r["seg_texture"] for r in sample),
        }

    return harness.compare_cohorts(pairs, kind, summarize)


def report(
    metrics: list[dict], trials: list[dict], out: Path, radius: float = 2.5
) -> None:
    pairs = ms.groups(trials)
    focus = [
        p["gradual"]
        for p in pairs
        if previous.pending(p) and p["gradual"]["identity_keep"]
    ]
    harness.write_report(
        metrics,
        trials,
        pairs,
        focus,
        comparison,
        out,
        metadata={"texture_radius_voxels": radius},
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
    cli = harness.parser(__doc__)
    cli.add_argument(
        "--sensitivity",
        action="store_true",
        help="Repeat at radii 1.5 and 3.5 CT voxels",
    )
    args = cli.parse_args()
    runs = {2.5: args.out}
    subdirs = [Path("identity/multiscale/reference/recovery/baseline")]
    if args.sensitivity:
        for radius in (1.5, 3.5):
            runs[radius] = args.out / f"radius-{radius}"
            subdirs.append(Path(f"radius-{radius}"))
    batch = harness.run_cubes(cube, args, subdirs=subdirs, extra=(runs,))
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
