"""Compare competing fibre identities on the frozen multiscale benchmark."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import audit
import dataset
import numpy as np
import scale_audit as ms
import tifffile
import wsm
from detector import KEEP, REVIEW, UNKNOWN
from identity import RADII, Evidence, Field, solve


def score(
    ct: np.ndarray,
    digest: str,
    fields: Path,
    name: str,
    points: np.ndarray,
    ix: np.ndarray,
    margin: np.ndarray,
    owner: np.ndarray,
) -> Evidence:
    sample = ct[::8, ::8, ::8]
    mean, sd = float(sample.mean()), float(sample.std())
    result = Evidence.empty(len(points))
    for k, start, width in wsm.layout(len(ct)):
        rows = np.flatnonzero(owner == k)
        if not len(rows):
            continue
        band, phase = wsm.tile(fields / f"{name}-{k}.npz", start, width, digest)
        window = Field(ct, mean, sd, np.array(start), width, band, phase)
        for group in np.array_split(rows, 1 + len(rows) // 1024):
            centres = ix[group]
            part = solve(window, points, centres, margin[group])
            result.margin[centres], result.image[centres] = part.margin, part.image
    return result


def evaluate(
    ct: np.ndarray,
    digest: str,
    fields: Path,
    prior: Path,
    trials: list[dict],
    out: Path,
) -> dict:
    with np.load(prior, allow_pickle=False) as labels:
        points, trees, offsets = (
            labels["local_zyx"],
            labels["tree_id"],
            labels["offsets"],
        )
        previous, steps = labels["status"], labels["step_um"]
        active = (labels["separated"] != 0) & (previous == KEEP)
        source = {k: labels[k] for k in ("nodes", "origin_zyx")}
    n = len(points)
    ix = np.flatnonzero(active)
    cid = np.searchsorted(offsets[1:], ix, side="right")
    margin = np.minimum(ix - offsets[cid], offsets[cid + 1] - ix - 1)
    owner = audit.owners(points[ix], len(ct))
    queries = [
        (r, c, m)
        for r, c, m in ms.paths(points, offsets, trees, trials)
        if r["ms_keep"] and r["ms_separated"]
    ]
    for row in trials:
        for r in RADII:
            row[f"gap_{r}"] = row[f"image_{r}"] = ""
        row.update(supported=0, wins=0, identity_keep=row["ms_keep"])
    if queries:
        rows, curves, radii = zip(*queries)
        mid = n + np.cumsum([len(c) for c in curves]) - np.array(radii) - 1
        points = np.concatenate([points, *curves])
        ix, margin = np.r_[ix, mid], np.r_[margin, radii]
        owner = np.r_[owner, [r["tile"] for r in rows]]
    result = score(ct, digest, fields, prior.stem, points, ix, margin, owner)
    if queries:
        query = result.select(mid)
        after = query.decide(np.ones(len(rows), "u1"))
        votes = query.wins()
        for pos, row in enumerate(rows):
            for level, r in enumerate(RADII):
                if np.isfinite(query.margin[pos, level]):
                    row[f"gap_{r}"] = float(query.margin[pos, level])
                    row[f"image_{r}"] = float(query.image[pos, level])
                    row["supported"] += 1
            row["wins"] = int(votes[pos].sum())
            row["identity_keep"] = int(after[pos] == KEEP)
    ev = result.select(slice(n))
    status = ev.decide(previous)
    assessed = np.isfinite(ev.margin).sum(1) >= 2
    removed = (previous == KEEP) & (status == UNKNOWN)
    if np.any((previous != KEEP) & (status != previous)) or np.any(removed & ~assessed):
        raise ValueError("invalid withdrawal")
    weights = np.repeat(steps, np.diff(offsets))

    def length(mask):
        return float(weights[mask].sum())

    metrics = {
        "cube": prior.stem,
        "in_box_um": float(weights.sum()),
        "contact_um": length(active),
        "assessed_um": length(assessed),
        "previous_keep_um": length(previous == KEEP),
        "keep_um": length(status == KEEP),
        "review_um": length(status == REVIEW),
        "unknown_um": length(status == UNKNOWN),
        "withdrawn_um": length(removed),
        "single_veto_um": length(ev.wins().any(1)),
    }
    if not np.isclose(
        sum(metrics[k + "_um"] for k in ("keep", "review", "unknown")),
        weights.sum(),
        rtol=1e-10,
    ):
        raise ValueError("invalid length partition")
    np.savez_compressed(
        out / prior.name,
        local_zyx=points[:n],
        tree_id=trees,
        offsets=offsets,
        step_um=steps,
        previous=previous,
        status=status,
        removed=removed,
        contact=active,
        assessed=assessed,
        margin=ev.margin,
        image_margin=ev.image,
        **source,
    )
    print(
        prior.stem, "withheld mm", round(metrics["withdrawn_um"] / 1000, 2), flush=True
    )
    return metrics


def comparison(pairs: list[dict], kind: str) -> dict:
    report = {}
    for label in ("matched", "all_same_tile"):
        selected = [
            p
            for p in pairs
            if p["original"]["tile"] == p[kind]["tile"]
            and (label == "all_same_tile" or ms.matched(p, kind))
        ]
        row = {"n": len(selected)}
        for key in ("original", kind):
            sample = [p[key] for p in selected]
            row[key] = {
                "previous": sum(r["ms_keep"] for r in sample),
                "keep": sum(r["identity_keep"] for r in sample),
                "withdrawn": sum(r["ms_keep"] - r["identity_keep"] for r in sample),
                "single_veto": sum(r["wins"] > 0 for r in sample),
                "contact": sum(
                    bool(r["ms_keep"] and r["ms_separated"]) for r in sample
                ),
                "assessed": sum(r["supported"] >= 2 for r in sample),
            }
        report[label] = row
    return report


def pending(pair: dict) -> bool:
    trial = pair["gradual"]
    return bool(
        ms.matched(pair, "gradual")
        and not trial["base_keep"]
        and trial["combined_keep"]
        and trial["ms_keep"]
    )


def report(metrics: list[dict], trials: list[dict], out: Path) -> None:
    pairs = ms.groups(trials)
    focus = [p["gradual"] for p in pairs if pending(p)]
    totals = {k: sum(r[k] for r in metrics) for k in metrics[0] if k != "cube"}
    result = dict(
        cubes=len(metrics),
        wsm=wsm.PIN,
        radii=RADII,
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
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def cube(job: tuple[Path, Path, str, Path, Path]) -> tuple:
    ct, nml, digest, fields, out = job
    reference = out / "multiscale"
    baseline = ms.cube((ct, nml, digest, fields, reference))
    trials = [dict(row) for row in baseline[2]]
    metrics = evaluate(
        tifffile.memmap(ct, mode="r"),
        digest,
        fields,
        reference / (ct.stem + ".npz"),
        trials,
        out,
    )
    return baseline, metrics, trials


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "fields", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    previous = args.out / "multiscale"
    (previous / "reference" / "recovery" / "baseline").mkdir(parents=True)
    jobs = [
        (ct, nml, h, args.fields, args.out) for ct, nml, h in dataset.cases(args.data)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        replay, metrics, trials = zip(*pool.map(cube, jobs))
    ms.reports(list(replay), previous)
    report(list(metrics), [t for group in trials for t in group], args.out)


if __name__ == "__main__":
    main()
