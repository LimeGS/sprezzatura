"""Run collective neighbour tracking after the pinned Dataset004 segment audit."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import audit
import controls
import dataset
import identity_audit
import multiscale
import numpy as np
import scale_audit as ms
import segment_audit as previous
import tifffile
import wsm
from bundles import STATIONS, Bank, Evidence, Samples, follow
from detector import KEEP, REVIEW, UNKNOWN


def paths(
    points: np.ndarray, offsets: np.ndarray, trees: np.ndarray, trials: list[dict]
):
    index = {(r["first_index"], r["second_index"], r["kind"]): r for r in trials}
    if len(index) != len(trials):
        raise ValueError("duplicate control")
    for i, j, sign in controls.pairs(points, offsets, trees):
        exclude = trees[np.searchsorted(offsets[1:], [i, j], side="right")]
        for kind in ("original", "switched", "gradual", "extended"):
            row = index.pop((i, j, kind))
            if not row["seg_keep"]:
                continue
            curve, mid = multiscale.segment(points, offsets, i, j, sign, kind)
            if mid >= STATIONS[-1] and mid + STATIONS[-1] < len(curve):
                yield row, curve[mid + STATIONS], exclude
    if index:
        raise ValueError("unmatched control")


def score(
    ct: np.ndarray,
    digest: str,
    fields: Path,
    name: str,
    bank: Bank,
    targets: np.ndarray,
    exclude: np.ndarray,
    owner: np.ndarray,
) -> Evidence:
    result = Evidence.empty(len(targets))
    raw = ct[::8, ::8, ::8]
    z = (wsm.sample(ct, bank.points) - float(raw.mean())) / float(raw.std())
    for k, origin, width in wsm.layout(len(ct)):
        rows = np.flatnonzero(owner == k)
        if not len(rows):
            continue
        band, phase = wsm.tile(fields / f"{name}-{k}.npz", origin, width, digest)
        # External candidates and target use the same local phase gauge.
        b, p = wsm.sample_local(bank.points, origin, width, band, phase)
        field = Samples(z, b, p)
        _, central = wsm.sample_local(targets[rows, 2], origin, width, band, phase)
        for start in range(0, len(rows), 1024):
            part = slice(start, start + 1024)
            ix = rows[part]
            result.assign(
                ix, follow(bank, targets[ix], exclude[ix], field, central[part])
            )
    return result


def record(trials: list[dict], selected: list[dict], ev: Evidence) -> None:
    empty = {
        f"bundle_{k}": "" if v.dtype.kind == "f" else 0 for k, v in vars(ev).items()
    }
    for r in trials:
        r.update(
            **empty,
            bundle_assessed=0,
            bundle_keep=r["seg_keep"],
            strict_keep=r["seg_keep"],
        )
    assessed = ev.assessed()
    conflict = ev.conflict()
    strict = ev.strict_conflict > 0
    for i, r in enumerate(selected):
        for k, v in vars(ev).items():
            r["bundle_" + k] = v[i].item() if np.isfinite(v[i]) else ""
        r.update(
            bundle_assessed=int(assessed[i]),
            bundle_keep=int(not conflict[i]),
            strict_keep=int(not strict[i]),
        )


def evaluate(
    ct: np.ndarray,
    digest: str,
    fields: Path,
    prior: Path,
    trials: list[dict],
    out: Path,
) -> dict:
    with np.load(prior, allow_pickle=False) as z:
        points, offsets, trees = z["local_zyx"], z["offsets"], z["tree_id"]
        before, steps = z["status"], z["step_um"]
        source = {k: z[k] for k in ("nodes", "origin_zyx")}
    bank = Bank.build(points, offsets, trees)
    ix = np.flatnonzero(before == KEEP)
    ids = np.searchsorted(offsets[1:], ix, side="right")
    valid = (ix - offsets[ids] >= STATIONS[-1]) & (offsets[ids + 1] - ix > STATIONS[-1])
    ix = ix[valid]
    targets = points[ix[:, None] + STATIONS]
    exclude = np.repeat(trees[ids[valid], None], 2, axis=1)
    owner = audit.owners(points[ix], len(ct))
    queries = list(paths(points, offsets, trees, trials))
    selected = [t[0] for t in queries]
    if queries:
        targets = np.concatenate((targets, [t[1] for t in queries]))
        exclude = np.concatenate((exclude, [t[2] for t in queries]))
        owner = np.r_[owner, [r["tile"] for r in selected]]
    result = score(ct, digest, fields, prior.stem, bank, targets, exclude, owner)
    record(trials, selected, result.select(slice(len(ix), None)))
    ev = Evidence.empty(len(before))
    ev.assign(ix, result.select(slice(len(ix))))
    status = ev.decide(before)
    removed = (before == KEEP) & (status == UNKNOWN)
    if np.any(before[before != KEEP] != status[before != KEEP]) or np.any(
        removed & ~ev.assessed()
    ):
        raise ValueError("invalid collective withdrawal")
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
        "strict_um": length(ev.strict_conflict > 0),
        "wide_um": length(ev.wide_conflict > 0),
        "two_trees_um": length(ev.neighbours >= 2),
        "local_assessed_um": length(ev.local_assessed > 0),
        "local_withdrawn_um": length(ev.local_conflict > 0),
    }
    if not np.isclose(
        sum(metrics[k + "_um"] for k in ("keep", "unknown", "review")),
        weights.sum(),
        rtol=1e-10,
    ):
        raise ValueError("invalid length partition")
    np.savez_compressed(
        out / prior.name,
        local_zyx=points,
        offsets=offsets,
        tree_id=trees,
        step_um=steps,
        previous=before,
        status=status,
        removed=removed,
        assessed=ev.assessed(),
        strict=ev.strict_conflict > 0,
        **vars(ev),
        **source,
    )
    print(
        prior.stem, "withdrawn mm", round(metrics["withdrawn_um"] / 1000, 3), flush=True
    )
    return metrics


def comparison(pairs: list[dict], kind: str) -> dict:
    result = {}
    for label in ("matched", "all_same_tile"):
        group = [
            p
            for p in pairs
            if p["original"]["tile"] == p[kind]["tile"]
            and (label == "all_same_tile" or ms.matched(p, kind))
        ]
        record = {"n": len(group)}
        for k in ("original", kind):
            sample = [p[k] for p in group]
            record[k] = {
                "previous": sum(r["seg_keep"] for r in sample),
                "keep": sum(r["bundle_keep"] for r in sample),
                "withdrawn": sum(r["seg_keep"] - r["bundle_keep"] for r in sample),
                "assessed": sum(r["bundle_assessed"] for r in sample),
                "two_trees": sum(r["bundle_neighbours"] >= 2 for r in sample),
                "strict_withdrawn": sum(
                    r["seg_keep"] - r["strict_keep"] for r in sample
                ),
                "wide_withdrawn": sum(r["bundle_wide_conflict"] for r in sample),
                "local_assessed": sum(r["bundle_local_assessed"] for r in sample),
                "local_withdrawn": sum(r["bundle_local_conflict"] for r in sample),
            }
        result[label] = record
    return result


def report(metrics: list[dict], trials: list[dict], out: Path) -> None:
    pairs = ms.groups(trials)
    prior = [
        p["gradual"]
        for p in pairs
        if identity_audit.pending(p)
        and p["gradual"]["identity_keep"]
        and p["gradual"]["seg_keep"]
    ]
    totals = {k: sum(m[k] for m in metrics) for k in metrics[0] if k != "cube"}
    result = dict(
        cubes=len(metrics),
        wsm=wsm.PIN,
        physical_false_positive_rate=None,
        totals=totals,
        prior_cases=len(prior),
        **{k: comparison(pairs, k) for k in ("switched", "gradual", "extended")},
    )
    audit.write_csv(out / "controls.csv", trials)
    audit.write_csv(out / "cubes.csv", metrics)
    audit.write_csv(out / "prior_cases.csv", prior, list(trials[0]))
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def cube(job: tuple[Path, Path, str, Path, Path]) -> tuple:
    ct, nml, digest, fields, out = job
    reference = out / "segments"
    baseline = previous.cube((ct, nml, digest, fields, reference, {2.5: reference}))
    trials = [dict(row) for row in baseline[1][2.5][1]]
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
    reference = args.out / "segments"
    (
        reference / "identity" / "multiscale" / "reference" / "recovery" / "baseline"
    ).mkdir(parents=True)
    jobs = [(c, n, h, args.fields, args.out) for c, n, h in dataset.cases(args.data)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        base, metrics, trials = zip(*pool.map(cube, jobs))
    previous.reports(list(base), reference, {2.5: reference})
    report(list(metrics), [t for group in trials for t in group], args.out)


if __name__ == "__main__":
    main()
