"""Run collective neighbour tracking after the pinned Dataset004 segment audit."""

from __future__ import annotations

from pathlib import Path

import audit
import controls
import harness
import identity_audit
import multiscale
import numpy as np
import scale_audit as ms
import segment_audit as previous
import wsm
from bundles import STATIONS, Bank, Evidence, Samples, follow
from detector import KEEP, UNKNOWN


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
        **harness.length_partition(weights, status),
        "assessed_um": length(ev.assessed()),
        "withdrawn_um": length(removed),
        "strict_um": length(ev.strict_conflict > 0),
        "wide_um": length(ev.wide_conflict > 0),
        "two_trees_um": length(ev.neighbours >= 2),
        "local_assessed_um": length(ev.local_assessed > 0),
        "local_withdrawn_um": length(ev.local_conflict > 0),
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
        removed=removed,
        assessed=ev.assessed(),
        strict=ev.strict_conflict > 0,
        **vars(ev),
    )
    print(
        prior.stem, "withdrawn mm", round(metrics["withdrawn_um"] / 1000, 3), flush=True
    )
    return metrics


def comparison(pairs: list[dict], kind: str) -> dict:
    def summarize(sample: list[dict]) -> dict:
        return {
            "previous": sum(r["seg_keep"] for r in sample),
            "keep": sum(r["bundle_keep"] for r in sample),
            "withdrawn": sum(r["seg_keep"] - r["bundle_keep"] for r in sample),
            "assessed": sum(r["bundle_assessed"] for r in sample),
            "two_trees": sum(r["bundle_neighbours"] >= 2 for r in sample),
            "strict_withdrawn": sum(r["seg_keep"] - r["strict_keep"] for r in sample),
            "wide_withdrawn": sum(r["bundle_wide_conflict"] for r in sample),
            "local_assessed": sum(r["bundle_local_assessed"] for r in sample),
            "local_withdrawn": sum(r["bundle_local_conflict"] for r in sample),
        }

    return harness.compare_cohorts(pairs, kind, summarize)


def report(metrics: list[dict], trials: list[dict], out: Path) -> None:
    pairs = ms.groups(trials)
    prior = [
        p["gradual"]
        for p in pairs
        if identity_audit.pending(p)
        and p["gradual"]["identity_keep"]
        and p["gradual"]["seg_keep"]
    ]
    harness.write_report(metrics, trials, pairs, prior, comparison, out)


def cube(job: tuple[Path, Path, str, Path, Path]) -> tuple:
    return harness.chain_cube(
        job,
        "segments",
        previous.cube,
        evaluate,
        upstream_args=lambda reference: ({2.5: reference},),
        get_trials=lambda baseline: baseline[1][2.5][1],
    )


def main() -> None:
    args = harness.parser(__doc__).parse_args()
    base, metrics, trials = zip(
        *harness.run_cubes(
            cube,
            args,
            subdirs=[Path("segments/identity/multiscale/reference/recovery/baseline")],
        )
    )
    reference = args.out / "segments"
    previous.reports(list(base), reference, {2.5: reference})
    report(list(metrics), [t for group in trials for t in group], args.out)


if __name__ == "__main__":
    main()
