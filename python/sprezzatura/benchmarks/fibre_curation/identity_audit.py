"""Compare competing fibre identities on the frozen multiscale benchmark."""

from __future__ import annotations

from pathlib import Path

import audit
import harness
import numpy as np
import scale_audit as ms
import wsm
from detector import KEEP, UNKNOWN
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
        **harness.length_partition(weights, status),
        "withdrawn_um": length(removed),
        "single_veto_um": length(ev.wins().any(1)),
    }
    harness.write_archive(
        out / prior.name,
        local_zyx=points[:n],
        offsets=offsets,
        tree_id=trees,
        step_um=steps,
        previous=previous,
        status=status,
        source=source,
        removed=removed,
        contact=active,
        assessed=assessed,
        margin=ev.margin,
        image_margin=ev.image,
    )
    print(
        prior.stem, "withheld mm", round(metrics["withdrawn_um"] / 1000, 2), flush=True
    )
    return metrics


def comparison(pairs: list[dict], kind: str) -> dict:
    def summarize(sample: list[dict]) -> dict:
        return {
            "previous": sum(r["ms_keep"] for r in sample),
            "keep": sum(r["identity_keep"] for r in sample),
            "withdrawn": sum(r["ms_keep"] - r["identity_keep"] for r in sample),
            "single_veto": sum(r["wins"] > 0 for r in sample),
            "contact": sum(bool(r["ms_keep"] and r["ms_separated"]) for r in sample),
            "assessed": sum(r["supported"] >= 2 for r in sample),
        }

    return harness.compare_cohorts(pairs, kind, summarize)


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
    harness.write_report(
        metrics, trials, pairs, focus, comparison, out, metadata={"radii": RADII}
    )


def cube(job: tuple[Path, Path, str, Path, Path]) -> tuple:
    return harness.chain_cube(job, "multiscale", ms.cube, evaluate)


def main() -> None:
    args = harness.parser(__doc__).parse_args()
    replay, metrics, trials = zip(
        *harness.run_cubes(
            cube,
            args,
            subdirs=[Path("multiscale/reference/recovery/baseline")],
        )
    )
    ms.reports(list(replay), args.out / "multiscale")
    report(list(metrics), [t for group in trials for t in group], args.out)


if __name__ == "__main__":
    main()
