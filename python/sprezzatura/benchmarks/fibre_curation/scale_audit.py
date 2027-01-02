"""Run multiscale tracking on the pinned 31 cubes and matched directed controls."""

from __future__ import annotations

from pathlib import Path

import audit
import controls
import harness
import multiscale as ms
import numpy as np
import recover
import recovery as rc
import track
import wsm
from detector import KEEP, REVIEW, UNKNOWN
from scipy.ndimage import maximum_filter1d


def paths(
    points: np.ndarray, offsets: np.ndarray, trees: np.ndarray, trials: list[dict]
):
    lookup = {(r["first_index"], r["second_index"], r["kind"]): r for r in trials}
    for i, j, sign in controls.pairs(points, offsets, trees):
        for kind in ("original", "switched", "gradual", "extended"):
            row = lookup.pop((i, j, kind))
            curve, radius = ms.extend(points, offsets, i, j, sign, kind)
            yield row, curve, radius
    if lookup:
        raise ValueError("unmatched directed control")


def score(
    ct: np.ndarray,
    digest: str,
    fields: Path,
    name: str,
    points: np.ndarray,
    ix: np.ndarray,
    margin: np.ndarray,
    owner: np.ndarray,
) -> ms.Evidence:
    raw = ct[::8, ::8, ::8]
    mean, sd = float(raw.mean()), float(raw.std())
    z = (wsm.sample(ct, points) - mean) / sd
    result = ms.Evidence.empty(len(points))
    for k, start, width in wsm.layout(len(ct)):
        rows = np.flatnonzero(owner == k)
        if not len(rows):
            continue
        band, phase = wsm.tile(fields / f"{name}-{k}.npz", start, width, digest)
        take = np.zeros(len(points), "u1")
        take[ix[rows]] = 1
        take = maximum_filter1d(take, 2 * ms.LIMIT + 1) > 0
        support = np.zeros(len(points), "f")
        local = np.full(len(points), np.nan, "f")
        normals = np.zeros((len(points), 3), "f")
        support[take], local[take] = wsm.sample_local(
            points[take], start, width, band, phase
        )
        normals[take] = rc.sample_normals(points[take], start, width, phase)
        for group in np.array_split(rows, 1 + len(rows) // 4096):
            centres = ix[group]
            result.assign(
                centres,
                ms.evaluate(
                    ct,
                    mean,
                    sd,
                    points,
                    centres,
                    margin[group],
                    normals,
                    support,
                    local,
                    z,
                ),
            )
    return result


def evaluate(
    ct: np.ndarray,
    digest: str,
    fields: Path,
    prior: Path,
    trials: list[dict],
    out: Path,
) -> dict:
    with np.load(prior, allow_pickle=False) as data:
        points, offsets, trees = data["local_zyx"], data["offsets"], data["tree_id"]
        previous, steps = data["status"], data["step_um"]
        eligible = data["eligible"] & (previous == UNKNOWN)
        prior_conflict = data["separated"] & data["bend"]
        source = {key: data[key] for key in ("nodes", "origin_zyx")}
    n = len(points)
    ix = np.flatnonzero((previous == KEEP) | eligible)
    cid = np.searchsorted(offsets[1:], ix, side="right")
    margin = np.minimum(ix - offsets[cid], offsets[cid + 1] - ix - 1)
    ok = margin >= ms.SCALES[0][1]
    ix, margin = ix[ok], margin[ok]
    owner = audit.owners(points[ix], len(ct))
    queries = list(paths(points, offsets, trees, trials))
    if queries:
        rows, curves, radii = zip(*queries)
        mid = n + np.cumsum([len(c) for c in curves]) - np.array(radii) - 1
        points = np.concatenate([points, *curves])
        ix, margin = np.r_[ix, mid], np.r_[margin, radii]
        owner = np.r_[owner, [r["tile"] for r in rows]]
    result = score(ct, digest, fields, prior.stem, points, ix, margin, owner)
    if queries:
        before = np.array([r["joint_keep"] for r in rows], dtype="u1")
        allow = np.array(
            [r["continuity_keep"] and not r["combined_keep"] for r in rows], bool
        )
        q = result.select(mid)
        veto = np.array([r["track_separated"] and r["track_bend"] for r in rows], bool)
        after = q.decide(before, allow, veto)
        for pos, row in enumerate(rows):
            for key, value in vars(q).items():
                row["ms_" + key] = int(value[pos])
            row["ms_keep"] = int(after[pos] == KEEP)
    ev = result.select(slice(n))
    new = ev.decide(previous, eligible, prior_conflict)
    removed = (previous == KEEP) & (new == UNKNOWN)
    added = (previous == UNKNOWN) & (new == KEEP)
    if np.any((previous == REVIEW) != (new == REVIEW)) or np.any(
        added & (~eligible | prior_conflict)
    ):
        raise ValueError("veto overridden")
    weights = np.repeat(steps, np.diff(offsets))
    one = (ev.separated & ev.drift & ev.bilateral) != 0
    metrics = {
        "cube": prior.stem,
        "in_box_um": float(weights.sum()),
        "added_um": float(weights[added].sum()),
        "withdrawn_um": float(weights[removed].sum()),
        "overlapping_veto_um": float(
            weights[(previous == KEEP) & (ev.candidate != 0)].sum()
        ),
        "one_veto_um": float(weights[(previous == KEEP) & one].sum()),
        "supported_keep_um": float(
            weights[(previous == KEEP) & (ms.repeated(ev.material))].sum()
        ),
        **harness.length_partition(
            weights, previous, prefix="previous_", order=harness.KEEP_UNKNOWN_REVIEW
        ),
        **harness.length_partition(
            weights, new, prefix="multiscale_", order=harness.KEEP_UNKNOWN_REVIEW
        ),
    }
    harness.write_archive(
        out / prior.name,
        local_zyx=points[:n],
        offsets=offsets,
        tree_id=trees,
        step_um=steps,
        previous=previous,
        status=new,
        source=source,
        added=added,
        removed=removed,
        eligible=eligible & ~prior_conflict,
        assessed=ms.repeated(ev.material),
        **vars(ev),
    )
    print(
        prior.stem,
        "added / withheld mm",
        round(metrics["added_um"] / 1000, 2),
        round(metrics["withdrawn_um"] / 1000, 2),
        flush=True,
    )
    return metrics


def groups(trials: list[dict]) -> list[dict]:
    paired = {}
    for row in trials:
        key = (row["cube"], row["first_index"], row["second_index"])
        pair = paired.setdefault(key, {})
        if row["kind"] in pair:
            raise ValueError("duplicate control")
        pair[row["kind"]] = row
    if any(
        set(p) != {"original", "switched", "gradual", "extended"}
        for p in paired.values()
    ):
        raise ValueError("incomplete control")
    return list(paired.values())


def matched(p: dict, kind: str) -> bool:
    return harness.matched(p, kind)


def comparison(pairs: list[dict], kind: str) -> dict:
    def summarize(samples: list[dict]) -> dict:
        before = np.array([r["joint_keep"] for r in samples], bool)
        after = np.array([r["ms_keep"] for r in samples], bool)
        single = np.array(
            [
                bool(r["ms_separated"] & r["ms_drift"] & r["ms_bilateral"])
                for r in samples
            ],
            bool,
        )
        return {
            "previous": int(before.sum()),
            "keep": int(after.sum()),
            "withdrawn": int((before & ~after).sum()),
            "added": int((~before & after).sum()),
            "overlapping_veto": sum(
                int(r["joint_keep"] and r["ms_candidate"] != 0) for r in samples
            ),
            "one_veto": int((before & single).sum()),
            "retained_without_two_tracks": sum(
                r["ms_keep"] and not bool(checked)
                for r, checked in zip(
                    samples,
                    ms.repeated(
                        np.array([v["ms_material"] for v in samples], dtype="u1")
                    ),
                )
            ),
        }

    return harness.compare_cohorts(pairs, kind, summarize)


def report(metrics: list[dict], trials: list[dict], out: Path) -> None:
    pairs = groups(trials)
    focus = [
        p["gradual"]
        for p in pairs
        if matched(p, "gradual")
        and p["gradual"]["combined_keep"]
        and not p["gradual"]["base_keep"]
    ]
    harness.write_report(
        metrics, trials, pairs, focus, comparison, out, metadata={"scales": ms.SCALES}
    )


def cube(job: tuple[Path, Path, str, Path, Path]) -> tuple:
    return harness.chain_cube(job, "reference", track.cube, evaluate)


def main() -> None:
    args = harness.parser(__doc__).parse_args()
    results = harness.run_cubes(
        cube, args, subdirs=[Path("reference/recovery/baseline")]
    )
    reports(results, args.out)


def reports(results: list[tuple], out: Path) -> None:
    previous = out / "reference"
    replay, metrics, trials = zip(*results)
    base, stats, prior = zip(*replay)
    recover.report(list(base), previous / "recovery")
    track.report(list(stats), [t for group in prior for t in group], previous)
    report(list(metrics), [t for group in trials for t in group], out)


if __name__ == "__main__":
    main()
