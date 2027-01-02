"""Run multiscale tracking on the pinned 31 cubes and matched directed controls."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import audit
import controls
import dataset
import multiscale as ms
import numpy as np
import recover
import recovery as rc
import tifffile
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
    }
    for label, state in (("previous", previous), ("multiscale", new)):
        for key, code in (("keep", KEEP), ("unknown", UNKNOWN), ("review", REVIEW)):
            metrics[label + "_" + key + "_um"] = float(weights[state == code].sum())
        if not np.isclose(
            sum(
                metrics[label + "_" + k + "_um"] for k in ("keep", "unknown", "review")
            ),
            weights.sum(),
            rtol=1e-10,
        ):
            raise ValueError("length partition mismatch")
    np.savez_compressed(
        out / prior.name,
        local_zyx=points[:n],
        tree_id=trees,
        offsets=offsets,
        step_um=steps,
        previous=previous,
        status=new,
        added=added,
        removed=removed,
        eligible=eligible & ~prior_conflict,
        assessed=ms.repeated(ev.material),
        **vars(ev),
        **source,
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
    a, b = p["original"], p[kind]
    return a["tile"] == b["tile"] and bool(a["assessed"] and b["assessed"])


def comparison(pairs: list[dict], kind: str) -> dict:
    report = {}
    for label in ("matched", "all_same_tile"):
        selected = [
            p
            for p in pairs
            if p["original"]["tile"] == p[kind]["tile"]
            and (label == "all_same_tile" or matched(p, kind))
        ]
        row = {"n": len(selected)}
        for key in ("original", kind):
            samples = [p[key] for p in selected]
            before = np.array([r["joint_keep"] for r in samples], bool)
            after = np.array([r["ms_keep"] for r in samples], bool)
            single = np.array(
                [
                    bool(r["ms_separated"] & r["ms_drift"] & r["ms_bilateral"])
                    for r in samples
                ],
                bool,
            )
            row[key] = {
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
        report[label] = row
    return report


def report(metrics: list[dict], trials: list[dict], out: Path) -> None:
    pairs = groups(trials)
    focus = [
        p["gradual"]
        for p in pairs
        if matched(p, "gradual")
        and p["gradual"]["combined_keep"]
        and not p["gradual"]["base_keep"]
    ]
    totals = {k: sum(r[k] for r in metrics) for k in metrics[0] if k != "cube"}
    summary = dict(
        cubes=len(metrics),
        wsm=wsm.PIN,
        scales=ms.SCALES,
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


def cube(job: tuple[Path, Path, str, Path, Path]) -> tuple:
    ct, nml, digest, fields, out = job
    previous = out / "reference"
    baseline = track.cube((ct, nml, digest, fields, previous))
    trials = [dict(row) for row in baseline[2]]
    metrics = evaluate(
        tifffile.memmap(ct, mode="r"),
        digest,
        fields,
        previous / (ct.stem + ".npz"),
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
    previous = args.out / "reference"
    (previous / "recovery" / "baseline").mkdir(parents=True)
    jobs = [
        (ct, nml, h, args.fields, args.out) for ct, nml, h in dataset.cases(args.data)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(cube, jobs))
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
