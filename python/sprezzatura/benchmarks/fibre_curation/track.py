"""Replay fibre recovery and compare local two-way tracking and orientation."""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import audit
import controls
import dataset
import numpy as np
import recover
import recovery as rc
import tifffile
import wsm
from detector import KEEP, REVIEW, UNKNOWN
from scipy.ndimage import maximum_filter1d
from tracking import ARM, HALF, Evidence, measure

MODES = ("tracks", "orientation", "joint")


def trial_queries(
    points: np.ndarray, offsets: np.ndarray, trees: np.ndarray, trials: list[dict]
):
    """Reconstruct the same directed controls. Do not insert them into any index."""
    lookup = {(r["first_index"], r["second_index"], r["kind"]): r for r in trials}
    for i, j, sign in controls.pairs(points, offsets, trees):
        switched, original = controls.trial(points, i, j, sign)
        for kind, path in (
            ("original", original),
            ("switched", switched),
            *recover.transfers(points, i, j, sign, extended=True),
        ):
            yield lookup.pop((i, j, kind)), path
    if lookup:
        raise ValueError("unmatched control")


def score(
    ct: np.ndarray,
    digest: str,
    fields: Path,
    name: str,
    points: np.ndarray,
    centres: np.ndarray,
    owners: np.ndarray,
) -> Evidence:
    """Sample both arms and the intervening path from the centre's WSM tile."""
    raw = ct[::8, ::8, ::8]
    mean, sd = float(raw.mean()), float(raw.std())
    z = (wsm.sample(ct, points) - mean) / sd
    out = Evidence.empty(len(points))
    for k, start, width in wsm.layout(len(ct)):
        ix = centres[owners == k]
        if not len(ix):
            continue
        band, phase = wsm.tile(fields / f"{name}-{k}.npz", start, width, digest)
        selected = np.zeros(len(points), "u1")
        selected[ix] = 1
        take = maximum_filter1d(selected, 2 * HALF + 1) > 0
        local = np.full(len(points), np.nan, "f")
        support = np.zeros(len(points), "f")
        normal = np.zeros((len(points), 3), "f")
        support[take], local[take] = wsm.sample_local(
            points[take], start, width, band, phase
        )
        seeds = (ix[:, None] + np.array([-ARM, ARM])).ravel()
        normal[seeds] = rc.sample_normals(points[seeds], start, width, phase)
        for group in np.array_split(ix, 1 + len(ix) // 8192):
            out.assign(
                group, measure(ct, mean, sd, points, group, normal, support, local, z)
            )
    return out


def evaluate(
    ct: np.ndarray,
    digest: str,
    fields: Path,
    prior: Path,
    trials: list[dict],
    out: Path,
) -> dict:
    name = prior.stem
    with np.load(prior, allow_pickle=False) as z:
        points, offsets, trees = z["local_zyx"], z["offsets"], z["tree_id"]
        old, steps = z["status"], z["step_um"]
        eligible = (old == UNKNOWN) & ((z["votes"] & rc.CONTINUITY) != 0) & ~z["detour"]
        source = {key: z[key] for key in ("origin_zyx", "nodes")}
    ix = rc.interior(offsets, HALF)
    ix = ix[(old[ix] == KEEP) | eligible[ix]]
    owner = audit.owners(points[ix], len(ct))
    n = len(points)
    paths = list(trial_queries(points, offsets, trees, trials))
    if paths:
        rows, curves = zip(*paths)
        if controls.HALF != HALF:
            raise ValueError("trial size changed")
        mid = n + HALF + np.arange(len(paths)) * (2 * HALF + 1)
        points = np.concatenate([points, *curves])
        owner = np.r_[owner, [r["tile"] for r in rows]]
        ix = np.r_[ix, mid]
    evidence = score(ct, digest, fields, name, points, ix, owner)
    if paths:
        query = evidence.select(mid)
        before = np.array([r["combined_keep"] for r in rows], dtype="u1")
        allow = np.array([r["continuity_keep"] for r in rows], bool)
        for key, mask in vars(query).items():
            for row, value in zip(rows, mask):
                row["track_" + key] = int(value)
        for mode in MODES:
            after = query.decide(before, allow, mode)
            for row, v in zip(rows, after):
                row[mode + "_keep"] = int(v == KEEP)
    evidence = evidence.select(slice(n))
    weights = np.repeat(steps, np.diff(offsets))
    result = {
        "cube": name,
        "in_box_um": float(weights.sum()),
        "checked_um": float(weights[evidence.assessed].sum()),
        "supported_um": float(weights[evidence.supported].sum()),
    }
    statuses = {mode: evidence.decide(old, eligible, mode) for mode in MODES}
    for mode, state in {"previous": old, **statuses}.items():
        if not np.array_equal(state == REVIEW, old == REVIEW):
            raise ValueError("review changed")
        for key, code in (("keep", KEEP), ("unknown", UNKNOWN), ("review", REVIEW)):
            result[mode + "_" + key + "_um"] = float(weights[state == code].sum())
        if not np.isclose(
            sum(result[mode + "_" + k + "_um"] for k in ("keep", "review", "unknown")),
            result["in_box_um"],
            rtol=1e-10,
        ):
            raise ValueError("invalid length partition")
    status = statuses["joint"]
    removed = (old == KEEP) & (status == UNKNOWN)
    added = (old == UNKNOWN) & (status == KEEP)
    result["added_um"] = float(weights[added].sum())
    result["removed_um"] = float(weights[removed].sum())
    result["conflicts"] = sum(
        len(rc.clusters(removed[a:b])) for a, b in itertools.pairwise(offsets)
    )
    np.savez_compressed(
        out / prior.name,
        status=status,
        previous=old,
        eligible=eligible,
        added=added,
        removed=removed,
        local_zyx=points[:n],
        offsets=offsets,
        tree_id=trees,
        step_um=steps,
        **source,
        **vars(evidence),
    )
    print(
        name,
        "added / removed mm",
        round(result["added_um"] / 1000, 2),
        round(result["removed_um"] / 1000, 2),
        flush=True,
    )
    return result


def paired(trials: list[dict], switch: str) -> dict:
    groups = {}
    for row in trials:
        key = (row["cube"], row["first_index"], row["second_index"])
        pair = groups.setdefault(key, {})
        if row["kind"] in pair:
            raise ValueError("duplicate directed control")
        pair[row["kind"]] = row
    cohorts = {}
    for cohort in ("matched", "all_same_tile"):
        pairs = [
            p
            for p in groups.values()
            if p["original"]["tile"] == p[switch]["tile"]
            and (
                cohort != "matched"
                or (p["original"]["assessed"] and p[switch]["assessed"])
            )
        ]
        counts = {"n": len(pairs)}
        for kind in ("original", switch):
            sample = [p[kind] for p in pairs]
            before = np.array([r["combined_keep"] for r in sample], bool)
            data = {
                "phase_or_exchange": sum(r["alert_after"] for r in sample),
                "previous": int(before.sum()),
                "checked": sum(r["track_assessed"] for r in sample),
                "supported": sum(r["track_supported"] for r in sample),
            }
            for mode in MODES:
                after = np.array([r[mode + "_keep"] for r in sample], bool)
                data[mode] = {
                    "keep": int(after.sum()),
                    "added": int((~before & after).sum()),
                    "removed": int((before & ~after).sum()),
                }
            counts[kind] = data
        cohorts[cohort] = counts
    return cohorts


def report(rows: list[dict], trials: list[dict], out: Path) -> None:
    totals = {k: sum(r[k] for r in rows) for k in rows[0] if k != "cube"}
    summary = {
        "cubes": len(rows),
        "wsm": wsm.PIN,
        "physical_false_positive_rate": None,
        "totals": totals,
        "gradual": paired(trials, "gradual"),
        "straight": paired(trials, "switched"),
        "extended": paired(trials, "extended"),
    }
    audit.write_csv(out / "cubes.csv", rows)
    audit.write_csv(out / "controls.csv", trials)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def cube(job: tuple[Path, Path, str, Path, Path]) -> tuple:
    ct, nml, digest, fields, out = job
    previous = out / "recovery"
    replay = recover.cube((ct, nml, digest, fields, previous), extended=True)
    trials = [dict(row) for row in replay[2]]
    metrics = evaluate(
        tifffile.memmap(ct, mode="r"),
        digest,
        fields,
        previous / (ct.stem + ".npz"),
        trials,
        out,
    )
    return replay, metrics, trials


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "fields", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "recovery" / "baseline").mkdir(parents=True)
    jobs = [
        (ct, nml, h, args.fields, args.out) for ct, nml, h in dataset.cases(args.data)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        replay, metrics, trials = zip(*pool.map(cube, jobs))
    recover.report(list(replay), args.out / "recovery")
    report(list(metrics), [t for group in trials for t in group], args.out)


if __name__ == "__main__":
    main()
