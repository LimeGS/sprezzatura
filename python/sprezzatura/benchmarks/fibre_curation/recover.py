"""Replay the pinned audit, then compare three recovery controls and their joint rule."""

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
import recovery as rc
import tifffile
import wsm
from detector import KEEP, RADIUS, REVIEW, UNKNOWN, classify, score_window
from scipy.ndimage import maximum_filter1d


def blend(
    points: np.ndarray, i: int, j: int, sign: int, *, span: int = 24
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the original blend, cumulative arc and centre spacing."""
    mid = controls.HALF
    u = np.arange(-mid, mid + 1)
    t = np.clip(0.5 + u / float(span), 0, 1)[:, None]
    w = t * t * (3 - 2 * t)
    path = (1 - w) * points[i + u] + w * points[j + sign * u]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return path, s, min(1.0, s[mid] / mid, (s[-1] - s[mid]) / mid)


def gradual(
    points: np.ndarray, i: int, j: int, sign: int, *, span: int = 24
) -> np.ndarray:
    """Blend identities over the specified number of bins, then restore arc spacing."""
    path, s, step = blend(points, i, j, sign, span=span)
    mid = controls.HALF
    at = s[mid] + np.arange(-mid, mid + 1) * step
    return np.column_stack([np.interp(at, s, v) for v in path.T])


def transfers(points: np.ndarray, i: int, j: int, sign: int, extended: bool):
    """All artificial paths have the same centre and tile."""
    yield "gradual", gradual(points, i, j, sign)
    if extended:
        yield "extended", gradual(points, i, j, sign, span=36)


def trial_paths(
    points: np.ndarray,
    offsets: np.ndarray,
    trees: np.ndarray,
    trials: list[dict],
    *,
    extended: bool = False,
):
    """Pair the exact baseline trial paths with their original decisions."""
    lookup = {(t["first_index"], t["second_index"], t["kind"]): t for t in trials}
    for i, j, sign in controls.pairs(points, offsets, trees):
        exclude = trees[np.searchsorted(offsets[1:], [i, j], side="right")]
        for kind, path in zip(
            ("switched", "original"), controls.trial(points, i, j, sign)
        ):
            row = lookup.pop((i, j, kind))
            yield row, exclude, path
            if kind == "switched":
                for label, curve in transfers(points, i, j, sign, extended):
                    slow = dict(row, kind=label)
                    trials.append(slow)
                    yield slow, exclude, curve
    if lookup:
        raise ValueError("trial set changed")


def compare_trial(
    row: dict,
    prob: np.ndarray,
    ph: np.ndarray,
    z: np.ndarray,
    votes: np.ndarray,
    veto: np.ndarray,
    detour: np.ndarray,
) -> None:
    sc = score_window(ph, prob, z)
    baseline, hits = classify(sc)
    if row["kind"] in ("gradual", "extended"):
        row.update(
            assessed=int(sc.valid.any()),
            alert=int(bool(hits)),
            priority=int(any(h for _, h in hits)),
        )
    elif (bool(sc.valid.any()), bool(hits)) != (
        bool(row["assessed"]),
        bool(row["alert"]),
    ):
        raise ValueError("baseline trial mismatch")
    mid = controls.HALF
    row["base_keep"] = int(baseline[mid] == KEEP)
    row["alert_after"] = int(bool(hits) or veto[RADIUS:-RADIUS].any())
    for mode, mask in rc.MODES.items():
        after = rc.apply(baseline, votes, veto, detour, mask)
        row[mode + "_keep"] = int(after[mid] == KEEP)


def evaluate(
    ct: np.ndarray,
    ct_hash: str,
    fields: Path,
    name: str,
    points: np.ndarray,
    offsets: np.ndarray,
    trees: np.ndarray,
    trials: list[dict],
    *,
    extended: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Controls are queries only. Do not insert a trial into the neighbour index."""
    n = len(points)
    paths = list(trial_paths(points, offsets, trees, trials, extended=extended))
    raw = ct[::8, ::8, ::8]
    mean, sd = float(raw.mean()), float(raw.std())
    z = (wsm.sample(ct, points) - mean) / sd
    network = rc.Neighbours.build(points, offsets, trees, z)
    exclude = np.repeat(trees, np.diff(offsets))
    exclude = np.column_stack([exclude, exclude])
    owner = audit.owners(points, len(ct))
    length = 2 * controls.HALF + 1
    if paths:
        points = np.concatenate([points] + [p for _, _, p in paths])
        z = np.r_[z, (wsm.sample(ct, points[n:]) - mean) / sd]
        owner = np.r_[owner, np.repeat([row["tile"] for row, _, _ in paths], length)]
        exclude = np.vstack(
            (exclude, np.repeat([pair for _, pair, _ in paths], length, axis=0))
        )
        offsets = np.r_[offsets, n + length * np.arange(1, len(paths) + 1)]
    eligible = rc.interior(offsets, rc.R)
    votes = np.zeros(len(points), np.uint8)
    veto = np.zeros(len(points), bool)
    detour = np.zeros(len(points), bool)
    for k, start, width in wsm.layout(len(ct)):
        band, phase = wsm.tile(fields / f"{name}-{k}.npz", start, width, ct_hash)
        centres = eligible[owner[eligible] == k]
        take = maximum_filter1d((owner == k).astype("u1"), 2 * rc.R + 1) > 0
        local = np.full(len(points), np.nan, np.float32)
        support = np.zeros(len(points), np.float32)
        normals = np.zeros((len(points), 3), np.float32)
        support[take], local[take] = wsm.sample_local(
            points[take], start, width, band, phase
        )
        normals[take] = rc.sample_normals(points[take], start, width, phase)
        for group in np.array_split(centres, 1 + len(centres) // 4096):
            if len(group):
                votes[group], veto[group], detour[group] = rc.evidence(
                    group,
                    points,
                    exclude,
                    network,
                    ct,
                    z,
                    mean,
                    sd,
                    support,
                    local,
                    normals,
                )
        for idx, (row, _, _) in enumerate(paths):
            if row["tile"] == k:
                sl = slice(n + idx * length, n + (idx + 1) * length)
                compare_trial(
                    row, support[sl], local[sl], z[sl], votes[sl], veto[sl], detour[sl]
                )
    return votes[:n], veto[:n], detour[:n]


def cube(job: tuple[Path, Path, str, Path, Path], *, extended: bool = False) -> tuple:
    ct_file, nml, h, fields, out = job
    name = ct_file.stem
    original = out / "baseline"
    stats, hits, trials, records = audit.score_cube(
        ct_file, nml, h, fields, original, precise_centres=True
    )
    ct = tifffile.memmap(ct_file, mode="r")
    with np.load(original / (name + ".npz"), allow_pickle=False) as z:
        base, points, trees = z["status"], z["local_zyx"], z["tree_id"]
        origin, offsets, steps = z["origin_zyx"], z["offsets"], z["step_um"]
        nodes = z["nodes"]
    votes, veto, detour = evaluate(
        ct, h, fields, name, points, offsets, trees, trials, extended=extended
    )
    weights = np.repeat(steps, np.diff(offsets))
    modes = {mode: np.empty_like(base) for mode in rc.MODES}
    extra = []
    for cid, (a, b) in enumerate(itertools.pairwise(offsets)):
        for mode, mask in rc.MODES.items():
            modes[mode][a:b] = rc.apply(
                base[a:b], votes[a:b], veto[a:b], detour[a:b], mask
            )
        for i in rc.additions(base[a:b], veto[a:b]):
            j = int(i + a)
            zz, y, x = points[j] + origin
            extra.append(
                {
                    "cube": name,
                    "tree_id": trees[cid],
                    "chain": cid,
                    "bin_index": j,
                    "x": x,
                    "y": y,
                    "z": zz,
                    "node_a": nodes[j, 0],
                    "node_b": nodes[j, 1],
                }
            )
    result = {
        "cube": name,
        "in_box_um": stats["in_box_um"],
        "alerts_before": len(hits),
        "additional_exchanges": len(extra),
        "alerts_after": len(hits) + len(extra),
    }
    for mode, status in {"baseline": base, **modes}.items():
        if np.any((base == REVIEW) & (status != REVIEW)):
            raise ValueError("review overridden")
        for key, code in (("keep", KEEP), ("unknown", UNKNOWN), ("review", REVIEW)):
            result[mode + "_" + key + "_um"] = float(weights[status == code].sum())
        if not np.isclose(
            sum(result[mode + "_" + k + "_um"] for k in ("keep", "unknown", "review")),
            result["in_box_um"],
        ):
            raise ValueError("length partition mismatch")
    promoted = (base == UNKNOWN) & (modes["combined"] == KEEP)
    result["recovered_um"] = float(weights[promoted].sum())
    result["demoted_um"] = float(
        weights[(base == KEEP) & (modes["combined"] == UNKNOWN)].sum()
    )
    result["withheld_um"] = float(
        weights[(base == KEEP) & (modes["combined"] == REVIEW)].sum()
    )
    np.savez_compressed(
        out / (name + ".npz"),
        status=modes["combined"],
        baseline=base,
        recovered=promoted,
        votes=votes,
        exchange=veto,
        detour=detour,
        local_zyx=points,
        origin_zyx=origin,
        tree_id=trees,
        nodes=nodes,
        offsets=offsets,
        step_um=steps,
    )
    print(
        name,
        "recovered mm",
        round(result["recovered_um"] / 1000, 2),
        "new exchanges",
        len(extra),
        flush=True,
    )
    return stats, hits, trials, records, result, extra


def paired(trials: list[dict], switch: str = "switched") -> dict:
    groups = {}
    for t in trials:
        key = (t["cube"], t["first_index"], t["second_index"])
        groups.setdefault(key, {})[t["kind"]] = t
    result = {}
    for cohort in ("matched", "all_same_tile"):
        sample = [
            pair
            for pair in groups.values()
            if pair[switch]["tile"] == pair["original"]["tile"]
            and (cohort != "matched" or all(t["assessed"] for t in pair.values()))
        ]
        report = {"n": len(sample)}
        for kind in ("original", switch):
            path = [pair[kind] for pair in sample]
            counts = {
                k: sum(row[k] for row in path)
                for k in (
                    "alert",
                    "alert_after",
                    "base_keep",
                    *(mode + "_keep" for mode in rc.MODES),
                )
            }
            counts["new_accepts"] = sum(
                1 for row in path if row["combined_keep"] and not row["base_keep"]
            )
            counts["lost_accepts"] = sum(
                1 for row in path if row["base_keep"] and not row["combined_keep"]
            )
            counts["new_alerts"] = sum(
                1 for row in path if row["alert_after"] and not row["alert"]
            )
            report[kind] = counts
        result[cohort] = report
    return result


def report(results: list[tuple], out: Path) -> None:
    stats, hits, trials, fields, rows, extra = zip(*results)
    trials = [t for group in trials for t in group if t["kind"] != "extended"]
    straight = [r for r in trials if r["kind"] != "gradual"]
    gradual_tests = [r for r in trials if r["kind"] != "switched"]
    base = audit.aggregate(list(stats), straight)
    report = paired(straight)
    if report["matched"]["n"] != base["controls"]["paired"]["n"]:
        raise ValueError("matched denominator changed")
    totals = {k: sum(row[k] for row in rows) for k in rows[0] if k != "cube"}
    metrics = {
        "cubes": len(rows),
        "wsm": wsm.PIN,
        "physical_false_positive_rate": None,
        "totals": totals,
        "controls": report,
        "gradual_controls": paired(gradual_tests, "gradual"),
        "baseline": base,
    }
    audit.write_csv(out / "cubes.csv", list(rows))
    audit.write_csv(out / "controls.csv", trials)
    audit.write_csv(out / "fields.csv", [f for tile in fields for f in tile])
    audit.write_csv(out / "alerts.csv", [r for group in hits for r in group])
    audit.write_csv(
        out / "additional.csv",
        [r for group in extra for r in group],
        ["cube", "tree_id", "chain", "bin_index", "x", "y", "z", "node_a", "node_b"],
    )
    (out / "summary.json").write_text(
        json.dumps(metrics, allow_nan=False, indent=2) + "\n"
    )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "fields", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "baseline").mkdir()
    jobs = [
        (ct, nml, h, args.fields, args.out) for ct, nml, h in dataset.cases(args.data)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        report(list(pool.map(cube, jobs)), args.out)


if __name__ == "__main__":
    main()
