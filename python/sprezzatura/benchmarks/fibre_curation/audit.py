"""Audit the 31 pinned Dataset004 cubes. Never modify the source labels."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from functools import partial
from pathlib import Path

import controls
import dataset
import numpy as np
import wsm
from dataset import UM, digest
from detector import KEEP, RADIUS, REVIEW, STEP, UNKNOWN, Scores, classify, clusters
from scipy.ndimage import maximum_filter1d


def owners(points: np.ndarray, side: int) -> np.ndarray:
    """Choose the nearest tile centre using geometry alone, before scoring."""
    if side == 256:
        return np.zeros(len(points), int)
    return (points >= 255.5).astype(int) @ np.array([4, 2, 1])


def write_csv(path: Path, rows: list[dict], keys: list[str] | None = None) -> None:
    with path.open("x", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=keys or list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def score_cube(
    ct_path: Path,
    nml: Path,
    ct_hash: str,
    fields: Path,
    out: Path,
    *,
    precise_centres: bool = False,
) -> tuple[dict, list, list, list]:
    ct, origin, chains, stats = dataset.read(ct_path, nml)
    positions, links, steps = zip(*(dataset.resample(chain) for chain in chains))
    offsets = np.cumsum([0] + [len(p) for p in positions])
    points = np.concatenate(positions)
    trees = np.array([ch.tree for ch in chains])
    # Use a fixed regular sample, independent of the annotations, for contrast.
    raw = ct[::8, ::8, ::8]
    mean, sd = float(raw.mean()), float(raw.std())
    if sd < 1:
        raise ValueError(f"no CT contrast: {ct_path}")
    ct_z = (wsm.sample(ct, points) - mean) / sd
    if ct_z.mean() < 0.25:
        raise ValueError(f"check NML to CT registration: {ct_path}")
    scores = Scores.empty(len(points))
    owner = owners(points, len(ct))
    # An eligible centre has a complete window on the same connected path.
    for a, b in itertools.pairwise(offsets):
        owner[a : min(a + RADIUS, b)] = -1
        owner[max(a, b - RADIUS) : b] = -1
    test = []
    for i, j, sign in controls.pairs(points, offsets, trees):
        for kind, path in zip(
            ("switched", "original"), controls.trial(points, i, j, sign)
        ):
            k = owners(path[controls.HALF : controls.HALF + 1], len(ct))[0]
            test.append((k, i, j, kind, path))
    records = []
    trials = []
    for k, start, width in wsm.layout(len(ct)):
        path = fields / f"{ct_path.stem}-{k}.npz"
        band, phase = wsm.tile(path, start, width, ct_hash)
        records.append({"file": path.name, "sha256": digest(path)})
        centres = np.flatnonzero(owner == k)
        # Sample only the required neighbourhoods. Never subtract two tile gauges.
        take = maximum_filter1d((owner == k).astype("u1"), 2 * RADIUS + 1) > 0
        p = np.full(len(points), np.nan, np.float32)
        b = np.zeros(len(points), np.float32)
        b[take], p[take] = wsm.sample_local(points[take], start, width, band, phase)
        for group in np.array_split(centres, 1 + len(centres) // 50000):
            scores.evaluate(group, p, b, ct_z, k)
        for tile, i, j, kind, curve in test:
            if tile != k:
                continue
            assessed, hit, priority = controls.measure(
                curve, ct, mean, sd, start, width, band, phase
            )
            trials.append(
                {
                    "cube": ct_path.stem,
                    "first_index": i,
                    "second_index": j,
                    "tile": k,
                    "kind": kind,
                    "assessed": int(assessed),
                    "alert": int(hit),
                    "priority": int(priority),
                }
            )
    status = np.zeros(len(points), np.uint8)
    events = []
    totals = {
        name: 0.0
        for name in ("in_box_um", "assessed_um", "review_um", "keep_um", "unknown_um")
    }
    sensitivity = {"alerts_040": 0, "alerts_060": 0}
    for cid, (a, b) in enumerate(itertools.pairwise(offsets)):
        sc = Scores(*(v[a:b] for v in vars(scores).values()))
        flags, hits = classify(sc)
        status[a:b] = flags
        length = UM * steps[cid]
        totals["in_box_um"] += (b - a) * length
        totals["assessed_um"] += sc.valid.sum() * length
        for name, value in (
            ("keep_um", KEEP),
            ("review_um", REVIEW),
            ("unknown_um", UNKNOWN),
        ):
            totals[name] += (flags == value).sum() * length
        for key, limit in (("alerts_040", 0.4), ("alerts_060", 0.6)):
            sensitivity[key] += len(clusters(sc.valid & (sc.delta >= limit)))
        for i, high in hits:
            z, y, x = points[a + i] + origin
            u, v = links[cid][i]
            events.append(
                {
                    "cube": ct_path.stem,
                    "tree_id": trees[cid],
                    "chain": cid,
                    "node_a": u,
                    "node_b": v,
                    "bin_index": a + i,
                    "x": x,
                    "y": y,
                    "z": z,
                    "tile": sc.tile[i],
                    "delta_turns": sc.delta[i],
                    "flank_range": sc.spread[i],
                    "band": sc.support[i],
                    "ct_drop_sd": sc.contrast[i],
                    "ct_min_z": sc.trough[i],
                    "priority": int(high),
                }
            )
    partition = totals["keep_um"] + totals["unknown_um"] + totals["review_um"]
    if not np.isclose(totals["in_box_um"], partition, rtol=1e-10):
        raise ValueError("invalid length accounting")
    np.savez_compressed(
        out / f"{ct_path.stem}.npz",
        status=status,
        local_zyx=points if precise_centres else points.astype("f"),
        origin_zyx=origin,
        offsets=offsets,
        step_um=np.array(steps) * UM,
        tree_id=trees,
        nodes=np.concatenate(links),
        assessed=scores.valid,
        delta=scores.delta,
        tile=scores.tile,
    )
    metrics = dict(
        cube=ct_path.stem,
        chains=len(chains),
        trace_z=float(ct_z.mean()),
        **stats,
        **totals,
        alerts=len(events),
        priority=sum(e["priority"] for e in events),
        **sensitivity,
    )
    return metrics, events, trials, records


def aggregate(rows: list[dict], trials: list[dict]) -> dict:
    metrics = {
        k: sum(float(row[k]) for row in rows)
        for k in rows[0]
        if k not in ("cube", "trace_z")
    }
    for key in (
        "alerts",
        "priority",
        "alerts_040",
        "alerts_060",
        "zero_links",
        "branches",
        "chains",
    ):
        metrics[key] = int(metrics[key])
    for k in ("keep", "review", "unknown", "assessed"):
        metrics[k + "_percent"] = 100 * metrics[k + "_um"] / metrics["in_box_um"]
    ctrls = {}
    for kind in ("switched", "original"):
        sample = [r for r in trials if r["kind"] == kind]
        ctrls[kind] = {
            "n": len(sample),
            **{k: sum(r[k] for r in sample) for k in ("assessed", "alert", "priority")},
        }
    ctrls["paired"] = controls.paired(trials)
    return {
        "cubes": len(rows),
        "wsm": wsm.PIN,
        "phase_threshold": STEP,
        "physical_confirmation": None,
        "metrics": metrics,
        "controls": ctrls,
    }


def main() -> None:
    cli = argparse.ArgumentParser(prog="fibre-curation", description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--fields", required=True, type=Path)
    cli.add_argument("--download", action="store_true")
    cli.add_argument("--out", required=True, type=Path)
    backend = cli.add_mutually_exclusive_group()
    backend.add_argument("--worker", type=Path)
    backend.add_argument("--mlx-exporter", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    if bool(args.worker or args.mlx_exporter) != bool(args.checkpoint):
        cli.error("provide a backend and a checkpoint together")
    if args.checkpoint:
        if digest(args.checkpoint) != wsm.PIN:
            cli.error("wrong model digest")
        args.fields.mkdir(parents=True, exist_ok=False)
        if args.mlx_exporter:
            import apple

            apple.load(args.mlx_exporter, args.checkpoint)
            predict = apple.predict
        else:
            predict = partial(
                wsm.native,
                worker=args.worker,
                checkpoint=args.checkpoint,
                device=args.device,
            )
    args.out.mkdir(parents=True, exist_ok=False)
    cubes = []
    events = []
    trials = []
    fields = []
    for ct, nml, h in dataset.cases(args.data, args.download):
        if args.checkpoint:
            wsm.infer(ct, h, args.fields, predict)
        stats, hits, test, tiles = score_cube(ct, nml, h, args.fields, args.out)
        cubes.append(stats)
        events.extend(hits)
        trials.extend(test)
        fields.extend(tiles)
        print(ct.stem, stats["alerts"], stats["priority"], flush=True)
    write_csv(args.out / "cubes.csv", cubes)
    write_csv(
        args.out / "events.csv",
        events,
        [
            "cube",
            "tree_id",
            "chain",
            "node_a",
            "node_b",
            "bin_index",
            "x",
            "y",
            "z",
            "tile",
            "delta_turns",
            "flank_range",
            "band",
            "ct_drop_sd",
            "ct_min_z",
            "priority",
        ],
    )
    write_csv(
        args.out / "controls.csv",
        trials,
        [
            "cube",
            "first_index",
            "second_index",
            "tile",
            "kind",
            "assessed",
            "alert",
            "priority",
        ],
    )
    write_csv(args.out / "fields.csv", fields)
    summary = json.dumps(aggregate(cubes, trials), allow_nan=False, indent=2)
    (args.out / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
