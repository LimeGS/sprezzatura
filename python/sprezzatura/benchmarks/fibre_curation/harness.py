"""Shared CLI, accounting, reporting, and stage-chaining helpers for fibre curation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import audit
import dataset
import numpy as np
import tifffile
import wsm
from detector import KEEP, REVIEW, UNKNOWN

STATUS_ORDER = (("keep", KEEP), ("review", REVIEW), ("unknown", UNKNOWN))
KEEP_UNKNOWN_REVIEW = (("keep", KEEP), ("unknown", UNKNOWN), ("review", REVIEW))


def parser(description: str | None = None) -> argparse.ArgumentParser:
    """Build the standard benchmark CLI parser."""
    cli = argparse.ArgumentParser(description=description)
    for name in ("data", "fields", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    return cli


def run_cubes(
    worker: Callable[[tuple], Any],
    args: argparse.Namespace,
    *,
    subdirs: Iterable[Path] = (),
    extra: tuple = (),
) -> list:
    """Prepare output directories and execute a cube worker across Dataset004 cases."""
    args.out.mkdir(exist_ok=False, parents=True)
    for subdir in subdirs:
        (args.out / subdir).mkdir(parents=True)
    jobs = [
        (ct, nml, digest, args.fields, args.out, *extra)
        for ct, nml, digest in dataset.cases(args.data)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        return list(pool.map(worker, jobs))


def length_partition(
    weights: np.ndarray,
    status: np.ndarray,
    *,
    prefix: str = "",
    order: tuple[tuple[str, int], ...] = STATUS_ORDER,
    total: float | None = None,
) -> dict[str, float]:
    """Compute keep/review/unknown lengths and verify they partition total length."""
    part = {
        f"{prefix}{name}_um": float(weights[status == code].sum())
        for name, code in order
    }
    expected = float(weights.sum()) if total is None else total
    if not np.isclose(sum(part.values()), expected, rtol=1e-10):
        raise ValueError("invalid length partition")
    return part


def write_archive(
    path: Path,
    *,
    local_zyx: np.ndarray,
    offsets: np.ndarray,
    tree_id: np.ndarray,
    step_um: np.ndarray,
    previous: np.ndarray,
    status: np.ndarray,
    source: dict[str, np.ndarray],
    **extra: np.ndarray,
) -> None:
    """Write a compressed cube archive with common geometry, status, and stage arrays."""
    np.savez_compressed(
        path,
        local_zyx=local_zyx,
        offsets=offsets,
        tree_id=tree_id,
        step_um=step_um,
        previous=previous,
        status=status,
        **extra,
        **source,
    )


def matched(pair: dict, kind: str) -> bool:
    """Return True when original and control share a tile and are both assessed."""
    a, b = pair["original"], pair[kind]
    return a["tile"] == b["tile"] and bool(a["assessed"] and b["assessed"])


def compare_cohorts(
    pairs: list[dict],
    kind: str,
    summarize: Callable[[list[dict]], dict],
) -> dict:
    """Evaluate matched and all_same_tile cohorts for original vs control kind."""
    result = {}
    for label in ("matched", "all_same_tile"):
        group = [
            p
            for p in pairs
            if p["original"]["tile"] == p[kind]["tile"]
            and (label == "all_same_tile" or matched(p, kind))
        ]
        result[label] = {
            "n": len(group),
            **{key: summarize([p[key] for p in group]) for key in ("original", kind)},
        }
    return result


def write_report(
    metrics: list[dict],
    trials: list[dict],
    pairs: list[dict],
    prior: list[dict],
    compare: Callable[[list[dict], str], dict],
    out: Path,
    *,
    metadata: dict | None = None,
) -> dict:
    """Aggregate cube totals and write cubes, controls, prior_cases, and summary.json."""
    totals = {k: sum(m[k] for m in metrics) for k in metrics[0] if k != "cube"}
    summary = {
        "cubes": len(metrics),
        "wsm": wsm.PIN,
        **(metadata or {}),
        "physical_false_positive_rate": None,
        "totals": totals,
        "prior_cases": len(prior),
        **{kind: compare(pairs, kind) for kind in ("switched", "gradual", "extended")},
    }
    audit.write_csv(out / "cubes.csv", metrics)
    audit.write_csv(out / "controls.csv", trials)
    audit.write_csv(out / "prior_cases.csv", prior, list(trials[0]))
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def chain_cube(
    job: tuple[Path, Path, str, Path, Path],
    upstream_dir: str,
    upstream: Callable,
    evaluate: Callable,
    *,
    upstream_args: Callable[[Path], tuple] | None = None,
    upstream_kwargs: dict | None = None,
    get_trials: Callable[[tuple], list[dict]] = lambda baseline: baseline[2],
) -> tuple:
    """Replay an upstream stage for a single cube, then evaluate the current stage."""
    ct, nml, digest, fields, out = job
    reference = out / upstream_dir
    extra = upstream_args(reference) if upstream_args is not None else ()
    baseline = upstream(
        (ct, nml, digest, fields, reference, *extra),
        **(upstream_kwargs or {}),
    )
    trials = [dict(row) for row in get_trials(baseline)]
    metrics = evaluate(
        tifffile.memmap(ct, mode="r"),
        digest,
        fields,
        reference / (ct.stem + ".npz"),
        trials,
        out,
    )
    return baseline, metrics, trials
