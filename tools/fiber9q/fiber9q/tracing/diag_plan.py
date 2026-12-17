"""Pre-B4 calibration plan, paired validation schedule and pooled native scores."""

import math
from itertools import product

from . import map_models, run

SIDE, HALO = 256, 12
INDIVIDUAL = ("v2", "b3_6000", "b3_10000")
CHECKPOINTS = (*INDIVIDUAL, "qual")
METHODS = ("prob", "logit", "rank")
WEIGHTS = (
    (0.5, 0, 0.5),
    (0.7, 0, 0.3),
    (0.3, 0, 0.7),
    (0.5, 0.5, 0),
    (1 / 3, 1 / 3, 1 / 3),
    (0.5, 0.25, 0.25),
)
ENSEMBLES = {
    f"E{i}_{method}": (w, method)
    for i, w in enumerate(WEIGHTS, 1)
    for method in METHODS
}
ALL = (*CHECKPOINTS, *ENSEMBLES)
INTERNAL = (*INDIVIDUAL, *ENSEMBLES)
TEMPERATURES = (1.0, 1.25, 1.5, 2.0)
THRESHOLDS = tuple(i / 1000 for i in range(100, 401, 50))
GRID = tuple(
    (round(t * 1000), round(h * 1000)) for t, h in product(TEMPERATURES, THRESHOLDS)
)
BASE = (1000, 250)


def windows(row):
    return math.prod(math.ceil(d / (SIDE - 2 * HALO)) for d in row["shape"])


def protocol(cohort, device, bindings):
    cal, val = (cohort.splits[r] for r in ("calibration", "validation"))
    if (
        sorted(r["shape"] for r in val) != [[225] * 3] * 6 + [[450] * 3] * 2
        or [r["shape"] for r in cal] != [[225] * 3] * 3
        or len({r["id"] for r in [*cal, *val]}) != 11
        or any(
            (r["split"], r["scroll"], r["voxel_size_um"]) != (role, scroll, 9)
            for rows, role, scroll in (
                (cal, "calibration", "s5"),
                (val, "validation", "s1a"),
            )
            for r in rows
        )
    ):
        raise ValueError(
            "Expected disjoint 9 µm S5 calibration and S1A validation cubes"
        )
    map_models.validate(bindings)
    return {
        **run.protocol(cohort, device),
        "schema": "fiber9q-pre-b4-1",
        "calibration": [r["id"] for r in cal],
        "window": SIDE,
        "border": HALO,
        "models": list(ALL),
        "weights": {
            k: {f: v for f, v in b.items() if f != "path"} for k, b in bindings.items()
        },
        "blend_order": list(INDIVIDUAL),
        "blends": ENSEMBLES,
        "methods": {
            "prob": "Arithmetic V/H probabilities",
            "logit": "Weighted log probabilities of [background,V,H] floored at 1e-7 then softmax",
            "rank": "Weighted cube midranks of V+H, weighted empirical inverse CDF, arithmetic family vote. 65536 levels.",
        },
        "temperatures": list(TEMPERATURES),
        "thresholds": list(THRESHOLDS),
        "baseline": {"temperature": 1.0, "threshold": 0.25},
        "transform": "sigmoid(logit(V+H)/T) preserves V:H, then strict native min_strength on each smoothed family",
        "network_windows": len(INDIVIDUAL) * sum(map(windows, cal))
        + len(CHECKPOINTS) * sum(map(windows, val)),
        "calibration_traces": len(INTERNAL) * len(GRID) * len(cal),
        "selection": "S5 pooled balanced continuity, then coverage, then nearest T=1, nearest threshold=0.25, then design order. Qual is reference only.",
        "map_scope": "S1A, T=1, 5/10/20% of each volume, annotated V/H only. Geometry includes checkpoints and the S5 winner per fusion method.",
        "timing": "trace_s sums ridge and link times. Network, blending and scoring are separate. Native peaks are cumulative per worker. Includes cold starts. Shared network and rank setup times are descriptive.",
        "scope": "Exploratory. B3 selection used S1A. S3 excluded. No training updates.",
    }


def trial(key, pair):
    return f"{key}-T{pair[0]}-H{pair[1]}"


def pool(key, pair, mode, records):
    metrics = run.summarize([rec["metrics"] for rec in records])

    def peak(field):
        return max(
            (r[field] for r in records if r.get(field) is not None), default=None
        )

    return {
        "model": key,
        "mode": mode,
        "temperature": pair[0] / 1000,
        "threshold": pair[1] / 1000,
        "balanced_continuity": metrics["balanced_continuity"],
        "vertical": metrics["v"]["longest_fraction"],
        "horizontal": metrics["h"]["longest_fraction"],
        **{
            field: metrics["all"][field]
            for field in (
                "skeleton_recall",
                "fragmentation_rate",
                "axial_deg",
                "predicted_paths",
                "predicted_length_um",
                "truth_length_um",
                "seam_continuity",
                "merge_evidence_rate",
                "longest_fraction",
                "capped_distance_um",
                "truth_runs",
            )
        },
        "excluded_ambiguous_runs": metrics["excluded_ambiguous_runs"],
        "trace_s": math.fsum(r["ridge_s"] + r["link_s"] for r in records),
        "save_score_s": math.fsum(r["save_score_s"] for r in records),
        "pool_peak_bytes": peak("pool_peak_bytes"),
        "process_peak_bytes": peak("process_peak_bytes"),
    }


def select(rows):
    """Freeze using only the complete calibration grid. Exclude load and timing noise."""
    expected = {(k, t / 1000, h / 1000, "grid") for k in INTERNAL for t, h in GRID}
    if (
        len(rows) != len(expected)
        or {(r["model"], r["temperature"], r["threshold"], r["mode"]) for r in rows}
        != expected
    ):
        raise ValueError("Expected a complete S5 grid, one score per trial")

    def order(r):
        a, b = r["balanced_continuity"], r["skeleton_recall"]
        if a is None or b is None or not (0 <= a <= 1 and 0 <= b <= 1):
            raise ValueError("Invalid S5 continuity or recall")
        t, h = round(r["temperature"] * 1000), round(r["threshold"] * 1000)
        return (
            -a,
            -b,
            abs(t - BASE[0]),
            abs(h - BASE[1]),
            INTERNAL.index(r["model"]),
            t,
            h,
        )

    winners = {
        k: min((r for r in rows if r["model"] == k), key=order) for k in INTERNAL
    }
    finalists = {
        m: min(
            (k for k in ENSEMBLES if ENSEMBLES[k][1] == m),
            key=lambda k: order(winners[k]),
        )
        for m in METHODS
    }
    finalists["overall"] = min(winners, key=lambda k: order(winners[k]))
    params = {
        k: [round(r["temperature"] * 1000), round(r["threshold"] * 1000)]
        for k, r in winners.items()
    }
    params["qual"] = list(BASE)
    return {
        "parameters": params,
        "units": "milli",
        "finalists": finalists,
        "s5": {
            k: {f: r[f] for f in ("balanced_continuity", "skeleton_recall")}
            for k, r in winners.items()
        },
    }


def paired(selection):
    for k in ALL:
        yield k, BASE, "base"
        if k != "qual":
            yield k, tuple(selection["parameters"][k]), "tuned"


def schedule(selection):
    return list(dict.fromkeys((k, pair) for k, pair, _ in paired(selection)))
