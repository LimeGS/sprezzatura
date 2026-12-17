"""Pool paired S1A observations and publish complete, comparable tables."""

import statistics

from fiber9.prepare import save_json

from . import map_charts, map_delta, map_distributions, map_stats, map_transfer
from .context_report import _write
from .map_models import LABELS, MODELS
from .trace_report import summarize

SUPPORT = 715646
_PROFILE = (
    "fwhm_um",
    "peak_abs_um",
    "peak_signed_um",
    "contrast",
    "tube_mae_r0_5",
    "tube_mae_r1",
    "tube_mae_r2",
    "tube_mae_r3",
    "gaussian_mae_r2",
)
_TRACE = (
    "skeleton_recall",
    "fragmentation_rate",
    "axial_deg",
    "seam_continuity",
    "merge_evidence_rate",
    "distance_um",
    "predicted_paths",
    "predicted_length_um",
    "truth_length_um",
)


def _mean(values):
    valid = [x for x in values if x is not None]
    return statistics.fmean(valid) if valid else None


def _profiles(items):
    radii = items[0]["radii_um"]
    if any(p["radii_um"] != radii for p in items):
        raise ValueError("Mismatched radial profiles")
    return {
        "profile_support": sum(p["support"] for p in items),
        **{
            k: sum(p[k] for p in items)
            for k in ("detected", "undetected", "fwhm_valid", "fwhm_censored")
        },
        "fwhm_cubes": sum(p["fwhm_um"] is not None for p in items),
        **{k: _mean(p[k] for p in items) for k in _PROFILE},
        "radii_um": radii,
        "mean_profile": [
            _mean(v) for v in zip(*(p["mean_profile"] for p in items), strict=True)
        ],
    }


def _paired_hits(items, top):
    n = top["support"]
    if (
        not n
        or any(i["temperature"] != top["temperature"] for i in items)
        or sum(i["support"] for i in items) != n
    ):
        raise ValueError("Mismatched human support")
    out = {}
    for suffix in ("", "_1vx"):
        d = {
            k: sum(i[k + suffix] for i in items)
            for k in ("both", "map_only", "trace_only", "neither")
        }
        before = d["both"] + d["map_only"]
        if (
            sum(d.values()) != n
            or min(d.values()) < 0
            or before != top["family_recall" + suffix + "_count"]
        ):
            raise ValueError("Mismatched top-decile lattice and map hits")
        out.update({k + suffix: v / n for k, v in d.items()})
        out["lattice_trace" + suffix] = (d["both"] + d["trace_only"]) / n
    return out


def _scalar(row):
    return {k: v for k, v in row.items() if not isinstance(v, (list, dict))}


def _memory(native):
    sessions = {r.get("worker_session") for r in native}
    samples = [r for r in native if r["process_peak_bytes"] is not None]
    observed = {r.get("worker_session") for r in samples}
    pools = [r["pool_peak_bytes"] for r in native]
    return {
        "worker_sessions": len(sessions),
        "sampled_sessions": len(observed),
        "pool_peak_bytes": max(pools) if all(pools) else None,
        "process_peak_bytes": max(r["process_peak_bytes"] for r in samples)
        if observed == sessions and samples
        else None,
    }


def _combine(key, items, stats):
    native = [i["native"] for i in items]
    perf = {k: sum(n[k] for n in native) for k in ("warmup_s", "windows")}
    perf["network_map_s"] = sum(n["network_s"] for n in native)
    perf.update(_memory(native))
    for idx, t in enumerate(map_stats.TEMPERATURES):
        tr = [n["traces"][idx] for n in native]
        scores = summarize([r["metrics"] for r in tr])
        if len(items) == 8 and (
            scores["v"]["truth_runs"],
            scores["h"]["truth_runs"],
            scores["excluded_ambiguous_runs"],
        ) != (1079, 1186, 47):
            raise ValueError("Unexpected S1A trace support")
        top = next(
            r
            for r in stats["scores"]
            if r["temperature"] == t
            and r["mode"] == "density"
            and r["value"] == 0.1
            and r["family"] == "all"
        )
        profiles = [x["profiles"][idx] for x in items]
        if any(p["temperature"] != t for p in profiles):
            raise ValueError("Mismatched profile temperature")
        yield {
            "model": key,
            **_scalar(stats["temperatures"][idx]),
            "support": stats["support"],
            "voxels": stats["voxels"],
            "top10_exact": top["family_recall"],
            "top10_near": top["family_recall_1vx"],
            **_paired_hits([x["maps"]["lattice"][idx] for x in items], top),
            "balanced_continuity": scores["balanced_continuity"],
            "longest_v": scores["v"]["longest_fraction"],
            "longest_h": scores["h"]["longest_fraction"],
            **{k: scores["all"][k] for k in _TRACE},
            "nodes": sum(r["nodes_v"] + r["nodes_h"] for r in tr),
            **perf,
            "ridge_link_s": sum(r["ridge_s"] + r["link_s"] for r in tr),
            "save_score_s": sum(r["save_score_s"] for r in tr),
            **_profiles(profiles),
            "by_family": {
                k: _profiles([p["by_family"][k] for p in profiles]) for k in ("v", "h")
            },
            "trace": scores,
        }


def _contrasts(rows, cubes, ids):
    table = {(r["model"], r["temperature"]): r for r in rows}
    data = {(r["model"], r["temperature"], r["cube"]): r for r in cubes}

    def diff(x, y, k):
        return (x[k] - y[k]) * 100 if None not in (x[k], y[k]) else None

    for (model, t), r in table.items():
        refs = [(model, 1.0)] if t != 1.0 else []
        refs.extend((key, t) for key in MODELS[MODELS.index(model) + 1 :])
        for ref, rt in refs:
            for key in (
                "balanced_continuity",
                "skeleton_recall",
                "fragmentation_rate",
                "top10_exact",
                "top10_near",
                "lattice_trace_1vx",
            ):
                delta = [diff(data[model, t, c], data[ref, rt, c], key) for c in ids]
                d = [v for v in delta if v is not None]
                yield {
                    "model": model,
                    "temperature": t,
                    "reference": ref,
                    "ref_temperature": rt,
                    "metric": key,
                    "pooled_delta_pp": diff(r, table[ref, rt], key),
                    "mean_cube_delta_pp": _mean(d),
                    "n": len(d),
                    "higher": sum(x > 0 for x in d),
                    "lower": sum(x < 0 for x in d),
                    "equal": d.count(0),
                }


def _log(rows):
    print(
        "Modelo        T    Top10 V/H ≤9µm  Continuidad   Cobertura   FWHM µm   Perfiles válidos / total"
    )
    for r in rows:
        width = r["fwhm_um"]
        label = "—" if width is None else f"{width:.2f}"
        print(
            f"{LABELS[r['model']]:10} {r['temperature']:5.2f} {r['top10_near']:12.2%} {r['balanced_continuity']:13.2%} {r['skeleton_recall']:12.2%} {label:>10}    {r['fwhm_valid']:>7} / {r['profile_support']}"
        )
    print("T = 1 es la referencia. Barrido exploratorio sobre S1A.")
    for m in MODELS:
        group = [r for r in rows if r["model"] == m]
        top = max(group, key=lambda r: r["balanced_continuity"])
        base = group[0]
        peak = base["process_peak_bytes"] or base["pool_peak_bytes"]
        source = "NVML" if base["process_peak_bytes"] else "pool"
        mem = f"{peak / 2**30:.2f} GiB ({source})" if peak else "sin medición"
        print(
            f"{LABELS[m]} · mayor continuidad en T={top['temperature']:g} · red y mapas compartidos {base['network_map_s']:.2f} s · pico {mem}"
        )


def publish(folder, spec, records):
    ids = spec["validation"]
    if len(set(ids)) != 8 or [r["id"] for r in records] != ids:
        raise ValueError("Incomplete S1A comparison")
    if any(set(r["models"]) != set(MODELS) for r in records):
        raise ValueError("Expected all four checkpoints for every cube")
    rows, cubes, stats, all_scores = [], [], {}, []
    for key in MODELS:
        items = [r["models"][key] for r in records]
        if [r["maps"]["id"] for r in items] != ids:
            raise ValueError("Mismatched cubes")
        stats[key] = pooled = map_stats.aggregate([i["maps"] for i in items])
        if pooled["support"] != SUPPORT:
            raise ValueError("Unexpected S1A human support")
        rows.extend(_combine(key, items, pooled))
        all_scores.extend({"model": key, "cube": "S1A", **s} for s in pooled["scores"])
        for name, item in zip(ids, items, strict=True):
            cubes.extend(
                {"cube": name, **r} for r in _combine(key, [item], item["maps"])
            )
            all_scores.extend(
                {"model": key, "cube": name, **s} for s in item["maps"]["scores"]
            )
    paired = list(_contrasts(rows, cubes, ids))
    _write(folder / "summary.csv", list(map(_scalar, rows)))
    _write(folder / "cubes.csv", list(map(_scalar, cubes)))
    _write(folder / "scores.csv", all_scores)
    _write(folder / "paired.csv", paired)
    map_delta.plot(folder, rows, cubes, ids)
    map_charts.plot(folder, rows, stats, cubes)
    map_transfer.plot(folder, rows)
    map_distributions.plot(folder, stats)
    save_json(
        folder / "results.json",
        {
            "protocol": spec,
            "rows": rows,
            "cube_rows": cubes,
            "paired": paired,
            "stats": stats,
            "slices": {r["id"]: r["images"] for r in records},
        },
    )
    _log(rows)
