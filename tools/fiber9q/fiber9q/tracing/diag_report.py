"""Report S5-selected settings and paired S1A differences without retuning."""

import math

from fiber9.prepare import save_json

from . import diag_charts, diag_geometry, diag_images, diag_maps
from . import diag_plan as p
from .context_report import _write

FIGURES = {
    **diag_charts.FIGURES,
    "density.png": "Densidad",
    "complementarity.png": "Complementariedad",
    "gaps.png": "Huecos",
    "profiles.png": "Perfiles",
    "parallels.png": "Paralelas",
}


def _contrasts(rows, cubes):
    index = {(r["model"], r["mode"]): r for r in rows}
    paired = {(r["model"], r["mode"], r["cube"]): r for r in cubes}
    ids = sorted({r["cube"] for r in cubes})
    for (k, mode), row in index.items():
        for ref in dict.fromkeys(
            [("qual", "base"), ("v2", "base"), ("v2", "tuned"), (k, "base")]
        ):
            if ref == (k, mode):
                continue
            for metric in (
                "balanced_continuity",
                "skeleton_recall",
                "vertical",
                "horizontal",
            ):
                deltas = [
                    100 * (paired[k, mode, c][metric] - paired[*ref, c][metric])
                    for c in ids
                ]
                yield {
                    "model": k,
                    "mode": mode,
                    "reference": ref[0],
                    "reference_mode": ref[1],
                    "metric": metric,
                    "pooled_delta_pp": 100 * (row[metric] - index[ref][metric]),
                    "mean_cube_delta_pp": math.fsum(deltas) / len(ids),
                    "higher": sum(x > 0 for x in deltas),
                    "lower": sum(x < 0 for x in deltas),
                    "ties": deltas.count(0.0),
                    "n": len(deltas),
                }


def _timing(doc, k):
    if k in p.ENSEMBLES:
        weights, _ = p.ENSEMBLES[k]
        keys = [m for m, w in zip(p.INDIVIDUAL, weights, strict=True) if w]
    else:
        keys = [k]
    net = [doc["net"][m] for m in keys]
    return {
        "network_s": sum(n["network_s"] for n in net),
        "blend_s": doc["blend_s"].get(k, 0.0),
        "network_pool_peak_bytes": max(n["pool_peak_bytes"] or 0 for n in net) or None,
        "network_process_peak_bytes": max(n.get("process_peak_bytes") or 0 for n in net)
        or None,
        "cube_torch_peak_bytes": doc["torch_peak_bytes"],
    }


def publish(folder, spec, cal, selection, docs):
    if [d["id"] for d in docs] != spec["validation"] or selection != p.select(cal):
        raise ValueError(
            "Results differ from the planned validation or frozen S5 selection"
        )
    rows, cubes = [], []
    for key, pair, mode in p.paired(selection):
        name = p.trial(key, pair)
        records = [d["native"][name] for d in docs]
        perf = [_timing(d, key) for d in docs]
        total = {
            f: math.fsum(t[f] for t in perf)
            if f.endswith("_s")
            else max(t[f] or 0 for t in perf) or None
            for f in perf[0]
        }
        rows.append({**p.pool(key, pair, mode, records), **total})
        for d, r, t in zip(docs, records, perf, strict=True):
            cubes.append({"cube": d["id"], **p.pool(key, pair, mode, [r]), **t})
    paired = list(_contrasts(rows, cubes))
    for f, items in (("validation", rows), ("cubes", cubes), ("paired", paired)):
        _write(folder / f"{f}.csv", items)
    maps = diag_maps.aggregate([d["maps"] for d in docs])
    geometry = diag_geometry.aggregate([d["geometry"] for d in docs])
    diag_maps.plot(folder, maps)
    diag_geometry.plot(folder, geometry)
    diag_charts.plot(folder, cal, rows, cubes, selection["finalists"])
    report = {
        "protocol": spec,
        "selection": selection,
        "calibration": cal,
        "validation": rows,
        "cube_rows": cubes,
        "paired": paired,
        "maps": maps,
        "geometry": geometry,
        "geometry_by_cube": [d["geometry"] for d in docs],
        "images": [d["images"] for d in docs],
        "figures": list(FIGURES.items()),
        "cube_figures": list(diag_images.FIGURES.items()),
        "unique_validation_traces": len(p.schedule(selection)) * len(docs),
    }
    save_json(folder / "results.json", report)
    print("S1A · continuidad V/H y cobertura · base → elección S5")
    print("Modelo         T   Umbral    Continuidad         Cobertura")
    table = {(r["model"], r["mode"]): r for r in rows}
    for k in p.ALL:
        b = table[k, "base"]
        r = table.get((k, "tuned"), b)
        print(
            f"{k:12} {r['temperature']:4.2f}   {r['threshold']:4.2f}   "
            f"{b['balanced_continuity']:6.2%} → {r['balanced_continuity']:6.2%}   "
            f"{b['skeleton_recall']:6.2%} → {r['skeleton_recall']:6.2%}"
        )
    winner = selection["finalists"]["overall"]
    print(f"Ganador de S5 · {winner} · diferencias de continuidad en S1A")
    for r in paired:
        if (r["model"], r["mode"], r["metric"]) == (
            winner,
            "tuned",
            "balanced_continuity",
        ):
            print(
                f"  Frente a {r['reference']} ({r['reference_mode']}) · {r['pooled_delta_pp']:+.2f} pp · mejor en {r['higher']}/{r['n']} cubos"
            )
