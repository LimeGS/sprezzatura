"""Compare untraced maps using identical core ownership, then discard dense scratch."""

import json
import math
import shutil
from pathlib import Path

import numpy as np
from fiber9.prepare import atomic, save_json, sha256

from . import refine_maps, run
from .ablation_export import export_ablation

# V2 has three-class presence. Qual preserves all four classes in its denominator.
# All three executions use the same 232^3 core, origin of that core and seam planes.
PASSES = {"v264": (264, 16), "v256": (256, 12), "qual": (256, 12)}
PAIRS = {"v264": "maps_264_vs_256", "v256": "maps_256_vs_256"}


def _example(stage: Path, row: dict, target: Path):
    """Render the same human-supported section in every map on a fixed scale."""
    from matplotlib.figure import Figure

    shape = tuple(row["shape"])
    points, families = refine_maps.annotated_cells(row, stage / "truth.bin")
    z = int(np.bincount(points[:, 0], minlength=shape[0]).argmax())
    plane = points[:, 0] == z
    y, x = points[plane, 1:].T
    fig = Figure(figsize=(13, 4), dpi=150, layout="constrained")
    fig.suptitle(f"{row['id']} · z = {z} · 9 µm")
    axes = fig.subplots(1, 4)
    ct = np.memmap(stage / "ct.u8", "u1", "r", shape=shape)
    axes[0].imshow(ct[z], cmap="gray", interpolation="nearest")
    axes[0].scatter(x, y, c=np.where(families[plane] == 1, "#00BDFF", "#FF8940"), s=2)
    axes[0].set_title("CT · anotaciones V azul, H naranja", fontsize=10)
    for ax, (key, label) in zip(
        axes[1:],
        (("v264", "Fiber9Q 264³"), ("v256", "Fiber9Q 256³"), ("qual", "Qual V2 256³")),
        strict=True,
    ):
        m = np.memmap(stage / (key + ".f32"), "<f4", "r", shape=(2, *shape))
        im = ax.imshow(
            m[:, z].sum(0), cmap="magma", vmin=0, vmax=1, interpolation="nearest"
        )
        ax.set_title(label, fontsize=10)
    for ax in axes:
        ax.set_axis_off()
    fig.colorbar(im, ax=axes[1:].tolist(), shrink=0.68, label="P(V) + P(H)")
    with atomic(target) as tmp:
        fig.savefig(tmp, format="png")


def _cached(path: Path, cube: str, pin: str, plot: bool):
    try:
        doc = json.loads((path / "receipt.json").read_text())
        if (
            doc.pop("sha256") != run.digest(doc)
            or doc["protocol"] != pin
            or any(doc["results"][k]["id"] != cube for k in PAIRS)
            or (plot and doc["slice"] != sha256(path / "slice.png"))
        ):
            return None
        return doc["results"]
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        return None


def _infer(exe, device, cohort, tmp, rows, v2, qual):
    jobs = []
    for row in rows:
        stage = tmp / "cubes" / row["id"]
        if not stage.exists():
            run.prepare_cube(cohort, row, stage)
        jobs.append({"id": row["id"], "zyx": row["shape"], "folder": str(stage)})
    task = tmp / "maps.json"
    save_json(task, jobs)
    for name, (side, halo) in PASSES.items():
        if side - 2 * halo != 232:
            raise ValueError("Mismatched map footprint")
        if name == "qual":
            path, pin, kind, source = qual.path, qual.sha256, "qual", qual.sha256
        else:
            path, pin = export_ablation(v2, cohort, tmp / v2.label, side)
            kind, source = "fiber9q", v2.sha256

        def consume(row, rec, side=side, halo=halo, name=name):
            n = 2 * math.prod(row["shape"])
            raw = tmp / "cubes" / row["id"] / "presence.f32"
            if (
                rec
                != {
                    "id": row["id"],
                    "windows": math.prod(math.ceil(d / 232) for d in row["shape"]),
                    "side": side,
                    "halo": halo,
                    "values": n,
                }
                or raw.stat().st_size != 4 * n
            ):
                raise ValueError("Unexpected native probability volume")
            raw.replace(raw.with_name(name + ".f32"))

        print(
            f"Presencia {name} · {side}³ · halo {halo} · {len(rows)} cubos", flush=True
        )
        run.stream(
            [
                exe,
                device,
                kind,
                path,
                pin,
                source,
                task,
                str(side),
                "presence",
                str(halo),
            ],
            rows,
            consume,
        )


def _groups(tmp, rows):
    # Each active cube requires three two-channel float32 maps and its CT.
    # Leave scratch available for worker files and exports. On a small disk
    # process fewer cubes together without altering the tile decomposition.
    budget = shutil.disk_usage(tmp).free - (1 << 30)
    group = []
    used = 0
    for row in rows:
        size = 25 * math.prod(row["shape"])
        if size > budget:
            raise OSError(
                "Falta espacio local para los mapas. Liberá 4 GiB en /content."
            )
        if used + size > budget:
            yield group
            group = []
            used = 0
        group.append(row)
        used += size
    if group:
        yield group


def _baseline_files(folder, traces, cube):
    # Bind lattice diagnostics to the actual trace bytes, including after a
    # partial resume. An unavailable baseline still permits map-only results.
    paths = {}
    for key, name in (("v264", "A@264"), ("v256", "A@256"), ("qual", "G@256")):
        item = traces.get(name)
        if item is None:
            continue
        path = folder / item["folder"] / cube / "fibres.bin"
        digest = sha256(path)
        if (
            digest
            != json.loads(path.with_name("receipt.json").read_text())["curves_sha256"]
        ):
            raise ValueError("Baseline trace changed after scoring")
        paths[key] = (path, digest)
    return paths


def compare_presence(exe, spec, cohort, tmp, folder, v2, qual, *, traces, plot):
    rows = cohort.splits["validation"]
    if [r["id"] for r in rows] != spec["validation"]:
        raise ValueError("Invalid S1A ordering")
    pin = run.digest(spec)
    dest = folder / "maps_by_cube"
    collected = {}
    missing = []
    baselines, pins = {}, {}
    for row in rows:
        cube = row["id"]
        paths = baselines[cube] = _baseline_files(folder, traces, cube)
        pins[cube] = run.digest(
            {"protocol": pin, "curves": {k: v[1] for k, v in paths.items()}}
        )
        cached = _cached(dest / cube, cube, pins[cube], plot)
        if cached is None:
            missing.append(row)
        else:
            collected[cube] = cached
    print(
        f"Mapas de presencia · {len(collected)}/{len(rows)} cubos verificados",
        flush=True,
    )
    for group in _groups(tmp, missing):
        _infer(exe, spec["hardware"]["device"], cohort, tmp, group, v2, qual)
        for row in group:
            cube = row["id"]
            stage = tmp / "cubes" / cube
            files = {k: stage / (k + ".f32") for k in PASSES}
            paths = baselines[cube]
            results = {
                k: refine_maps.compare_cube(
                    row,
                    files[k],
                    files["qual"],
                    stage / "truth.bin",
                    traces=(paths[k][0], paths["qual"][0])
                    if k in paths and "qual" in paths
                    else None,
                )
                for k in PAIRS
            }
            sample = dest / cube / "slice.png"
            if plot:
                _example(stage, row, sample)
            doc = {
                "protocol": pins[cube],
                "results": results,
                "slice": sha256(sample) if plot else None,
            }
            save_json(dest / cube / "receipt.json", {**doc, "sha256": run.digest(doc)})
            collected[cube] = results
            for path in files.values():
                path.unlink()
            print(
                f"  {len(collected)}/{len(rows)} · {cube} · comparación guardada",
                flush=True,
            )
    reports = {}
    for key, name in PAIRS.items():
        print(f"\nFiber9Q {PASSES[key][0]}³ vs. Qual V2 256³ · núcleo 232³", flush=True)
        records = [collected[r["id"]][key] for r in rows]
        report = refine_maps.publish_maps(folder / name, records, plot=plot)
        reports[name] = report["summary"]
        save_json(
            folder / name / "inputs.json",
            {"protocol": pin, "fiber9q": PASSES[key], "qual": PASSES["qual"]},
        )
    return reports
