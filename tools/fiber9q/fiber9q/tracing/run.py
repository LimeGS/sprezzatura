"""Drive the native paired trace benchmark and publish only complete paired tables."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from fiber9.prepare import atomic, save_json, sha256

from ..v2_colab import data
from .trace_build import ROOT, build, colab_toolkit
from .trace_ckpts import Candidate, export_candidate, select
from .trace_inputs import (
    QUAL_REV,
    QUAL_SHA,
    QUAL_URL,
    prepare_calibration,
    prepare_cube,
    qual_checkpoint,
)
from .trace_reader import verify_traces
from .trace_report import print_table, summarize

NOTICE = (
    "S1A es validación. Qual V2 incluye PHercParis4 en su entrenamiento. "
    "Se desconoce el solapamiento exacto. Las zonas sin anotar son desconocidas."
)


def digest(obj):
    blob = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def protocol(cohort, device):
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    hardware = {"device": device}
    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            raise RuntimeError(
                "Se necesita una GPU con BF16 nativo. Activá la GPU en Colab."
            )
        major, minor = torch.cuda.get_device_capability()
        hardware.update(
            gpu=torch.cuda.get_device_name(),
            sm=10 * major + minor,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        )
    return {
        "schema": "fiber9q-s1a-trace-1",
        "revision": revision,
        "cohort": cohort.fingerprint,
        "validation": [r["id"] for r in cohort.splits["validation"]],
        "hardware": hardware,
        "qual_revision": QUAL_REV,
        "qual_url": QUAL_URL,
        "window": 128,
        "border": 16,
        "pitch_um": 9,
        "precision": "bf16",
        "tracer": "ridge-global-straight-bridges",
        "heads": ["V", "H"],
        "min_length_um": 150,
        "tolerance_um": 18,
        "consensus": False,
        "primary": "harmonic mean of V and H length-weighted longest fractions",
        "notice": NOTICE,
    }


def _check(row, record, identity=None):
    core = 96
    if identity and "side" in identity:
        from .context_worker import check_profile

        check_profile(row, record, identity)
        core = identity["side"] - 2 * identity.get("halo", 16)
        if "halo" in identity and (
            record["halo"] != identity["halo"]
            or record["views"] != (4 if identity["variant"] == "R" else 1)
        ):
            raise ValueError("Unexpected tiling or number of views")
        if "variant" in identity:
            if (
                row["split"] != identity["role"]
                or record["variant"] != identity["variant"]
                or record["threshold_milli"] != identity["threshold_milli"]
            ):
                raise ValueError("Ablation receipt does not match this trial")
            for key, variants in (
                ("shifted", "CFJKLMNS"),
                ("rotated", "DFIO"),
                ("centre_nodes", "HFI"),
                ("affinity_edges", "EFIP"),
            ):
                count = record[key]
                if (
                    type(count) is not int
                    or count < 0
                    or (count and identity["variant"] not in variants)
                ):
                    raise ValueError("Invalid auxiliary usage counter")
    m = record["metrics"]
    if (
        record["id"] != row["id"]
        or record["windows"] != math.prod(math.ceil(n / core) for n in row["shape"])
        or m["pitch_um"] != 9
        or m["tolerance_voxels"] != 2
        or m["all"]["truth_runs"] + m["excluded_ambiguous_runs"]
        != row["counts"]["instances"]
        or m["v"]["truth_runs"] != row["counts"]["vertical"]
        or m["h"]["truth_runs"] != row["counts"]["horizontal"]
    ):
        raise ValueError(
            "Native worker returned an unexpected cube, family or geometry"
        )


def _cached(folder, row, identity):
    receipt = folder / "receipt.json"
    curves = folder / "fibres.bin"
    if not receipt.is_file() or not curves.is_file():
        return None
    try:
        doc = json.loads(receipt.read_text())
        stored = doc.pop("sha256")
        if (
            stored != digest(doc)
            or doc["identity"] != identity
            or sha256(curves) != doc["curves_sha256"]
        ):
            return None
        _check(row, doc["result"], identity)
        return doc["result"]
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return None


def _publish(folder, src, row, identity, record):
    _check(row, record, identity)
    verify_traces(src, record["metrics"])
    checksum = sha256(src)
    with atomic(folder / "fibres.bin") as tmp:
        shutil.copyfile(src, tmp)
        if sha256(tmp) != checksum:
            raise OSError("Drive trace copy failed verification")
    doc = {"identity": identity, "curves_sha256": checksum, "result": record}
    save_json(folder / "receipt.json", {**doc, "sha256": digest(doc)})


def stream(cmd, rows, consume):
    # Never treat a truncated stdout stream or abnormal worker exit as success.
    with subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE) as worker:
        try:
            count = 0
            for line in worker.stdout:
                if count == len(rows):
                    raise ValueError("Unexpected extra cube from native trace worker")
                consume(rows[count], json.loads(line))
                count += 1
            if worker.wait() or count != len(rows):
                raise RuntimeError(
                    f"Native trace worker exited with {worker.returncode} after {count}/{len(rows)} cubes"
                )
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()


def evaluate(exe, spec, cohort, tmp, root, candidate, *, profile_side=None, trial=None):
    return _evaluate(
        exe, spec, cohort, tmp, root, candidate, profile_side=profile_side, trial=trial
    )


def _evaluate(
    exe, spec, cohort, tmp, root, candidate, *, profile_side, trial, b3_binding=None
):
    """Share staging, verification and resumption with the checked B3 exporter."""
    if b3_binding is not None and (
        spec["schema"] != "fiber9q-b3-selection-1"
        or candidate.label != f"B3-{candidate.step:06d}"
        or trial is None
        or trial.label != "A@264-h8"
    ):
        raise ValueError("Unexpected B3 trace request")
    role = trial.role if trial else "validation"
    if role not in ("validation", "calibration") or (
        trial and profile_side != trial.side
    ):
        raise ValueError("Incorrect ablation geometry or split")
    rows = cohort.splits[role]
    prepare = prepare_cube if role == "validation" else prepare_calibration
    identity = {
        "protocol": digest(spec),
        "label": candidate.label,
        "checkpoint": candidate.sha256,
    }
    if b3_binding is not None:
        identity["manifest_sha256"] = b3_binding[1]
    label = candidate.label
    launch = stream
    side = 128
    if profile_side is not None:
        from .context_worker import profile_stream

        side = profile_side
        identity.update(side=side, device=spec["hardware"]["device"])
        label += f"@{side}"
        launch = profile_stream
    halo = getattr(trial, "halo", None)
    if trial:
        identity.update(role=role, variant=trial.variant, threshold_milli=trial.milli)
        label += f"-{role}-{trial.variant}-{trial.milli}"
    if halo is not None:
        identity["halo"] = halo
        label += f"-h{halo}"
    folder = root / f"{label}-{candidate.sha256[:16]}"
    records, missing = {}, []
    for row in rows:
        cube = row["id"]
        cached = _cached(folder / cube, row, identity)
        if cached is None:
            missing.append(row)
        else:
            records[cube] = cached
    print(
        f"\n{label} · {len(records)}/{len(rows)} cubos verificados",
        flush=True,
    )
    if missing:
        if b3_binding is not None:
            path, pin = b3_binding
            kind = "fiber9q"
        elif candidate.label == "Qual-V2":
            path, pin, kind = candidate.path, QUAL_SHA, "qual"
        else:
            kind = "fiber9q"
            if trial:
                from .ablation_export import export_ablation

                path, pin = export_ablation(
                    candidate, cohort, tmp / candidate.label, side
                )
            else:
                path, pin = export_candidate(candidate, cohort, tmp / label, side)
        jobs = []
        for row in missing:
            cube = row["id"]
            stage = tmp / "cubes" / cube
            if not stage.exists():
                prepare(cohort, row, stage)
            jobs.append({"id": cube, "folder": str(stage), "zyx": row["shape"]})
        task = tmp / "jobs.json"
        save_json(task, jobs)

        def consume(row, record):
            cube = row["id"]
            source = tmp / "cubes" / cube / "fibres.bin"
            _publish(folder / cube, source, row, identity, record)
            source.unlink()
            records[cube] = record
            m = record["metrics"]["all"]
            print(
                f"  {len(records)}/{len(rows)} · {m['predicted_paths']} trazas · "
                f"cobertura {m['skeleton_recall']:.2%} · continuidad {m['longest_fraction']:.2%} · "
                f"red y crestas {record['predict_ridge_s']:.1f} s · "
                f"enlaces {record['link_s']:.1f} s · guardado y métricas {record['save_score_s']:.1f} s",
                flush=True,
            )

        args = ["profile"] if profile_side is not None else []
        if halo is not None:
            args = ["refine", trial.variant, str(halo)]
        elif trial:
            args.extend([trial.variant, str(trial.milli)])
        launch(
            [
                exe,
                spec["hardware"]["device"],
                kind,
                path,
                pin,
                candidate.sha256,
                task,
                str(side),
                *args,
            ],
            missing,
            consume,
        )
    ordered = [records[row["id"]] for row in rows]
    summary = summarize([r["metrics"] for r in ordered])
    if (
        summary["v"]["truth_runs"],
        summary["h"]["truth_runs"],
        summary["excluded_ambiguous_runs"],
    ) != ((1079, 1186, 47) if role == "validation" else (160, 261, 21)):
        raise ValueError(f"Unexpected {role} coverage")
    result = {
        "identity": identity,
        "step": candidate.step or None,
        "prior_window_score": candidate.score,
        "summary": summary,
        "folder": folder.name,
        "cubes": ordered,
        "seconds": {
            k: sum(r[k] for r in ordered)
            for k in ("predict_ridge_s", "link_s", "save_score_s")
        },
    }
    if profile_side is not None:
        from .context_report import performance

        result.update(
            side=side,
            performance=performance(
                ordered,
                [row["shape"] for row in rows],
                side,
                halo=halo if halo is not None else 16,
            ),
        )
    if trial:
        result.update(variant=trial.variant, min_strength=trial.milli / 1000, role=role)
    if halo is not None:
        result.update(halo=halo, description=trial.description)
    save_json(folder / "summary.json", result)
    return result


def publish_table(root, spec, results, selection=None):
    scores = {name: result["summary"] for name, result in results.items()}

    def key(name):
        return (
            -scores[name]["balanced_continuity"],
            -scores[name]["all"]["skeleton_recall"],
            name,
        )

    order = sorted(scores, key=key)
    best = next(name for name in order if name.startswith("V2-"))
    comparison = root / (
        "comparison-"
        + digest([selection, *[results[k]["identity"] for k in order]])[:16]
    )
    for by_cube, filename in ((False, "leaderboard.csv"), (True, "cubes.csv")):
        with atomic(comparison / filename) as tmp, tmp.open("w", newline="") as f:
            writer = None
            for name in order:
                model = results[name]
                items = (
                    [(c["id"], c["metrics"]) for c in model["cubes"]]
                    if by_cube
                    else [("S1A", scores[name])]
                )
                for cube, m in items:
                    for family in ("all", "v", "h"):
                        rec = {
                            "model": name,
                            "cube": cube,
                            "family": family,
                            "checkpoint_sha256": model["identity"]["checkpoint"],
                            "balanced_continuity": m.get("balanced_continuity"),
                            **m[family],
                        }
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(rec))
                            writer.writeheader()
                        writer.writerow(rec)
    save_json(
        comparison / "results.json",
        {
            "protocol": spec,
            "selection": selection,
            "order": order,
            "best_v2": best,
            "models": results,
        },
    )
    print("\n" + print_table(scores))
    print(NOTICE)
    print("Mejor V2 por continuidad entre los evaluados", best)
    print("Informe, tablas y detalle por cubo", comparison)
    return comparison


def run(args):
    if not args.v1.is_file():
        raise FileNotFoundError(
            f"Revisá la ruta del checkpoint V1 de 10.000 pasos. Falta {args.v1}"
        )
    if not (args.v2 / "last.json").is_file():
        raise FileNotFoundError(
            f"Revisá la ruta de la corrida V2. Falta {args.v2 / 'last.json'}"
        )
    snapshot = json.loads((args.v2 / "last.json").read_text())
    step = snapshot["step"]
    if step != 10000 and not args.partial:
        raise ValueError(
            "V2 aún no llegó a 10.000 pasos. Usá --partial para evaluar la última copia guardada."
        )
    selection = {
        "strategy": args.selection,
        "snapshot": snapshot,
        "partial": step != 10000,
    }
    print(f"Último respaldo fijado para esta comparación · V2 {step}/10000", flush=True)
    if step != 10000:
        print(
            "Comparación provisional. Podés repetirla al terminar el entrenamiento.",
            flush=True,
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Activá la GPU en Colab.")
    torch.set_num_threads(1)
    print(NOTICE, flush=True)
    cohort = data(args.base)
    spec = protocol(cohort, args.device)
    print("Hardware", spec["hardware"], flush=True)
    print("Verificando checkpoints y protocolo de validación…", flush=True)
    models = select(
        cohort,
        args.v1,
        args.pin,
        args.v2,
        args.selection,
        allow_partial=args.partial,
        snapshot=snapshot,
    )
    cache = args.base / "fiber9q_trace_cache"
    if args.colab and args.device == "cuda":
        hw = spec["hardware"]
        hw["nvcc"] = colab_toolkit(cache, hw["sm"], hw["cuda"])
        print("Compilador", hw["nvcc"], flush=True)
    print("Verificando pesos de Qual V2…", flush=True)
    qual = qual_checkpoint(cache, args.qual)
    models.insert(1, Candidate("Qual-V2", qual, QUAL_SHA, 0, None))
    root = args.out / digest(spec)[:16]
    save_json(root / "protocol.json", spec)
    print("Comparación", ", ".join(m.label for m in models), flush=True)
    print("Destino", root, flush=True)
    print("Compilando C++20 y preparando el trazador…", flush=True)
    exe = build(cache / "bin", args.device == "cuda", spec["hardware"].get("sm", 120))
    subprocess.run([exe, "selftest"], check=True)
    print("Autoprueba de trazado superada", flush=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        results = {
            m.label: evaluate(exe, spec, cohort, Path(tmp), root, m) for m in models
        }
    result = publish_table(root, spec, results, selection)
    by_name = {m.label: m for m in models}
    winner = json.loads((result / "results.json").read_text())["best_v2"]
    print("Checkpoint", by_name[winner].path, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--selection", default="top3")
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Pin the last complete checkpoint of a run in progress",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--qual", type=Path)
    parser.add_argument(
        "--colab",
        action="store_true",
        help="Allow a local CUDA 13.1 toolkit if Colab lacks compatible nvcc",
    )
    parser.add_argument("--base", type=Path, default=Path("/content"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
