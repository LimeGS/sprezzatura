"""Select BF16 B3 snapshots on whole S1A cubes using the native tracer."""

import json
import math
import os
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import torch
from fiber9.prepare import save_json

from ..data import Cohort
from ..export import bundle, sha
from ..model import DEFAULT, Fiber9Q, graph
from ..tracing import refine_maps, run, trace_ckpts
from ..tracing.context_report import _write
from ..tracing.refinement import Trial

_TRIAL = Trial("A", 264, 8)
_MODEL = {**DEFAULT, "depths": [2, 2, 3, 3]}
_ORDER = (
    "balanced_continuity",
    "family_recall",
    "family_recall_1vx",
    "skeleton_recall",
)


def export_264(folder: Path, model: Fiber9Q, digest: str) -> tuple[Path, str]:
    """Bind the trace-only context to a checked standard BF16 bundle."""
    if model.config != _MODEL:
        raise ValueError("Expected the B3 architecture")
    source, pin = bundle(folder, model.eval(), digest, {}, 192)
    manifest = json.loads(source.read_bytes())
    if sha(source) != pin or manifest != {
        "schema": "fiber9q-v1",
        "model": "fiber9q",
        "side": 192,
        "batch": 1,
        "voxel_size_um": 9,
        "checkpoint_sha256": digest,
        "weights_sha256": sha(folder / "weights.bin"),
        "ops": graph(**_MODEL),
        "config": _MODEL,
        "profile": {},
    }:
        raise ValueError("B3 BF16 bundle verification failed")
    path = folder / "manifest-264.json"
    save_json(path, {**manifest, "side": _TRIAL.side})
    return path, sha(path)


def _history(cohort, root, entries):
    from .train import protocol

    policy = json.loads((root / "protocol.json").read_text())
    cfg = policy["training"]
    if (
        cfg["experiment"] != "fiber9q-b3-bf16"
        or cfg["model"] != _MODEL
        or policy
        != protocol(cohort, cfg, cohort.windows("validation", cfg["valid_side"]))
    ):
        raise ValueError("B3 dataset, recipe or implementation mismatch")
    last = json.loads((root / "last.json").read_text())
    _, _, state = trace_ckpts._restore(root, policy, last)
    history = [*state["earlier_validations"], last]
    steps = [e["step"] for e in history]
    requested = [e["step"] for e in entries]
    if (
        steps
        != [*range(cfg["valid_every"], cfg["steps"], cfg["valid_every"]), cfg["steps"]]
        or not entries
        or requested != sorted(set(requested))
        or any(e not in history or e["score"] is None for e in entries)
    ):
        raise ValueError(
            "Expected scheduled B3 validation snapshots from the final checkpoint"
        )
    return policy, history


def _top10(row, stage):
    """Match the earlier Top 10% benchmark, including the flat ZYX tie order."""
    zyx, families = refine_maps.annotated_cells(row, stage / "truth.bin")
    near = refine_maps._neighbours(zyx, row["shape"])
    p, correct, cuts = refine_maps._read(
        stage / "presence.f32", row["shape"], near, families
    )
    cutoff, budget = cuts[refine_maps._SETTINGS.index(("density", 0.1))]
    mask, ties = refine_maps._mask(p, cutoff, budget)
    hits = mask[near] & correct
    return {
        "id": row["id"],
        "support": len(zyx),
        "exact": int(hits[:, 0].sum()),
        "near": int(hits.any(1).sum()),
        "cutoff": cutoff,
        "budget": budget,
        "ties": int(ties),
    }


def _maps(exe, cohort, device, binding, tmp, folder, identity):
    rows = cohort.splits["validation"]
    receipt = folder / "top10.json"
    pin = run.digest(identity)
    try:
        doc = json.loads(receipt.read_text())
        if (
            doc.pop("sha256") == run.digest(doc)
            and doc["identity"] == pin
            and [r["id"] for r in doc["cubes"]] == [row["id"] for row in rows]
        ):
            return doc["cubes"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    jobs = []
    for row in rows:
        stage = tmp / "cubes" / row["id"]
        if not stage.exists():
            run.prepare_cube(cohort, row, stage)
        jobs.append({"id": row["id"], "folder": str(stage), "zyx": row["shape"]})
    task = tmp / "maps.json"
    save_json(task, jobs)
    side, halo = _TRIAL.side, _TRIAL.halo
    cubes = []

    def consume(row, record):
        if record != {
            "id": row["id"],
            "side": side,
            "halo": halo,
            "windows": math.prod(
                math.ceil(d / (side - 2 * halo)) for d in row["shape"]
            ),
            "values": 2 * math.prod(row["shape"]),
        }:
            raise ValueError("Unexpected B3 map geometry")
        stage = tmp / "cubes" / row["id"]
        cubes.append(_top10(row, stage))
        (stage / "presence.f32").unlink()

    print("Mapas de presencia · Top 10 % · familia exacta y a 9 µm", flush=True)
    run.stream(
        [
            exe,
            device,
            "fiber9q",
            *binding,
            identity["checkpoint"],
            task,
            str(side),
            "presence",
            str(halo),
        ],
        rows,
        consume,
    )
    doc = {"identity": pin, "cubes": cubes}
    save_json(receipt, {**doc, "sha256": run.digest(doc)})
    return cubes


def _row(entry, traces, cubes):
    support = sum(c["support"] for c in cubes)
    if (
        [c["id"] for c in cubes] != [c["id"] for c in traces["cubes"]]
        or support != 715646
        or any(not 0 <= c["exact"] <= c["near"] <= c["support"] for c in cubes)
    ):
        raise ValueError("Unexpected S1A map support")
    summary, perf = traces["summary"], traces["performance"]
    return {
        **entry,
        "manifest_sha256": traces["identity"]["manifest_sha256"],
        "balanced_continuity": summary["balanced_continuity"],
        "skeleton_recall": summary["all"]["skeleton_recall"],
        "fragmentation_rate": summary["all"]["fragmentation_rate"],
        "axial_deg": summary["all"]["axial_deg"],
        "family_recall": sum(c["exact"] for c in cubes) / support,
        "family_recall_1vx": sum(c["near"] for c in cubes) / support,
        "support": support,
        "trace_s": perf["trace_s"],
        "pool_peak_bytes": perf["pool_peak_bytes"],
        "process_peak_bytes": perf["process_peak_bytes"],
        "folder": traces["folder"],
    }


def _rank(row):
    return (*(-row[k] for k in _ORDER), row["step"])


def select(
    cohort: Cohort, root: Path, base: Path, entries: list[dict], *, device="cuda"
) -> dict:
    """Evaluate scored checkpoints in a new process after training releases VRAM."""
    if device not in ("cpu", "cuda"):
        raise ValueError("Expected cpu or cuda")
    torch.set_num_threads(1)
    os.environ.pop("SPREZZATURA_NN_POINTWISE", None)
    os.environ["SPREZZATURA_NN_ALGORITHMS"] = "heuristic"
    spec = run.protocol(cohort, device)
    rows = cohort.splits["validation"]
    if (
        len(set(spec["validation"])) != 8
        or sorted(r["shape"] for r in rows) != [[225] * 3] * 6 + [[450] * 3] * 2
        or any(
            (r["scroll"], r["split"], r["voxel_size_um"]) != ("s1a", "validation", 9)
            for r in rows
        )
    ):
        raise ValueError("Expected eight S1A validation cubes at 9 µm")
    policy, history = _history(cohort, root, entries)
    for k in ("qual_url", "qual_revision", "notice"):
        del spec[k]
    spec.update(
        schema="fiber9q-b3-selection-1",
        training=run.digest(policy),
        window=_TRIAL.side,
        border=_TRIAL.halo,
        trial=_TRIAL.plan(rows),
        tracer="ridge, greedy links and straight bridges",
        min_strength=_TRIAL.milli / 1000,
        map_density=0.1,
        order=[*_ORDER, "earliest step"],
        algorithms="cuDNN heuristic and cuBLAS pointwise",
    )
    hw = spec["hardware"]
    cache = base / "fiber9q_trace_cache"
    cuda = device == "cuda"
    if cuda:
        hw["nvcc"] = run.colab_toolkit(cache, hw["sm"], hw["cuda"])
    folder = root / "selection" / run.digest(spec)[:16]
    save_json(folder / "protocol.json", spec)
    print("Compilando el trazador nativo para B3 · 264³ · halo 8", flush=True)
    exe = run.build(cache / "b3-bin", cuda, hw.get("sm", 120))
    subprocess.run([exe, "selftest"], check=True)
    ranking = []
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        tmp = Path(scratch)
        for i, entry in enumerate(entries, 1):
            print(f"\n[{i}/{len(entries)}] B3 · paso {entry['step']}", flush=True)
            verified, model, state = trace_ckpts._restore(root, policy, entry)
            if state["earlier_validations"] != history[: history.index(entry)]:
                raise ValueError("Inconsistent B3 checkpoint history")
            candidate = replace(verified, label=f"B3-{verified.step:06d}")
            del state
            binding = export_264(tmp / candidate.label, model, candidate.sha256)
            del model
            traces = run._evaluate(
                exe,
                spec,
                cohort,
                tmp,
                folder,
                candidate,
                profile_side=_TRIAL.side,
                trial=_TRIAL,
                b3_binding=binding,
            )
            maps = _maps(
                exe,
                cohort,
                device,
                binding,
                tmp,
                folder / traces["folder"],
                traces["identity"],
            )
            ranking.append(_row(entry, traces, maps))
    ranking.sort(key=_rank)
    best = next(e for e in entries if e["sha256"] == ranking[0]["sha256"])
    report = {
        "best": best,
        "ranking": ranking,
        "side": _TRIAL.side,
        "halo": _TRIAL.halo,
        "protocol": spec,
        "directory": str(folder.relative_to(root)),
    }
    _write(folder / "leaderboard.csv", ranking)
    save_json(folder / "results.json", report)
    print("\nValidación S1A · 8 cubos · presencia al 10 % de densidad")
    print("  Paso   Cont. V/H  Cobertura  Exacta  ≤9 µm    Trazado")
    for r in ranking:
        print(
            f"{r['step']:6d}  {r['balanced_continuity']:10.2%} {r['skeleton_recall']:10.2%}"
            f" {r['family_recall']:7.2%} {r['family_recall_1vx']:7.2%}   {r['trace_s']:6.2f} s"
        )
    print("Mejor B3 por continuidad balanceada", best["step"], flush=True)
    return report
