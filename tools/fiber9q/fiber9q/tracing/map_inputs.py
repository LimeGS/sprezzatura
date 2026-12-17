"""Bind the completed B3 selection, V2 step 6000 and published Qual to 256³."""

import json
from pathlib import Path

from fiber9.prepare import save_json

from ..b3 import colab, select, train
from ..data import Cohort
from ..export import sha
from . import trace_ckpts, trace_inputs
from .ablation_export import export_ablation
from .context_selection import select_context
from .run import digest


def _winner(cohort: Cohort, root: Path) -> tuple[dict, dict, list[dict], dict]:
    """Recover only the final native selection, even if a window score is higher."""
    if not (root / "selected.json").is_file():
        raise FileNotFoundError(
            "Falta selected.json. Esperá a que termine el trazado y la exportación de B3."
        )
    chosen = json.loads((root / "selected.json").read_text())
    doc = json.loads((root / "results.json").read_text())
    report = doc["selection"]
    policy, history = select._history(cohort, root, [chosen])
    cfg = policy["training"]
    spec, ranked = report["protocol"], report["ranking"]
    if (
        cfg != train.config()
        or doc["last"] != history[-1]
        or doc["cohort"] != cohort.fingerprint
        or doc["test_evaluated"] is not False
        or doc["best"] != chosen
        or report["best"] != chosen
        or spec["schema"] != "fiber9q-b3-selection-1"
        or spec["training"] != digest(policy)
        or spec["cohort"] != cohort.fingerprint
        or spec["validation"] != [r["id"] for r in cohort.splits["validation"]]
        or spec["trial"] != select._TRIAL.plan(cohort.splits["validation"])
        or (report["side"], report["halo"]) != (264, 8)
    ):
        raise ValueError("Incompatible B3 selection, training protocol or cohort")

    # Rebuild the scheduled set from the verified final checkpoint. The
    # window winner may be an extra entry between two 1000-step snapshots.
    previous = {
        "training": cfg,
        "earlier_validations": history[:-1],
        "step": cfg["steps"],
    }
    candidates = colab.candidates(previous, history[-1])
    entries = [
        {k: row[k] for k in ("file", "step", "score", "sha256")} for row in ranked
    ]
    if (
        sorted(entries, key=lambda e: e["step"]) != candidates
        or entries[0] != chosen
        or any(
            row["support"] != 715646
            or any(not 0 <= row[key] <= 1 for key in select._ORDER)
            for row in ranked
        )
        or sorted(ranked, key=select._rank) != ranked
        or ranked[0]["manifest_sha256"] != doc["export_264"]["sha256"]
    ):
        raise ValueError("Incomplete or inconsistent B3 ranking")
    return policy, chosen, history, doc["export_264"]


def _b3(cohort: Cohort, root: Path, folder: Path) -> dict:
    policy, chosen, history, export = _winner(cohort, root)
    candidate, model, state = trace_ckpts._restore(root, policy, chosen)
    if state["earlier_validations"] != history[: history.index(chosen)]:
        raise ValueError("B3 selection is outside the final training lineage")
    del state
    source, pin = select.export_264(folder, model, candidate.sha256)
    manifest = json.loads(source.read_bytes())
    if (
        pin != export["sha256"]
        or sha(source) != pin
        or candidate.sha256 != export["checkpoint_sha256"]
        or manifest["weights_sha256"] != export["weights_sha256"]
    ):
        raise ValueError("B3 checkpoint differs from the selected native export")
    # The existing BF16 worker already accepts this smaller native context.
    # Keep the weights, graph and source checkpoint pin identical to selection.
    path = source.with_name("manifest-256.json")
    save_json(path, {**manifest, "side": 256})
    return {
        "step": candidate.step,
        "kind": "fiber9q",
        "path": path,
        "pin": sha(path),
        "checkpoint": candidate.sha256,
    }


def inputs(cohort: Cohort, b3: Path, v2: Path, cache: Path, tmp: Path) -> dict:
    """Create matched native inputs in fresh scratch without writing to training runs."""
    if any(
        out.resolve().is_relative_to(root.resolve())
        for root in (b3, v2)
        for out in (tmp, cache)
    ):
        raise ValueError("Use scratch and cache paths outside B3 and V2")
    folder = tmp / "bindings"
    folder.mkdir(parents=True, exist_ok=False)
    winner = _b3(cohort, b3, folder / "b3")
    (candidate,), _ = select_context(cohort, v2, v2, "6000", 1)
    path, pin = export_ablation(candidate, cohort, folder / "v2", 256)
    qual = trace_inputs.qual_checkpoint(cache)
    return {
        "b3": winner,
        "v2": {
            "step": candidate.step,
            "kind": "fiber9q",
            "path": path,
            "pin": pin,
            "checkpoint": candidate.sha256,
        },
        "qual": {
            "step": None,
            "kind": "qual",
            "path": qual,
            "pin": trace_inputs.QUAL_SHA,
            "checkpoint": trace_inputs.QUAL_SHA,
        },
    }
