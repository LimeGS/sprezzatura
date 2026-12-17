"""Bind B3 steps 6000 and 10000, V2 step 6000 and published Qual to 256³."""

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
    """Verify the complete native ranking against the final validation history."""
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
    return policy, chosen, history, doc


def _b3_binding(root, folder, policy, history, entry, expected_pin, winner_export):
    candidate, model, state = trace_ckpts._restore(root, policy, entry)
    if state["earlier_validations"] != history[: history.index(entry)]:
        raise ValueError("B3 checkpoint is outside the final training lineage")
    del state
    source, pin = select.export_264(folder, model, candidate.sha256)
    manifest = json.loads(source.read_bytes())
    if pin != expected_pin or sha(source) != pin:
        raise ValueError(f"B3 step {candidate.step} differs from its native ranking")
    if winner_export is not None and (
        pin != winner_export["sha256"]
        or candidate.sha256 != winner_export["checkpoint_sha256"]
        or manifest["weights_sha256"] != winner_export["weights_sha256"]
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


def _b3(cohort: Cohort, root: Path, folder: Path) -> dict:
    """Check the winner even if neither requested step won the original selection."""
    policy, chosen, history, doc = _winner(cohort, root)
    pins = {r["step"]: r["manifest_sha256"] for r in doc["selection"]["ranking"]}
    entries = {e["step"]: e for e in history}
    steps = (6000, 10000)
    bindings = {}
    for step in dict.fromkeys((*steps, chosen["step"])):
        if step not in pins:
            raise ValueError(f"B3 step {step} is missing from the native ranking")
        item = _b3_binding(
            root,
            folder / str(step),
            policy,
            history,
            entries[step],
            pins[step],
            doc["export_264"] if step == chosen["step"] else None,
        )
        if step in steps:
            bindings[f"b3_{step}"] = item
    return bindings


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
    snapshots = _b3(cohort, b3, folder / "b3")
    (candidate,), _ = select_context(cohort, v2, v2, "6000", 1)
    path, pin = export_ablation(candidate, cohort, folder / "v2", 256)
    qual = trace_inputs.qual_checkpoint(cache)
    return {
        **snapshots,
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
