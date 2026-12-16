"""Freeze one V2 shortlist before comparing inference windows on S1A."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .. import v2
from ..data import Cohort
from .run import _check, digest
from .trace_ckpts import Candidate, _lineage, _verified_steps
from .trace_inputs import QUAL_REV, QUAL_SHA, QUAL_URL
from .trace_report import summarize

TRACE_REV = "439db54528128f8f62b670cd5e014b1d6348f6d0"


def _trace_order(doc, cohort, scheduled, snapshot):
    """Recompute the pooled ranking, rejecting incomplete or mixed reports."""
    rows = cohort.splits["validation"]
    spec = doc["protocol"]
    expected = {
        "schema": "fiber9q-s1a-trace-1",
        "revision": TRACE_REV,
        "cohort": cohort.fingerprint,
        "validation": [row["id"] for row in rows],
        "window": 128,
        "border": 16,
        "pitch_um": 9,
        "precision": "bf16",
        "tracer": "ridge-global-straight-bridges",
        "heads": ["V", "H"],
        "min_length_um": 150,
        "tolerance_um": 18,
        "consensus": False,
        "qual_revision": QUAL_REV,
        "qual_url": QUAL_URL,
    }
    selection = doc["selection"]
    if (
        any(spec[key] != value for key, value in expected.items())
        or selection["snapshot"] != snapshot
        or selection["partial"] is not False
    ):
        raise ValueError("wrong trace protocol or snapshot")
    pin = digest(spec)
    models = doc["models"]
    targets = {f"V2-{s:06d}": entry for s, entry in scheduled.items()}
    if set(models) != set(targets) | {"V1-010000", "Qual-V2"}:
        raise ValueError("expected all validation candidates, V1 and Qual V2")
    scores = {}
    for name, model in models.items():
        identity = model["identity"]
        checkpoint = identity["checkpoint"]
        if (
            not re.fullmatch("[a-f0-9]{64}", checkpoint)
            or identity["label"] != name
            or identity["protocol"] != pin
        ):
            raise ValueError("invalid model identity")
        if name in targets:
            entry = targets[name]
            if (
                entry["sha256"] != checkpoint
                or model["step"] != entry["step"]
                or model["prior_window_score"] != entry["score"]
            ):
                raise ValueError("trace candidate differs from training history")
        elif name == "Qual-V2":
            if checkpoint != QUAL_SHA or model["step"] is not None:
                raise ValueError("incorrect Qual V2 identity")
        elif model["step"] != 10000:
            raise ValueError("incorrect V1 identity")
        cubes = model["cubes"]
        for row, cube in zip(rows, cubes, strict=True):
            _check(row, cube)
        pooled = summarize([c["metrics"] for c in cubes])
        if pooled != model["summary"]:
            raise ValueError("trace summary disagrees with per-cube metrics")
        scores[name] = (pooled["balanced_continuity"], pooled["all"]["skeleton_recall"])
    order = sorted(scores, key=lambda name: (-scores[name][0], -scores[name][1], name))
    v2_order = [m for m in order if m in targets]
    if doc["order"] != order or doc["best_v2"] != v2_order[0]:
        raise ValueError("trace ranking differs from pooled support")
    return [
        {
            "step": targets[name]["step"],
            "balanced_continuity": scores[name][0],
            "skeleton_recall": scores[name][1],
        }
        for name in v2_order
    ]


def _previous(previous, cohort, scheduled, snapshot):
    # Restrict discovery to the report depth. Traversing every Drive receipt
    # or trace would repeatedly open hundreds of files.
    if previous.is_file():
        paths = [previous]
    else:
        paths = list(previous.glob("*/comparison-*/results.json"))
        paths.extend(previous.glob("comparison-*/results.json"))
        if (previous / "results.json").is_file():
            paths.append(previous / "results.json")
    for path in sorted(
        paths, key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True
    ):
        try:
            raw = path.read_bytes()
            ranking = _trace_order(json.loads(raw), cohort, scheduled, snapshot)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError):
            continue
        return ranking, str(path), hashlib.sha256(raw).hexdigest()
    return None


def select_context(
    cohort: Cohort, v2_root: Path, previous: Path, selection: str = "auto", top: int = 3
) -> tuple[list[Candidate], dict]:
    """Choose identical completed V2 steps for all contexts, independently of V1 files."""
    root = Path(v2_root)
    snapshot = json.loads((root / "last.json").read_text())
    if not snapshot or snapshot["step"] != v2.config()["steps"]:
        raise ValueError("V2 training is incomplete")
    policy, _, scheduled, ranked, latest = _lineage(cohort, root, snapshot)
    if type(top) is not int or not 1 <= top <= len(scheduled):
        raise ValueError("invalid number of V2 checkpoints")
    trace = None
    fallback = None
    if selection in ("auto", "traces"):
        trace = _previous(Path(previous), cohort, scheduled, snapshot)
        if trace is None:
            if selection == "traces":
                raise ValueError("No compatible completed 128³ comparison for this run")
            fallback = "No se encontró un informe completo de los 22 modelos a 128³ para esta corrida. Se usará la validación S1A por ventanas."
    path, pin = str(latest.path), latest.sha256
    if trace:
        source = "traces"
        ranking, path, pin = trace
    elif selection in ("auto", "windows"):
        source = "windows"
        ranking = [{"step": entry["step"], "score": entry["score"]} for entry in ranked]
    else:
        source = "manual"
        fields = [s.strip() for s in selection.split(",")]
        if not all(re.fullmatch("[0-9]+", s) for s in fields):
            raise ValueError(
                "expected auto, traces, windows or comma-separated validation steps"
            )
        steps = [int(s) for s in fields]
        if len(set(steps)) != len(steps) or not set(steps) <= set(scheduled):
            raise ValueError("expected distinct validated V2 steps")
        ranking = [{"step": s, "score": scheduled[s]["score"]} for s in steps]
        top = len(steps)
    chosen = [e["step"] for e in ranking[:top]]
    candidates = _verified_steps(root, policy, scheduled, chosen, {latest.step: latest})
    return candidates, {
        "source": source,
        "steps": chosen,
        "path": path,
        "sha256": pin,
        "snapshot": snapshot,
        "requested": selection,
        "fallback": fallback,
        "ranking": ranking,
    }
