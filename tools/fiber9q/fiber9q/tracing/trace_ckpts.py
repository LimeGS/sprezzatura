"""Read an independent V1 pin and a pinned V2 validation lineage on CPU."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from fiber9q import v2
from fiber9q.data import Cohort
from fiber9q.export import bundle, load

# v2.protocol hashes the Python files directly under fiber9 and fiber9q at
# training revision 496abdefaafedc0906ca8e757e7720ca62de1540.
V2_CODE = "f83280cc051ae7c25a7550f2df96a91419e2736fdb584e74216fbdb8643bd40a"


@dataclass(frozen=True)
class Candidate:
    label: str
    path: Path
    sha256: str
    step: int
    score: float | None


def _v1_config():
    return json.loads((Path(__file__).parents[2] / "configs/study.json").read_text())


def _reference(candidate, cohort):
    model, state = load(candidate.path, candidate.sha256, "cpu")
    cfg = _v1_config()
    if (
        # The independent SHA pins the V1 bytes. Worker counts and logging
        # intervals may differ between the notebook and the study defaults.
        any(
            state["training"][k] != cfg[k]
            for k in ("model", "steps", "side", "accumulate")
        )
        or state["cohort"] != cohort.fingerprint
        or state["config"] != cfg["model"]
        or state["step"] != candidate.step
        or candidate.step != cfg["steps"]
        or state["layers"] != {}
        or state["teacher"] is not None
        or state["mix"] != 0
    ):
        raise ValueError("expected a completed BF16 V1 reference for this cohort")
    return model


def _policy(cohort, root, *, verify_windows=False):
    policy = json.loads((root / "protocol.json").read_text())
    cfg = v2.config()
    if (
        policy["training"] != cfg
        or policy["cohort"] != cohort.fingerprint
        or policy["code"] != V2_CODE
    ):
        raise ValueError("wrong V2 training protocol or cohort")
    if verify_windows and policy != v2.protocol(
        cohort, cfg, cohort.windows("validation", cfg["valid_side"])
    ):
        raise ValueError("V2 protocol does not match the fixed validation views")
    return policy


def _candidate(root, entry):
    step, score = entry["step"], entry["score"]
    if (
        type(step) is not int
        or step < 1
        or not re.fullmatch(f"{step:06d}-[0-9]+[.]pt", entry["file"])
        or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
        or (score is not None and (not math.isfinite(score) or not 0 <= score <= 1))
    ):
        raise ValueError("invalid V2 checkpoint entry")
    path = root / "checkpoints" / entry["file"]
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("V2 checkpoint must be inside the run")
    return Candidate(f"V2-{step:06d}", path, entry["sha256"], step, score)


def _restore(root, policy, entry):
    candidate = _candidate(root, entry)
    model, state = v2.restore(root, entry, policy)
    if state["layers"] != {} or state["mix"] != 0:
        raise ValueError("expected a BF16 V2 checkpoint")
    return candidate, model, state


def _walk(root, policy, latest, scheduled):
    """Follow hash links only for requests that include unscored updates.

    There can be several files for one step after recovery. Selecting a
    lexicographic winner could compare weights from unrelated branches.
    """
    index = {}
    for receipt in (root / "checkpoints").glob("*.sha256"):
        words = receipt.read_text(errors="replace").split()
        if len(words) == 2 and words[1] == receipt.with_suffix(".pt").name:
            index[words[0]] = words[1]
    result = {}
    cfg = policy["training"]
    upper = latest["step"]
    pin = latest["parent"]
    while pin is not None:
        if pin not in index:
            raise ValueError("missing checkpoint in V2 parent chain")
        name = index[pin]
        step = int(name.split("-")[0])
        if not 0 < step < upper:
            raise ValueError("unordered V2 checkpoint parents")
        entry = scheduled.get(
            step, {"step": step, "file": name, "sha256": pin, "score": None}
        )
        if entry["sha256"] != pin:
            raise ValueError("V2 validation record outside the parent chain")
        result[step], _, state = _restore(root, policy, entry)
        if state["earlier_validations"] != [
            ref for s, ref in scheduled.items() if s < step
        ]:
            raise ValueError("inconsistent V2 validation history")
        upper, pin = step, state["parent"]
    if not set(range(cfg["save_every"], latest["step"], cfg["save_every"])).issubset(
        result
    ):
        raise ValueError("incomplete V2 checkpoint chain")
    return result


def _lineage(cohort, root, last):
    """Read one pinned snapshot and verify every scheduled S1A entry."""
    final = last["step"]
    cfg = v2.config()
    policy = _policy(cohort, root, verify_windows=True)
    last_candidate, _, state = _restore(root, policy, last)
    records = list(state["earlier_validations"])
    steps = list(range(cfg["valid_every"], final, cfg["valid_every"]))
    if final % cfg["valid_every"] == 0 or final == cfg["steps"]:
        steps.append(final)
        records.append(last)
    elif last["score"] is not None:
        raise ValueError("unexpected V2 score on an unscheduled step")
    if [e["step"] for e in records] != steps or any(
        e["score"] is None for e in records
    ):
        raise ValueError("incomplete V2 validation history")
    for e in records:
        _candidate(root, e)
    ranked = sorted(records, key=lambda r: -r["score"])
    # During training best.json may already describe a later snapshot.
    if (
        final == cfg["steps"]
        and json.loads((root / "best.json").read_text()) != ranked[0]
    ):
        raise ValueError("best pointer conflicts with V2 validation history")
    scheduled = dict(zip(steps, records, strict=True))
    return policy, state, scheduled, ranked, last_candidate


def _verified_steps(root, policy, scheduled, chosen, verified):
    """Read only selected files. Each must carry the matching history prefix."""
    steps = list(scheduled)
    records = list(scheduled.values())
    for step in chosen:
        if step not in verified:
            entry = scheduled[step]
            candidate, _, snapshot = _restore(root, policy, entry)
            if snapshot["earlier_validations"] != records[: steps.index(step)]:
                raise ValueError("inconsistent V2 validation history")
            verified[step] = candidate
    return [verified[step] for step in chosen]


def select(
    cohort: Cohort,
    v1: Path,
    v1_sha: str,
    v2_root: Path,
    selection: str = "top3",
    *,
    allow_partial=False,
    snapshot=None,
) -> list[Candidate]:
    """Freeze one saved state including earlier validations. Never change training files."""
    root = Path(v2_root)
    cfg = v2.config()
    last = (
        json.loads((root / "last.json").read_text()) if snapshot is None else snapshot
    )
    if (
        not last
        or not 0 < last["step"] <= cfg["steps"]
        or (not allow_partial and last["step"] != cfg["steps"])
    ):
        raise ValueError("V2 training is incomplete")
    final = last["step"]
    if selection not in ("top3", "best", "validated", "all"):
        selection = ",".join(s.strip() for s in selection.split(","))
    v1_step = _v1_config()["steps"]
    ref = Candidate(f"V1-{v1_step:06d}", Path(v1), v1_sha, v1_step, None)
    _reference(ref, cohort)
    policy, state, scheduled, ranked, last_candidate = _lineage(cohort, root, last)
    steps = list(scheduled)
    if not ranked and selection in ("best", "validated"):
        raise ValueError("V2 has not reached its first scheduled validation")
    verified = {final: last_candidate}
    if selection == "top3":
        chosen = list(dict.fromkeys([e["step"] for e in ranked[:3]] + [final]))
    elif selection == "best":
        chosen = [ranked[0]["step"]]
    elif selection == "validated":
        chosen = steps
    else:
        if selection == "all":
            chosen = []
        elif re.fullmatch(r"[0-9]+(?:,[0-9]+)*", selection):
            chosen = list(map(int, selection.split(",")))
            if len(set(chosen)) != len(chosen) or not all(
                0 < n <= final for n in chosen
            ):
                raise ValueError("invalid V2 checkpoint steps")
        else:
            raise ValueError(
                "expected top3, best, validated, all or comma-separated V2 steps"
            )
        if not chosen or not set(chosen).issubset(set(scheduled) | {final}):
            verified.update(_walk(root, policy, state, scheduled))
            if not chosen:
                chosen = sorted(verified)
            if not set(chosen).issubset(verified):
                raise ValueError("requested step was not saved in the active lineage")
    return [ref, *_verified_steps(root, policy, scheduled, chosen, verified)]


def export_candidate(
    candidate: Candidate, cohort: Cohort, folder: Path, side: int = 128
) -> tuple[Path, str]:
    """Recheck the same byte stream immediately before BF16 export."""
    if candidate.label == f"V1-{candidate.step:06d}":
        model = _reference(candidate, cohort)
    else:
        root = candidate.path.parent.parent
        entry = {
            "step": candidate.step,
            "file": candidate.path.name,
            "score": candidate.score,
            "sha256": candidate.sha256,
        }
        verified, model, _ = _restore(root, _policy(cohort, root), entry)
        if candidate != verified:
            raise ValueError("unexpected V2 checkpoint identity")
    return bundle(folder, model.eval(), candidate.sha256, {}, side)
