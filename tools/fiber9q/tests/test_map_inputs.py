"""Verify native-only map exports from real B3 and V2 checkpoint bytes."""

import json

import pytest
from fiber9q import v2
from fiber9q.b3 import colab, select, train
from fiber9q.export import sha, write_json
from fiber9q.model import Fiber9Q
from fiber9q.tracing import map_inputs as maps
from fiber9q.tracing import trace_inputs
from test_refinement import _cohort


class Cohort:
    splits = _cohort().splits
    fingerprint = "fixture"

    def windows(self, role, side):
        assert role == "validation" and side == 64
        yield {"window": {"split": role, "patch": side}}


def _campaign(root, b3):
    # Only the source and final checkpoints should be opened for each run.
    cohort = Cohort()
    cfg = train.config() if b3 else v2.config()
    protocol = train.protocol if b3 else v2.protocol
    policy = protocol(cohort, cfg, cohort.windows("validation", 64))
    model = Fiber9Q(cfg["model"])
    (root / "checkpoints").mkdir(parents=True)
    write_json(root / "protocol.json", policy)
    history = []
    previous = None
    for step in range(500, 10001, 500):
        score = 0.9 if step == 3500 else 0.4
        if step not in (6000, 10000):
            entry = {
                "file": f"{step:06d}-123.pt",
                "sha256": maps.digest(step),
                "step": step,
                "score": score,
            }
        else:
            state = {
                "training": cfg,
                "protocol": policy,
                "cohort": cohort.fingerprint,
                "model": model.state_dict(),
                "config": cfg["model"],
                "step": step,
                "next_patch": step * 2,
                "mix": 0.0,
                "teacher": None,
                "layers": {},
                "earlier_validations": list(history),
                "previous_best": previous,
                "validation": {"score": score},
            }
            entry, _ = v2._snapshot(root, state)
        history.append(entry)
        previous = v2._best(entry, previous)
    if not b3:
        return
    chosen = history[11]
    scores = colab.candidates(state, history[-1])
    _, pin = select.export_264(root / "baseline", model, chosen["sha256"])
    ranked = [
        {
            **r,
            "support": 715646,
            "manifest_sha256": pin,
            "balanced_continuity": 0.5 if r == chosen else 0.2,
            "family_recall": 0.7,
            "family_recall_1vx": 0.75,
            "skeleton_recall": 0.52,
        }
        for r in scores
    ]
    selection = {
        "side": 264,
        "halo": 8,
        "best": chosen,
        "ranking": sorted(ranked, key=select._rank),
        "protocol": {
            "schema": "fiber9q-b3-selection-1",
            "cohort": cohort.fingerprint,
            "training": maps.digest(policy),
            "validation": [r["id"] for r in cohort.splits["validation"]],
            "trial": select._TRIAL.plan(cohort.splits["validation"]),
        },
    }
    export = colab.publish(root, model, chosen, pin)
    write_json(root / "selected.json", chosen)
    write_json(
        root / "results.json",
        {
            "cohort": cohort.fingerprint,
            "selection": selection,
            "best": chosen,
            "last": history[-1],
            "test_evaluated": False,
            "export_264": export,
        },
    )


def test_load_inputs(tmp_path, monkeypatch):
    b3, v, cache = tmp_path / "b3", tmp_path / "v2", tmp_path / "cache"
    _campaign(b3, True)
    _campaign(v, False)
    cache.mkdir()
    file = cache / "checkpoint_final.pth"
    file.write_bytes(b"test only")
    monkeypatch.setattr(trace_inputs, "QUAL_BYTES", file.stat().st_size)
    monkeypatch.setattr(trace_inputs, "QUAL_SHA", sha(file))
    before = {p: p.stat().st_mtime_ns for root in (b3, v) for p in root.rglob("*")}
    data = maps.inputs(Cohort(), b3, v, cache, tmp_path / "tmp")
    assert set(data) == {"qual", "b3", "v2"}
    assert data["qual"] == {
        "step": None,
        "kind": "qual",
        "path": file,
        "pin": sha(file),
        "checkpoint": sha(file),
    }
    for key, root in (("b3", b3), ("v2", v)):
        item = data[key]
        assert item["step"] == 6000
        assert json.loads((root / "best.json").read_text())["step"] == 3500
        assert item["checkpoint"] == sha(
            next((root / "checkpoints").glob("006000-*.pt"))
        )
        path = item["path"]
        assert sha(path) == item["pin"]
        doc = json.loads(path.read_text())
        assert doc["side"] == 256 and doc["checkpoint_sha256"] == item["checkpoint"]
        assert doc["weights_sha256"] == sha(path.with_name("weights.bin"))
        assert doc["config"]["depths"][0] == (2 if key == "b3" else 1)
    assert {
        p: p.stat().st_mtime_ns for root in (b3, v) for p in root.rglob("*")
    } == before
    with pytest.raises(ValueError, match="outside"):
        maps.inputs(Cohort(), b3, v, b3, tmp_path / "forbidden")


def test_refuse_partial_and_stale_selection(tmp_path):
    b3 = tmp_path / "b3"
    cohort = Cohort()
    with pytest.raises(FileNotFoundError, match="selected.json"):
        maps._winner(cohort, b3)
    _campaign(b3, True)
    results = b3 / "results.json"
    clean = results.read_text()
    for issue in ("winner", "rank", "missing", "weights", "history"):
        doc = json.loads(clean)
        ranking = doc["selection"]["ranking"]
        if issue == "winner":
            doc["best"] = doc["last"]
        if issue == "rank":
            ranking[0]["balanced_continuity"] = 0.0
        if issue == "missing":
            ranking.pop()
        if issue == "history":
            ranking[2]["sha256"] = "b" * 64
        if issue == "weights":
            doc["export_264"]["weights_sha256"] = "f" * 64
        write_json(results, doc)
        with pytest.raises(ValueError, match="B3"):
            maps._b3(cohort, b3, tmp_path / issue)
    results.write_text(clean)
    next((b3 / "checkpoints").glob("006000-*.pt")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        maps._b3(cohort, b3, tmp_path / "out")
