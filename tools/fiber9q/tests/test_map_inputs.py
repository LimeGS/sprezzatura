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


def _campaign(root, b3, winner=10000, *, fork=False):
    # Only the source and final checkpoints should be opened for each run.
    cohort = Cohort()
    cfg = train.config() if b3 else v2.config()
    protocol = train.protocol if b3 else v2.protocol
    policy = protocol(cohort, cfg, cohort.windows("validation", 64))
    pins = {}
    (root / "checkpoints").mkdir(parents=True)
    write_json(root / "protocol.json", policy)
    history = []
    previous = None
    for step in range(500, 10001, 500):
        score = 0.9 if step == 3500 else 0.4
        if step not in (6000, 10000, winner):
            entry = {
                "file": f"{step:06d}-123.pt",
                "sha256": maps.digest(step),
                "step": step,
                "score": score,
            }
        else:
            model = Fiber9Q(cfg["model"])
            earlier = list(history)
            if fork and step == 6000:
                earlier[0] = {**earlier[0], "sha256": "f" * 64}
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
                "earlier_validations": earlier,
                "previous_best": previous,
                "validation": {"score": score},
            }
            entry, _ = v2._snapshot(root, state)
            if b3:
                _, pins[step] = select.export_264(
                    root / f"baseline-{step}", model, entry["sha256"]
                )
                if step == winner:
                    chosen = entry
                    export = colab.publish(root, model, chosen, pins[step])
        history.append(entry)
        previous = v2._best(entry, previous)
    if not b3:
        return
    scores = colab.candidates(state, history[-1])
    ranked = [
        {
            **r,
            "support": 715646,
            "manifest_sha256": pins.get(r["step"], maps.digest(r)),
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


@pytest.mark.parametrize("winner", [6000, 10000, 3500])
def test_load_inputs(tmp_path, monkeypatch, winner):
    b3, v, cache = tmp_path / "b3", tmp_path / "v2", tmp_path / "cache"
    _campaign(b3, True, winner)
    _campaign(v, False)
    cache.mkdir()
    file = cache / "checkpoint_final.pth"
    file.write_bytes(b"test only")
    monkeypatch.setattr(trace_inputs, "QUAL_BYTES", file.stat().st_size)
    monkeypatch.setattr(trace_inputs, "QUAL_SHA", sha(file))
    before = {p: p.stat().st_mtime_ns for root in (b3, v) for p in root.rglob("*")}
    data = maps.inputs(Cohort(), b3, v, cache, tmp_path / "tmp")
    assert tuple(data) == ("b3_6000", "b3_10000", "v2", "qual")
    assert len({r["pin"] for r in data.values()}) == 4
    assert len({r["path"] for r in data.values()}) == 4
    assert json.loads((b3 / "selected.json").read_text())["step"] == winner
    assert data["qual"] == {
        "step": None,
        "kind": "qual",
        "path": file,
        "pin": sha(file),
        "checkpoint": sha(file),
    }
    for key, root, step in (
        ("b3_6000", b3, 6000),
        ("b3_10000", b3, 10000),
        ("v2", v, 6000),
    ):
        item = data[key]
        assert item["step"] == step
        assert json.loads((root / "best.json").read_text())["step"] == 3500
        assert item["checkpoint"] == sha(
            next((root / "checkpoints").glob(f"{step:06d}-*.pt"))
        )
        path = item["path"]
        assert sha(path) == item["pin"]
        doc = json.loads(path.read_text())
        assert doc["side"] == 256 and doc["checkpoint_sha256"] == item["checkpoint"]
        assert doc["weights_sha256"] == sha(path.with_name("weights.bin"))
        assert doc["config"]["depths"][0] == (2 if root == b3 else 1)
        if root == b3:
            baseline = json.loads(
                (b3 / f"baseline-{step}" / "manifest-264.json").read_text()
            )
            assert doc == {**baseline, "side": 256}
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
    for issue in ("winner", "rank", "missing", "weights", "history", "unselected_pin"):
        doc = json.loads(clean)
        ranking = doc["selection"]["ranking"]
        if issue == "winner":
            doc["best"] = {**doc["last"], "step": 6000}
        if issue == "rank":
            ranking[0]["balanced_continuity"] = 0.0
        if issue == "missing":
            ranking.pop()
        if issue == "history":
            ranking[2]["sha256"] = "b" * 64
        if issue == "unselected_pin":
            alternate = next(r for r in ranking if r["step"] == 6000)
            alternate["manifest_sha256"] = ranking[0]["manifest_sha256"]
        if issue == "weights":
            doc["export_264"]["weights_sha256"] = "f" * 64
        write_json(results, doc)
        with pytest.raises(ValueError, match="B3"):
            maps._b3(cohort, b3, tmp_path / issue)
    results.write_text(clean)
    next((b3 / "checkpoints").glob("006000-*.pt")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        maps._b3(cohort, b3, tmp_path / "out")


def test_reject_unselected_fork(tmp_path):
    b3 = tmp_path / "b3"
    _campaign(b3, True, fork=True)
    with pytest.raises(ValueError, match="lineage"):
        maps._b3(Cohort(), b3, tmp_path / "out")
