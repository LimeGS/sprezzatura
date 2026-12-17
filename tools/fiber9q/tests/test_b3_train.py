"""Training, restart, native selection and handoff checks without user data."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fiber9q import v2
from fiber9q.b3 import colab, select, train
from fiber9q.model import TINY
from fiber9q.tracing.trace_ckpts import V2_CODE
from test_b3_select import _snapshots
from test_v2_train import Fixture, _sample, read


def test_density_and_ties():
    sem = np.array([1, 2, 1, 2, 255] * 4, dtype=np.uint8)
    p = np.array([[0.6] * 20, [0.1] * 20])
    assert train._counts(p, sem) == {
        "v": 8,
        "h": 8,
        "v_hit": 1,
        "h_hit": 0,
        "share": 1.0,
    }
    p[:, 0] = [0.4, 0.4]
    p[:, 1] = [0.2, 0.7]
    assert train._counts(p, sem) == {
        "v": 8,
        "h": 8,
        "v_hit": 0,
        "h_hit": 1,
        "share": 1.0,
    }
    p[0, 1] = np.nan
    with pytest.raises(FloatingPointError):
        train._counts(p, sem)


def test_native_candidates():
    cfg = train.config()
    history = [{"step": i, "score": float(i == 3500)} for i in range(500, 10001, 500)]
    state = {"step": 10000, "training": cfg, "earlier_validations": history[:-1]}

    def steps():
        return [e["step"] for e in colab.candidates(state, history[-1])]

    usual = list(range(1000, 10001, 1000))
    assert steps() == sorted(usual + [3500])
    history[5]["score"] = 1.0
    assert steps() == usual
    state["earlier_validations"].pop()
    with pytest.raises(ValueError):
        steps()


def test_no_v2_protocol_drift():
    assert v2.protocol(Fixture(), v2.config(), [])["code"] == V2_CODE
    assert v2.config()["model"]["depths"] == [1, 2, 3, 3]
    assert train.config()["model"]["depths"] == [2, 2, 3, 3]


def test_resume_real_objective_and_reject_foreign(tmp_path, monkeypatch):
    calls = []

    def dataset(cohort, count, side, *, seed, start):
        calls.append((count, start))
        return [_sample(side, seed + i) for i in range(start, start + count)]

    monkeypatch.setattr(train, "train_dataset", dataset)
    cfg = train.config()
    cfg.update(
        model=TINY,
        side=8,
        valid_side=8,
        steps=5,
        workers=0,
        log_every=1,
        valid_every=2,
        save_every=2,
    )
    cohort = Fixture()
    root = tmp_path / "split"
    last, best = train.fit(cohort, cfg, root, "cpu", until=3)
    assert last["step"] == 3 and best["step"] == 2
    with pytest.raises(ValueError, match="protocol"):
        train.fit(cohort, dict(cfg, lr=0.005), root, "cpu")
    last, best = train.fit(cohort, cfg, root, "cpu")
    train.fit(cohort, cfg, tmp_path / "full", "cpu")
    assert calls == [(6, 0), (4, 6), (10, 0)]
    done = read(root, "last")
    assert [e["step"] for e in done["earlier_validations"]] == [2, 4]
    assert done["next_patch"] == 10 and done["teacher"] is None
    assert done["training_intervals"][-1]["rank_pairs"] == 0
    assert done["layers"] == {} and done["optimizer"]["state"]
    for name, x in read(tmp_path / "full", "last")["model"].items():
        torch.testing.assert_close(done["model"][name], x, rtol=0, atol=0)
    (root / "checkpoints" / last["file"]).write_bytes(b"corrupt")
    new, _ = train.fit(cohort, cfg, root, "cpu")
    assert calls[-1] == (2, 8) and new["step"] == 5
    assert new["file"] != last["file"]


def test_selection_export_and_recovery(tmp_path, monkeypatch):
    cohort, entries = _snapshots(tmp_path)
    policy = json.loads((tmp_path / "protocol.json").read_text())
    monkeypatch.setattr(colab, "config", lambda: policy["training"])
    # Simulate completed training and selection with a different winner from best.json.
    winner = entries[-1]
    path = tmp_path / "checkpoints" / winner["file"]
    from fiber9q.export import load, save

    model, state = load(path, winner["sha256"])
    state["seconds"] = 30.0
    winner["file"] = "000002-100.pt"
    winner["sha256"] = save(path.with_name(winner["file"]), state)
    v2.atomic_json(tmp_path / "last.json", winner)
    _, pin = select.export_264(tmp_path / "tested", model, winner["sha256"])

    def choose(cohort, root, base, requested, *, device):
        assert requested == entries
        return {"best": winner, "ranking": [{**winner, "manifest_sha256": pin}]}

    monkeypatch.setattr(select, "select", choose)

    def finish():
        return colab.finish(cohort, tmp_path, tmp_path, "cpu")

    doc = finish()
    assert finish() == doc
    assert doc["best"] == json.loads((tmp_path / "selected.json").read_text()) == winner
    assert doc["test_evaluated"] is False and doc["export_264"]["sha256"] == pin
    manifest = tmp_path / Path(doc["export_264"]["path"])
    assert json.loads(manifest.read_text())["side"] == 264
    manifest.with_name("weights.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="readback"):
        finish()
