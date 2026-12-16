"""Recovery and selection contracts independent of Colab, CUDA and real CT."""

import json

import pytest
import torch
from fiber9q import v2
from fiber9q.export import load
from fiber9q.model import TINY


class Fixture:
    fingerprint = "fixture"

    def windows(self, split, side):
        assert split == "validation"
        yield {
            **v2.collate([_sample(side, 0)]),
            "window": {
                "split": split,
                "cube": "fixture",
                "patch": side,
                "origin_zyx": [0, 0, 0],
                "kind": "anchor",
                "sha256": "1" * 64,
            },
        }


def _sample(s, i):
    ct = torch.randn(1, s, s, s, generator=torch.Generator().manual_seed(i))
    sem = torch.full((s, s, s), 255, dtype=torch.uint8)
    sem[1:6, 2, 3] = 1
    sem[2:6, 2, 4] = 2
    centre = sem != 255
    direct = torch.zeros(3, s, s, s)
    direct[2, centre] = 1.0
    return {
        "ct": ct,
        "semantic": sem,
        "instances": sem.int() * centre,
        "parent": sem.int() * centre,
        "direction": direct,
        "direction_valid": centre,
        "centre": centre,
        "offset": torch.zeros_like(direct),
        "offset_valid": centre,
        "pu_exclude": ~torch.ones_like(centre),
        "sample_kind": torch.tensor(i % 3),
    }


@pytest.fixture
def training(monkeypatch):
    calls = []

    def samples(cohort, count, side, *, seed, start):
        calls.append((count, start))
        return [_sample(side, seed + i) for i in range(start, start + count)]

    monkeypatch.setattr(v2, "train_dataset", samples)
    cfg = v2.config()
    cfg.update(
        model=TINY,
        side=8,
        valid_side=8,
        steps=4,
        workers=0,
        save_every=1,
        valid_every=2,
        log_every=1,
    )
    return cfg, calls


def read(root, key):
    entry = json.loads((root / f"{key}.json").read_text())
    return load(root / "checkpoints" / entry["file"], entry["sha256"])[1]


def test_resume_and_best(tmp_path, training):
    cfg, calls = training
    run = tmp_path / "split"
    v2.fit(Fixture(), cfg, run, "cpu", until=2)
    first = read(run, "last")
    assert first["step"] == 2 and first["next_patch"] == 4
    assert first["validation"]["macro"]["reviewed_fpr"] is None
    v2.fit(Fixture(), cfg, run, "cpu")
    v2.fit(Fixture(), cfg, tmp_path / "once", "cpu")
    assert calls == [(4, 0), (4, 4), (8, 0)]
    done = read(run, "last")
    for name, t in read(tmp_path / "once", "last")["model"].items():
        torch.testing.assert_close(done["model"][name], t, rtol=0, atol=0)
    assert read(run, "best")["validation"]["score"] == max(
        s["validation"]["score"] for s in (first, done)
    )
    assert done["next_patch"] == 8 and done["layers"] == {}
    v2.fit(Fixture(), cfg, run, "cpu")
    assert len(calls) == 3


def test_reject_foreign_and_recover_interrupted(tmp_path, training):
    cfg, calls = training
    v2.fit(Fixture(), cfg, tmp_path, "cpu", until=2)
    with pytest.raises(ValueError, match="protocol"):
        v2.fit(Fixture(), {**cfg, "side": 16}, tmp_path, "cpu")
    entry = json.loads((tmp_path / "last.json").read_text())
    (tmp_path / "checkpoints" / entry["file"]).write_bytes(b"truncated")
    v2.fit(Fixture(), cfg, tmp_path, "cpu", until=3)
    assert calls[-1] == (4, 2)
    assert read(tmp_path, "best")["step"] == 2
    assert read(tmp_path, "last")["step"] == 3
    for p in (tmp_path / "checkpoints").glob("*.pt"):
        p.write_bytes(b"truncated")
    with pytest.raises(RuntimeError, match="checkpoint"):
        v2.fit(Fixture(), cfg, tmp_path, "cpu")


def test_recover_earlier_selection(tmp_path, training, monkeypatch):
    cfg, _ = training
    scores = iter((0.9, 0.7))

    def rank(*args):
        return {"score": next(scores), "macro": {}}

    monkeypatch.setattr(v2, "evaluate", rank)
    v2.fit(Fixture(), cfg, tmp_path, "cpu")
    assert read(tmp_path, "best")["step"] == 2
    entry = json.loads((tmp_path / "best.json").read_text())
    (tmp_path / "checkpoints" / entry["file"]).write_bytes(b"incomplete")
    v2.fit(Fixture(), cfg, tmp_path, "cpu")
    assert read(tmp_path, "best")["step"] == 4


def test_no_stale_selection_or_unlabeled_override(tmp_path, training):
    cfg, _ = training
    with pytest.raises(ValueError, match="positive-unlabeled"):
        v2.fit(
            Fixture(), {**cfg, "loss": {**cfg["loss"], "pu_weight": 0}}, tmp_path, "cpu"
        )
    v2.fit(Fixture(), cfg, tmp_path, "cpu", until=2)
    entry = json.loads((tmp_path / "best.json").read_text())
    (tmp_path / "checkpoints" / entry["file"]).write_bytes(b"truncated")
    v2.fit(Fixture(), cfg, tmp_path, "cpu", until=1)
    assert json.loads((tmp_path / "best.json").read_text()) is None


def test_finish_keeps_exports_when_reference_is_missing(
    tmp_path, training, monkeypatch
):
    from fiber9q import v2_colab

    cfg, _ = training
    cohort = Fixture()
    last, best = v2.fit(cohort, cfg, tmp_path, "cpu")
    monkeypatch.setattr(v2_colab, "_parity", lambda *args: {"passed": True})
    rows = list(cohort.windows("validation", 8))
    result = v2_colab.finish(
        cohort,
        tmp_path,
        rows,
        last,
        best,
        None,
        "cpu",
        (tmp_path / "missing.pt", "0" * 64),
    )
    assert "reference_error" in result and "v1" not in result
    path = tmp_path / result["exports"]["8"]["path"]
    assert json.loads(path.read_text())["checkpoint_sha256"] == best["sha256"]
    assert (
        v2_colab.finish(cohort, tmp_path, rows, last, best, None, "cpu")["exports"]
        == result["exports"]
    )
    (path.parent / "weights.bin").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="exported weights"):
        v2_colab.finish(cohort, tmp_path, rows, last, best, None, "cpu")
