"""Use real B3 snapshots and verify native job metadata with small workers."""

import json
import math
from pathlib import Path

import pytest
from fiber9q import v2
from fiber9q.b3 import select as b3
from fiber9q.b3 import train
from fiber9q.export import sha, write_json
from fiber9q.model import Fiber9Q
from fiber9q.tracing import context_worker, run
from test_refine_maps import _fixture
from test_refinement import _cohort, _dummy_stream


def test_probability_budget_and_family(tmp_path):
    row, _, p = _fixture(tmp_path, [(1, 1, 1, 4), (2, 3, 4, 2), (255, 0, 0, 0)])
    p[0, 1, 1, 4] = 0.6
    p[0, 3, 4, 2] = 0.9
    p[1, 3, 4, 1] = 0.8
    p.tofile(tmp_path / "presence.f32")
    out = b3._top10(row, tmp_path)
    assert json.loads(json.dumps(out)) == out
    assert out["budget"] == 14 and out["support"] == out["near"] == 2
    assert out["exact"] == 1


def test_native_binding(tmp_path):
    digest = "c" * 64
    f, pin = b3.export_264(
        tmp_path / "bundle", Fiber9Q(train.config()["model"]), digest
    )
    meta = json.loads(f.read_text())
    assert pin == sha(f) and meta["checkpoint_sha256"] == digest
    source = json.loads((f.parent / "manifest.json").read_text())
    assert meta == {**source, "side": 264} and source["side"] == 192
    with pytest.raises(ValueError, match="architecture"):
        b3.export_264(tmp_path / "invalid", Fiber9Q(), digest)


def test_ranking_order():
    rows = [dict.fromkeys(b3._ORDER, 0.5) | {"step": i} for i in range(5)]
    rows[1]["skeleton_recall"] = 0.9
    rows[2]["family_recall_1vx"] = 0.51
    rows[3]["family_recall"] = 0.501
    rows[4]["balanced_continuity"] = 0.5001
    assert sorted(rows, key=b3._rank) == rows[::-1]


def _snapshots(root):
    cohort = _cohort()

    def windows(split, side):
        assert split == "validation" and side == 64
        yield {"window": {"split": split, "patch": side}}

    cohort.windows = windows
    cfg = {**train.config(), "steps": 2, "valid_every": 1}
    policy = train.protocol(cohort, cfg, windows("validation", 64))
    write_json(root / "protocol.json", policy)
    (root / "checkpoints").mkdir()
    model = Fiber9Q(cfg["model"])
    entries = []
    for step in [1, 2]:
        entry, _ = v2._snapshot(
            root,
            {
                "step": step,
                "training": cfg,
                "model": model.state_dict(),
                "config": model.config,
                "cohort": cohort.fingerprint,
                "protocol": policy,
                "validation": {"score": 1.0 / step},
                "earlier_validations": entries,
                "previous_best": entries[0] if entries else None,
                "next_patch": step * cfg["batch"],
                "layers": {},
                "mix": 0.0,
                "teacher": None,
            },
        )
        entries.append(entry)
    return cohort, entries


def test_selection_and_resume(tmp_path, monkeypatch):
    cohort, entries = _snapshots(tmp_path)
    calls = []

    def fake_worker(cmd, rows, consume):
        assert cmd[2] == "fiber9q" and sha(cmd[3]) == cmd[4]
        assert json.loads(cmd[3].read_text())["checkpoint_sha256"] == cmd[5]
        assert cmd[7] == "264" and cmd[-1] == "8"
        calls.append((cmd[8], len(rows)))
        if cmd[8] == "refine":
            return _dummy_stream(cmd, rows, consume)
        assert cmd[8] == "presence"
        for row, job in zip(rows, json.loads(cmd[6].read_text()), strict=True):
            (Path(job["folder"]) / "presence.f32").write_bytes(cmd[5].encode())
            consume(
                row,
                {
                    "id": row["id"],
                    "side": 264,
                    "halo": 8,
                    "windows": 1 if row["shape"][0] == 225 else 8,
                    "values": 2 * math.prod(row["shape"]),
                },
            )

    def fake_counts(row, folder):
        second = (folder / "presence.f32").read_text() == entries[1]["sha256"]
        support = 89455 + (row["shape"][0] == 450) * 3
        return {
            "id": row["id"],
            "support": support,
            "exact": 100 + int(second),
            "near": 150,
        }

    monkeypatch.setattr(
        run, "build", lambda p, *a: p.mkdir(parents=True, exist_ok=True) or "true"
    )
    monkeypatch.setattr(run, "prepare_cube", lambda c, r, p: p.mkdir(parents=True))
    monkeypatch.setattr(run, "stream", fake_worker)
    monkeypatch.setattr(context_worker, "profile_stream", fake_worker)
    monkeypatch.setattr(b3, "_top10", fake_counts)

    def score():
        return b3.select(cohort, tmp_path, tmp_path, entries, device="cpu")

    result = score()
    assert result["best"] == entries[1]
    assert result["ranking"][0]["family_recall"] == 808 / 715646
    assert calls == [("refine", 8), ("presence", 8)] * 2
    assert result == score() and len(calls) == 4
    folder = tmp_path / result["directory"] / result["ranking"][0]["folder"]
    identity = json.loads((folder / "summary.json").read_text())["identity"]
    best_model = v2.restore(
        tmp_path, entries[1], json.loads((tmp_path / "protocol.json").read_text())
    )[0]
    _, digest = b3.export_264(tmp_path / "verified", best_model, entries[1]["sha256"])
    assert (
        digest == result["ranking"][0]["manifest_sha256"] == identity["manifest_sha256"]
    )
    (folder / "top10.json").write_text("{}")
    (folder / "cube2" / "fibres.bin").write_bytes(b"corrupted")
    assert result == score() and calls[4:] == [("refine", 1), ("presence", 8)]
    with pytest.raises(ValueError, match="scheduled"):
        b3._history(cohort, tmp_path, [dict(entries[0], sha256="0" * 64)])
    (tmp_path / "checkpoints" / entries[0]["file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        score()
    cohort.splits["validation"][0]["scroll"] = "s3"
    with pytest.raises(ValueError, match="S1A"):
        score()
