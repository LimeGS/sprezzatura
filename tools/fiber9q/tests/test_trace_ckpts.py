"""Validate trace candidate selection using real snapshot serialization."""

import json

import pytest
from fiber9q import v2
from fiber9q.export import save, sha, write_json
from fiber9q.model import TINY, Fiber9Q
from fiber9q.tracing import trace_ckpts as ck


class Fixture:
    fingerprint = "same"

    def windows(self, split, side):
        assert split == "validation" and side == 64
        yield {"window": {"split": split, "patch": side, "cube": "fixture"}}


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    c = Fixture()
    cfg = v2.config()
    cfg.update(model=TINY, steps=10, save_every=1, valid_every=2)
    monkeypatch.setattr(v2, "config", lambda: cfg)
    v1_cfg = ck._v1_config()
    v1_cfg.update(model=TINY, steps=10)
    monkeypatch.setattr(ck, "_v1_config", lambda: v1_cfg)
    common = {
        "model": Fiber9Q(TINY).state_dict(),
        "config": TINY,
        "cohort": c.fingerprint,
        "teacher": None,
        "layers": {},
        "mix": 0.0,
    }
    path = tmp_path / "v1.pt"
    pin = save(path, {**common, "training": v1_cfg, "step": 10})
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    policy = v2.protocol(c, cfg, c.windows("validation", 64))
    write_json(run / "protocol.json", policy)
    earlier = []
    best = None
    parent = None
    for step in range(1, 11):
        score = {2: 0.85, 4: 0.85, 6: 0.91, 8: 0.82, 10: 0.71}.get(step)
        state = {
            **common,
            "protocol": policy,
            "step": step,
            "next_patch": 2 * step,
            "training": cfg,
            "earlier_validations": earlier,
            "previous_best": best,
            "parent": parent,
            "validation": {"score": score} if score else None,
        }
        last, best = v2._snapshot(run, state)
        if score:
            earlier.append(last)
        parent = last["sha256"]
    return c, path, pin, run


def test_protocol_matches_v2():
    assert v2.protocol(Fixture(), {}, [])["code"] == ck.V2_CODE


def test_top_and_export(campaign, tmp_path):
    c, _, _, root = campaign
    candidates = ck.select(*campaign)
    assert [r.step for r in candidates] == [10, 6, 2, 4, 10]
    assert [r.score for r in candidates] == [None, 0.91, 0.85, 0.85, 0.71]
    for a in candidates:
        path, digest = ck.export_candidate(a, c, tmp_path / a.label, 128)
        assert sha(path) == digest
        meta = json.loads(path.read_text())
        assert meta["checkpoint_sha256"] == a.sha256 and meta["side"] == 128
    candidates[1].path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        ck.export_candidate(candidates[1], c, tmp_path / "bad", 128)
    assert (root / "last.json").is_file()


def test_history_follows_the_recorded_digests(campaign):
    *_, root = campaign
    d = root / "checkpoints"
    stale = d / "000005-99999.pt"
    stale.write_bytes(b"unrelated")
    stale.with_suffix(".sha256").write_text(sha(stale) + "  " + stale.name)
    assert [r.step for r in ck.select(*campaign, "validated")[1:]] == [2, 4, 6, 8, 10]
    assert [r.step for r in ck.select(*campaign, "best")[1:]] == [6]
    assert [r.step for r in ck.select(*campaign, "all")[1:]] == list(range(1, 11))
    assert [r.step for r in ck.select(*campaign, "5,6")[1:]] == [5, 6]
    for spec in ("6,6", "0", "11", "missing", "1.0", ""):
        with pytest.raises(ValueError):
            ck.select(*campaign, spec)


def test_refuse_incomplete_and_wrong_reference(campaign):
    c, v1, _, root = campaign
    with pytest.raises(ValueError, match="SHA256"):
        ck.select(c, v1, "0" * 64, root)
    last = json.loads((root / "last.json").read_text())
    last["step"] = 8
    write_json(root / "last.json", last)
    with pytest.raises(ValueError, match="complete"):
        ck.select(*campaign)


def test_protocol_change_or_bad_pointer(campaign):
    *_, root = campaign
    p = root / "protocol.json"
    data = json.loads(p.read_text())
    data["cohort"] = "other"
    write_json(p, data)
    with pytest.raises(ValueError, match="protocol"):
        ck.select(*campaign)
    data["cohort"] = "same"
    write_json(p, data)
    p = root / "last.json"
    data = json.loads(p.read_text())
    data["file"] = "../" + data["file"]
    write_json(p, data)
    with pytest.raises(ValueError, match="checkpoint"):
        ck.select(*campaign)


def test_conflicting_best_and_orphan_records(campaign):
    *_, root = campaign
    pointer = root / "best.json"
    original = pointer.read_text()
    pointer.write_text((root / "last.json").read_text())
    with pytest.raises(ValueError, match="best pointer"):
        ck.select(*campaign)
    pointer.write_text(original)
    receipt = next((root / "checkpoints").glob("000005-*.sha256"))
    receipt.write_text("bad receipt")
    with pytest.raises(ValueError, match="parent chain"):
        ck.select(*campaign, "all")
    # The independent scored lineage can still be read.
    assert [c.step for c in ck.select(*campaign, "4, 6")] == [10, 4, 6]


def test_unrelated_volume_rejected_before_export(campaign, tmp_path):
    a = ck.select(*campaign)
    changed = Fixture()
    changed.fingerprint = "different"
    for candidate in a[:2]:
        with pytest.raises(ValueError, match="cohort"):
            ck.export_candidate(candidate, changed, tmp_path / "bad")
        assert not (tmp_path / "bad").exists()


def test_partial_snapshot_is_pinned_even_if_run_advances(campaign):
    *_, root = campaign
    pointer = (root / "last.json").read_bytes()

    def at(n):
        path = next((root / "checkpoints").glob(f"{n:06d}-*.pt"))
        pin = sha(path)
        _, state = ck.load(path, pin, "cpu")
        return v2._entry(path.name, pin, state)

    # The actual mutable best and last now point to later steps.
    for n in (1, 4, 5, 9):
        options = {"allow_partial": True, "snapshot": at(n)}
        assert [c.step for c in ck.select(*campaign, "all", **options)[1:]] == list(
            range(1, n + 1)
        )
        assert ck.select(*campaign, **options)[-1].step == n
        with pytest.raises(ValueError):
            ck.select(*campaign, str(n + 1), **options)
    assert [
        c.step
        for c in ck.select(*campaign, "validated", allow_partial=True, snapshot=at(5))[
            1:
        ]
    ] == [2, 4]
    assert [
        c.step
        for c in ck.select(*campaign, "best", allow_partial=True, snapshot=at(5))[1:]
    ] == [2]
    assert (root / "last.json").read_bytes() == pointer
