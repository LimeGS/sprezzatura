"""Select a common checkpoint set with or without a finished 128³ trace study."""

import json
import os
from types import SimpleNamespace

import pytest
from fiber9q import v2
from fiber9q.export import sha, write_json
from fiber9q.model import TINY, Fiber9Q
from fiber9q.tracing import run
from fiber9q.tracing.context_selection import TRACE_REV, select_context
from fiber9q.tracing.trace_inputs import QUAL_SHA


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    root = tmp_path / "run"
    (root / "checkpoints").mkdir(parents=True)
    rows = [
        {
            "id": str(i),
            "shape": [225] * 3,
            "counts": {"vertical": 1, "horizontal": 1, "instances": 2},
        }
        for i in range(8)
    ]
    cohort = SimpleNamespace(
        fingerprint="fixture", splits={"validation": rows}, windows=lambda *_: []
    )
    cfg = dict(v2.config(), model=TINY)
    monkeypatch.setattr(v2, "config", lambda: cfg)
    policy = v2.protocol(cohort, cfg, [])
    write_json(root / "protocol.json", policy)
    best = None
    earlier = []
    weights = Fiber9Q(TINY).state_dict()
    for step in range(500, 10001, 500):
        score = {2500: 0.76, 3500: 0.79, 5000: 0.76}.get(step, 0.6)
        last, best = v2._snapshot(
            root,
            {
                "training": cfg,
                "model": weights,
                "config": TINY,
                "protocol": policy,
                "next_patch": step * 2,
                "step": step,
                "cohort": cohort.fingerprint,
                "layers": {},
                "mix": 0.0,
                "teacher": None,
                "validation": {"score": score},
                "earlier_validations": earlier,
                "previous_best": best,
            },
        )
        earlier.append(last)
    return cohort, root, tmp_path / "prior", earlier


def _family(a, b):
    return {
        "truth_runs": 1,
        "truth_length_um": 100,
        "predicted_length_um": 100,
        "predicted_paths": 1,
        "matched_length_um": b,
        "longest_length_um": a,
        "predicted_near_truth_um": b,
        "fragments": 1,
        "recovered_runs": 1,
        "fragmented_runs": 0,
        "seam_crossings": 1,
        "seam_survived": 1,
        "merge_eligible_paths": 0,
        "merge_evidence_paths": 0,
        "axial_deg": 0,
        "distance_um": 1,
        "reverse_distance_um": 1,
        "capped_distance_um": 1,
    }


def _results(campaign, folder):
    c, _, prior, records = campaign
    spec = dict(run.protocol(c, "cpu"), revision=TRACE_REV)
    models = {}
    for r in records + [
        {"step": 10000, "sha256": "a" * 64},
        {"step": None, "sha256": QUAL_SHA},
    ]:
        step = r["step"]
        label = (
            f"V2-{step:06d}"
            if "score" in r
            else ("Qual-V2" if step is None else "V1-010000")
        )
        a, b = {8000: (80, 95), 4500: (80, 87), 7000: (78, 88), 3000: (78, 88)}.get(
            step, (70, 80)
        )
        m = {
            "pitch_um": 9,
            "tolerance_voxels": 2,
            "quadrature_max_voxels": 0.5,
            "distance_cap_um": 36,
            "all": _family(a, b) | {"truth_runs": 2},
            "v": _family(a, b),
            "h": _family(a, b),
            "excluded_ambiguous_runs": 0,
        }
        cubes = [
            {"id": row["id"], "metrics": m, "windows": 27}
            for row in c.splits["validation"]
        ]
        models[label] = {
            "identity": {
                "label": label,
                "checkpoint": r["sha256"],
                "protocol": run.digest(spec),
            },
            "step": step,
            "prior_window_score": r.get("score"),
            "cubes": cubes,
            "summary": run.summarize([cube["metrics"] for cube in cubes]),
        }
    return (
        run.publish_table(
            prior / folder,
            spec,
            models,
            {"strategy": "validated", "snapshot": records[-1], "partial": False},
        )
        / "results.json"
    )


def test_works_without_v1_or_prior_and_checks_files(campaign):
    c, root, prior, records = campaign
    chosen, info = select_context(c, root, prior)
    assert info["source"] == "windows" and info["steps"] == [3500, 2500, 5000]
    assert [a.step for a in chosen] == info["steps"]
    for selection in ["1500,1500", "10", "0", "", "15000", "1500.0", "250"]:
        with pytest.raises(ValueError):
            select_context(c, root, prior, selection)
    with pytest.raises(ValueError):
        select_context(c, root, prior, "traces")
    with pytest.raises(ValueError):
        select_context(c, root, prior, top=0)
    candidates, meta = select_context(c, root, prior, " 5000, 1500 ")
    assert [a.step for a in candidates] == [5000, 1500]
    assert meta["source"] == "manual"
    chosen[0].path.write_bytes(b"unexpected bytes")
    with pytest.raises(ValueError, match="SHA256"):
        select_context(c, root, prior)
    write_json(root / "last.json", records[-2])
    with pytest.raises(ValueError, match="incomplete"):
        select_context(c, root, prior)


def test_prior_ranking_and_foreign_report(campaign):
    c, root, prior, _ = campaign
    good = _results(campaign, "previous")
    bad = _results(campaign, "other")
    doc = json.loads(bad.read_text())
    doc["models"]["V2-008000"]["identity"]["checkpoint"] = "e" * 64
    write_json(bad, doc)
    os.utime(good, (1, 1))
    selected, info = select_context(c, root, prior)
    assert info["source"] == "traces"
    assert info["sha256"] == sha(good)
    assert [s.step for s in selected] == [8000, 4500, 3000]
    assert select_context(c, root, good, "traces", top=1)[1]["steps"] == [8000]
    assert select_context(c, root, prior, "windows", top=2)[1]["steps"] == [3500, 2500]
    assert select_context(c, root, bad)[1]["source"] == "windows"
    good.write_text("{")
    assert select_context(c, root, prior)[1]["source"] == "windows"


def test_reject_mixed_or_partial_comparison(campaign):
    c, root, _, _ = campaign
    path = _results(campaign, "previous")
    doc = json.loads(path.read_text())
    for field, key, value in [
        ("protocol", "cohort", "foreign"),
        ("protocol", "window", 192),
        ("selection", "partial", True),
        ("selection", "snapshot", {}),
        ("models", "Qual-V2", None),
        ("models", "V1-010000", None),
    ]:
        write_json(path, doc | {field: doc[field] | {key: value}})
        with pytest.raises(ValueError):
            select_context(c, root, path, "traces")
    m = doc["models"]["V2-008000"]
    m["summary"]["balanced_continuity"] = 1
    write_json(path, doc)
    with pytest.raises(ValueError):
        select_context(c, root, path, "traces")
    m["cubes"].pop()
    write_json(path, doc)
    with pytest.raises(ValueError):
        select_context(c, root, path, "traces")


def test_reads_only_snapshot_and_selected_weights(campaign, monkeypatch):
    c, root, prior, _ = campaign
    _results(campaign, "previous")
    calls = []
    read = v2.restore

    def monitor(folder, entry, policy):
        calls.append(entry["step"])
        return read(folder, entry, policy)

    monkeypatch.setattr(v2, "restore", monitor)
    select_context(c, root, prior)
    assert calls == [10000, 8000, 4500, 3000]
    calls.clear()
    select_context(c, root, prior, "10000,4500")
    assert calls == [10000, 4500]
