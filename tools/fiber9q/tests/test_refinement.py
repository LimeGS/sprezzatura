"""End-to-end schedule, result integrity and resumption with small worker fixtures."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fiber9q.tracing import (
    ablation_export,
    context_worker,
    refine_presence,
    run,
)
from fiber9q.tracing import refinement as rf
from test_refine_maps import _fixture
from test_trace_run import missing


def _cohort():
    counts = [(134, 148, 6)] * 7 + [(141, 150, 5)]
    rows = [
        {
            "id": f"cube{i}",
            "shape": [225 if i < 6 else 450] * 3,
            "scroll": "s1a",
            "voxel_size_um": 9,
            "split": "validation",
            "counts": {"vertical": v, "horizontal": h, "instances": v + h + u},
        }
        for i, (v, h, u) in enumerate(counts)
    ]
    return SimpleNamespace(fingerprint="test", splits={"validation": rows})


def test_schedule():
    c = _cohort()
    plan = rf.matrix()
    jobs = rf._protocol(c, "cpu", plan)["jobs"]
    assert sum(j["windows"] for j in jobs) == 688
    assert sum(j["windows"] * j["views"] for j in jobs) == 754
    assert {t.halo for t in plan if t.side == 264} == {8, 16, 24, 32}
    assert sum(t.side == 264 for t in plan) == 22
    assert {s - 2 * h for s, h in refine_presence.PASSES.values()} == {232}
    for values in (
        ("G", 264),
        ("A", 256, 16),
        ("R", 264, 8),
        ("B",),
        ("Z",),
        ("A", 320),
    ):
        with pytest.raises(ValueError):
            rf.Trial(*values)
    c.splits["validation"][0]["scroll"] = "s3"
    with pytest.raises(ValueError):
        rf._protocol(c, "cpu", plan)


def _dummy_stream(cmd, rows, consume):
    variant, side, halo = cmd[9], int(cmd[7]), int(cmd[10])
    assert cmd[8] == "refine" and (cmd[2] == "qual") == (variant == "G")
    for r, job in zip(rows, json.loads(Path(cmd[6]).read_text()), strict=True):
        n = r["counts"]
        v, h = n["vertical"], n["horizontal"]
        (Path(job["folder"]) / "fibres.bin").write_bytes(b"SPZFIBR1")
        count = math.prod(math.ceil(d / (side - 2 * halo)) for d in r["shape"])
        consume(
            r,
            {
                "id": r["id"],
                "windows": count,
                "side": side,
                "zyx": r["shape"],
                "halo": halo,
                "variant": variant,
                "threshold_milli": 250,
                "views": 4 if variant == "R" else 1,
                "shifted": int(variant in "CFJKLMNS"),
                "rotated": int(variant in "DFIO"),
                "centre_nodes": int(variant in "HFI"),
                "affinity_edges": int(variant in "EFIP"),
                "metrics": {
                    "pitch_um": 9,
                    "tolerance_voxels": 2,
                    "quadrature_max_voxels": 0.5,
                    "distance_cap_um": 36,
                    "excluded_ambiguous_runs": n["instances"] - v - h,
                    "v": missing(v),
                    "h": missing(h),
                    "all": missing(v + h) | {"fragmentation_rate": None},
                },
                "window_ms": [1] * count,
                "network_s": 0.1,
                "predict_ridge_s": 1,
                "link_s": 1,
                "save_score_s": 1,
                "warmup_s": 0,
                "pool_peak_bytes": None,
                "process_peak_bytes": None,
                "memory_samples": 0,
                "memory_source": "unavailable",
                "worker_session": "worker",
            },
        )


def test_resume_and_reports(tmp_path, monkeypatch):
    cohort = _cohort()
    v2 = run.Candidate("V2-006000", tmp_path, run.digest(6000), 6000, 0.7)
    monkeypatch.setattr(rf, "select_context", lambda *a: ([v2], {}))
    monkeypatch.setattr(rf, "qual_checkpoint", lambda *a: tmp_path / "qual")
    monkeypatch.setattr(run, "data", lambda *a: cohort)
    monkeypatch.setattr(
        run, "build", lambda path, *a: path.mkdir(parents=True, exist_ok=True) or "true"
    )
    monkeypatch.setattr(run, "prepare_cube", lambda c, r, p: p.mkdir(parents=True))
    monkeypatch.setattr(
        ablation_export, "export_ablation", lambda *a: ("weights", "pin")
    )
    monkeypatch.setattr(rf, "compare_presence", lambda *a, **kw: {"paired": True})
    calls = []

    def stream(cmd, rows, consume):
        calls.append((cmd[9], cmd[10], len(rows)))
        if len(calls) == 4:
            raise context_worker.CudaMemoryError("simulated")
        _dummy_stream(cmd, rows, consume)

    monkeypatch.setattr(context_worker, "profile_stream", stream)
    args = SimpleNamespace(
        v2=tmp_path,
        base=tmp_path,
        out=tmp_path / "out",
        device="cpu",
        qual=None,
        colab=False,
        plot=False,
    )
    folder = rf.compare(args)
    assert len(calls) == 24
    state = json.loads((folder / "state.json").read_text())
    assert list(state["failures"]) == ["I@264"] and len(state["completed"]) == 23
    doc = json.loads((folder / "results.json").read_text())
    for name, key, bad in [("A@264-h24", "halo", 16), ("R@264", "views", 1)]:
        receipt = folder / doc["models"][name]["folder"] / "cube2" / "receipt.json"
        data = json.loads(receipt.read_text())
        data.pop("sha256")
        data["result"][key] = bad
        receipt.write_text(json.dumps({**data, "sha256": run.digest(data)}))
    rf.compare(args)
    assert calls[24:] == [("I", "16", 8), ("A", "24", 1), ("R", "16", 1)]
    rf.compare(args)
    assert len(calls) == 27
    doc = json.loads((folder / "results.json").read_text())
    assert len(doc["leaderboard"]) == 24 and not doc["failures"]
    assert doc["models"]["A@264-h24"]["performance"]["windows"] == 102
    assert doc["models"]["A@264"]["performance"]["windows"] == 22


def test_presence_resume(tmp_path, monkeypatch):
    stage = tmp_path / "cubes" / "one"
    stage.mkdir(parents=True)
    row, _t, p = _fixture(stage, [(1, 1, 1, 4), (2, 3, 4, 2)])
    np.zeros(row["shape"], np.uint8).tofile(stage / "ct.u8")
    c = SimpleNamespace(splits={"validation": [row]})
    spec = {"validation": [row["id"]], "hardware": {"device": "cpu"}}
    v2 = run.Candidate("V2-006000", tmp_path, run.digest(6000), 6000, 0.7)
    qual = run.Candidate("Qual-V2", tmp_path, run.QUAL_SHA, 0, None)
    monkeypatch.setattr(
        refine_presence, "export_ablation", lambda *a: ("weights", "pin")
    )
    calls = []

    def stream(cmd, rows, consume):
        assert cmd[8] == "presence"
        side, halo = int(cmd[7]), int(cmd[9])
        calls.append((cmd[2], side, halo))
        p[0, 1, 1, 4] = 0.7
        p[1, 3, 4, 2] = 0.8
        p.tofile(stage / "presence.f32")
        consume(
            row,
            {"id": "one", "side": side, "halo": halo, "windows": 1, "values": p.size},
        )

    monkeypatch.setattr(run, "stream", stream)
    monkeypatch.setattr(
        refine_presence, "_groups", lambda folder, rows: [rows] if rows else []
    )

    def measure():
        return refine_presence.compare_presence(
            "worker", spec, c, tmp_path, tmp_path, v2, qual, traces={}, plot=False
        )

    result = measure()
    assert calls == [("fiber9q", 264, 16), ("fiber9q", 256, 12), ("qual", 256, 12)]
    assert result["maps_264_vs_256"][0]["v2_family_recall"] == 1
    assert result == measure() and len(calls) == 3
    assert not list(stage.glob("*.f32"))
    (tmp_path / "maps_by_cube" / "one" / "receipt.json").write_text("{}")
    assert result == measure() and len(calls) == 6
