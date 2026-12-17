"""Validate split isolation, trial counts and reproducible tracing variants."""

import csv
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fiber9q.tracing import ablation as ab
from fiber9q.tracing import ablation_export, context_worker, contexts, run, trace_inputs
from fiber9q.tracing.trace_build import ROOT
from test_trace_inputs import _fixture
from test_trace_run import missing


@pytest.mark.parametrize("name", ["trace_ablation", "trace_gather", "trace_rotations"])
def test_native_decoding(tmp_path, name):
    exe = tmp_path / name
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Iengine/include",
            "-Iengine/src/nn",
            f"tools/fiber9q/tests/{name}_test.cpp",
            "-o",
            exe,
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([exe], check=True)


def test_schedule():
    trials = ab.matrix(300)
    assert len({t.key for t in trials}) == len(trials) == 27
    assert [t.side for t in trials if t.variant == "G"] == [192, 256, 320]
    assert {t.side for t in trials if t.variant == "F"} == set(ablation_export.SIDES)
    assert all(t.milli == (300 if t.variant == "B" else 250) for t in trials)
    for bad in [
        ("G", 384),
        ("A", 264, 300),
        ("B", 264, 300, "calibration"),
        ("D", 192, 250, "test"),
        ("G", 192, 250, "calibration"),
    ]:
        with pytest.raises(ValueError):
            ab.Trial(*bad)
    rows = [{"shape": [d] * 3} for d in [225] * 6 + [450] * 2]
    assert contexts.window_count(rows, 256) == 102
    assert contexts.window_count(rows, 264) == 22
    assert sum(contexts.window_count(rows, t.side) for t in trials) == 1634


def test_exclusion(tmp_path):
    cohort, row = _fixture(tmp_path)
    with pytest.raises(ValueError):
        trace_inputs.prepare_calibration(cohort, row, tmp_path / "bad")
    row.update(split="calibration", scroll="s5")
    cohort.splits = {"calibration": [row]}
    with pytest.raises(ValueError):
        trace_inputs.prepare_cube(cohort, row, tmp_path / "bad")
    assert trace_inputs.prepare_calibration(cohort, row, tmp_path / "ok") == (4, 5, 6)


def test_select_in_s5_only():
    records = {
        n: {
            "role": "calibration",
            "side": 192,
            "variant": "B",
            "min_strength": n / 1000,
            "summary": {
                "balanced_continuity": 0.2,
                "all": {"skeleton_recall": 0.5, "predicted_paths": 33},
            },
        }
        for n in ab.THRESHOLDS
    }
    assert ab.select_threshold(records)[0] == 250
    records[150]["summary"]["all"]["skeleton_recall"] = 0.6
    assert ab.select_threshold(records)[0] == 150
    records[350]["summary"]["balanced_continuity"] = 0.25
    assert ab.select_threshold(records)[0] == 350
    records[350]["role"] = "validation"
    with pytest.raises(ValueError):
        ab.select_threshold(records)
    del records[350]
    with pytest.raises(ValueError):
        ab.select_threshold(records)


def test_device_exclusions():
    error = RuntimeError("failure\ntrace: a tensor is too large for cuDNN")
    assert ab._unavailable(ab.Trial("F", 384), error)
    assert not ab._unavailable(ab.Trial("F", 192), error)
    assert not ab._unavailable(ab.Trial("F", 384), RuntimeError("nonfinite logit"))
    assert not ab._unavailable(
        ab.Trial("F", 384), RuntimeError("trace: CUDA illegal memory access")
    )


def test_calibration_and_validation_receipts(tmp_path, monkeypatch):
    parts = {
        "calibration": [(72, 69, 0), (2, 113, 17), (86, 79, 4)],
        "validation": [(134, 148, 6)] * 7 + [(141, 150, 5)],
    }
    splits = {
        key: [
            {
                "id": key + str(i),
                "split": key,
                "shape": [450 if i >= 6 else 225] * 3,
                "counts": {"vertical": v, "horizontal": h, "instances": v + h + u},
            }
            for i, (v, h, u) in enumerate(rows)
        ]
        for key, rows in parts.items()
    }
    c = SimpleNamespace(splits=splits, fingerprint="test")
    v2 = run.Candidate("V2-006000", tmp_path, run.digest("6000"), 6000, 0.7)
    monkeypatch.setattr(ab, "select_context", lambda *a: ([v2], {"steps": [6000]}))
    monkeypatch.setattr(ab, "qual_checkpoint", lambda *a: tmp_path / "qual")
    monkeypatch.setattr(run, "data", lambda *a: c)
    monkeypatch.setattr(
        run,
        "build",
        lambda folder, *args: folder.mkdir(parents=True, exist_ok=True) or "true",
    )
    for name in ["prepare_cube", "prepare_calibration"]:
        monkeypatch.setattr(run, name, lambda c, r, p: p.mkdir(parents=True))
    monkeypatch.setattr(
        ablation_export, "export_ablation", lambda *a: ("weights", "pin")
    )
    calls = []

    def stream(cmd, rows, consume):
        assert cmd[8] == "profile"
        variant, side, milli = cmd[9], int(cmd[7]), int(cmd[10])
        assert (cmd[2] == "qual") == (variant == "G")
        calls.append((variant, side, milli, rows[0]["split"]))
        for row, job in zip(rows, json.loads(Path(cmd[6]).read_text()), strict=True):
            n = row["counts"]
            v, h = n["vertical"], n["horizontal"]
            (Path(job["folder"]) / "fibres.bin").write_bytes(b"SPZFIBR1")
            windows = contexts.window_count([row], side)
            item = {
                "id": row["id"],
                "windows": windows,
                "side": side,
                "zyx": row["shape"],
                "variant": variant,
                "threshold_milli": milli,
                "shifted": 0,
                "rotated": 0,
                "centre_nodes": 0,
                "affinity_edges": 0,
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
                "window_ms": [1] * windows,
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
            }
            consume(row, item)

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
    folder = ab.compare(args)
    assert len(calls) == 32 and all(x[-1] == "calibration" for x in calls[:5])
    doc = json.loads((folder / "results.json").read_text())
    assert len(doc["models"]) == 27 and doc["selection"]["selected_milli"] == 250
    assert (
        len(list(csv.DictReader((folder / "cubes.csv").read_text().splitlines())))
        == 216
    )
    assert doc["protocol"]["algorithm_selection"] == "cuDNN heuristic"
    for row in doc["leaderboard"]:
        assert row["large_balanced_continuity"] == row["large_recall"] == 0
        assert row["large_effective_mvox_s"] == pytest.approx(2 * 450**3 / 4e6)
    assert all(r["role"] == "validation" for r in doc["models"].values())
    calls.clear()
    ab.compare(args)
    assert not calls
    for name in ("F@192", "B@264"):
        f = folder / doc["models"][name]["folder"] / "validation0" / "receipt.json"
        receipt = json.loads(f.read_text())
        receipt.pop("sha256")
        receipt["result"]["variant"] = "D"
        f.write_text(json.dumps({**receipt, "sha256": run.digest(receipt)}))
    ab.compare(args)
    assert calls == [("F", 192, 250, "validation"), ("B", 264, 250, "validation")]
