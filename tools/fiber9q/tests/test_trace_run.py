"""Exercise receipt integrity, job completeness and paired reporting."""

import csv
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
from fiber9q.tracing import run
from fiber9q.tracing.trace_build import ROOT


def test_native_geometry(tmp_path):
    exe = tmp_path / "test"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Iengine/include",
            "-O2",
            "tools/fiber9q/native/trace_metrics.cpp",
            "tools/fiber9q/tests/trace_metrics_test.cpp",
            "engine/src/workflow/json.cpp",
            "-o",
            exe,
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([exe], check=True)


def test_worker_cannot_drop_or_add_cubes():
    def feed(code):
        out = []
        run.stream(
            [sys.executable, "-c", code], ["one"], lambda row, j: out.append((row, j))
        )
        return out

    assert feed("print(1)") == [("one", 1)]
    with pytest.raises(RuntimeError, match="0/1"):
        feed("pass")
    with pytest.raises(RuntimeError, match="exited with 7"):
        feed("print(1)\nraise SystemExit(7)")
    with pytest.raises(ValueError, match="extra"):
        feed("print(1)\nprint(2)")


def missing(n):
    return {
        "truth_runs": n,
        "truth_length_um": n * 90,
        "predicted_paths": 0,
        "predicted_length_um": 0,
        "matched_length_um": 0,
        "predicted_near_truth_um": 0,
        "longest_length_um": 0,
        "longest_fraction": 0,
        "skeleton_recall": 0,
        "axial_deg": None,
        "distance_um": None,
        "reverse_distance_um": None,
        "capped_distance_um": 36,
        "fragments": 0,
        "recovered_runs": 0,
        "fragmented_runs": 0,
        "seam_crossings": 0,
        "seam_survived": 0,
        "merge_evidence_paths": 0,
        "merge_eligible_paths": 0,
    }


def test_resume_and_paired_tables(tmp_path, monkeypatch):
    rows = [
        {
            "id": str(i),
            "shape": [225] * 3,
            "counts": {"vertical": v, "horizontal": h, "instances": v + h + u},
        }
        for i, (v, h, u) in enumerate([(500, 500, 10), (579, 686, 37)])
    ]
    cohort = SimpleNamespace(splits={"validation": rows})
    spec = {"hardware": {"device": "cpu"}}
    local, drive = tmp_path / "local", tmp_path / "drive"
    calls = []

    def fake_worker(cmd, missing_rows, consume):
        jobs = json.loads(cmd[-2].read_text())
        for row, job in zip(missing_rows, jobs, strict=True):
            name = job["id"]
            calls.append(name)
            assert name == row["id"]
            (local / "cubes" / name / "fibres.bin").write_bytes(b"SPZFIBR1")
            n = row["counts"]
            v, h = n["vertical"], n["horizontal"]
            consume(
                row,
                {
                    "id": name,
                    "windows": 27,
                    "metrics": {
                        "pitch_um": 9,
                        "tolerance_voxels": 2,
                        "quadrature_max_voxels": 0.5,
                        "distance_cap_um": 36,
                        "excluded_ambiguous_runs": n["instances"] - v - h,
                        "v": missing(v),
                        "h": missing(h),
                        "all": missing(v + h),
                    },
                    "predict_ridge_s": 1,
                    "link_s": 1,
                    "save_score_s": 1,
                },
            )

    monkeypatch.setattr(run, "stream", fake_worker)
    monkeypatch.setattr(run, "prepare_cube", lambda c, r, p: p.mkdir(parents=True))
    monkeypatch.setattr(run, "export_candidate", lambda *args: ("manifest", "pin"))

    def evaluate(name):
        candidate = run.Candidate(name, tmp_path, run.digest(name), 10000, None)
        return run.evaluate("exe", spec, cohort, local, drive, candidate)

    first = evaluate("V2-010000")
    assert calls == ["0", "1"]
    assert evaluate("V2-010000") == first
    assert calls == ["0", "1"]
    d = drive / first["folder"]
    (d / "1" / "fibres.bin").write_bytes(b"damaged")
    assert evaluate("V2-010000") == first
    assert calls[-1:] == ["1"] and len(calls) == 3
    (d / "0" / "receipt.json").write_text("{}")
    assert evaluate("V2-010000") == first and calls[-1] == "0"
    scores = {m: evaluate(m) for m in ["V2-010000", "V1-010000", "Qual-V2"]}
    out = run.publish_table(drive, spec, scores)
    assert json.loads((out / "results.json").read_text())["best_v2"] == "V2-010000"
    assert (
        len(list(csv.DictReader((out / "leaderboard.csv").read_text().splitlines())))
        == 9
    )
    assert len(list(csv.DictReader((out / "cubes.csv").read_text().splitlines()))) == 18
