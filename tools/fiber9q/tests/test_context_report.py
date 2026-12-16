"""Paired context comparisons, cumulative memory samples and physical throughput."""

import csv
import json

import pytest
from fiber9q.tracing.context_report import performance, publish


def record(cube, side, latencies, seconds):
    return {
        "id": cube,
        "side": side,
        "zyx": [len(latencies), 2, 2],
        "windows": len(latencies),
        "window_ms": latencies,
        "network_s": seconds * 0.5,
        "predict_ridge_s": seconds * 0.8,
        "link_s": seconds * 0.2,
        "save_score_s": 1.0,
        "warmup_s": 3.0,
        "pool_peak_bytes": 1 << 30,
        "process_peak_bytes": None,
        "memory_samples": 0,
        "memory_source": "unavailable",
        "worker_session": "a",
    }


def perf(rows):
    return performance(rows, [r["zyx"] for r in rows], rows[0]["side"])


def test_volume_and_window_weights_and_resumed_peaks():
    a = record("a", 96, [1.0], 2.0)
    b = record("b", 96, [2.0, 4.0, 8.0], 0.5)
    b["zyx"] = [140, 2, 2]
    c = record("c", 96, [5.0], 1.5)
    a.update(memory_samples=10, memory_source="nvml", process_peak_bytes=3 << 30)
    b.update(
        memory_samples=25, memory_source="nvml", process_peak_bytes=6 << 30, warmup_s=0
    )
    c.update(
        worker_session="b",
        pool_peak_bytes=2 << 30,
        memory_samples=7,
        memory_source="nvml",
        process_peak_bytes=5 << 30,
    )
    out = perf([a, b, c])
    assert out["pool_peak_bytes"] == 2 << 30
    assert out["process_peak_bytes"] == 6 << 30
    assert out["memory_samples"] == 32
    assert out["windows"] == 5
    assert out["window_p50_ms"] == 4.0
    assert out["window_p95_ms"] == pytest.approx(7.4)
    assert out["trace_s"] == 4.0
    assert out["warmup_s"] == 6.0
    assert out["save_score_s"] == 3.0
    assert out["network_s"] == 2.0
    assert out["effective_mvox_s"] == pytest.approx(142e-6)


@pytest.mark.parametrize(
    "update",
    [
        {"side": 128},
        {"windows": 2},
        {"window_ms": []},
        {"network_s": -1.0},
        {"predict_ridge_s": float("nan")},
        {"window_ms": [float("inf")]},
        {"pool_peak_bytes": -1},
    ],
)
def test_reject_broken_measurements(update):
    a = record("a", 96, [2.0], 1)
    with pytest.raises(ValueError):
        performance([a | update], [a["zyx"]], 96)


def result(label, side, quality, seconds, peak=None):
    a = record("cube", side, [1], seconds)
    if peak is not None:
        a.update(memory_samples=10, process_peak_bytes=peak, memory_source="nvml")
    family = {
        "truth_length_um": 100,
        "truth_runs": 10,
        "skeleton_recall": quality + 0.1,
        "longest_fraction": quality,
        "fragmentation_rate": None,
        "axial_deg": 12.0,
    }
    a["metrics"] = {k: family for k in ("v", "h", "all")}
    return {
        "side": side,
        "identity": {
            "label": label,
            "checkpoint": label,
            "protocol": "fixed",
            "side": side,
        },
        "summary": {"balanced_continuity": quality, **a["metrics"]},
        "performance": perf([a]),
        "cubes": [a],
    }


def test_report_pairs_matching_weights_and_keeps_missing_vram_blank(tmp_path, capsys):
    rows = {
        "V2-003500@128": result("V2-003500", 128, 0.20, 4, 2 << 30),
        "V2-003500@96": result("V2-003500", 96, 0.25, 2, 4 << 30),
        "Qual-V2@192": result("Qual-V2", 192, 0.4, 5),
    }
    folder = publish(
        tmp_path, {"validation": ["cube"]}, {"failures": ["Qual-V2@128"]}, rows
    )
    assert str(folder) in capsys.readouterr().out
    doc = json.loads((folder / "results.json").read_text())
    assert doc["order"] == ["Qual-V2@192", "V2-003500@96", "V2-003500@128"]
    assert doc["best_v2"] == "V2-003500@96"
    delta = doc["vs_128"]["V2-003500@96"]
    assert delta["speedup_vs_128"] == 2
    assert delta["balanced_delta_pp"] == pytest.approx(5)
    assert delta["recall_delta_pp"] == pytest.approx(5)
    assert delta["process_delta_gib"] == 2.0
    assert doc["vs_128"]["Qual-V2@192"]["speedup_vs_128"] is None
    for filename in ["leaderboard.csv", "cubes.csv"]:
        lines = list(csv.DictReader((folder / filename).read_text().splitlines()))
        assert len(lines) == 3
        column = "process_peak_gib"
        if filename == "cubes.csv":
            assert lines[0]["worker_session"] == "a"
            assert "process_delta_gib" not in lines[0]
            assert column not in lines[0]
            column = "worker_process_peak_gib_so_far"
        assert lines[0][column] == ""
        assert float(lines[1][column]) == 4
        assert float(lines[1]["speedup_vs_128"]) == 2


def test_only_qual_and_invalid_cube(tmp_path):
    results = {"Qual-V2@128": result("Qual-V2", 128, 0.1, 10)}
    with pytest.raises(ValueError):
        publish(tmp_path, {"validation": ["cube", "cube2"]}, {}, results)
    publish(tmp_path, {"validation": ["cube"]}, {}, results)
    assert json.loads((tmp_path / "results.json").read_text())["best_v2"] is None


@pytest.mark.parametrize("side,count", [(96, 1408), (128, 412), (160, 176), (192, 102)])
def test_same_input_volume_across_contexts(side, count):
    rows = []
    for i, n in enumerate([225] * 6 + [450] * 2):
        extent = (n + side - 33) // (side - 32)
        entry = record(str(i), side, [2.0] * (extent**3), 1.0)
        entry["zyx"] = [n] * 3
        entry["pool_peak_bytes"] = None
        rows.append(entry)
    perf_result = perf(rows)
    assert perf_result["windows"] == count
    assert perf_result["effective_mvox_s"] == pytest.approx(
        (225**3 * 6 + 450**3 * 2) / 8e6
    )
    assert perf_result["process_peak_bytes"] is perf_result["pool_peak_bytes"] is None


def test_peak_incomplete_without_samples_in_one_worker():
    first = record("cube1", 128, [5.0], 1.0)
    first.update(memory_source="nvml", memory_samples=10, process_peak_bytes=4 << 30)
    second = record("cube2", 128, [5.0], 1.0)
    second["worker_session"] = "b"
    measured = perf([first, second])
    assert measured["process_peak_bytes"] is None
    assert measured["sampled_sessions"] == 1
    assert measured["worker_sessions"] == 2


def test_distinct_checkpoint_does_not_pair(tmp_path):
    baseline = result("V2-003500", 128, 0.2, 2.0)
    other = result("V2-003500", 160, 0.3, 1.0)
    other["identity"]["checkpoint"] = "different"
    publish(
        tmp_path,
        {"validation": ["cube"]},
        {},
        {"V2-003500@128": baseline, "V2-003500@160": other},
    )
    delta = json.loads((tmp_path / "results.json").read_text())["vs_128"][
        "V2-003500@160"
    ]
    assert all(d is None for d in delta.values())
