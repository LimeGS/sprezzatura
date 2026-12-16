"""Check comparisons against both the local control and the same variant at 192³."""

import csv
import json

import pytest
from fiber9q.tracing.ablation_report import publish
from fiber9q.tracing.context_report import performance

SPEC = {"validation": ["one", "two"]}


def model(variant, side, quality, seconds):
    family = {
        "longest_fraction": quality,
        "skeleton_recall": quality + 0.1,
        "fragmentation_rate": 0.25,
        "predicted_paths": 5,
    }
    summary = {key: family for key in ("all", "v", "h")}
    cubes = [
        {
            "id": cube,
            "side": side,
            "zyx": [10] * 3,
            "windows": 1,
            "window_ms": [1],
            "network_s": 0.2,
            "predict_ridge_s": seconds / 2,
            "link_s": 0.0,
            "save_score_s": 1.0,
            "warmup_s": 0.0,
            "pool_peak_bytes": 1 << 30,
            "process_peak_bytes": None,
            "memory_samples": 0,
            "memory_source": "unavailable",
            "worker_session": "abc",
            "metrics": {**summary, "h": {**family, "longest_fraction": None}},
            "shifted": i,
            "rotated": 2 * i,
            "affinity_edges": 3 * i,
            "centre_nodes": 4 * i,
        }
        for i, cube in enumerate(SPEC["validation"], 1)
    ]
    return {
        "variant": variant,
        "min_strength": 0.3,
        "identity": {
            "label": variant,
            "checkpoint": "qual" if variant == "G" else "v2",
        },
        "side": side,
        "summary": summary,
        "performance": performance(cubes, [c["zyx"] for c in cubes], side),
        "cubes": cubes,
    }


def test_paired_deltas_and_diagnostics(tmp_path):
    results = {
        "A@192": model("A", 192, 0.20, 5),
        "F@192": model("F", 192, 0.24, 4),
        "A@160": model("A", 160, 0.21, 3),
        "F@160": model("F", 160, 0.25, 2),
        "G@160": model("G", 160, 0.27, 6),
    }
    folder = publish(tmp_path, SPEC, {}, results)
    doc = json.loads((folder / "results.json").read_text())
    assert doc["order"][0] == "G@160"
    assert doc["best_v2"] == "F@160"
    assert doc["models"] == results
    qual, combined = doc["leaderboard"][:2]
    assert qual["balanced_delta_pp_vs_A"] == pytest.approx(6)
    assert qual["speedup_vs_192"] is None
    assert combined["balanced_delta_pp_vs_A"] == pytest.approx(4)
    assert combined["recall_delta_pp_vs_192"] == pytest.approx(1)
    assert combined["speedup_vs_A"] == 1.5
    assert combined["speedup_vs_192"] == 2
    assert combined["affinity_edges"] == 9 and combined["centre_nodes"] == 12
    rows = list(csv.DictReader((folder / "leaderboard.csv").read_text().splitlines()))
    assert rows[1]["shifted"] == "3" and rows[1]["rotated"] == "6"
    assert rows[1]["process_peak_gib"] == ""
    cubes = list(csv.DictReader((folder / "cubes.csv").read_text().splitlines()))
    assert len(cubes) == 10 and cubes[2]["model"] == "F@160"
    assert cubes[2]["balanced_delta_pp_vs_A"] == ""
    assert float(cubes[2]["v_delta_pp_vs_A"]) == pytest.approx(4)
    assert "pool_peak_gib" not in cubes[2] and "memory_samples" not in cubes[2]


def test_partial_and_no_cross_variant_pairs(tmp_path, capsys):
    rows = {"G@192": model("G", 192, 0.25, 4)}
    selection = {"failures": {"A@192": "oom"}}
    publish(tmp_path, SPEC, selection, rows)
    doc = json.loads((tmp_path / "results.json").read_text())
    assert doc["selection"] == selection
    assert doc["best_v2"] is None
    assert doc["leaderboard"][0]["speedup_vs_A"] is None
    assert "parcial" in capsys.readouterr().out


def test_reject_different_support_and_invalid_counter(tmp_path):
    a = model("A", 192, 0.2, 3)
    a["cubes"].reverse()
    with pytest.raises(ValueError, match="validation"):
        publish(tmp_path, SPEC, {}, {"A@192": a})
    a["cubes"].reverse()
    a["cubes"][0]["shifted"] = -1
    with pytest.raises(ValueError, match="shifted"):
        publish(tmp_path, SPEC, {}, {"A@192": a})


def test_context_change_requires_same_weights_and_threshold(tmp_path):
    rows = {f"{v}@{s}": model(v, s, 0.22, 3) for v in "AF" for s in (160, 192)}
    rows["A@160"]["identity"]["checkpoint"] = "different"
    rows["F@160"]["min_strength"] = 0.4
    publish(tmp_path, SPEC, {}, rows)
    doc = json.loads((tmp_path / "results.json").read_text())
    for row in doc["leaderboard"]:
        if row["side"] == 160:
            assert row["balanced_delta_pp_vs_192"] is None
            assert row["speedup_vs_192"] is None
        else:
            assert row["balanced_delta_pp_vs_192"] == 0
            assert row["speedup_vs_192"] == 1
