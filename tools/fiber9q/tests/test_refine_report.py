"""Pair each complete tracing trial with the correct halo and checkpoint."""

import csv
import json
import math

import pytest
from fiber9q.tracing.context_report import performance
from fiber9q.tracing.refine_report import publish
from test_ablation_report import SPEC, model


def _variant(variant, value, seconds, side=264, halo=16):
    result = model(variant, side, value, seconds)
    result.update(halo=halo, description=f"Prueba {variant}")
    for record in result["cubes"]:
        record.update(halo=halo, zyx=[225] * 3)
        windows = math.ceil(225 / (side - 2 * halo)) ** 3
        record.update(windows=windows, window_ms=[1] * windows)
        record["metrics"]["all"].update(
            seam_continuity=value if windows > 1 else None,
            merge_evidence_rate=0.2,
            axial_deg=15,
        )
    result["performance"] = performance(
        result["cubes"], [r["zyx"] for r in result["cubes"]], side, halo=halo
    )
    return result


def test_select_264_and_pair_deltas(tmp_path):
    results = {
        "A@264": _variant("A", 0.2, 8),
        "A@256": _variant("A", 0.3, 9, 256, 12),
        "G@256": _variant("G", 0.4, 18, 256, 12),
        "I@264": _variant("I", 0.21, 10),
        "A@264-h24": _variant("A", 0.15, 12, halo=24),
    }
    doc = publish(tmp_path, SPEC, results, {}, plot=False)
    assert doc == json.loads((tmp_path / "traces.json").read_text())
    assert doc["models"] == results
    assert doc["best_v2"] == "I@264"
    qual, control, combined, base, halo = doc["leaderboard"]
    assert qual["balanced_delta_pp_vs_A"] == pytest.approx(10)
    assert qual["balanced_delta_pp_vs_A264"] == pytest.approx(20)
    assert qual["speedup_vs_A"] == 0.5
    assert combined["speedup_vs_A264"] == 0.8
    assert control["balanced_delta_pp_vs_A"] == 0
    assert base["windows"] == 2 and halo["windows"] == 16
    assert halo["balanced_delta_pp_vs_A264"] == pytest.approx(-5)
    assert halo["seam_continuity"] == 0.15
    assert halo["seam_delta_pp_vs_A264"] is None
    assert combined["affinity_edges"] == 9
    with (tmp_path / "cubes.csv").open() as f:
        cubes = list(csv.DictReader(f))
    assert len(cubes) == 10
    assert cubes[0]["model"] == "G@256"
    assert cubes[0]["balanced_delta_pp_vs_A"] == ""
    assert float(cubes[0]["v_delta_pp_vs_A"]) == pytest.approx(10)
    assert "process_peak_gib" not in cubes[0]
    with (tmp_path / "leaderboard.csv").open() as f:
        assert next(csv.DictReader(f))["process_peak_gib"] == ""


def test_no_imputation_for_failed_control(tmp_path, capsys):
    results = {"G@256": _variant("G", 0.4, 18, 256, 12)}
    failures = {"A@256": "cuda", "A@264": "cuda"}
    doc = publish(tmp_path, SPEC, results, failures, plot=False)
    assert doc["best_v2"] is None and doc["failures"] == failures
    assert doc["leaderboard"][0]["balanced_delta_pp_vs_A"] is None
    assert "parcial" in capsys.readouterr().out


def test_support_and_geometry_checks(tmp_path):
    baseline = _variant("A", 0.2, 8)
    results = {"A@264": baseline, "M@264": _variant("M", 0.22, 10)}
    record = baseline["cubes"][0]
    record["halo"] = 8
    with pytest.raises(ValueError, match="halo"):
        publish(tmp_path, SPEC, results, {}, plot=False)
    record["halo"] = 16
    record["zyx"] = [224] * 3
    with pytest.raises(ValueError, match="shape"):
        publish(tmp_path, SPEC, results, {}, plot=False)
    record["zyx"] = [225] * 3
    baseline["identity"]["checkpoint"] = "other"
    with pytest.raises(ValueError, match="checkpoint"):
        publish(tmp_path, SPEC, results, {}, plot=False)
