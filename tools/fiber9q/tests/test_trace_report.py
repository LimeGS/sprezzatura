"""Aggregate ratios from their independent physical and event denominators."""

import json
import math

import pytest
from fiber9q.tracing.trace_report import print_table, summarize


def family(total, predicted, matched, longest, near, angle, forward, reverse):
    return {
        "truth_runs": int(total > 0),
        "predicted_paths": int(predicted > 0),
        "truth_length_um": total,
        "predicted_length_um": predicted,
        "matched_length_um": matched,
        "longest_length_um": longest,
        "predicted_near_truth_um": near,
        "fragments": int(longest > 0),
        "recovered_runs": int(longest > 0),
        "fragmented_runs": 0,
        "seam_crossings": 0,
        "seam_survived": 0,
        "merge_eligible_paths": 0,
        "merge_evidence_paths": 0,
        "axial_deg": angle,
        "distance_um": forward,
        "capped_distance_um": min(36, forward if forward is not None else 36)
        if total
        else None,
        "reverse_distance_um": reverse,
    }


def cube(v, h=None):
    return {
        "pitch_um": 9,
        "tolerance_voxels": 2,
        "quadrature_max_voxels": 0.5,
        "distance_cap_um": 36,
        "excluded_ambiguous_runs": 2,
        "v": v,
        "h": h if h is not None else family(0, 0, 0, 0, 0, None, None, None),
        "all": v,
    }


def test_pool_lengths_and_counts_before_metrics():
    a = family(10, 40, 10, 10, 16, 20, 6, 8)
    b = family(90, 60, 30, 15, 4, 4, 30, 25)
    a.update(
        seam_crossings=1,
        seam_survived=1,
        merge_eligible_paths=1,
        merge_evidence_paths=1,
    )
    b.update(seam_crossings=9, fragments=3, fragmented_runs=1)
    report = summarize([cube(a), cube(b)])
    row = report["all"]
    assert row["skeleton_recall"] == 0.4
    assert row["longest_fraction"] == 0.25
    assert row["axial_deg"] == 8
    assert row["seam_continuity"] == 0.1
    assert row["fragmentation_rate"] == 0.5 and row["fragments"] == 4
    assert row["merge_evidence_rate"] == 1
    assert row["observed_chamfer_um"] == pytest.approx((27.6 + 18.2) / 2)
    assert row["observed_centerline_f1"] == pytest.approx(2 * 0.4 * 0.2 / 0.6)
    assert row["cldice"] is None and row["background_fpr"] is None
    assert report["excluded_ambiguous_runs"] == 4
    assert report["balanced_continuity"] is None
    json.dumps(report, allow_nan=False)


def test_missing_prediction_is_zero_recall_and_undefined_distance():
    good = family(10, 10, 10, 10, 10, 5, 0, 0)
    absent = family(10, 0, 0, 0, 0, None, None, None)
    report = summarize([cube(good, absent), cube(absent, absent)])
    row = report["all"]
    assert row["skeleton_recall"] == 0.5
    assert row["longest_fraction"] == 0.5
    assert row["distance_um"] is None and row["observed_chamfer_um"] is None
    assert row["capped_distance_um"] == 18 and row["axial_deg"] == 5
    assert report["h"]["merge_evidence_rate"] is None
    assert report["h"]["observed_centerline_f1"] is None
    assert report["balanced_continuity"] == 0.0
    assert "—" in print_table({"fallo": report})


def test_harmonic_rank_and_tie_break():
    whole = family(10, 10, 10, 10, 10, 0, 0, 0)
    part = family(10, 10, 8, 5, 8, 2, 2, 3)
    less = family(10, 10, 5, 5, 8, 2, 2, 3)
    top = summarize([cube(whole, whole)])
    medium = summarize([cube(part, whole)])
    low = summarize([cube(less, whole)])
    assert medium["balanced_continuity"] == pytest.approx(2 / 3)
    s = print_table({"V2-000500": low, "V1-010000": medium, "Qual_V2": top})
    assert s.index("Qual_V2") < s.index("V1-010000") < s.index("V2-000500")


def test_reject_mixed_geometry_and_nonfinite():
    whole = family(10, 10, 10, 10, 10, 0, 0, 0)
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        summarize([cube(whole), {**cube(whole), "tolerance_voxels": 1}])
    with pytest.raises(ValueError):
        summarize([cube({**whole, "axial_deg": math.nan})])
