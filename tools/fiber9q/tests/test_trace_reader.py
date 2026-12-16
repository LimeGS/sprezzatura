"""Check the native trace report against independently decoded synthetic curves."""

import struct

import numpy as np
import pytest
from fiber9q.tracing.trace_reader import verify_traces

from benchmarks.fibre_quality import curves, reference


def _segment(family, start, end):
    return struct.pack("<BI6f", family, 2, *start, *end)


def _report(v_count=0, v_um=0, h_count=0, h_um=0):
    def row(count, length):
        return {"predicted_paths": count, "predicted_length_um": length}

    return {
        "pitch_um": 9,
        "v": row(v_count, v_um),
        "h": row(h_count, h_um),
        "all": row(v_count + h_count, v_um + h_um),
    }


def test_trace_reader_round_trip(tmp_path):
    # Match the perfect, reversed and duplicate case from trace_metrics_test.cpp.
    path = tmp_path / "fibres.bin"
    a, b, c = (0, 0, 0), (10, 0, 0), (10, 10, 0)
    path.write_bytes(
        b"SPZFIBR1" + _segment(0, b, a) + _segment(1, b, c) + _segment(0, a, b)
    )
    verify_traces(path, _report(2, 180, 1, 90))
    predicted = curves.load_spzfibr(path)
    for family, points in [("V", [a, b]), ("H", [b, c])]:
        score = reference.score(
            [curves.Curve("ref", np.asarray(points), family)],
            [line for line in predicted if line.family == family],
            reference.RefParams(),
        )
        assert score["coverage"] == score["same_chain_continuity"] == 1


def test_trace_reader_permits_zero_predictions(tmp_path):
    path = tmp_path / "fibres.bin"
    path.write_bytes(b"SPZFIBR1")
    verify_traces(path, _report())
    with pytest.raises(ValueError, match="pitch_um"):
        verify_traces(path, _report() | {"pitch_um": 9.6})


@pytest.mark.parametrize(
    ("field", "family"),
    [
        ("predicted_paths", "v"),
        ("predicted_length_um", "h"),
        ("predicted_length_um", "all"),
    ],
)
def test_trace_reader_detects_report_drift(tmp_path, field, family):
    path = tmp_path / "fibres.bin"
    path.write_bytes(b"SPZFIBR1" + _segment(1, (0, 0, 0), (3, 4, 0)))
    report = _report(0, 0, 1, 45)
    report[family][field] += 1
    with pytest.raises(ValueError, match=field):
        verify_traces(path, report)


@pytest.mark.parametrize(
    "record",
    [
        _segment(2, (0, 0, 0), (0, 0, 1)),
        _segment(1, (0, 0, 0), (0, 0, 1))[:-1],
        _segment(1, (0, 0, 0), (0, 0, float("nan"))),
        _segment(1, (0, 0, 0), (0, 0, 0)),
    ],
)
def test_trace_reader_rejects_invalid_curves(tmp_path, record):
    path = tmp_path / "fibres.bin"
    path.write_bytes(b"SPZFIBR1" + record)
    with pytest.raises(ValueError):
        verify_traces(path, _report(0, 0, 1, 9))
