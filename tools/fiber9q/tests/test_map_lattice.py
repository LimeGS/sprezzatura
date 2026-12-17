"""Pair exact and one-step human matches across different SPZFIBR1 outputs."""

import json

import numpy as np
import pytest
from fiber9q.tracing.map_lattice import lattice
from test_refine_maps import _fixture, _trace


def test_actual_paths_and_fixed_density(tmp_path):
    row, truth, p = _fixture(
        tmp_path,
        [(1, 1, 1, 1), (1, 1, 1, 3), (1, 1, 1, 5), (2, 3, 3, 2), (255, 0, 0, 0)],
    )
    p[0, 1, 1, [1, 3]] = 0.9
    p[0, 1, 1, 5] = p[1, 1, 1, 5] = 0.4
    p[1, 3, 3, 2] = 0.9
    original = p.copy()
    a = _trace(
        tmp_path / "a",
        (0, (0, 1, 1), (1, 1, 1)),
        (0, (5, 1, 1), (6, 1, 1)),
        (1, (0, 3, 2), (6, 3, 2)),
    )
    b = _trace(tmp_path / "b", (0, (0, 1, 1), (6, 1, 1)), (0, (0, 3, 3), (6, 3, 3)))
    empty = _trace(tmp_path / "empty")
    results = lattice(row, truth, p, [a, b, empty, b, a])
    assert json.loads(json.dumps(results)) == results
    assert [r["temperature"] for r in results] == [1, 0.75, 0.5, 0.35, 0.25]
    assert np.array_equal(p, original)
    keys = ("both", "map_only", "trace_only", "neither")
    assert [results[0][k] for k in keys] == [1, 2, 1, 0]
    assert [results[0][k + "_1vx"] for k in keys] == [2, 1, 1, 0]
    assert [results[1][k + "_1vx"] for k in keys] == [2, 1, 1, 0]
    assert [results[2][k] for k in keys] == [0, 3, 0, 1]
    for r in results:
        for suffix in ("", "_1vx"):
            assert sum(r[k + suffix] for k in keys) == r["support"] == 4
            assert r["both" + suffix] + r["map_only" + suffix] == 3


def test_flat_ties_and_integrity(tmp_path):
    row, truth, p = _fixture(tmp_path, [(1, 0, 1, 6), (1, 0, 2, 0)])
    p[0] = 1
    path = _trace(tmp_path / "path")
    result = lattice(row, truth, p, [path] * 5)
    assert result[0]["map_only"] == 1
    assert result[0]["map_only_1vx"] == 2
    with pytest.raises(ValueError, match="temperature"):
        lattice(row, truth, p, [path] * 4)
    with pytest.raises(ValueError, match="float32"):
        lattice(row, truth, p[0], [path] * 5)
    with pytest.raises(ValueError, match="S1A"):
        lattice({**row, "split": "test"}, truth, p, [path] * 5)
    path.write_bytes(b"junk")
    with pytest.raises(ValueError, match="header"):
        lattice(row, truth, p, [path] * 5)
    p[1, 1, 1, 1] = 0.5
    with pytest.raises(ValueError, match="probabilities"):
        lattice(row, truth, p, [path] * 5)
