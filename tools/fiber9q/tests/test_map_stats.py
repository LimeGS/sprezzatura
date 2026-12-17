"""Paired density budgets, temperature invariants and pooling on synthetic cubes."""

import json

import numpy as np
import pytest
from fiber9q.tracing import map_stats, refine_maps
from test_refine_maps import _compare, _fixture


def _score(doc, temperature, mode, value, family="all"):
    return next(
        x
        for x in doc["scores"]
        if (x["temperature"], x["mode"], x["value"], x["family"])
        == (temperature, mode, value, family)
    )


def test_reference_parity_and_fixed_ranks(tmp_path):
    row, truth, maps = _fixture(
        tmp_path, [(1, 1, 1, 4), (2, 3, 4, 2), (255, 0, 0, 0), (2, 2, 3, 5)]
    )
    maps[0, 3, 4, 2] = 0.999
    maps[1, 3, 4, 1] = 0.9
    maps[:, 1, 1, 4] = [0.4, 0.1]
    maps[:, 2, 3, 5] = 0.5
    expected = refine_maps._pooled([_compare(row, truth, maps, maps)])
    observed = map_stats.measure(row, truth, maps)
    assert json.loads(json.dumps(observed, allow_nan=False)) == observed
    for e in expected:
        base = _score(observed, 1, e["mode"], e["value"], e["family"])
        for key in (*refine_maps._METRICS, "tie_share", "density"):
            assert base[key] == e["v2_" + key]
            if e["mode"] == "density" or e["value"] == 0.5:
                for t in map_stats.TEMPERATURES:
                    assert (
                        _score(observed, t, e["mode"], e["value"], e["family"])[key]
                        == base[key]
                    )
    x = _score(observed, 1, "threshold", 0.5)
    assert x["support"] == 3
    assert x["family_given_hit"] == 1 / 3
    assert x["family_given_hit_1vx"] == 2 / 3
    assert _score(observed, 0.25, "threshold", 0.75, "v")["recall"] == 0


def test_probabilities_and_binary_entropy(tmp_path):
    row, truth, maps = _fixture(tmp_path, [(1, 0, 0, 0), (1, 0, 0, 1)])
    maps[0, 0, 0, :5] = [1, 0.5, 0.25, 0.75, 0.625]
    maps[1, 0, 0, 0] = 1e-7
    doc = map_stats.measure(row, truth, maps)
    assert doc["support"] == 2 and doc["voxels"] == 140
    first = doc["temperatures"][0]
    assert np.flatnonzero(first["histogram"]).tolist() == [0, 25, 50, 62, 75, 99]
    assert first["human_mean_presence"] == 0.75
    assert first["human_entropy_bits"] == 0.5
    assert first["human_intermediate_share"] == 0.5
    assert first["intermediate_share"] == 4 / 140
    assert first["histogram"][0] == 135
    assert all(sum(m["histogram"]) == 140 for m in doc["temperatures"])
    assert _score(doc, 1, "threshold", 0.75)["density"] == 2 / 140
    assert _score(doc, 0.25, "threshold", 0.75)["density"] == 3 / 140
    assert _score(doc, 1, "threshold", 0.25)["density"] == 5 / 140
    assert _score(doc, 0.25, "threshold", 0.25)["density"] == 4 / 140
    assert _score(doc, 0.25, "threshold", 0.5, "h")["family_given_hit"] is None
    entropies = [m["entropy_bits"] for m in doc["temperatures"]]
    assert np.all(np.diff(entropies) < 0)
    for t in map_stats.TEMPERATURES:
        assert map_stats.temper(np.array([0, 0.5, 1]), t).tolist() == [0, 0.5, 1]
    np.testing.assert_allclose(
        map_stats.temper(np.array([0.25, 0.75]), 0.5), [0.1, 0.9]
    )


def test_aggregate_counts(tmp_path):
    row, truth, maps = _fixture(tmp_path, [(1, 0, 0, 0)])
    maps[0, 0, 0, 0] = 1
    first = map_stats.measure(row, truth, maps)
    row, truth, maps = _fixture(tmp_path, [(1, 0, 0, 1), (2, 1, 0, 1)], "two")
    maps[0, 1, 0, 1] = 1
    second = map_stats.measure(row, truth, maps)
    pooled = map_stats.aggregate([first, second])
    assert json.loads(json.dumps(pooled, allow_nan=False)) == pooled
    score = _score(pooled, 1, "threshold", 0.5)
    assert score["recall"] == 2 / 3
    assert score["family_recall"] == 1 / 3
    assert score["family_given_hit"] == 0.5
    assert pooled["temperatures"][0]["human_mean_presence"] == 2 / 3
    assert pooled["temperatures"][0]["histogram"][-1] == 2
    with pytest.raises(ValueError):
        map_stats.aggregate([first, first])
    second["scores"][0]["family"] = "invalid"
    with pytest.raises(ValueError):
        map_stats.aggregate([first, second])


def test_empty_support_and_rejections(tmp_path):
    row, truth, maps = _fixture(tmp_path, [(255, 0, 0, 0)])
    doc = map_stats.measure(row, truth, maps)
    assert doc["temperatures"][0]["human_mean_presence"] is None
    assert map_stats.aggregate([doc])["temperatures"][0]["human_entropy_bits"] is None
    assert doc["scores"][0]["recall"] is None
    with pytest.raises(ValueError):
        map_stats.measure(row, truth, maps[0])
    for x in (np.nan, np.inf, -0.1, 0.51):
        maps[:, 0, 0, 0] = x
        with pytest.raises(ValueError):
            map_stats.measure(row, truth, maps)
