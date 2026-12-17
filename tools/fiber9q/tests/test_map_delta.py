"""Check checkpoint order, pooled differences and missing temperature cells."""

import pytest
from fiber9q.tracing import map_delta, map_stats


def test_paired_difference():
    def measurements(a, b):
        return [
            {"model": m, "temperature": t, "score": v}
            for m, v in (("b3_10000", b), ("b3_6000", a), ("v2", 0.91), ("qual", 0.73))
            for t in reversed(map_stats.TEMPERATURES)
        ]

    rows = measurements(0.26, 0.25)
    cubes = [
        {"cube": name, **r}
        for name, pair in (("x", (0.33, 0.26)), ("y", (0.25, 0.27)))
        for r in measurements(*pair)
    ]
    values = map_delta.differences(rows, cubes, ["y", "x"], "score")
    assert values.shape == (3, 5)
    assert values[:, 0] == pytest.approx([-2.0, 7.0, 1.0])
    with pytest.raises(ValueError):
        map_delta.differences(rows[:-1], cubes, ["x", "y"], "score")
