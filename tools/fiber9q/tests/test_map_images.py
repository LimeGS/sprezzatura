"""Check exact volume selection, alignment, human support and display files."""

import json

import numpy as np
import pytest
from fiber9q.tracing import map_images
from fiber9q.tracing.refine_maps import _mask
from test_refine_maps import _fixture


@pytest.mark.parametrize("uniform", [True, False])
def test_same_budget_and_tie_order_across_sections(tmp_path, uniform):
    shape = (19, 7, 8)
    p = np.zeros((2, *shape), "<f4")
    if not uniform:
        p[0] = np.random.default_rng(9).integers(0, 4, shape) / 4
    path = tmp_path / "scores.f32"
    p.tofile(path)
    full = p.sum(axis=0).ravel()
    k = len(full) // 10
    q = np.partition(full, -k)[-k]
    expected, _ = _mask(full, q, k)
    for z in range(shape[0]):
        v, h, m, cut = map_images._plane(path, shape, z)
        assert np.array_equal(v, p[0, z]) and np.array_equal(h, p[1, z])
        assert cut == q and np.array_equal(m, expected.reshape(shape)[z])


def test_zoom_prefers_joint_human_support():
    y = np.array([0, 0, 0, 121, 121, 121, 121])
    x = np.array([0, 1, 2, 122, 123, 124, 125])
    family = np.array([1, 1, 1, 1, 1, 2, 2])
    assert map_images._zoom(y, x, family, (122, 126)) == (26, 30, 96)


def test_maps_and_temperature_grid(tmp_path):
    row, _, scores = _fixture(
        tmp_path, [(1, 1, 1, 4), (1, 1, 1, 1), (2, 1, 1, 2), (2, 3, 4, 2)]
    )
    np.zeros(row["shape"], "u1").tofile(tmp_path / "ct.u8")
    scores[0, 1, 1, 4] = 0.9
    scores[:, 1, 1, 1] = 0.45
    scores.tofile(tmp_path / "b3.f32")
    scores[::-1].tofile(tmp_path / "v2.f32")
    scores[1, 1, 1, 2] = 1.0
    scores.tofile(tmp_path / "qual.f32")
    out = tmp_path / "out"
    result = map_images.render(row, tmp_path, out)
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["z"] == 1 and result["support"] == 3
    models = result["models"]
    assert (
        models["b3"]["exact"]
        == models["b3"]["missed"]
        == models["b3"]["wrong_family"]
        == 1
    )
    assert models["v2"]["exact"] == 0 and models["qual"]["exact"] == 2
    for filename in ("maps.png", "temperatures.png"):
        assert (out / filename).read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="validation"):
        map_images.render({**row, "split": "test"}, tmp_path, out)
    scores[0, 0, 0, 0] = np.nan
    scores.tofile(tmp_path / "b3.f32")
    with pytest.raises(ValueError, match="V/H"):
        map_images.render(row, tmp_path, out)
