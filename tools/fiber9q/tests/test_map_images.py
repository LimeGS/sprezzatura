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


def test_maps_and_temperature_grid(tmp_path, monkeypatch):
    labels = {}
    save = map_images._save

    def capture(fig, path):
        panels = []
        for ax in fig.axes:
            if not ax.images:
                continue
            pos = ax.get_position()
            assert 0 <= pos.x0 < pos.x1 <= 1 and 0 <= pos.y0 < pos.y1 <= 1
            panels.append(
                (-round(pos.y1, 5), round(pos.x0, 5), " ".join(ax.get_title().split()))
            )
        panels.sort()
        assert len({y for y, _, _ in panels}) == (3 if path.name == "maps.png" else 4)
        assert len({x for _, x, _ in panels}) == 5
        labels[path.name] = [title for _, _, title in panels]
        save(fig, path)

    monkeypatch.setattr(map_images, "_save", capture)
    row, _, scores = _fixture(
        tmp_path, [(1, 1, 1, 4), (1, 1, 1, 1), (2, 1, 1, 2), (2, 3, 4, 2)]
    )
    np.zeros(row["shape"], "u1").tofile(tmp_path / "ct.u8")
    scores[0, 1, 1, 4] = 0.9
    scores[:, 1, 1, 1] = 0.45
    scores.tofile(tmp_path / "b3_6000.f32")
    scores[::-1].tofile(tmp_path / "v2.f32")
    scores[:, 1, 1, 1] = 0.65, 0.25
    scores.tofile(tmp_path / "b3_10000.f32")
    scores[1, 1, 1, 2] = 1.0
    scores.tofile(tmp_path / "qual.f32")
    out = tmp_path / "out"
    result = map_images.render(row, tmp_path, out)
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["z"] == 1 and result["support"] == 3
    models = result["models"]
    names = ["B3-6000", "B3-10000", "V2-6000", "Qual V2"]
    assert list(models) == ["b3_6000", "b3_10000", "v2", "qual"]
    assert labels["maps.png"][1:5] == names
    assert labels["temperatures.png"] == [
        f"{name} · T = {temperature}"
        for name in names
        for temperature in ("1", "0,75", "0,5", "0,35", "0,25")
    ]
    assert (
        models["b3_6000"]["exact"]
        == models["b3_6000"]["missed"]
        == models["b3_6000"]["wrong_family"]
        == 1
    )
    assert models["b3_10000"]["exact"] == 2
    assert models["v2"]["exact"] == 0 and models["qual"]["exact"] == 3
    for filename in ("maps.png", "temperatures.png"):
        assert (out / filename).read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="validation"):
        map_images.render({**row, "split": "test"}, tmp_path, out)
    scores[0, 0, 0, 0] = np.nan
    scores.tofile(tmp_path / "b3_10000.f32")
    with pytest.raises(ValueError, match="V/H"):
        map_images.render(row, tmp_path, out)
