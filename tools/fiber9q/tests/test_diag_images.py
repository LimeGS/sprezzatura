"""Ensure human selection, V/H display and clipping use the same CT frame."""

import json
import struct

import numpy as np
import pytest
from fiber9q.tracing import diag_images as images
from test_refine_maps import _fixture


def _traces(path, *lines):
    with path.open("wb") as file:
        file.write(b"SPZFIBR1")
        for family, pts in lines:
            file.write(struct.pack("<BI", family, len(pts)))
            np.asarray(pts, "<f4").tofile(file)
    return path


def test_slice_clips_both_directions_and_keeps_transverse_points(tmp_path):
    # The X,Y intersection lies between two vertices on opposite sides.
    path = _traces(
        tmp_path / "curves",
        (0, [(0, 1, 0), (4, 3, 2), (6, 1, 0)]),
        (0, [(0, 0, 3), (1, 1, 2)]),
        (1, [(2, 1, 0), (2, 1, 3)]),
        (1, [(0, 0, 0.5), (1, 0, 0.5)]),
        (1, [(0, 0, 1.5), (1, 0, 1.5)]),
    )
    v, h = images._segments(path, (4, 5, 7), 1)
    np.testing.assert_allclose(v, [[[1, 1.5], [3, 2.5]], [[4.5, 2.5], [5.5, 1.5]]])
    np.testing.assert_allclose(h, [[[2, 1], [2, 1]], [[0, 0], [1, 0]]])
    assert all(
        not len(lines) for lines in images._segments(_traces(path), (4, 5, 7), 1)
    )
    with pytest.raises(ValueError):
        images._segments(_traces(path, (0, [(3, 0, 0), (7, 0, 0)])), (4, 5, 7), 1)


def test_panels_are_aligned_and_maps_read_only_the_chosen_plane(tmp_path, monkeypatch):
    row, _, scores = _fixture(tmp_path, [(1, 1, 1, 4), (2, 1, 1, 2), (1, 2, 0, 0)])
    np.zeros(row["shape"], "u1").tofile(tmp_path / "ct.u8")
    keys = ["v2", "qual", "b3_6000", "b3_10000"] + [
        f"E{i}_{method}" for i in range(1, 7) for method in ("prob", "logit", "rank")
    ]
    maps = {k: tmp_path / f"{k}.f32" for k in keys}
    scores[:, 0] = np.nan  # Display only. The upstream verifier checks all planes.
    for i, path in enumerate(maps.values()):
        scores[0, 1] = (i + 1) / 32
        scores.tofile(path)
    trace = _traces(tmp_path / "trace", (0, [(0, 3, 0), (6, 1, 2)]))
    winners = {
        "prob": "E6_prob",
        "logit": "E2_logit",
        "rank": "E1_rank",
        "overall": "v2",
    }
    traces = {k: trace for k in keys}
    settings = {k: {"temperature": 1.25, "threshold": 0.35} for k in keys}
    settings["qual"] = {"temperature": 1, "threshold": 0.25}
    save = images._save
    labels = {}

    def capture(fig, path):
        panels = [ax for ax in fig.axes if ax.images]
        for ax in panels:
            pos = ax.get_position()
            assert 0 <= pos.x0 < pos.x1 <= 1 and 0 <= pos.y0 < pos.y1 <= 1
        labels[path.name] = [ax.get_title() for ax in panels]
        if path.name == "ensembles.png":
            # 2 CT panels plus all 22 maps, ordered by method within the sheet.
            np.testing.assert_allclose(
                sorted(ax.images[0].get_array()[0, 0] for ax in panels[2:]),
                np.arange(1, 23) / 32,
            )
        if path.name == "traces.png":
            for ax in panels:
                if "umbral" in ax.get_title():
                    segments = ax.collections[0].get_segments()
                    np.testing.assert_allclose(segments, [[[1.5, 2.5], [4.5, 1.5]]])
        save(fig, path)

    monkeypatch.setattr(images, "_save", capture)
    dest = tmp_path / "figures"
    meta = images.render(row, tmp_path, dest, maps, winners, traces, settings)
    assert json.loads(json.dumps(meta, allow_nan=False)) == meta
    assert meta["z"] == 1 and meta["support"] == 2 and meta["zoom_side"] == 5
    assert len(labels["traces.png"]) == 16
    assert meta["temperature_models"] == [
        "E6_prob",
        "E2_logit",
        "E1_rank",
        "v2",
        "qual",
    ]
    assert [s.split(" = ")[-1] for s in labels["temperatures.png"]] == [
        "1",
        "1,25",
        "1,5",
        "2",
    ] * 5
    assert set(labels) == set(images.FIGURES)
    assert sum("0,35" in s for s in labels["traces.png"]) == 6
    for name in labels:
        assert (dest / name).read_bytes().startswith(b"\x89PNG")
    scores[:, 1] = 0.7
    scores.tofile(maps["E6_rank"])
    with pytest.raises(ValueError, match="V/H"):
        images.render(row, tmp_path, dest, maps, winners, traces, settings)
