"""Reject false alignments and verify the two real patch readers."""

import numpy as np
import pytest
from build_band import locate
from reference import SITES

from arap_read import oriented, reader


def test_reject_false_twin():
    m = {
        "tri": np.array([[0, 1, 2], [3, 4, 5]]),
        "xyz_vox": np.array(
            [[0, 0, 0], [1, 1, 1], [0, 1, 0], [1, 1, 1], [0, 0, 0], [1, 0, 0]], float
        ),
    }
    paired = np.array([[0, 3]])
    assert np.array_equal(oriented(m, paired)[0], m["xyz_vox"][:2])
    m["xyz_vox"][3, 1] = np.nextafter(1.0, 0.0)
    with pytest.raises(ValueError, match="edge XYZ"):
        oriented(m, paired)


@pytest.mark.parametrize("tag", ["AB90", "AB91"])
def test_explicit_seams(tag):
    eng = reader(tag)
    first, corners, _ = locate(eng.mesh)
    assert np.array_equal(eng.patch["face"], first)
    assert np.array_equal(eng.patch["corners"], corners)
    x = eng.edge(np.arange(len(first))[:, None, None], np.array([0, 1])[:, None], SITES)
    assert (x["ct_fraction"] == 1).all()
    assert np.array_equal(x["value"][:, 0], x["value"][:, 1])
    assert np.array_equal(x["xyz_vox"][:, 0], x["xyz_vox"][:, 1])
    n = int(np.flatnonzero(eng.patch["is_new"])[0])
    y = eng.cut("chart", n, [0, 1], 0.5)
    assert np.isfinite(y["value"]).all() and y["value"][0] == y["value"][1]


@pytest.mark.parametrize("tag,n", [("AB90", 2813), ("AB91", 2181)])
def test_patch_metadata(tag, n):
    from reference import E

    eng = reader(tag)
    with np.load(E / "parches" / tag / "metric.npz") as z:
        assert np.array_equal(z["labels"], eng.mesh["labels"])
        assert np.array_equal(z["uv_px"], eng.mesh["uv_px"])
    assert "shift_xy" not in eng.mesh
    labels = eng.mesh["labels"]
    assert len(np.unique(labels)) == n
    cuts = eng.patch["chart_halfedge_ids"] // 3
    assert (labels[cuts[:, 0]] != labels[cuts[:, 1]]).all()
