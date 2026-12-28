"""Regression tests for the D-stratum identity audit."""

import numpy as np
from local27 import R, read

from audit import FOLDER, run, separate
from extract import membership, seam_close
from legacy import match


def test_same_and_other_are_relative_to_origin():
    d = np.array([[2.0, 3.0], [3.0, 2.0], [2.0, 2.0], [3.0, 3.0]])
    np.testing.assert_array_equal(membership(d, 90), [0, 1, 2, 3])
    np.testing.assert_array_equal(membership(d, 91), [1, 0, 2, 3])


def test_seam_is_finite_and_uses_segment_interior():
    points = np.array(
        [[-5.0, 0.0, 0.0], [1.0, 4.0, 0.0], [7.0, 4.001, 0.0], [16.0, 0.0, 0.0]]
    )
    ends = np.array([[[0.0, 0.0, 0.0], [12.0, 0.0, 0.0]]])
    np.testing.assert_array_equal(seam_close(points, ends), [False, True, False, True])


def test_graph_does_not_bridge_missing_vertices():
    t = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
    assert len(np.unique(separate(t, [0, 4], 5))) == 2
    assert len(np.unique(separate(t, [0, 2, 4], 5))) == 1


def test_study_paired_counts_and_legacy():
    d = dict(np.load(FOLDER / "anchors.npz"))
    a = run(d)
    assert a == read(FOLDER / "audit.json")
    assert a["90"]["other"]["count"] == 1047
    assert a["90"]["none"]["count"] == 1721
    for n in ("90", "91"):
        assert (
            a[n]["all"]["A_assembly_changes"] == a[n]["all"]["C_assembly_changes"] == 0
        )
    old = match(d, dict(np.load(R / "code/refs/unresolved.npz")))
    assert old["xyz_turn_match"] == 1399
    assert old["90"]["none"]["exact"] == 1171


def test_witness_positions_on_both_e23_triangles():
    # Solve for the barycentric weights by Gram matrices, independently of the C++ ray test.
    with np.load(FOLDER / "witness.npz") as h:
        pair, xyz = h["pair"], h["xyz"]
    assert len(pair) == 712 and len(np.unique(pair, axis=0)) == 712
    for i, n in enumerate((90, 91)):
        z = np.load(R / f"code/refs/E23{n}.npz")
        p = z["p"][z["t"][pair[:, i]]]
        a = p[:, 1:] - p[:, :1]
        rhs = a @ (xyz - p[:, 0])[:, :, None]
        uv = np.linalg.solve(a @ a.swapaxes(1, 2), rhs)[:, :, 0]
        w = np.column_stack((1 - uv.sum(1), uv))
        assert w.min() > -1e-6
        assert np.max(np.abs((w[:, :, None] * p).sum(1) - xyz)) < 1e-6


def test_bridge_edges_are_distinct_and_link_opposite_categories():
    d = dict(np.load(FOLDER / "anchors.npz"))
    b = np.load(FOLDER / "bridge.npz")
    e = b["anchor_rows"]
    assert len(e) == len(np.unique(np.sort(e, axis=1), axis=0)) == 102
    assert (d["origin"][e] == 90).all()
    assert (membership(d["A"], 90)[e] == [0, 1]).all()
    np.testing.assert_array_equal(b["E23_vertices"], d["index"][e])
    np.testing.assert_array_equal(b["xyz"], d["xyz"][e])
    assert (np.abs(np.diff(b["row_col"], axis=1)).max((1, 2)) == 1).all()
    assert np.sum(b["min_ct"] < 80) == 5
