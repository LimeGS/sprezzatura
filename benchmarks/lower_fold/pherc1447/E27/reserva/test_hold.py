"""Small deterministic geometric checks, independent of CT and the native solver."""

import numpy as np

from hold import basis, comparison, hits, orient, tangents


def test_overlap_and_barycentric_recovery():
    a = [[0, 0], [2, 0], [0, 2]]
    b = [[1, 0], [3, 0], [1, 2]]
    corners = np.array([a, b], float)
    points = np.array([[0.2, 0.2], [1.5, 0.1], [1.5, 0.5], [2.5, 0.1], [3.0, 1]])
    n, i, w = hits(corners, points)
    np.testing.assert_array_equal(n, [1, 2, 2, 1, 0])
    j = n == 1
    mapped = np.einsum("ni,nij->nj", w[j], corners[i[j]])
    np.testing.assert_allclose(mapped, points[j])
    target = corners @ np.array([[1.0, -0.3], [0.2, 1.1]]) + [50.0, 20.0]
    jacs = basis(target) @ np.linalg.inv(basis(corners))
    np.testing.assert_allclose(jacs[0], [[1, 0.2], [-0.3, 1.1]])


def test_rigid_rotation_no_gain_and_anisotropy_detected():
    ix, iy = np.meshgrid(np.arange(16), np.arange(16))
    image = np.array([iy - 0.3 * ix, iy + 0.3 * ix] * 5 + [np.zeros_like(ix)], float)
    tangent, weight, valid = tangents(image)
    assert valid.tolist() == [True] * 10 + [False]
    t, w = tangent[valid], weight[valid]
    xy = np.column_stack([np.arange(10) * 64, np.zeros(10, int)])
    c, s = np.cos(0.45), np.sin(0.45)
    base = orient(t, w, np.eye(2))
    turned = orient(t, w, np.array([[c, -s], [s, c]]))
    adjusted = orient(t, w, np.diag([1.0, 0.3]))
    rotation = comparison(np.column_stack((base, turned)), xy)
    assert abs(rotation["delta"]) < 1e-12
    assert max(abs(x) for x in rotation["interval"]) < 1e-12
    # A non-isometric deformation can improve concentration. This illustrates
    # why orientation alone is insufficient evidence for a flattening change.
    changed = comparison(np.column_stack((base, adjusted)), xy)
    assert changed["delta"] > 0.4 and changed["interval"][0] > 0
