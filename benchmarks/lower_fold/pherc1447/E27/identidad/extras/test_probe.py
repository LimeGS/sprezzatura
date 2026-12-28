import numpy as np

from probe import boundaries, nearest, root


def test_coincident_edges():
    p = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ]
    )
    t = np.array([[0, 1, 2], [4, 3, 5]])
    paired, unpaired = boundaries(p, t)
    assert len(paired) == 2 and len(unpaired) == 4
    q = np.array([[0.5, 0.5, 0.0]])
    np.testing.assert_allclose(nearest(q, paired), [0])
    np.testing.assert_allclose(nearest(q, unpaired), [0.5])


def test_multiple_root_and_miss():
    x = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    v = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    k, t = root(
        x, v, lambda p: (p[..., 0] - 1.1) * (p[..., 0] + 2.2) + (1.0 - p[..., 1]) * 5
    )
    np.testing.assert_array_equal(k, [2, 0])
    assert np.isnan(t[1])
    np.testing.assert_allclose(t[0], 1.1)
