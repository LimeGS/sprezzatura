"""Basic regression meshes."""

import numpy as np
from develop import metric
from topology import collisions

from patches import invalid, refine
from weighted import adjust


def test_bent_quads():
    # A right angle between tangent planes, shared edge stored twice.
    p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 1]])
    t = np.array([[0, 1, 2], [3, 4, 5]], "i4")
    twins = np.array([[[0, 1], [3, 4]]])
    saved = p.copy()
    uv, labels, _, report = refine(p, t, twins)
    assert np.array_equal(p, saved) and report["twin_joined"] == 1
    assert labels.tolist() == [0, 0] and metric(p, t, uv)["peak"] < 1.0e-10
    assert not len(collisions(uv))


def test_flips_and_tolerance():
    p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    t = np.array([[0, 1, 2]], "i4")
    for y, bad in [
        (-1.0, True),
        (0.5, True),
        (1.0, False),
        (1.25, False),
        (1.2501, True),
    ]:
        uv = np.array([[0, 1, 1j * y]])
        mask, count = invalid(p, t, uv)
        assert bool(mask[0]) == bad and count == (y < 0)
    clean, changed = adjust(p, t, np.full(3, -1, "i4"))
    assert not changed and np.allclose(clean, [[0, 1, 1j]])


def test_repeated_projection_separate_sheets():
    p = np.array(
        [
            [1.0, 1, 1],
            [2.0, 1, 1],
            [1.0, 2.0, 1],
            [1.0, 1.0, 15],
            [2.0, 1, 15],
            [1.0, 2.0, 15],
        ]
    )
    t = np.array([[0, 1, 2], [3, 4, 5]], "i4")
    saved = t.copy()
    twins = np.empty((0, 2, 2), "i4")
    uv, labels, _, stats = refine(p, t, twins)
    assert labels[0] != labels[1] and np.array_equal(t, saved)
    assert stats["cuts"] == 0 and not len(collisions(uv))
