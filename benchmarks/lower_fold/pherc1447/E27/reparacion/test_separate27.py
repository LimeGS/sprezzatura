"""Regression and boundary checks for the private E27 proposal."""

import numpy as np
from campaign import digest, read

from assembled27 import BASE, S, open_edges
from separate27 import clearance, options


def test_margins_and_contact():
    a = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    b = np.array([[0.5, 0.5, -0.2], [0.5, 0.5, 0.15], [1.0, 1.5, 0.1]])
    assert clearance(a, b) < 0
    move = options(a, b, 0.002)[0]
    assert clearance(a + move[:3], b + move[3:]) >= 0.002 - 1e-12
    assert clearance(a, a) == 0
    np.testing.assert_allclose(clearance(a, a + [0, 0, 0.1]), 0.1)


def test_freeze_original_boundary():
    tri = np.array([[0, 1, 2], [2, 1, 3]], dtype="i4")
    assert sorted(map(tuple, open_edges(tri).tolist())) == [
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 3),
    ]


def test_observations():
    baseline = read(BASE / "baseline.json")
    assert all(
        baseline[str(n)]["sha"] == digest(S / f"stitch-AB{n}.npz") for n in (90, 91)
    )
    seam = dict(np.load(S / "stitch-AB90.npz"))
    for patch, record in [
        ("patch90.npz", "audit.json"),
        ("margin-0.002.npz", "sensitivity-audit.json"),
    ]:
        z = dict(np.load(BASE / patch))
        d = read(BASE / record)
        assert d["sha256"] == digest(BASE / patch)
        assert d["faces"] == baseline["90"]["count"] == 870542
        assert (
            d["changed_faces"] == 12 and d["before90"]["without_common_vertices"] == 1
        )
        assert (
            not d["after90"]["ids"] and not d["unchanged91"]["ids"] and not d["between"]
        )
        assert set(d["vertices"]) == {319507, 319516}
        assert not np.intersect1d(seam["twin_edges"], z["indices"]).size
        assert not np.intersect1d(seam["indices"], z["indices"]).size
        assert 0 < d["max_shift_vox"] < 0.006
        assert d["after"]["rms_stretch"] < d["before"]["rms_stretch"]
    pixels = read(BASE / "pixels.json")
    assert pixels["affected_samples"] == 3
    assert all(pixels[k]["rounded_changes"] == 0 for k in ("primary", "sensitivity"))
    sweep = read(BASE / "sensitivity.json")
    assert sweep["0.001"]["f32_vox"]["directed_hits"] > 0
    assert all(sweep["0.002"]["f32_" + k]["directed_hits"] == 0 for k in ("vox", "um"))
