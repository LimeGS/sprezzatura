"""Regression checks on small meshes, archived witnesses and interrupted writes."""

import numpy as np
import pytest

import checkpoint
from components27 import connectivity
from develop import metric, unfold
from local27 import BASE, read
from render27 import grid, independent
from topology import collisions, dual, export, load_obj, pack, split, texcoords


def test_contact_and_subpixel():
    a = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    touch = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    assert len(collisions([a, touch])) == 0
    assert len(collisions([a, a + [1.0, 0.0]])) == 0
    # Positive sliver one representable step below 1.0.
    overlap = touch.copy()
    overlap[0, 0] = np.nextafter(1.0, 0.0)
    assert len(collisions([a, overlap])) == 1
    assert len(collisions([a, a[::-1]])) == 1
    assert len(collisions([a, a * 0.02 + 0.213])) == 1
    with pytest.raises(ValueError):
        collisions([a * 0])


def test_faces_and_preimages(tmp_path):
    t = np.array([[0, 1, 2], [3, 4, 5]], "i4")
    uv = np.array([[0.01, 0.01], [2, 0.01], [0.01, 2]] * 2)
    p = np.column_stack((uv, [0, 0, 0, 300, 300, 300]))
    normal = np.tile([0.0, 0.0, 1.0], (6, 1))
    tri = uv[t]
    labels, cut, stats = split(t, p, tri, collisions(tri))
    assert len(cut) == 0 and stats["components"] == 2
    off, size = pack(tri, labels)
    vt, ft = texcoords(t, uv, labels, off, size)
    saved = export(tmp_path, p, t, normal, vt, ft)
    q, j, *_ = load_obj(tmp_path / "atlas.obj")
    assert np.array_equal(q, p) and np.array_equal(j, t)
    xy, ids, w = grid(saved * size - 0.5)
    assert len(np.unique(xy, axis=0)) == 2 and np.allclose(w.sum(1), 1)
    assert np.array_equal(ids, [0, 1])


def test_dual_nonmanifold_rejected():
    with pytest.raises(ValueError):
        dual(np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], "i4"))


def test_seam_and_disconnected_labels():
    p = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]], float
    )
    t = np.array([[0, 1, 2], [3, 4, 5]], "i4")
    twins = np.array([[[1, 2], [3, 4]]])
    uv, labels, _, report = unfold(p, t, twins)
    assert metric(p, t, uv)["peak"] < 1e-12 and report["twin_joined"] == 1
    assert labels[0] == labels[1] and connectivity(p, t, labels)["components"] == 2
    with pytest.raises(ValueError):
        unfold(p, t, twins[:, ::-1, ::-1] * 0)


def test_ct_trilinear():
    z, y, x = np.indices((8, 8, 8))
    ct = (x + 2 * y + 4 * z).astype("u1")
    assert independent(ct, np.array([[1.5, 2.25, 3.0]]), np.array([18.0])) < 1e-12
    with pytest.raises(ValueError):
        independent(ct, np.array([[3.0, 2.25, 1.5]]), np.array([18.0]))


def test_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "BASE", tmp_path)
    dst = tmp_path / "jobs" / "one"

    def partial():
        dst.mkdir()
        (dst / "result").write_text("partial")
        raise RuntimeError

    def run():
        dst.mkdir()
        (dst / "result").write_text("ok")

    with pytest.raises(RuntimeError):
        checkpoint.atomic_task(dst, ["a"], partial)
    assert checkpoint.atomic_task(dst, ["a"], run)
    assert not checkpoint.atomic_task(dst, ["a"], run)
    (dst / "result").write_text("bad")
    assert checkpoint.atomic_task(dst, ["a"], run)
    assert checkpoint.atomic_task(dst, ["b"], run)
    assert len(list((dst.parent / ".interrupted").iterdir())) == 3
    (tmp_path / "MANIFEST.sha256").touch()
    with pytest.raises(ValueError):
        checkpoint.atomic_task(dst, ["b"], run)


def test_witness():
    initial = BASE / "results/b_0169_0009_0005-CD-90"
    if not initial.exists():
        pytest.skip("requires the completed E27 pilot")
    r = read(initial / "report.json")
    assert r["pairs"] == 140786 and r["pairs_after"] == 0 and r["faces"] == 203770
    a, b, c = read(initial / "witness.json")
    assert a["before"] == c["before"] and b["chart"] == c["chart"] != a["chart"]
    assert np.linalg.norm(np.subtract(b["xyz"], a["xyz"])) > 297
    assert np.linalg.norm(np.subtract(b["xyz"], c["xyz"])) < 0.8
    assert len({tuple(i["after"]) for i in (a, b, c)}) == 3


def test_exclusive_verification_modes():
    from verify27 import parse

    assert not any(vars(parse([])).values())
    assert parse(["--geometry"]).geometry and parse(["--native"]).native
    with pytest.raises(SystemExit) as err:
        parse(["--native", "--geometry"])
    assert err.value.code == 2


def test_checkpoint_rejects_bad_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "BASE", tmp_path)
    dst = tmp_path / "jobs" / "one"
    assert checkpoint.atomic_task(dst, ["recipe"], lambda: dst.write_text("ok"))
    checkpoint.checkpoint_path(dst).write_text("{")
    assert not checkpoint.valid(dst, ["recipe"])
    assert checkpoint.atomic_task(dst, ["recipe"], lambda: dst.write_text("new"))
    assert dst.read_text() == "new"
