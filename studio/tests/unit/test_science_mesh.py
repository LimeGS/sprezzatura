"""Viewer data contracts: exact saved UV/CT correspondence, never new sampling."""

import hashlib
import json
import sqlite3

import numpy as np
import pytest
from PIL import Image


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chart(root, *, texture=True):

    directory = root / "flat"
    directory.mkdir(parents=True)
    vertices = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 2.0], [0.0, 1.0, 1.5]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    uv = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    name = "chart-000000001"
    np.savez(
        directory / (name + ".npz"),
        vertices=vertices,
        faces=faces,
        uv=uv,
        source_vertex_ids=np.arange(3),
        source_face_ids=np.array([1]),
    )
    exports = {}
    for suffix, points in ((".obj", vertices), ("-flat.obj", np.column_stack((uv, np.zeros(len(uv)))))):
        path = directory / (name + suffix)
        path.write_text(
            "".join("v %s %s %s\n" % tuple(row) for row in points)
            + "".join("vt %s %s\n" % tuple(row) for row in uv)
            + "f 1/1 2/2 3/3\n"
        )
        exports[path.name] = sha(path)
    if texture:
        Image.fromarray(np.full((130, 256, 4), [64, 64, 64, 255], dtype=np.uint8)).save(directory / (name + ".png"))
        exports[name + ".png"] = sha(directory / (name + ".png"))
    identity = dict(mesh="a" * 64, chart_faces=1024, algorithm="lscm-linked-charts-v2", ct_previews=texture)
    (directory / "IDENTITY.json").write_text(json.dumps(identity))
    with sqlite3.connect(directory / "atlas.sqlite") as db:
        db.execute("CREATE TABLE charts(name TEXT PRIMARY KEY,sha TEXT,faces INTEGER,quality TEXT,exports TEXT)")
        db.execute(
            "INSERT INTO charts VALUES(?,?,?,?,?)",
            (name, sha(directory / (name + ".npz")), 1, "{}", json.dumps(exports)),
        )
    return directory, name, vertices, faces, uv


def original(root):
    directory = root / "original"
    level = directory / "level-0000"
    level.mkdir(parents=True)
    world = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 2.0], [0.0, 1.0, 1.5]])
    np.savez(
        level / "map.npz",
        world=world,
        faces=np.array([[0, 1, 2]]),
        uv=np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]]),
        display=np.array([True]),
        scientific=np.array([True]),
    )
    Image.fromarray(np.array([[0, 60, 120, 180], [10, 70, 130, 190]], dtype="u1")).save(level / "image.png")
    Image.fromarray(np.array([[2, 0, 1, 3], [2, 2, 2, 2]], dtype="u1")).save(level / "mask.png")
    record = dict(
        identity=dict(mesh_sha256="a" * 64, level=0),
        files={p.name: sha(p) for p in level.iterdir()},
        rendering=dict(canvas=dict(width=4, height=2, pitch=1.0, u0=0.0, v_top=1.0)),
        coverage=dict(coverage_fraction=1.0),
        physical_acceptance=False,
    )
    (level / "LEVEL.json").write_text(json.dumps(record))
    (directory / "ORIGINAL.json").write_text(
        json.dumps(dict(level_receipt_sha256={"level-0000": sha(level / "LEVEL.json")}))
    )
    with sqlite3.connect(directory / "publications.sqlite") as db:
        db.execute("CREATE TABLE levels(name TEXT PRIMARY KEY,receipt_sha TEXT,pending TEXT)")
        db.execute("INSERT INTO levels VALUES(?,?,?)", ("level-0000", sha(level / "LEVEL.json"), ".unused"))
    return level


def test_linked_chart_keeps_faces_and_uses_pixel_centres_not_raw_uv(tmp_path):
    directory, name, vertices, faces, _ = chart(tmp_path)
    from studio_science.mesh import load_chart

    model = load_chart(tmp_path, directory / (name + ".obj"))
    np.testing.assert_array_equal(model["positions"], vertices)
    np.testing.assert_array_equal(model["indices"], faces)
    np.testing.assert_allclose(
        model["texcoords"], [[1.5 / 256, 1.5 / 130], [254.5 / 256, 1.5 / 130], [1.5 / 256, 128 / 130]]
    )
    assert model["texture"].size == (256, 130)


def test_unrelated_same_name_texture_is_never_admitted(tmp_path):
    directory, name, *_ = chart(tmp_path, texture=False)
    Image.new("RGBA", (256, 130)).save(directory / (name + ".png"))
    from studio_science.mesh import load_chart

    model = load_chart(tmp_path, directory / (name + ".obj"))
    assert model.get("texture") is None


@pytest.mark.parametrize("member", ["obj", "npz", "png"])
def test_changed_chart_member_fails_binding(tmp_path, member):
    directory, name, *_ = chart(tmp_path)
    path = directory / (name + "." + member)
    path.write_bytes(path.read_bytes() + b"changed")
    from studio_science.mesh import load_chart

    with pytest.raises(ValueError):
        load_chart(tmp_path, directory / (name + ".obj"))


def test_original_mask_observed_zero_is_black_but_unknown_and_ambiguous_are_not_observed(tmp_path):
    level = original(tmp_path)
    from studio_science.mesh import load_original

    model = load_original(tmp_path, level / "map.npz")
    rgba = np.asarray(model["texture"])
    np.testing.assert_array_equal(rgba[0, :, 3], [255, 0, 0, 0])
    np.testing.assert_array_equal(rgba[0, 0], [0, 0, 0, 255])
    np.testing.assert_allclose(model["texcoords"], [[0.125, 0.75], [0.625, 0.75], [0.125, 0.25]])
    assert len(model["indices"]) == 1


def test_npz_object_arrays_and_zip_budget_fail_before_loading(tmp_path):
    from studio_science.mesh import arrays

    path = tmp_path / "bad.npz"
    np.savez(path, uv=np.array([object()], dtype=object))
    with pytest.raises(ValueError):
        arrays(path)
    np.savez_compressed(path, uv=np.zeros((100, 2)))
    with pytest.raises(ValueError):
        arrays(path, limit=10)


def test_native_surface_reuses_saved_uv_and_ct_without_resampling(tmp_path):
    import os
    import subprocess

    from studio_science.mesh import load_surface, pack

    demo = tmp_path / "demo"
    executable = os.environ["STUDIO_TEST_ENGINE"]
    subprocess.run([executable, "demo", "--output", demo], check=True, timeout=30)
    subprocess.run([executable, "verify", "--output", demo / "run"], check=True, timeout=30)
    target = tmp_path / "export"
    target.mkdir()
    raw = (demo / "run/flatten/data/uv.obj").read_bytes()
    lines = raw.decode().splitlines()
    points = np.array([line.split()[1:] for line in lines if line.startswith("v ")], float)
    uv = np.array([line.split()[1:] for line in lines if line.startswith("vt ")], float)
    faces = np.array([[int(t.split("/")[0]) - 1 for t in line.split()[1:]] for line in lines if line.startswith("f ")])
    # Exercise the stored publication format with the actual engine's UVs and centre CT layer.
    (target / "surface.obj").write_text("\n".join(line for line in lines if not line.startswith("vt ")) + "\n")
    np.savez(target / "surface.npz", vertices_xyz=points, faces=faces)
    np.savez(target / "uv.npz", uv=uv, faces=faces)
    mask = np.load(demo / "run/flatten/data/mask.npy")
    np.savez(target / "grid.npz", valid=mask, pitch=1.0, uv_origin=uv.min(axis=0))
    with Image.open(demo / "run/render/data/tifxyz/layers/0001.tif") as image:
        image.convert("RGBA").save(target / "ct_preview.png")
    receipt = dict(
        schema="winding.surface-export.v1",
        status="EXPORTED_UNCERTIFIED",
        projection={"status": "PASS"},
        preview=True,
        artifacts={p.name: {"sha256": sha(p)} for p in target.iterdir()},
    )
    (target / "receipt.json").write_text(json.dumps(receipt))
    before = {p: sha(p) for p in target.iterdir() if p.is_file()}
    model = load_surface(tmp_path, target / "surface.obj")
    assert model["texture"].mode == "RGBA"
    with np.load(target / "surface.npz") as saved:
        np.testing.assert_array_equal(model["positions"], saved["vertices_xyz"])
        np.testing.assert_array_equal(model["indices"], saved["faces"])
    packed = pack(model)
    length = int.from_bytes(packed[:4], "little")
    header = json.loads(packed[4 : 4 + length])
    assert header["faces"] == len(model["indices"])
    assert "flat" in header["arrays"] and "texcoords" in header["arrays"]
    assert before == {p: sha(p) for p in before}


def test_pack_admits_memory_before_scanning_or_allocating_geometry():
    from studio_science.mesh import pack

    class Unadmitted(np.ndarray):
        def min(self, *args, **kwargs):
            raise AssertionError("Input scanned before budget admission")

    positions = np.broadcast_to(np.array([[0.0, 1.0, 2.0]]), (12_000_000, 3)).view(Unadmitted)
    with pytest.raises(ValueError, match="512MiB"):
        pack(dict(positions=positions, indices=np.array([[0, 1, 2]])))


def test_texture_decompression_bomb_header_is_a_controlled_rejection(tmp_path):
    import struct
    import zlib

    from studio_science.mesh import picture

    path = tmp_path / "huge.png"
    Image.new("RGBA", (1, 1)).save(path)
    raw = bytearray(path.read_bytes())
    raw[16:24] = struct.pack(">II", 1_000_000, 1_000_000)
    raw[29:33] = struct.pack(">I", zlib.crc32(raw[12:29]))
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        picture(path)


def test_publication_budget_is_aggregate_and_checked_before_array_decode(tmp_path, monkeypatch):
    from studio_science import mesh as fmt

    directory, name, *_ = chart(tmp_path)
    monkeypatch.setattr(fmt, "WORKING", 100)

    def unexpected(*args, **kwargs):
        raise AssertionError("Decoded arrays before aggregate admission")

    monkeypatch.setattr(fmt, "arrays", unexpected)
    with pytest.raises(ValueError, match="512MiB"):
        fmt.load_chart(tmp_path, directory / (name + ".obj"))


def test_checksum_consistent_but_wrong_obj_topology_is_rejected(tmp_path):
    from studio_science.mesh import load_chart

    directory, name, *_ = chart(tmp_path)
    path = directory / (name + ".obj")
    path.write_text(path.read_text().replace("f 1/1 2/2 3/3", "f 1/1 3/3 2/2"))
    with sqlite3.connect(directory / "atlas.sqlite") as db:
        exports = json.loads(db.execute("SELECT exports FROM charts").fetchone()[0])
        exports[path.name] = sha(path)
        db.execute("UPDATE charts SET exports=?", (json.dumps(exports),))
    with pytest.raises(ValueError, match="topology"):
        load_chart(tmp_path, path)
