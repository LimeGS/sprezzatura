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


def surface(root, *, texture=True):
    directory = root / "surfaces" / "surf-0001"
    directory.mkdir(parents=True)
    vertices = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 2.0], [0.0, 1.0, 1.5]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    uv = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    (directory / "surface.obj").write_text("".join("v %s %s %s\n" % tuple(row) for row in vertices) + "f 1 2 3\n")
    np.savez(directory / "surface.npz", vertices_xyz=vertices, faces=faces)
    np.savez(directory / "uv.npz", uv=uv, faces=faces)
    np.savez(directory / "grid.npz", valid=np.ones((4, 8), dtype=bool), pitch=1.0, uv_origin=np.array([0.0, 0.0]))
    if texture:
        Image.fromarray(np.full((4, 8, 4), [32, 96, 160, 255], dtype=np.uint8)).save(directory / "ct_preview.png")
    receipt = dict(
        schema="winding.surface-export.v1",
        status="EXPORTED_UNCERTIFIED",
        projection={"status": "PASS"},
        preview=texture,
        artifacts={p.name: {"sha256": sha(p)} for p in directory.iterdir()},
    )
    (directory / "receipt.json").write_text(json.dumps(receipt))
    return directory


def test_verify_obj_accepts_valid_formats_and_rejects_mismatches():
    from studio_science.mesh import verify_obj

    positions = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 2.0], [0.0, 1.0, 1.5]])
    flat = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    indices = np.array([[0, 1, 2]], dtype=np.int64)
    model = dict(positions=positions, flat=flat, indices=indices)
    v_block = "".join(f"v {x} {y} {z}\n" for x, y, z in positions)
    vt_block = "".join(f"vt {u} {v}\n" for u, v in flat)

    # Valid face formats, comments, blank lines, and within-tolerance coordinates.
    for face_line in ("f 1/1 2/2 3/3\n", "f 1 2 3\n", "f 1/1/1 2/2/2 3/3/3\n", "f 1//1 2//2 3//3\n", "f 1/ 2/ 3/\n"):
        raw = ("# comment\n\n" + v_block + vt_block + "vn 0 0 1\n" + face_line).encode()
        verify_obj(raw, model)
    verify_obj((v_block + "f 1 2 3\n").encode(), dict(positions=positions, indices=indices))
    perturbed = positions.copy()
    perturbed[0, 0] += 5e-11
    verify_obj(("".join(f"v {x} {y} {z}\n" for x, y, z in perturbed) + "f 1 2 3\n").encode(), model)

    # Coordinate mismatch outside tolerance.
    bad_pos = positions.copy()
    bad_pos[1, 2] += 1e-8
    with pytest.raises(ValueError, match="coordinates"):
        verify_obj(("".join(f"v {x} {y} {z}\n" for x, y, z in bad_pos) + "f 1 2 3\n").encode(), model)

    # Malformed float and inconsistent column counts across lines.
    with pytest.raises(ValueError, match="coordinates"):
        verify_obj(b"v 0 0 1\nv 2 bad 2\nv 0 1 1.5\nf 1 2 3\n", model)
    with pytest.raises(ValueError, match="coordinates"):
        verify_obj(b"v 0 0\nv 2 0 2 9\nv 0 1 1.5\nf 1 2 3\n", model)

    # VT coordinate mismatch.
    with pytest.raises(ValueError, match="coordinates"):
        verify_obj((v_block + "vt 0 0\nvt 2 0.5\nvt 0 1\nf 1/1 2/2 3/3\n").encode(), model)

    # Topology mismatches across fast and fallback paths.
    for bad_face in ("f 1/1 3/3 2/2\n", "f 1 3 2\n", "f 1/1/1 3/3/3 2/2/2\n", "f 1//1 3//3 2//2\n", "f 1/ 3/ 2/\n"):
        with pytest.raises(ValueError, match="topology"):
            verify_obj((v_block + vt_block + bad_face).encode(), model)

    # UV index mismatches.
    for bad_uv in ("f 1/2 2/2 3/3\n", "f 1/2/1 2/2/2 3/3/3\n", "f 1/2 2 3\n"):
        with pytest.raises(ValueError, match="UV indices"):
            verify_obj((v_block + vt_block + bad_uv).encode(), model)

    # Incomplete and extra counts.
    with pytest.raises(ValueError, match="Incomplete OBJ correspondence"):
        verify_obj(b"v 0 0 1\nv 2 0 2\nf 1 2 3\n", model)
    with pytest.raises(ValueError, match="Incomplete OBJ correspondence"):
        verify_obj((v_block + "v 0 0 0\nf 1 2 3\n").encode(), model)
    with pytest.raises(ValueError, match="Incomplete OBJ correspondence"):
        verify_obj(v_block.encode(), model)
    with pytest.raises(ValueError, match="Incomplete OBJ texture coordinates"):
        verify_obj((v_block + "vt 0 0\nf 1 2 3\n").encode(), model)


def test_render_texture_skips_arrays_and_verify_obj_for_all_families(tmp_path, monkeypatch):
    import io

    from studio_science import mesh as fmt

    chart_dir, chart_name, *_ = chart(tmp_path / "c")
    surface_dir = surface(tmp_path / "s")
    original_level = original(tmp_path / "o")

    def forbidden(*args, **kwargs):
        raise AssertionError("Texture render must not load geometry arrays or verify OBJ")

    monkeypatch.setattr(fmt, "arrays", forbidden)
    monkeypatch.setattr(fmt, "verify_obj", forbidden)

    chart_raw, chart_media = fmt.render(str(tmp_path / "c"), str(chart_dir / (chart_name + ".obj")), "chart", "texture")
    assert chart_media == "image/png"
    assert chart_raw == (chart_dir / (chart_name + ".png")).read_bytes()

    surf_raw, surf_media = fmt.render(str(tmp_path / "s"), str(surface_dir / "surface.obj"), "surface", "texture")
    assert surf_media == "image/png"
    assert surf_raw == (surface_dir / "ct_preview.png").read_bytes()

    orig_raw, orig_media = fmt.render(str(tmp_path / "o"), str(original_level / "map.npz"), "original", "texture")
    assert orig_media == "image/png"
    with Image.open(io.BytesIO(orig_raw)) as decoded:
        rgba = np.asarray(decoded.convert("RGBA"))
    np.testing.assert_array_equal(rgba[0, :, 3], [255, 0, 0, 0])
    np.testing.assert_array_equal(rgba[0, 0], [0, 0, 0, 255])

    # Tampering with PNG fails checksum verification on texture-only path.
    (chart_dir / (chart_name + ".png")).write_bytes(chart_raw + b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        fmt.render(str(tmp_path / "c"), str(chart_dir / (chart_name + ".obj")), "chart", "texture")


def test_describe_batch_reuses_sqlite_preserves_order_and_isolates_errors(tmp_path, monkeypatch):
    from studio_science import mesh as fmt

    # Create a multi-chart directory sharing one atlas.sqlite and a multi-level original sharing publications.sqlite.
    flat_dir = tmp_path / "flat"
    flat_dir.mkdir(parents=True)
    vertices = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 2.0], [0.0, 1.0, 1.5]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    uv = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    (flat_dir / "IDENTITY.json").write_text(
        json.dumps(dict(mesh="a" * 64, chart_faces=1024, algorithm="lscm-linked-charts-v2", ct_previews=True))
    )
    chart_paths = []
    with sqlite3.connect(flat_dir / "atlas.sqlite") as db:
        db.execute("CREATE TABLE charts(name TEXT PRIMARY KEY,sha TEXT,faces INTEGER,quality TEXT,exports TEXT)")
        for idx in range(3):
            name = f"chart-{idx:09d}"
            np.savez(flat_dir / f"{name}.npz", vertices=vertices, faces=faces, uv=uv)
            exports = {}
            for suffix in (".obj", "-flat.obj"):
                p = flat_dir / f"{name}{suffix}"
                p.write_text("v 0 0 1\nv 2 0 2\nv 0 1 1.5\nf 1 2 3\n")
                exports[p.name] = sha(p)
            png = flat_dir / f"{name}.png"
            Image.fromarray(np.full((16, 16, 4), 64, dtype=np.uint8)).save(png)
            exports[png.name] = sha(png)
            db.execute(
                "INSERT INTO charts VALUES(?,?,?,?,?)",
                (name, sha(flat_dir / f"{name}.npz"), 1, "{}", json.dumps(exports)),
            )
            chart_paths.append(flat_dir / f"{name}.obj")
    # Remove texture from chart 1 to verify per-item texture_error matches single describe.
    (flat_dir / "chart-000000001.png").unlink()

    orig_dir = tmp_path / "original"
    orig_paths = []
    level_hashes = {}
    for idx in range(2):
        lvl_name = f"level-{idx:04d}"
        lvl = orig_dir / lvl_name
        lvl.mkdir(parents=True)
        np.savez(lvl / "map.npz", world=vertices, faces=faces, uv=uv)
        Image.fromarray(np.full((4, 4), 120, dtype="u1")).save(lvl / "image.png")
        Image.fromarray(np.full((4, 4), 2, dtype="u1")).save(lvl / "mask.png")
        rec = dict(
            identity=dict(mesh_sha256="a" * 64, level=idx),
            files={p.name: sha(p) for p in lvl.iterdir()},
            rendering=dict(canvas=dict(width=4, height=4, pitch=1.0, u0=0.0, v_top=1.0)),
            coverage=dict(coverage_fraction=1.0),
        )
        (lvl / "LEVEL.json").write_text(json.dumps(rec))
        level_hashes[lvl_name] = sha(lvl / "LEVEL.json")
        orig_paths.append(lvl / "map.npz")
    (orig_dir / "ORIGINAL.json").write_text(json.dumps({"level_receipt_sha256": level_hashes}))
    with sqlite3.connect(orig_dir / "publications.sqlite") as db:
        db.execute("CREATE TABLE levels(name TEXT PRIMARY KEY,receipt_sha TEXT,pending TEXT)")
        for lvl_name, digest in level_hashes.items():
            db.execute("INSERT INTO levels VALUES(?,?,?)", (lvl_name, digest, ".unused"))

    # Add an unsafe symlinked surface that raises ScienceError in single describe.
    real_surf_root = tmp_path / "real_surf"
    surf_dir = surface(real_surf_root)
    linked_surf = tmp_path / "linked_surf"
    linked_surf.symlink_to(real_surf_root)
    unsafe_path = linked_surf / "surfaces" / surf_dir.name / "surface.obj"

    batch_paths = [
        str(chart_paths[0]),
        str(unsafe_path),
        str(chart_paths[1]),
        str(orig_paths[0]),
        str(chart_paths[2]),
        str(orig_paths[1]),
    ]

    connect_calls: list[str] = []
    real_connect = sqlite3.connect

    def tracked_connect(target, *args, **kwargs):
        connect_calls.append(str(target))
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr(fmt.sqlite3, "connect", tracked_connect)
    results = fmt.describe_batch(str(tmp_path), batch_paths, uncommitted_ok=True)
    monkeypatch.undo()

    # Each catalog database is opened once across all items in its directory.
    assert len(connect_calls) == 2
    assert any("atlas.sqlite" in call for call in connect_calls)
    assert any("publications.sqlite" in call for call in connect_calls)

    assert len(results) == len(batch_paths)
    assert results[1] is None  # Unsafe symlink entry isolated without failing the batch.
    for idx, p in enumerate(batch_paths):
        if idx == 1:
            continue
        assert results[idx] == fmt.describe(str(tmp_path), p, uncommitted_ok=True)

    # Empty list returns empty list; >100 items or non-list is rejected.
    assert fmt.describe_batch(str(tmp_path), []) == []
    with pytest.raises(ValueError, match="100"):
        fmt.describe_batch(str(tmp_path), [str(chart_paths[0])] * 101)
    with pytest.raises(ValueError, match="list"):
        fmt.describe_batch(str(tmp_path), str(chart_paths[0]))  # type: ignore[arg-type]


def test_native_uv_obj_and_tifxyz_describe_and_render(tmp_path):
    import io

    from studio_science import mesh as fmt

    prod = tmp_path / "product"
    (prod / "flatten" / "data").mkdir(parents=True)
    (prod / "mesh" / "data").mkdir(parents=True)
    layers = prod / "render" / "data" / "tifxyz" / "layers"
    layers.mkdir(parents=True)

    uv_obj = prod / "flatten" / "data" / "uv.obj"
    uv_obj.write_text("v 0 0 1\nv 2 0 2\nv 0 1 1.5\nvt 0.0 0.0\nvt 1.0 0.0\nvt 0.0 1.0\nf 1/1 2/2 3/3\n")
    mesh_obj = prod / "mesh" / "data" / "mesh.obj"
    mesh_obj.write_text("v 0 0 1\nv 2 0 2\nv 0 1 1.5\nf 1 2 3\n")

    ct_arr = np.array(
        [[10.0, 20.0, 30.0, 40.0], [50.0, 60.0, 70.0, 80.0], [90.0, 100.0, 110.0, 120.0], [130.0, 140.0, 150.0, 160.0]],
        dtype=np.float32,
    )
    mask_arr = np.array(
        [[255, 255, 0, 0], [255, 255, 255, 0], [0, 255, 255, 255], [0, 0, 255, 255]],
        dtype=np.uint8,
    )
    ct_tif = layers / "0000.tif"
    mask_tif = layers / "0000-mask.tif"
    Image.fromarray(ct_arr, mode="F").save(ct_tif, format="TIFF")
    Image.fromarray(mask_arr, mode="L").save(mask_tif, format="TIFF")
    meta_json = prod / "render" / "data" / "tifxyz" / "meta.json"
    meta_json.write_text(json.dumps({"shape_yx": [4, 4], "depth_offsets_um": [0.0]}))

    checksums = {
        "flatten/data/uv.obj": sha(uv_obj),
        "mesh/data/mesh.obj": sha(mesh_obj),
        "render/data/tifxyz/meta.json": sha(meta_json),
        "render/data/tifxyz/layers/0000.tif": sha(ct_tif),
        "render/data/tifxyz/layers/0000-mask.tif": sha(mask_tif),
    }

    # 1. Native uv.obj with sibling CT tifxyz
    info = fmt.describe(str(prod), str(uv_obj), native_checksums=checksums)
    assert info["family"] == "native"
    assert info["format"] == "packed"
    assert info["flat"] is True
    assert info["textured"] is True
    assert info["texture"] == {"width": 4, "height": 4}
    assert info["texture_error"] is None

    geom_raw, geom_media = fmt.render(
        str(prod),
        str(uv_obj),
        "native",
        "geometry",
        texture_size=[info["texture"]["width"], info["texture"]["height"]],
        native_checksums=checksums,
    )
    assert geom_media == "application/octet-stream"
    header_len = int.from_bytes(geom_raw[:4], "little")
    header = json.loads(geom_raw[4 : 4 + header_len].decode("utf-8"))
    assert header["vertices"] == 3
    assert header["faces"] == 1
    assert "flat" in header["arrays"]
    assert "texcoords" in header["arrays"]

    tex_raw, tex_media = fmt.render(str(prod), str(uv_obj), "native", "texture", native_checksums=checksums)
    assert tex_media == "image/png"
    with Image.open(io.BytesIO(tex_raw)) as decoded:
        rgba = np.asarray(decoded.convert("RGBA"))
    assert rgba.shape == (4, 4, 4)
    np.testing.assert_array_equal(rgba[0, :, 3], [255, 255, 0, 0])

    # 2. Native mesh.obj (3D only, no vt)
    mesh_info = fmt.describe(str(prod), str(mesh_obj), native_checksums=checksums)
    assert mesh_info["family"] == "obj"
    assert mesh_info["format"] == "obj"
    assert mesh_info["flat"] is False
    assert mesh_info["textured"] is False

    # 3. Native uv.obj without CT layers reports flat=True, textured=False
    ct_tif.unlink()
    no_ct_info = fmt.describe(str(prod), str(uv_obj), native_checksums={"flatten/data/uv.obj": sha(uv_obj)})
    assert no_ct_info["family"] == "native"
    assert no_ct_info["flat"] is True
    assert no_ct_info["textured"] is False
    assert no_ct_info["texture"] is None

    # 4. Checksum tampering is rejected on render
    uv_obj.write_text(uv_obj.read_text() + "# tampered\n")
    with pytest.raises(ValueError, match="checksum"):
        fmt.render(str(prod), str(uv_obj), "native", "geometry", native_checksums=checksums)


def test_native_isotropic_uv_pitch_and_metadata_hardening(tmp_path, monkeypatch):
    import struct

    from studio_science import mesh as fmt

    prod = tmp_path / "product"
    (prod / "flatten" / "data").mkdir(parents=True)
    layers = prod / "render" / "data" / "tifxyz" / "layers"
    layers.mkdir(parents=True)

    # Non-square UV box: u in [0, 10], v in [0, 3] on 6x3 texture -> pitch = max(10/5, 3/2) = 2.0 (isotropic).
    uv_obj = prod / "flatten" / "data" / "uv.obj"
    uv_obj.write_text("v 0 0 0\nv 10 0 0\nv 0 3 0\nvt 0 0\nvt 10 0\nvt 0 3\nf 1/1 2/2 3/3\n")
    checksums = {"flatten/data/uv.obj": sha(uv_obj)}
    geom_raw, _ = fmt.render(
        str(prod), str(uv_obj), "native", "geometry", texture_size=[6, 3], native_checksums=checksums
    )
    header_len = int.from_bytes(geom_raw[:4], "little")
    header = json.loads(geom_raw[4 : 4 + header_len].decode("utf-8"))
    tc_meta = header["arrays"]["texcoords"]
    payload = geom_raw[4 + header_len :]
    texcoords = np.frombuffer(
        payload[tc_meta["offset"] : tc_meta["offset"] + tc_meta["count"] * tc_meta["item_size"]], dtype="<f4"
    ).reshape(3, 2)
    # Vertex 3 has (u=0, v=3) -> row = 3/2.0 = 1.5 -> (1.5 + 0.5) / 3 = 2/3 (NOT stretched to 2.5/3).
    assert np.isclose(texcoords[2, 1], 2.0 / 3.0, atol=1e-6)
    assert np.isclose(texcoords[1, 0], 5.5 / 6.0, atol=1e-6)

    # Corrupt meta.json isolates error into texture_error while keeping flat=True and error=None.
    meta_json = prod / "render" / "data" / "tifxyz" / "meta.json"
    meta_json.write_text("{not-json")
    cs_bad_meta = {**checksums, "render/data/tifxyz/meta.json": sha(meta_json)}
    info = fmt.describe(str(prod), str(uv_obj), native_checksums=cs_bad_meta)
    assert info["error"] is None
    assert info["flat"] is True
    assert info["texture_error"]

    # Non-finite depth offset and bool ct_pixels are rejected/ignored safely.
    meta_json.write_text(json.dumps({"ct_pixels": [True, 10], "depth_offsets_um": [0.0, float("nan")]}))
    cs_nan = {**checksums, "render/data/tifxyz/meta.json": sha(meta_json)}
    info_nan = fmt.describe(str(prod), str(uv_obj), native_checksums=cs_nan)
    assert info_nan["error"] is None
    assert info_nan["flat"] is True
    assert info_nan["texture_error"] and "offset" in info_nan["texture_error"].lower()

    # Non-TIFF disguised as .tif is rejected by admit_publication and describe.
    ct_tif = layers / "0000.tif"
    mask_tif = layers / "0000-mask.tif"
    Image.fromarray(np.zeros((2, 2), dtype=np.uint8), mode="L").save(ct_tif, format="PNG")
    Image.fromarray(np.full((2, 2), 255, dtype=np.uint8), mode="L").save(mask_tif, format="TIFF")
    meta_json.write_text(json.dumps({"ct_pixels": [4], "depth_offsets_um": [0.0]}))
    with pytest.raises(ValueError, match="TIFF"):
        fmt.admit_publication([ct_tif])
    cs_png_tif = {
        **checksums,
        "render/data/tifxyz/meta.json": sha(meta_json),
        "render/data/tifxyz/layers/0000.tif": sha(ct_tif),
        "render/data/tifxyz/layers/0000-mask.tif": sha(mask_tif),
    }
    info_png_tif = fmt.describe(str(prod), str(uv_obj), native_checksums=cs_png_tif)
    assert info_png_tif["error"] is None
    assert info_png_tif["texture"] is None
    assert info_png_tif["texture_error"] and "TIFF" in info_png_tif["texture_error"]

    # Symlinked VERIFIED.json is excluded from files.
    Image.fromarray(np.zeros((2, 2), dtype=np.float32), mode="F").save(ct_tif, format="TIFF")
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    verified_link = prod / "render" / "data" / "tifxyz" / "VERIFIED.json"
    verified_link.symlink_to(outside)
    cs_valid = {
        **checksums,
        "render/data/tifxyz/meta.json": sha(meta_json),
        "render/data/tifxyz/layers/0000.tif": sha(ct_tif),
        "render/data/tifxyz/layers/0000-mask.tif": sha(mask_tif),
        "render/data/tifxyz/VERIFIED.json": sha(outside),
    }
    info_sym = fmt.describe(str(prod), str(uv_obj), native_checksums=cs_valid)
    assert str(verified_link) not in info_sym["files"]

    # Working-set cap rejects oversized native OBJ inside _inspect_native_obj.
    monkeypatch.setattr(fmt, "MAX_NATIVE_VERTICES", 2)
    with pytest.raises(ValueError, match="working set"):
        fmt._inspect_native_obj(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    # Ensure struct import is used cleanly (or unused check avoided by checking packed len).
    assert struct.unpack("<I", geom_raw[:4])[0] == header_len
