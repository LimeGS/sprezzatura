"""Exercise the installed C++ slab extractor, never a synthetic mesh substitute."""

import fcntl
import hashlib
import importlib.util
import json
import socket
import subprocess
import sys

import numpy as np
import pytest

from tests.unit.test_zarr_field import GEOMETRY, URL, bundle, encoded_json


def runner():
    assert importlib.util.find_spec("studio_adapters.mesh_extract") is not None, "trusted mesh launcher is missing"
    from studio_adapters.mesh_extract import main, run_mesh

    return main, run_mesh


def write_config(tmp_path, field, *, name="config.json"):
    path = tmp_path / name
    path.write_bytes(
        encoded_json(
            dict(
                schema="winding-surfaces-v1",
                field=field,
                geometry=GEOMETRY,
                levels=[0.0],
                execution=dict(tile=1, level_batch=1),
            )
        )
    )
    return path


def npy_config(tmp_path, *, name="config.json"):
    _, _, _, phi, valid = bundle()
    np.save(tmp_path / "field.npy", phi)
    np.save(tmp_path / "mask.npy", valid.astype(bool))

    def artifact(name):
        path = tmp_path / name
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    return write_config(tmp_path, dict(kind="npy", **artifact("field.npy"), mask=artifact("mask.npy")), name=name)


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("18.1.2.3", 443))]
    )


def test_standalone_launcher_creates_real_mesh_only(tmp_path, capsys):
    main, _ = runner()
    config = npy_config(tmp_path)
    output = tmp_path / "mesh"
    assert main(["--config", str(config), "--output", str(output)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "MESH_READY"
    assert result["metadata"] == GEOMETRY
    assert result["physical_acceptance"] is False
    assert json.loads((output / "STATUS.json").read_bytes())["status"] == "MESH_READY"
    objs = list(output.glob("*.obj"))
    assert len(objs) == 1
    lines = objs[0].read_text().splitlines()
    vertices = np.array([[float(n) for n in line.split()[1:]] for line in lines if line.startswith("v ")])
    assert len(vertices) > 0 and any(line.startswith("f ") for line in lines)
    np.testing.assert_array_equal(vertices[:, 0], np.full(len(vertices), 12.0))
    assert not list(output.rglob("*.png")) and not (output / "renders").exists()
    assert (
        result["identity"]["source"]["extraction"]["config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    )


def test_zarr_and_npy_produce_identical_real_obj_geometry(tmp_path):
    _, run = runner()
    from studio_adapters.zarr_field import inspect_stream

    _, client, requests, _, _ = bundle()
    descriptor = inspect_stream(URL, client=client)
    descriptor["cache"] = dict(disk_bytes=8192, memory_bytes=64 << 20)
    stream = tmp_path / "stream.json"
    stream.write_bytes(encoded_json(descriptor))
    config = write_config(
        tmp_path,
        dict(kind="zarr", path=str(stream), sha256=hashlib.sha256(stream.read_bytes()).hexdigest()),
        name="zarr-config.json",
    )
    zarr_result = run(config, tmp_path / "zarr-mesh", client=client)
    npy_result = run(npy_config(tmp_path), tmp_path / "npy-mesh")
    assert zarr_result["status"] == npy_result["status"] == "MESH_READY"
    assert zarr_result["levels"] == npy_result["levels"]
    assert (
        next((tmp_path / "zarr-mesh").glob("*.obj")).read_bytes()
        == next((tmp_path / "npy-mesh").glob("*.obj")).read_bytes()
    )
    assert not any("/observed/" in url for url in requests)
    assert {p.name for p in tmp_path.glob("*.npy")} == {"field.npy", "mask.npy"}
    assert not list((tmp_path / "zarr-mesh").rglob("*.npy"))


def test_stop_resume_freezes_source_and_config(tmp_path, monkeypatch):
    main, _ = runner()
    from studio_adapters.native_mesh import FieldSource

    config, output = npy_config(tmp_path), tmp_path / "mesh"
    original = FieldSource.read

    def stop_after_one_tile(self, lo, hi):
        result = original(self, lo, hi)
        (output / "STOP").touch()
        return result

    with monkeypatch.context() as m:
        m.setattr(FieldSource, "read", stop_after_one_tile)
        assert main(["--config", str(config), "--output", str(output)]) == 0
    status = json.loads((output / "STATUS.json").read_bytes())
    assert status["status"] == "CHECKPOINTED_STOP" and status["next_tile"] == 1
    assert not (output / "MESH.json").exists()
    before = config.read_bytes()
    changed = json.loads(before)
    changed["execution"]["level_batch"] = 2
    config.write_bytes(encoded_json(changed))
    assert main(["--config", str(config), "--output", str(output), "--resume"]) == 2
    assert not (output / "MESH.json").exists()
    assert (output / "STOP").is_file()
    config.write_bytes(before)
    assert main(["--config", str(config), "--output", str(output), "--resume"]) == 0
    assert json.loads((output / "MESH.json").read_bytes())["status"] == "MESH_READY"
    assert not (output / "STOP").exists()


def test_changed_descriptor_hash_or_geometry_never_publishes_mesh(tmp_path):
    main, run = runner()
    from studio_adapters.zarr_field import inspect_stream

    _, client, _, _, _ = bundle()
    descriptor = inspect_stream(URL, client=client)
    path = tmp_path / "stream.json"
    raw = encoded_json(descriptor)
    path.write_bytes(raw + b" ")
    config = write_config(tmp_path, dict(kind="zarr", path=str(path), sha256=hashlib.sha256(raw).hexdigest()))
    assert main(["--config", str(config), "--output", str(tmp_path / "bad-hash")]) == 2
    path.write_bytes(raw)
    value = json.loads(config.read_bytes())
    value["geometry"]["spacing_xyz"][0] = 4
    config.write_bytes(encoded_json(value))
    with pytest.raises(ValueError, match="geometry"):
        run(config, tmp_path / "bad-geometry", client=client)
    assert not list(tmp_path.rglob("MESH.json"))


def test_failed_chunk_leaves_no_complete_mesh(tmp_path):
    _, run = runner()
    from studio_adapters.zarr_field import inspect_stream

    objects, client, _, _, _ = bundle()
    descriptor = inspect_stream(URL, client=client)
    path = tmp_path / "stream.json"
    path.write_bytes(encoded_json(descriptor))
    config = write_config(
        tmp_path, dict(kind="zarr", path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    )
    del objects["field.zarr/valid/0/0/0"]
    with pytest.raises(ValueError, match="unavailable"):
        run(config, tmp_path / "mesh", client=client)
    assert not (tmp_path / "mesh" / "MESH.json").exists()


def checkpoint_config(tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / ".writer.lock").touch()
    geometry = dict(GEOMETRY, shape_zyx=[3, 3, 3])
    chunk = root / "0-0-0.g0123.npz"
    np.savez(chunk, delta=np.indices((3, 3, 3))[2].astype("f4"), offset=-1.0, observed=np.packbits(np.ones(27, bool)))
    record = dict(path=chunk.name, sha256=hashlib.sha256(chunk.read_bytes()).hexdigest(), bytes=chunk.stat().st_size)
    path = root / "CHECKPOINT.json"
    path.write_bytes(
        encoded_json(
            dict(
                shape=geometry["shape_zyx"],
                chunk=4,
                identity=dict(source_identity=dict(geometry=geometry)),
                chunks={"0-0-0": record},
            )
        )
    )
    return write_config(
        tmp_path,
        dict(
            kind="chunks", path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), support_policy="stored"
        ),
    ), root


def test_native_chunk_offset_and_padding(tmp_path):
    from studio_adapters.native_mesh import FieldSource

    config, root = checkpoint_config(tmp_path)
    spec = json.loads(config.read_bytes())
    with FieldSource(spec["field"], spec["geometry"], cache_bytes=0) as source:
        values, valid = source.read((0, 0, 0), (3, 3, 3))
        np.testing.assert_array_equal(values, np.indices((3, 3, 3))[2] - 1)
        assert valid.all()
        record = source.checkpoint["chunks"]["0-0-0"]
        chunk = root / record["path"]
        np.savez(chunk, delta=values, offset=0.0, observed=np.full(4, 255, np.uint8))
        record.update(sha256=hashlib.sha256(chunk.read_bytes()).hexdigest(), bytes=chunk.stat().st_size)
        with pytest.raises(ValueError, match="padding"):
            source.read((0, 0, 0), (3, 3, 3))


def test_native_edge_crop_preserves_partial_support(tmp_path):
    from studio_adapters.native_mesh import FieldSource

    geometry = dict(GEOMETRY, shape_zyx=[2, 3, 7])
    z, y, x = np.indices(geometry["shape_zyx"])
    values = z * 100 + y * 10 + x
    valid = (z + 2 * y + x) % 3 == 0
    chunks = {}
    for i, span in enumerate((slice(0, 4), slice(4, 7))):
        key = f"0-0-{i}"
        path = tmp_path / f"{key}.g1234.npz"
        delta = (values[:, :, span] - 0.5).astype("f4")
        np.savez(path, delta=delta, offset=0.5, observed=np.packbits(valid[:, :, span]))
        chunks[key] = dict(
            path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size
        )
    checkpoint = tmp_path / "CHECKPOINT.json"
    identity = dict(source_identity=dict(geometry=geometry))
    checkpoint.write_bytes(encoded_json(dict(shape=geometry["shape_zyx"], chunk=4, identity=identity, chunks=chunks)))
    field = dict(kind="chunks", path=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    with FieldSource(field, geometry, cache_bytes=0) as source:
        crop, support = source.read((0, 1, 2), (2, 3, 7))
        np.testing.assert_array_equal(crop, values[:, 1:, 2:])
        np.testing.assert_array_equal(support, valid[:, 1:, 2:])


def try_writer(lock):
    code = """import fcntl,os,sys
fd=os.open(sys.argv[1],os.O_RDWR|os.O_NOFOLLOW)
try: fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: sys.exit(9)
"""
    return subprocess.run([sys.executable, "-c", code, str(lock)], capture_output=True).returncode


def test_native_read_lease_blocks_external_writer_and_releases_on_exit(tmp_path, monkeypatch):
    main, _ = runner()
    from studio_adapters.native_mesh import FieldSource

    config, root = checkpoint_config(tmp_path)
    (root / "STOP").write_bytes(b"source stop must survive")
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    original = FieldSource.read
    observed = []

    def read_under_lease(self, lo, hi):
        observed.append(try_writer(root / ".writer.lock"))
        return original(self, lo, hi)

    monkeypatch.setattr(FieldSource, "read", read_under_lease)
    assert main(["--config", str(config), "--output", str(tmp_path / "mesh")]) == 0
    assert observed and set(observed) == {9}
    assert try_writer(root / ".writer.lock") == 0
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


def test_native_active_writer_or_missing_lease_fails_closed(tmp_path):
    main, _ = runner()
    config, root = checkpoint_config(tmp_path)
    with (root / ".writer.lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert main(["--config", str(config), "--output", str(tmp_path / "active")]) != 0
    (root / ".writer.lock").unlink()
    assert main(["--config", str(config), "--output", str(tmp_path / "missing")]) != 0
    assert not (root / ".writer.lock").exists()
    assert not list(tmp_path.rglob("MESH.json"))


def test_native_lease_releases_on_extraction_failure(tmp_path):
    main, _ = runner()
    config, root = checkpoint_config(tmp_path)
    payload = next(root.glob("*.npz"))
    payload.write_bytes(b"corrupt")
    assert main(["--config", str(config), "--output", str(tmp_path / "mesh")]) != 0
    assert try_writer(root / ".writer.lock") == 0


@pytest.mark.parametrize("mode", ["script", "module"])
def test_launcher_executes_in_a_separate_process(tmp_path, mode):
    runner()
    from studio_adapters import mesh_extract

    args = [mesh_extract.__file__] if mode == "script" else ["-m", "studio_adapters.mesh_extract"]
    result = subprocess.run(
        [sys.executable, *args, "--config", str(npy_config(tmp_path)), "--output", str(tmp_path / "mesh")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "MESH_READY"
    assert list((tmp_path / "mesh").glob("*.obj"))


@pytest.mark.parametrize("invalid", ["foreign", "symlink-stop", "symlink-output"])
def test_resume_only_clears_own_regular_stop_after_identity_validation(tmp_path, invalid):
    main, _ = runner()
    config, output = npy_config(tmp_path), tmp_path / "mesh"
    victim = tmp_path / "source-STOP"
    victim.write_bytes(b"preserve")
    if invalid == "foreign":
        output.mkdir()
        (output / "STOP").write_bytes(b"preserve")
    else:
        assert main(["--config", str(config), "--output", str(output)]) == 0
        if invalid == "symlink-stop":
            (output / "STOP").symlink_to(victim)
        else:
            (output / "STOP").write_bytes(b"preserve")
            link = tmp_path / "output-link"
            link.symlink_to(output, target_is_directory=True)
            output = link
    assert main(["--config", str(config), "--output", str(output), "--resume"]) == 2
    assert (output / "STOP").read_bytes() == b"preserve"
    assert victim.read_bytes() == b"preserve"


def test_resume_preserves_stop_when_mesh_writer_is_still_active(tmp_path):
    main, _ = runner()
    output = tmp_path / "mesh"
    config = npy_config(tmp_path)
    assert main(["--config", str(config), "--output", str(output)]) == 0
    (output / "STOP").touch()
    with (output / ".mesh.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert main(["--config", str(config), "--output", str(output), "--resume"]) != 0
        assert (output / "STOP").exists()
