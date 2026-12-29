"""Targeted coverage for studio_science modules."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import sqlite3
import subprocess
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_npy_v2(path: Path, arr: np.ndarray) -> None:
    with path.open("wb") as stream:
        np.lib.format.write_array_header_2_0(stream, np.lib.format.header_data_from_array_1_0(arr))
        stream.write(arr.tobytes())


# ---------------------------------------------------------------------------
# studio_science.continuation_check
# ---------------------------------------------------------------------------


def test_continuation_check_main_all_branches(tmp_path, monkeypatch, capsys):
    from studio_science import continuation_check

    def install_fake_wf(*, sha: str = "sha-ok", with_field_sweeps: bool = True, budget: int = 12):
        wf = ModuleType("winding_field")
        workflow = ModuleType("winding_field.workflow")
        field_budget = ModuleType("winding_field.field_budget")
        workflow.implementation_sha = lambda: sha  # type: ignore[attr-defined]
        if with_field_sweeps:
            workflow.run = lambda config, field_sweeps=None: None  # type: ignore[attr-defined]
        else:
            workflow.run = lambda config: None  # type: ignore[attr-defined]
        field_budget.effective_budget = lambda field, sweeps: budget  # type: ignore[attr-defined]
        wf.workflow = workflow  # type: ignore[attr-defined]
        wf.field_budget = field_budget  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "winding_field", wf)
        monkeypatch.setitem(sys.modules, "winding_field.workflow", workflow)
        monkeypatch.setitem(sys.modules, "winding_field.field_budget", field_budget)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    run_json = run_dir / "RUN.json"
    run_json.write_text(
        json.dumps(
            {
                "implementation_sha256": "sha-ok",
                "config": {"output": str(run_dir), "bounded_preparation": True, "sweeps": 4},
            }
        )
    )

    # Happy path
    install_fake_wf(sha="sha-ok", with_field_sweeps=True, budget=10)
    assert continuation_check.main(["--run", str(run_dir)]) == 0
    assert json.loads(capsys.readouterr().out) == {"budget": 10}

    # Implementation SHA mismatch
    install_fake_wf(sha="sha-other")
    assert continuation_check.main(["--run", str(run_dir)]) == 1
    assert "Scientific implementation differs" in capsys.readouterr().err

    # Missing field_sweeps parameter on workflow.run
    install_fake_wf(sha="sha-ok", with_field_sweeps=False)
    assert continuation_check.main(["--run", str(run_dir)]) == 1
    assert "no field sweep continuation API" in capsys.readouterr().err

    # Non-bounded preparation
    install_fake_wf(sha="sha-ok", with_field_sweeps=True)
    run_json.write_text(
        json.dumps(
            {
                "implementation_sha256": "sha-ok",
                "config": {"output": str(run_dir), "bounded_preparation": False},
            }
        )
    )
    assert continuation_check.main(["--run", str(run_dir)]) == 1
    assert "original bounded output" in capsys.readouterr().err

    # Execute module as __main__ entrypoint
    run_json.write_text(
        json.dumps(
            {
                "implementation_sha256": "sha-ok",
                "config": {"output": str(run_dir), "bounded_preparation": True, "sweeps": 4},
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["continuation_check", "--run", str(run_dir)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("studio_science.continuation_check", run_name="__main__")
    assert exc.value.code == 0
    assert json.loads(capsys.readouterr().out) == {"budget": 12}


# ---------------------------------------------------------------------------
# studio_science.field
# ---------------------------------------------------------------------------


def test_field_range_edge_cases(tmp_path, monkeypatch):
    from studio_science import field

    # All-NaN npy returns [None, None]
    nan_path = tmp_path / "nan.npy"
    np.save(nan_path, np.full((2, 3), np.nan, dtype=np.float32))
    assert field.field_range("npy", str(nan_path)) == [None, None]

    # Symlink rejected for npy
    sym = tmp_path / "sym.npy"
    sym.symlink_to(nan_path)
    with pytest.raises(ValueError, match="not a regular file"):
        field.field_range("npy", str(sym))

    # Empty chunk directory rejected
    empty_dir = tmp_path / "chunks_empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="not a chunked field"):
        field.field_range("chunks", str(empty_dir / "0.npz"))

    # Chunk missing delta/offset rejected
    bad_dir = tmp_path / "chunks_bad"
    bad_dir.mkdir()
    np.savez(bad_dir / "0.npz", wrong=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="not a field chunk"):
        field.field_range("chunks", str(bad_dir / "0.npz"))

    # Chunk exceeding byte budget rejected
    budget_dir = tmp_path / "chunks_budget"
    budget_dir.mkdir()
    np.savez(budget_dir / "0.npz", delta=np.ones((4, 4), dtype=np.float32), offset=1.0)
    assert field.field_range("chunks", str(budget_dir / "0.npz")) == [2.0, 2.0]
    with monkeypatch.context() as mp:
        mp.setattr(field, "RANGE_BYTES", 1)
        with pytest.raises(ValueError, match="range scan budget"):
            field.field_range("chunks", str(budget_dir / "0.npz"))

    # Invalid kind rejected
    with pytest.raises(ValueError, match="stored npy or chunked"):
        field.field_range("zarr", str(nan_path))


# ---------------------------------------------------------------------------
# studio_science.files
# ---------------------------------------------------------------------------


def test_files_secure_join_json_receipt_and_npy_header_edge_cases(tmp_path):
    from studio_science import files
    from studio_science.errors import ScienceError

    root = tmp_path / "managed"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")

    # NUL byte rejected
    with pytest.raises(ScienceError) as exc:
        files.secure_join(root, "a\x00b")
    assert exc.value.code == "UNSAFE_PATH"

    # Symlink escaping root hits candidate containment check
    escape = root / "escape"
    escape.symlink_to(outside)
    with pytest.raises(ScienceError) as exc:
        files.secure_join(root, "escape")
    assert exc.value.code == "UNSAFE_PATH"

    # Symlink staying inside root hits SYMLINK_REJECTED
    inside = root / "real.txt"
    inside.write_text("ok")
    link = root / "link.txt"
    link.symlink_to(inside)
    with pytest.raises(ScienceError) as exc:
        files.secure_join(root, "link.txt")
    assert exc.value.code == "SYMLINK_REJECTED"

    # must_exist=True with nonexistent root and empty relative path hits final exists check
    with pytest.raises(ScienceError) as exc:
        files.secure_join(tmp_path / "does-not-exist", "", must_exist=True)
    assert exc.value.code == "NOT_FOUND"
    assert exc.value.status == 404

    # json_receipt size limit & invalid JSON
    jpath = tmp_path / "data.json"
    jpath.write_text('{"key": "value"}')
    with pytest.raises(ScienceError) as exc:
        files.json_receipt(jpath, limit=4)
    assert exc.value.code == "RECEIPT_TOO_LARGE"
    assert exc.value.status == 413

    bad_json = tmp_path / "bad.json"
    bad_json.write_bytes(b"{invalid")
    with pytest.raises(ScienceError) as exc:
        files.json_receipt(bad_json)
    assert exc.value.code == "INVALID_JSON"

    # npy_header: version (2, 0), unsupported version (3, 0), and object dtype
    v2 = tmp_path / "v2.npy"
    _write_npy_v2(v2, np.zeros((2, 3), dtype="<f4"))
    hdr = files.npy_header(v2)
    assert hdr == {"kind": "npy", "shape": [2, 3], "dtype": "<f4", "fortran": False}

    v3 = tmp_path / "v3.npy"
    v3.write_bytes(b"\x93NUMPY\x03\x00\x00\x00")
    with pytest.raises(ScienceError) as exc:
        files.npy_header(v3)
    assert exc.value.code == "UNSUPPORTED_NPY"

    obj_npy = tmp_path / "obj.npy"
    np.save(obj_npy, np.array([{"a": 1}], dtype=object))
    with pytest.raises(ScienceError) as exc:
        files.npy_header(obj_npy)
    assert exc.value.code == "PICKLE_REJECTED"


# ---------------------------------------------------------------------------
# studio_science.geometry
# ---------------------------------------------------------------------------


def test_geometry_remote_json_ct_frame_ome_zarr_and_coverage(tmp_path, monkeypatch):
    from studio_science import geometry
    from studio_science.errors import ScienceError

    geometry._remote_json.cache_clear()
    monkeypatch.setenv("STUDIO_ENGINE_SHA256", "a" * 64)

    # _remote_json rejects non-public URLs
    with pytest.raises(ValueError, match="public S3 catalog"):
        geometry._remote_json("https://example.com/.zattrs", 1)

    remote_docs = {
        geometry.PUBLIC_ROOT + "scroll/vol/.zattrs": {
            "multiscales": [
                {
                    "axes": [
                        {"name": "z", "unit": "micrometer"},
                        {"name": "y", "unit": "micrometer"},
                        {"name": "x", "unit": "micrometer"},
                    ],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": [2.0, 2.0, 2.0]},
                                {"type": "translation", "translation": [10.0, 20.0, 30.0]},
                            ],
                        }
                    ],
                }
            ]
        },
        geometry.PUBLIC_ROOT + "scroll/vol/0/.zarray": {"zarr_format": 2, "shape": [8, 16, 32]},
    }

    @contextmanager
    def fake_stream(method, url, timeout=10, follow_redirects=False):
        assert method == "GET" and follow_redirects is False
        if url not in remote_docs:
            yield SimpleNamespace(status_code=404, iter_bytes=lambda: iter([]), raise_for_status=lambda: None)
        else:
            raw = json.dumps(remote_docs[url]).encode()
            yield SimpleNamespace(
                status_code=200,
                iter_bytes=lambda: iter([raw[:16], raw[16:]]),
                raise_for_status=lambda: None,
            )

    monkeypatch.setattr(geometry.httpx, "stream", fake_stream)
    assert geometry._remote_json(geometry.PUBLIC_ROOT + "scroll/vol/missing.json", 1) is None
    frame = geometry.ct_frame(geometry.PUBLIC_ROOT + "scroll/vol", {})
    assert frame["shape"] == [8, 16, 32]
    assert frame["spacing_xyz"] == [2.0, 2.0, 2.0]
    assert frame["origin_xyz"] == [30.0, 20.0, 10.0]

    # Oversized remote JSON rejected
    geometry._remote_json.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(geometry, "MAX_METADATA_READ", 8)
        with pytest.raises(ValueError, match="read budget"):
            geometry._remote_json(geometry.PUBLIC_ROOT + "scroll/vol/0/.zarray", 2)
    geometry._remote_json.cache_clear()

    # Local CT frame with unsupported transform raises ValueError
    bad_ct = tmp_path / "bad_ct"
    (bad_ct / "0").mkdir(parents=True)
    (bad_ct / "0" / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": [4, 4, 4]}))
    (bad_ct / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "axes": ["z", "y", "x"],
                        "datasets": [
                            {"path": "0", "coordinateTransformations": [{"type": "rotation", "rotation": [1, 0, 0]}]}
                        ],
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="Unsupported CT geometry transform"):
        geometry.ct_frame(str(bad_ct), {"voxel_um": 4.0})

    # _ome_geometry / ome_geometry all branches
    geometry.ome_geometry(None, "0", 1, frame)
    geometry.ome_geometry({}, "0", 1, frame)
    with pytest.raises(ValueError, match="Ambiguous Lasagna OME geometry"):
        geometry.ome_geometry({"multiscales": [{}, {}]}, "0", 1, frame)
    with pytest.raises(ValueError, match="axes must be ZYX"):
        geometry.ome_geometry({"multiscales": [{"axes": ["x", "y", "z"], "datasets": []}]}, "0", 1, frame)
    with pytest.raises(ValueError, match="does not declare the selected channel level"):
        geometry.ome_geometry({"multiscales": [{"axes": ["z", "y", "x"], "datasets": [{"path": "1"}]}]}, "0", 1, frame)

    # Pixel/None units matching scale=2
    geometry.ome_geometry(
        {
            "multiscales": [
                {
                    "axes": [
                        {"name": "z", "unit": "pixel"},
                        {"name": "y", "unit": "pixel"},
                        {"name": "x", "unit": "pixel"},
                    ],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": [2.0, 2.0, 2.0]},
                                {"type": "translation", "translation": [0.0, 0.0, 0.0]},
                            ],
                        }
                    ],
                }
            ]
        },
        "0",
        2,
        frame,
    )
    # Micrometer units matching frame spacing*scale and origin
    geometry.ome_geometry(
        {
            "multiscales": [
                {
                    "axes": [
                        {"name": "z", "unit": "um"},
                        {"name": "y", "unit": "um"},
                        {"name": "x", "unit": "um"},
                    ],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": [4.0, 4.0, 4.0]},
                                {"type": "translation", "translation": [10.0, 20.0, 30.0]},
                            ],
                        }
                    ],
                }
            ]
        },
        "0",
        2,
        frame,
    )
    # Conflict with CT base grid
    with pytest.raises(ValueError, match="conflicts with the selected CT base grid"):
        geometry.ome_geometry(
            {
                "multiscales": [
                    {
                        "axes": ["z", "y", "x"],
                        "datasets": [
                            {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [9.0, 9.0, 9.0]}]}
                        ],
                    }
                ]
            },
            "0",
            2,
            frame,
        )
    # Unsupported transform type
    with pytest.raises(ValueError, match="Unsupported Lasagna OME transform"):
        geometry.ome_geometry(
            {
                "multiscales": [
                    {
                        "axes": ["z", "y", "x"],
                        "datasets": [
                            {"path": "0", "coordinateTransformations": [{"type": "shear", "shear": [1, 1, 1]}]}
                        ],
                    }
                ]
            },
            "0",
            1,
            frame,
        )
    # Unsupported units
    with pytest.raises(ValueError, match="Unsupported Lasagna OME units"):
        geometry.ome_geometry(
            {
                "multiscales": [
                    {
                        "axes": [
                            {"name": "z", "unit": "millimeter"},
                            {"name": "y", "unit": "millimeter"},
                            {"name": "x", "unit": "millimeter"},
                        ],
                        "datasets": [
                            {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]}
                        ],
                    }
                ]
            },
            "0",
            1,
            frame,
        )

    # zarr_metadata / zarr_inventory edge cases: root-level 2D .zarray, translation, bad transform, v3, size limit
    z2d = tmp_path / "z2d"
    z2d.mkdir()
    (z2d / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": [10, 20], "chunks": [5, 5], "dtype": "|u1"}))
    (z2d / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {
                        "datasets": [
                            {
                                "path": "",
                                "coordinateTransformations": [
                                    {"type": "scale", "scale": [2.0, 3.0]},
                                    {"type": "translation", "translation": [1.0, 4.0]},
                                ],
                            }
                        ]
                    }
                ]
            }
        )
    )
    meta = geometry.zarr_inventory(str(z2d))
    assert meta is not None
    assert meta["kind"] == "image_zarr"
    assert meta["spacing_zyx"] == [2.0, 3.0]
    assert meta["origin_zyx"] == [1.0, 4.0]

    # Exceeds MAX_METADATA_READ
    with monkeypatch.context() as mp:
        mp.setattr(geometry, "MAX_METADATA_READ", 4)
        with pytest.raises(ScienceError) as exc:
            geometry.zarr_inventory(str(z2d))
        assert exc.value.code == "METADATA_TOO_LARGE"

    # Unsupported Zarr v3 and invalid 4D array shape
    (z2d / ".zarray").write_text(json.dumps({"zarr_format": 3, "shape": [10, 20]}))
    with pytest.raises(ScienceError) as exc:
        geometry.zarr_inventory(str(z2d))
    assert exc.value.code == "UNSUPPORTED_ZARR"

    (z2d / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": [1, 2, 3, 4]}))
    with pytest.raises(ScienceError) as exc:
        geometry.zarr_inventory(str(z2d))
    assert exc.value.code == "INVALID_ARRAY_SHAPE"

    # Non-finite transform vector & unsupported transform type
    (z2d / ".zarray").write_text(json.dumps({"zarr_format": 2, "shape": [10, 20]}))
    (z2d / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {"datasets": [{"path": "", "coordinateTransformations": [{"type": "scale", "scale": [1.0]}]}]}
                ]
            }
        )
    )
    with pytest.raises(ScienceError) as exc:
        geometry.zarr_inventory(str(z2d))
    assert exc.value.code == "INVALID_ZARR_TRANSFORM"

    (z2d / ".zattrs").write_text(
        json.dumps(
            {
                "multiscales": [
                    {"datasets": [{"path": "", "coordinateTransformations": [{"type": "skew", "skew": [1.0, 2.0]}]}]}
                ]
            }
        )
    )
    with pytest.raises(ScienceError) as exc:
        geometry.zarr_inventory(str(z2d))
    assert exc.value.code == "INVALID_ZARR_TRANSFORM"

    # coverage() returns status="none" when no field or custom inputs are provided
    assert geometry.coverage({}, {}) == {"status": "none", "regions": [], "inputs": [], "errors": []}

    # coverage() error handling when a custom input fails (corrupt AFV raises sqlite3.Error -> non-ValueError message)
    corrupt_afv = tmp_path / "corrupt.afv"
    corrupt_afv.write_bytes(b"not sqlite")
    cov_err = geometry.coverage(
        {"fibres": str(corrupt_afv)},
        {},
        source=geometry.PUBLIC_ROOT + "scroll/vol",
    )
    assert cov_err["status"] == "unknown"
    assert cov_err["errors"][0]["code"] == "COVERAGE_UNKNOWN"
    assert "check acquisition metadata" in cov_err["errors"][0]["message"]


# ---------------------------------------------------------------------------
# studio_science.mesh
# ---------------------------------------------------------------------------


def _make_chart(root: Path, *, texture: bool = True, face_count_override: int | None = None):
    directory = root / "flat"
    directory.mkdir(parents=True, exist_ok=True)
    vertices = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 2.0], [0.0, 1.0, 1.5]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    uv = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    name = "chart-000000001"
    np.savez(directory / f"{name}.npz", vertices=vertices, faces=faces, uv=uv)
    exports = {}
    for suffix, pts in ((".obj", vertices), ("-flat.obj", np.column_stack((uv, np.zeros(len(uv)))))):
        p = directory / f"{name}{suffix}"
        p.write_text(
            "# comment\n\n"
            + "".join("v %s %s %s\n" % tuple(row) for row in pts)
            + "".join("vt %s %s\n" % tuple(row) for row in uv)
            + "f 1/1 2/2 3/3\n"
        )
        exports[p.name] = _sha(p)
    if texture:
        Image.fromarray(np.full((16, 32, 4), [64, 64, 64, 255], dtype=np.uint8)).save(directory / f"{name}.png")
        exports[f"{name}.png"] = _sha(directory / f"{name}.png")
    (directory / "IDENTITY.json").write_text(json.dumps({"algorithm": "lscm-linked-charts-v2"}))
    db_path = directory / "atlas.sqlite"
    if db_path.exists():
        db_path.unlink()
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE charts(name TEXT PRIMARY KEY,sha TEXT,faces INTEGER,quality TEXT,exports TEXT)")
        db.execute(
            "INSERT INTO charts VALUES(?,?,?,?,?)",
            (name, _sha(directory / f"{name}.npz"), face_count_override or 1, "{}", json.dumps(exports)),
        )
    return directory, name


def _make_original(root: Path, *, pitch: float = 1.0, mask_size: tuple[int, int] = (4, 2), with_identity: bool = True):
    directory = root / "original"
    level = directory / "level-0000"
    level.mkdir(parents=True, exist_ok=True)
    world = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 2.0], [0.0, 1.0, 1.5]])
    np.savez(
        level / "map.npz", world=world, faces=np.array([[0, 1, 2]]), uv=np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    )
    Image.new("L", (4, 2), 100).save(level / "image.png")
    Image.new("L", mask_size, 2).save(level / "mask.png")
    record = {
        "identity": {"mesh_sha256": "a" * 64} if with_identity else {},
        "files": {p.name: _sha(p) for p in level.iterdir() if p.suffix in (".npz", ".png")},
        "rendering": {"canvas": {"width": 4, "height": 2, "pitch": pitch, "u0": 0.0, "v_top": 1.0}},
        "mapping": {"mapping_domain_faces": 1, "unmapped_source_faces": 0},
        "coverage": {"total_source_faces": 1, "total_source_components": 1},
    }
    (level / "LEVEL.json").write_text(json.dumps(record))
    sha = _sha(level / "LEVEL.json")
    (directory / "ORIGINAL.json").write_text(json.dumps({"level_receipt_sha256": {"level-0000": sha}}))
    db_path = directory / "publications.sqlite"
    if db_path.exists():
        db_path.unlink()
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE levels(name TEXT PRIMARY KEY,receipt_sha TEXT,pending TEXT)")
        db.execute("INSERT INTO levels VALUES(?,?,?)", ("level-0000", sha, ".unused"))
    return level


def _make_surface(
    root: Path,
    *,
    projection_status: str = "PASS",
    uv_faces: np.ndarray | None = None,
    pitch: float = 1.0,
    valid_shape: tuple[int, int] = (4, 4),
    schema: str = "winding.surface-export.v1",
):
    target = root / "surface"
    target.mkdir(parents=True, exist_ok=True)
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    (target / "surface.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    np.savez(target / "surface.npz", vertices_xyz=pts, faces=faces)
    np.savez(target / "uv.npz", uv=uv, faces=faces if uv_faces is None else uv_faces)
    np.savez(target / "grid.npz", valid=np.ones(valid_shape, dtype=bool), pitch=pitch, uv_origin=np.array([0.0, 0.0]))
    Image.new("RGBA", (4, 4), (10, 20, 30, 255)).save(target / "ct_preview.png")
    receipt = {
        "schema": schema,
        "status": "EXPORTED_UNCERTIFIED",
        "projection": {"status": projection_status},
        "preview": True,
        "artifacts": {p.name: {"sha256": _sha(p)} for p in target.iterdir() if p.name != "receipt.json"},
    }
    (target / "receipt.json").write_text(json.dumps(receipt))
    return target


def test_mesh_read_document_member_arrays_admit_picture_journal_geometry_verify_obj(tmp_path, monkeypatch):
    from studio_science import mesh

    # read() detects concurrent change when fstat signature shifts between before/after
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"hello")
    orig_fstat = os.fstat
    calls = {"n": 0}

    def shifting_fstat(fd):
        calls["n"] += 1
        st = orig_fstat(fd)
        if calls["n"] == 2:
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_dev=st.st_dev,
                st_ino=st.st_ino,
                st_size=st.st_size,
                st_mtime_ns=st.st_mtime_ns + 1,
                st_ctime_ns=st.st_ctime_ns,
            )
        return st

    with monkeypatch.context() as mp:
        mp.setattr(mesh.os, "fstat", shifting_fstat)
        with pytest.raises(ValueError, match="Display source changed"):
            mesh.read(sample)

    # document() rejects non-dict JSON
    arr_json = tmp_path / "list.json"
    arr_json.write_text("[1, 2, 3]")
    with pytest.raises(ValueError, match="Expected publication object"):
        mesh.document(arr_json)

    # member() rejects empty or absolute names
    with pytest.raises(ValueError, match="Invalid publication member"):
        mesh.member(tmp_path, "")
    with pytest.raises(ValueError, match="Invalid publication member"):
        mesh.member(tmp_path, "/etc/passwd")

    # arrays() rejects budget overflow (>32 members), unexpected member, handles NPY v2.0, rejects NPY v3.0
    too_many = tmp_path / "too_many.npz"
    with zipfile.ZipFile(too_many, "w") as zf:
        for i in range(33):
            zf.writestr(f"a{i}.npy", b"x")
    with pytest.raises(ValueError, match="exceeds display budget"):
        mesh.arrays(too_many)

    bad_member = tmp_path / "bad_member.npz"
    with zipfile.ZipFile(bad_member, "w") as zf:
        zf.writestr("sub/a.npy", b"data")
    with pytest.raises(ValueError, match="Unexpected array member"):
        mesh.arrays(bad_member)

    v2_npy = tmp_path / "arr_v2.npy"
    _write_npy_v2(v2_npy, np.array([[1.0, 2.0]], dtype="<f4"))
    v2_npz = tmp_path / "v2.npz"
    with zipfile.ZipFile(v2_npz, "w") as zf:
        zf.write(v2_npy, arcname="a.npy")
    loaded = mesh.arrays(v2_npz)
    np.testing.assert_array_equal(loaded["a"], np.array([[1.0, 2.0]], dtype="<f4"))

    v3_npz = tmp_path / "v3.npz"
    with zipfile.ZipFile(v3_npz, "w") as zf:
        zf.writestr("a.npy", b"\x93NUMPY\x03\x00\x00\x00")
    with pytest.raises(ValueError, match="Unsupported array header"):
        mesh.arrays(v3_npz)

    # admit_publication: byte budget, >32 zip members, non-PNG texture
    with monkeypatch.context() as mp:
        mp.setattr(mesh, "ENCODED", 2)
        with pytest.raises(ValueError, match="exceeds its byte budget"):
            mesh.admit_publication([sample])

    many_npz = tmp_path / "many.npz"
    with zipfile.ZipFile(many_npz, "w") as zf:
        for i in range(33):
            zf.writestr(f"a{i}.npy", b"x")
    with pytest.raises(ValueError, match="Too many array archive members"):
        mesh.admit_publication([many_npz])

    fake_png = tmp_path / "fake.png"
    Image.new("RGB", (4, 4)).save(fake_png, format="JPEG")
    with pytest.raises(ValueError, match="Texture exceeds"):
        mesh.admit_publication([fake_png])
    with pytest.raises(ValueError, match="not PNG"):
        mesh.picture(fake_png)

    # journal(): live -wal file and missing/symlink catalog
    db_file = tmp_path / "cat.sqlite"
    sqlite3.connect(db_file).close()
    wal = Path(str(db_file) + "-wal")
    wal.write_bytes(b"live")
    with pytest.raises(ValueError, match="journal is live"):
        mesh.journal(db_file, "SELECT 1")
    wal.unlink()
    with pytest.raises(ValueError, match="catalog missing"):
        mesh.journal(tmp_path / "missing.sqlite", "SELECT 1")

    # geometry(): invalid positions/indices and invalid UV shape
    with pytest.raises(ValueError, match="Invalid indexed geometry"):
        mesh.geometry({"v": np.array([[0.0, np.nan, 0.0]]), "faces": np.array([[0, 0, 0]])}, "v")
    with pytest.raises(ValueError, match="Invalid saved UV correspondence"):
        mesh.geometry(
            {
                "v": np.zeros((3, 3)),
                "faces": np.array([[0, 1, 2]]),
                "uv": np.zeros((2, 2)),
            },
            "v",
        )

    # verify_obj(): comments/blank lines, bad UV index, bad coords, incomplete counts
    model = {
        "positions": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "indices": np.array([[0, 1, 2]]),
        "flat": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
    }
    mesh.verify_obj(b"# header\n\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n", model)
    with pytest.raises(ValueError, match="UV indices differ"):
        mesh.verify_obj(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/2 2/2 3/3\n", model)
    with pytest.raises(ValueError, match="coordinates differ"):
        mesh.verify_obj(b"v 9 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", model)
    with pytest.raises(ValueError, match="Incomplete OBJ correspondence"):
        mesh.verify_obj(b"v 0 0 0\nv 1 0 0\nv 0 1 0\n", model)
    with pytest.raises(ValueError, match="Incomplete OBJ texture coordinates"):
        mesh.verify_obj(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2/2 3/3\n", model)


def test_mesh_chart_original_surface_pack_describe_and_render(tmp_path, monkeypatch):
    from studio_science import mesh
    from studio_science.errors import ScienceError

    # Chart error cases: unsupported algorithm, missing sqlite row, mismatched face count
    cdir, cname = _make_chart(tmp_path / "c1")
    (cdir / "IDENTITY.json").write_text(json.dumps({"algorithm": "unknown"}))
    with pytest.raises(ValueError, match="Unsupported chart publication"):
        mesh.chart_record(cdir / f"{cname}.obj")

    cdir2, cname2 = _make_chart(tmp_path / "c2")
    with pytest.raises(ValueError, match="not committed"):
        mesh.chart_record(cdir2 / "chart-999.obj")

    cdir3, cname3 = _make_chart(tmp_path / "c3", face_count_override=5)
    with pytest.raises(ValueError, match="face count differs"):
        mesh.load_chart(tmp_path / "c3", cdir3 / f"{cname3}.obj")

    # Original error cases: missing identity, mask size mismatch, invalid pitch, invalid notice record
    lvl_noid = _make_original(tmp_path / "o1", with_identity=False)
    with pytest.raises(ValueError, match="no mesh identity"):
        mesh.original_record(lvl_noid / "map.npz")

    lvl_mask = _make_original(tmp_path / "o2", mask_size=(2, 2))
    with pytest.raises(ValueError, match="dimensions differ"):
        mesh.load_original(tmp_path / "o2", lvl_mask / "map.npz")

    lvl_pitch = _make_original(tmp_path / "o3", pitch=0.0)
    with pytest.raises(ValueError, match="Invalid saved texture pitch"):
        mesh.load_original(tmp_path / "o3", lvl_pitch / "map.npz")

    with pytest.raises(ValueError, match="Invalid saved mapping/coverage record"):
        mesh.original_notice({"mapping": "bad"})

    # Surface branches: bad schema, non-PASS projection, UV topology mismatch, bad grid pitch/shape
    s_bad = _make_surface(tmp_path / "s1", schema="wrong")
    with pytest.raises(ValueError, match="not complete"):
        mesh.surface_record(s_bad / "surface.obj")

    s_nopass = _make_surface(tmp_path / "s2", projection_status="FAIL")
    m_nopass = mesh.load_surface(tmp_path / "s2", s_nopass / "surface.obj")
    assert "flat" not in m_nopass

    s_topo = _make_surface(tmp_path / "s3", uv_faces=np.array([[0, 2, 1]], dtype=np.int64))
    with pytest.raises(ValueError, match="UV topology differs"):
        mesh.load_surface(tmp_path / "s3", s_topo / "surface.obj")

    s_pitch = _make_surface(tmp_path / "s4", pitch=-1.0)
    with pytest.raises(ValueError, match="Invalid raster transform"):
        mesh.load_surface(tmp_path / "s4", s_pitch / "surface.obj")

    s_dim = _make_surface(tmp_path / "s5", valid_shape=(2, 2))
    with pytest.raises(ValueError, match="Raster/texture dimensions differ"):
        mesh.load_surface(tmp_path / "s5", s_dim / "surface.obj")

    # pack(): coordinates overflowing float32
    with pytest.raises(ValueError, match="exceed float32"):
        mesh.pack(
            {
                "positions": np.array([[-1e300, 0.0, 0.0], [1e300, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                "indices": np.array([[0, 1, 2]]),
            }
        )

    # describe(): surface family (surface.obj + receipt.json), uncommitted obj, original family (map.npz)
    s_ok = _make_surface(tmp_path / "s_desc")
    desc_surf = mesh.describe(str(tmp_path / "s_desc"), str(s_ok / "surface.obj"))
    assert desc_surf["family"] == "surface"
    assert desc_surf["flat"] is True
    assert desc_surf["textured"] is True
    assert desc_surf["texture"] == {"width": 4, "height": 4}
    assert desc_surf["error"] is None

    plain_obj = tmp_path / "plain.obj"
    plain_obj.write_text("v 0 0 0\n")
    desc_uncommitted = mesh.describe(str(tmp_path), str(plain_obj), uncommitted_ok=False)
    assert "Uncommitted mesh" in desc_uncommitted["error"]

    lvl_ok = _make_original(tmp_path / "o_ok")
    desc = mesh.describe(str(tmp_path / "o_ok"), str(lvl_ok / "map.npz"))
    assert desc["family"] == "original"
    assert desc["flat"] is True
    assert desc["textured"] is True
    assert desc["texture"] == {"width": 4, "height": 2}
    assert desc["error"] is None
    assert "Mapped faces: 1 / 1." in desc["notice"]

    with monkeypatch.context() as mp:
        mp.setattr(mesh, "ENCODED", 1)
        desc_big = mesh.describe(str(tmp_path / "o_ok"), str(lvl_ok / "map.npz"))
        assert "256MiB" in desc_big["error"]

    # Missing texture -> texture_error = "CT texture unavailable"
    (lvl_ok / "image.png").unlink()
    desc_notex = mesh.describe(str(tmp_path / "o_ok"), str(lvl_ok / "map.npz"))
    assert desc_notex["texture_error"] == "CT texture unavailable"

    # Symlink parent between root and surface dir -> first try succeeds (relative to surface dir),
    # then texture secure_join from root raises SYMLINK_REJECTED (422) which is re-raised.
    sym_root = tmp_path / "sym_root"
    sym_root.mkdir()
    real_sub = sym_root / "real"
    s_sym = _make_surface(real_sub)
    link_sub = sym_root / "linked"
    link_sub.symlink_to(real_sub)
    with pytest.raises(ScienceError) as exc:
        mesh.describe(str(sym_root), str(link_sub / s_sym.name / "surface.obj"))
    assert exc.value.status != 404

    # render(): geometry, texture, and texture unavailable error
    c_tex_dir, c_tex_name = _make_chart(tmp_path / "c_render", texture=True)
    geom_bytes, geom_mime = mesh.render(
        str(tmp_path / "c_render"), str(c_tex_dir / f"{c_tex_name}.obj"), "chart", "geometry"
    )
    assert geom_mime == "application/octet-stream" and len(geom_bytes) > 16
    tex_bytes, tex_mime = mesh.render(
        str(tmp_path / "c_render"), str(c_tex_dir / f"{c_tex_name}.obj"), "chart", "texture"
    )
    assert tex_mime == "image/png" and tex_bytes.startswith(b"\x89PNG")

    c_notex_dir, c_notex_name = _make_chart(tmp_path / "c_notex", texture=False)
    with pytest.raises(ValueError, match="CT texture unavailable"):
        mesh.render(str(tmp_path / "c_notex"), str(c_notex_dir / f"{c_notex_name}.obj"), "chart", "texture")


# ---------------------------------------------------------------------------
# studio_science.probes
# ---------------------------------------------------------------------------


def test_probes_helpers_flatten_settings_lasagna_and_field_continuation(tmp_path, monkeypatch):
    from studio_contracts import snapshot as contract_snapshot
    from studio_science import probes

    # _resolve with empty/None
    assert probes._resolve(None) is None
    assert probes._resolve("") is None

    # cli_paths falls back when load_contract raises FileNotFoundError
    with monkeypatch.context() as mp:
        mp.setattr(contract_snapshot, "load_contract", lambda: (_ for _ in ()).throw(FileNotFoundError("no snap")))
        mp.setenv("WINDING_FIELD_CLI_PYTHON", sys.executable)
        mp.delenv("WINDING_FIELD_CLI_BIN", raising=False)
        py, console = probes.cli_paths()
        assert py == sys.executable
        assert console is None

    # _gpu_names: no nvidia-smi, OSError, non-zero exit, success
    with monkeypatch.context() as mp:
        mp.setattr(probes.shutil, "which", lambda name: None)
        assert probes._gpu_names() == []
        mp.setattr(probes.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
        mp.setattr(probes.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(OSError("no smi")))
        assert probes._gpu_names() == []
        mp.setattr(probes.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1, stdout="err"))
        assert probes._gpu_names() == []
        mp.setattr(
            probes.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="RTX 4090\n\nA100\n")
        )
        assert probes._gpu_names() == ["RTX 4090", "A100"]

    # _torch_state: None, OSError, success
    assert probes._torch_state(None) is None
    with monkeypatch.context() as mp:
        mp.setattr(probes.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(OSError("boom")))
        assert probes._torch_state(sys.executable) is None
        mp.setattr(
            probes.subprocess,
            "run",
            lambda *a, **kw: SimpleNamespace(returncode=0, stdout=json.dumps(["2.6.0", True, False])),
        )
        assert probes._torch_state(sys.executable) == ["2.6.0", True, False]

    # _vc_reader_ready: None and OSError
    assert probes._vc_reader_ready(None) is False
    with monkeypatch.context() as mp:
        mp.setattr(probes.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(OSError("boom")))
        assert probes._vc_reader_ready(sys.executable) is False

    # flatten_settings: missing python, failure exit, success JSON
    with monkeypatch.context() as mp:
        mp.setattr(probes, "cli_paths", lambda: (None, None))
        with pytest.raises(ValueError, match="No CLI interpreter"):
            probes.flatten_settings("/cfg.yaml")
        mp.setattr(probes, "cli_paths", lambda: (sys.executable, None))
        mp.setattr(probes.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1, stdout=""))
        with pytest.raises(ValueError, match="could not read"):
            probes.flatten_settings("/cfg.yaml")
        mp.setattr(
            probes.subprocess,
            "run",
            lambda *a, **kw: SimpleNamespace(returncode=0, stdout=json.dumps({"flattening_solver": "lscm"})),
        )
        assert probes.flatten_settings("/cfg.yaml") == {"flattening_solver": "lscm"}

    # lasagna: timeout with ProcessLookupError on killpg, and OSError on Popen
    with monkeypatch.context() as mp:
        mp.setattr(probes, "cli_paths", lambda: (sys.executable, None))

        class FakeProc:
            pid = 99999
            returncode = -9

            def __init__(self):
                self._calls = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def communicate(self, timeout=None):
                self._calls += 1
                if self._calls == 1:
                    raise subprocess.TimeoutExpired("python", 1)
                return ("", "")

        mp.setattr(probes.subprocess, "Popen", lambda *a, **kw: FakeProc())
        mp.setattr(probes.os, "killpg", lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()))
        assert probes.lasagna(None) == "Lasagna runtime check timed out."

        mp.setattr(probes.subprocess, "Popen", lambda *a, **kw: (_ for _ in ()).throw(OSError("exec failed")))
        assert "Cannot check Lasagna runtime" in (probes.lasagna(None) or "")

    # field_continuation: missing python, stderr failure, empty-stderr failure, success
    with monkeypatch.context() as mp:
        mp.setattr(probes, "cli_paths", lambda: (None, None))
        with pytest.raises(ValueError, match="CUDA Python runtime is unavailable"):
            probes.field_continuation(str(tmp_path))
        mp.setattr(probes, "cli_paths", lambda: (sys.executable, None))
        mp.setattr(
            probes.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1, stderr="bad run\n", stdout="")
        )
        with pytest.raises(ValueError, match="bad run"):
            probes.field_continuation(str(tmp_path))
        mp.setattr(probes.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1, stderr="", stdout=""))
        with pytest.raises(ValueError, match="Field continuation runtime unavailable"):
            probes.field_continuation(str(tmp_path))
        mp.setattr(
            probes.subprocess,
            "run",
            lambda *a, **kw: SimpleNamespace(returncode=0, stderr="", stdout=json.dumps({"budget": 8})),
        )
        assert probes.field_continuation(str(tmp_path)) == {"budget": 8}
