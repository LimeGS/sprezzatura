"""Bounded surface and angular-grid parity against independently executed Python paths."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from winding_field import geometry_native as native
from winding_field import native_mesh, spiral_raster, surface_mesh
from winding_field.util import file_sha


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    requested = os.environ.get("WF_GEOMETRY_LIBRARY")
    if requested is not None:
        return Path(requested).resolve(strict=True)
    library = tmp_path_factory.mktemp("native-geometry") / "geometry.so"
    source = Path(native.__file__).parent / "native" / "geometry.cpp"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++20",
            "-O2",
            "-shared",
            "-fPIC",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
    )
    return library


@pytest.fixture
def engine(library, monkeypatch):
    monkeypatch.setenv("WF_GEOMETRY_LIBRARY", str(library))
    return native.configured()


def equal_arrays(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


def test_native_mask_shift_and_precision_signals(engine, monkeypatch):
    rng = np.random.default_rng(12)
    shape = (7, 9, 4)
    values = rng.normal(size=shape)[:, :, ::-1]
    valid = rng.random(shape) > 0.16
    values[~valid] = np.nan
    monkeypatch.delenv("WF_GEOMETRY_LIBRARY")
    mask, low, high = surface_mesh._prepare_tile(values, valid)
    got, a, b = engine.prepare(values, valid)
    np.testing.assert_array_equal(got, mask)
    assert (a, b) == (low, high)
    np.testing.assert_array_equal(
        engine.shift(values, valid, low), np.where(valid, values - low, 0).astype("f4")
    )
    assert engine.prepare(values, np.zeros(shape, bool)) == (None, np.inf, -np.inf)
    with pytest.raises(ValueError, match="array shape"):
        engine.prepare(values, valid[:, :-1])
    valid.fill(True)
    with pytest.raises(surface_mesh._LatticePrecisionError, match="underflows"):
        engine.shift(np.full(shape, 1e-50), valid, 0)
    with pytest.raises(ValueError, match="finite float32"):
        engine.shift(np.full(shape, 1e50), valid, 0)


def test_node_edge_and_interior_keys_and_invalid_vertices(engine, monkeypatch):
    values = np.arange(27).reshape(3, 3, 3).astype("f8")
    vertices = np.array(
        [[0, 0, 1], [0, 0, 1.01], [0, 0, 0.99], [0, 0.3, 0], [0.2, 0, 0], [0.1, 0.7, 1]]
    )
    args = (np.array([3, 12, 27]), 1.0, np.array([-14.2, 12, 0]), np.array([2, 1.1, 0.5]))
    monkeypatch.delenv("WF_GEOMETRY_LIBRARY")
    reference = surface_mesh._tile_vertices_vectorized(values, vertices, *args)
    equal_arrays(engine.vertices(values, vertices, *args), reference)
    with pytest.raises(surface_mesh._LatticePrecisionError, match="rounded"):
        engine.vertices(values, [[0, 0, 0]], *args)
    for v in ([-1, 0, 0], [0, np.nan, 0], [0, 0, 2.5], [0, 1, 3]):
        with pytest.raises(ValueError, match="invalid native geometry"):
            engine.vertices(values, [v], *args)


@pytest.mark.parametrize("level", [0.0, 1e9 + 1e-4, 100.0 - 2e-7])
def test_global_lattice_welding_matches_after_subdivision(library, monkeypatch, level):
    if level == 0:
        values = np.random.default_rng(473).normal(size=(9, 10, 11))
    else:
        values = np.broadcast_to(np.arange(129.0), (3, 3, 129))
        if level > 1e9:
            values = values + 1e9
    valid = np.ones(values.shape, bool)
    valid[1, 1, 1] = False
    args = (
        values,
        valid,
        np.array([5, 0, 12]),
        level,
        np.array([10, -9, 7]),
        np.array([1.2, 3, 5]),
    )
    monkeypatch.delenv("WF_GEOMETRY_LIBRARY", raising=False)
    reference = surface_mesh._tile_mesh_packed(*args)
    monkeypatch.setenv("WF_GEOMETRY_LIBRARY", str(library))
    equal_arrays(surface_mesh._tile_mesh_packed(*args), reference)


def test_open_cut_and_candidate_order_across_output_blocks(engine):
    # A degenerate face, an open-cut face, a face larger than one output
    # block, then the opposite winding. Include negative rows and EPS ties.
    u = np.array([0.00005, 480, 0, 1023.0])
    w = np.array([-1, -1, 420, 0.0])
    faces = np.array([[0, 1, 1], [0, 1, 3], [0, 1, 2], [2, 1, 0]], np.int32)
    vertices = np.random.default_rng(439).random((4, 3))[:, ::-1]
    rank = np.arange(len(faces))
    tri, col, row, points, r = spiral_raster._reference_hits(vertices, faces, u, w, 1024, rank)
    actual = engine.hits(vertices, faces, u, w, 1024, spiral_raster.EPS)
    assert len(points) > 2 * native._HITS
    equal_arrays(actual, (r[tri], col, row, points))
    assert engine.hits(vertices, faces[:2], u, w, 1024, spiral_raster.EPS) is None
    with pytest.raises(ValueError, match="invalid native geometry"):
        engine.hits(vertices, [[0, 1, 4]], u, w, 1024, spiral_raster.EPS)


def test_folded_nodes_use_distance_then_area_then_stable_order(engine):
    xyz = np.arange(18.0).reshape(-1, 3)
    node = [1, 0, 1, 0, 0, 3]
    args = (
        node,
        np.argsort(node, kind="stable"),
        [2, 4, 4, 3, 3, 1],
        [1, 10, 2, 1, 1, 0],
        [3, 3, 1, 2],
        xyz,
    )
    actual = engine.resolve(*args)
    np.testing.assert_array_equal(actual[[0, 1, 3]], xyz[[3, 2, 5]])
    assert np.isnan(actual[2]).all()
    with pytest.raises(ValueError, match="invalid native geometry"):
        engine.resolve(node, [-1, 0, 1, 2, 3, 4], *args[2:])


def test_welded_mesh_binary_binding_and_parallel_identity(library, monkeypatch, tmp_path):
    from test_native_mesh import Field, compare
    from winding_field.surface_parallel import _mesh_identity

    field = Field()
    expected, actual = tmp_path / "expected", tmp_path / "actual"
    monkeypatch.delenv("WF_GEOMETRY_LIBRARY", raising=False)
    native_mesh.extract_mesh(field, expected, [0.0], tile=3)
    monkeypatch.setenv("WF_GEOMETRY_LIBRARY", str(library))
    mesh = native_mesh.extract_mesh(field, actual, [0.0], tile=3)
    compare(expected, actual)
    assert mesh["identity"]["native_geometry"]["library_sha256"] == file_sha(library)
    assert mesh["identity"] == _mesh_identity(field.identity, 0.0, 3)
    monkeypatch.delenv("WF_GEOMETRY_LIBRARY")
    before = file_sha(actual / "mesh.sqlite")
    with pytest.raises(ValueError, match="identity differs"):
        native_mesh.extract_mesh(field, actual, [0.0], tile=3, resume=True)
    assert file_sha(actual / "mesh.sqlite") == before


@pytest.mark.parametrize("hand", [-1, 1])
def test_spiral_files_and_recipe_match_every_turn(library, monkeypatch, tmp_path, hand):
    from test_spiral_grid import recipe
    from winding_field.spiral_grid import extract_spiral

    config = recipe(tmp_path, h=hand)
    monkeypatch.delenv("WF_GEOMETRY_LIBRARY", raising=False)
    reference = extract_spiral(config, [2, 3], tmp_path / "reference")
    monkeypatch.setenv("WF_GEOMETRY_LIBRARY", str(library))
    actual = extract_spiral(config, [2, 3], tmp_path / "actual")
    assert [t["files"] for t in actual["per_turn"]] == [t["files"] for t in reference["per_turn"]]
    assert actual["pairs"] == reference["pairs"]
    saved = json.loads((tmp_path / "actual/SPIRAL_RECIPE.json").read_bytes())
    assert saved["numeric_contract"]["native_geometry"]["library_sha256"] == file_sha(library)
    monkeypatch.delenv("WF_GEOMETRY_LIBRARY")
    with pytest.raises(ValueError, match="native geometry differs"):
        native.for_recipe(saved)
    with pytest.raises(ValueError, match="identical spiral recipe"):
        extract_spiral(config, [2, 3], tmp_path / "actual", resume=True)


def test_explicit_library_never_silently_changes(library, monkeypatch, tmp_path):
    path = tmp_path / "replacement.so"
    monkeypatch.setenv("WF_GEOMETRY_LIBRARY", str(path))
    with pytest.raises(FileNotFoundError):
        surface_mesh._prepare_tile(np.zeros((2, 2, 2)), np.ones((2, 2, 2), bool))
    path.write_bytes(library.read_bytes())
    assert native.identity()["native_geometry"]["library_sha256"] == file_sha(library)
    new = tmp_path / "new.so"
    new.write_bytes(b"wrong")
    new.replace(path)
    with pytest.raises(RuntimeError, match="changed"):
        native.configured()


def test_grouped_median_fallback_and_missing_rows(engine, monkeypatch):
    from winding_field.spiral_turns import _fill_seam_rows

    radii = np.array([2.0, 4, 1, 0, 0.5, -1, 9])
    np.testing.assert_array_equal(engine.medians(radii, [0, 2, 5, 6]), [3.0, 0.5, -1.0, 9.0])
    with pytest.raises(ValueError, match="invalid native geometry"):
        engine.medians(radii, [0, 7])
    monkeypatch.delenv("WF_GEOMETRY_LIBRARY")
    actual = np.zeros((9, 4, 3))[:, ::-1]
    actual[:, :, 2] = np.arange(9)[:, None]
    actual[[1, 3, 5, 6], :] = np.nan
    actual[0, 2] = np.nan
    actual[4, 1, 0] = 5
    valid = np.isfinite(actual[:, :, 0])
    occupied = valid.any(axis=1)
    expected = actual.copy()
    rows, mask = _fill_seam_rows(valid, expected, occupied, max_jump=2)
    got_rows, got_mask = engine.seams(valid, actual, occupied, 2)
    assert got_rows == rows == [1, 3]
    equal_arrays((got_mask, actual), (mask, expected))
