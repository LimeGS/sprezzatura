"""Compare the C++ workflow with installed scientific reference routines on CPU."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import igl
import numpy as np
import tifffile
from skimage.filters import threshold_otsu
from winding_field import (
    geometry_native,
    spiral_raster,
    spiral_sheets,
    surface_export,
    surface_mesh,
)
from winding_field.flattening import native_sheet, original
from winding_field.flattening.topology import edge_groups


def mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the indexed subset emitted by write_obj, preserving face order."""
    vertices, faces, uv = [], [], []
    for row in path.read_text().splitlines():
        if row.startswith("v "):
            vertices.append([float(s) for s in row.split()[1:]])
        elif row.startswith("vt "):
            uv.append([float(s) for s in row.split()[1:]])
        elif row.startswith("f "):
            faces.append([int(s.split("/")[0]) - 1 for s in row.split()[1:]])
    return np.asarray(vertices), np.asarray(faces), np.asarray(uv)


def area_vectors(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = v[f.T]
    return np.cross(b - a, c - a) * 0.5


def disk_maps(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Reference equations for an already open disk with no cuts or seam copies."""
    boundary = igl.boundary_loop(f)
    circle = igl.map_vertices_to_circle(v, boundary)
    adjacency = igl.adjacency_matrix(f).astype(float)
    uv, report = native_sheet._dirichlet(adjacency, boundary, circle, None)
    tutte, scaling = original.scale_uv_to_world(v, f, uv)
    mvc, _ = native_sheet._mean_value_step(
        v, f, boundary, tutte, report, scaling["world_units_per_uv_unit"], None, None
    )
    # Use libigl element ARAP with the same automatic pins and iteration count.
    left = boundary[np.lexsort((boundary, mvc[boundary, 1], mvc[boundary, 0]))[0]]
    d2 = np.sum((mvc[boundary] - mvc[left]) ** 2, axis=1)
    pins = np.array([left, boundary[d2 == d2.max()].min()], np.int32)
    data = igl.ARAPData()
    data.energy = igl.ARAP_ENERGY_TYPE_ELEMENTS
    data.with_dynamics = False
    data.max_iter = 1
    igl.arap_precomputation(v, f, 2, pins, data)
    data.max_iter = 1
    arap = mvc.copy()
    for _ in range(20):
        arap = igl.arap_solve(mvc[pins], data, arap)
    np.testing.assert_array_equal(arap[pins], mvc[pins])
    return boundary, {"tutte": tutte, "mvc": mvc, "arap": arap}


FOLD_WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8, 8.5, 9, 12, 16, 24)


class Geometry(unittest.TestCase):
    def setUp(self) -> None:
        self.assertIsNone(geometry_native.configured(), "use the NumPy geometry oracle")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "empty").mkdir()

    def invoke(
        self, operation: str, config: dict, name: str, *, error: str | None = None
    ) -> Path:
        job = self.root / (name + ".json")
        job.write_text(json.dumps(config, allow_nan=False))
        output = self.root / name
        result = subprocess.run(
            [binary, *operation.split(), "--config", job, "--output", output],
            cwd=self.root,
            env={
                "PATH": str(self.root / "empty"),
                "HOME": str(self.root),
                "LC_ALL": "C",
            },
            text=True,
            capture_output=True,
            check=False,
        )
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        else:
            self.assertEqual(result.returncode, 1, result.stderr or result.stdout)
            self.assertIn(error, result.stderr)
        return output

    def write_mesh(self, v: np.ndarray, f: np.ndarray) -> None:
        with (self.root / "mesh.obj").open("w") as stream:
            for p in v:
                print("v", *p, file=stream)
            for row in f:
                print("f", *(row + 1), file=stream)

    def test_disk_solvers(self) -> None:
        for n in (4, 6, 9):
            y, x = np.indices((n, n), float).reshape(2, -1)
            v = np.column_stack(
                (x + y * 0.03, 1.1 * y, np.sin(x / 2) * np.cos(y / 2) * 0.2)
            )
            i = np.flatnonzero((x < n - 1) & (y < n - 1))
            first = np.column_stack((i, i + 1, i + n + 1))
            second = np.column_stack((i, i + n + 1, i + n))
            f = np.stack((first, second), axis=1).reshape(-1, 3)
            self.write_mesh(v, f)
            boundary, references = disk_maps(v, f)
            for method, expected in references.items():
                with self.subTest(size=n, method=method):
                    job = {
                        "schema": "sprezzatura-chart-v1",
                        "mesh": "mesh.obj",
                        "method": method,
                    }
                    out = self.invoke("prepare-chart", job, method + str(n))
                    xyz, faces, uv = mesh(out / "mesh.obj")
                    np.testing.assert_array_equal(xyz, v)
                    np.testing.assert_array_equal(faces, f)
                    np.testing.assert_array_equal(
                        np.load(out / "parent.npy"), np.arange(n * n)
                    )
                    np.testing.assert_array_equal(
                        np.load(out / "boundary.npy"), boundary
                    )
                    np.testing.assert_allclose(uv, expected, rtol=0, atol=1e-9)
                    _, _, quality = original.face_quality(v, f, expected)
                    self.assertEqual(quality["inverted_or_invalid_area_fraction"], 0)
                    receipt = json.loads((out / "CHART.json").read_text())
                    self.assertEqual(
                        receipt["metric_pass"],
                        quality["p95_valid_face_metric_distortion"] <= 0.02,
                    )
                    print(
                        method, n, "max UV error", float(np.max(np.abs(uv - expected)))
                    )

    def test_fold_with_empty_margins(self) -> None:
        for width in FOLD_WIDTHS:
            with self.subTest(smoothing_um=width):
                self.compare_fold(4, 1, width, ((0, 7), (0, 20), (-13, 20), (-4, 16)))

    def test_symmetric_folds(self) -> None:
        for columns in (32, 45, 64, 127, 256):
            for width in FOLD_WIDTHS:
                with self.subTest(columns=columns, smoothing_um=width):
                    self.compare_fold(5, 3, width, ((0, 7),), columns)

    def test_wide_symmetric_folds(self) -> None:
        # Include one kernel-only packed transform, and one whose padded
        # angular length also packs the data transform.
        for columns, width in ((1024, 6), (1025, 8.5), (2048, 9), (10000, 12)):
            with self.subTest(columns=columns, smoothing_um=width):
                self.compare_fold(5, 3, width, ((0, 7),), columns)

    def probe_symmetric_folds(self) -> None:
        """Keep the original 32-column diagnostic callable by name."""
        for width in FOLD_WIDTHS:
            with self.subTest(smoothing_um=width):
                self.compare_fold(5, 3, width, ((0, 7),))

    def compare_fold(
        self,
        inner_last: int,
        outer_first: int,
        width: float,
        windows: tuple[tuple[int, int], ...],
        columns: int = 32,
    ) -> None:
        def strip(
            low: float, high: float, radius: float
        ) -> tuple[np.ndarray, np.ndarray]:
            theta, z = np.meshgrid(
                (np.arange(columns) + 0.5) * np.pi / (columns / 2), [low, high]
            )
            v = np.stack((radius * np.cos(theta), radius * np.sin(theta), z), axis=2)
            i = np.arange(columns - 1)
            f = np.vstack(
                (
                    np.column_stack((i, i + 1, i + columns + 1)),
                    np.column_stack((i, i + columns + 1, i + columns)),
                )
            )
            return v.reshape(-1, 3), f

        inner, first = strip(0, inner_last, 110)
        outer, second = strip(outer_first, 6, 180)
        v = np.vstack((inner, outer))
        f = np.vstack((first, second + len(inner)))
        self.write_mesh(v, f)
        axis = [[0, 0, -16], [0, 0, 20]]
        recipe = {
            "nth": columns,
            "umbilicus": axis,
            "smoothing_um": width,
            "min_area_mm2": 0,
            "geometry": {"voxel_um": 1},
        }
        areas = np.linalg.norm(area_vectors(v, f), axis=1)
        ref = spiral_raster.rasterise(v, f, areas, recipe, (0, 1))
        self.assertEqual(ref["rows"], [0, 7])
        if (inner_last, outer_first, width) == (4, 1, 4):
            np.testing.assert_array_equal(
                np.linalg.norm(ref["xyz"][:, 0, :2], axis=-1).round(),
                [110] * 3 + [180] * 4,
            )
        for start, rows in windows:
            with self.subTest(start=start, rows=rows):
                grid = {
                    "shape_zyx": [2] * 3,
                    "origin_xyz": [0] * 3,
                    "spacing_xyz": [1] * 3,
                }
                spiral = {
                    "umbilicus": axis,
                    "columns": columns,
                    "rows": rows,
                    "z_start": start,
                    "z_step": 1,
                    "smoothing_um": width,
                }
                job = {
                    "schema": "sprezzatura-native-v1",
                    "frame": "fold",
                    "calibration": "synthetic",
                    "sheet_step": 1,
                    "grid": grid,
                    "mesh": "mesh.obj",
                    "surface": {"spiral": spiral},
                }
                root = (
                    self.invoke("run", job, f"fold-{columns}-{width}-{start}-{rows}")
                    / "flatten/data"
                )
                xyz = np.load(root / "xyz.npy")
                expected = np.full((rows, columns, 3), np.nan)
                expected[-start : 7 - start] = ref["xyz"]
                mask = np.isfinite(expected).all(-1)
                np.testing.assert_array_equal(np.load(root / "mask.npy"), mask)
                error = np.linalg.norm(xyz[mask] - expected[mask], axis=-1)
                print(
                    f"fold columns={columns} width={width} start={start} rows={rows}",
                    f"nodes over 1e-9 um {np.sum(error > 1e-9)}/{len(error)}",
                    f"max distance {error.max()} um",
                )
                np.testing.assert_allclose(error, 0, rtol=0, atol=1e-9)
                np.testing.assert_allclose(xyz, expected, rtol=0, atol=1e-9)
                normals = np.load(root / "normals.npy")
                self.assertTrue(np.isnan(normals[~mask]).all())
                self.assertTrue(
                    (np.sum(normals[mask, :2] * expected[mask, :2], axis=1) > 0).all()
                )

    def test_harmonic_repair_and_grid_mesh(self) -> None:
        z, col = np.indices((12, 24))
        angle = (col + 0.5) * np.pi / 12
        radius = 40 + 0.05 * z + np.sin(angle) * z * 0.02
        xyz = np.stack((radius * np.cos(angle), radius * np.sin(angle), 2 * z), axis=2)
        xyz[0, 0] = np.nan
        xyz[3:5, 3:5] = np.nan
        xyz[6, 11] = np.nan
        xyz[8, 16:21] = np.nan
        mask = np.isfinite(xyz).all(-1)
        np.save(self.root / "xyz.npy", xyz)
        np.save(self.root / "mask.npy", mask)
        expected, filled = spiral_sheets.fill_small_holes(xyz, 4)
        self.assertEqual(filled.sum(), 5)
        job = {
            "schema": "sprezzatura-splice-v1",
            "h": 1,
            "z_origin_um": 0,
            "z_step_um": 2,
            "umbilicus": [[0, 0, 0], [0, 0, 22]],
            "turns": [{"turn": 0, "xyz": "xyz.npy", "mask": "mask.npy"}],
            "patches": [],
            "fill_max_nodes": 4,
            "write_mesh": True,
        }
        out = self.invoke("splice-turns", job, "spliced")
        actual = np.load(out / "turn_0_xyz.npy")
        np.testing.assert_array_equal(np.load(out / "turn_0_filled.npy"), filled)
        np.testing.assert_array_equal(np.load(out / "turn_0_valid.npy"), mask | filled)
        np.testing.assert_array_equal(actual[mask], xyz[mask])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        v, f, _ = mesh(out / "turn_0.obj")
        ref_v, ref_f, _ = spiral_sheets.grid_mesh(expected)
        np.testing.assert_array_equal(f, ref_f)
        np.testing.assert_allclose(v, ref_v, rtol=0, atol=1e-12)
        print(
            "repair",
            len(f),
            "faces, max XYZ error",
            float(np.nanmax(abs(actual - expected))),
        )

    def test_otsu_calibration(self) -> None:
        for dtype in (np.float16, np.float32, np.float64, np.uint16):
            with self.subTest(dtype=dtype):
                row = np.arange(5, dtype=dtype)
                if dtype != np.uint16:
                    row = row * dtype(0.01) + dtype(0.015)
                ct = np.tile(row, (2, 4, 1))
                np.save(self.root / "ct.npy", ct)
                expected = float(threshold_otsu(ct.ravel()))
                job = {
                    "schema": "sprezzatura-native-v1",
                    "frame": "ramp",
                    "calibration": "synthetic",
                    "sheet_step": 1,
                    "grid": {
                        "shape_zyx": ct.shape,
                        "origin_xyz": [0] * 3,
                        "spacing_xyz": [1] * 3,
                    },
                    "ct": "ct.npy",
                }
                name = "otsu-" + dtype.__name__
                out = self.invoke("scroll prepare", job, name)
                receipt = json.loads((out / "PREPARE.json").read_text())
                self.assertEqual(receipt["threshold"], expected)
                reference = self.invoke(
                    "scroll prepare", job | {"threshold": expected}, name + "-fixed"
                )
                for key in ("target.npy", "weights.npy", "observed.npy"):
                    np.testing.assert_array_equal(
                        np.load(out / "complete" / key),
                        np.load(reference / "complete" / key),
                    )
                if dtype != np.uint16:
                    ct.fill(1)
                    ct[..., -1] = np.nextafter(dtype(1), dtype(2))
                    with self.assertRaisesRegex(ValueError, "Too many bins"):
                        threshold_otsu(ct.ravel())
                    np.save(self.root / "ct.npy", ct)
                    rejected = self.invoke(
                        "scroll prepare",
                        job,
                        name + "-narrow",
                        error="repeated CT histogram edge",
                    )
                    self.assertFalse((rejected / "PREPARE.json").exists())

    def test_masked_plane_components_and_holes(self) -> None:
        # The missing row splits the plane. A separate missing node removes
        # four cells in only the first component, across a slab boundary.
        shape = (8, 13, 3)
        field = np.indices(shape, dtype=float)[2]
        valid = np.ones(shape, bool)
        valid[:, 7, :] = False
        valid[3, 3, :] = False
        field[~valid] = np.nan
        np.save(self.root / "field.npy", field)
        np.save(self.root / "valid.npy", valid)
        origin, spacing = [10, -20, 32], [2, 3, 4]
        grid = {"shape_zyx": shape, "origin_xyz": origin, "spacing_xyz": spacing}
        job = {
            "schema": "sprezzatura-native-v1",
            "frame": "masked-plane",
            "calibration": "synthetic",
            "sheet_step": 1,
            "grid": grid,
            "field": "field.npy",
            "mask": "valid.npy",
        }
        for level in (1.0, 1.25):
            _, v, f = surface_mesh._tile_mesh(
                field,
                valid,
                np.zeros(3, int),
                level,
                np.array(origin),
                np.array(spacing),
            )
            for depth in (0, 1, 3):
                with self.subTest(level=level, slab_cells=depth):
                    surface = {"level": level, "width": 31, "height": 29}
                    if depth:
                        surface["slab_cells"] = depth
                    out = self.invoke(
                        "run", job | {"surface": surface}, f"masked-{level}-{depth}"
                    )
                    xyz, faces, uv = mesh(out / "flatten/data/uv.obj")
                    parts = self.plane_parts(xyz, faces)
                    self.assertEqual(parts, self.plane_parts(v, f))
                    self.assertEqual([p[1] for p in parts], [2, 1])
                    _, scientific, quality = original.face_quality(xyz, faces, uv)
                    self.assertTrue(scientific.all())
                    self.assertEqual(quality["inverted_or_invalid_area_fraction"], 0)

    def plane_parts(self, v: np.ndarray, f: np.ndarray) -> list[tuple]:
        count, labels = igl.facet_components(f)
        self.assertEqual(count, 2)
        parts = []
        for part in range(count):
            used, inverse = np.unique(f[labels == part], return_inverse=True)
            tri = inverse.reshape(-1, 3)
            points = v[used]
            areas = area_vectors(points, tri)
            self.assertTrue((areas[:, 0] > 0).all())
            loops = igl.boundary_loop_all(tri)
            self.assertEqual(igl.euler_characteristic(tri), 2 - len(loops))
            bounds = sorted(
                (tuple(points[loop].min(0)), tuple(points[loop].max(0)))
                for loop in loops
            )
            parts.append((bounds, len(loops), tuple(areas.sum(0))))
        return sorted(parts)

    def test_translated_uv_export(self) -> None:
        # At this chart origin the world pitch is smaller than one UV ulp.
        # The OBJ vertices, their texture coordinates and the grid are exact.
        vertices = np.array([[0, 0, 2], [4, 0, 2], [4, 4, 2], [0, 4, 2]], float)
        faces = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
        uv = vertices[:, :2] + [2**53, -(2**53)]
        with (self.root / "shifted.obj").open("x") as stream:
            np.savetxt(stream, vertices, fmt="v %.17g %.17g %.17g")
            np.savetxt(stream, uv, fmt="vt %.17g %.17g")
            for face in faces:
                print("f", *(f"{i}/{i}" for i in face + 1), file=stream)
        z, y, x = np.indices((5, 5, 5))
        ct = (x + 10 * y + 100 * z).astype(np.uint16)
        np.save(self.root / "ct.npy", ct)
        job = {
            "schema": "sprezzatura-native-v1",
            "frame": "shifted",
            "calibration": "synthetic",
            "sheet_step": 1,
            "grid": {
                "shape_zyx": ct.shape,
                "origin_xyz": [0, 0, 0],
                "spacing_xyz": [1, 1, 1],
            },
            "mesh": "shifted.obj",
            "ct": "ct.npy",
            "surface": {
                "flattening": "existing",
                "pitch_um": 1,
                "offsets_um": [-1, 0, 1],
            },
        }
        out = self.invoke("run", job, "shifted")
        xyz, tri, exported = mesh(out / "flatten/data/uv.obj")
        np.testing.assert_array_equal(xyz, vertices)
        np.testing.assert_array_equal(tri, faces)
        np.testing.assert_array_equal(exported, uv)
        # Independently interpolate in chart-local coordinates with libigl.
        row, col = np.indices((5, 5))
        points = np.column_stack((col.ravel(), row.ravel())).astype(float)
        owner = (row > col).ravel().astype(np.int64)
        corners = (uv - uv.min(axis=0))[faces[owner]]
        bc = igl.barycentric_coordinates(points, *corners.transpose(1, 0, 2))
        expected = igl.barycentric_interpolation(vertices, faces, bc, owner[:, None])
        segment = out / "render/data/tifxyz"
        np.testing.assert_array_equal(tifffile.imread(segment / "mask.tif"), 255)
        for i, axis in enumerate("xyz"):
            np.testing.assert_array_equal(
                tifffile.imread(segment / f"{axis}.tif"), expected[:, i].reshape(5, 5)
            )
        for i in range(3):
            layer = segment / "layers" / f"{i:04d}.tif"
            np.testing.assert_array_equal(tifffile.imread(layer), ct[i + 1])
            np.testing.assert_array_equal(
                tifffile.imread(layer.with_name(f"{i:04d}-mask.tif")), 255
            )

    def test_extraction_lscm_and_export(self) -> None:
        shape = (4, 5, 3)
        z, y, x = np.indices(shape)
        ct = (x + 10 * y + 100 * z).astype(np.uint16)
        field = x.astype(float)
        np.save(self.root / "field.npy", field)
        np.save(self.root / "ct.npy", ct)
        origin, spacing = [10, -20, 32], [2, 3, 4]
        grid = {"shape_zyx": shape, "origin_xyz": origin, "spacing_xyz": spacing}
        offsets = [-3, -0.5, 0, 1.5, 2]
        job = {
            "schema": "sprezzatura-native-v1",
            "frame": "plane",
            "calibration": "synthetic",
            "sheet_step": 1,
            "grid": grid,
            "field": "field.npy",
            "ct": "ct.npy",
            "surface": {
                "level": 1.25,
                "width": 13,
                "height": 13,
                "offsets_um": offsets,
            },
        }
        out = self.invoke("run", job, "plane")
        _, v, f = surface_mesh._tile_mesh(
            field,
            np.ones_like(field, bool),
            np.zeros(3, int),
            1.25,
            np.array(origin),
            np.array(spacing),
        )
        actual, faces, uv = mesh(out / "flatten/data/uv.obj")
        # Tetrahedra and Lewiner cubes can have different interior edges.
        np.testing.assert_array_equal(actual.min(0), v.min(0))
        np.testing.assert_array_equal(actual.max(0), v.max(0))
        np.testing.assert_array_equal(
            area_vectors(actual, faces).sum(0), area_vectors(v, f).sum(0)
        )
        self.assertTrue((area_vectors(actual, faces)[:, 0] > 0).all())
        ref = original.make_map(actual, faces)
        np.testing.assert_array_equal(ref["source_face_rows"], np.arange(len(faces)))
        np.testing.assert_array_equal(np.sort(ref["parent"]), np.arange(len(uv)))
        aligned = np.empty_like(uv)
        aligned[ref["parent"]] = ref["uv"]
        edges, _, _, _ = edge_groups(faces)

        def lengths(points: np.ndarray) -> np.ndarray:
            return np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)

        np.testing.assert_allclose(lengths(uv), lengths(aligned), rtol=0, atol=1e-8)
        self.assertTrue(ref["scientific"].all())
        segment = out / "render/data/tifxyz"
        voxels, meta = spiral_sheets.read_turn(segment, spiral_order=True)
        self.assertEqual(meta["voxel_um"], 2)
        self.assertEqual(meta["output_origin_xyz_um"], origin)
        self.assertEqual(meta["depth_offsets_um"], offsets)
        xyz = voxels * meta["voxel_um"] + meta["output_origin_xyz_um"]
        row, column = np.indices((13, 13))
        expected = np.stack(
            (np.full_like(row, 12.5, float), column - 20, row + 32), axis=2
        )
        np.testing.assert_allclose(xyz, expected, rtol=0, atol=1e-8)
        normals = np.broadcast_to([1.0, 0.0, 0.0], expected.shape)
        frame = {"frame": "plane", "voxel_um": 1}
        values, mask, _ = surface_export.sample_ct_stack(
            ct, grid | frame, expected, normals, offsets, **frame
        )
        for i in range(len(offsets)):
            layer = segment / "layers" / f"{i:04d}.tif"
            np.testing.assert_array_equal(tifffile.imread(layer), values[i])
            np.testing.assert_array_equal(
                tifffile.imread(layer.with_name(f"{i:04d}-mask.tif")), mask[i] * 255
            )
        self.assertEqual(meta["ct_pixels"], [0, 169, 169, 169, 0])
        print(
            "plane",
            len(faces),
            len(f),
            "faces, max LSCM edge error",
            float(np.max(abs(lengths(uv) - lengths(aligned)))),
        )


if __name__ == "__main__":
    binary = Path(sys.argv.pop(1)).resolve(strict=True)
    unittest.main(verbosity=2)
