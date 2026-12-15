"""Compare native chart cuts and seam ownership with the installed CLI."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from winding_field import surface_atlas


def grid(nx: int, ny: int, *, hole: bool = False) -> tuple[np.ndarray, np.ndarray]:
    # The two historical median ties are on XZ grids with this diagonal.
    offset = 4 if hole else 0
    y, x = np.indices((ny, nx))
    xyz = np.column_stack(
        (x.ravel() + offset, np.full(x.size, 3), y.ravel() + offset)
    ).astype(float)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            if hole and 3 <= i < 5 and 3 <= j < 5:
                continue
            v = j * nx + i
            faces.extend([[v, v + 1, v + nx + 1], [v, v + nx + 1, v + nx]])
    ids, inverse = np.unique(faces, return_inverse=True)
    return xyz[ids], inverse.reshape(-1, 3)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xyz, faces = [], []
    for line in path.read_text().splitlines():
        kind, a, b, c = line.split()
        if kind == "v":
            xyz.append([float(a), float(b), float(c)])
        elif kind == "f":
            faces.append([int(a) - 1, int(b) - 1, int(c) - 1])
        else:
            raise AssertionError(f"unexpected OBJ record {kind!r}")
    return np.asarray(xyz), np.asarray(faces)


class ChartProducts(unittest.TestCase):
    def compare(self, v: np.ndarray, f: np.ndarray, limit: int) -> list[np.ndarray]:
        groups = surface_atlas.face_components(f, np.arange(len(f)))
        for _ in range(2):
            groups = [
                part
                for ids in groups
                for part in (
                    [ids] if len(ids) <= limit else surface_atlas.split_faces(v, f, ids)
                )
            ]
        conservation = surface_atlas.conservation(v, f, groups)
        self.assertEqual(conservation["status"], "PASS")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mesh = root / "mesh.obj"
            with mesh.open("x") as stream:
                np.savetxt(stream, v, fmt="v %.17g %.17g %.17g")
                np.savetxt(stream, f + 1, fmt="f %d %d %d")
            config = root / "split.json"
            config.write_text(
                json.dumps(
                    {
                        "schema": "sprezzatura-surface-charts-v1",
                        "mesh": mesh.name,
                        "max_depth": 2,
                        "max_faces": limit,
                    }
                )
            )
            out = root / "charts"
            subprocess.run(
                [BINARY, "split-charts", "--config", config, "--output", out],
                env={"PATH": "/nonexistent"},
                check=True,
                stdout=subprocess.PIPE,
            )
            record = json.loads((out / "CHARTS.json").read_bytes())
            self.assertEqual(record["source_sha256"], digest(mesh))
            self.assertEqual(record["config_sha256"], digest(config))
            self.assertIs(record["physical_acceptance"], False)
            self.assertEqual(record["source_faces"], len(f))
            self.assertEqual(len(record["charts"]), len(groups))
            for i, ids in enumerate(groups):
                chart = record["charts"][i]
                self.assertEqual(chart["index"], i)
                self.assertEqual(chart["faces"], len(ids))
                part = out / str(i)
                for name in ("mesh.obj", "faces.npy", "vertices.npy"):
                    self.assertEqual(
                        chart[Path(name).stem + "_sha256"], digest(part / name)
                    )
                face_ids = np.load(part / "faces.npy", allow_pickle=False)
                parent = np.load(part / "vertices.npy", allow_pickle=False)
                self.assertEqual(face_ids.dtype, np.dtype("<i8"))
                self.assertEqual(parent.dtype, np.dtype("<i8"))
                np.testing.assert_array_equal(face_ids, ids)
                xyz, local = read_obj(part / "mesh.obj")
                self.assertEqual(parent.shape, (len(xyz),))
                self.assertTrue(((local >= 0) & (local < len(parent))).all())
                original, corners, vertices = surface_atlas.local_chart(v, f, ids)
                # The native disk may duplicate vertices along seams.
                np.testing.assert_array_equal(np.unique(parent), vertices)
                np.testing.assert_array_equal(parent[local], vertices[corners])
                np.testing.assert_array_equal(xyz, v[parent])
                np.testing.assert_array_equal(xyz[local], original[corners])
        return groups

    def test_diagonal_ties(self):
        v, f = grid(9, 9, hole=True)
        # A disconnected triangle must survive the per-component cuts.
        first = len(v)
        v = np.vstack((v, [[20, 3, 4], [24, 3, 4], [20, 3, 8]]))
        f = np.vstack((f, [[first, first + 1, first + 2]]))
        parts = self.compare(v, f, 30)
        self.assertEqual(list(map(len, parts)), [29, 1, 30, 29, 1, 30, 1])
        self.assertEqual([p.item() for p in parts if len(p) == 1], [14, 105, 120])

    def test_symmetric_grid(self):
        parts = self.compare(*grid(8, 8), 25)
        self.assertEqual(list(map(len, parts)), [24, 24, 1, 24, 25])
        self.assertEqual(parts[2].tolist(), [85])

    def test_nonplanar_and_reflected(self):
        vertices, faces = grid(12, 10)
        vertices[:, 0] *= -1
        self.compare(vertices, faces, len(faces) // 2)
        vertices[:, 1] += 0.003 * vertices[:, 0] ** 2 + 0.02 * np.sin(vertices[:, 2])
        self.compare(vertices, faces, len(faces) // 2)

    def test_planar_axes_and_reduction_boundaries(self):
        for nx, ny in ((11, 8), (7, 19), (75, 59)):
            v, f = grid(nx, ny)
            for axes in ((0, 1, 2), (1, 0, 2), (2, 0, 1)):
                with self.subTest(nx=nx, ny=ny, axes=axes):
                    self.compare(v[:, axes], f, len(f) // 2)


if __name__ == "__main__":
    BINARY = Path(sys.argv.pop(1)).resolve(strict=True)
    unittest.main()
