import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.ci.check_slim_cuda import planar_energy, validate


class CudaChartCriteria(unittest.TestCase):
    def test_explicit_cuda_cannot_verify_default(self):
        from tools.ci import check_slim_cuda

        with (
            patch.dict(os.environ, {"WINDING_SLIM_BACKEND": "cuda"}),
            self.assertRaisesRegex(ValueError, "unset"),
        ):
            check_slim_cuda.run()

    def test_reject_replaced_selector(self):
        from tools.ci import check_slim_cuda

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            wheel = Path(folder) / "wheel"
            for directory, body in ((source, "cuda"), (wheel, "flatboi")):
                directory.mkdir()
                (directory / "dispatch.py").write_text(body)
            with self.assertRaisesRegex(ValueError, "dispatch.py"):
                check_slim_cuda.check_files(source, wheel, ["dispatch.py"])

    def test_known_solution_and_rejections(self):
        seed = [[0, 0], [1.3, 0], [0, 0.7]]
        uv = [[10, 2], [10, 3], [9, 2]]
        receipt = {
            "backend": "cuda-resident",
            "precision": "float64",
            "converged": True,
            "steps": 3,
            "energy_first": planar_energy(seed),
            "energy_last": 8,
        }
        self.assertEqual(validate(seed, uv, receipt)["final_energy"], 8)
        for result, change in [
            (uv, {"backend": "flatboi"}),
            (uv, {"energy_last": 7}),
            (uv, {"converged": False}),
            (list(reversed(uv)), {}),
            (seed, {}),
        ]:
            with (
                self.subTest(result=result, change=change),
                self.assertRaises(ValueError),
            ):
                validate(seed, result, receipt | change)


class FrozenCrop(unittest.TestCase):
    obj = b"v 0 0 0\nv 1 0 0\nv 0 0 1\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n"

    def test_pinned_seed_and_support(self):
        import hashlib

        from tools.ci.check_slim_cuda import pinned_bytes, seed_mesh

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "seed.obj"
            path.write_bytes(self.obj)
            original = hashlib.sha256(self.obj).hexdigest()
            self.assertEqual(pinned_bytes(path, original), self.obj)
            path.write_bytes(self.obj + b"\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                pinned_bytes(path, original)
        for malformed in (
            b"",
            self.obj.replace(b"2/2", b"2/1"),
            self.obj.replace(b"3/3", b"4/4"),
            self.obj.replace(b"0 0 1", b"0 nan 1"),
        ):
            with self.subTest(data=malformed), self.assertRaises(ValueError):
                seed_mesh(malformed)

    def test_decoded_geometry_and_iteration_cap(self):
        from tools.ci.check_slim_cuda import compare_mesh, seed_mesh

        vertices, faces, seed = seed_mesh(self.obj)
        recorded = {
            "steps": 200,
            "converged": False,
            "energy_first": 9.0,
            "energy_last": 8.0,
        }
        receipt = dict(
            recorded, backend="cuda-resident", precision="float64", faces=1, charts=1
        )

        def compare(uv, **patch):
            return compare_mesh(
                vertices, faces, uv, seed, 0.01, receipt | patch, recorded
            )

        self.assertEqual(compare(seed)["outside"], 0)
        moved = compare([(x + 1, y) for x, y in seed])
        self.assertEqual(moved["outside"], 3)
        self.assertEqual(moved["max_abs_uv_um"], 1)
        for uv, change in (
            (list(reversed(seed)), {}),
            (seed[:-1], {}),
            (seed, {"backend": "historical"}),
            (seed, {"precision": "float32"}),
            (seed, {"steps": 199}),
            (seed, {"converged": True}),
            (seed, {"energy_last": 9}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(uv, **change)
