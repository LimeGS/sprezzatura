import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.check_slim_cuda import planar_energy, validate


class CudaChartCriteria(unittest.TestCase):
    def test_explicit_cuda_cannot_verify_default(self):
        from tools import check_slim_cuda

        with (
            patch.dict(os.environ, {"WINDING_SLIM_BACKEND": "cuda"}),
            self.assertRaisesRegex(ValueError, "unset"),
        ):
            check_slim_cuda.run()

    def test_reject_replaced_selector(self):
        from tools import check_slim_cuda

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
