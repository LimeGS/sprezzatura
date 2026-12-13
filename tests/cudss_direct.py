"""CPU-only regression tests for the direct cuDSS comparison and its oracle."""

import sys
import unittest
from pathlib import Path

import numpy as np
from winding_field.flattening import slim_cuda

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import check_cudss_direct as probe


class ProbeCriteria(unittest.TestCase):
    def setUp(self):
        self.geometry = slim_cuda.prepare(probe.XYZ, probe.FACES)
        matrix, rhs = probe.dense()
        rows, cols = self.geometry[4:6]
        x = np.linalg.solve(matrix, rhs)
        uv = x.reshape(4, 2)
        energy = probe.baseline.mesh_energy(probe.XYZ, probe.FACES, uv)
        self.output = [
            matrix[rows, cols],
            rhs,
            x,
            x.copy(),
            np.array(
                [
                    probe.baseline.mesh_energy(probe.XYZ, [face], uv) * weight / 2
                    for face, weight in zip(probe.FACES, self.geometry[1], strict=True)
                ]
            ),
        ]
        self.reference = {
            "uv": uv - uv.min(axis=0),
            "nnz": 32,
            "iterations": 1,
            "backtracks": 0,
            "energies": [11.915153640744286, energy],
        }

    def test_asymmetric_chart(self):
        result = probe.validate(self.geometry, self.output, self.reference)
        self.assertAlmostEqual(result["initial_energy"], 11.915153640744286, places=10)
        self.assertAlmostEqual(result["final_energy"], 8.07089892927445, places=9)
        self.assertEqual(result["inverted"], 0)
        self.assertLess(result["backward_error"], 1e-12)

    def test_all_index_arrays_checked(self):
        for index in range(2, 9):
            changed = [arr.copy() for arr in self.geometry]
            changed[index][0] += 1
            with self.subTest(index=index), self.assertRaises(ValueError):
                probe.check_geometry(changed)

    def test_all_numerical_outputs_checked(self):
        for index, expected in enumerate(
            ("assembly", "assembly", "backward error", "clipped step", "objective")
        ):
            changed = [arr.copy() for arr in self.output]
            changed[index][0] += 0.1
            with (
                self.subTest(index=index),
                self.assertRaisesRegex(ValueError, expected),
            ):
                probe.validate(self.geometry, changed, self.reference)

    def test_reference_quality_checked(self):
        for change in (
            {"uv": self.reference["uv"] + 1e-5},
            {"iterations": 2},
            {"backtracks": 1},
            {"energies": [0.0, 8.0]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe.validate(self.geometry, self.output, self.reference | change)


if __name__ == "__main__":
    unittest.main()
