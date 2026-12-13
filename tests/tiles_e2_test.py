"""Check the E2 change of coordinates without loading scientific packages."""

import hashlib
import math
import tempfile
import unittest
from pathlib import Path

from benchmarks.tiles_e2 import WIDTH, generations, rows, validate


class TileExperiment(unittest.TestCase):
    def test_same_objective_at_arbitrary_physical_point(self):
        shape = (2, 2, 3)
        data = [i / 16 for i in range(12)]
        field = [(7 - i % 5) / 8 for i in range(12)]
        expected = sum((u - v) ** 2 for u, v in zip(field, data, strict=True))
        for step in (1, 3, 6):
            for i in range(12 - step):
                if step == 1 and i % 3 == 2 or step == 3 and (i // 3) % 2 == 1:
                    continue
                expected += (
                    field[i + step] - field[i] + (1 / 16 if step == 1 else 0)
                ) ** 2 / 4
        for seed in ([0] * 12, [i / 4 - 1 for i in range(12)]):
            delta = [v - s for v, s in zip(field, seed, strict=True)]
            header, *body = rows(shape, data, seed, -1 / 16)
            self.assertEqual(header, "WFROWS1 2 2 3 0 32\n")
            self.assertEqual(len(body), 32)
            energy = 0.0
            for line in body:
                weight, target, width, *terms = line.split()
                self.assertEqual(len(terms), int(width) * 2)
                value = sum(
                    delta[int(i)] * float(c)
                    for i, c in zip(terms[::2], terms[1::2], strict=True)
                )
                energy += float(weight) * (value - float(target)) ** 2
            self.assertEqual(energy, expected)

    def test_support_and_finite_seed_required(self):
        for seed in ([0], [math.nan, 0], [0, math.inf]):
            with self.assertRaises(ValueError):
                list(rows((1, 1, 2), [0, 0], seed, 0))

    def test_restart_rejects_corruption_gaps_and_other_objectives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = []
            for i in range(3):
                payload = f"WFSCHWARZ1 {WIDTH} problem {i}\n".encode()
                names.append(hashlib.sha256(payload).hexdigest())
                (root / names[-1]).write_bytes(payload)
            pointer = root / "CURRENT"
            pointer.write_text(names[-1])
            self.assertEqual(generations(root, "problem", 2), names)
            with self.assertRaisesRegex(ValueError, "wrong checkpoint"):
                generations(root, "changed", 2)
            pointer.write_text(names[1])
            with self.assertRaisesRegex(ValueError, "wrong committed"):
                generations(root, "problem", 2)
            (root / names[0]).unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                generations(root, "problem", 2)
            (root / names[1]).write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "digest"):
                generations(root, "problem", 2)

    def test_reject_wrong_execution_identity(self):
        shape = (5, 5, 48)
        receipt = {
            "backend": "cpu",
            "precision": "float64",
            "problem_sha256": "original",
            "nodes": 1200,
            "method": "multiplicative-schwarz",
            "block_size": WIDTH,
            "blocks": 13,
            "iterations": 4,
        }
        validate(receipt, "original", shape, 4)
        for key, value in (
            ("backend", "cuda"),
            ("method", "jacobi-pcg"),
            ("precision", "float32"),
            ("problem_sha256", "changed"),
            ("nodes", 1199),
            ("block_size", WIDTH + 1),
            ("blocks", 12),
            ("coarse_factor", 2),
            ("nodes", 1200.0),
            ("iterations", 4.0),
            ("iterations", 3),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(receipt | {key: value}, "original", shape, 4)
        with self.assertRaises(ValueError):
            validate(receipt | {"iterations": True}, "original", shape, 1)
        pcg = receipt | {"method": "jacobi-pcg", "converged": False}
        with self.assertRaises(ValueError):
            validate(pcg, "original", shape, None)
