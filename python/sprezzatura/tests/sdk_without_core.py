"""Exercise the installed arrays SDK in a fresh environment with NumPy only."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sprezzatura import (
    _constraint_spill,
    checkpoint,
    global_residual,
    migration,
    prepared,
)
from sprezzatura.restrict import StencilConstraints, UnreliableGauge, prepare_nodes


def pin(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Standalone(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shape = (2, 3, 5)

    def test_isolation(self):
        for name in (
            "field_store",
            "block_solver",
            "constraint_templates",
            "field_sources",
            "field_constraints",
            "winding_field",
            "torch",
            "scipy",
        ):
            self.assertIsNone(find_spec(name), name)

    def test_restriction(self):
        plan = prepare_nodes(self.shape, 2, np.array([29, 1, 29]))
        np.testing.assert_array_equal(plan.order, [1, 0, 2])
        np.testing.assert_array_equal(plan.local, [1, 1, 1])
        self.assertFalse(plan.order.flags.writeable)
        rows = StencilConstraints([[0, 0, 29]], [[0.25, 0.75, -1]], self.shape)
        self.assertFalse(rows.constant_gauge(np.float64))
        live = np.array([2.0])
        result = rows.restrict((0, 0, 0), (1, 1, 1), lambda _: live)
        live.fill(4)
        np.testing.assert_array_equal(result.matrix.data, [1])
        np.testing.assert_array_equal(result.targets, [2])
        np.testing.assert_array_equal(result._exterior_values, [2])
        with self.assertRaises(ValueError):
            StencilConstraints([[1, 1]], [[1.0, 2**-54]], self.shape)
        with self.assertRaises(UnreliableGauge):
            StencilConstraints([[1, 2]], [[1, -1 + 2**-52]], self.shape).constant_gauge(
                float
            )

    def test_prepared_and_global(self):
        def artifact(path):
            return {"path": path, "sha256": pin(path)}

        def save(name, values):
            path = self.root / (name + ".npy")
            np.save(path, values)
            return artifact(path)

        target = np.zeros((*self.shape, 3), dtype=">f8", order="F")
        target[..., 0] = 1
        mask = np.ones(self.shape, bool)
        mask.flat[0] = False
        pins = np.full(self.shape, np.nan)
        pins.flat[0] = 0
        path = self.root / "rows.npz"
        slots = {
            "nodes": [[0, 4], [5, 9]],
            "coefficients": [[1, -1], [1, -1]],
            "shape_zyx": self.shape,
            "weights": 1,
            "targets": -4,
            "groups": [91, 91],
        }
        np.savez_compressed(path, **slots)
        config = {
            "grid": {"shape_zyx": self.shape},
            "solver": {"device": "cpu", "dtype": "float64"},
            "execution": {},
            "constraints": artifact(path),
            "fixed": save("fixed", pins),
            "observations": {
                "target": save("target", target),
                "weights": save("weights", np.ones(self.shape)),
                "observed": save("observed", mask),
            },
        }
        encodings = []
        with (
            patch.object(_constraint_spill, "_SLOTS", 2),
            patch.object(prepared, "_CROP_NODES", 3),
        ):
            for spill in (False, True):
                stream = io.BytesIO()
                inputs = prepared._load(config, spill)
                self.assertFalse(inputs[3].constant_gauge(float))
                observed = prepared._write(stream, inputs, [1, 1, 1], spill)
                np.testing.assert_array_equal(observed, mask)
                encodings.append(stream.getvalue())
        self.assertEqual(*encodings)
        for lo, hi in (
            ((-1, 0, 0), (1, 1, 1)),
            ((0, 0, 0), (3, 3, 4)),
            ((1, 0, 0), (1, 1, 1)),
            ((0, 0), (1, 1, 1)),
            ((0.0, 0, 0), (1, 1, 1)),
            ((False, 0, 0), (1, 1, 1)),
            ((0, 0, 0), (True, 1, 1)),
        ):
            with self.subTest(lo=lo, hi=hi), self.assertRaises(ValueError):
                inputs[2](lo, hi)
        field = np.broadcast_to(np.arange(5.0), self.shape).copy()

        def read(lo, hi):
            return field[tuple(map(slice, lo, hi))]

        def verify(observations):
            return global_residual.verify(
                self.shape,
                2,
                np.ones(3),
                read,
                observations,
                inputs[2],
                StencilConstraints(**slots).restrict,
                1e-10,
                None,
                None,
                [],
            )

        report = verify(inputs[1])
        self.assertTrue(report["global_converged"])
        self.assertEqual(report["observed_nodes"], 29)
        field.flat[-1] += 0.5
        self.assertFalse(verify(inputs[1])["global_converged"])
        with self.assertRaisesRegex(ValueError, "receipts"):
            verify(lambda lo, hi: (*inputs[1](lo, hi)[:3], {"source": "bad"}))
        config["observations"]["target"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash"):
            prepared._load(config, False)

    def test_archive(self):
        src = self.root / "run"
        src.mkdir()
        (src / ".writer.lock").touch()
        grid = {"shape_zyx": self.shape, "origin_xyz": [0] * 3, "spacing_xyz": [1] * 3}
        source = {"grid": grid, "frame": "sample", "voxel_um": 1, "sheet_step": 2}
        identity = {
            "schema": "winding-block-solve-v1",
            "source_identity": source,
            "shape": self.shape,
            "chunk": 4,
        }
        run = src / "RUN.json"
        run.write_text(json.dumps({"identity": source}))
        manifest = src / "CHECKPOINT.json"
        archive, restored = self.root / "archive", self.root / "restored"
        for padding in (1, 0):
            chunks = {}
            for index, width in enumerate((4, 1)):
                label = f"0-0-{index}"
                chunk = src / f"{label}.g1234.npz"
                np.savez(
                    chunk,
                    delta=np.ones((2, 3, width), "f4"),
                    offset=np.float64(2),
                    observed=np.array([0, 0, 0] if index == 0 else [padding], "u1"),
                )
                chunks[label] = {
                    "path": chunk.name,
                    "sha256": pin(chunk),
                    "bytes": chunk.stat().st_size,
                    "quantization_max": 0,
                }
            manifest.write_text(
                json.dumps(
                    {
                        "identity": identity,
                        "shape": self.shape,
                        "chunk": 4,
                        "progress": {},
                        "chunks": chunks,
                    }
                )
            )
            pins = {"checkpoint_sha256": pin(manifest), "run_sha256": pin(run)}
            if padding:
                with self.assertRaisesRegex(ValueError, "padding"):
                    migration.archive(src, archive, **pins)
                self.assertFalse(archive.exists())
        before = {p.name: p.read_bytes() for p in src.iterdir()}
        read = checkpoint.Writer.read

        def redirect(writer, name, *args):
            if name == chunks["0-0-1"]["path"]:
                os.environ["WF_SOLVER_LIBRARY"] = str(self.root / "missing.so")
            return read(writer, name, *args)

        with patch.dict(os.environ), patch.object(checkpoint.Writer, "read", redirect):
            migration.archive(src, archive, **pins)
            self.assertEqual(
                os.environ["WF_SOLVER_LIBRARY"], str(self.root / "missing.so")
            )
        migration.rollback(archive, restored, **pins)
        for folder in (src, restored):
            self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, before)


if __name__ == "__main__":
    unittest.main()
