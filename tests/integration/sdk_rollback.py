"""Exercise the historical storage codec without the retired application."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import field_store
import numpy as np
from sprezzatura.migration import rollback


class ArchivedGeneration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "migration"
        self.root.mkdir()
        self.backup = self.root / "rollback"
        self.target = self.root.with_name("restored")
        shape = [2, 3, 4]
        grid = {"shape_zyx": shape, "origin_xyz": [-1, 2, 3], "spacing_xyz": [1, 2, 4]}
        source = {"grid": grid, "frame": "sample", "voxel_um": 1, "sheet_step": 2}
        identity = {
            "schema": "winding-block-solve-v1",
            "source_identity": source,
            "shape": shape,
            "chunk": 4,
            "origin_xyz": grid["origin_xyz"],
            "spacing_xyz": grid["spacing_xyz"],
        }
        with field_store.BlockStore(self.backup, shape, 4, identity) as store:
            store.commit([0, 0, 0], np.arange(24.0).reshape(shape), {"sweep": 1})
        self.run = self.backup / "RUN.json"
        self.run.write_text(json.dumps(dict(identity=source, **source)))
        self.pin = hashlib.sha256(
            (self.backup / "CHECKPOINT.json").read_bytes()
        ).hexdigest()
        self.bind_run()

    def bind_run(self):
        report = {
            "schema": "sprezzatura-block-migration-v1",
            "source": {
                "checkpoint_sha256": self.pin,
                "run_sha256": hashlib.sha256(self.run.read_bytes()).hexdigest(),
            },
        }
        (self.root / "MIGRATION.json").write_text(json.dumps(report))

    def test_exact_restore(self):
        def snapshot(root):
            return {p.name: p.read_bytes() for p in root.iterdir()}

        before = snapshot(self.backup)
        with self.assertRaises(ValueError):
            rollback(self.root, self.target, checkpoint_sha256="0" * 64)
        self.assertFalse(self.target.exists())
        rollback(self.root, self.target, checkpoint_sha256=self.pin)
        self.assertEqual(snapshot(self.target), before)
        with self.assertRaises(FileExistsError):
            rollback(self.root, self.target, checkpoint_sha256=self.pin)
        self.assertEqual(snapshot(self.backup), before)

    def test_conflicting_geometry(self):
        run = json.loads(self.run.read_bytes())
        run["grid"]["spacing_xyz"].reverse()
        self.run.write_text(json.dumps(run))
        self.bind_run()
        with self.assertRaisesRegex(ValueError, "geometry"):
            rollback(self.root, self.target, checkpoint_sha256=self.pin)
        self.assertFalse(self.target.exists())

    def test_damaged_chunk(self):
        chunk = next(self.backup.glob("*.npz"))
        raw = chunk.read_bytes()
        chunk.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "digest"):
            rollback(self.root, self.target, checkpoint_sha256=self.pin)
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
