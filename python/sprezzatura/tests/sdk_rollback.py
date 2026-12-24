"""Exercise archived storage restoration without the retired application."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sprezzatura.migration import archive, rollback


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
        self.backup.mkdir()
        (self.backup / ".writer.lock").touch()
        label = "0-0-0"
        chunk = self.backup / f"{label}.g1234.npz"
        np.savez(
            chunk,
            delta=np.zeros(shape, np.float32),
            offset=np.float64(0),
            observed=np.full(3, 255, np.uint8),
        )
        manifest = {
            "identity": identity,
            "shape": shape,
            "chunk": 4,
            "progress": {},
            "chunks": {
                label: {
                    "path": chunk.name,
                    "sha256": hashlib.sha256(chunk.read_bytes()).hexdigest(),
                    "bytes": chunk.stat().st_size,
                    "quantization_max": 0,
                }
            },
        }
        (self.backup / "CHECKPOINT.json").write_text(json.dumps(manifest))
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
            rollback(
                self.root,
                self.target,
                checkpoint_sha256="0" * 64,
                trust_legacy_report=True,
            )
        self.assertFalse(self.target.exists())
        rollback(
            self.root, self.target, checkpoint_sha256=self.pin, trust_legacy_report=True
        )
        self.assertEqual(snapshot(self.target), before)
        with self.assertRaises(FileExistsError):
            rollback(
                self.root,
                self.target,
                checkpoint_sha256=self.pin,
                trust_legacy_report=True,
            )
        self.assertEqual(snapshot(self.backup), before)

    def test_archive_round_trip(self):
        target = self.target.with_name("archive")
        run_pin = hashlib.sha256(self.run.read_bytes()).hexdigest()
        before = {p.name: p.read_bytes() for p in self.backup.iterdir()}
        for checkpoint, run in [(self.pin, "0" * 64), ("0" * 64, run_pin)]:
            with self.assertRaises(ValueError):
                archive(
                    self.backup, target, checkpoint_sha256=checkpoint, run_sha256=run
                )
            self.assertFalse(target.exists())
        report = archive(
            self.backup, target, checkpoint_sha256=self.pin, run_sha256=run_pin
        )
        self.assertEqual(report, json.loads((target / "MIGRATION.json").read_bytes()))
        self.assertEqual(report["mode"], "archive-only")
        with self.assertRaises(ValueError):
            rollback(target, self.target, checkpoint_sha256=self.pin)
        self.assertFalse(self.target.exists())
        rollback(target, self.target, checkpoint_sha256=self.pin, run_sha256=run_pin)
        for folder in (self.backup, self.target):
            self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, before)
        with self.assertRaises(FileExistsError):
            archive(self.backup, target, checkpoint_sha256=self.pin, run_sha256=run_pin)

    def test_rewritten_run_and_report(self):
        pin = hashlib.sha256(self.run.read_bytes()).hexdigest()
        self.run.write_bytes(self.run.read_bytes() + b"\n")
        self.bind_run()
        with self.assertRaisesRegex(ValueError, "digest"):
            rollback(self.root, self.target, checkpoint_sha256=self.pin, run_sha256=pin)
        self.assertFalse(self.target.exists())

    def test_archive_cannot_select_legacy_trust(self):
        target = self.target.with_name("archive")
        report = archive(
            self.backup,
            target,
            checkpoint_sha256=self.pin,
            run_sha256=hashlib.sha256(self.run.read_bytes()).hexdigest(),
        )
        run = target / "rollback/RUN.json"
        run.write_bytes(run.read_bytes() + b"\n")
        del report["mode"]
        report["source"]["run_sha256"] = hashlib.sha256(run.read_bytes()).hexdigest()
        (target / "MIGRATION.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "run digest"):
            rollback(target, self.target, checkpoint_sha256=self.pin)
        self.assertFalse(self.target.exists())

    def test_conflicting_geometry(self):
        run = json.loads(self.run.read_bytes())
        run["grid"]["spacing_xyz"].reverse()
        self.run.write_text(json.dumps(run))
        self.bind_run()
        with self.assertRaisesRegex(ValueError, "geometry"):
            rollback(
                self.root,
                self.target,
                checkpoint_sha256=self.pin,
                trust_legacy_report=True,
            )
        self.assertFalse(self.target.exists())

    def test_damaged_chunk(self):
        chunk = next(self.backup.glob("*.npz"))
        raw = chunk.read_bytes()
        chunk.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "digest"):
            archive(
                self.backup,
                self.target,
                checkpoint_sha256=self.pin,
                run_sha256=hashlib.sha256(self.run.read_bytes()).hexdigest(),
            )
        self.assertFalse(self.target.exists())
        with self.assertRaisesRegex(ValueError, "digest"):
            rollback(
                self.root,
                self.target,
                checkpoint_sha256=self.pin,
                trust_legacy_report=True,
            )
        self.assertFalse(self.target.exists())

    def test_cursor_exceeds_budget_without_order(self):
        checkpoint = self.backup / "CHECKPOINT.json"
        data = json.loads(checkpoint.read_bytes())
        data["identity"]["sweeps"] = 1
        data["progress"].update(
            sweep=2, next_block=0, completed_sweeps=[{"sweep": 1, "cores": 1}]
        )
        checkpoint.write_text(json.dumps(data))
        self.pin = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.bind_run()
        for operation, source in ((archive, self.backup), (rollback, self.root)):
            with self.assertRaisesRegex(ValueError, "cursor exceeds run budget"):
                operation(
                    source,
                    self.target,
                    checkpoint_sha256=self.pin,
                    run_sha256=hashlib.sha256(self.run.read_bytes()).hexdigest(),
                )
            self.assertFalse(self.target.exists())

    def test_incomplete_committed_sweep(self):
        checkpoint = self.backup / "CHECKPOINT.json"
        data = json.loads(checkpoint.read_bytes())
        data["progress"].update(
            next_block=1, completed_sweeps=[{"sweep": 1, "cores": 1}]
        )
        data["chunks"].clear()
        checkpoint.write_text(json.dumps(data))
        self.pin = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.bind_run()
        for operation, source in ((archive, self.backup), (rollback, self.root)):
            with (
                self.subTest(operation=operation),
                self.assertRaisesRegex(ValueError, "inventory"),
            ):
                operation(
                    source,
                    self.target,
                    checkpoint_sha256=self.pin,
                    run_sha256=hashlib.sha256(self.run.read_bytes()).hexdigest(),
                )
            self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
