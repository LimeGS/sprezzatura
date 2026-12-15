"""Scientific checkpoint ABI tests using a real host library and Core readers."""

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from field_store import (
    BlockStore,
    NativeBlockStore,
    StorageBudgetError,
    effective_budget,
)

ZERO = (0, 0, 0)
SHAPE = (2, 2, 3)
IDENTITY = {"kernel": "native", "sweeps": 1}


class NativeCheckpoints(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "field"

    def writer(self, **options) -> NativeBlockStore:
        return NativeBlockStore(self.root, SHAPE, 2, IDENTITY, **options)

    def test_encoded_core_matches_locked_reference_and_preview(self):
        rng = np.random.default_rng(7)
        with self.writer() as store:
            for count in (1, 7, 8, 127, 128, 129, 8193, 100_001):
                values = rng.standard_normal((1, 1, count))
                for mask in (None, np.arange(count).reshape(values.shape) % 101 == 0):
                    expected = BlockStore._encode(values, mask)
                    actual = store._encode_chunk(values, mask)
                    self.assertEqual(actual[0].dtype, expected[0].dtype)
                    np.testing.assert_array_equal(actual[0], expected[0])
                    self.assertEqual(actual[1:], expected[1:])
                    restored = store._preview_core(values, mask)
                    np.testing.assert_array_equal(
                        restored, BlockStore.preview_core(values, mask)
                    )
                    if mask is not None:
                        np.testing.assert_array_equal(restored[mask], values[mask])
            with self.assertRaises(ValueError):
                store._preview_core(np.array([1e40, -1e40]))
            with self.assertRaises(ValueError):
                store._preview_core(np.array([np.inf]))

    def test_both_directions_masks_gathers_anchors_and_edge_chunks(self):
        values = np.arange(12).reshape(SHAPE) + np.pi
        values[0, 0, 0] = np.e
        observed = values > 6.5
        with self.writer(workers=2, cache_bytes=600) as store:
            with self.assertRaises(RuntimeError):
                BlockStore(self.root, SHAPE, 2, IDENTITY, resume=True)
            with patch.object(BlockStore, "_encode", side_effect=AssertionError):
                for x in (0, 1):
                    sl = slice(2 * x, 2 * x + 2)
                    core = values[:, :, sl]
                    store.commit(
                        (0, 0, x),
                        core,
                        {"next_block": x + 1},
                        observed[:, :, sl],
                        exact_mask=np.ones_like(core, bool),
                    )
            np.testing.assert_array_equal(
                store.read((0, 1, 1), SHAPE), values[:, 1:, 1:]
            )
            np.testing.assert_array_equal(store.read_observed(ZERO, SHAPE), observed)
            self.assertLessEqual(store.cache_nbytes, 600)
            nodes = np.array([[11, 0, 2], [7, 3, 0]])
            np.testing.assert_array_equal(store.nodes(nodes), values.ravel()[nodes])
            self.assertEqual(store.nodes([]).size, 0)
            self.assertEqual(store.verify().manifest["progress"], {"next_block": 2})
        with BlockStore(self.root, SHAPE, 2, IDENTITY, resume=True) as reference:
            np.testing.assert_array_equal(reference.read(ZERO, SHAPE), values)
            reference.commit(ZERO, np.zeros((2, 2, 2)), {"next_block": 3})
        with self.writer(resume=True) as store:
            values[:, :, :2] = 0
            np.testing.assert_array_equal(store.read(ZERO, SHAPE), values)
            self.assertEqual(store.manifest["progress"], {"next_block": 3})

    def test_sweep_stages_are_not_authoritative_until_published(self):
        core = np.ones((2, 2, 2))
        with self.writer(write_back=True) as store:
            store.commit(ZERO, core, {"n": 1})
            self.assertEqual(store.snapshot().manifest["progress"], {})
            store.flush(wait=False)
            before = store.verify()
            store.commit(ZERO, core * 2, {"n": 2})
            np.testing.assert_array_equal(store.read(ZERO, core.shape), 2)
            with (
                patch.object(
                    store._writer, "publish", side_effect=OSError("interrupted")
                ),
                self.assertRaises(OSError),
            ):
                store.flush()
            self.assertEqual(store._failure_snapshot(), before)
        with self.writer(resume=True, write_back=True) as store:
            self.assertEqual(before, store.verify())
            np.testing.assert_array_equal(store.read(ZERO, core.shape), 1)
            store.commit(ZERO, core * 3, {"n": 3})
        with self.writer(resume=True) as store:
            np.testing.assert_array_equal(store.read(ZERO, core.shape), 3)
            self.assertEqual(store.verify().manifest["progress"], {"n": 3})

    def test_failure_snapshot_joins_old_sweep_and_discards_pending_progress(self):
        core = np.ones((2, 2, 2))
        with self.writer(write_back=True) as store:
            store.commit(ZERO, core, {"sweep": 1})
            store.flush(wait=False)
            store.commit(ZERO, core * 2, {"sweep": 2})
            durable = store._failure_snapshot()
            self.assertEqual(durable.manifest["progress"], {"sweep": 1})
            self.assertEqual(store.pending_chunks, 0)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                store.save_progress({"sweep": 3})
        with self.writer(resume=True) as store:
            self.assertEqual(store.verify(), durable)
            np.testing.assert_array_equal(store.read(ZERO, core.shape), 1)

    def test_lease_identity_budget_and_cursor_change_fail_closed(self):
        with self.writer() as store:
            store.commit(ZERO, np.ones((2, 2, 2)), {"n": 1})
            original = store.snapshot()
        orphan = self.root / "unreferenced"
        orphan.write_bytes(b"a" * 4096)
        for options in ({"max_bytes": 4096}, {"reserve_bytes": 2**64}):
            with self.writer(resume=True, **options) as store:
                with self.assertRaises(StorageBudgetError):
                    store.save_progress({"n": 2})
                with self.assertRaises(RuntimeError):
                    store.verify()
        with self.writer(resume=True) as store:
            self.assertEqual(store.verify(), original)
            path = self.root / "CHECKPOINT.json"
            replaced = json.dumps(dict(store.manifest, progress={"n": 7})).encode()
            path.write_bytes(replaced)
            with self.assertRaisesRegex(ValueError, "changed"):
                store.save_progress({"n": 4})
            self.assertIsNone(store._failure_snapshot())
            self.assertEqual(path.read_bytes(), replaced)
        with self.writer(resume=True) as store:
            lease = self.root / ".writer.lock"
            lease.rename(self.root / "retired")
            lease.touch()
            with self.assertRaisesRegex(RuntimeError, "ownership"):
                store.save_progress({"n": 8})
            self.assertIsNone(store._failure_snapshot())

    def test_restore_checks_sha_and_decoded_mask_even_with_matching_hash(self):
        with self.writer(cache_bytes=100000) as store:
            store.commit((0, 0, 1), np.ones((2, 2, 1)), {})
            manifest = store.manifest
            record = manifest["chunks"]["0-0-1"]
            path = self.root / record["path"]
            path.write_bytes(b"z" * record["bytes"])
            with self.assertRaisesRegex(ValueError, "hash"):
                store.verify()
        with self.assertRaisesRegex(ValueError, "hash"):
            self.writer(resume=True)
        stream = io.BytesIO()
        np.savez(
            stream,
            delta=np.zeros((2, 2, 1), np.float32),
            offset=0.0,
            observed=np.array([1], np.uint8),
        )
        raw = stream.getvalue()
        path.write_bytes(raw)
        record.update(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        (self.root / "CHECKPOINT.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "padding"):
            self.writer(resume=True)

    def test_failed_second_colour_commit_resumes_from_last_complete_checkpoint(self):
        from block_solver import solve_blocks

        def observations(lo, hi):
            shape = tuple(hi - lo)
            gradient = np.zeros((*shape, 3), np.float32)
            gradient[..., 0] = 1
            return gradient, np.ones(shape, np.float32), np.ones(shape, bool), {}

        options = {
            "shape": (1, 1, 6),
            "chunk": 2,
            "order": [[0, 0, i] for i in range(3)],
            "colours": 8,
            "checkpoint": "sweep",
            "kernel": "native",
            "load_observations": observations,
            "identity": {"case": "interrupted-colour"},
            "origin_xyz": [0, 0, 0],
            "spacing_xyz": [1, 1, 1],
        }
        calls = 0

        def admit():
            nonlocal calls
            calls += 1
            # Two crops prepared, two solved, one committed in memory.
            if calls == 6:
                raise RuntimeError("second commit interrupted")

        with self.assertRaisesRegex(RuntimeError, "second commit interrupted"):
            solve_blocks(self.root, admit=admit, **options)
        saved = json.loads((self.root / "CHECKPOINT.json").read_bytes())
        self.assertEqual(saved["progress"]["next_block"], 0)
        self.assertEqual(saved["chunks"], {})
        failed = json.loads((self.root / "STATUS.json").read_bytes())
        self.assertEqual(failed["status"], "FAILED")
        self.assertEqual(failed["next_block"], 0)
        self.assertEqual(failed["checkpoint_policy"]["pending_chunks"], 0)
        self.assertEqual(failed["stored_bytes"], 0)
        self.assertEqual(
            failed["checkpoint_sha256"],
            hashlib.sha256((self.root / "CHECKPOINT.json").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            solve_blocks(self.root, resume=True, **options)["status"],
            "SWEEP_BUDGET_REACHED",
        )
        clean = self.root.parent / "continuous"
        solve_blocks(clean, **options)

        def evidence(root):
            checkpoint = json.loads((root / "CHECKPOINT.json").read_bytes())
            return (
                checkpoint["progress"]["completed_sweeps"],
                {k: v["sha256"] for k, v in checkpoint["chunks"].items()},
            )

        self.assertEqual(evidence(self.root), evidence(clean))

    def _native_run(self) -> dict:
        from block_solver import native_solver_identity

        identity = {
            "schema": "winding-block-solve-v1",
            "sweeps": 1,
            "kernel": "native",
            "native_solver": native_solver_identity("cpu", probe=False),
        }
        with NativeBlockStore(self.root, SHAPE, 2, identity) as store:
            store.commit(ZERO, np.ones((2, 2, 2)), {"next_block": 1})
            store.commit(
                (0, 0, 1),
                np.full((2, 2, 1), 2.0),
                {
                    "sweep": 1,
                    "next_block": 2,
                    "completed_sweeps": [{"sweep": 1, "cores": 2}],
                },
            )
        return identity

    def test_ordinary_reader_needs_no_sdk_and_cannot_modify_native_run(self):
        identity = self._native_run()
        before = {p: p.read_bytes() for p in self.root.iterdir()}
        hidden = dict.fromkeys(
            name for name in sys.modules if name.split(".")[0] == "sprezzatura"
        )
        with (
            patch.dict(sys.modules, hidden),
            patch.dict(os.environ, WF_SOLVER_LIBRARY=""),
        ):
            with BlockStore(
                self.root, SHAPE, 2, identity, resume=True, write_back=True
            ) as reader:
                np.testing.assert_array_equal(reader.nodes([0, 2]), [1, 2])
                reader.verify()
                with self.assertRaisesRegex(RuntimeError, "read-only"):
                    reader.commit(ZERO, np.zeros((2, 2, 2)), {})
                with self.assertRaisesRegex(RuntimeError, "read-only"):
                    reader.save_progress({})
                with self.assertRaisesRegex(RuntimeError, "read-only"):
                    reader.extend_budget(2, 1)
            with self.assertRaisesRegex(ValueError, "NativeBlockStore"):
                BlockStore(self.root.parent / "other", SHAPE, 2, identity)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_extension_checks_implementation_before_archiving_or_writing(self):
        from winding_field.field_budget import extend

        identity = self._native_run()
        receipt = self.root.parent / "FIELD.json"
        receipt.write_bytes(b"{}")
        path = self.root / "CHECKPOINT.json"
        initial = path.read_bytes()
        for key in (
            "adapter_sha256",
            "library_sha256",
            "engine_sha256",
            "bindings_sha256",
            "core_sha256",
        ):
            changed = json.loads(initial)
            changed["identity"]["native_solver"][key] = "f" * 64
            path.write_text(json.dumps(changed))
            before = {p: p.read_bytes() for p in self.root.iterdir()}
            with self.assertRaisesRegex(ValueError, "checkpoint identity"):
                extend(self.root, 2, 1, reserve_bytes=0, reopen=True)
            self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})
            self.assertEqual(receipt.read_bytes(), b"{}")
        path.write_bytes(initial)
        with patch(
            "field_store._atomic_json_bytes",
            side_effect=AssertionError("bypassed native publication"),
        ):
            self.assertEqual(extend(self.root, 2, 1, reserve_bytes=0, reopen=True), 2)
        self.assertEqual(effective_budget(self.root, 1), 2)
        self.assertEqual((receipt.parent / "FIELD.sweeps-1.json").read_bytes(), b"{}")
        with NativeBlockStore(
            self.root, SHAPE, 2, dict(identity, sweeps=2), resume=True
        ) as store:
            self.assertEqual(
                store.verify().manifest["progress"], json.loads(initial)["progress"]
            )
            before = path.read_bytes()
            with (
                patch.dict(os.environ, WF_SOLVER_LIBRARY=""),
                self.assertRaisesRegex(RuntimeError, "WF_SOLVER_LIBRARY"),
            ):
                store.save_progress({"sweep": 2})
            self.assertEqual(before, path.read_bytes())

    def test_verified_coarse_generations_are_durable_and_immutable(self):
        with self.writer() as store:
            array = np.array([1.0, 2.0, np.pi])
            path = store._save_correction(array)
            self.assertEqual(path, store._save_correction(array))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(path.name, f"COARSE_CORRECTION.{digest}.npy")
            payload = store._verified_file(path.name, digest)
            np.testing.assert_array_equal(
                np.load(io.BytesIO(payload), allow_pickle=False), array
            )
            path.write_bytes(bytes(len(payload)))
            with self.assertRaisesRegex(ValueError, "hash"):
                store._save_correction(array)
            store._atomic_bytes("STATUS.json", b'{"n":1}')
            self.assertEqual(
                json.loads((self.root / "STATUS.json").read_bytes()), {"n": 1}
            )
            for name in ("../escape", "CHECKPOINT.json", ".writer.lock"):
                with self.assertRaises(ValueError):
                    store._atomic_bytes(name, b"invalid")
            original = self.root / "STATUS.json"
            target = self.root / "COARSE_OPERATOR.npz"
            target.symlink_to(original)
            with self.assertRaises(ValueError):
                store._atomic_bytes(target.name, b"bad")
            self.assertEqual(original.read_bytes(), b'{"n":1}')


if __name__ == "__main__":
    unittest.main()
