import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python/sprezzatura/src"))

from sprezzatura import commands, workflow


class GeneratedCommands(unittest.TestCase):
    def test_studio_bindings(self):
        import runpy

        generator = runpy.run_path(
            str(ROOT / "python/sprezzatura/generate_commands.py")
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "tools.json"
            target = Path(tmp) / "client"
            tool = {
                "name": "get_project",
                "inputSchema": {"properties": {"path": {}}, "required": ["path"]},
            }
            escaped = "encoded_" + b"get-project".hex()
            names = ["get_project", "get-project", escaped, "get--project"]
            source.write_text(
                json.dumps({"tools": [{**tool, "name": n} for n in names]})
            )
            generator["studio_bindings"](source, target)
            c = (target / "studio_client.h").read_text()
            cpp = (target / "studio_client.hpp").read_text()
            self.assertIn("args.correlation && *args.correlation ? 8 : 6", c)
            client = runpy.run_path(str(target / "studio_client.py"))
            for original in names:
                name = (
                    original
                    if original == "get_project"
                    else "encoded_" + original.encode().hex()
                )
                self.assertIn(f"sz_studio_{name}(", c)
                self.assertIn(f'"--tool", "{original}"', c)
                self.assertIn(f"call_{name}(", cpp)
                self.assertIn(f'remote_call("{original}"', cpp)
                with patch.object(workflow, "run_words") as run:
                    client[f"call_{name}"]({"path": {"project_id": "p"}})
                    self.assertEqual(run.call_args.args[0][3], original)
            with patch.object(workflow, "run_words") as run:
                client["call_get_project"](
                    {"path": {"project_id": "p"}}, correlation="cid"
                )
                run.assert_called_once_with(
                    [
                        "remote",
                        "call",
                        "--tool",
                        "get_project",
                        "--arguments",
                        '{"path":{"project_id":"p"}}',
                        "--correlation",
                        "cid",
                    ],
                    check=True,
                )
            tool["name"] = 'x"\n'
            source.write_text(json.dumps({"tools": [tool]}))
            with self.assertRaises(ValueError):
                generator["studio_bindings"](source, Path(tmp) / "bad")

    def test_session_json_before_publication(self):
        from sprezzatura.worker import (
            Controls,
            QueueError,
            WorkerQueue,
            decode_json,
            digest,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            client = WorkerQueue(root, "b" * 64)
            run = root / "job"
            run.mkdir(mode=0o700)
            work = run / "work"
            work.mkdir(mode=0o700)
            for settings in (
                b'"mode":"resident","mode":"session","maxiter":1000',
                b'"mode":"session","maxiter":1e3',
                b'"mode":"session","maxiter":1000.0',
                b'"mode":"session","maxiter":-0',
                b'"mode":"session","maxiter":1000001',
                b'"mode":"session","workers":1.0',
                b'"method":"schwarz","chunk":0',
                b'"method":"schwarz","coarse_factor":1',
            ):
                raw = b'{"solver":{' + settings + b"}}"
                with self.subTest(raw=raw), self.assertRaises((ValueError, QueueError)):
                    client.prepare(run, "run", decode_json(raw), None, Controls())
                self.assertFalse((work / "recipe.json").exists())
                self.assertFalse((run / "current.json").exists())
            raw = b'{"solver":{"mode":"session","maxiter":1000}}'
            meta = client.prepare(run, "run", decode_json(raw), None, Controls())
            self.assertEqual((work / "recipe.json").read_bytes(), raw)
            self.assertEqual(meta["config_sha256"], digest(raw))

    def test_solver_integer_boundaries(self):
        from sprezzatura.worker import Controls, QueueError, validate

        settings = {"method": "schwarz", "chunk": 32, "coarse_factor": 2}
        validate("run", {"solver": settings}, None, Controls())
        recipe = {"grid": {"shape_zyx": [6, 8, 32]}, "solver": dict(settings, halo=0)}
        validate("run", recipe, None, Controls())
        for change in (
            {"chunk": 16},
            {"preconditioner": "spectral"},
            {"coarse_kind": "other"},
        ):
            with self.assertRaises(QueueError):
                validate(
                    "run",
                    {**recipe, "solver": {**recipe["solver"], **change}},
                    None,
                    Controls(),
                )
        for op in ("scroll prepare", "scroll solve"):
            for key, limit in (
                ("workers", 8),
                ("local_maxiter", 1_000_000),
                ("halo", 1),
                ("chunk", 64 << 20),
            ):
                validate(op, {"solver": {key: limit}}, None, Controls())
                for value in (0, limit + 1, True, 1.0, None):
                    with (
                        self.subTest(op=op, key=key, value=value),
                        self.assertRaises(QueueError),
                    ):
                        validate(op, {"solver": {key: value}}, None, Controls())
        for op, field, key, value in (
            ("run", "solver", "outer_iterations", 1_000_001),
            ("run", "solver", "workers", 33),
            ("scroll tiles", "refinement_solver", "maxiter", 1.0),
        ):
            with self.assertRaises(QueueError):
                validate(op, {field: {key: value}}, None, Controls())

    def test_config_only_queue_routes(self):
        from sprezzatura.worker import Controls, QueueError, validate

        for op, incomplete in (
            ("prepared build", {"observations": {"target": "target.npy"}}),
            ("scroll merge", {"merge": {"tiles": []}}),
        ):
            for recipe in ({}, incomplete, {"schema": "sprezzatura-inline-v1"}):
                with self.assertRaises(QueueError):
                    validate(op, recipe, None, Controls())

    def test_native_number_limits_before_conversion(self):
        from sprezzatura.worker import decode_json

        for raw in (b"1e-999", b"-1E-400", b"1." + b"0" * 255, b"9" * 257):
            with self.assertRaises(ValueError):
                decode_json(raw)
        self.assertEqual(decode_json(b"0e-999"), 0.0)
        self.assertEqual(decode_json(b"5e-324"), 5e-324)
        self.assertEqual(decode_json(b"1." + b"0" * 254), 1.0)

    def test_field_receipt_keys(self):
        from sprezzatura.field import FieldInfo

        self.assertEqual(
            FieldInfo.__required_keys__,
            {
                "converged",
                "convergence_criterion",
                "iterations",
                "relative_residual",
                "residual_norm",
                "residual_scale",
                "gauge",
                "reason",
                "dtype",
                "preconditioner",
                "preconditioner_metadata",
                "backend",
                "device",
                "kernel",
                "library_sha256",
                "elapsed_s",
            },
        )
        self.assertEqual(
            FieldInfo.__optional_keys__,
            {
                "field_atol",
                "field_error_bound",
                "field_residual_upper",
                "field_residual_norm",
                "max_anchor_error",
            },
        )

    def test_product_ranges_reuse_only_unchanged_bytes(self):
        import hashlib

        from sprezzatura.worker import PRODUCTS, QueueError, WorkerQueue, digest

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            queue = WorkerQueue(folder, "b" * 64)
            name = "mesh.obj"
            path = folder / "work/product" / PRODUCTS[name]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"first")
            state = {
                "status": "SUCCEEDED",
                "operation": "run",
                "attempt_id": "a" * 32,
                "products": {name: digest(b"first")},
            }
            with (
                patch.object(WorkerQueue, "status", return_value=state),
                patch("hashlib.file_digest", wraps=hashlib.file_digest) as hashed,
            ):
                for _ in range(3):
                    self.assertEqual(queue.product(folder, name)[0], path)
                    self.assertEqual(
                        queue.list_products(folder)["items"][0]["bytes"], 5
                    )
                self.assertEqual(hashed.call_count, 1)
                path.with_suffix(".tmp").write_bytes(b"other")
                path.with_suffix(".tmp").replace(path)
                with self.assertRaises(QueueError):
                    queue.product(folder, name)
                with self.assertRaises(QueueError):
                    queue.list_products(folder)

    def test_policy_pins_before_publication_and_recovery(self):
        from sprezzatura.worker import (
            CATALOGUE_SHA256,
            Controls,
            QueueError,
            WorkerQueue,
            digest,
            encode,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            pending = root / "pending"
            inbox = pending / "inbox"
            run = root / "run"
            work = run / "work"
            for folder in (pending, inbox, run, work):
                folder.mkdir(mode=0o700)
            client = WorkerQueue(
                root, "b" * 64, provider_sha256="c" * 64, inference_cuda=True
            )
            policy = {
                "provider_sha256": client.provider_sha256,
                "checkpoints": [digest(b"weights")],
                "inference_cuda": True,
                "online_fetch": False,
            }
            runtime = {
                "schema": "sprezzatura-queue-runtime-v1",
                "binary_sha256": client.binary_sha256,
                "catalogue_sha256": CATALOGUE_SHA256,
                "policy": policy,
            }
            (pending / "runtime.json").write_bytes(encode(runtime))
            recipe = {
                "config": {"ct": "ct.npy"},
                "device": "cuda:0",
                "checkpoint": "weights.pt",
                "precision_profile": "precision.json",
            }
            (work / "weights.pt").write_bytes(b"weights")
            (work / "precision.json").write_bytes(b"{}")
            for count, device in (
                (None, "cuda:0"),
                (0, "auto"),
                (1, "cuda:0,cuda:1"),
                (17, "auto"),
            ):
                if count is not None:
                    policy["inference_cuda_count"] = count
                (pending / "runtime.json").write_bytes(encode(runtime))
                with self.assertRaisesRegex(QueueError, "visible CUDA"):
                    client.prepare(
                        run, "fibres", {**recipe, "device": device}, None, Controls()
                    )
                self.assertFalse((work / "recipe.json").exists())
            policy["inference_cuda_count"] = 1
            (pending / "runtime.json").write_bytes(encode(runtime))
            meta = client.prepare(run, "fibres", recipe, None, Controls())
            for name in ("weights.pt", "precision.json", "recipe.json"):
                path = work / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaises(QueueError):
                    client.submit(run, meta)
                path.write_bytes(original)
            with self.assertRaises(QueueError):
                client.submit(run, {**meta, "precision_profile_sha256": "a" * 64})
            committed = []

            def interrupt(intent, response):
                committed.append(intent)
                raise ConnectionError

            with self.assertRaises(ConnectionError):
                client.submit(run, meta, commit_intent=interrupt)
            policy["inference_cuda_count"] = 0
            (pending / "runtime.json").write_bytes(encode(runtime))
            with self.assertRaisesRegex(QueueError, "visible CUDA"):
                client.recover(run, committed[0])
            policy["inference_cuda_count"] = 1
            policy["inference_cuda"] = False
            (pending / "runtime.json").write_bytes(encode(runtime))
            for authorized in (True, False):
                committed[0]["metadata"]["inference_cuda"] = authorized
                with self.assertRaises(QueueError):
                    client.recover(run, committed[0])
            self.assertFalse((run / "current.json").exists())
            self.assertFalse(list(inbox.glob("*.json")))

    def test_cuda_admission_rechecks_probe_before_recovery(self):
        from sprezzatura.worker import (
            CATALOGUE_SHA256,
            Controls,
            QueueError,
            WorkerQueue,
            digest,
            encode,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            pending = root / "pending"
            inbox = pending / "inbox"
            run = root / "run"
            for folder in (pending, inbox, run, run / "work"):
                folder.mkdir(mode=0o700)
            client = WorkerQueue(root, "b" * 64, cuda_sha256="c" * 64)
            runtime = {
                "schema": "sprezzatura-queue-runtime-v1",
                "binary_sha256": client.binary_sha256,
                "catalogue_sha256": CATALOGUE_SHA256,
            }
            path = pending / "runtime.json"
            recipe = {"solver": {"device": "cuda:0", "mode": "resident"}}
            for surface in ({"cudss": "d" * 64}, {"flattening": "cuda-slim"}):
                with self.assertRaisesRegex(QueueError, "CUDA SLIM"):
                    client.prepare(run, "run", {"surface": surface}, None, Controls())
            path.write_bytes(encode(runtime))
            for until in ("field", "prepare"):
                with self.subTest(until=until):
                    isolated = root / until
                    other = isolated / "run"
                    entries = isolated / "pending/inbox"
                    for folder in (
                        isolated,
                        entries.parent,
                        entries,
                        other,
                        other / "work",
                    ):
                        folder.mkdir(mode=0o700)
                    queue = WorkerQueue(isolated, "b" * 64, cuda_sha256="c" * 64)
                    probe_file = entries.parent / "runtime.json"
                    probe_file.write_bytes(encode(runtime))
                    unpinned = queue.prepare(
                        other, "run", recipe, None, Controls(until=until)
                    )
                    self.assertEqual(unpinned.pop("cuda_sha256"), queue.cuda_sha256)
                    with patch("sprezzatura.worker.uuid.uuid4") as new_id:
                        new_id.return_value.hex = "f" * 32
                        with self.assertRaisesRegex(QueueError, "CUDA"):
                            queue.submit(other, unpinned)
                        pinned = {**unpinned, "cuda_sha256": queue.cuda_sha256}
                        if until == "field":
                            with self.assertRaisesRegex(QueueError, "probe"):
                                queue.submit(other, pinned)
                            probe_file.write_bytes(
                                encode(
                                    {**runtime, "cuda_probe_sha256": queue.cuda_sha256}
                                )
                            )
                        new_id.assert_not_called()
                    self.assertFalse((other / "current.json").exists())
                    self.assertFalse(list(entries.iterdir()))
                    queue.submit(other, pinned)
                    self.assertEqual(len(list(entries.glob("*.json"))), 1)
            meta = client.prepare(run, "run", recipe, None, Controls())
            for probe in (None, "d" * 64):
                path.write_bytes(encode({**runtime, "cuda_probe_sha256": probe}))
                info = client.check_runtime()
                self.assertTrue(info["cuda_authorized"])
                self.assertEqual(info["cuda_probe_succeeded"], probe is not None)
                self.assertFalse(info["cuda_probe_matches"])
                self.assertFalse(info["cuda_slim_authorized"])
                with self.assertRaisesRegex(QueueError, "probe"):
                    client.submit(run, meta)
                self.assertFalse(list(inbox.iterdir()))

            matched = encode({**runtime, "cuda_probe_sha256": client.cuda_sha256})
            path.write_bytes(matched)
            self.assertTrue(client.check_runtime()["cuda_probe_matches"])
            self.assertFalse(client.check_runtime()["release_qualified"])
            stop = path.parent / "STOP"
            stop.touch()
            with patch("sprezzatura.worker.uuid.uuid4") as new_id:
                new_id.return_value.hex = "f" * 32
                with self.assertRaisesRegex(QueueError, "draining"):
                    client.submit(run, meta)
                new_id.assert_not_called()
            stop.unlink()
            with self.assertRaisesRegex(QueueError, "draining"):
                client.submit(run, meta, before_publish=lambda *_: stop.touch())
            self.assertFalse((run / "current.json").exists())
            self.assertFalse(list(inbox.iterdir()))
            stop.unlink()
            committed = []

            def interrupt(intent, response):
                committed.append(intent)
                raise ConnectionError

            with self.assertRaises(ConnectionError):
                client.submit(run, meta, commit_intent=interrupt)
            path.write_bytes(encode(runtime))
            with self.assertRaisesRegex(QueueError, "probe"):
                client.recover(run, committed[0])
            committed[0]["metadata"]["controls"]["until"] = "prepare"
            with self.assertRaises(QueueError):
                client.recover(run, committed[0])
            committed[0]["metadata"]["controls"]["until"] = None
            self.assertFalse((run / "current.json").exists())
            self.assertFalse(list(inbox.glob("*.json")))
            path.write_bytes(matched)
            stop.touch()
            with self.assertRaisesRegex(QueueError, "draining"):
                client.recover(run, committed[0])
            self.assertFalse((run / "current.json").exists())
            self.assertFalse(list(inbox.glob("*.json")))
            stop.unlink()
            staged = run / "work/recipe.json"
            original = staged.read_bytes()
            staged.write_bytes(original + b" ")
            with self.assertRaisesRegex(QueueError, "Staged recipe changed"):
                client.recover(run, committed[0])
            self.assertFalse((run / "current.json").exists())
            self.assertFalse(list(inbox.glob("*.json")))
            staged.write_bytes(original)
            intent = committed[0]
            metadata = intent["metadata"]
            hidden = inbox / ("." + metadata["attempt_id"])
            raw = hidden.read_bytes()
            job = json.loads(raw)
            del job["cuda_sha256"]
            stripped = encode(job)
            del metadata["cuda_sha256"]
            metadata["assignment_sha256"] = digest(stripped)
            hidden.write_bytes(stripped)
            with self.assertRaises(QueueError):
                client.recover(run, intent)
            self.assertFalse((run / "current.json").exists())
            self.assertEqual(list(inbox.iterdir()), [hidden])
            hidden.write_bytes(raw)
            metadata.update(
                cuda_sha256=client.cuda_sha256, assignment_sha256=digest(raw)
            )
            client.recover(run, committed[0])
            self.assertEqual(len(list(inbox.glob("*.json"))), 1)
            (inbox / (metadata["attempt_id"] + ".json")).write_bytes(stripped)
            del metadata["cuda_sha256"]
            metadata["assignment_sha256"] = digest(stripped)
            (run / "current.json").write_bytes(encode(metadata))
            with self.assertRaises(QueueError):
                client.recover(run, intent)

    def test_tiles_refinement_requires_cpu(self):
        from sprezzatura.worker import Controls, QueueError, WorkerQueue

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / "run"
            run.mkdir(mode=0o700)
            (run / "work").mkdir(mode=0o700)
            for pin in (None, "c" * 64):
                queue = WorkerQueue(root, "b" * 64, cuda_sha256=pin)
                recipe = {"refinement_solver": {"device": "cuda:0"}}
                with self.assertRaisesRegex(QueueError, "refinement"):
                    queue.prepare(run, "scroll tiles", recipe, None, Controls())
                self.assertFalse((run / "work/recipe.json").exists())

    def test_recover_committed_submission_once(self):
        from sprezzatura.worker import (
            CATALOGUE_SHA256,
            Controls,
            QueueError,
            WorkerQueue,
            encode,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            client = WorkerQueue(root, "b" * 64)
            run = root / "run"
            pending = root / "pending"
            inbox = pending / "inbox"
            for folder in (run, run / "work", pending, inbox, pending / "claimed"):
                folder.mkdir(mode=0o700)
            meta = client.prepare(
                run, "scroll run", {"source": "source.json"}, {}, Controls()
            )
            (pending / "runtime.json").write_bytes(
                encode(
                    {
                        "schema": "sprezzatura-queue-runtime-v1",
                        "binary_sha256": client.binary_sha256,
                        "catalogue_sha256": CATALOGUE_SHA256,
                    }
                )
            )
            committed = []

            def persist(intent, response):
                committed.append((intent, response))
                raise ConnectionError("lost commit acknowledgement")

            with (
                patch("sprezzatura.worker.sync_dir", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                client.submit(run, meta, commit_intent=persist)
            self.assertEqual(committed, [])
            self.assertFalse(list(inbox.iterdir()))
            with self.assertRaises(ConnectionError):
                client.submit(run, meta, commit_intent=persist)
            intent, response = committed[0]
            source = run / "work/source.json"
            data = source.read_bytes()
            source.write_bytes(data + b" ")
            with self.assertRaisesRegex(QueueError, "Staged source changed"):
                client.recover(run, intent)
            self.assertFalse((run / "current.json").exists())
            source.write_bytes(data)
            self.assertFalse(list(inbox.glob("*.json")))
            staged = next(inbox.iterdir())
            raw = staged.read_bytes()
            staged.write_bytes(raw + b" ")
            with self.assertRaises(QueueError):
                client.recover(run, intent)
            self.assertFalse((run / "current.json").exists())
            staged.write_bytes(raw)
            with (
                patch("sprezzatura.worker._publish", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                client.recover(run, intent)
            client.recover(run, intent)
            client.recover(run, intent)
            published = inbox / (response["attempt_id"] + ".json")
            self.assertEqual(list(inbox.iterdir()), [published])
            published.write_bytes(raw + b" ")
            with self.assertRaises(QueueError):
                client.recover(run, intent)
            published.write_bytes(raw)
            published.rename(pending / "claimed" / published.name)
            claimed = pending / "claimed" / published.name
            claimed.write_bytes(raw + b" ")
            with self.assertRaises(QueueError):
                client.recover(run, intent)
            claimed.write_bytes(raw)
            client.recover(run, intent)
            self.assertFalse(list(inbox.iterdir()))
            self.assertEqual(client.status(run)["status"], "RUNNING")

    def _assignment(self, run, attempt, operation="run"):
        from sprezzatura.worker import digest, encode

        argv = [
            "sprezzatura",
            operation,
            "--config",
            "recipe.json",
            "--output",
            "product",
        ]
        meta = {
            "attempt_id": attempt,
            "binary_sha256": "b" * 64,
            "config_sha256": "d" * 64,
        }
        raw = encode({**meta, "workspace": run.name + "/work", "argv": argv})
        meta.update(
            operation=operation,
            command=operation,
            assignment_sha256=digest(raw),
            argv_sha256=digest("\0".join(argv).encode()),
        )
        (run / "current.json").write_bytes(encode(meta))
        return raw

    def test_interrupted_publication_is_not_queued(self):
        from sprezzatura.worker import QueueError, WorkerQueue

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / "run"
            inbox = root / "pending/inbox"
            claimed = root / "pending/claimed"
            for folder in (run, root / "pending", inbox, claimed):
                folder.mkdir(mode=0o700)
            client = WorkerQueue(root, "b" * 64)
            attempt = "a" * 32
            raw = self._assignment(run, attempt)
            staged = inbox / ("." + attempt)
            staged.write_bytes(raw)
            self.assertEqual(client.status(run)["status"], "RECONCILIATION_REQUIRED")
            self.assertEqual(list(inbox.iterdir()), [staged])
            published = inbox / (attempt + ".json")
            staged.rename(published)
            self.assertEqual(client.status(run)["status"], "QUEUED")
            other = root / "other"
            other.mkdir(mode=0o700)
            (other / "current.json").write_bytes((run / "current.json").read_bytes())
            with self.assertRaises(QueueError):
                client.status(other)
            published.rename(claimed / published.name)
            self.assertEqual(client.status(run)["status"], "RUNNING")
            with self.assertRaises(QueueError):
                client.status(other)
            (claimed / published.name).unlink()
            self.assertEqual(client.status(run)["status"], "RECONCILIATION_REQUIRED")

    def test_single_publication_per_run(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        from sprezzatura.worker import (
            CATALOGUE_SHA256,
            Controls,
            QueueError,
            WorkerQueue,
            digest,
            encode,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            client = WorkerQueue(root, "b" * 64)
            run = root / "run"
            pending = root / "pending"
            inbox = pending / "inbox"
            for folder in (run, pending, inbox):
                folder.mkdir(mode=0o700)
            (pending / "runtime.json").write_bytes(
                encode(
                    {
                        "schema": "sprezzatura-queue-runtime-v1",
                        "binary_sha256": client.binary_sha256,
                        "catalogue_sha256": CATALOGUE_SHA256,
                    }
                )
            )
            (run / "work").mkdir(mode=0o700)
            meta = client.prepare(run, "run", {}, None, Controls())
            entered, release = Event(), Event()

            def fail_publish(*_):
                entered.set()
                self.assertTrue(release.wait(5))
                raise FileExistsError

            with (
                ThreadPoolExecutor(max_workers=2) as pool,
                patch("sprezzatura.worker._publish", fail_publish),
            ):
                writer = pool.submit(client.submit, run, meta)
                self.assertTrue(entered.wait(5))
                reader = pool.submit(client.status, run)
                try:
                    with self.assertRaises(TimeoutError):
                        reader.result(timeout=0.1)
                finally:
                    release.set()
                with self.assertRaises(QueueError):
                    writer.result()
                with self.assertRaises(QueueError) as missing:
                    reader.result()
                self.assertEqual(missing.exception.code, "ENGINE_NOT_FOUND")
            with patch("sprezzatura.worker.uuid.uuid4") as new_id:
                new_id.return_value.hex = "f" * 32
                existing = inbox / ("f" * 32 + ".json")
                existing.write_bytes(b"existing")
                with self.assertRaises(QueueError) as caught:
                    client.submit(run, meta)
                self.assertEqual(caught.exception.code, "ENGINE_CONFLICT")
                self.assertEqual(existing.read_bytes(), b"existing")
                self.assertFalse((run / "current.json").exists())
                existing.unlink()

            def publish(_):
                try:
                    return client.submit(run, meta.copy())["attempt_id"]
                except QueueError as exc:
                    self.assertEqual(exc.code, "ENGINE_BUSY")
                    return None

            with ThreadPoolExecutor(max_workers=2) as pool:
                attempts = list(pool.map(publish, range(2)))
            self.assertEqual(attempts.count(None), 1)
            current = client.status(run)
            self.assertIn(current["attempt_id"], attempts)
            self.assertEqual(
                list(inbox.iterdir()), [inbox / (current["attempt_id"] + ".json")]
            )
            with self.assertRaises(QueueError):
                client.submit(
                    run, {**current, "manifest_sha256": "a" * 64}, action="resume"
                )
            results = pending / "results" / current["attempt_id"]
            results.mkdir(parents=True)
            (pending / "claimed").mkdir()
            assignment = next(inbox.iterdir())
            assignment.rename(pending / "claimed" / assignment.name)
            identity = {
                key: current[key] for key in ("attempt_id", "assignment_sha256")
            }
            raw = encode(
                {
                    **identity,
                    "schema": "sprezzatura-completion-v1",
                    "process_identity": {
                        key: current[key] for key in ("binary_sha256", "argv_sha256")
                    },
                    "manifest_sha256": "a" * 64,
                    "exit_code": 3,
                    "result": {},
                }
            )
            (results / "result.json").write_bytes(raw)
            (results / "event.json").write_bytes(
                encode(
                    {
                        **identity,
                        "schema": "sprezzatura-queue-event-v1",
                        "status": "PAUSED",
                        "exit_code": 3,
                        "result_sha256": digest(raw),
                    }
                )
            )
            paused = client.status(run)
            entered.clear()
            release.clear()
            with (
                ThreadPoolExecutor(max_workers=2) as pool,
                patch("sprezzatura.worker._publish", fail_publish),
            ):
                writer = pool.submit(client.submit, run, paused, action="resume")
                self.assertTrue(entered.wait(5))
                reader = pool.submit(client.status, run)
                try:
                    with self.assertRaises(TimeoutError):
                        reader.result(timeout=0.1)
                finally:
                    release.set()
                with self.assertRaises(QueueError):
                    writer.result()
                self.assertEqual(reader.result(), paused)

    def test_audit_failed_is_a_terminal_completion(self):
        from sprezzatura.worker import QueueError, WorkerQueue, digest, encode

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            client = WorkerQueue(root, "b" * 64)
            run = root / "run"
            run.mkdir(mode=0o700)
            attempt = "a" * 32
            job = self._assignment(run, attempt, "wfrows")
            meta = json.loads((run / "current.json").read_bytes())
            claimed = root / "pending/claimed"
            claimed.mkdir(parents=True)
            (claimed / (attempt + ".json")).write_bytes(job)
            results = root / "pending/results" / attempt
            results.mkdir(parents=True)
            identity = {
                "attempt_id": attempt,
                "assignment_sha256": digest(job),
                "exit_code": 4,
            }
            raw = encode(
                {
                    **identity,
                    "schema": "sprezzatura-completion-v1",
                    "process_identity": {
                        key: meta[key] for key in ("binary_sha256", "argv_sha256")
                    },
                    "manifest_sha256": "a" * 64,
                    "result": {"converged": False},
                }
            )
            (results / "result.json").write_bytes(raw)
            event = {
                **identity,
                "schema": "sprezzatura-queue-event-v1",
                "status": "AUDIT_FAILED",
                "result_sha256": digest(raw),
            }
            (results / "event.json").write_bytes(encode(event))
            state = client.status(run)
            self.assertEqual(state["exit_code"], 4)
            self.assertEqual(state["status"], "AUDIT_FAILED")
            page = client.attempt_events(run, meta)
            self.assertTrue(page["terminal"])
            self.assertIsNone(page["next_cursor"])
            self.assertEqual(page["diagnostic"]["category"], "audit_failed")
            (results / "event.json").write_bytes(encode({**event, "status": "FAILED"}))
            with self.assertRaises(QueueError):
                client.status(run)

    def test_queue_failure_receipts(self):
        from sprezzatura.worker import QueueError, WorkerQueue, digest, encode, write

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            client = WorkerQueue(root, "b" * 64)
            run = root / "run"
            run.mkdir(mode=0o700)
            attempt = "a" * 32
            job = self._assignment(run, attempt)
            identity = {"attempt_id": attempt, "assignment_sha256": digest(job)}
            claimed = root / "pending/claimed"
            claimed.mkdir(parents=True)
            write(claimed / (attempt + ".json"), job)
            results = root / "pending/results" / attempt
            results.mkdir(parents=True)
            event = results / "event.json"
            result = results / "result.json"
            for code, status in ((1, "FAILED"), (5, "RECONCILIATION_REQUIRED")):
                fields = {
                    **identity,
                    "status": status,
                    "schema": "sprezzatura-queue-event-v1",
                }
                raw = encode({**fields, "error": "worker interrupted"})
                result.write_bytes(raw)
                record = {**fields, "exit_code": code, "result_sha256": digest(raw)}
                event.write_bytes(encode(record))
                self.assertEqual(client.status(run)["status"], status)
                for bad in (
                    encode({**record, "exit_code": True}),
                    encode({**record, "attempt_id": "e" * 32}),
                    encode({**record, "result_sha256": "d" * 64}),
                    b'{"status":"SUCCEEDED",' + encode(record)[1:],
                    b'{"untrusted":NaN,' + encode(record)[1:],
                ):
                    event.write_bytes(bad)
                    with self.assertRaises(QueueError) as caught:
                        client.status(run)
                    self.assertEqual(caught.exception.code, "ENGINE_RECEIPT")

    def test_public_diagnostic_fields(self):
        from sprezzatura.worker import _diagnostic

        error = {"status": "FAILED", "error": "missing JSON member schema"}
        self.assertEqual(_diagnostic(error)["field"], "schema")
        error["error"] += " /private"
        self.assertNotIn("/private", str(_diagnostic(error)))
        error["error"] = "expected JSON number"
        self.assertEqual(_diagnostic(error)["hint"], error["error"])
        error["error"] = "CT differs from Original reference"
        self.assertEqual(_diagnostic(error)["field"], "ct")
        self.assertIn("CT level, origin and spacing", _diagnostic(error)["hint"])
        error["error"] = "incomplete streamed reference"
        self.assertEqual(_diagnostic(error)["field"], "reference")
        self.assertIn("weights", _diagnostic(error)["hint"])
        for reason in ("missing JSON member count", "expected nonnegative integer"):
            error["error"] = f"count: {reason}"
            self.assertEqual(_diagnostic(error)["field"], "count")
            self.assertEqual(_diagnostic(error)["hint"], error["error"])
        for field in ("surface.width", "surface.height", "surface.pitch_um"):
            cause = (
                "conflicts with pixel dimensions"
                if field.endswith("um")
                else "must be at least 2"
            )
            error["error"] = f"{field} {cause}"
            self.assertEqual(_diagnostic(error)["field"], field)
            self.assertEqual(_diagnostic(error)["hint"], error["error"])
        for message, field in (
            ("solver.dtype must be float64", "solver.dtype"),
            ("surface.height: expected nonnegative integer", "surface.height"),
            ("expected geometry path or path object", "fibres.geometry"),
            ("expected afv path or path object", "fibres.afv"),
            ("sheets: surface.level conflicts with surface.levels", "surface.level"),
            ("invalid winding pages[0]", "pages[0]"),
        ):
            result = _diagnostic({"status": "FAILED", "error": message + " /private"})
            self.assertEqual(result["field"], field)
            self.assertNotIn("/private", str(result))

    def test_export_revision_bytes(self):
        from sprezzatura.worker import Controls, QueueError, WorkerQueue, digest

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            queue = WorkerQueue(root, "b" * 64)
            run = root / "export"
            run.mkdir(mode=0o700)
            work = run / "work"
            work.mkdir(mode=0o700)
            recipe = {"id": 2**53 + 1, "level": 1}
            args = (run, "export-afv", recipe, None, Controls())
            raw = b'{ "id": 9007199254740993, "level": 1 }\r\n'
            for bad in (
                raw.replace(b"1 }", b"true }"),
                raw.replace(b"993", b"992"),
                raw + b" " * (1 << 20),
                b'{"x":1,"x":2}',
                b"\xff",
            ):
                with self.assertRaises(QueueError):
                    queue.prepare(*args, recipe_bytes=bad)
                self.assertFalse(list(work.iterdir()))
            meta = queue.prepare(*args, recipe_bytes=raw)
            self.assertEqual(meta["config_sha256"], digest(raw))
            self.assertEqual((work / "recipe.json").read_bytes(), raw)

    def test_prepared_controls_are_bound_to_first_submission(self):
        from sprezzatura.worker import (
            CATALOGUE_SHA256,
            Controls,
            QueueError,
            WorkerQueue,
            encode,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            client = WorkerQueue(root, "b" * 64)
            for folder in (root / "pending", root / "pending/inbox"):
                folder.mkdir(mode=0o700)
            (root / "pending/runtime.json").write_bytes(
                encode(
                    {
                        "schema": "sprezzatura-queue-runtime-v1",
                        "binary_sha256": client.binary_sha256,
                        "catalogue_sha256": CATALOGUE_SHA256,
                    }
                )
            )
            controls = Controls(iterations=0, until="field")
            for key, value in (("iterations", 0), ("keep_sweeps", 1)):
                run = root / key
                run.mkdir(mode=0o700)
                (run / "work").mkdir(mode=0o700)
                meta = client.prepare(
                    run, "scroll solve", {}, None, Controls(**{key: value})
                )
                with self.assertRaises(QueueError):
                    client.submit(run, meta, Controls(**{key: bool(value)}))
                self.assertFalse((run / "current.json").exists())
                self.assertFalse(list((root / "pending/inbox").iterdir()))
            for i, supplied in enumerate((None, controls)):
                run = root / str(i)
                run.mkdir(mode=0o700)
                (run / "work").mkdir(mode=0o700)
                meta = client.prepare(
                    run, "run", {"solver": {"mode": "session"}}, None, controls
                )
                with self.assertRaises(QueueError):
                    client.submit(run, meta, Controls(iterations=1))
                self.assertFalse((run / "current.json").exists())
                submitted = client.submit(run, meta, supplied)
                path = root / "pending/inbox" / (submitted["attempt_id"] + ".json")
                args = json.loads(path.read_bytes())["argv"]
                self.assertEqual(args[args.index("--until") + 1], "field")
                self.assertEqual(args[args.index("--iterations") + 1], "0")

    def test_terminal_revision_roots(self):
        from sprezzatura.worker import QueueError, _product_stage, project_inputs

        charts = [
            {"mesh": f"batch/{i}.obj", "source_ids": [i, i + 1, i + 2]}
            for i in range(2)
        ]
        patches = {"schema": "patch-assembly-v1", "charts": charts}
        cases = {
            "hash": {"source": "batch/item"},
            "inspect": {"source": "batch/ct.npy"},
            "verify-tifxyz": {"source": "batch/tifxyz"},
            "consensus": {
                "schema": "consensus-v1",
                "field": "batch/field.npy",
                "constraints": "batch/constraints.npz",
            },
            "classify-predicates": {
                "schema": "predicates-v1",
                "mode": "contact",
                "rows": "batch/rows.npy",
            },
            "orient-grid": {
                "schema": "grid-orientation-v1",
                "grid": "batch/grid.npy",
                "spiral_outward_sense": "ACW",
            },
            "assemble-patches": patches,
            "mesh-store": {
                "schema": "mesh-store-v1",
                "tiles": [{"mesh": "batch/part.obj", "keys": ["a", "b", "c"]}],
            },
            "materialize-predictions": {
                "schema": "materialize-predictions-v1",
                "shape_zyx": [1, 2, 3],
                "tiles": [
                    {
                        "offset_zyx": [0, 0, 0],
                        "probabilities": "batch/p.npy",
                        "support": "batch/m.npy",
                    }
                ],
            },
            "query-ranges": {
                "schema": "query-ranges-v1",
                "field": "batch/f.npy",
                "index": "batch/index",
                "receipt_sha256": "a" * 64,
                "lower_zyx": [0] * 3,
                "upper_zyx": [1] * 3,
            },
            "scroll site": {
                "schema": "scroll-site-v1",
                "renders": "batch/renders",
                "title": "Test",
            },
        }
        for op, recipe in cases.items():
            with self.subTest(op=op):
                self.assertEqual(project_inputs(op, recipe), {"batch"})
                with self.assertRaises(QueueError):
                    project_inputs(op, {**recipe, "argv": ["--output", "other"]})
        self.assertEqual(project_inputs("scroll plan", {}), set())
        for key in ("args", "argv", "output", "provider"):
            with self.subTest(key=key), self.assertRaises(QueueError):
                project_inputs("audit-surface", {"ct": "batch/ct", key: "other"})
        uvw = {"ct": "ct.zarr", "reference": {"original": "Original/level-0"}}
        self.assertEqual(project_inputs("export-uvw", uvw), {"ct.zarr", "Original"})
        for original in (
            "level-0",
            "../level",
            "/tmp/level",
            "Original/../level",
            None,
        ):
            with self.assertRaises(QueueError):
                project_inputs("export-uvw", {"reference": {"original": original}})
        with self.assertRaises(QueueError):
            project_inputs("query-uvw", uvw)
        for op, override in (
            ("mesh-store", {"tiles": [{"mesh": "../part.obj", "keys": ["a"]}]}),
            ("mesh-store", {"tiles": [{"mesh": "m", "keys": [], "extra": 1}]}),
            ("materialize-predictions", {"shape_zyx": [True, 2, 3]}),
            ("query-ranges", {"receipt_sha256": "wrong"}),
            ("query-ranges", {"index": "/other/index"}),
        ):
            with self.assertRaises(QueueError):
                project_inputs(op, {**cases[op], **override})
        for path in ("../file", "batch//file", "batch/./file", "STOP/file", "/file"):
            with self.assertRaises(QueueError):
                project_inputs("hash", {"source": path})
        for scale in (False, 0, float("inf"), 10**400):
            with self.assertRaises(QueueError):
                project_inputs("assemble-patches", {**patches, "world_unit_um": scale})
        for op in ("extract-range", "join-ranges"):
            self.assertEqual(_product_stage(op, "data/data/mesh.obj"), op)

    def test_worker_boundary(self):
        from sprezzatura.worker import Controls, QueueError, capabilities

        catalogue = json.loads((ROOT / "apps/native/catalogue.json").read_bytes())
        self.assertEqual(
            list(catalogue["queue"]), [item["invocation"] for item in capabilities()]
        )
        with self.assertRaises(QueueError):
            Controls(iterations=0).arguments("scroll merge")
        self.assertEqual(
            Controls(until="mesh").arguments("prepared resume"), ["--until", "mesh"]
        )
        with self.assertRaises(QueueError):
            Controls(until="mesh").arguments("prepared verify")
        for name in ("scroll solve", "scroll run"):
            for keep in (1, 2):
                self.assertEqual(
                    Controls(keep_sweeps=keep).arguments(name),
                    ["--keep-sweeps", str(keep)],
                )
            for bad in (False, 0, -1, 1.5):
                with self.assertRaises(QueueError):
                    Controls(keep_sweeps=bad).arguments(name)
        with self.assertRaises(QueueError):
            Controls(keep_sweeps=1).arguments("run")
        for name in ("routers/engine.py", "services/engine.py"):
            code = (ROOT / "studio/services/api/studio_api" / name).read_text()
            self.assertIn("from sprezzatura.worker import", code)
            for forbidden in ("sprezzatura-attempt-v1", "argv", "subprocess", "inbox"):
                self.assertNotIn(forbidden, code)

    def test_retired_runtime(self):
        self.assertFalse((ROOT / "components/cli").exists())
        self.assertFalse(list((ROOT / "components/core").rglob("*.py")))
        for folder in ("apps/native", "engine/src", "python/sprezzatura/src"):
            for path in (ROOT / folder).rglob("*"):
                if path.suffix in {".cpp", ".hpp", ".py", ".json", ".cu"}:
                    self.assertNotRegex(
                        path.read_text(),
                        r"(?i)build-atlas|qual-v2|flatboi|helana|winding_field\b|winding-field-cli",
                        str(path),
                    )

    def test_historical_conversion_never_starts_a_new_run(self):
        from sprezzatura import EngineError
        from sprezzatura.migration import migrate

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "old"
            source.mkdir()
            checkpoint = source / "CHECKPOINT.json"
            checkpoint.write_bytes(b"corrupt")
            target = source.with_name("new")
            with self.assertRaisesRegex(EngineError, "Unsupported"):
                migrate(source / "recipe", source, target)
            self.assertEqual(checkpoint.read_bytes(), b"corrupt")
            self.assertFalse(target.exists())

    def test_compatibility_only(self):
        import inspect

        from sprezzatura.field import solve_field
        from sprezzatura.relations import solve_with_relations

        catalogue = json.loads((ROOT / "apps/native/catalogue.json").read_text())
        common = {"prepared": None, "return_tensor": False}
        expected = {
            "field.solve_field": dict(common, kernel=None),
            "relations.solve_with_relations": common,
        }
        self.assertEqual(catalogue["python_compatibility_only"], expected)
        for fn in (solve_field, solve_with_relations):
            params = inspect.signature(fn).parameters
            name = fn.__module__.split(".")[-1] + "." + fn.__name__
            for key, default in expected[name].items():
                self.assertIs(params[key].default, default)
                annotation = "None" if default is None else "Literal[False]"
                self.assertEqual(params[key].annotation, annotation)

    def test_module_matches_the_catalogue(self):
        # SDK-104: the typed wrappers are generated from apps/native/catalogue.json.
        result = subprocess.run(
            [sys.executable, "python/sprezzatura/generate_commands.py", "--check"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        catalogue = json.loads((ROOT / "apps/native/catalogue.json").read_text())
        names = {
            "_".join(e["command"]).replace("-", "_") for e in catalogue["commands"]
        }
        rows = next(e for e in catalogue["commands"] if e["command"] == ["wfrows"])
        self.assertEqual(len(rows["subcommands"]), 11)
        names.update("wfrows_" + k.replace("-", "_") for k in rows["subcommands"])
        self.assertEqual(names, set(commands.__all__))

    def test_typed_wfrows(self):
        with patch.object(workflow, "run_words") as run:
            commands.wfrows_resume_to(Path("p"), "d", 5, block_size=4, events=True)
            run.assert_called_once_with(
                ["wfrows", "--block-size", "4", "--events", "resume-to", "p", "d", "5"],
                check=True,
            )
            run.reset_mock()
            with self.assertRaises(TypeError):
                commands.wfrows_resume("p", "d", True)
            with self.assertRaises(TypeError):
                commands.wfrows_snapshot("p", "d", events=True)
            run.assert_not_called()

    def test_catalogue_flags_and_log_defaults(self):
        catalogue = json.loads((ROOT / "apps/native/catalogue.json").read_text())
        flags = {
            key
            for entry in catalogue["commands"]
            for key, option in entry["options"].items()
            if option["type"] == "flag"
        }
        with patch.object(workflow, "run_words") as run:
            commands.logs(output="job")
            self.assertEqual(run.call_args.args[0], ["logs", "--output", "job"])
            commands.logs(output="job", json=True, heartbeats=True)
            self.assertEqual(
                run.call_args.args[0],
                ["logs", "--output", "job", "--json", "--heartbeats"],
            )
            with self.assertRaises(TypeError):
                commands.logs(output="job", json="true")
        self.assertEqual(flags, workflow._FLAGS)

    def test_options_become_command_words(self):
        seen = []
        with patch.object(
            workflow, "run_words", lambda words, check: seen.append(words)
        ):
            commands.scroll_solve(
                config="s.json", output="out", sweeps=10, keep_sweeps=2
            )
            commands.monitor(log="e.jsonl", once=True)
            commands.fetch_zarr(config="m.json", output="cache")
            commands.fibres(
                config="f.json",
                provider="/p",
                checkpoint="c",
                device=["cuda:0", "cuda:1"],
                output="o",
            )
            commands.wfrows("--help")
            commands.reconstruct(
                ct="ct.npy",
                voxel_um=9.6,
                output="run",
                guards="safe",
                spiral=True,
                stitch=True,
                sheet_lock=True,
                spill_rows=True,
                audit=True,
            )
        self.assertEqual(
            seen,
            [
                [
                    "scroll",
                    "solve",
                    "--config",
                    "s.json",
                    "--output",
                    "out",
                    "--sweeps",
                    "10",
                    "--keep-sweeps",
                    "2",
                ],
                ["monitor", "--log", "e.jsonl", "--once"],
                ["fetch-zarr", "--config", "m.json", "--output", "cache"],
                [
                    "fibres",
                    "--config",
                    "f.json",
                    "--provider",
                    "/p",
                    "--checkpoint",
                    "c",
                    "--device",
                    "cuda:0,cuda:1",
                    "--output",
                    "o",
                ],
                ["wfrows", "--help"],
                [
                    "reconstruct",
                    "--ct",
                    "ct.npy",
                    "--voxel-um",
                    "9.6",
                    "--output",
                    "run",
                    "--spill-rows",
                    "--guards",
                    "safe",
                    "--spiral",
                    "--stitch",
                    "--sheet-lock",
                    "--audit",
                ],
            ],
        )

    def test_sweep_verification_reuses_the_original_mapping(self):
        seen = []
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                workflow, "run_words", lambda words, check: seen.append(words)
            ),
        ):
            config = {"schema": "sprezzatura-native-v1", "observations": {}}
            with self.assertRaises(workflow.EngineError):
                commands.scroll_verify(config=config, config_dir=folder, output="out")
            self.assertEqual(list(Path(folder).iterdir()), [])
            commands.scroll_solve(config=config, config_dir=folder, output="out")
            commands.scroll_verify(config=config, config_dir=folder, output="out")
            self.assertEqual(seen[1], ["scroll", "verify", *seen[0][2:]])
            self.assertEqual(len(list(Path(folder).iterdir())), 1)
            commands.scroll_verify(output="tiles", chunk=16)
            self.assertEqual(
                seen[2], ["scroll", "verify", "--output", "tiles", "--chunk", "16"]
            )

    def test_mapping_configuration_is_content_addressed(self):
        seen = []
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                workflow, "run_words", lambda words, check: seen.append(words)
            ),
        ):
            config = {"schema": "sprezzatura-native-v1", "ct": "ct.npy"}
            commands.plan(config=config, config_dir=folder)
            commands.plan(config=dict(reversed(config.items())), config_dir=folder)
            files = list(Path(folder).iterdir())
            self.assertEqual(len(files), 1)
            self.assertEqual(json.loads(files[0].read_text()), config)
            self.assertEqual(seen[0], seen[1])
            self.assertEqual(seen[0], ["plan", "--config", str(files[0])])
            files[0].write_text("{}\n")
            with self.assertRaises(workflow.EngineError):
                commands.plan(config=config, config_dir=folder)
        with self.assertRaises(TypeError):
            workflow.run("monitor", log="x", once="yes")
        with self.assertRaises(TypeError):
            workflow.run("verify", output="x", chunk=True)

    def test_benchmark_wrapper_handles_flags_and_defaults(self):
        seen = []
        with patch.object(
            workflow, "run_words", lambda words, check: seen.append(words)
        ):
            commands.benchmark(
                output="bench_out", seconds=10, sheet_lock=True, keep=False
            )
            commands.benchmark(
                output="bench_keep",
                keep=True,
                solver_device="cuda:0",
                surface_cuda="libwf_surface_cuda.so",
                surface_precision="mixed",
            )
        self.assertEqual(
            seen,
            [
                [
                    "benchmark",
                    "--output",
                    "bench_out",
                    "--seconds",
                    "10",
                    "--sheet-lock",
                ],
                [
                    "benchmark",
                    "--output",
                    "bench_keep",
                    "--solver-device",
                    "cuda:0",
                    "--surface-cuda",
                    "libwf_surface_cuda.so",
                    "--surface-precision",
                    "mixed",
                    "--keep",
                ],
            ],
        )

    def test_logs_resources_reconstruct_and_multi_turn_wrappers(self):
        seen = []
        with patch.object(
            workflow, "run_words", lambda words, check: seen.append(words)
        ):
            commands.logs(output="run_dir")
            commands.logs(
                log="run.events.jsonl", level="WARN", json=True, heartbeats=True
            )
            commands.resources_inspect(json=True)
            commands.reconstruct(
                ct="ct.npy",
                voxel_um=8.0,
                output="rec_out",
                flatten="turn-slim",
                surface_cuda="libwf_surface_cuda.so",
                surface_precision="fp64",
                tiff_compression_level=3,
                no_write_npy=True,
                pixel_lock=True,
                turn_metric_strict=True,
            )
            commands.multi_turn(config="mt.json", output="mt_out")
        self.assertEqual(
            seen,
            [
                ["logs", "--output", "run_dir"],
                [
                    "logs",
                    "--log",
                    "run.events.jsonl",
                    "--level",
                    "WARN",
                    "--json",
                    "--heartbeats",
                ],
                ["resources", "inspect", "--json"],
                [
                    "reconstruct",
                    "--ct",
                    "ct.npy",
                    "--voxel-um",
                    "8.0",
                    "--output",
                    "rec_out",
                    "--flatten",
                    "turn-slim",
                    "--pixel-lock",
                    "--turn-metric-strict",
                    "--surface-cuda",
                    "libwf_surface_cuda.so",
                    "--surface-precision",
                    "fp64",
                    "--tiff-compression-level",
                    "3",
                    "--no-write-npy",
                ],
                ["multi-turn", "--config", "mt.json", "--output", "mt_out"],
            ],
        )

    def test_worker_surface_cuda_confinement_products_and_public_logs(self):
        from sprezzatura.worker import (
            CATALOGUE_SHA256,
            Controls,
            QueueError,
            WorkerQueue,
            _product_name,
            _public_event,
            encode,
        )

        # New product regexes for extract-sheet (material_fit), audit-surface (diagnostic_maps), fetch-zarr (v3)
        self.assertEqual(
            _product_name("extract-sheet", "data/material_xyz.npy"),
            "data~material_xyz.npy",
        )
        self.assertEqual(
            _product_name("extract-sheet", "data/material_to_sample_um.npy"),
            "data~material_to_sample_um.npy",
        )
        self.assertEqual(
            _product_name("audit-surface", "data/distortion.npy"),
            "data~distortion.npy",
        )
        self.assertEqual(
            _product_name("fetch-zarr", "data/zarr.json"),
            "data~zarr.json",
        )
        self.assertEqual(
            _product_name("fetch-zarr", "data/c/0/0/1"),
            "data~c~0~0~1",
        )

        # Structured log events preserve severity/component/ts and redact absolute host paths
        ev = _public_event(
            json.dumps(
                {
                    "event": "log",
                    "seq": 3,
                    "ts": "2026-12-29T00:00:00Z",
                    "level": "WARN",
                    "stage": "extract-sheet",
                    "component": "sheet_extract",
                    "message": "reading /secret/host/path/file.npy failed",
                }
            ).encode()
        )
        self.assertEqual(ev["event"], "log")
        self.assertEqual(ev["level"], "WARN")
        self.assertEqual(ev["stage"], "extract-sheet")
        self.assertEqual(ev["component"], "sheet_extract")
        self.assertNotIn("/secret/host", ev["message"])

        # Surface CUDA confinement: unauthorized surface_cuda rejected, opt-in pin admitted!
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            pending = root / "pending"
            inbox = pending / "inbox"
            run = root / "run"
            for folder in (pending, inbox, run, run / "work"):
                folder.mkdir(mode=0o700)
            base_es = {
                "schema": "sprezzatura-sheet-extract-v1",
                "field": "field.npy",
                "grid": {"origin_xyz": [0, 0, 0], "spacing_xyz": [1, 1, 1]},
                "sheet_step": 1.0,
                "level": 1.0,
            }
            unauth = WorkerQueue(root, "b" * 64)
            for bad in (
                {"surface_cuda": "/tmp/evil.so"},
                {"surface_cuda": "e" * 64},
                {"cudss": "/tmp/evil.so"},
            ):
                with self.assertRaises(QueueError):
                    unauth.prepare(
                        run, "extract-sheet", {**base_es, **bad}, None, Controls()
                    )

            # Opt-in authorized surface_cuda pin works when runtime probe matches
            pin = "e" * 64
            auth = WorkerQueue(root, "b" * 64, surface_cuda_sha256=pin)
            runtime = {
                "schema": "sprezzatura-queue-runtime-v1",
                "binary_sha256": auth.binary_sha256,
                "catalogue_sha256": CATALOGUE_SHA256,
                "policy": {
                    "provider_sha256": None,
                    "checkpoints": [],
                    "inference_cuda": False,
                    "inference_cuda_count": 0,
                    "online_fetch": False,
                    "surface_cuda_sha256": pin,
                    "cudss_sha256": None,
                },
                "surface_cuda_probe_sha256": pin,
            }
            (pending / "runtime.json").write_bytes(encode(runtime))
            info = auth.check_runtime()
            self.assertTrue(info["surface_cuda_authorized"])
            self.assertTrue(info["surface_cuda_probe_matches"])
            self.assertTrue(info["cuda_slim_authorized"])
            meta = auth.prepare(
                run, "extract-sheet", {**base_es, "surface_cuda": pin}, None, Controls()
            )
            self.assertEqual(meta["surface_cuda_sha256"], pin)

    def test_surface_cuda_ctypes_module_loads(self):
        import os

        from sprezzatura import surface_cuda

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WF_SURFACE_CUDA_LIBRARY", None)
            with self.assertRaises(workflow.EngineError):
                surface_cuda.surface_cuda_library_path()
        self.assertEqual(surface_cuda._prec("auto"), 0)
        self.assertEqual(surface_cuda._prec("fp64"), 1)
        self.assertEqual(surface_cuda._prec("mixed"), 2)
        with self.assertRaises(ValueError):
            surface_cuda._prec("fp16")  # type: ignore[arg-type]
        built = (
            Path(__file__).resolve().parents[3]
            / "build/cuda-verify/libwf_surface_cuda.so"
        )
        if built.is_file():
            self.assertEqual(
                surface_cuda.surface_cuda_library_path(built), built.resolve()
            )


if __name__ == "__main__":
    unittest.main()
