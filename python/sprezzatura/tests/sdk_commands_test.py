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
            state = {"status": "SUCCEEDED", "products": {name: digest(b"first")}}
            with (
                patch.object(WorkerQueue, "status", return_value=state),
                patch("hashlib.file_digest", wraps=hashlib.file_digest) as hashed,
            ):
                for _ in range(3):
                    self.assertEqual(queue.product(folder, name)[0], path)
                self.assertEqual(hashed.call_count, 1)
                path.with_suffix(".tmp").write_bytes(b"other")
                path.with_suffix(".tmp").replace(path)
                with self.assertRaises(QueueError):
                    queue.product(folder, name)

    def test_recover_committed_submission_once(self):
        from sprezzatura.worker import CATALOGUE_SHA256, QueueError, WorkerQueue, encode

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            client = WorkerQueue(root, "b" * 64)
            run = root / "run"
            pending = root / "pending"
            inbox = pending / "inbox"
            for folder in (run, pending, inbox, pending / "claimed"):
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
            committed = []

            def persist(intent, response):
                committed.append((intent, response))
                raise ConnectionError("lost commit acknowledgement")

            with (
                patch("sprezzatura.worker.sync_dir", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                client.submit(
                    run,
                    {"operation": "run", "config_sha256": "d" * 64},
                    commit_intent=persist,
                )
            self.assertEqual(committed, [])
            self.assertFalse(list(inbox.iterdir()))
            with self.assertRaises(ConnectionError):
                client.submit(
                    run,
                    {"operation": "run", "config_sha256": "d" * 64},
                    commit_intent=persist,
                )
            intent, response = committed[0]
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

    def test_interrupted_publication_is_not_queued(self):
        from sprezzatura.worker import WorkerQueue, digest, encode

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / "run"
            inbox = root / "pending/inbox"
            claimed = root / "pending/claimed"
            for folder in (run, root / "pending", inbox, claimed):
                folder.mkdir(mode=0o700)
            client = WorkerQueue(root, "b" * 64)
            attempt = "a" * 32
            raw = encode({"attempt_id": attempt})
            (run / "current.json").write_bytes(
                encode({"attempt_id": attempt, "assignment_sha256": digest(raw)})
            )
            staged = inbox / ("." + attempt)
            staged.write_bytes(raw)
            self.assertEqual(client.status(run)["status"], "RECONCILIATION_REQUIRED")
            self.assertEqual(list(inbox.iterdir()), [staged])
            published = inbox / (attempt + ".json")
            staged.rename(published)
            self.assertEqual(client.status(run)["status"], "QUEUED")
            published.rename(claimed / published.name)
            self.assertEqual(client.status(run)["status"], "RUNNING")
            (claimed / published.name).unlink()
            self.assertEqual(client.status(run)["status"], "RECONCILIATION_REQUIRED")

    def test_single_publication_per_run(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        from sprezzatura.worker import (
            CATALOGUE_SHA256,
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
            meta = {"operation": "run", "config_sha256": "d" * 64}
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

    def test_queue_failure_receipts(self):
        from sprezzatura.worker import QueueError, WorkerQueue, digest, encode, write

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            client = WorkerQueue(root, "b" * 64)
            run = root / "run"
            run.mkdir(mode=0o700)
            attempt = "a" * 32
            identity = {"attempt_id": attempt, "assignment_sha256": "c" * 64}
            write(run / "current.json", encode(identity))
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

    def test_worker_boundary(self):
        from sprezzatura.worker import Controls, QueueError, capabilities

        catalogue = json.loads((ROOT / "apps/native/catalogue.json").read_bytes())
        self.assertEqual(
            list(catalogue["queue"]), [item["invocation"] for item in capabilities()]
        )
        with self.assertRaises(QueueError):
            Controls(iterations=0).arguments("scroll merge")
        with self.assertRaises(QueueError):
            Controls(until="mesh").arguments("prepared resume")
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
        self.assertEqual(names, set(commands.__all__))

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


if __name__ == "__main__":
    unittest.main()
