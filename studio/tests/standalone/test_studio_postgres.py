"""Negative checks for the disposable PostgreSQL and worker rehearsal."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.tools import studio_postgres as check


class StudioPostgresTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_historical_routes_only_in_local_rehearsals(self):
        for production, mode, native in ((False, "local-check", "0"), (True, "production", "1")):
            with self.subTest(mode=mode):
                env = check.rehearsal_env(self.root, production=production)
                self.assertEqual(env["STUDIO_ENV"], mode)
                self.assertEqual(env["STUDIO_NATIVE_ONLY"], native)
                self.assertEqual(env["STUDIO_REQUIRE_HTTPS"], "1")
                self.assertEqual(env["STUDIO_AUTH_MODE"], "oidc")
                self.assertNotEqual(env["STUDIO_WORKER_TOKEN"], env["STUDIO_PREVIEW_TOKEN"])

    def test_database_is_private_and_removed_on_failure(self):
        # Exercise planning and cleanup only.
        with (
            patch.object(check, "docker_env", return_value={}),
            patch.object(check.subprocess, "run") as run,
            self.assertRaisesRegex(RuntimeError, "fixture failed"),
            check.docker_database(self.root) as url,
        ):
            self.assertEqual(url, f"postgresql+psycopg://studio@/studio?host={self.root}/pg")
            config = json.loads((self.root / "compose.json").read_bytes())
            self.assertEqual(set(config["services"]), {"db"})
            db = config["services"]["db"]
            self.assertEqual(db["network_mode"], "none")
            self.assertNotIn("ports", db)
            self.assertEqual(db["volumes"], [f"{self.root}/pg:/var/run/postgresql"])
            raise RuntimeError("fixture failed")
        up, down = (call.args[0] for call in run.call_args_list)
        self.assertEqual(up[:6], down[:6])
        self.assertIn("up", up)
        self.assertIn("down", down)
        self.assertIn("--volumes", down)

    def test_refuse_rootful_daemon(self):
        with (
            patch.object(check.subprocess, "check_output", return_value=b'["name=seccomp"]'),
            self.assertRaisesRegex(RuntimeError, "rootless"),
        ):
            check.docker_env(self.root)

    def test_image_match_is_mandatory(self):
        args = (None, None, self.root / "cert.pem")
        with self.assertRaisesRegex(RuntimeError, "immutable"):
            check.container_demo(self.root, "example:latest", *args)
        image = "sha256:" + "e" * 64
        cfg = {"Labels": {"org.opencontainers.image.revision": "f" * 40}}
        inspection = json.dumps([{"Id": image, "Config": cfg}])
        with (
            patch.object(check, "docker_env", return_value={}),
            patch.object(check.subprocess, "check_output", side_effect=["d" * 40, inspection]),
            self.assertRaisesRegex(RuntimeError, "revision"),
        ):
            check.container_demo(self.root, image, *args)

    def test_receipts_and_worker_scope(self):
        (self.root / "field").mkdir()
        checkpoint = self.root / "field/CHECKPOINT.json"
        checkpoint.write_bytes(b"{}")
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        field = {"status": "FIELD_READY", "checkpoint_sha256": digest}
        body = json.dumps(field).encode()
        field_hash = hashlib.sha256(body).hexdigest()
        (self.root / "FIELD.json").write_bytes(body)
        bundle = {
            "status": "COMPLETE",
            "config": {"device": "cpu"},
            "stages": {"field": {"receipt": "FIELD.json", "sha256": field_hash}},
        }
        (self.root / "RUN.json").write_text(json.dumps(bundle))
        result = {
            "state": "COMPLETED",
            "publication_state": "PUBLISHED",
            "physical_review": "UNVALIDATED",
            "attempt_count": 1,
            "latest_attempt": {
                "started_at": "2026-01-01",
                "exit_code": 0,
                "process_identity": {},
                "observation": {"receipts": {"field": field}},
            },
        }
        self.assertEqual(check.verify_receipts(self.root, result, None), (field_hash, digest))
        with self.assertRaisesRegex(RuntimeError, "identity"):
            check.verify_receipts(self.root, result, "sha256:" + "a" * 64)
        with self.assertRaisesRegex(RuntimeError, "attempt"):
            check.verify_receipts(self.root, result | {"attempt_count": 2}, None)
        checkpoint.write_bytes(b'{"changed":true}')
        with self.assertRaisesRegex(RuntimeError, "chain"):
            check.verify_receipts(self.root, result, None)
