"""Check the Studio Compose URL at the actual pg_dump boundary."""

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "backup", Path(__file__).resolve().parents[1] / "studio/tools/backup.py"
)
backup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(backup)


class Backup(unittest.TestCase):
    def dump(self, url, data=b"-- PostgreSQL database dump"):
        def simulate(*args, stdout, **kwargs):
            stdout.write(data)
            return subprocess.CompletedProcess([], 0)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(backup.shutil, "which", return_value="/usr/bin/pg_dump"),
            patch.object(subprocess, "run", side_effect=simulate) as run,
        ):
            meta = backup._dump_database(url, Path(tmp))
            self.assertEqual(meta["kind"], "postgresql")
            self.assertEqual(meta["file"], "studio.sql")
            return run.call_args

    def test_compose_driver(self):
        for suffix in ("/wf_source", "studio@[::1]:5432/field%20data?sslmode=require"):
            with self.subTest(suffix=suffix):
                call = self.dump("postgresql+psycopg://" + suffix)
                self.assertEqual(call.args[0][-1], "postgresql://" + suffix)

    def test_libpq_unchanged(self):
        url = "postgresql:///wf_source?application_name=postgresql+psycopg"
        self.assertEqual(self.dump(url).args[0][-1], url)

    def test_compose_password_not_in_argv(self):
        call = self.dump("postgresql+psycopg://studio:synthetic%40value@db:5432/studio")
        self.assertEqual(call.args[0][-1], "postgresql://studio@db:5432/studio")
        self.assertEqual(call.kwargs["env"]["PGPASSWORD"], "synthetic@value")

    def test_query_password(self):
        call = self.dump("postgresql:///wf?%70assword=a%2Bb&host=%2Ftmp&sslmode=prefer")
        self.assertEqual(
            call.args[0][-1], "postgresql:///wf?host=%2Ftmp&sslmode=prefer"
        )
        self.assertEqual(call.kwargs["env"]["PGPASSWORD"], "a+b")

    def test_empty_dump(self):
        with self.assertRaisesRegex(SystemExit, "empty"):
            self.dump("postgresql:///wf", b"")

    def test_ambiguous_secrets(self):
        for url in ["postgresql:///wf?sslpassword=value"] + [
            f"postgresql+psycopg://studio:a{delimiter}b@db/studio"
            for delimiter in "#?/@"
        ]:
            with (
                self.subTest(url=url),
                self.assertRaisesRegex(SystemExit, "encode|sslpassword"),
            ):
                self.dump(url)
