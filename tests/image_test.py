"""Host-side provenance tests for the candidate image build."""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tools.build_image import ROOT, build, stage, stage_native, verify_payload


class Image(unittest.TestCase):
    def setUp(self):
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.root = Path(storage.name)
        self.index = {}
        self.pins = []
        self.active = json.loads((ROOT / "provenance/import.json").read_text())[
            "active_trees"
        ]
        for name, distribution in (
            ("core", "winding-field"),
            ("cli", "winding-field-cli"),
        ):
            prefix = distribution.replace("-", "_") + "-2.1.0"
            dest = self.root / name
            dest.mkdir()
            wheel = dest / (prefix + "-py3-none-any.whl")
            with ZipFile(wheel, "w") as output:
                meta = f"Name: {distribution}\nVersion: 2.1.0\n"
                if name == "cli":
                    meta += "Requires-Dist: winding-field==2.1.0\n"
                output.writestr(prefix + ".dist-info/METADATA", meta)
                output.writestr("payload.py", "x = 0")
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            self.pins.append(f"./{name}/{wheel.name} --hash=sha256:{digest}\n")
            self.index[name] = {
                "source_tree": self.active[name],
                "artifacts": {wheel.name: {"sha256": digest}},
            }
        (self.root / "science.txt").write_text("".join(self.pins))
        self.dest = self.root / "context"
        self.dest.mkdir()

    def stage(self):
        (self.root / "packages.json").write_text(json.dumps(self.index))
        with patch("tools.build_image.verify_payload"):
            return stage(self.root, self.dest, "cuda")

    def test_staged_payload(self):
        (self.root / "unexpected.secret").write_bytes(b"do not include")
        manifest = self.stage()
        self.assertFalse((self.dest / "unexpected.secret").exists())
        self.assertFalse((self.dest / "src").exists())
        self.assertEqual(manifest["variant"], "cuda")
        candidate = self.dest / "candidate"
        self.assertEqual(
            json.loads((candidate / "science.json").read_bytes()), manifest
        )
        self.assertEqual((candidate / "science.txt").read_text(), "".join(self.pins))
        self.assertEqual(
            manifest["cli"]["files"]["payload.py"], hashlib.sha256(b"x = 0").hexdigest()
        )
        self.assertEqual(manifest["cli"]["source_tree"], self.active["cli"])

    def test_modified_or_missing_scientific_sources(self):
        with self.assertRaisesRegex(ValueError, "wheel differs from tracked file"):
            verify_payload("core", self.active["core"], {"field_runtime.py": "0" * 64})
        with self.assertRaisesRegex(ValueError, "missing cli source"):
            verify_payload("cli", self.active["cli"], {})

    def test_wrong_tree(self):
        self.index["cli"]["source_tree"] = "1" * 40
        with self.assertRaisesRegex(ValueError, "stale cli"):
            self.stage()

    def test_tampered_wheel(self):
        next((self.root / "core").glob("*.whl")).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "core wheel hash"):
            self.stage()

    def test_tampered_requirements(self):
        (self.root / "science.txt").write_text("-r malicious.txt\n")
        with self.assertRaisesRegex(ValueError, "wheel pins"):
            self.stage()

    def test_prepared_module_cannot_be_shadowed(self):
        from deploy.native.verify_native import verify_modules

        sdk = self.root / "sprezzatura"
        sdk.mkdir()
        target = sdk / "prepared.py"
        target.write_text("raise RuntimeError()")
        members = ["sprezzatura/prepared.py"]
        verify_modules(self.root, members)
        (sdk / "prepared").mkdir()
        (sdk / "prepared/__init__.py").write_text("raise RuntimeError()")
        with self.assertRaisesRegex(ValueError, "shadowed SDK"):
            verify_modules(self.root, members)

    def test_reject_stale_native_profile(self):
        record = {"profile": "sdk-cpu", "status": "PASS", "candidate": "a" * 40}
        (self.root / "summary.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "image revision"):
            stage_native(self.root, {"revision": "b" * 40}, self.dest, self.dest)

    def test_inconsistent_native_profile_version(self):
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        record = {
            "profile": "sdk-cpu",
            "status": "PASS",
            "candidate": revision,
            "version": "stale",
        }
        (self.root / "summary.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "version"):
            stage_native(self.root, {"revision": revision}, self.dest, self.dest)

    def test_native_identity_requires_an_independent_binary_receipt(self):
        image = "sha256:" + "b" * 64
        context = {
            "revision": "a" * 40,
            "sdk": {"sha256": "d" * 64},
            "native_sources": {"engine": "e" * 40},
        }
        receipt = {
            "binary_sha256": "c" * 64,
            "sdk_sha256": "d" * 64,
            "native_sources": context["native_sources"],
            "revision": context["revision"],
            "status": "PASS",
        }
        for key in (*receipt, None):
            observed = receipt.copy()
            if key:
                observed.pop(key)
            with (
                patch.object(subprocess, "run"),
                patch.object(
                    subprocess,
                    "check_output",
                    side_effect=[image, json.dumps(context), json.dumps(observed)],
                ) as command,
            ):
                if key:
                    with self.assertRaisesRegex(ValueError, "native runtime identity"):
                        build(self.dest, "cpu", context)
                else:
                    result = build(self.dest, "cpu", context)
                    self.assertEqual(result["native"], receipt)
                    self.assertIn(image, command.call_args.args[0])
                    self.assertIn("none", command.call_args.args[0])

    def test_image_receipt_checked_by_id(self):
        image = "sha256:" + "b" * 64
        context = {"revision": "a" * 40}
        with (
            patch.object(subprocess, "run") as run,
            patch.object(
                subprocess, "check_output", side_effect=[image, b"{}"]
            ) as command,
            self.assertRaisesRegex(ValueError, "receipts differ"),
        ):
            build(self.dest, "cuda", context)
        self.assertIn("--load", run.call_args.args[0])
        self.assertNotIn("--push", run.call_args.args[0])
        self.assertIn(image, command.call_args.args[0])
