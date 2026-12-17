"""Host-side provenance tests for the candidate image build."""

import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tools.packaging.build_image import (
    ROOT,
    build,
    git,
    stage,
    stage_native,
    verify_payload,
)
from tools.packaging.packages import CLI_CUDA, check_cli_payload, prepare_cli


class CliPayload(unittest.TestCase):
    def check(
        self,
        *,
        wheel_extra=None,
        sdist_extra=None,
        wheel_cuda=b"kernel",
        sdist_cuda=b"kernel",
    ):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "cli.whl"
            sdist = Path(tmp) / "cli.tar.gz"
            with ZipFile(wheel, "w") as archive:
                archive.writestr("winding_field/flattening/flatboi.py", b"")
                if wheel_cuda is not None:
                    archive.writestr(CLI_CUDA, wheel_cuda)
                if wheel_extra:
                    archive.writestr(wheel_extra, b"native")
            with tarfile.open(sdist, "w:gz") as tar:
                tar.addfile(tarfile.TarInfo("cli/provenance/flatboi.json"))
                if sdist_cuda is not None:
                    source = tarfile.TarInfo(f"cli/src/{CLI_CUDA}")
                    source.size = len(sdist_cuda)
                    tar.addfile(source, io.BytesIO(sdist_cuda))
                if sdist_extra:
                    tar.addfile(tarfile.TarInfo(f"cli/src/{sdist_extra}"))
            with ZipFile(wheel) as archive, tarfile.open(sdist) as tar:
                check_cli_payload(archive, tar, b"kernel")

    def test_allows_python_and_historical_provenance(self):
        self.check()

    def test_blocks_native_runtime_in_each_distribution(self):
        for kind in ("wheel", "sdist"):
            for path in ("usr/bin/flatboi", "_native/vc3d/AppRun", "VC3D.AppImage"):
                with (
                    self.subTest(kind=kind, path=path),
                    self.assertRaisesRegex(
                        ValueError, f"forbidden CLI {kind} executable"
                    ),
                ):
                    self.check(**{f"{kind}_extra": path})

    def test_requires_original_cuda_source_in_each_distribution(self):
        for kind in ("wheel", "sdist"):
            for data in (None, b"changed"):
                with (
                    self.subTest(kind=kind, data=data),
                    self.assertRaisesRegex(ValueError, f"CUDA SLIM source.*CLI {kind}"),
                ):
                    self.check(**{f"{kind}_cuda": data})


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
        self.sources = json.loads((ROOT / "provenance/active.lock.json").read_text())[
            "sources"
        ]
        for name, distribution in (
            ("core", "winding-field"),
            ("cli", "winding-field-cli"),
        ):
            version = self.sources[name]["version"]
            prefix = distribution.replace("-", "_") + "-" + version
            dest = self.root / name
            dest.mkdir()
            wheel = dest / (prefix + "-py3-none-any.whl")
            with ZipFile(wheel, "w") as output:
                meta = f"Name: {distribution}\nVersion: {version}\n"
                if name == "cli":
                    meta += f"Requires-Dist: winding-field=={self.sources['core']['version']}\n"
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
        with patch("tools.packaging.build_image.verify_payload"):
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

    def test_stale_active_version(self):
        self.sources["cli"]["version"] = "0.0.0"

        def stale_lock(*args):
            if args[0] == "show" and args[1].endswith(":provenance/active.lock.json"):
                return json.dumps({"sources": self.sources}).encode()
            return git(*args)

        with (
            patch("tools.packaging.build_image.git", side_effect=stale_lock),
            self.assertRaisesRegex(ValueError, "cli version differs from active lock"),
        ):
            self.stage()

    def test_cli_keeps_existing_notebook_rule(self):
        # Exercise the archived packaging rule against its exact historical inputs.
        import subprocess

        source = self.root / "archive"
        source.mkdir()
        for filename in ("pyproject.toml", "MANIFEST.in"):
            (source / filename).write_bytes(
                subprocess.check_output(
                    ["git", "show", self.active["cli"] + ":" + filename], cwd=ROOT
                )
            )
            (self.root / filename).write_bytes((source / filename).read_bytes())
        prepare_cli(self.root)
        self.assertEqual(
            (self.root / "MANIFEST.in").read_bytes(),
            (source / "MANIFEST.in").read_bytes(),
        )
        self.assertIn(
            f"winding-field=={self.sources['core']['version']}",
            (self.root / "pyproject.toml").read_text(),
        )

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
        stamp = sdk.stat().st_mtime_ns
        (sdk / "prepared").mkdir()
        (sdk / "prepared/__init__.py").write_text("raise RuntimeError()")
        os.utime(sdk, ns=(stamp, stamp))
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
