"""Host-side provenance tests for the candidate image build."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tools.packaging.build_image import (
    ROOT,
    build,
    git,
    stage,
    verify_payload,
)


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
        self.active["sdk"] = (
            git("rev-parse", "HEAD:python/sprezzatura").decode().strip()
        )
        self.sources["sdk"] = {"version": "0.0.1.dev0"}
        for name, distribution in (("core", "winding-field"), ("sdk", "sprezzatura")):
            version = self.sources[name]["version"]
            prefix = distribution.replace("-", "_") + "-" + version
            dest = self.root / name
            dest.mkdir()
            wheel = dest / (prefix + "-py3-none-any.whl")
            with ZipFile(wheel, "w") as output:
                meta = f"Name: {distribution}\nVersion: {version}\n"
                output.writestr(prefix + ".dist-info/METADATA", meta)
                output.writestr("payload.py", "x = 0")
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            self.pins.append(f"./{name}/{wheel.name} --hash=sha256:{digest}\n")
            self.index[name] = {
                "source_tree": self.active[name],
                "artifacts": {wheel.name: {"sha256": digest}},
            }
        (self.root / "reference.txt").write_text("".join(self.pins))
        (self.root / "science.txt").write_text(self.pins[1])
        self.dest = self.root / "context"
        self.dest.mkdir()

    def stage(self):
        (self.root / "packages.json").write_text(json.dumps(self.index))
        with patch("tools.packaging.build_image.verify_payload"):
            return stage(self.root, self.dest, "cpu")

    def test_staged_payload(self):
        (self.root / "unexpected.secret").write_bytes(b"do not include")
        manifest = self.stage()
        self.assertFalse((self.dest / "unexpected.secret").exists())
        self.assertFalse((self.dest / "src/.git").exists())
        self.assertEqual(manifest["variant"], "cpu")
        self.assertTrue((self.dest / "src/apps/native/worker.cpp").is_file())
        self.assertFalse((self.dest / "src/components").exists())
        candidate = self.dest / "candidate"
        self.assertEqual(
            json.loads((candidate / "science.json").read_bytes()), manifest
        )
        self.assertEqual((candidate / "science.txt").read_text(), self.pins[1])
        self.assertFalse((candidate / "core").exists())
        self.assertNotIn("core", manifest)
        self.assertEqual(
            manifest["sdk"]["files"]["payload.py"],
            hashlib.sha256(b"x = 0").hexdigest(),
        )
        self.assertEqual(manifest["sdk"]["source_tree"], self.active["sdk"])
        for source in (
            "deploy/native/verify_native.sh",
            "python/sprezzatura/verify_runtime.py",
        ):
            name = Path(source).name
            data = (candidate / name).read_bytes()
            self.assertEqual(data, git("show", f"HEAD:{source}"))
            self.assertEqual(
                manifest["verifiers"][name], hashlib.sha256(data).hexdigest()
            )
            self.assertFalse((self.dest / "src" / name).exists())

    def test_worker_needs_no_reference_or_history(self):
        del self.index["core"]
        (self.root / "reference.txt").unlink()
        next((self.root / "core").glob("*.whl")).unlink()
        (self.root / "core").rmdir()
        with patch(
            "tools.packaging.build_image.runpy.run_path", side_effect=AssertionError
        ):
            manifest = self.stage()
        self.assertNotIn("core", manifest)
        self.assertTrue((self.dest / "candidate/sdk").is_dir())

    def test_stale_active_version(self):
        self.sources["core"]["version"] = "0.0.0"

        def stale_lock(*args):
            if args[0] == "show" and args[1].endswith(":provenance/active.lock.json"):
                return json.dumps({"sources": self.sources}).encode()
            return git(*args)

        with (
            patch("tools.packaging.build_image.git", side_effect=stale_lock),
            self.assertRaisesRegex(ValueError, "core version differs from active lock"),
        ):
            self.stage()

    def test_no_retired_artifacts(self):
        self.index["cli"] = {}
        with self.assertRaisesRegex(ValueError, "retired CLI"):
            self.stage()

    def test_no_cuda_label_on_cpu_worker(self):
        with self.assertRaisesRegex(ValueError, "CPU only"):
            stage(self.root, self.dest, "cuda")

    def test_modified_or_missing_scientific_sources(self):
        with self.assertRaisesRegex(ValueError, "wheel differs from tracked file"):
            verify_payload("core", self.active["core"], {"field_runtime.py": "0" * 64})
        with self.assertRaisesRegex(ValueError, "missing core source"):
            verify_payload("core", self.active["core"], {})

    def test_wrong_tree(self):
        self.index["core"]["source_tree"] = "1" * 40
        with self.assertRaisesRegex(ValueError, "stale core"):
            self.stage()

    def test_tampered_wheel(self):
        next((self.root / "core").glob("*.whl")).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "core wheel hash"):
            self.stage()

    def test_tampered_requirements(self):
        (self.root / "science.txt").write_text("-r malicious.txt\n")
        with self.assertRaisesRegex(ValueError, "wheel pins"):
            self.stage()

    def test_reference_cannot_enter_runtime(self):
        (self.root / "science.txt").write_text("".join(self.pins))
        with self.assertRaisesRegex(ValueError, "science wheel pins"):
            self.stage()

    def test_missing_reference_pin(self):
        (self.root / "reference.txt").write_text(self.pins[1])
        with self.assertRaisesRegex(ValueError, "reference wheel pins"):
            self.stage()

    def test_missing_sdk_record_and_pin(self):
        del self.index["sdk"]
        (self.root / "science.txt").write_text(self.pins[0])
        with self.assertRaisesRegex(ValueError, "incomplete science package index"):
            self.stage()

    def test_stale_sdk(self):
        self.index["sdk"]["source_tree"] = "1" * 40
        with self.assertRaisesRegex(ValueError, "stale sdk"):
            self.stage()

    def test_tampered_sdk_wheel(self):
        next((self.root / "sdk").glob("*.whl")).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "sdk wheel hash"):
            self.stage()

    def test_modified_verifier_stops_before_docker(self):
        context = self.stage()
        (self.dest / "candidate/verify_native.sh").write_text("exit 0")
        with patch.object(subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "staged native verifier"):
                build(self.dest, "cpu", context)
            run.assert_not_called()

    def test_prepared_module_cannot_be_shadowed(self):
        from python.sprezzatura.verify_runtime import verify_modules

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

    def test_native_identity_requires_an_independent_binary_receipt(self):
        image = "sha256:" + "b" * 64
        context = self.stage()
        for expected in ("a" * 64, "c" * 64, "", "malformed"):
            with (
                patch.object(subprocess, "run") as run,
                patch.object(
                    subprocess,
                    "check_output",
                    side_effect=[
                        image,
                        expected,
                        "c" * 64 + "  /usr/local/bin/sprezzatura",
                    ],
                ) as command,
            ):
                if expected != "c" * 64:
                    with self.assertRaisesRegex(ValueError, "native runtime identity"):
                        build(self.dest, "cpu", context)
                else:
                    result = build(self.dest, "cpu", context)
                    self.assertEqual(result["binary_sha256"], expected)
                self.assertIn(image, command.call_args.args[0])
                self.assertIn("none", command.call_args.args[0])
                self.assertIn("--read-only", command.call_args.args[0])
                self.assertIn("/bin/sh", command.call_args.args[0])
                self.assertIn("worker", command.call_args.args[0])
                self.assertIn("--load", run.call_args_list[0].args[0])
                self.assertNotIn("--push", run.call_args_list[0].args[0])


class Runtime(unittest.TestCase):
    def setUp(self):
        storage = tempfile.TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        self.root = Path(storage.name)
        self.prefix = self.root / "env"
        (self.prefix / "bin").mkdir(parents=True)
        (self.prefix / "lib").mkdir()
        self.env = {
            "PATH": str(self.prefix / "bin") + os.pathsep + os.defpath,
            "WF_SOLVER_LIBRARY": str(self.prefix / "lib/libwf_solver.so"),
            "WF_CUDA_LIBRARY": str(self.prefix / "lib/libwf_cuda.so"),
        }
        self.verifier = self.root / "verify_native.sh"
        self.verifier.write_bytes(
            (ROOT / "deploy/native/verify_native.sh").read_bytes()
        )
        self.adapter = self.root / "verify_runtime.py"
        self.adapter.write_bytes(
            (ROOT / "python/sprezzatura/verify_runtime.py").read_bytes()
        )
        self.binary = self.prefix / "bin/sprezzatura-native"
        self.files = [self.binary] + [
            self.prefix / f"lib/libwf_{name}.so" for name in ("solver", "ct", "cuda")
        ]
        for path in self.files:
            path.write_text(path.name)
            (self.root / f"{path.stem}.sha256").write_text(
                f"{self.sha(path)}  {path}\n"
            )
        self.binary.chmod(0o755)

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def native(self, variant):
        return subprocess.run(
            ["/bin/sh", self.verifier, variant, self.prefix, self.root],
            check=False,
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_native_files_and_variant(self):
        for variant in ("cpu", "cuda"):
            check = self.native(variant)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertEqual(check.stdout.split()[0], self.sha(self.binary))
        self.assertNotEqual(self.native("unknown").returncode, 0)
        for path in self.files:
            with self.subTest(path=path):
                path.write_text("tampered")
                self.assertNotEqual(self.native("cuda").returncode, 0)
                path.write_text(path.name)
                original = path.rename(path.with_suffix(".orig"))
                path.symlink_to(original)
                self.assertNotEqual(self.native("cuda").returncode, 0)
                original.replace(path)
        self.files[-1].unlink()
        self.assertEqual(self.native("cpu").returncode, 0)
        self.assertNotEqual(self.native("cuda").returncode, 0)

    def test_worker_receipt(self):
        worker = self.binary.rename(self.prefix / "bin/sprezzatura")
        receipt = self.root / "engine.sha256"
        receipt.write_text(self.sha(worker) + "\n")
        self.assertEqual(
            self.native("worker").stdout, f"{self.sha(worker)}  {worker}\n"
        )
        receipt.write_text("0" * 64)
        self.assertNotEqual(self.native("worker").returncode, 0)

    def test_failure_precedes_sdk_import(self):
        venv.EnvBuilder(symlinks=True).create(self.prefix)
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        site = self.prefix / "lib" / version / "site-packages"
        info = site / "sprezzatura-1.dist-info"
        info.mkdir()
        (info / "METADATA").write_text("Name: sprezzatura\nVersion: 1\n")
        sdk = site / "sprezzatura"
        sdk.mkdir()
        marker = self.root / "imported"
        init = sdk / "__init__.py"
        init.write_text(f"open({str(marker)!r}, 'w').close()\n")
        module = sdk / "prepared.py"
        module.write_text("")
        context = {
            "revision": "a" * 40,
            "native_sources": {"engine": "b" * 40},
            "variant": "cpu",
            "verifiers": {p.name: self.sha(p) for p in (self.verifier, self.adapter)},
            "sdk": {
                "distribution": "sprezzatura",
                "version": "1",
                "wheel": "sprezzatura-1-py3-none-any.whl",
                "sha256": "c" * 64,
                "files": {f"sprezzatura/{p.name}": self.sha(p) for p in (init, module)},
            },
        }
        (self.root / "science.json").write_text(json.dumps(context))
        (self.root / "science.txt").write_text(
            f"./sdk/{context['sdk']['wheel']} --hash=sha256:{'c' * 64}\n"
        )

        def rejected(reason):
            result = subprocess.run(
                [self.prefix / "bin/python", "-IB", self.adapter, self.root],
                check=False,
                env=self.env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reason, result.stderr)
            self.assertFalse(marker.exists())

        shadow = self.root / "sprezzatura.py"
        shadow.write_bytes(init.read_bytes())
        (site / "shadow.pth").write_text(
            f"import sys; sys.path.insert(0, {str(self.root)!r})\n"
        )
        rejected("shadowed SDK")
        shadow.unlink()
        extra = sdk / "extra.py"
        extra.write_text("")
        rejected("wrong SDK distribution")
        extra.unlink()
        module.write_text("changed")
        rejected("wrong installed SDK payload")
        module.write_text("")
        self.files[2].write_text("changed")
        rejected("libwf_ct")
        self.files[2].write_text(self.files[2].name)
        self.env["PATH"] = os.defpath
        rejected("native executable")
        self.verifier.write_text("exit 0")
        rejected("verifier")
