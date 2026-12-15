"""The private tar must contain only the tested CPU pilot for one revision."""

import hashlib
import io
import json
import tarfile
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tools.packaging.build_image import git
from tools.packaging.package_cpu import assemble, generation


def digest(data):
    return hashlib.sha256(data).hexdigest()


class CpuPackage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.build = root / "build"
        self.profile = root / "profile"
        self.output = root / "output"
        self.build.mkdir()
        for name in ("sprezzatura-native", "libwf_ct.so", "libwf_solver.so", "extra"):
            (self.build / name).write_bytes(name.encode())

        tree = git("rev-parse", "HEAD:python/sprezzatura").decode().strip()
        version = tomllib.loads(git("show", tree + ":pyproject.toml").decode())[
            "project"
        ]["version"]
        prefix = f"sprezzatura-{version}"
        self.wheel = self.profile / "dist" / (prefix + "-py3-none-any.whl")
        self.wheel.parent.mkdir(parents=True)
        source = io.BytesIO(git("archive", tree, "src"))
        with tarfile.open(fileobj=source) as archive, ZipFile(self.wheel, "w") as wheel:
            for member in archive:
                if member.isfile():
                    wheel.writestr(
                        member.name.removeprefix("src/"),
                        archive.extractfile(member).read(),
                    )
            wheel.writestr(
                prefix + ".dist-info/METADATA",
                f"Name: sprezzatura\nVersion: {version}\n",
            )

        self.head = git("rev-parse", "HEAD").decode().strip()
        self.receipt = {
            "candidate": self.head,
            "status": "PASS",
            "profile": "sdk-cpu",
            "version": version,
            "source_tree": tree,
            "native_sha256": digest(b"sprezzatura-native"),
            "solver_library_sha256": digest(b"libwf_solver.so"),
            "artifacts": {self.wheel.name: {"sha256": digest(self.wheel.read_bytes())}},
            "bare_runtime": {
                "case": "coupled",
                "paused_at": 2,
                "iterations": 66,
                "target": 128,
                "blocks": 3,
                "problem_sha256": digest(b"problem"),
                "generation_sha256": digest(b"checkpoint"),
                "input_sha256": digest(
                    git("show", "HEAD:tests/fixtures/oracle/coupled.rows")
                ),
                "binary_sha256": digest(b"sprezzatura-native"),
                "oracle": {"status": "PASS"},
            },
        }

    def package(self, **changes):
        (self.profile / "summary.json").write_text(json.dumps(self.receipt | changes))
        return assemble(self.build, self.profile, digest(b"libwf_ct.so"), self.output)

    def test_verify_unpacked_members_and_permissions(self):
        path = self.package()
        self.assertIn(self.head, path.name)
        with tarfile.open(path) as archive:
            archive.extractall(self.output, filter="data")
        self.assertTrue((self.output / "sprezzatura-native").stat().st_mode & 0o100)
        names = {
            "sprezzatura-native",
            "libwf_ct.so",
            "libwf_solver.so",
            "summary.json",
            "coupled.rows",
            self.wheel.name,
        }
        self.assertEqual(
            {p.name for p in self.output.iterdir()}, names | {path.name, "SHA256SUMS"}
        )
        self.assertCountEqual(
            (self.output / "SHA256SUMS").read_text().splitlines(),
            [f"{digest((self.output / name).read_bytes())}  {name}" for name in names],
        )
        with self.assertRaises(FileExistsError):
            self.package()

    def test_require_current_profile_and_oracle(self):
        bare = self.receipt["bare_runtime"]
        for change in (
            {"candidate": "stale"},
            {"status": "FAIL"},
            {"bare_runtime": None},
            {"bare_runtime": bare | {"oracle": {"status": "FAIL"}}},
            {"bare_runtime": bare | {"binary_sha256": "other"}},
            {"bare_runtime": bare | {"input_sha256": "other"}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.package(**change)
        self.assertFalse(self.output.exists())

    def test_reject_incomplete_restart_identity(self):
        bare = self.receipt["bare_runtime"]
        for change in (
            {"case": "other"},
            {"generation_sha256": None},
            {"problem_sha256": "bad"},
            {"blocks": 1},
            {"paused_at": 0},
            {"target": 2},
            {"iterations": 2},
            {"iterations": 129},
            {"iterations": 66.0},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.package(bare_runtime=bare | change)
        self.assertFalse(self.output.exists())

    def test_reject_damaged_generation_even_if_current_is_unchanged(self):
        target = self.build / digest(b"generation")
        target.write_bytes(b"generation")
        pointer = self.build / "CURRENT"
        pointer.write_text(target.name)
        self.assertEqual(generation(self.build), target.name)
        target.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            generation(self.build)
        pointer.write_text(target.name + "\n")
        with self.assertRaisesRegex(ValueError, "pointer"):
            generation(self.build)

    def test_dirty_native_build_input_blocks_packaging(self):
        with (
            patch(
                "tools.packaging.package_cpu.git",
                return_value=b" M apps/native/main.cpp\n",
            ),
            self.assertRaisesRegex(ValueError, "build inputs must be clean"),
        ):
            self.package()
        self.assertFalse(self.output.exists())

    def test_reject_tampering_before_writing(self):
        for path in [
            self.wheel,
            *self.build.glob("lib*.so"),
            self.build / "sprezzatura-native",
        ]:
            original = path.read_bytes()
            path.write_bytes(b"changed")
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.package()
            path.write_bytes(original)
        self.assertFalse(self.output.exists())
