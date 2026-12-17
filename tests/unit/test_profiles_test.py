import io
import os
import shutil
import tarfile
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.qualification import test_profiles as profiles
from tools.qualification.bare_runtime import _libraries


class Profiles(unittest.TestCase):
    def test_parity_can_find_docker_without_inheriting_host_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("docker", "unrelated"):
                path = root / name
                path.touch(mode=0o700)
            with patch.dict(os.environ, PATH=directory):
                isolated = profiles._runtime_path(root, str(root / "empty"))
            self.assertEqual(
                Path(shutil.which("docker", path=isolated)).resolve(), root / "docker"
            )
            self.assertIsNone(shutil.which("unrelated", path=isolated))

    def test_array_adapters_keep_core_bounds_and_empty_solver(self):
        def project(folder):
            path = profiles.ROOT / folder / "pyproject.toml"
            return tomllib.loads(path.read_text(encoding="utf-8"))["project"]

        sdk = project(profiles.SOURCE)
        core = project("components/core")["dependencies"]
        (numpy,) = [item for item in core if item.startswith("numpy>=")]
        (scipy,) = [item for item in core if item.startswith("scipy>=")]
        self.assertEqual(sdk["dependencies"], [])
        extras = sdk["optional-dependencies"]
        self.assertEqual(extras["solver"], [])
        self.assertEqual(extras["arrays"], [numpy])
        self.assertCountEqual(extras["sparse"], [numpy, scipy])

    def test_cpu_loader_anonymous_mapping_and_named_dependencies(self):
        paths = {
            name: Path("/lib/x86_64-linux-gnu") / name
            for name in ("libc.so.6", "libcrypto.so.3", "libstdc++.so.6")
        }
        listing = "".join(
            f"\t{name} => {path} (0x2350)\n" for name, path in paths.items()
        )
        for mapping in ("(0x00007306086df000)", "linux-vdso.so.1 (0x2350)"):
            self.assertEqual(_libraries(f"\t{mapping}\n{listing}"), paths)
        for entry in (
            "libcuda.so.1 => /lib/libcuda.so.1",
            "libm.so.6 => not found",
            "(unknown)",
        ):
            with (
                self.subTest(entry=entry),
                self.assertRaisesRegex(ValueError, "unexpected"),
            ):
                _libraries(listing + entry)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            _libraries("(0x2350)")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.first = self.root / "first"
        self.second = self.root / "second"
        for index, path in enumerate([self.first, self.second]):
            path.mkdir()
            (path / "sdk.whl").write_bytes(b"identical")
            self.sdist(path, b"same", index)

    @staticmethod
    def sdist(path, data, timestamp=0):
        with tarfile.open(path / "sdk.tar.gz", "w:gz") as stream:
            info = tarfile.TarInfo("sdk/source.py")
            info.size = len(data)
            info.mtime = timestamp
            stream.addfile(info, io.BytesIO(data))

    def test_compare_ignores_archive_time_only(self):
        artifacts = profiles.compare(self.first, self.second)
        self.assertEqual(artifacts["sdk.whl"]["bytes"], 9)
        self.assertNotEqual(
            profiles.sha(self.first / "sdk.tar.gz"),
            profiles.sha(self.second / "sdk.tar.gz"),
        )
        self.sdist(self.second, b"changed")
        with self.assertRaisesRegex(ValueError, "sdk.tar.gz"):
            profiles.compare(self.first, self.second)

    def test_reject_wheel_drift(self):
        (self.second / "sdk.whl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "sdk.whl"):
            profiles.compare(self.first, self.second)

    def test_existing_directory_is_never_reused(self):
        with self.assertRaises(FileExistsError):
            profiles.profile(self.first)
        self.assertEqual((self.first / "sdk.whl").read_bytes(), b"identical")

    def test_reject_unexpected_packages_or_version(self):
        probe = {"packages": ["pip", "sprezzatura"], "version": "1", "requires": []}
        profiles.check_installed(probe, "1", ["pip"])
        for overrides in [
            {"packages": ["pip", "sprezzatura", "torch"]},
            {"version": "2"},
        ]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                profiles.check_installed(probe | overrides, "1", ["pip"])
