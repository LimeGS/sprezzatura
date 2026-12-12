import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from tools import test_profiles as profiles


class Profiles(unittest.TestCase):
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
