import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from python.sprezzatura.tests.installed_identity import installed_bytes, probe


class InstalledBytes(unittest.TestCase):
    def test_reject_second_distribution(self):
        from unittest.mock import patch

        with (
            patch("sys.prefix", str(Path.cwd() / "env")),
            patch("importlib.metadata.distributions", return_value=[Mock(), Mock()]),
            self.assertRaisesRegex(ValueError, "too many values"),
        ):
            probe({}, {}, "1")

    def test_installed_size_accounts_for_scripts_but_excludes_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp).resolve() / "env"
            site = prefix / "lib"
            site.mkdir(parents=True)
            (prefix / "bin").mkdir()
            (prefix / "bin/python").write_bytes(b"interpreter")
            (prefix / "bin/tool").write_bytes(b"run")
            (site / "module.py").write_bytes(b"pass")
            dist = Mock(files=["module.py", "../bin/tool"], locate_file=site.joinpath)
            self.assertEqual(installed_bytes(dist, prefix), 7)

    def test_reject_empty_duplicate_or_external_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp).resolve() / "env"
            prefix.mkdir()
            (prefix / "module.py").touch()
            (prefix.parent / "external").touch()
            (prefix / "link").symlink_to("module.py")
            for files in (
                None,
                [],
                ["module.py", "./module.py"],
                ["../external"],
                ["link"],
            ):
                with self.subTest(files=files), self.assertRaises(ValueError):
                    installed_bytes(
                        Mock(files=files, locate_file=prefix.joinpath), prefix
                    )
