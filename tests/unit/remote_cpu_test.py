"""Exercise the remote payload against a disposable local transport double."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile


class SSHRunner(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "temp"
        self.work.mkdir()
        client = self.root / "ssh"
        client.write_text("""#!/bin/bash
set -eu
test "${1}" = -T
test "${2}" = -a
test "${3}" = -x
test "${5}" = ClearAllForwardings=yes
test "${7}" = BatchMode=yes
test "${9}" = StrictHostKeyChecking=yes
test "${10}" = --
test "${11}" = user@lab
if [[ ${12} == "bash -s" ]]; then
    sed "s@/sys/fs/cgroup@$TMPDIR/fixture@g" | bash -s
    exit
fi
exec /bin/sh -c "${12}"
""")
        client.chmod(0o700)
        self.archive = self.root / "fixture with spaces.zip"

    def invoke(self, *args):
        return subprocess.run(
            [
                "bash",
                Path(__file__).resolve().parents[2] / "tools/ci/remote_cpu.sh",
                *args,
            ],
            env=dict(
                os.environ,
                PATH=str(self.root) + os.pathsep + os.environ["PATH"],
                TMPDIR=str(self.work),
            ),
            text=True,
            capture_output=True,
            check=False,
        )

    def test_probe_v2_with_limits_below_root(self):
        root = self.work / "fixture"
        root.mkdir()
        self.assertEqual(self.invoke("user@lab").returncode, 2)
        (root / "cgroup.controllers").write_text("cpu memory pids")
        result = self.invoke("user@lab")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("child cgroup", result.stdout)

    def test_transfer_cleanup_and_exit(self):
        for rc in (0, 7):
            with self.subTest(rc=rc):
                with ZipFile(self.archive, "w") as archive:
                    archive.writestr("CHECK.sh", f"echo reached; exit {rc}\n")
                result = self.invoke("user@lab", "--pilot", self.archive)
                self.assertEqual(result.returncode, rc, result.stderr)
                self.assertIn("reached", result.stdout)
                self.assertEqual(list(self.work.iterdir()), [])

    def test_reject_ambiguous_destinations_before_transfer(self):
        for args in [
            ("-oProxyCommand=x",),
            ("user@lab", "--extra"),
            ("user@lab", "--golden", self.archive, "/opt/py; echo bad", "/srv/cli"),
            ("user@lab", "--golden", self.archive, "/opt/py", "../other"),
        ]:
            with self.subTest(args=args):
                self.assertEqual(self.invoke(*args).returncode, 64)
