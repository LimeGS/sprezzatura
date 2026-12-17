import os
import socket
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.ci import ci_runner
from tools.qualification.bare_runtime import _container_user, _mounts


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.group = self.root / "user.slice/user-1001.slice"
        self.group.mkdir(parents=True)
        self.settings = {
            "cpu.max": "400000 100000",
            "memory.max": str(8 << 30),
            "memory.swap.max": "0",
        }
        for key, value in self.settings.items():
            (self.group / key).write_text(value)

    def test_cgroup_must_cover_runner_and_daemon(self):
        self.assertEqual(ci_runner.check_slice(1001, self.root), self.group)
        for unit in ("runner.service", "user@1001.service/app.slice/docker.service"):
            ci_runner.check_member(f"0::/user.slice/user-1001.slice/{unit}\n", 1001)
        for value in (
            "0::/system.slice/runner.service",
            "0::/user.slice/user-10012.slice/docker.service",
            "1::/",
        ):
            with self.assertRaises(ValueError):
                ci_runner.check_member(value, 1001)

    def test_unsafe_or_missing_resource_limits(self):
        for key, value in [
            ("cpu.max", "max 100000"),
            ("cpu.max", "400001 100000"),
            ("cpu.max", "123 0"),
            ("memory.max", str((8 << 30) + 1)),
            ("memory.max", "max"),
            ("memory.swap.max", "1"),
            ("memory.swap.max", "max"),
        ]:
            with self.subTest(key=key, value=value):
                (self.group / key).write_text(value)
                with self.assertRaises(ValueError):
                    ci_runner.check_slice(1001, self.root)
                (self.group / key).write_text(self.settings[key])
        (self.group / "cpu.max").unlink()
        with self.assertRaises(FileNotFoundError):
            ci_runner.check_slice(1001, self.root)

    def test_disk_reserve_and_runner_identity(self):
        for name, uid, groups in [
            ("other", 1001, set()),
            ("gpu-1", 0, set()),
            ("gpu-1", 1001, {"docker"}),
            ("gpu-1", 1001, {"sudo"}),
        ]:
            with self.assertRaises(ValueError):
                ci_runner.check_identity(name, uid, groups)
        with patch("os.access", return_value=False):
            ci_runner.check_identity("gpu-1", 1001, set())
        with patch("os.access", return_value=True), self.assertRaises(ValueError):
            ci_runner.check_identity("gpu-1", 1001, set())
        with patch(
            "shutil.disk_usage", return_value=SimpleNamespace(free=30 << 30)
        ) as usage:
            ci_runner.check_disk(self.root)
            usage.return_value.free -= 1
            with self.assertRaisesRegex(ValueError, "30 GiB"):
                ci_runner.check_disk(self.root)

    @unittest.skipUnless(hasattr(socket, "SO_PEERCRED"), "Linux peer credentials")
    def test_daemon_must_have_same_uid_and_slice(self):
        with (
            patch("socket.socket") as client,
            patch.object(Path, "read_text") as membership,
        ):
            connection = client.return_value.__enter__.return_value
            connection.getsockopt.return_value = struct.pack("iII", 1234, 0, 0)
            with self.assertRaisesRegex(ValueError, "another user"):
                ci_runner.check_peer("docker.sock", 1001)
            connection.getsockopt.return_value = struct.pack("iII", 1234, 1001, 1001)
            membership.return_value = "0::/system.slice/docker.service"
            with self.assertRaisesRegex(ValueError, "outside"):
                ci_runner.check_peer("docker.sock", 1001)
            membership.return_value = "0::/user.slice/user-1001.slice/docker.service"
            ci_runner.check_peer("docker.sock", 1001)

    def test_rootless_docker_required_even_for_sanitized_studio_environment(self):
        fake = self.root / "fake-docker"
        fake.write_text('#!/bin/sh\necho "$DOCKER_HOST"\n')
        fake.chmod(0o700)
        env = {
            "RUNNER_TEMP": str(self.root),
            "GITHUB_ENV": str(self.root / "env"),
            "GITHUB_PATH": str(self.root / "path"),
        }
        with (
            patch.dict(os.environ, env),
            patch.object(ci_runner, "check_peer"),
            patch("shutil.which", return_value=str(fake)),
            patch("subprocess.check_output", return_value='["name=seccomp"]') as info,
        ):
            with self.assertRaisesRegex(ValueError, "rootless"):
                ci_runner.configure_docker(1001)
            self.assertFalse((self.root / "env").exists())
            info.return_value = '["name=rootless", "name=cgroupns"]'
            ci_runner.configure_docker(1001)
        host = "unix:///run/user/1001/docker.sock"
        self.assertEqual((self.root / "env").read_text(), f"DOCKER_HOST={host}\n")
        path = (self.root / "path").read_text().strip()
        self.assertEqual(
            subprocess.check_output(["docker"], env={"PATH": path}, text=True).strip(),
            host,
        )

    def test_rootless_volume_copies_only_after_success_and_always_cleans_up(self):
        for success in (True, False):
            output = Path("/work/output")
            with (
                patch("subprocess.check_output", return_value="holder\n"),
                patch("subprocess.run") as run,
            ):
                try:
                    with _mounts("fixture", "0:0", Path("/problem"), output) as options:
                        self.assertEqual(options, ["--volumes-from=holder:rw"])
                        if not success:
                            raise RuntimeError("solver failed")
                except RuntimeError:
                    self.assertFalse(success)
                commands = [call.args[0] for call in run.call_args_list]
                self.assertEqual(
                    commands.pop(), ["docker", "rm", "--volumes", "holder"]
                )
                self.assertEqual(
                    commands,
                    [["docker", "cp", "holder:/output/.", output]] if success else [],
                )

    def test_host_uid_preserves_read_only_fixture_mount(self):
        with _mounts(
            "fixture", "123:123", Path("/problem"), Path("/output")
        ) as options:
            self.assertEqual(
                options,
                [
                    "--mount=type=bind,src=/problem,dst=/problem.rows,readonly",
                    "--mount=type=bind,src=/output,dst=/output",
                ],
            )

    def test_runtime_mounts_as_unprivileged_runner(self):
        with patch("subprocess.check_output", return_value='["name=rootless"]') as info:
            self.assertEqual(_container_user(), "0:0")
            info.return_value = '["name=seccomp"]'
            self.assertEqual(_container_user(), f"{os.getuid()}:{os.getgid()}")
