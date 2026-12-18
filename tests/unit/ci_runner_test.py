import os
import socket
import subprocess
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from tools.qualification.bare_runtime import _container_user, _mounts

GUARD = Path(__file__).resolve().parents[2] / "tools/ci/ci_runner.sh"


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

    def guard(self, command, *args, error=None, **env):
        result = subprocess.run(
            ["bash", "-c", 'source "$GUARD"\n' + command, "runner-test", *args],
            check=False,
            env=os.environ | {"RUNNER_TEMP": str(self.root), "GUARD": str(GUARD)} | env,
            capture_output=True,
            text=True,
        )
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
        return result.stdout

    def test_cgroup_must_cover_runner_and_daemon(self):
        self.guard('check_slice "$1"', self.group)
        for unit in ("runner.service", "user@1001.service/app.slice/docker.service"):
            self.guard(
                'check_member "$1" 1001', f"0::/user.slice/user-1001.slice/{unit}"
            )
        for value in (
            "0::/system.slice/runner.service",
            "0::/user.slice/user-10012.slice/docker.service",
            "1::/",
        ):
            self.guard('check_member "$1" 1001', value, error="outside")

    def test_unsafe_or_missing_resource_limits(self):
        for key, value in [
            ("cpu.max", "max 100000"),
            ("cpu.max", "400001 100000"),
            ("cpu.max", "123 0"),
            ("cpu.max", "0 100000"),
            ("cpu.max", "18446744073709551617 100000"),
            ("cpu.max", "1 1\n2 2"),
            ("memory.max", str((8 << 30) + 1)),
            ("memory.max", "0"),
            ("memory.max", "max"),
            ("memory.swap.max", "1"),
            ("memory.swap.max", "max"),
        ]:
            with self.subTest(key=key, value=value):
                (self.group / key).write_text(value)
                self.guard('check_slice "$1"', self.group, error="Runner check failed")
                (self.group / key).write_text(self.settings[key])
        (self.group / "cpu.max").unlink()
        self.guard('check_slice "$1"', self.group, error="cpu.max")

    def test_disk_reserve_and_runner_identity(self):
        for name, uid, groups in [
            ("other", 1001, set()),
            ("gpu-1", 0, set()),
            ("gpu-1", 1001, {"docker"}),
            ("gpu-1", 1001, {"sudo"}),
        ]:
            self.guard(
                'check_identity "$@"',
                name,
                str(uid),
                " ".join(groups),
                self.root / "missing",
                error="unprivileged",
            )
        self.guard('check_identity gpu-1 1001 "" "$1"', self.root / "missing")
        self.guard('check_identity gpu-1 1001 "" "$1"', self.root, error="socket")
        check = 'df() { echo "$FREE"; }\ncheck_disk "$RUNNER_TEMP"'
        self.guard(check, FREE=str(30 << 30))
        self.guard(check, FREE=str((30 << 30) - 1), error="30 GiB")
        self.guard(check, FREE="unknown", error="30 GiB")

    @unittest.skipUnless(hasattr(socket, "SO_PEERCRED"), "Linux peer credentials")
    def test_daemon_must_have_same_uid_and_slice(self):
        check = 'peer_credentials() { echo "$PEER"; }\ncheck_peer docker.sock 1001'
        member = "0::/user.slice/user-1001.slice/docker.service"
        self.guard(check, PEER=f"0 {member}", error="another user")
        self.guard(check, PEER="1001 0::/system.slice/docker.service", error="outside")
        self.guard(check, PEER=f"1001 {member}")
        with chdir(self.root), socket.socket(socket.AF_UNIX) as server:
            server.bind("peer.sock")
            server.listen()
            peer = self.guard("peer_credentials peer.sock")
            group = Path("/proc/self/cgroup").read_text().splitlines()[0]
            self.assertEqual(peer, f"{os.geteuid()} {group}\n")

    def test_rootless_docker_required_even_for_sanitized_studio_environment(self):
        fake = self.root / "docker"
        fake.write_text(
            "#!/bin/bash\n"
            'if [[ $# == 0 ]]; then echo "$DOCKER_HOST"; exit; fi\n'
            "[[ $1 == --host && $2 == unix:///run/user/1001/docker.sock && "
            "$3 == info && $4 == --format && $5 == *'eq . \"name=rootless\"'* ]] || exit 2\n"
            'echo "$REPLY_TEST"\n'
        )
        fake.chmod(0o700)
        env = {
            "PATH": f"{self.root}:{os.environ['PATH']}",
            "GITHUB_ENV": str(self.root / "env"),
            "GITHUB_PATH": str(self.root / "path"),
        }
        check = "check_peer() { :; }\nconfigure_docker 1001"
        self.guard(check, REPLY_TEST="seccomp", error="rootless", **env)
        self.assertFalse((self.root / "env").exists())
        self.guard(check, REPLY_TEST="rootless", **env)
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
