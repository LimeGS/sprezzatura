"""Check the limits shared by gpu-1 jobs and the rootless Docker service."""

import argparse
import grp
import json
import os
import shlex
import shutil
import socket
import struct
import subprocess
import sys
from pathlib import Path


def check_identity(name: str, uid: int, groups: set[str]) -> None:
    if name != "gpu-1" or uid == 0 or groups.intersection({"docker", "sudo"}):
        raise ValueError("expected gpu-1 and a dedicated unprivileged account")
    if os.access("/var/run/docker.sock", os.W_OK):
        raise ValueError("runner can access the system Docker socket")


def check_disk(path: Path) -> None:
    if shutil.disk_usage(path).free < 30 << 30:
        raise ValueError(f"need at least 30 GiB free on {path}")


def check_member(membership: str, uid: int) -> None:
    if not membership.startswith(f"0::/user.slice/user-{uid}.slice/"):
        raise ValueError(f"process outside user-{uid}.slice on cgroup v2")


def check_slice(uid: int, root: Path) -> Path:
    group = root / "user.slice" / f"user-{uid}.slice"
    quota, period = (group / "cpu.max").read_text().split()
    if not (int(period) > 0 and 0 < int(quota) <= 4 * int(period)):
        raise ValueError("set CPUQuota=400% on the user slice")
    if not 0 < int((group / "memory.max").read_text()) <= 8 << 30:
        raise ValueError("set MemoryMax=8G on the user slice")
    if int((group / "memory.swap.max").read_text()) != 0:
        raise ValueError("set MemorySwapMax=0 on the user slice")
    return group


def check_peer(path: str, uid: int) -> None:
    # A socket path alone cannot establish the daemon's identity or limits.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(5)
        client.connect(path)
        credentials = client.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII")
        )
        pid, owner, _ = struct.unpack("iII", credentials)
        if owner != uid:
            raise ValueError("Docker socket belongs to another user")
        check_member(Path(f"/proc/{pid}/cgroup").read_text(), uid)


def configure_docker(uid: int) -> None:
    path = f"/run/user/{uid}/docker.sock"
    check_peer(path, uid)
    host = f"unix://{path}"
    docker = shutil.which("docker")
    if not docker or not Path(docker).is_absolute():
        raise ValueError("install the Docker CLI and Compose plugin")
    info = subprocess.check_output(
        [docker, "--host", host, "info", "--format", "{{json .SecurityOptions}}"],
        text=True,
        timeout=30,
    )
    if "name=rootless" not in json.loads(info):
        raise ValueError("expected rootless Docker")

    # Studio deliberately keeps only PATH and a disposable HOME for Docker.
    # Keep its isolation and select the same socket in that environment.
    directory = Path(os.environ["RUNNER_TEMP"]) / "ci-bin"
    directory.mkdir(mode=0o700)
    wrapper = directory / "docker"
    wrapper.write_text(
        "#!/bin/sh\nunset DOCKER_CONTEXT DOCKER_TLS_VERIFY DOCKER_CERT_PATH\n"
        f'export DOCKER_HOST={host}\nexec {shlex.quote(docker)} "$@"\n'
    )
    wrapper.chmod(0o700)
    with Path(os.environ["GITHUB_PATH"]).open("a") as output:
        print(directory, file=output)
    with Path(os.environ["GITHUB_ENV"]).open("a") as output:
        print(f"DOCKER_HOST={host}", file=output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", action="store_true")
    args = parser.parse_args()
    uid = os.geteuid()
    groups = {grp.getgrgid(gid).gr_name for gid in {*os.getgroups(), os.getegid()}}
    check_identity(os.environ["RUNNER_NAME"], uid, groups)
    check_member(Path("/proc/self/cgroup").read_text(), uid)
    group = check_slice(uid, Path("/sys/fs/cgroup"))
    for variable in ("GITHUB_WORKSPACE", "RUNNER_TEMP"):
        check_disk(Path(os.environ[variable]))
    if args.docker:
        configure_docker(uid)
    print(f"Verified {group}, CPU and memory limits, and disk space")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        sys.exit(f"Runner check failed ({error}). See docs/migration/ci-runner.md")
