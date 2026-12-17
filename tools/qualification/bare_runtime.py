"""Exercise a trusted Ubuntu x86-64 CPU build in a disposable scratch image."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

LOADER = Path("/lib64/ld-linux-x86-64.so.2")
LIBRARIES = {
    "libcrypto.so.3",
    "libstdc++.so.6",
    "libgcc_s.so.1",
    "libm.so.6",
    "libc.so.6",
    # OpenSSL 3 builds can use the system compression codecs.
    "libz.so.1",
    "libzstd.so.1",
}


def _libraries(listing: str) -> dict[str, Path]:
    result = {}
    for line in listing.splitlines():
        entry = line.strip().split(" (", 1)[0]
        # Ubuntu 26.04's loader can also print an anonymous mapping.
        # It has only an address and no file to stage.
        if re.fullmatch(r"\(0x[0-9a-fA-F]+\)", entry):
            continue
        name, _, source = entry.partition(" => ")
        if name in ("linux-vdso.so.1", str(LOADER)):
            continue
        if name not in LIBRARIES or not Path(source).is_absolute() or name in result:
            raise ValueError(f"unexpected CPU runtime dependency: {entry}")
        result[name] = Path(source)
    if not {"libcrypto.so.3", "libc.so.6", "libstdc++.so.6"} <= result.keys():
        raise ValueError("incomplete CPU runtime dependency list")
    return result


def _stage(binary: Path, context: Path) -> None:
    # Ask the system loader for transitive dependencies without inheriting
    # Python's search paths or copying a package tree from the host.
    listing = subprocess.check_output(
        [LOADER, "--list", binary.resolve(strict=True)], env={"LC_ALL": "C"}, text=True
    )
    root = context / "root"
    (root / "lib64").mkdir(parents=True)
    libs = root / "lib/x86_64-linux-gnu"
    libs.mkdir(parents=True)
    shutil.copy(LOADER, root / "lib64" / LOADER.name)
    for name, source in _libraries(listing).items():
        shutil.copy(source, libs / name)
    shutil.copy(binary, root / "sprezzatura-native")
    (context / "Dockerfile").write_text(
        'FROM scratch\nCOPY root/ /\nENTRYPOINT ["/sprezzatura-native"]\n'
    )


def _container_user() -> str:
    # In rootless mode, container UID/GID zero map to the unprivileged
    # daemon owner. The numeric host IDs would map to subordinate IDs.
    options = subprocess.check_output(
        ["docker", "info", "--format", "{{json .SecurityOptions}}"], text=True
    )
    if "name=rootless" in json.loads(options):
        return "0:0"
    return f"{os.getuid()}:{os.getgid()}"


@contextmanager
def _mounts(tag: str, user: str, problem: Path, output: Path) -> Iterator[list[str]]:
    if user != "0:0":
        yield [
            f"--mount=type=bind,src={problem},dst=/problem.rows,readonly",
            f"--mount=type=bind,src={output},dst=/output",
        ]
        return
    # The rootless daemon owner can differ from this process. Keep the
    # checkpoint volume private across invocations and copy it out once.
    owner = subprocess.check_output(
        ["docker", "create", "--network=none", "--volume", "/output", tag],
        text=True,
    ).strip()
    try:
        yield [f"--volumes-from={owner}:rw"]
        subprocess.run(
            ["docker", "cp", f"{owner}:/output/.", output],
            check=True,
            stdout=sys.stderr,
        )
    finally:
        subprocess.run(
            ["docker", "rm", "--volumes", owner], check=True, stdout=sys.stderr
        )


@contextmanager
def bare_runtime(binary: Path, root: Path) -> Iterator[list[str]]:
    """Yield a docker run prefix for the fixture and a fresh output directory."""
    problem, output = root.absolute() / "problem.rows", root.absolute() / "output"
    if (
        not problem.is_file()
        or problem.is_symlink()
        or output.is_symlink()
        or any(output.iterdir())
    ):
        raise ValueError("expected problem.rows and a fresh output directory")
    tag = f"sprezzatura-native:pilot-{uuid4().hex}"
    with tempfile.TemporaryDirectory() as staging:
        context = Path(staging)
        _stage(binary, context)
        user = _container_user()
        if user == "0:0":
            # Only the tracked synthetic test problem may enter the scratch image.
            fixture = (
                Path(__file__).resolve().parents[2]
                / "tests/fixtures/oracle/coupled.rows"
            )
            if problem.read_bytes() != fixture.read_bytes():
                raise ValueError("expected the coupled CPU parity fixture")
            shutil.copyfile(fixture, context / "root/problem.rows")
        subprocess.run(
            ["docker", "build", "--network=none", "--tag", tag, "."],
            cwd=context,
            check=True,
            stdout=sys.stderr,
        )
        try:
            with _mounts(tag, user, problem, output) as mounts:
                yield [
                    "docker",
                    "run",
                    "--rm",
                    "--pull=never",
                    "--network=none",
                    "--read-only",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    f"--user={user}",
                    "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
                    *mounts,
                    tag,
                ]
        finally:
            subprocess.run(
                ["docker", "image", "rm", tag], check=True, stdout=sys.stderr
            )
