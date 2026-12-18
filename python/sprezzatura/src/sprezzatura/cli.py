"""Launch the native SDK console and bind interpreter-local SDK operations."""

import json
import os
import shutil
import socket
import subprocess
import sys

from . import EngineError


def _call(request: dict) -> dict:
    from .diagnostics import inventory
    from .migration import archive, rollback

    try:
        if request["method"] == "inventory":
            return inventory(request["profiles"])
        operation = {"archive": archive, "rollback": rollback}[request["method"]]
        return operation(request["source"], request["destination"], **request["pins"])
    except (ValueError, EngineError, OSError) as exc:
        return {"error": str(exc)}


def main() -> int:
    args = sys.argv[1:]
    binary = shutil.which("sprezzatura-native")
    # An unpacked pilot may expose the matching binary only by explicit path.
    requested = "sprezzatura-native"
    if not binary:
        options = iter(args)
        for arg in options:
            key, inline, value = arg.partition("=")
            if not key.startswith("--") or key == "--":
                break
            if key in {"--amg", "--spill-rows"}:
                continue
            if not inline:
                value = next(options, "")
            if key == "--executable":
                requested = value
        binary = shutil.which(requested)
    if not binary:
        error = f"install sprezzatura-native or provide its path: {requested}"
        if "doctor" in args:
            print(json.dumps({"error": error}))
        else:
            print(error, file=sys.stderr)
        return 1

    host, child = socket.socketpair()
    with (
        host,
        child,
        subprocess.Popen(
            [binary, "sdk", *args],
            env=dict(os.environ, SPREZZATURA_CONSOLE_FD=str(child.fileno())),
            pass_fds=(child.fileno(),),
        ) as process,
    ):
        child.close()
        try:
            with host.makefile("rb") as stream:
                if line := stream.readline():
                    response = _call(json.loads(line))
                    host.sendall(json.dumps(response, allow_nan=False).encode() + b"\n")
        finally:
            host.close()
        return process.wait()
