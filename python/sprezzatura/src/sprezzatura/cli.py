"""Launch the native console and bind interpreter-local SDK operations."""

import argparse
import json
import shutil
import subprocess
import sys

from . import EngineError


def _frontend(requested: str) -> str:
    # The pilot may supply only --executable. Older prepared solvers can run
    # under a matching console on PATH, but cannot themselves act as one.
    binary = shutil.which("sprezzatura-native") or shutil.which(requested)
    if not binary:
        raise EngineError(
            f"install sprezzatura-native or provide its path: {requested}"
        )
    version = subprocess.run(
        [binary, "sdk", "--version"], capture_output=True, check=False
    )
    if version.returncode or version.stdout != b"sprezzatura-sdk-console-v1\n":
        raise EngineError(
            f"install a compatible sprezzatura-native SDK console: {binary}"
        )
    return binary


def _checkpoint(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    from .migration import archive, rollback

    command = args.tail[0]
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--checkpoint-sha256", required=True)
    if command == "archive":
        parser.add_argument("--run-sha256", required=True)
    else:
        pins = parser.add_mutually_exclusive_group(required=True)
        pins.add_argument("--run-sha256", help="independent digest of RUN.json")
        pins.add_argument(
            "--trust-legacy-report",
            action="store_true",
            help="only for an independently authenticated old report",
        )
    parser.add_argument("--order", help="original custom traversal NPY")
    paths = vars(parser.parse_args(args.tail[1:]))
    if args.amg > 1 or (args.amg and args.workers is not None):
        parser.error("specify --amg once, without --workers")
    if len(args.coarse_factor) > 1:
        parser.error("duplicate --coarse-factor")
    if args.amg:
        raise ValueError("checkpoint migration uses the recipe preconditioner")
    if (
        args.executable != "sprezzatura-native"
        or args.block_size is not None
        or args.workers not in (None, 1)
        or args.coarse_factor
        or args.spill_rows
    ):
        raise ValueError(f"{command} takes no solver controls")
    operation = archive if command == "archive" else rollback
    return operation(paths.pop("source"), paths.pop("destination"), **paths)


def _inventory(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int | None:
    from .diagnostics import PROFILE_NAMES, inventory

    parser.add_argument("--profile", action="append", choices=PROFILE_NAMES)
    parser.add_argument("--library")
    doctor = parser.parse_args(args.tail[1:])
    if not doctor.profile or set(doctor.profile) == {"solver"}:
        return None
    if (
        args.block_size is not None
        or args.workers is not None
        or args.coarse_factor
        or args.amg
        or args.spill_rows
    ):
        raise ValueError("doctor uses a fixed CPU probe without solver overrides")
    profiles = inventory(doctor.profile)
    if doctor.library is not None or {"solver", "prepared", "all"}.intersection(
        doctor.profile
    ):
        try:
            binary = _frontend(args.executable)
            command = [binary, "sdk", "--executable", args.executable, "doctor"]
            if doctor.library is not None:
                command.extend(["--library", doctor.library])
            probe = subprocess.run(command, capture_output=True, check=False)
            result = json.loads(probe.stdout)
            if not isinstance(result, dict):
                raise EngineError("invalid CPU probe response")
            if probe.returncode or result.get("executable") != "PASS":
                raise EngineError(result.get("error", "CPU verification failed"))
            profiles["solver"] = {**result, "status": "PASS"}
        except (EngineError, OSError, ValueError) as exc:
            profiles["solver"] = {"status": "FAIL", "error": str(exc)}
    print(json.dumps({"profiles": profiles}))
    failed = any(row["status"] not in ("DETECTED", "PASS") for row in profiles.values())
    return int(failed)


def _options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("--executable", default="sprezzatura-native")
    parser.add_argument("--backend", choices=["cpu"])
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--coarse-factor", action="append", type=int, default=[])
    parser.add_argument("--spill-rows", action="store_true")
    parser.add_argument("--amg", action="count", default=0)
    parser.add_argument("tail", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> int:
    # Only the caller's argv can authorize a checkpoint operation. No solver
    # process participates in this decision or receives an SDK callback.
    local_commands = {"archive", "rollback", "doctor"}
    requested = "sprezzatura-native"
    command = ""
    try:
        if local_commands.intersection(sys.argv[1:]) or not shutil.which(requested):
            args = _options()
            requested = args.executable
            command = args.tail[0] if args.tail and not args.help else ""
            if command in local_commands:
                local = argparse.ArgumentParser(prog=f"sprezzatura-sdk {command}")
                if command != "doctor":
                    print(json.dumps(_checkpoint(args, local), allow_nan=False))
                    return 0
                if not {"--help", "-h"}.intersection(args.tail):
                    status = _inventory(args, local)
                    if status is not None:
                        return status
        binary = _frontend(requested)
        return subprocess.call([binary, "sdk", *sys.argv[1:]])
    except (ValueError, EngineError, OSError) as exc:
        if command == "doctor":
            print(json.dumps({"error": str(exc)}))
        else:
            print(str(exc), file=sys.stderr)
        return 1
