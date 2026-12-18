"""Launch the native console and bind interpreter-local SDK operations."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from typing import BinaryIO

import sprezzatura as sdk

from . import EngineError, _resolve, _sha
from .prepared import _byte_cap
from .problem import SPILL_TERMS, _index, _scalar
from .worker import _record

_VERSION = b"sprezzatura-sdk-console-v1\n"
_PLANS = ("inspect", "plan")
_REPORTS = ("solve", "resume", "resume-to", "verify", "snapshot")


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
    if version.returncode or version.stdout != _VERSION:
        raise EngineError(
            f"install a compatible sprezzatura-native SDK console: {binary}"
        )
    return binary


def _check_options(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.amg > 1 or (args.amg and args.workers is not None):
        parser.error("specify --amg once, without --workers")
    if len(args.coarse_factor) > 1:
        parser.error("duplicate --coarse-factor")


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
    _check_options(args, parser)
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


def _probe_receipt(data: dict, executable: str, library: str | None) -> None:
    if data != {
        "backend": "cpu",
        "precision": "float64",
        "binary_sha256": _sha(_resolve(executable, "cpu")),
        "executable": "PASS",
        "shared_solver": "PASS" if library is not None else "NOT_RUN",
    }:
        raise EngineError("invalid CPU probe receipt")


def _inventory(args: argparse.Namespace) -> int:
    from .diagnostics import inventory

    if (
        args.block_size is not None
        or args.workers is not None
        or args.coarse_factor
        or args.amg
        or args.spill_rows
    ):
        raise ValueError("doctor uses a fixed CPU probe without solver overrides")
    profiles = inventory(args.profile)
    if args.library is not None or {"solver", "prepared", "all"}.intersection(
        args.profile
    ):
        try:
            binary = _frontend(args.executable)
            command = [binary, "sdk", "--executable", args.executable, "doctor"]
            if args.library is not None:
                command.extend(["--library", args.library])
            probe = subprocess.run(command, capture_output=True, check=False)
            result = _record(probe.stdout)
            if probe.returncode:
                raise EngineError(result.get("error", "CPU verification failed"))
            _probe_receipt(result, args.executable, args.library)
            profiles["solver"] = {**result, "status": "PASS"}
        except (EngineError, OSError, TypeError, ValueError, RecursionError) as exc:
            profiles["solver"] = {"status": "FAIL", "error": str(exc)}
    print(json.dumps({"profiles": profiles}))
    failed = any(row["status"] not in ("DETECTED", "PASS") for row in profiles.values())
    return int(failed)


def _parser() -> argparse.ArgumentParser:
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
    return parser


def _tokens(stream: BinaryIO, size: int) -> Iterator[bytes]:
    pending = b""
    while chunk := stream.read(65536):
        size -= len(chunk)
        if size < 0:
            raise ValueError
        parts = (pending + chunk).split()
        pending = b"" if chunk[-1:].isspace() else parts.pop()
        if len(pending) > 128:
            raise ValueError
        yield from parts
    if size:
        raise ValueError
    if pending:
        yield pending


def _check_problem(path: str, data: dict, spill: bool) -> None:
    # The selected console may be the only executable available. Hash the
    # WFROWS1 wire format independently, without asking it for a second plan.
    def count() -> int:
        word = next(tokens)
        if len(word) > 128 or not word.isdigit():
            raise ValueError
        return int(word)

    def node(*, anchor: bool = False) -> int:
        index = _index(count(), nodes)
        if anchor and covered[index]:
            raise ValueError
        covered[index] = 1
        return index

    def decimal() -> float:
        word = next(tokens)
        if len(word) > 128 or word.startswith(b"+") or b"_" in word:
            raise ValueError
        value = _scalar(float(word))
        if value == 0 and word.lower().partition(b"e")[0].strip(b"0-."):
            raise ValueError
        return value

    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _byte_cap(spill):
            raise ValueError
        tokens = _tokens(stream, info.st_size)
        if next(tokens) != b"WFROWS1":
            raise ValueError
        z, y, x, anchors, rows = count(), count(), count(), count(), count()
        nodes = z * y * x
        if nodes != data["nodes"] or rows != data["rows"] or anchors > nodes:
            raise ValueError
        # Check that every free node occurs without computing the solver diagonal.
        covered = bytearray(nodes)
        digest = hashlib.sha256(f"WFROWS1 {z} {y} {x} {anchors} {rows}\n".encode())
        if anchors <= 65536:
            fixed = {node(anchor=True): decimal() for _ in range(anchors)}
            for index, value in sorted(fixed.items()):
                digest.update(f"{index} {value:.17g}\n".encode())
        else:
            # WFROWS1 bounds a canonical anchor at 34 bytes. Sort large sets on disk.
            with tempfile.TemporaryFile() as ordered:
                for _ in range(anchors):
                    index = node(anchor=True)
                    ordered.seek(index * 34)
                    ordered.write(f"{index} {decimal():.17g}\n".encode())
                ordered.seek(0)
                while block := ordered.read(65536):
                    digest.update(block.replace(b"\0", b""))
        remaining = SPILL_TERMS if spill else 262144
        for _ in range(rows):
            weight, target, width = decimal(), decimal(), count()
            if weight <= 0 or not 1 <= width <= min(nodes, remaining, 65536):
                raise ValueError
            remaining -= width
            digest.update(f"{weight:.17g} {target:.17g} {width}".encode())
            seen: set[int] = set()
            for _ in range(width):
                index, coefficient = node(), decimal()
                if coefficient == 0 or index in seen:
                    raise ValueError
                seen.add(index)
                digest.update(f" {index} {coefficient:.17g}".encode())
            digest.update(b"\n")
        if (
            0 in covered
            or next(tokens, None) is not None
            or digest.hexdigest() != data["problem_sha256"]
        ):
            raise ValueError


def _receipt(
    args: argparse.Namespace, command: str, proc: subprocess.CompletedProcess
) -> None:
    try:
        data = _record(proc.stdout)
        if proc.returncode and not (command == "verify" and proc.returncode == 2):
            return  # Forward only well-formed JSON diagnostics on failure.
        if command == "doctor":
            if args.profile:
                data = data["profiles"]["solver"]
                if not isinstance(data, dict) or data.pop("status") != "PASS":
                    raise ValueError
            _probe_receipt(data, args.executable, args.library)
            return

        if not args.spill_rows and (data["nodes"] > 65536 or data["rows"] > 131072):
            raise ValueError
        plan, report, snapshot = sdk.SolvePlan, sdk.VerificationReport, sdk.Snapshot
        if args.amg:
            plan, report, snapshot = sdk.AMGPlan, sdk.AMGReport, sdk.AMGSnapshot
        elif args.block_size is not None:
            plan, report, snapshot = (
                sdk.SchwarzPlan,
                sdk.SchwarzReport,
                sdk.SchwarzSnapshot,
            )
            factor = args.coarse_factor[0] if args.coarse_factor else None
            if (
                data.get("block_size") != args.block_size
                or data.get("coarse_factor") != factor
            ):
                raise ValueError
        elif data.get("method") != "jacobi-pcg":
            raise ValueError
        if command in _PLANS:
            plan(**data)
        elif command in _REPORTS:
            if data.pop("binary_sha256") != _sha(_resolve(args.executable, "cpu")):
                raise ValueError
            if not isinstance(data["field"], list):
                raise TypeError
            if command == "verify" and data["converged"] is not (proc.returncode == 0):
                raise ValueError
            (snapshot if command == "snapshot" else report)(**data)
        else:
            raise ValueError
        _check_problem(args.problem, data, args.spill_rows)
    except (
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
        StopIteration,
    ) as exc:
        raise EngineError(f"invalid {command} receipt") from exc


def main() -> int:
    # Only the caller's argv can authorize a checkpoint operation. No solver
    # process participates in this decision or receives an SDK callback.
    command = ""
    try:
        if sys.argv[1:] == ["--version"]:
            _frontend("sprezzatura-native")
            sys.stdout.buffer.write(_VERSION)
            return 0
        parser = _parser()
        args = parser.parse_args()
        command = args.tail[0] if args.tail and not args.help else ""
        if command in ("archive", "rollback"):
            local = argparse.ArgumentParser(prog=f"sprezzatura-sdk {command}")
            print(json.dumps(_checkpoint(args, local), allow_nan=False))
            return 0
        flags = sys.argv[1:]
        if "--" in flags:
            flags = flags[: flags.index("--")]
        help_requested = bool(
            {"-h", "--h", "--he", "--hel", "--help"}.intersection(flags)
        )
        operands = args.tail[1:]
        if command == "--" and operands:
            # The action parser must also treat everything after -- as positional.
            command = operands[0]
            operands[0] = "--"
        if command == "doctor" and not help_requested:
            from .diagnostics import PROFILE_NAMES

            local = argparse.ArgumentParser(prog="sprezzatura-sdk doctor")
            local.add_argument("--profile", action="append", choices=PROFILE_NAMES)
            local.add_argument("--library")
            # argparse leaves a trailing separator unconsumed without positionals.
            if operands[-1:] == ["--"] and operands.count("--") == 1:
                operands.pop()
            local.parse_args(operands, namespace=args)
            if args.profile and set(args.profile) != {"solver"}:
                return _inventory(args)
        if not help_requested and command in _PLANS + _REPORTS:
            local = argparse.ArgumentParser(prog=f"sprezzatura-sdk {command}")
            local.add_argument("problem")
            if command in _REPORTS:
                local.add_argument("workspace")
                if command not in ("verify", "snapshot"):
                    local.add_argument("iterations", type=int)
            local.parse_args(operands, namespace=args)
            _check_options(args, parser)
            workers = 1 if args.workers is None else args.workers
            if (
                not 1 <= workers <= 32
                or (args.block_size is None and (workers != 1 or args.coarse_factor))
                or (args.amg and (args.spill_rows or args.block_size is not None))
            ):
                raise EngineError("incompatible engine or problem")
        binary = _frontend(args.executable)
        proc = subprocess.run(
            [binary, "sdk", *sys.argv[1:]], stdout=subprocess.PIPE, check=False
        )
        if proc.returncode == 0 and help_requested:
            if not proc.stdout.startswith(b"usage: sprezzatura-sdk "):
                raise EngineError("invalid SDK console help")
        elif proc.returncode == 0 or proc.stdout:
            _receipt(args, command, proc)
        sys.stdout.buffer.write(proc.stdout)
        return proc.returncode
    except (ValueError, EngineError, OSError) as exc:
        if command == "doctor":
            print(json.dumps({"error": str(exc)}))
        else:
            print(str(exc), file=sys.stderr)
        return 1
