"""Solve or verify a prepared WFROWS1 problem with the CPU pilot."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from . import EngineError, Session, inspect
from .diagnostics import PROFILE_NAMES, inventory


def _payload(result):
    data = asdict(result)
    if data.get("coarse_factor") is None:
        data.pop("coarse_factor", None)
    return data


def _cpu_probe(args):
    """Check the requested executable and optional shared library using a known field."""
    probe = b"WFROWS1 1 1 2 1 1\n0 1\n1 2 2 0 -1 1 1\n"
    with TemporaryDirectory() as tmp:
        problem = Path(tmp) / "input.rows"
        problem.write_bytes(probe)
        session = Session(
            problem, Path(tmp) / "run", executable=args.executable, backend=args.backend
        )
        solved = session.solve(1)
        if (
            not solved.converged
            or solved.field != (1.0, 3.0)
            or session.verify() != solved
        ):
            raise EngineError("CPU verification failed")
        if args.library:
            from .solver import solve_rows

            if solve_rows(probe, 1, library=args.library) != solved:
                raise EngineError("shared solver differs from executable")
        return {
            "backend": solved.backend,
            "precision": solved.precision,
            "binary_sha256": session.binary_sha256,
            "executable": "PASS",
            "shared_solver": "PASS" if args.library else "NOT_RUN",
        }


def _doctor(args) -> tuple[dict, int]:
    if (
        args.block_size is not None
        or args.workers is not None
        or args.coarse_factor
        or args.amg
        or args.spill_rows
    ):
        raise ValueError("doctor uses a fixed CPU probe without solver overrides")
    if not args.profile:
        return _cpu_probe(args), 0
    profiles = inventory(args.profile)
    needs_solver = bool({"solver", "prepared", "all"}.intersection(args.profile))
    if needs_solver or args.library:
        try:
            profiles["solver"] = {"status": "PASS", **_cpu_probe(args)}
        except (ValueError, EngineError, OSError) as exc:
            profiles["solver"] = {"status": "FAIL", "error": str(exc)}
    failed = any(row["status"] not in ("DETECTED", "PASS") for row in profiles.values())
    return {"profiles": profiles}, int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="sprezzatura-native")
    parser.add_argument("--backend", choices=["cpu"], default="cpu")
    parser.add_argument(
        "--block-size",
        type=int,
        help="multiplicative Schwarz nodes per block (budget in sweeps)",
    )
    parser.add_argument(
        "--workers", type=int, default=None, help="guarded Schwarz workers (1..32)"
    )
    parser.add_argument(
        "--coarse-factor",
        action="append",
        type=int,
        help="trilinear Schwarz coarse grid spacing (2..65536)",
    )
    parser.add_argument(
        "--spill-rows",
        action="store_true",
        help="store sparse rows in an anonymous file",
    )
    parser.add_argument(
        "--amg",
        action="count",
        default=0,
        help="resident algebraic multigrid PCG on supported anchored graphs",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    diagnosis = commands.add_parser(
        "doctor", help="solve and verify a two-node CPU fixture"
    )
    diagnosis.add_argument(
        "--library",
        type=Path,
        help="also test the matching trusted libwf_solver shared object",
    )
    diagnosis.add_argument(
        "--profile",
        action="append",
        choices=PROFILE_NAMES,
        help="inspect local distribution metadata without loading runtimes "
        "(repeatable, solver and prepared also run the CPU probe)",
    )
    migration = commands.add_parser(
        "migrate", help="unsupported legacy warm start (refuses without writing)"
    )
    migration.add_argument("recipe", type=Path)
    migration.add_argument("source", type=Path)
    migration.add_argument("destination", type=Path)
    migration.add_argument("--target", choices=("blocks", "prepared"), default="blocks")
    migration.add_argument(
        "--checkpoint-sha256", help="pin the original CHECKPOINT.json"
    )
    restore = commands.add_parser(
        "rollback",
        help="restore the original scientific generation into a fresh directory",
    )
    restore.add_argument("source", type=Path)
    restore.add_argument("destination", type=Path)
    restore.add_argument("--checkpoint-sha256", required=True)
    pins = restore.add_mutually_exclusive_group(required=True)
    pins.add_argument("--run-sha256", help="independent digest of RUN.json")
    pins.add_argument(
        "--trust-legacy-report",
        action="store_true",
        help="only for an independently authenticated old report",
    )
    backup = commands.add_parser(
        "archive", help="preserve a stopped scientific generation"
    )
    backup.add_argument("source", type=Path)
    backup.add_argument("destination", type=Path)
    backup.add_argument("--checkpoint-sha256", required=True)
    backup.add_argument("--run-sha256", required=True)
    for command in (backup, restore):
        command.add_argument("--order", type=Path, help="original custom traversal NPY")
    for name in (
        "inspect",
        "plan",
        "solve",
        "resume",
        "resume-to",
        "verify",
        "snapshot",
    ):
        command = commands.add_parser(name)
        command.add_argument("problem")
        if name in ("solve", "resume", "resume-to", "verify", "snapshot"):
            command.add_argument("workspace")
        if name in ("solve", "resume", "resume-to"):
            command.add_argument("iterations", type=int)
    args = parser.parse_args()
    if args.command == "doctor":
        try:
            report, status = _doctor(args)
            print(json.dumps(report))
            return status
        except (ValueError, EngineError, OSError) as exc:
            print(json.dumps({"error": str(exc)}))
            return 1
    if args.amg > 1 or (args.amg and args.workers is not None):
        parser.error("specify --amg once, without --workers")
    args.amg = bool(args.amg)
    if args.workers is None:
        args.workers = 1
    if args.coarse_factor and len(args.coarse_factor) != 1:
        parser.error("duplicate --coarse-factor")
    factor = args.coarse_factor[0] if args.coarse_factor else None
    try:
        if args.command in ("migrate", "rollback", "archive"):
            from .migration import archive, migrate, rollback

            if args.amg:
                raise ValueError("checkpoint migration uses the recipe preconditioner")
            if args.command in ("archive", "rollback"):
                if (
                    args.executable != "sprezzatura-native"
                    or args.block_size is not None
                    or args.workers != 1
                    or factor is not None
                    or args.spill_rows
                ):
                    raise ValueError(f"{args.command} takes no solver controls")
                if args.command == "archive":
                    receipt = archive(
                        args.source,
                        args.destination,
                        order=args.order,
                        checkpoint_sha256=args.checkpoint_sha256,
                        run_sha256=args.run_sha256,
                    )
                else:
                    receipt = rollback(
                        args.source,
                        args.destination,
                        order=args.order,
                        checkpoint_sha256=args.checkpoint_sha256,
                        run_sha256=args.run_sha256,
                        trust_legacy_report=args.trust_legacy_report,
                    )
            else:
                receipt = migrate(
                    args.recipe,
                    args.source,
                    args.destination,
                    target=args.target,
                    checkpoint_sha256=args.checkpoint_sha256,
                    executable=args.executable,
                    block_size=args.block_size,
                    workers=args.workers,
                    coarse_factor=factor,
                    spill_rows=args.spill_rows,
                )
            print(json.dumps(receipt, allow_nan=False))
            return 0
        if args.command in ("inspect", "plan"):
            result = inspect(
                args.problem,
                backend=args.backend,
                executable=args.executable,
                block_size=args.block_size,
                workers=args.workers,
                coarse_factor=factor,
                spill_rows=args.spill_rows,
                amg=args.amg,
            )
            print(json.dumps(_payload(result)))
            return 0
        session = Session(
            args.problem,
            args.workspace,
            backend=args.backend,
            executable=args.executable,
            block_size=args.block_size,
            workers=args.workers,
            coarse_factor=factor,
            spill_rows=args.spill_rows,
            amg=args.amg,
        )
        if args.command == "solve":
            receipt = session.solve(args.iterations)
        elif args.command == "resume":
            receipt = session.resume(args.iterations)
        elif args.command == "resume-to":
            receipt = session.extend_budget(args.iterations)
        elif args.command == "snapshot":
            receipt = session.snapshot()
        else:
            receipt = session.verify()
        print(
            json.dumps(
                _payload(receipt) | {"binary_sha256": session.binary_sha256},
                allow_nan=False,
            )
        )
        return 2 if args.command == "verify" and not receipt.converged else 0
    except (ValueError, EngineError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
