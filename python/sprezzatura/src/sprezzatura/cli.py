"""Solve or verify a prepared WFROWS1 problem with the CPU pilot."""

import argparse
import json
import sys
from dataclasses import asdict

from . import EngineError, Session, inspect


def _payload(result):
    data = asdict(result)
    if data.get("coarse_factor") is None:
        data.pop("coarse_factor", None)
    return data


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
    if args.amg > 1 or (args.amg and args.workers is not None):
        parser.error("specify --amg once, without --workers")
    args.amg = bool(args.amg)
    if args.workers is None:
        args.workers = 1
    if args.coarse_factor and len(args.coarse_factor) != 1:
        parser.error("duplicate --coarse-factor")
    factor = args.coarse_factor[0] if args.coarse_factor else None
    try:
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
