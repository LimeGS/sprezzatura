"""Solve or verify a prepared WFROWS1 problem with the CPU pilot."""

import argparse
import json
import sys
from dataclasses import asdict

from . import EngineError, Session, inspect


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default="sprezzatura-native")
    parser.add_argument("--backend", choices=["cpu"], default="cpu")
    parser.add_argument(
        "--block-size",
        type=int,
        help="multiplicative Schwarz nodes per block (budget in sweeps)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "plan", "solve", "resume", "verify"):
        command = commands.add_parser(name)
        command.add_argument("problem")
        if name in ("solve", "resume", "verify"):
            command.add_argument("workspace")
        if name in ("solve", "resume"):
            command.add_argument("iterations", type=int)
    args = parser.parse_args()
    try:
        if args.command in ("inspect", "plan"):
            result = inspect(
                args.problem,
                backend=args.backend,
                executable=args.executable,
                block_size=args.block_size,
            )
            print(json.dumps(asdict(result)))
            return 0
        session = Session(
            args.problem,
            args.workspace,
            backend=args.backend,
            executable=args.executable,
            block_size=args.block_size,
        )
        if args.command == "solve":
            receipt = session.solve(args.iterations)
        elif args.command == "resume":
            receipt = session.resume(args.iterations)
        else:
            receipt = session.verify()
        print(
            json.dumps(
                asdict(receipt) | {"binary_sha256": session.binary_sha256},
                allow_nan=False,
            )
        )
        return 2 if args.command == "verify" and not receipt.converged else 0
    except (ValueError, EngineError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
