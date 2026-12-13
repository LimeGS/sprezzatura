"""Check disk-backed Schwarz above the earlier node, row and term limits."""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

NODES = 128 * 128 * 64
ROWS = 2 * NODES + 1
WIDTH = 1024
ADDRESS_SPACE = 24 << 20


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fixture(path: Path) -> None:
    # Every target ties a free node to the same exterior anchor. Give the
    # final node three extra observations to exercise a nonuniform diagonal.
    with path.open("x", encoding="ascii") as stream:
        stream.write(f"WFROWS1 128 128 64 1 {ROWS}\n0 3\n")
        for i in range(1, NODES):
            stream.write(f"1 {i % 17} 2 0 -1 {i} 1\n" * (5 if i == NODES - 1 else 2))


def measure(binary: Path, output: Path, width: int, action: str, *args: str) -> dict:
    # wait4 reports the usage of this launch alone. Keep all large readback
    # in the parent until after the final fork.
    command = [
        str(binary),
        "--spill-rows",
        "--block-size",
        str(width),
        action,
        "input.rows",
        *args,
    ]
    with (
        (output / f"{action}.json").open("xb") as out,
        (output / f"{action}.err").open("xb") as err,
    ):
        start = time.perf_counter_ns()
        pid = os.fork()
        if not pid:
            try:
                os.dup2(out.fileno(), 1)
                os.dup2(err.fileno(), 2)
                os.chdir(output)
                resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_SPACE, ADDRESS_SPACE))
                os.execv(binary, command)
            finally:
                os._exit(127)
        _, status, usage = os.wait4(pid, 0)
        elapsed = time.perf_counter_ns() - start
    if status:
        raise RuntimeError(f"{action} failed, see {output / (action + '.err')}")
    return {"elapsed_ns": elapsed, "peak_rss_kib": usage.ru_maxrss}


def run(binary: Path, output: Path) -> dict:
    if sys.platform != "linux":
        raise ValueError("Linux wait4 RSS units required")
    output.mkdir()
    path = output / "input.rows"
    fixture(path)
    problem = sha(path)
    engine = sha(binary)
    # Width one forces the longest possible schedule. The actual solves
    # span 1,024 blocks with nonlocal dependencies on the fixed value.
    records = {
        "schedule": measure(binary, output, 1, "schedule"),
        "stop": measure(binary, output, WIDTH, "solve", "restarted", "0"),
        "resume": measure(binary, output, WIDTH, "resume-to", "restarted", "1"),
        "verify": measure(binary, output, WIDTH, "verify", "restarted"),
    }
    (output / "solve.json").rename(output / "stop.json")
    (output / "solve.err").rename(output / "stop.err")
    records["continuous"] = measure(binary, output, WIDTH, "solve", "continuous", "1")
    schedule = json.loads((output / "schedule.json").read_bytes())
    if (
        schedule["blocks"] != NODES
        or len(schedule["batch_ends"]) != NODES
        or any(end != i for i, end in enumerate(schedule["batch_ends"], 1))
    ):
        raise ValueError("invalid paged schedule")
    del schedule
    paused = json.loads((output / "stop.json").read_bytes())
    if (
        paused["problem_sha256"] != problem
        or paused["iterations"] != 0
        or paused["converged"] is not False
        or paused["field"][0] != 3
        or len(paused["field"]) != NODES
        or any(paused["field"][1:])
    ):
        raise ValueError("wrong initial generation")
    del paused
    generation = (output / "restarted/CURRENT").read_text()
    if (
        len(generation) != 64
        or any(c not in "0123456789abcdef" for c in generation)
        or (output / "continuous/CURRENT").read_text() != generation
        or any(
            sha(output / name / generation) != generation
            for name in ("continuous", "restarted")
        )
        or len(
            {
                sha(output / name)
                for name in ("solve.json", "resume-to.json", "verify.json")
            }
        )
        != 1
    ):
        raise ValueError("generation or receipt differs on restart")
    receipt = json.loads((output / "verify.json").read_bytes())
    if (
        receipt["problem_sha256"] != problem
        or receipt["iterations"] != 1
        or receipt["method"] != "multiplicative-schwarz"
        or receipt["blocks"] != NODES // WIDTH
        or receipt["nodes"] != NODES
        or receipt["rows"] != ROWS
        or receipt["converged"] is not True
        or receipt["energy"] != 0
        or receipt["residual_norm"] != 0
        or len(receipt["field"]) != NODES
        or any(x != 3 + i % 17 for i, x in enumerate(receipt["field"]))
        or sha(path) != problem
        or sha(binary) != engine
    ):
        raise ValueError("unexpected solution, objective or solver")
    return {
        "status": "PASS",
        "binary_sha256": engine,
        "objective_sha256": problem,
        "generation_sha256": generation,
        "nodes": NODES,
        "rows": ROWS,
        "terms": 2 * ROWS,
        "address_space_bytes": ADDRESS_SPACE,
        "input_bytes": path.stat().st_size,
        "commands": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.binary.resolve(strict=True), args.output.resolve())
    with (args.output / "report.json").open("x") as handle:
        json.dump(report, handle, sort_keys=True)
    print(json.dumps(report))
