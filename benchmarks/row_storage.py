"""Compare resident and temporary-file rows under the same Linux memory ceiling."""

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import paired

LIMIT = 128 << 20
NODES = 65536


def measure(exe, root, spec, stage, index, role):
    name = f"{stage}-{index}-{role}"
    folder = root / name
    folder.mkdir()
    run = folder / "session"
    args = [str(exe), "--block-size", "128"]
    if role == "candidate":
        args.append("--spill-rows")
    args.extend(["solve", str(root / "input.rows"), str(run), "1"])
    output = folder / "output.json"
    with output.open("xb") as stream, (folder / "errors").open("xb") as errors:
        start = time.perf_counter_ns()
        pid = os.fork()
        if pid == 0:
            try:
                os.dup2(stream.fileno(), 1)
                os.dup2(errors.fileno(), 2)
                resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))
                os.execv(exe, args)
            finally:
                os._exit(127)
        _, status, usage = os.wait4(pid, 0)
        end = time.perf_counter_ns()
    paired.require(status == 0, f"native process failed, see {folder}")
    result = json.loads(output.read_bytes())
    pointer = (run / "CURRENT").read_text()
    paired.require(
        len(pointer) == 64 and all(c in "0123456789abcdef" for c in pointer),
        "bad pointer",
    )
    paired.require(paired.digest(run / pointer) == pointer, "bad generation")
    paired.require(result["problem_sha256"] == spec["input_sha256"], "wrong input")
    paired.require(
        result["converged"] and result["blocks"] == 512 and result["iterations"] == 1,
        "wrong solve",
    )
    paired.require(
        result["energy"] == result["relative_residual"] == 0, "wrong residual"
    )
    paired.require(result["field"] == [i % 17 for i in range(NODES)], "wrong field")
    return {
        "stage": stage,
        "pair": index,
        "role": role,
        "status": "PASS",
        "artifacts": name,
        "run": {"elapsed_ns": end - start},
        "check": {"elapsed_ns": time.perf_counter_ns() - end},
        "rss_kib": usage.ru_maxrss,
        "generation": pointer,
        "output_sha256": paired.digest(output),
    }


def run(exe, root):
    paired.require(sys.platform == "linux", "Linux wait4 peak RSS required")
    root.mkdir()
    source = root / "input.rows"
    source.write_text(
        f"WFROWS1 16 64 64 0 {NODES}\n"
        + "".join(f"1 {i % 17} 1 {i} 1\n" for i in range(NODES))
    )
    spec = {
        "case": "diagonal-65536",
        "warmups": 2,
        "pairs": 10,
        "seed": 723,
        "limit_bytes": LIMIT,
        "binary_sha256": paired.digest(exe),
        "input_sha256": paired.digest(source),
        "harness_sha256": paired.digest(Path(__file__)),
        "paired_sha256": paired.digest(Path(paired.__file__)),
        "host": paired.host()
        | {
            "timing": "fork through native exit plus in-process output checks, ns",
            "load": os.getloadavg(),
            "scratch": "C library tmpfile, backing depends on host",
        },
        "acceptance": "exact entire field and zero residual, identical generations and receipts",
        "bootstrap_replicates": paired.REPLICATES,
    }
    paired.publish(root / "protocol.json", spec)
    records = []
    for stage, index, role in paired.schedule(spec):
        item = measure(exe, root, spec, stage, index, role)
        paired.publish(root / item["artifacts"] / "sample.json", item)
        records.append(item)
    paired.require(paired.digest(exe) == spec["binary_sha256"], "executable changed")
    for key in ("output_sha256", "generation"):
        paired.require(len({r[key] for r in records}) == 1, f"{key} drift")
    report = paired.summarize(spec, records)
    report["rss_kib"] = {
        role: paired.distribution(
            [
                r["rss_kib"]
                for r in records
                if r["stage"] == "sample" and r["role"] == role
            ]
        )
        for role in ("reference", "candidate")
    }
    paired.publish(root / "samples.json", records)
    paired.publish(root / "report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.binary.resolve(strict=True), args.output.resolve())
