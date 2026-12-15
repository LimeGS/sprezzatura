"""Paired time to a verified solution on the frozen small Schwarz cases."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import paired


def run(exe, root, name, width):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.oracles import oracle

    problem, ref, manifest = oracle.frozen(name)
    source = oracle.FIXTURES / f"{name}.rows"
    root.mkdir()
    spec = {
        "case": name,
        "warmups": 2,
        "pairs": 10,
        "seed": 723,
        "block_size": width,
        "factor": 2,
        "budget": 512,
        "binary_sha256": paired.digest(exe),
        "input_sha256": paired.digest(source),
        "harness_sha256": paired.digest(Path(__file__)),
        "paired_sha256": paired.digest(Path(paired.__file__)),
        "oracle_sha256": paired.digest(Path(oracle.__file__)),
        "host": paired.host()
        | {
            "timing": "native solve including publication, reload and in-process rational comparison, ns"
        },
        "bootstrap_replicates": paired.REPLICATES,
    }
    paired.publish(root / "protocol.json", spec)
    records = []
    for stage, index, role in paired.schedule(spec):
        folder = root / f"{stage}-{index}-{role}"
        folder.mkdir()
        cmd = [str(exe), "--block-size", str(width)]
        if role == "candidate":
            cmd += ["--coarse-factor", str(spec["factor"])]
        cmd += ["solve", str(source), "session", str(spec["budget"])]
        result = paired.execute(cmd, folder, "solve", dict(os.environ), 60)
        start = time.perf_counter_ns()
        paired.require(result["returncode"] == 0, "failed solve")
        receipt = json.loads((folder / "solve.stdout").read_bytes())
        paired.require(
            receipt["converged"]
            and receipt["block_size"] == width
            and receipt.get("coarse_factor") == (2 if role == "candidate" else None),
            "unexpected method or convergence",
        )
        check = oracle.compare(
            problem,
            ref,
            manifest,
            receipt["field"],
            shape=problem.shape,
            units="turns",
            mask=manifest["mask"],
        )
        paired.require(check["status"] == "PASS", "independent verification failed")
        check["elapsed_ns"] = time.perf_counter_ns() - start
        records.append(
            {
                "stage": stage,
                "pair": index,
                "role": role,
                "status": "PASS",
                "artifacts": folder.name,
                "run": result,
                "check": check,
                "receipt": receipt,
            }
        )
    paired.require(
        paired.digest(exe) == spec["binary_sha256"]
        and paired.digest(source) == spec["input_sha256"],
        "input or executable changed",
    )
    paired.publish(root / "samples.json", records)
    report = paired.summarize(spec, records)
    paired.publish(root / "report.json", report)
    print(name, report["status"], report["metrics"]["q"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    for name, width in (("ramp", 5), ("coupled", 4)):
        run(args.binary.resolve(strict=True), args.output.resolve() / name, name, width)
