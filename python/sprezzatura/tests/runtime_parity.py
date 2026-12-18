"""Compare a restarted, Python-free CPU process with an uninterrupted installed SDK."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import sprezzatura as sp

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.oracles import oracle


@contextmanager
def bare_runtime(binary: Path, root: Path) -> Iterator[list[str]]:
    """Authorize checkpoint export only after the SDK accepts every response."""
    command = ["/bin/bash", _ROOT / "tools/qualification/bare_runtime.sh", binary, root]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as runner:
        prefix = runner.stdout.readline()
        if not prefix:
            raise RuntimeError("could not prepare the standalone CPU runtime")
        yield json.loads(prefix)
        runner.communicate("PASS\n")
        if runner.returncode:
            raise subprocess.CalledProcessError(runner.returncode, command)


def compare(binary: Path, root: Path) -> dict:
    # Two exterior anchors and nonlocal rows across three four-node blocks.
    problem, reference, manifest = oracle.frozen("coupled")
    source = root / "problem.rows"
    shutil.copyfile(oracle.FIXTURES / "coupled.rows", source)
    output = root / "output"
    output.mkdir()
    sdk = sp.Session(
        source, root / "sdk", backend="cpu", executable=binary, block_size=4
    )
    target = 128

    with bare_runtime(binary, root) as prefix:

        def invoke(action: str, *args: str, status: int = 0) -> dict:
            command = [*prefix, "--block-size", "4", action, "/problem.rows", *args]
            result = subprocess.run(command, stdout=subprocess.PIPE, check=False)
            if result.returncode != status:
                raise RuntimeError(
                    f"{action} exited {result.returncode}, expected {status}"
                )
            return json.loads(result.stdout)

        plan = sp.SchwarzPlan(**invoke("plan"))
        if (
            plan.blocks != 3
            or plan != sdk.plan
            or plan != sp.SchwarzPlan(**invoke("inspect"))
        ):
            raise ValueError("native inspection, plan and SDK partition disagree")

        run = "/output/session"
        paused = invoke("solve", run, "2")
        if (
            paused["iterations"] != 2
            or paused["converged"]
            or paused != invoke("verify", run, status=2)
        ):
            raise ValueError("expected a durable, unconverged two-sweep pause")
        final = invoke("resume-to", run, str(target))
        if final != invoke("verify", run) or not final["converged"]:
            raise ValueError("resumed native field failed verification")

    direct = sdk.solve(target)
    final["field"] = tuple(final["field"])
    if sp.SchwarzReport(**final) != direct or sdk.verify() != direct:
        raise ValueError("restarted native field or verification differs from the SDK")
    generation = sdk.snapshot().generation_sha256
    native = output / "session"
    if (native / "CURRENT").read_bytes() != generation.encode() or (
        native / generation
    ).read_bytes() != (root / "sdk" / generation).read_bytes():
        raise ValueError("restarted native checkpoint differs from the SDK")

    metrics = oracle.compare(
        problem,
        reference,
        manifest,
        list(direct.field),
        shape=problem.shape,
        units="turns",
        mask=manifest["mask"],
    )
    if metrics["status"] != "PASS":
        raise ValueError(f"independent coupled system failed: {metrics}")
    return {
        "case": "coupled",
        "binary_sha256": sdk.binary_sha256,
        "input_sha256": manifest["prepared_sha256"],
        "problem_sha256": plan.problem_sha256,
        "blocks": plan.blocks,
        "paused_at": paused["iterations"],
        "target": target,
        "iterations": direct.iterations,
        "generation_sha256": generation,
        "physical_review": direct.physical_review,
        "oracle": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        print(
            json.dumps(
                compare(args.binary.resolve(strict=True), Path(temporary)),
                sort_keys=True,
            )
        )
