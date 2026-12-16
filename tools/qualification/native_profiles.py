"""Measure the shared objects initialized by extracted Linux/glibc profiles."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROWS = Path(__file__).resolve().parents[2] / "tests/fixtures/oracle/coupled.rows"
FOREIGN = ("libpython", "libtorch", "libc10", "libcupy", "libonnxruntime")
GPU = ("libcuda", "libcudnn", "libcublas", "libcudss", "libnvrtc", "libcusparse")


def initialized(trace: str, binary: Path, worker: bool) -> set[str]:
    """Read actual constructor events, ignoring unsuccessful library searches."""
    targets = re.findall(r"transferring control: (.+)", trace)
    names = {Path(path).name for path in re.findall(r"calling init: (.+)", trace)}
    if targets != [str(binary)] or "libc.so.6" not in names:
        raise ValueError("missing or unexpected dynamic loader trace")
    # A worker built with cuDNN can link the GPU libraries at startup.
    rejected = FOREIGN if worker else FOREIGN + GPU
    for name in sorted(names):
        if name.lower().startswith(rejected):
            raise ValueError(f"unexpected dependency of {binary.name}: {name}")
    return names


def measure(directory: Path, profile: str, executable: str) -> dict:
    binary = directory / "bin" / executable
    with binary.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    observed = {}
    with TemporaryDirectory() as scratch:
        work = Path(scratch)

        def run(command: str, *args: str | Path) -> str:
            trace = work / f"trace-{command}"
            result = subprocess.run(
                [binary, command, *args],
                cwd=work,
                env={
                    "PATH": "/nonexistent",
                    "LC_ALL": "C",
                    "LD_DEBUG": "files",
                    "LD_DEBUG_OUTPUT": str(trace),
                },
                check=True,
                text=True,
                stdout=subprocess.PIPE,
            )
            logs = list(work.glob(trace.name + ".*"))
            if len(logs) != 1:
                raise ValueError(f"expected one loader log for {command}")
            observed[command] = sorted(
                initialized(logs[0].read_text(), binary, profile == "nn")
            )
            return result.stdout

        if profile == "solver":
            solved = json.loads(run("solve", ROWS, "field", "80"))
            verified = json.loads(run("verify", ROWS, "field"))
            if solved["converged"] is not True or solved != verified:
                raise ValueError("could not reopen the converged field")
        elif profile == "reconstruction":
            demo = json.loads(run("demo", "--output", "scan"))
            verified = json.loads(run("verify", "--output", "scan/run"))
            product = run("verify-tifxyz", "--source", "scan/run/render/data/tifxyz")
            if (
                demo["status"] != "COMPLETE"
                or verified["status"] != "COMPLETE"
                or json.loads(product)["status"] != "PASS"
            ):
                raise ValueError("could not verify the reconstruction")
        elif profile == "nn":
            report = run("selftest", "cpu", "fp32", "first")
            if "PASS winding nodes" not in report or "FAIL" in report:
                raise ValueError("incomplete CPU model self-test")
        else:
            raise ValueError("unknown native profile")
    return {
        "binary_sha256": digest,
        "binary_bytes": binary.stat().st_size,
        "payload_bytes": sum(
            f.stat().st_size for f in directory.rglob("*") if f.is_file()
        ),
        "initialized": observed,
        "unique_objects": len(set().union(*observed.values())),
    }


def main(root: Path) -> None:
    profiles = {"solver": "sprezzatura-native", "reconstruction": "sprezzatura"}
    if (root / "sprezzatura-nn").exists():
        profiles["nn"] = "sprezzatura-nn"
    report = {
        "scope": "Installed CPU probes only. Includes the loader and transitive objects.",
        "machine": platform.machine(),
        "loader": os.confstr("CS_GNU_LIBC_VERSION"),
        "profiles": {
            name: measure(root / f"sprezzatura-{name}", name, binary)
            for name, binary in profiles.items()
        },
    }
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="parent of the extracted packages")
    main(parser.parse_args().root.resolve(strict=True))
