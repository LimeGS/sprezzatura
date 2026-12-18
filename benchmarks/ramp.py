"""Freeze a non-promoting Linux CPU process comparison using the exact ramp fixture."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

CORE = "3107852b06012b55603d8ffd274ead4bee573999"


def require(predicate: bool, message: str) -> None:
    if not predicate:
        raise ValueError(message)


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def encode(value: dict) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def publish(path: Path, value: dict) -> None:
    payload = encode(value)
    with path.open("x") as out:
        out.write(payload + "\n")
        out.flush()
        os.fsync(out.fileno())
    path.chmod(0o444)


def load(path: Path) -> dict:
    result = json.loads(path.read_bytes())
    require(isinstance(result, dict), f"expected JSON object in {path}")
    return result


def uid(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", path, "rev-parse", "HEAD"], text=True
    ).strip()


def freeze(folder: Path, core: Path, oracle_root: Path, native: Path) -> str:
    require(sys.platform == "linux", "Linux RSS units required")
    require(uid(core) == CORE, "unexpected API reference revision")
    oracle = oracle_root / "tools/oracles/oracle.py"
    fixtures = oracle_root / "tests/fixtures/oracle"
    entry = Path(__file__).resolve()
    common = [entry, oracle, fixtures / "ramp.json", Path(sys.executable)]
    spec = {
        "case": "ramp",
        "phase": "P01",
        "input": str(fixtures / "ramp.rows"),
        "warmups": 2,
        "pairs": 10,
        "seed": 20261211,
        "threads": 1,
        "timeout_s": 60,
    }
    folder.mkdir()
    config = {
        "core": str(core),
        "native": str(native),
        "oracle_root": str(oracle_root),
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "promotable": False,
    }
    publish(folder / "paths.json", config)
    common.append(folder / "paths.json")
    for role, implementation, revision in (
        ("reference", core / "src/field_solver.py", CORE),
        ("candidate", native, digest(native)),
        ("verifier", oracle, digest(oracle)),
    ):
        script = folder / role
        script.write_text(
            f"#!{sys.executable}\nimport os,sys\n"
            f"os.environ['PYTHONDONTWRITEBYTECODE']='1'\n"
            f"os.environ['PYTHONPATH']={config['pythonpath']!r}\n"
            f"os.execv(sys.executable,[sys.executable,{str(entry)!r},'adapter',{str(script)!r},*sys.argv[1:]])\n"
        )
        script.chmod(0o555)
        deps = list(common)
        if role == "reference":
            deps.extend(sorted((core / "src").glob("*.py")))
            for package in ("numpy", "torch", "scipy"):
                dist = importlib.metadata.distribution(package)
                deps.extend(
                    Path(dist.locate_file(p))
                    for p in dist.files or []
                    if p.name == "RECORD"
                )
        spec[role] = {
            "entry": str(script),
            "implementation": str(implementation),
            "revision": revision,
            "dependencies": list(map(str, deps)),
        }
    publish(folder / "spec.json", spec)
    harness = entry.parents[1] / "build/benchmarks/paired"
    result = subprocess.check_output(
        [harness, "freeze", folder / "spec.json", folder / "lock.json"]
    )
    return json.loads(result)["sha256"]


def adapter(script: Path, source: Path, output: Path) -> None:
    config = load(script.parent / "paths.json")
    oracle_root = Path(config["oracle_root"])
    oracle_dir = oracle_root / "tools/oracles"
    sys.path.insert(
        0, str(oracle_dir if oracle_dir.is_dir() else oracle_root / "tools")
    )
    import oracle

    role = script.name
    problem, ref, manifest = oracle.frozen("ramp")
    require(source.read_bytes() == problem.prepared(), "wrong ramp problem")
    binary = Path(config["native"])
    if role == "verifier":
        result = load(output)
        receipt = result["receipt"]
        field = receipt["field"]
        if result["role"] == "candidate":
            require(
                receipt["backend"] == "cpu"
                and receipt["precision"] == "float64"
                and receipt["method"] == "jacobi-pcg"
                and receipt["rtol"] == oracle.RTOL,
                "wrong backend",
            )
            canonical = "".join(
                " ".join(
                    tok if tok == "WFROWS1" else format(float(tok), ".17g")
                    for tok in line.split()
                )
                + "\n"
                for line in source.read_text().splitlines()
            )
            identity = oracle.sha(canonical.encode())
            _, decoded = oracle.decoded(
                Path("session"),
                identity,
                len(ref.field),
                iterations=receipt["iterations"],
                budget=100,
                anchors=problem.anchors,
            )
            require(
                field == decoded and identity == receipt["problem_sha256"],
                "checkpoint drift",
            )
            implementation = binary
        else:
            require(
                result["role"] == "reference"
                and receipt["commit"] == CORE
                and receipt["dtype"] == "float64"
                and receipt["preconditioner"] == "jacobi",
                "wrong reference",
            )
            implementation = Path(receipt["module"])
        require(
            receipt["converged"] is True
            and 0 <= receipt["relative_residual"] <= oracle.RTOL,
            "not converged",
        )
        metrics = oracle.compare(
            problem,
            ref,
            manifest,
            field,
            shape=problem.shape,
            units="turns",
            mask=[True] * len(field),
        )
        metrics.update(iterations=receipt["iterations"], **result["resources"])
        print(
            encode(
                {
                    "status": metrics["status"],
                    "implementation_sha256": digest(implementation),
                    "backend": "cpu",
                    "input_sha256": digest(source),
                    "output_sha256": digest(output),
                    "metrics": metrics,
                }
            )
        )
        return

    start = time.perf_counter_ns()
    if role == "candidate":
        receipt = json.loads(
            subprocess.check_output([binary, "solve", source, "session", "100"])
        )
    elif role == "reference":
        receipt = oracle.core_result(Path(config["core"]), problem)
    else:
        raise ValueError("unknown role")
    resources = {
        "dispatch_ns": time.perf_counter_ns() - start,
        "adapter_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "largest_child_peak_kib": resource.getrusage(
            resource.RUSAGE_CHILDREN
        ).ru_maxrss,
    }
    publish(output, {"role": role, "receipt": receipt, "resources": resources})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="mode", required=True)
    pre = cmd.add_parser("freeze")
    for flag in ("folder", "core", "oracle_root", "native"):
        pre.add_argument(flag, type=Path)
    launch = cmd.add_parser("adapter")
    for flag in ("script", "source", "output"):
        launch.add_argument(flag, type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        print(
            freeze(
                args.folder.resolve(),
                args.core.resolve(),
                args.oracle_root.resolve(),
                args.native.resolve(),
            )
        )
    else:
        adapter(args.script, args.source, args.output)


if __name__ == "__main__":
    main()
