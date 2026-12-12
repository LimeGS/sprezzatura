"""Single-case, CPU-only paired experiment. Use trusted executables on an isolated host."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import median
from typing import Any

ROLES = ("reference", "candidate", "verifier")
REPLICATES = 10000
POLICY = {
    "bootstrap": "percentile; linear interpolation on (n-1)*p; resample pair indices",
    "replicates": REPLICATES,
    "min_pairs": 10,
    "min_warmup_pairs": 2,
    "max_median_q": 0.95,
    "min_speed_lower_exclusive": 1,
    "max_q_upper": 1.05,
}


def require(predicate: bool, message: str) -> None:
    if not predicate:
        raise ValueError(message)


def encode(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(value: Any) -> str:
    return hashlib.sha256(encode(value).encode()).hexdigest()


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def publish(path: Path, value: Any) -> None:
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


def executable(path: str) -> Path:
    require(
        isinstance(path, str) and Path(path).is_absolute(), "absolute path required"
    )
    resolved = Path(path).resolve(strict=True)
    require(
        resolved.is_file() and os.access(resolved, os.X_OK), f"not executable: {path}"
    )
    return resolved


def identity(spec: dict) -> dict:
    required = {
        "case",
        "phase",
        "input",
        "seed",
        "pairs",
        "warmups",
        "threads",
        "timeout_s",
        *ROLES,
    }
    require(set(spec) == required, f"required keys: {sorted(required)}")
    for key in ("pairs", "warmups", "threads", "seed", "timeout_s"):
        require(
            type(spec[key]) is int
            and spec[key] >= (0 if key in ("warmups", "seed") else 1),
            f"invalid {key}",
        )
    require(
        spec["pairs"] % 2 == 0 and spec["warmups"] % 2 == 0, "balanced pairs required"
    )
    for key in ("case", "phase", "input"):
        require(
            isinstance(spec[key], str) and bool(spec[key].strip()), f"invalid {key}"
        )
    path = Path(spec["input"])
    require(path.is_absolute() and path.is_file(), "input must be an absolute file")
    result = {
        "input": digest(path),
        "harness": digest(Path(__file__)),
        "python": digest(Path(sys.executable)),
    }
    for role in ROLES:
        target = spec[role]
        require(
            isinstance(target, dict)
            and set(target) == {"entry", "revision", "implementation", "dependencies"},
            f"invalid {role}",
        )
        revision = target["revision"]
        require(
            isinstance(revision, str)
            and len(revision) in (40, 64)
            and all(c in "0123456789abcdef" for c in revision),
            f"invalid {role} revision",
        )
        deps = target["dependencies"]
        require(
            isinstance(deps, list)
            and all(isinstance(p, str) and Path(p).is_absolute() for p in deps),
            f"invalid {role} dependencies",
        )
        entry = executable(target["entry"])
        impl = target["implementation"]
        require(
            isinstance(impl, str) and Path(impl).is_absolute() and Path(impl).is_file(),
            "implementation must be an absolute file",
        )
        result[role] = {
            "implementation": digest(Path(impl)),
            "entry": digest(entry),
            "dependencies": {p: digest(Path(p)) for p in deps},
        }
    require(
        len({result[role]["entry"] for role in ROLES}) == 3,
        "identical adapter or verifier bytes",
    )
    require(
        len({result[role]["implementation"] for role in ROLES}) == 3,
        "identical implementation bytes",
    )
    return result


def freeze(spec: dict, target: Path) -> str:
    protocol = {
        "spec": spec,
        "hashes": identity(spec),
        "policy": POLICY,
        "schema": "paired/v2",
    }
    key = fingerprint(protocol)
    publish(target, {"protocol": protocol, "sha256": key})
    return key


def check(lock: dict) -> dict:
    protocol = lock["protocol"]
    require(fingerprint(protocol) == lock["sha256"], "lock digest mismatch")
    require(
        protocol["policy"] == POLICY and protocol["schema"] == "paired/v2",
        "unsupported protocol",
    )
    return protocol


def schedule(spec: dict) -> list[tuple[str, int, str]]:
    rng = random.Random(spec["seed"])
    order = []
    for stage, count in (("warmup", spec["warmups"]), ("sample", spec["pairs"])):
        for start in range(0, count, 2):
            first = rng.randrange(2)
            for offset in range(2):
                roles = ROLES[:2] if offset == first else ROLES[1::-1]
                order.extend((stage, start + offset, role) for role in roles)
    return order


def host() -> dict:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "host": platform.node(),
        "python": sys.version,
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "ram_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        if "SC_PHYS_PAGES" in os.sysconf_names
        else None,
        "backend": "cpu",
        "cache": "warm; no global flush",
        "temperature": None,
        "energy": None,
        "timing": "adapter process including publication plus independent verifier process, nanoseconds; harness integrity checks excluded",
    }


def execute(
    command: list[str], directory: Path, name: str, env: dict, timeout: int
) -> dict:
    with (
        (directory / f"{name}.stdout").open("xb") as stdout,
        (directory / f"{name}.stderr").open("xb") as stderr,
    ):
        expired = threading.Event()

        def stop() -> None:
            if child.poll() is None:
                expired.set()
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        timer = threading.Timer(timeout, stop)
        start = time.perf_counter_ns()
        child = subprocess.Popen(
            command,
            stdout=stdout,
            stderr=stderr,
            stdin=subprocess.DEVNULL,
            env=env,
            cwd=directory,
            start_new_session=True,
        )
        timer.start()
        try:
            # Blocking wait avoids the polling delay of Popen.wait(timeout=...).
            code = child.wait()
            elapsed = time.perf_counter_ns() - start
        finally:
            timer.cancel()
            timer.join()
        return {
            "command": command,
            "returncode": code,
            "elapsed_ns": elapsed,
            "timeout": expired.is_set(),
        }


def sample(protocol: dict, folder: Path, stage: str, pair: int, role: str) -> dict:
    spec = protocol["spec"]
    folder.mkdir()
    source = Path(spec["input"])
    output = folder / "result"
    env = {
        "PATH": os.defpath,
        "HOME": str(folder),
        "TMPDIR": str(folder),
        "LC_ALL": "C",
        "PYTHONHASHSEED": "0",
        "SP_SEED": str(spec["seed"]),
    }
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[key] = str(spec["threads"])
    record = {
        "stage": stage,
        "pair": pair,
        "role": role,
        "status": "FAIL",
        "load": os.getloadavg(),
        "utc_ns": time.time_ns(),
        "backend_requested": "cpu",
        "artifacts": folder.name,
    }
    try:
        require(identity(spec) == protocol["hashes"], "input or implementation drift")
        for name, key in (("run", role), ("check", "verifier")):
            command = [spec[key]["entry"], str(source), str(output)]
            record[name] = execute(command, folder, name, env, spec["timeout_s"])
            require(not record[name]["timeout"], f"{name} timed out")
            require(record[name]["returncode"] == 0, f"{name} returned nonzero")
            require(
                output.is_file() and not output.is_symlink(),
                "missing or indirect result",
            )
            if name == "run":
                record["output_sha256"] = digest(output)
        receipt = load(folder / "check.stdout")
        encode(receipt)
        record["receipt"] = receipt
        require(
            receipt.get("status") == "PASS"
            and receipt.get("backend") == "cpu"
            and receipt.get("implementation_sha256")
            == protocol["hashes"][role]["implementation"]
            and receipt.get("input_sha256") == protocol["hashes"]["input"]
            and receipt.get("output_sha256")
            == record["output_sha256"]
            == digest(output)
            and isinstance(receipt.get("metrics"), dict)
            and bool(receipt["metrics"]),
            "invalid receipt, backend, hashes or metrics",
        )
        require(identity(spec) == protocol["hashes"], "input or implementation drift")
        record["status"] = "PASS"
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        record["reason"] = str(error)
    return record


def distribution(values: list[float]) -> dict:
    ordered = sorted(values)

    def at(p: float) -> float:
        x = (len(values) - 1) * p
        lo = math.floor(x)
        return ordered[lo] + (ordered[math.ceil(x)] - ordered[lo]) * (x - lo)

    return {
        "median": median(values),
        "iqr": at(0.75) - at(0.25),
        "p95": at(0.95) if len(values) >= 20 else None,
        "p025": at(0.025),
        "p975": at(0.975),
    }


def summarize(spec: dict, records: list[dict]) -> dict:
    require(
        schedule(spec) == [(r["stage"], r["pair"], r["role"]) for r in records],
        "incomplete schedule",
    )
    failures = [r["artifacts"] for r in records if r["status"] != "PASS"]
    pairs = []
    for i in range(0, len(records), 2):
        a, b = records[i : i + 2]
        if a["stage"] != "sample" or a["status"] != "PASS" or b["status"] != "PASS":
            continue
        times = {
            r["role"]: r["run"]["elapsed_ns"] + r["check"]["elapsed_ns"] for r in (a, b)
        }
        q = times["candidate"] / times["reference"]
        pairs.append(
            {
                "pair": a["pair"],
                "q": q,
                "s": 1 / q,
                "reduction_pct": 100 * (1 - q),
                **times,
            }
        )
    result = {
        "case": spec["case"],
        "valid_pairs": len(pairs),
        "failures": failures,
        "pairs": pairs,
        "status": "FAIL" if failures else "INCONCLUSIVE",
        "promoted": False,
    }
    if not pairs:
        return result
    result["metrics"] = {
        k: distribution([p[k] for p in pairs]) for k in pairs[0] if k != "pair"
    }
    rng = random.Random(spec["seed"])
    boot = {"s": [], "q": []}
    for _ in range(REPLICATES):
        draw = rng.choices(pairs, k=len(pairs))
        for key, medians in boot.items():
            medians.append(median(p[key] for p in draw))
    for key, values in boot.items():
        dist = distribution(values)
        result["metrics"][key]["ci95"] = [dist["p025"], dist["p975"]]
    if (
        not failures
        and len(pairs) >= POLICY["min_pairs"]
        and spec["warmups"] >= POLICY["min_warmup_pairs"]
    ):
        q = result["metrics"]["q"]
        s = result["metrics"]["s"]
        result["non_regression"] = q["ci95"][1] <= POLICY["max_q_upper"]
        result["speed_gate"] = (
            q["median"] <= POLICY["max_median_q"]
            and s["ci95"][0] > POLICY["min_speed_lower_exclusive"]
        )
        result["status"] = (
            "PASS"
            if result["non_regression"] and result["speed_gate"]
            else "INCONCLUSIVE"
        )
    return result


def report(folder: Path) -> dict:
    lock = load(folder / "lock.json")
    protocol = check(lock)
    require(protocol["hashes"]["harness"] == digest(Path(__file__)), "harness drift")
    records = load(folder / "samples.json")
    require(records["host_sha256"] == digest(folder / "host.json"), "host drift")
    require(records["lock_sha256"] == lock["sha256"], "wrong campaign")
    require(
        fingerprint(records) == load(folder / "seal.json")["samples_sha256"],
        "sample drift",
    )
    for sample_row in records["samples"]:
        if sample_row["status"] == "PASS":
            output = folder / sample_row["artifacts"] / "result"
            require(
                output.is_file()
                and not output.is_symlink()
                and digest(output) == sample_row["output_sha256"],
                "output drift",
            )
    return {
        "lock_sha256": lock["sha256"],
        **summarize(protocol["spec"], records["samples"]),
    }


def run(path: Path, folder: Path, case: str | None = None) -> dict:
    lock = load(path)
    protocol = check(lock)
    spec = protocol["spec"]
    require(case in (None, spec["case"]), "wrong case")
    require(identity(spec) == protocol["hashes"], "input or implementation drift")
    folder = folder.resolve()
    folder.mkdir()
    publish(folder / "lock.json", lock)
    publish(folder / "host.json", host())
    host_sha = digest(folder / "host.json")
    rows = []
    for i, (stage, pair, role) in enumerate(schedule(spec)):
        directory = folder / f"{i:05d}-{stage}-{pair}-{role}"
        row = sample(protocol, directory, stage, pair, role)
        publish(directory / "sample.json", row)
        rows.append(row)
    records = {"lock_sha256": lock["sha256"], "host_sha256": host_sha, "samples": rows}
    publish(folder / "samples.json", records)
    publish(folder / "seal.json", {"samples_sha256": fingerprint(records)})
    result = report(folder)
    publish(folder / "report.json", result)
    with (folder / "samples.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "stage",
                "pair",
                "role",
                "status",
                "adapter_ns",
                "verification_ns",
                "artifacts",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["stage"],
                    row["pair"],
                    row["role"],
                    row["status"],
                    row.get("run", {}).get("elapsed_ns"),
                    row.get("check", {}).get("elapsed_ns"),
                    row["artifacts"],
                ]
            )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pre = commands.add_parser("freeze", help="freeze a trusted experiment definition")
    pre.add_argument("spec", type=Path)
    pre.add_argument("lock", type=Path)
    launch = commands.add_parser("run", help="create a new campaign directory")
    launch.add_argument("lock", type=Path)
    launch.add_argument("folder", type=Path)
    launch.add_argument("--case")
    commands.add_parser(
        "report", help="recompute statistics from sealed samples"
    ).add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        print(encode({"sha256": freeze(load(args.spec), args.lock)}))
        return 0
    result = (
        run(args.lock, args.folder, args.case)
        if args.action == "run"
        else report(args.folder)
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[result["status"]]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(encode({"status": "FAIL", "error": str(error)}))
