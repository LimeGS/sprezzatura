"""Replay decoded fields from pilot receipts without rerunning either solver."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.oracles import oracle

SOURCES = json.loads(
    (Path(__file__).resolve().parents[2] / "provenance/sources.lock.json").read_text()
)["sources"]
CHECKS = {
    "unit": ("P01", "Unit and mutation tests must exit successfully."),
    "studio-unit": ("P01", "Standalone Studio tests must exit successfully."),
    "sources": (
        "P00",
        "Git trees, reviewed changes, materialized bytes and 1120 source records agree.",
    ),
    "history": ("P00", "Studio B digest, inventory and 55 unqualified IDs agree."),
    "catalog": ("P00", "Active static inventory matches the tracked map."),
    "native": (
        "P06",
        "Native CLI tests including restart and negative cases exit successfully.",
    ),
    "oracle": (
        "P01",
        "Exact anchors, support and error bounds, residual at most 1e-12 and exact restart where applicable.",
    ),
    "reference": (
        "P01",
        "Independent core comparison against the exact solve under fixture-specific limits.",
    ),
}


def validate_cases(name, command, cases):
    selected = (
        [command[command.index("--case") + 1]]
        if "--case" in command
        else list(oracle.CASES)
    )
    roles = {key for key in ("core", "native") if "--" + key in command}
    if (name == "reference" and roles != {"core"}) or (
        name == "oracle" and "native" not in roles
    ):
        raise ValueError("wrong verifier command")
    if [item["case"] for item in cases] != selected or not set(selected) <= set(
        oracle.CASES
    ):
        raise ValueError("missing or duplicate case")
    binary = None
    for item in cases:
        key = item["case"]
        if (
            item.get("frozen") != "PASS"
            or item["status"] != "PASS"
            or set(item["checks"]) != roles
        ):
            raise ValueError("missing numerical result")
        problem, ref, manifest = oracle.frozen(key)
        if item["input_sha256"] != manifest["prepared_sha256"] or item[
            "manifest_sha256"
        ] != oracle.sha((oracle.FIXTURES / f"{key}.json").read_bytes()):
            raise ValueError("fixture drift")
        fields = {}
        for role, result in item["checks"].items():
            report = result["receipt"]
            fields[role] = report["field"]
            verified = oracle.compare(
                problem,
                ref,
                manifest,
                fields[role],
                shape=problem.shape,
                mask=manifest["mask"],
                units="turns",
            )
            if (
                verified["status"] != "PASS"
                or verified != result["metrics"]
                or report["converged"] is not True
                or not 0 <= report["relative_residual"] <= oracle.RTOL
            ):
                raise ValueError("inconsistent numeric pass")
            if role == "core" and (
                report.get("commit") != SOURCES["core"]["commit"]
                or report.get("dtype") != "float64"
                or report.get("preconditioner") != "jacobi"
                or report.get("reason") != "converged"
            ):
                raise ValueError("inconsistent core identity")
            if role == "native":
                # The pilot reader hashes normalized rows, not the source bytes.
                rows = (oracle.FIXTURES / f"{key}.rows").read_text().splitlines()
                canonical = "".join(
                    " ".join(
                        v if v == "WFROWS1" else format(float(v), ".17g")
                        for v in line.split()
                    )
                    + "\n"
                    for line in rows
                )
                binary = binary or report["binary_sha256"]
                if (
                    not re.fullmatch("[0-9a-f]{64}", binary)
                    or binary != report["binary_sha256"]
                    or report.get("problem_sha256") != oracle.sha(canonical.encode())
                    or not re.fullmatch(
                        "[0-9a-f]{64}", report.get("checkpoint_sha256", "")
                    )
                    or report.get("method") != "jacobi-pcg"
                    or report.get("rtol") != oracle.RTOL
                    or report.get("reason") != "converged"
                    or report["backend"] != "cpu"
                    or report["precision"] != "float64"
                    or report["resumed"] is not (key != "constant")
                    or not math.isclose(
                        verified["energy"],
                        report["energy"],
                        abs_tol=1e-20,
                        rel_tol=1e-12,
                    )
                ):
                    raise ValueError("inconsistent native report")
        delta = location = None
        if len(fields) == 2:
            gaps = [
                abs(a - b)
                for a, b in zip(fields["core"], fields["native"], strict=True)
            ]
            delta = max(gaps)
            z, yx = divmod(gaps.index(delta), math.prod(problem.shape[1:]))
            location = [z, *divmod(yx, problem.shape[-1])]
        if (delta, location) != (
            item["max_native_vs_core"],
            item["worst_native_vs_core_zyx"],
        ):
            raise ValueError("incorrect worst error")


def rows(folder):
    data = (folder / "result.json").read_bytes()
    receipt_sha = hashlib.sha256(data).hexdigest()
    if (folder / "SHA256").read_text() != receipt_sha + "  result.json\n":
        raise ValueError("receipt drift")
    receipt = json.loads(data)
    if receipt["dirty"]:
        raise ValueError("dirty candidate")
    jobs = receipt["results"]
    if not jobs or len({r["check"] for r in jobs}) != len(jobs):
        raise ValueError("empty or duplicate result")
    for row in jobs:
        if (row["exit"] == 0) != (row["status"] == "PASS"):
            raise ValueError("contradictory exit")
    if receipt["status"] != (
        "PASS" if all(row["status"] == "PASS" for row in jobs) else "FAIL"
    ):
        raise ValueError("contradictory aggregate")
    for row in jobs:
        name = row["check"]
        phase, criterion = CHECKS[name]
        numeric = name in ("native", "oracle", "reference")
        status = row["status"]
        metrics = {}
        inputs = {"receipt": receipt_sha}
        if name in ("oracle", "reference") and status == "PASS":
            cases = json.loads(row["output"])
            validate_cases(name, row["command"], cases)
            for case in cases:
                key = case["case"]
                inputs[key] = case["input_sha256"]
                inputs[key + ".manifest"] = case["manifest_sha256"]
                metrics[key] = {k: v["metrics"] for k, v in case["checks"].items()}
                metrics[key]["max_native_vs_core"] = case["max_native_vs_core"]
                metrics[key]["worst_native_vs_core_zyx"] = case[
                    "worst_native_vs_core_zyx"
                ]
                if "native" in case["checks"]:
                    inputs["binary"] = case["checks"]["native"]["receipt"][
                        "binary_sha256"
                    ]
        yield {
            "phase": phase,
            "case": name,
            "reference": SOURCES["core"]["commit"]
            if "--core" in row["command"]
            else receipt["reference"],
            "candidate": receipt["candidate"],
            "inputs": inputs,
            "platform": receipt["platform"],
            "requested_backend": "cpu" if numeric else "static",
            "effective_backend": ("cpu" if numeric else "static")
            if status == "PASS"
            else None,
            "verifier": receipt["verifier"],
            "command": row["command"],
            "output": row["output"] + row["errors"],
            "duration_seconds": row["duration"],
            "criterion": criterion,
            "metrics": metrics,
            "artifacts": {folder.name + "/result.json": receipt_sha},
            "status": status,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(
            [row for folder in args.campaign for row in rows(folder)], allow_nan=False
        )
    )
