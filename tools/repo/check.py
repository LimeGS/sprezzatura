"""Plan and run isolated migration checks. A pilot pass has no release meaning."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAST = (
    "sources",
    "unit",
    "certificate",
    "sdk-unit",
    "package-unit",
    "cpu-package",
    "image",
    "notebooks",
    "native-profiles",
    "native-routes",
    "ci-runner",
    "gpu-environment",
    "gpu-launcher",
    "studio-unit",
    "history",
    "sheet-replay",
    "docs-audit-test",
)
GROUPS = {
    "check-fast": FAST,
    "parity": ("native", "oracle", "schwarz"),
    "verify-pilot": (*FAST, "catalog", "native", "oracle", "schwarz"),
}
IMPACT = {
    "components/core/": ("catalog", "native", "oracle"),
    "studio/": ("catalog", "history", "native"),
    "engine/": ("native", "oracle", "schwarz"),
    "apps/native/": ("native", "oracle", "schwarz"),
    "tests/fixtures/": ("native", "oracle"),
}
# Component suites affected by each change. CI runs these in the long workflows.
# Lean certifies the bridged Core and the native solvers, so it follows those paths.
SUITES = {
    "components/core/": ("core", "lean"),
    "studio/": ("studio",),
    "apps/native/worker": ("studio",),
    "engine/include/": ("lean",),
    "engine/src/solvers/": ("lean",),
    "apps/native/": ("lean",),
    "tools/qualification/native_certificate": ("lean",),
    "tests/unit/native_certificate_test.cpp": ("lean",),
    ".github/workflows/lean-pilot.yml": ("lean",),
}


def plan(paths):
    jobs = list(FAST)
    for path in paths:
        if path.startswith("docs/") and not path.startswith("docs/migration/"):
            continue
        match = next(
            (v for k, v in IMPACT.items() if path.startswith(k)),
            ("catalog", "history", "native", "oracle", "schwarz"),
        )
        jobs.extend(match)
    return list(dict.fromkeys(jobs))


def suites(paths):
    return sorted(
        {
            s
            for path in paths
            for k, v in SUITES.items()
            if path.startswith(k)
            for s in v
        }
    )


def doctor():
    tools = {
        name: shutil.which(name)
        for name in (
            "cmake",
            "c++",
            "git",
            "uv",
            "node",
            "npm",
            "lake",
            "docker",
            "nvidia-smi",
            "nvcc",
        )
    }
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "tools": tools,
        "cpu_count": os.cpu_count(),
        "disk_free": shutil.disk_usage(ROOT).free,
        "capability_only": True,
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commands(binary, core, case):
    py = sys.executable
    return {
        "sources": [py, "tools/repo/sources.py"],
        "sheet-replay": ["make", "--no-print-directory", "test-sheet-replay"],
        "sdk-unit": [
            py,
            "-m",
            "unittest",
            "discover",
            "-s",
            "python/sprezzatura/tests",
            "-p",
            "*_test.py",
        ],
        "package-unit": ["bash", "tests/unit/package_test.sh"],
        "cpu-package": ["bash", "tests/unit/cpu_package_test.sh"],
        "image": ["bash", "tests/unit/image_test.sh"],
        "notebooks": ["bash", "tests/unit/notebooks_test.sh"],
        "native-profiles": ["bash", "tests/unit/native_profiles_test.sh"],
        "native-routes": ["make", "-f", "tools/qualification/native_routes.mk", "test"],
        "ci-runner": ["bash", "tests/unit/ci_runner_test.sh", py],
        "gpu-environment": ["bash", "tests/unit/gpu_environment_test.sh", py],
        "gpu-launcher": ["bash", "tests/unit/gpu_launcher_test.sh", py],
        "docs-audit-test": ["make", "docs-audit-test"],
        "certificate": [
            "make",
            "-f",
            "tools/qualification/native_certificate.mk",
            "test",
        ],
        "unit": [
            py,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests/unit",
            "-p",
            "*_test.py",
        ],
        "studio-unit": [
            py,
            "-m",
            "unittest",
            "discover",
            "-s",
            "studio/tests/standalone",
        ],
        "history": [py, "studio/tools/studio_matrix.py"],
        "host": [py, "studio/tools/studio_matrix.py", "--host"],
        "catalog": [py, "tools/repo/catalog.py", "--check"],
        "native": [
            "bash",
            "tests/scripts/native.sh",
            "build/pilot",
            *([str(binary)] if binary else []),
        ],
        "schwarz": [
            *(
                [py, "tools/oracles/schwarz_oracle.py"]
                if core
                else ["bash", "tools/oracles/run.sh", "schwarz_oracle"]
            ),
            str(binary or ROOT / "build/pilot/sprezzatura-native"),
            *(["--core", str(core)] if core else []),
        ],
        "oracle": [
            *(
                [py, "tools/oracles/oracle.py"]
                if core
                else ["bash", "tools/oracles/run.sh", "oracle"]
            ),
            "--native",
            str(binary or ROOT / "build/pilot/sprezzatura-native"),
            *(["--core", str(core)] if core else []),
            *(["--case", case] if case else []),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=[*GROUPS, "doctor", "affected", "baseline"])
    parser.add_argument("--case", choices=["ramp", "coupled", "constant"])
    parser.add_argument("--base", default="HEAD")
    parser.add_argument(
        "--core", type=Path, help="clean, independent frozen reference checkout"
    )
    parser.add_argument("--binary", type=Path)
    parser.add_argument(
        "--campaign", type=Path, help="new directory outside this repository"
    )
    args = parser.parse_args()
    if args.action == "doctor":
        print(json.dumps(doctor()))
        return 0
    if args.action == "affected":
        paths = set()
        for cmd in (
            ["diff", "--name-only", "-z", args.base, "--"],
            ["ls-files", "--others", "--exclude-standard", "-z"],
        ):
            paths.update(
                os.fsdecode(p)
                for p in subprocess.check_output(["git", *cmd], cwd=ROOT).split(b"\0")
                if p
            )
        print(
            json.dumps(
                {
                    "paths": sorted(paths),
                    "pilot_checks": plan(sorted(paths)),
                    "suites": suites(paths),
                    "release_checks": "NOT_RUN",
                }
            )
        )
        return 0
    destination = args.campaign
    if args.action == "baseline" and (not destination or not args.core):
        parser.error("baseline requires --core and a new --campaign")
    if destination:
        destination = destination.resolve()
        if destination.is_relative_to(ROOT):
            parser.error("campaign must be outside checkout")
        destination.mkdir(exist_ok=False)
    jobs = ("reference",) if args.action == "baseline" else GROUPS[args.action]
    cmds = commands(args.binary, args.core, args.case)
    if args.core:
        cmds["reference"] = [
            sys.executable,
            "tools/oracles/oracle.py",
            "--core",
            str(args.core),
            *(["--case", args.case] if args.case else []),
        ]
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    result = []
    for job in jobs:
        start = time.monotonic()
        proc = subprocess.run(
            cmds[job],
            check=False,
            cwd=ROOT,
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )
        duration = time.monotonic() - start
        row = {
            "check": job,
            "command": cmds[job],
            "duration": duration,
            "exit": proc.returncode,
            "status": "FAIL" if proc.returncode else "PASS",
            "output": proc.stdout,
            "errors": proc.stderr,
        }
        result.append(row)
        if proc.returncode:
            break
    summary = {
        "scope": "pilot only",
        "status": result[-1]["status"],
        "candidate": head,
        "dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
        ),
        "platform": doctor(),
        "reference": str(args.core) if args.core else "exact only",
        "verifier": digest(Path(__file__)),
        "results": result,
    }
    data = json.dumps(summary, allow_nan=False, sort_keys=True)
    if destination:
        with (destination / "result.json").open("x") as f:
            f.write(data + "\n")
        with (destination / "SHA256").open("x") as f:
            f.write(digest(destination / "result.json") + "  result.json\n")
    print(data)
    return int(summary["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
