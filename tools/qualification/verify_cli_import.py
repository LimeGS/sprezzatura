"""Run the CLI's Git-based verifier against a clean export of the monorepo CLI tree."""

import argparse
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def git(repo, *args, env=None):
    return subprocess.check_output(
        ["git", "-C", repo, *args], text=True, env=env
    ).strip()


CHECKS = ("review", "flags", "golden", "e2e-demo", "e2e-native", "cross-version")


CPU_CHECKS = tuple(name for name in CHECKS if name != "e2e-native")
CPU_OUTPUTS = {
    "legacy.parameterize",
    "native._lscm",
    "native._pieces",
    "original.make_map",
    "matrix.lscm.patches",
    "matrix.lscm.sheet",
    "native_sheet.mean_value_map",
    "native.pipeline.default.charts",
    "field.solve.chunks",
}
HISTORICAL = "historical-slim"


def same_outputs(step, keys):
    identical = step.get("identical", [])
    before = step.get("baseline", {})
    after = step.get("candidate", {})
    return all(
        key in identical
        and re.fullmatch("[a-f0-9]{64}", before.get(key, ""))
        and before[key] == after.get(key)
        for key in keys
    )


def assess(receipt, required, exported, baseline):
    if (
        receipt.get("head") != exported
        or receipt.get("baseline", {}).get("sha") != baseline
        or receipt.get("dirty") is not False
        or receipt["core"]["matches_pin"] is not True
    ):
        raise ValueError("unexpected CLI or core identity")
    steps = receipt["steps"]
    if (
        set(steps) != set(required)
        or not steps
        or not set(steps) <= {*CHECKS, HISTORICAL}
    ):
        raise ValueError("incomplete CLI verification receipt")
    if receipt["status"] not in {"PASS", "FAIL"}:
        raise ValueError("unexpected verifier verdict")
    pending = []
    flags = steps.get("flags", {})
    cpu = set(CPU_CHECKS).intersection(required)
    if flags.get("approved_removals"):
        pending.append("review historical approved flags")
    if "golden" in steps:
        golden = steps["golden"]
        if golden.get("resource_failures") or not same_outputs(golden, CPU_OUTPUTS):
            pending.append("CPU golden products")
    pending.extend(
        name for name in CPU_CHECKS if name in steps and steps[name]["status"] != "PASS"
    )
    if any(steps[k]["status"] == "FAIL" for k in cpu):
        cpu_status = "FAIL"
    elif not cpu:
        cpu_status = "NOT_RUN"
    elif pending or cpu != set(CPU_CHECKS):
        cpu_status = "INCONCLUSIVE"
    else:
        cpu_status = "PASS"

    native = steps.get("e2e-native")
    cuda_status = "NOT_RUN"
    if native is not None:
        if (
            native["status"] == "PASS"
            and native.get("method") == "slim"
            and native.get("solver") == "cuda-slim"
            and native.get("recipe") == "cuda-resident-fp64-v1"
            and native.get("backend") == "cuda-resident"
            and native.get("gpu")
            and re.fullmatch("[a-f0-9]{64}", native.get("source_sha256", ""))
            and re.fullmatch("[a-f0-9]{64}", native.get("runtime_sha256", ""))
        ):
            cuda_status = "PASS"
        else:
            cuda_status = "FAIL" if native["status"] == "FAIL" else "INCONCLUSIVE"
            pending.append("resident GPU SLIM execution")

    if "FAIL" in (cpu_status, cuda_status):
        candidate_status = "FAIL"
    elif cpu_status == cuda_status == "PASS":
        candidate_status = "PASS"
    else:
        candidate_status = "INCONCLUSIVE"

    control = steps.get(HISTORICAL)
    historical_status = "NOT_RUN"
    if control is not None:
        if control["status"] == "PASS" and same_outputs(
            control, {"native.pipeline.slim.charts"}
        ):
            historical_status = "PASS"
        else:
            historical_status = (
                "FAIL" if control["status"] == "FAIL" else "INCONCLUSIVE"
            )
    failed = receipt["status"] == "FAIL" or any(
        r["status"] == "FAIL" for r in steps.values()
    )
    if failed:
        status = "FAIL"
    elif pending:
        status = "INCONCLUSIVE"
    else:
        status = "PASS"

    # CPU-only requests have a scoped exit code. The complete comparison also
    # requires independent historical evidence. Never promote partial receipts.
    if historical_status != "PASS" and (
        control is not None or ("golden" in steps and native is not None)
    ):
        pending.append("historical native SLIM golden")
        if status == "PASS":
            status = "INCONCLUSIVE"
    full = status if set(CHECKS).issubset(steps) or failed else "INCONCLUSIVE"
    return {
        "status": status,
        "requested_steps": list(required),
        "outstanding": pending,
        "cpu": cpu_status,
        "candidate_comparison": candidate_status,
        "cuda": cuda_status,
        "historical_slim": historical_status,
        "full_comparison": full,
    }


def verify(reference, output, steps, historical_slim=False):
    required = CHECKS if steps is None else tuple(steps.split(","))
    if not set(required) <= set(CHECKS) or len(required) != len(set(required)):
        raise ValueError("unknown, empty or duplicate CLI check")
    if historical_slim:
        required = (*required, HISTORICAL)
    elif os.environ.get("WINDING_REQUIRE_FLATBOI") == "1":
        raise ValueError(
            "the historical comparison requires explicit --historical-slim"
        )
    sources = json.loads((ROOT / "provenance/sources.lock.json").read_text())["sources"]
    source = sources["cli"]
    reference_core = sources["cli_core"]["tree"]
    commit = source["commit"]
    if git(reference, "rev-parse", f"{commit}^{{tree}}") != source["tree"]:
        raise ValueError("CLI reference tree mismatch")
    head = git(ROOT, "rev-parse", "HEAD")
    tree = git(ROOT, "rev-parse", f"{head}:components/cli")
    core_tree = runpy.run_path(str(ROOT / "tools/repo/sources.py"))["core_tree"](
        ROOT, head
    )
    locked = json.loads((ROOT / "provenance/import.json").read_bytes())["active_trees"]
    if tree != locked["cli"] or core_tree != locked["core"]:
        raise ValueError("candidate CLI or core tree drift")
    if git(ROOT, "status", "--porcelain", "--", "components/cli", "components/core"):
        raise ValueError("science checkout contains uncommitted changes")
    if output.is_relative_to(ROOT) or output.is_relative_to(reference):
        raise ValueError("receipt directory must be outside both checkouts")
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "candidate"
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--local",
                "--shared",
                "--no-checkout",
                "--",
                reference,
                repo,
            ],
            check=True,
        )
        object_dir = git(
            ROOT, "rev-parse", "--path-format=absolute", "--git-path", "objects"
        )
        env = os.environ | {
            "GIT_ALTERNATE_OBJECT_DIRECTORIES": object_dir,
            "GIT_AUTHOR_NAME": "Sprezzatura validation",
            "GIT_COMMITTER_NAME": "Sprezzatura validation",
            "GIT_AUTHOR_EMAIL": "validation@localhost",
            "GIT_COMMITTER_EMAIL": "validation@localhost",
            "GIT_AUTHOR_DATE": git(ROOT, "show", "-s", "--format=%aI", head),
            "GIT_COMMITTER_DATE": git(ROOT, "show", "-s", "--format=%cI", head),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        exported = git(
            repo,
            "commit-tree",
            tree,
            "-p",
            commit,
            "-m",
            f"CLI tree from Sprezzatura {head}",
            env=env,
        )
        subprocess.run(
            ["git", "-C", repo, "checkout", "--quiet", "--detach", exported],
            env=env,
            check=True,
        )
        if git(repo, "rev-parse", "HEAD^{tree}", env=env) != tree:
            raise ValueError("temporary CLI tree mismatch")
        verifier = repo / "tools/verify.py"
        identity = {
            "monorepo": head,
            "candidate_tree": tree,
            "candidate_core_tree": core_tree,
            "reference_core_tree": reference_core,
            "temporary_cli_commit": exported,
            "baseline": commit,
            "verifier_sha256": hashlib.sha256(verifier.read_bytes()).hexdigest(),
        }
        (output / "source.json").write_text(json.dumps(identity, indent=2) + "\n")
        command = [
            sys.executable,
            str(verifier),
            "--reference-core-tree",
            reference_core,
            "--candidate-core-tree",
            core_tree,
            "--baseline",
            commit,
            "--receipt",
            str(output / "receipt.json"),
        ]
        if steps:
            command.extend(["--steps", steps])
        if historical_slim:
            command.append("--historical-slim")
        original = subprocess.run(command, cwd=repo, env=env, check=False).returncode
        receipt_path = output / "receipt.json"
        if not receipt_path.is_file():
            return original or 1
        receipt = json.loads(receipt_path.read_bytes())
        if receipt.get("reference_core_tree") != reference_core:
            raise ValueError("reference core tree mismatch")
        if receipt.get("candidate_core_tree") != core_tree:
            raise ValueError("candidate core tree mismatch")
        result = assess(receipt, required, exported, commit)
        (output / "assessment.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
        return original or {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[result["status"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="existing local CLI Git repository",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for receipts"
    )
    parser.add_argument("--steps", help="optional subset accepted by tools/verify.py")
    parser.add_argument(
        "--historical-slim",
        action="store_true",
        help="also require the historical CPU SLIM comparison",
    )
    args = parser.parse_args()
    sys.exit(
        verify(
            args.reference.resolve(strict=True),
            args.output.resolve(),
            args.steps,
            args.historical_slim,
        )
    )
