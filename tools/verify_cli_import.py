"""Run the CLI's Git-based verifier against a clean export of the monorepo CLI tree."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(repo, *args, env=None):
    return subprocess.check_output(
        ["git", "-C", repo, *args], text=True, env=env
    ).strip()


CHECKS = ("review", "flags", "golden", "e2e-demo", "e2e-native", "cross-version")


def assess(receipt, required, exported, baseline):
    if (
        receipt.get("head") != exported
        or receipt.get("baseline", {}).get("sha") != baseline
        or receipt.get("dirty") is not False
        or receipt["core"]["matches_pin"] is not True
    ):
        raise ValueError("unexpected CLI or core identity")
    steps = receipt["steps"]
    if set(steps) != set(required) or not steps:
        raise ValueError("incomplete CLI verification receipt")
    pending = [name for name, result in steps.items() if result["status"] != "PASS"]
    if "golden" in steps and "native.pipeline.slim.charts" not in steps["golden"].get(
        "identical", []
    ):
        pending.append("historical native SLIM golden")
    flags = steps.get("flags", {})
    if flags.get("approved_removals"):
        pending.append("review historical approved flags")
    if "e2e-native" in steps and steps["e2e-native"].get("backend") != "cuda-resident":
        pending.append("resident GPU SLIM execution")
    if receipt["status"] == "FAIL" or any(
        result["status"] == "FAIL" for result in steps.values()
    ):
        status = "FAIL"
    elif pending:
        status = "INCONCLUSIVE"
    else:
        status = "PASS"
    return {"status": status, "requested_steps": list(required), "outstanding": pending}


def verify(reference, output, steps):
    required = CHECKS if steps is None else tuple(steps.split(","))
    if not set(required) <= set(CHECKS) or len(required) != len(set(required)):
        raise ValueError("unknown, empty or duplicate CLI check")
    sources = json.loads((ROOT / "provenance/sources.lock.json").read_text())["sources"]
    source = sources["cli"]
    reference_core = sources["cli_core"]["tree"]
    commit = source["commit"]
    if git(reference, "rev-parse", f"{commit}^{{tree}}") != source["tree"]:
        raise ValueError("CLI reference tree mismatch")
    head = git(ROOT, "rev-parse", "HEAD")
    tree = git(ROOT, "rev-parse", f"{head}:components/cli")
    core_tree = git(ROOT, "rev-parse", f"{head}:components/core")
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
    args = parser.parse_args()
    sys.exit(
        verify(args.reference.resolve(strict=True), args.output.resolve(), args.steps)
    )
