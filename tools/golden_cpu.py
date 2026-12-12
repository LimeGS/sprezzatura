"""Compare the nine CLI CPU products against the frozen P02 source trees."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

# The installed science interpreter runs with -I, without the checkout on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import ACTIVE, IMPORT, LOCK, cpu_cli_tree, current_trees, inspect
from verify_cli_import import CPU_OUTPUTS, ROOT, git, same_outputs

VERIFIER = ROOT / "components/cli/tools/verify.py"
# Reviewed CPU-only golden probe from #10 (c800023). Only the reviewed CPU paths are allowed.
VERIFIER_SHA256 = "6a902b7721ec4c85b761bb868bb63081fc1f8c4c282ddc846af1f052c3ebe83c"


def identities() -> dict:
    head = git(ROOT, "rev-parse", "HEAD")
    snapshot = IMPORT["snapshot_tree"]
    sources = LOCK["sources"]
    if git(
        ROOT,
        "status",
        "--porcelain",
        "--",
        "components/cli",
        "components/core",
        "provenance",
        "tools/golden_cpu.py",
        "tools/sources.py",
        "tools/verify_cli_import.py",
    ):
        raise ValueError("uncommitted science, provenance or verification changes")
    baseline = {}
    candidate = {}
    for name, source in (("cli", "cli"), ("core", "cli_core")):
        path = f"components/{name}"
        tree = git(ROOT, "rev-parse", "--verify", f"{snapshot}:{path}")
        if tree != sources[source]["tree"]:
            raise ValueError(f"frozen {name} tree does not match {source}")
        baseline[name] = tree
        tree = git(ROOT, "rev-parse", "--verify", f"{head}:{path}")
        if tree != IMPORT["active_trees"][name]:
            raise ValueError(f"candidate {name} tree drift")
        candidate[name] = tree
    current = current_trees()
    historical_cli = baseline["cli"]
    baseline["cli"] = cpu_cli_tree(historical_cli)
    return {
        "campaign": ACTIVE["campaign"],
        "historical_cli_tree": historical_cli,
        "current_commits": {
            key: ACTIVE["sources"][key]["commit"] for key in ("cli", "cli_core")
        },
        "current": {k: v["tree"] for k, v in current["probe"].items()},
        "current_upstream": current["upstream"],
        "probe_inventory": current["probe"],
        "upstream_hash_only": ACTIVE["upstream_hash_only"],
        "monorepo": head,
        "snapshot_tree": snapshot,
        "source_commits": {
            name: sources[name]["commit"] for name in ("cli", "cli_core")
        },
        "baseline": baseline,
        "candidate": candidate,
        "verifier_sha256": VERIFIER_SHA256,
        "python": sys.version.split()[0],
    }


def export_tree(root: Path, name: str, tree: str, *, reference: dict | None) -> Path:
    target = root / name
    target.mkdir()
    with subprocess.Popen(
        ["git", "archive", tree], cwd=ROOT, stdout=subprocess.PIPE
    ) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            archive.extractall(target, filter="data")
        if proc.wait():
            raise ValueError(f"{name} export failed")
    source = "cli_core" if name == "core" else "cli"
    count = (
        reference["sources"][source]["files"]
        if reference
        else IMPORT["active_file_counts"][name]
    )
    if reference and name == "cli":
        count -= 2
    if reference is ACTIVE:
        # The CLI-pinned Core does not contain the author map.
        count -= sum(
            p.startswith(f"components/{name}/")
            and not (name == "core" and p.endswith("/.mailmap"))
            for p in ACTIVE["upstream_hash_only"]
        )
    for path, mode, *_ in inspect(ROOT, target, tree, count):
        (target / path).chmod(0o555 if mode == "100755" else 0o444)
    return target


def probe(trees: dict, verifier: bytes, *, reference: dict | None) -> dict:
    # Dispose of the entire reference export before the candidate process starts.
    with tempfile.TemporaryDirectory(prefix="golden-cpu-") as directory:
        root = Path(directory)
        cli = export_tree(root, "cli", trees["cli"], reference=reference)
        src = export_tree(root, "core", trees["core"], reference=reference) / "src"
        if reference:
            pin = json.loads((cli / "provenance/core.json").read_bytes())
            if pin["revision"] != reference["sources"]["cli_core"]["commit"]:
                raise ValueError("unexpected reference core revision")
            for name, expected in pin["source_sha256"].items():
                if hashlib.sha256((src / name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"reference core pin mismatch for {name}")

        script = root / "verify.py"
        script.write_bytes(verifier)
        script.chmod(0o444)
        work = root / "work"
        work.mkdir()
        # verify.py explicitly prepends these paths for --probe even in isolated mode.
        env = {
            "PATH": os.environ["PATH"],
            "PYTHONPATH": os.pathsep.join(map(str, (cli / "src", src, cli / "tests"))),
            "HOME": str(work),
            "TMPDIR": str(work),
            "WINDING_FLATBOI_OFFLINE": "1",
            "WINDING_SLIM_BACKEND": "cuda",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        if "LD_LIBRARY_PATH" in os.environ:
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        output = subprocess.check_output(
            [sys.executable, "-I", "-B", script, "--probe", "golden", "--work", work],
            cwd=work,
            env=env,
            text=True,
        )
        return json.loads(output.strip().splitlines()[-1])


def verify(output: Path) -> int:
    output = output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("output must be outside the checkout")
    output.mkdir(parents=True, exist_ok=False)
    verifier = VERIFIER.read_bytes()
    if hashlib.sha256(verifier).hexdigest() != VERIFIER_SHA256:
        raise ValueError("CLI verifier differs from the reviewed CPU probe")
    identity = identities()
    results = {}
    failures = {}
    for side, reference in (
        ("baseline", LOCK),
        ("current", ACTIVE),
        ("candidate", None),
    ):
        data = probe(identity[side], verifier, reference=reference)
        if "_resource_failures" in data:
            failures[side] = data.pop("_resource_failures")
        results[side] = data
    before, after = results["baseline"], results["candidate"]
    results["identical"] = sorted(
        k
        for k in before.keys() & after.keys() & results["current"].keys()
        if before[k] == results["current"][k] == after[k]
    )
    passed = (
        not failures
        and before.keys() == results["current"].keys() == after.keys() == CPU_OUTPUTS
        and same_outputs(results, CPU_OUTPUTS)
    )
    receipt = {
        "scope": "golden-cpu",
        "status": "PASS" if passed else "FAIL",
        "source": identity,
        "resource_failures": failures,
        **results,
    }
    (output / "receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(receipt))
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    raise SystemExit(verify(parser.parse_args().output))
