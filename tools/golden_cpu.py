"""Compare the nine CLI CPU products against the frozen P02 source trees."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
from importlib import metadata
from pathlib import Path

if __package__:
    from . import portable_cpu
    from .sources import ACTIVE, IMPORT, LOCK, cpu_cli_tree, current_trees, inspect
    from .verify_cli_import import CPU_OUTPUTS, ROOT, git, same_outputs
else:
    # The science interpreter uses -I, without the checkout on sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import portable_cpu
    from sources import ACTIVE, IMPORT, LOCK, cpu_cli_tree, current_trees, inspect
    from verify_cli_import import CPU_OUTPUTS, ROOT, git, same_outputs

RECORDED = ROOT / "docs/migration/evidence/20261212-cpu.json"
RECORDED_SHA256 = "9df97bee2b4c51bfa50fbb999e11522eaafefb84c584e893090a5dfb29105dec"
VERIFIER = ROOT / "components/cli/tools/verify.py"
# Reviewed CPU-only golden probe from #10 (c800023). Only the reviewed CPU paths are allowed.
VERIFIER_SHA256 = "6a902b7721ec4c85b761bb868bb63081fc1f8c4c282ddc846af1f052c3ebe83c"
SKYLAKEX_FLAGS = frozenset(
    ["avx", "avx2", "fma", "avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl"]
)


# The Linux run 49021877350 and the independent dispatch experiment in
# docs/migration/golden-cpu.md agree on these three UV digests.
HASWELL_UV = {
    "legacy.parameterize": "4186388e32f3e0a61c5af996fe117ec5cc61b855e8f84c0091e2d0718861892f",
    "matrix.lscm.patches": "e4091a8a45ed2334f82fa370c95be374d4d73d201701975e097ceea2852ad598",
    "native_sheet.mean_value_map": "056305f5f6de05dca180ba4d7de025fb79d4d9dd5bd9f2df7d57025f604799d8",
}


def replay_profile(cpuinfo: Path = Path("/proc/cpuinfo")) -> dict:
    """Select the recorded OpenBLAS kernels only on capable Linux x86-64 hosts."""
    try:
        records = cpuinfo.read_text().strip().split("\n\n")
    except OSError:
        records = []
    models = set()
    flags = set(SKYLAKEX_FLAGS) if records else set()
    for record in records:
        fields = {}
        for line in record.splitlines():
            name, _, value = line.partition(":")
            fields[name.strip()] = value.strip()
        models.add(fields.get("model name", "unknown"))
        flags.intersection_update(fields.get("flags", "").split())
    missing = sorted(SKYLAKEX_FLAGS - flags)
    return {
        "cpu_models": sorted(models),
        "missing_skylakex_flags": missing,
        "openblas_coretype": None if missing else "SkylakeX",
    }


def blas_wheels() -> dict:
    """Fingerprint bundled OpenBLAS objects outside the timed probes."""
    hashes = {}
    for package in ("numpy", "scipy"):
        dist = metadata.distribution(package)
        for file in dist.files or ():
            if file.match(f"{package}.libs/*openblas*.so*"):
                with dist.locate_file(file).open("rb") as stream:
                    hashes[str(file)] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
    return hashes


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
        "tools/portable_cpu.py",
        "fixtures/oracle/uv-2.1.1.json",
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


def measured_probe(script: Path, work: Path, env: dict) -> tuple[dict, dict]:
    argv = [sys.executable, "-I", "-B", script, "--probe", "golden", "--work", work]
    # wait4 attributes RSS to this PID. RUSAGE_CHILDREN would carry past peaks
    # across the three runs. A file avoids a full stdout pipe blocking wait4.
    with (
        tempfile.TemporaryFile(dir=work) as output,
        tempfile.TemporaryFile(dir=work) as errors,
    ):
        start = time.monotonic()
        with subprocess.Popen(
            argv, cwd=work, env=env, stdout=output, stderr=errors
        ) as process:
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
            elapsed = time.monotonic() - start
            errors.seek(0)
            cores = []
            for line in errors:
                message = line.decode(errors="replace")
                sys.stderr.write(message)
                if message.startswith("Core: "):
                    cores.append(message.removeprefix("Core: ").strip())
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, argv)
        output.seek(0)
        products = json.loads(output.read().strip().splitlines()[-1])
    rss = usage.ru_maxrss
    return products, {
        "wall_s": elapsed,
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "openblas_cores": cores,
    }


def _requirements(values: list[str]) -> list[str]:
    # Already pinned in the CPU lock. Do not publish paths or credentials
    # from direct references, including those in installed Requires-Dist.
    from packaging.requirements import InvalidRequirement, Requirement

    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError("expected an array of requirements")
    result = []
    for value in values:
        try:
            requirement = Requirement(value)
        except InvalidRequirement:
            raise ValueError("invalid dependency declaration") from None
        if requirement.url:
            requirement.url = (
                "sha256:" + hashlib.sha256(requirement.url.encode()).hexdigest()
            )
        result.append(str(requirement))
    return sorted(result)


def declared_dependencies(root: Path) -> dict:
    raw = (root / "pyproject.toml").read_bytes()
    manifest = tomllib.loads(raw.decode())
    project = manifest["project"]
    return {
        "pyproject_sha256": hashlib.sha256(raw).hexdigest(),
        "name": project["name"],
        "version": project["version"],
        "build": _requirements(manifest["build-system"]["requires"]),
        "base": _requirements(project["dependencies"]),
        "optional": {
            group: _requirements(values)
            for group, values in project.get("optional-dependencies", {}).items()
        },
    }


def dependency_graph(output: Path, declared: dict) -> dict:
    installed = sorted(
        (d.name, d.version, _requirements(d.requires or []))
        for d in metadata.distributions()
    )
    graph = {
        "declared": declared,
        "installed": [
            {"name": name, "version": version, "requires_dist": requires}
            for name, version, requires in installed
        ],
    }
    path = output / "dependencies.json"
    data = (json.dumps(graph, indent=2, sort_keys=True) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(data)
    return {
        "installed": [(name, version) for name, version, _ in installed],
        "dependency_graph": {
            "file": path.name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "distributions": len(installed),
            "requires_dist_entries": sum(len(reqs) for _, _, reqs in installed),
        },
    }


def probe(
    trees: dict,
    verifier: bytes,
    *,
    reference: dict | None,
    profile: dict | None = None,
    portable: bool = False,
) -> tuple[dict, dict, dict]:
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
        if profile is not None:
            env["OPENBLAS_VERBOSE"] = "2"
            if profile["openblas_coretype"]:
                env["OPENBLAS_CORETYPE"] = profile["openblas_coretype"]
        declarations = {
            "cli": declared_dependencies(cli),
            "core": declared_dependencies(src.parent),
        }
        products, metrics = measured_probe(script, work, env)
        if portable and "_resource_failures" not in products:
            uv_work = root / "uv"
            uv_work.mkdir()
            measurements, metrics["uv_probe"] = measured_probe(
                Path(portable_cpu.__file__).resolve(),
                uv_work,
                {**env, "HOME": str(uv_work), "TMPDIR": str(uv_work)},
            )
            metrics["uv"] = measurements
        return products, metrics, declarations


def recorded_products(identity: dict, *, portable: bool = False) -> dict:
    """Load the reviewed Linux receipt before importing any candidate sources."""
    data = RECORDED.read_bytes()
    if hashlib.sha256(data).hexdigest() != RECORDED_SHA256:
        raise ValueError("CPU reference receipt digest changed")
    record = json.loads(data)
    prior = record["golden"]
    if not portable and (
        sys.platform != "linux"
        or platform.machine() != record["platform"]["architecture"]
    ):
        raise ValueError("recorded CPU comparison requires Linux x86_64")
    for field in (
        "python",
        "campaign",
        "baseline",
        "current",
        "current_upstream",
        "verifier_sha256",
        "source_commits",
        "current_commits",
    ):
        if portable and field == "python":
            # Runtime patch versions are recorded with the portable measurement.
            # Exact replay still requires the original interpreter.
            continue
        if identity[field] != prior["source"][field]:
            raise ValueError(f"CPU reference changed: {field}")
    return prior["baseline"]


def compare(results: dict, failures: dict, expected: dict | None) -> dict:
    before, current, after = (
        results[role] for role in ("baseline", "current", "candidate")
    )
    identical = sorted(
        k
        for k in before.keys() & current.keys() & after.keys()
        if before[k] == current[k] == after[k]
    )
    differences = {}
    if expected is not None:
        for side, products in results.items():
            changed = sorted(
                k
                for k in expected.keys() | products.keys()
                if k not in expected or k not in products or products[k] != expected[k]
            )
            if changed:
                differences[side] = changed
    passed = (
        not failures
        and not differences
        and before.keys() == current.keys() == after.keys() == CPU_OUTPUTS
        and same_outputs({**results, "identical": identical}, CPU_OUTPUTS)
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "identical": identical,
        "recorded_receipt_sha256": RECORDED_SHA256 if expected is not None else None,
        "recorded_differences": differences,
    }


def ci_comparison(
    results: dict, failures: dict, expected: dict, profile: dict, measurements: dict
) -> dict:
    """Select one complete reference by dispatch, never by product values."""
    # Only the reference host requests SkylakeX. Let other CPUs select their
    # own kernels and require the measured dispatch to match the Haswell pin.
    skx = profile["openblas_coretype"] == "SkylakeX"
    core = "SkylakeX" if skx else "Haswell"
    reference = expected if skx else expected | HASWELL_UV
    verdict = compare(results, failures, reference)
    dispatch_ok = all(
        set(measurements[side]["openblas_cores"]) == {core}
        for side in ("baseline", "current", "candidate")
    )
    if not dispatch_ok:
        verdict["status"] = "FAIL"
    if not skx:
        verdict["recorded_receipt_sha256"] = None
    return {
        **verdict,
        "scope": "golden-cpu" if skx else "ci-haswell-cpu",
        "expected_dispatch": core,
        "dispatch_verified": dispatch_ok,
        "reference_products": reference,
        "source_receipt_sha256": RECORDED_SHA256,
    }


def verify(
    output: Path, *, recorded: bool = False, portable: bool = False, ci: bool = False
) -> int:
    if ci and (recorded or portable):
        raise ValueError("CI comparison requires its own output")
    if portable and recorded:
        raise ValueError("portable comparison cannot certify a recorded replay")
    output = output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("output must be outside the checkout")
    output.mkdir(parents=True, exist_ok=False)
    verifier = VERIFIER.read_bytes()
    if hashlib.sha256(verifier).hexdigest() != VERIFIER_SHA256:
        raise ValueError("CLI verifier differs from the reviewed CPU probe")
    identity = identities()
    if portable:
        expected = recorded_products(identity, portable=True)
        if expected.keys() != CPU_OUTPUTS:
            raise ValueError("invalid CPU reference inventory")
        products, metrics, declared = probe(
            identity["candidate"],
            verifier,
            reference=None,
            profile={"openblas_coretype": None},
            portable=True,
        )
        failures = products.pop("_resource_failures", {})
        verdict = (
            {"status": "FAIL", "resource_failures": failures}
            if failures
            else portable_cpu.evaluate(products, expected, metrics.pop("uv"))
        )
        receipt = {
            "scope": "portable-cpu",
            **verdict,
            "source": identity,
            "candidate": products,
            "reference_sha256": RECORDED_SHA256,
            "measurements": metrics,
            "shared_runtime": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "openblas_wheel_sha256": blas_wheels(),
                **dependency_graph(output, {"candidate": declared}),
            },
        }
        return write_receipt(output, receipt)
    expected = recorded_products(identity) if recorded or ci else None
    profile = replay_profile() if recorded or ci else None
    if ci and not profile["openblas_coretype"]:
        print(
            "CI requires Haswell dispatch and nine exact Haswell hashes. "
            "Historical SkylakeX replay remains separate.",
            file=sys.stderr,
        )
    elif profile is not None and not profile["openblas_coretype"]:
        print(
            "Recorded SkylakeX dispatch unavailable. Checking all nine pinned "
            "products with host dispatch. Missing CPU flags: "
            + ", ".join(profile["missing_skylakex_flags"]),
            file=sys.stderr,
        )
    results = {}
    failures = {}
    measurements = {}
    declared = {}
    for side, reference in (
        ("baseline", LOCK),
        ("current", ACTIVE),
        ("candidate", None),
    ):
        data, measurements[side], declared[side] = probe(
            identity[side], verifier, reference=reference, profile=profile
        )
        if "_resource_failures" in data:
            failures[side] = data.pop("_resource_failures")
        results[side] = data
    verdict = (
        ci_comparison(results, failures, expected, profile, measurements)
        if ci
        else {"scope": "golden-cpu", **compare(results, failures, expected)}
    )
    receipt = {
        **verdict,
        "source": identity,
        "shared_runtime": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "recorded_profile": profile,
            "openblas_wheel_sha256": blas_wheels() if recorded or ci else {},
            **dependency_graph(output, declared),
        },
        "measurements": measurements,
        "resource_failures": failures,
        **results,
    }
    return write_receipt(output, receipt)


def write_receipt(output: Path, receipt: dict) -> int:
    (output / "receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(receipt))
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--portable",
        action="store_true",
        help="compare the native CPU candidate with the pinned numerical UV references",
    )
    mode.add_argument(
        "--recorded",
        action="store_true",
        help="also require the pinned Linux CI product digests",
    )
    mode.add_argument(
        "--ci",
        action="store_true",
        help="require all nine exact hashes for the Linux CI dispatch profile",
    )
    args = parser.parse_args()
    raise SystemExit(
        verify(args.output, recorded=args.recorded, portable=args.portable, ci=args.ci)
    )
