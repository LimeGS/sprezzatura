"""Rebuild and exercise the installed minimal CPU SDK without a package index."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = "python/sprezzatura"
FIXTURES = ROOT / "tests/fixtures/oracle"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def contents(sdist):
    """Fingerprint extracted files independent of gzip and tar timestamps."""
    files = {}
    with tarfile.open(sdist) as archive:
        for item in archive:
            if item.isdir():
                continue
            if not item.isfile() or item.name in files:
                raise ValueError(f"unexpected sdist member {item.name}")
            with archive.extractfile(item) as stream:
                files[item.name] = (
                    item.mode,
                    hashlib.file_digest(stream, "sha256").hexdigest(),
                )
    if not files:
        raise ValueError("empty sdist")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def compare(first, second):
    for pattern, fingerprint in [("*.whl", sha), ("*.tar.gz", contents)]:
        (a,) = first.glob(pattern)
        (b,) = second.glob(pattern)
        if a.name != b.name or fingerprint(a) != fingerprint(b):
            raise ValueError(f"non-reproducible {a.name}")
    return {
        p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in first.iterdir()
    }


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


def rebuild(temp, dist, tree, epoch):
    source = subprocess.check_output(["git", "archive", tree], cwd=ROOT)
    durations = []
    for index, target in enumerate((dist, temp / "repeat")):
        project = temp / f"source-{index}"
        with tarfile.open(fileobj=io.BytesIO(source)) as archive:
            archive.extractall(project, filter="data")
        manifest = tomllib.loads((project / "pyproject.toml").read_text())["project"]
        if manifest.get("dependencies") or manifest["name"] != "sprezzatura":
            raise ValueError("expected a dependency-free sprezzatura base package")
        start = time.monotonic()
        subprocess.run(
            [sys.executable, "-m", "build", "--no-isolation", "--outdir", target],
            env=dict(os.environ, SOURCE_DATE_EPOCH=epoch, PIP_NO_INDEX="1"),
            cwd=project,
            stdout=sys.stderr,
            check=True,
        )
        durations.append(time.monotonic() - start)
    return {
        "artifacts": compare(dist, temp / "repeat"),
        "sdist_contents_sha256": contents(next(dist.glob("*.tar.gz"))),
        "build_s": durations,
        "version": manifest["version"],
    }


# Run in the new venv before importing distribution metadata to measure SDK startup.
PROBE = """
import resource, sys, time
start = time.perf_counter()
import sprezzatura
elapsed = time.perf_counter() - start
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
import json
from pathlib import Path
from importlib import metadata
sdk = metadata.distribution("sprezzatura")
if not Path(sprezzatura.__file__).resolve().is_relative_to(sys.prefix):
    raise RuntimeError("SDK imported outside the new environment")
if not Path(sprezzatura.__file__).with_name("py.typed").is_file():
    raise RuntimeError("missing SDK type marker")
print(json.dumps({
    "import_s": elapsed,
    "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    "version": sdk.version,
    "requires": sdk.requires or [],
    "extras": sdk.metadata.get_all("Provides-Extra", []),
    "bytes": sum(sdk.locate_file(f).stat().st_size for f in sdk.files),
    "packages": sorted(d.name for d in metadata.distributions()),
}))
"""


def check_installed(probe, version, bootstrap):
    if probe["packages"] != sorted([*bootstrap, "sprezzatura"]):
        raise ValueError("unexpected installed runtime packages")
    if probe["version"] != version:
        raise ValueError("installed SDK version mismatch")
    for requirement in probe["requires"]:
        # packaging belongs to the build frontend only. The venv runs without it.
        from packaging.requirements import Requirement

        marker = Requirement(requirement).marker
        if not marker or "extra" not in str(marker) or marker.evaluate({"extra": ""}):
            raise ValueError(f"unexpected SDK requirement {requirement}")


def _runtime_path(temp, isolated_path):
    """Expose only the selected Docker CLI to the isolated parity check."""
    docker = shutil.which("docker")
    if docker is None:
        raise ValueError("Docker is required for the bare runtime comparison")
    tools = temp / "runtime-tools"
    tools.mkdir(mode=0o700)
    (tools / "docker").symlink_to(Path(docker).absolute())
    return os.pathsep.join([str(tools), isolated_path])


def installed(temp, wheel, version, native, *, bare_runtime=False):
    venv = temp / "env"
    scripts = venv / "bin"
    python = scripts / "python"
    cli = scripts / "sprezzatura-sdk"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "PIP_", "VIRTUAL_ENV"))
    }
    env.update(
        PATH=os.pathsep.join([str(scripts), str(native.parent), os.defpath]),
        PIP_CONFIG_FILE=os.devnull,
        PIP_NO_INDEX="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PYTHONDONTWRITEBYTECODE="1",
    )

    def run(*argv, capture=False):
        result = subprocess.run(
            argv,
            check=False,
            cwd=temp,
            env=env,
            text=True,
            stdout=subprocess.PIPE if capture else sys.stderr,
            stderr=subprocess.PIPE if capture else None,
        )

        if result.returncode and capture:
            print(result.stderr, file=sys.stderr)
        result.check_returncode()
        return result

    run(sys.executable, "-I", "-m", "venv", venv)
    pip = [python, "-I", "-m", "pip"]
    bootstrap = json.loads(run(*pip, "list", "--format=json", capture=True).stdout)
    start = time.monotonic()
    run(
        *pip,
        "install",
        "--no-index",
        "--no-deps",
        "--no-cache-dir",
        "--no-compile",
        f"{wheel}[solver]",
    )
    install_s = time.monotonic() - start
    if (scripts / "sprezzatura").exists():
        raise RuntimeError("SDK shadows the native workflow executable")
    run(*pip, "check")
    measurements = []
    for _ in range(2):
        probe = json.loads(run(python, "-I", "-B", "-c", PROBE, capture=True).stdout)
        if not {"solver", "arrays", "sparse"}.issubset(probe["extras"]):
            raise ValueError("missing solver or array adapter extra")
        check_installed(probe, version, [d["name"] for d in bootstrap])
        start = time.monotonic()
        help_text = run(cli, "--help", capture=True).stdout
        help_s = time.monotonic() - start
        start = time.monotonic()
        plan = json.loads(
            run(cli, "plan", FIXTURES / "coupled.rows", capture=True).stdout
        )
        plan_s = time.monotonic() - start
        if "plan" not in help_text or plan["backend"] != "cpu" or plan["nodes"] != 12:
            raise ValueError("unexpected installed CLI output")
        measurements.append(
            {
                "import_s": probe.pop("import_s"),
                "peak_rss_bytes": probe.pop("peak_rss_bytes"),
                "help_s": help_s,
                "plan_s": plan_s,
            }
        )
    start = time.monotonic()
    result = run(
        python,
        "-I",
        ROOT / "python/sprezzatura/tests/sdk_integration.py",
        FIXTURES,
        capture=True,
    )
    binding = os.environ.get("WF_SOLVER_LIBRARY")
    if binding:
        env["WF_SOLVER_LIBRARY"] = str(Path(binding).resolve(strict=True))
        run(python, "-I", ROOT / "python/sprezzatura/tests/solver_binding.py")
    integration_s = time.monotonic() - start
    print(result.stderr, file=sys.stderr)
    count = re.search(r"Ran ([1-9]\d*) tests? in ", result.stderr)
    if not count or not result.stderr.rstrip().endswith("\nOK"):
        raise ValueError("SDK integration suite incomplete")
    parity = None
    if bare_runtime:
        subprocess.run(
            ["bash", ROOT / "tools/oracles/run.sh", "oracle", "--case", "coupled"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        env["PATH"] = _runtime_path(temp, env["PATH"])
        parity = json.loads(
            run(
                python,
                "-I",
                ROOT / "python/sprezzatura/tests/runtime_parity.py",
                native,
                capture=True,
            ).stdout
        )
        if (
            parity["binary_sha256"] != sha(native)
            or parity["oracle"]["status"] != "PASS"
        ):
            raise ValueError("invalid standalone CPU receipt")
    return {
        "bare_runtime": parity,
        "installed": probe,
        "bootstrap": bootstrap,
        "install_s": install_s,
        "measurements": measurements,
        "tests": int(count[1]),
        "integration_s": integration_s,
        "solver_library_sha256": sha(Path(binding)) if binding else None,
    }


def profile(output, *, bare_runtime=False):
    if output.is_relative_to(ROOT):
        raise ValueError("choose an output directory outside the checkout")
    output.mkdir(parents=True, exist_ok=False)
    if git("status", "--porcelain", "--", SOURCE):
        raise ValueError("uncommitted SDK source")
    executable = shutil.which("sprezzatura-native")
    if not executable:
        raise ValueError("install sprezzatura-native on PATH")
    native = Path(executable).absolute()
    head = git("rev-parse", "HEAD")
    tree = git("rev-parse", f"{head}:{SOURCE}")
    epoch = git("log", "-1", "--format=%ct", head, "--", SOURCE)
    data = {
        "profile": "sdk-cpu",
        "candidate": head,
        "source_tree": tree,
        "source_date_epoch": int(epoch),
        "native_sha256": sha(native),
        "native_bytes": native.stat().st_size,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "tools": {p: metadata.version(p) for p in ("build", "setuptools", "wheel")},
    }
    dist = output / "dist"
    with tempfile.TemporaryDirectory() as td:
        temp = Path(td)
        data.update(rebuild(temp, dist, tree, epoch))
        data.update(
            installed(
                temp,
                next(dist.glob("*.whl")),
                data["version"],
                native,
                bare_runtime=bare_runtime,
            )
        )
    if sha(native) != data["native_sha256"] or git("rev-parse", "HEAD") != head:
        raise ValueError("changed source revision or native binary")
    return data | {"status": "PASS"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bare-runtime",
        action="store_true",
        help="compare a Docker scratch run with the installed SDK on Ubuntu x86-64",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        receipt = profile(output, bare_runtime=args.bare_runtime)
    except subprocess.CalledProcessError as error:
        if error.stderr:
            print(error.stderr, file=sys.stderr)
        raise
    text = json.dumps(receipt, indent=2) + "\n"
    (output / "summary.json").write_text(text)
    print(text, end="")
