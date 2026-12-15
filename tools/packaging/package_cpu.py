"""Assemble a private Linux pilot from a tested bare CPU profile."""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.packaging.build_image import ROOT, git, wheel_record


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assemble(build: Path, profile: Path, ct_sha256: str, output: Path) -> Path:
    """Bind the profile, installed wheel and exercised native files to one SHA."""
    if output.resolve().is_relative_to(ROOT):
        raise ValueError("choose an output directory outside the checkout")
    if git(
        "status",
        "--porcelain",
        "--",
        "CMakeLists.txt",
        "engine",
        "apps/native",
        "python/sprezzatura",
    ):
        raise ValueError("native and SDK build inputs must be clean")
    head = git("rev-parse", "HEAD").decode().strip()
    summary = (profile / "summary.json").read_bytes()
    receipt = json.loads(summary)
    bare = receipt.get("bare_runtime") or {}
    fixture = git("show", f"{head}:tests/fixtures/oracle/coupled.rows")
    if (
        os.environ.get("GITHUB_SHA", head) != head
        or receipt.get("candidate") != head
        or receipt.get("profile") != "sdk-cpu"
        or receipt.get("status") != "PASS"
        or bare.get("oracle", {}).get("status") != "PASS"
        or bare.get("case") != "coupled"
        or bare.get("blocks") != 3
        or bare.get("paused_at") != 2
        or bare.get("target") != 128
        or type(bare.get("iterations")) is not int
        or not 2 < bare["iterations"] <= 128
        or not all(
            isinstance(bare.get(key), str) and re.fullmatch("[0-9a-f]{64}", bare[key])
            for key in ("problem_sha256", "generation_sha256")
        )
        or bare.get("input_sha256") != sha(fixture)
        or bare.get("binary_sha256") != receipt.get("native_sha256")
    ):
        raise ValueError("require a passing standalone CPU profile for HEAD")

    tree = git("rev-parse", f"{head}:python/sprezzatura").decode().strip()
    version = tomllib.loads(git("show", tree + ":pyproject.toml").decode())["project"][
        "version"
    ]
    if receipt.get("version") != version:
        raise ValueError("SDK profile version differs from source")
    context = {}
    wheel = wheel_record(
        profile,
        context,
        {"sdk": receipt},
        "sdk",
        tree,
        version,
        folder=profile / "dist",
    )
    # Only copy the tested bytes. Keep native execution bits across artifact ZIPs.
    files = {
        "summary.json": summary,
        "coupled.rows": fixture,
        context["sdk"]["wheel"]: wheel,
    }
    for name, expected in (
        ("sprezzatura-native", receipt["native_sha256"]),
        ("libwf_solver.so", receipt["solver_library_sha256"]),
        ("libwf_ct.so", ct_sha256),
    ):
        data = (build / name).read_bytes()
        if not data or sha(data) != expected:
            raise ValueError(f"{name} differs from the tested build")
        files[name] = data
    files["SHA256SUMS"] = "".join(
        f"{sha(data)}  {name}\n" for name, data in files.items()
    ).encode()

    output.mkdir(parents=True, exist_ok=False)
    archive = output / f"sprezzatura-cpu-pilot-{head}.tar"
    with tarfile.open(archive, "x:") as stream:
        for name, data in files.items():
            item = tarfile.TarInfo(name)
            item.mode = 0o755 if name == "sprezzatura-native" else 0o644
            item.size = len(data)
            stream.addfile(item, io.BytesIO(data))
    return archive


def generation(session: Path) -> str:
    pointer = (session / "CURRENT").read_bytes()
    if not re.fullmatch(b"[0-9a-f]{64}", pointer):
        raise ValueError("invalid CPU checkpoint pointer")
    name = pointer.decode()
    if sha((session / name).read_bytes()) != name:
        raise ValueError("CPU checkpoint checksum mismatch")
    return name


def recover(root: Path, profile: dict) -> dict:
    """Exercise the freshly unpacked pilot on an independent stopped copy."""
    binary = root / "sprezzatura-native"
    bare = profile["bare_runtime"]
    env = {"PATH": os.defpath, "HOME": str(root), "PIP_CONFIG_FILE": os.devnull}

    def run(*command, status=0):
        result = subprocess.run(
            command, cwd=root, env=env, stdout=subprocess.PIPE, check=False
        )
        if result.returncode != status:
            raise RuntimeError(
                f"{command} exited {result.returncode}, expected {status}"
            )
        return result.stdout

    def native(action, *args, status=0):
        return run(
            binary, "--block-size", "4", action, "coupled.rows", *args, status=status
        )

    (wheel,) = root.glob("*.whl")
    scripts = root / "env/bin"
    run(sys.executable, "-I", "-m", "venv", "env")
    run(
        scripts / "python",
        "-I",
        "-m",
        "pip",
        "install",
        "--no-index",
        "--no-deps",
        "--no-cache-dir",
        wheel,
    )
    sdk = (scripts / "sprezzatura", "--executable", binary)
    doctor = json.loads(run(*sdk, "doctor", "--library", root / "libwf_solver.so"))
    plan = json.loads(native("plan"))
    if (
        doctor["binary_sha256"] != profile["native_sha256"]
        or doctor["shared_solver"] != "PASS"
        or plan["problem_sha256"] != bare["problem_sha256"]
        or plan != json.loads(run(*sdk, "--block-size", "4", "plan", "coupled.rows"))
    ):
        raise ValueError("packaged SDK and native CPU profile disagree")

    paused = native("solve", "stopped", "2")
    stopped = generation(root / "stopped")
    shutil.copytree(root / "stopped", root / "restored")
    if (
        json.loads(paused)["iterations"] != 2
        or generation(root / "restored") != stopped
        or native("verify", "restored", status=2) != paused
    ):
        raise ValueError("restored CPU checkpoint differs from the paused result")

    resumed = native("resume-to", "restored", "128")
    final = json.loads(resumed)
    if (
        final["converged"] is not True
        or final["iterations"] != bare["iterations"]
        or final["problem_sha256"] != bare["problem_sha256"]
        or native("verify", "restored") != resumed
        or native("solve", "continuous", "128") != resumed
        or generation(root / "restored") != bare["generation_sha256"]
        or generation(root / "continuous") != bare["generation_sha256"]
        or generation(root / "stopped") != stopped
        or native("verify", "stopped", status=2) != paused
    ):
        raise ValueError("CPU recovery differs from continuous solve or tested profile")
    return {
        "status": "PASS",
        "candidate": profile["candidate"],
        "binary_sha256": profile["native_sha256"],
        "wheel_sha256": sha(wheel.read_bytes()),
        "problem_sha256": final["problem_sha256"],
        "paused_at": bare["paused_at"],
        "paused_generation_sha256": stopped,
        "iterations": final["iterations"],
        "generation_sha256": bare["generation_sha256"],
        "report_sha256": sha(resumed),
        "relative_residual": final["relative_residual"],
        "physical_review": final["physical_review"],
    }


def rehearse(archive: Path) -> dict:
    """Run only on the trusted tar just created by assemble in this process."""
    data = archive.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(data)) as stream:
            stream.extractall(root, filter="data")
        subprocess.run(
            ["sha256sum", "--check", "--strict", "SHA256SUMS"],
            cwd=root,
            check=True,
            stdout=sys.stderr,
        )
        profile = json.loads((root / "summary.json").read_bytes())
        if profile["candidate"] != git("rev-parse", "HEAD").decode().strip():
            raise ValueError("packaged profile revision differs from HEAD")
        return recover(root, profile) | {"archive_sha256": sha(data)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--ct-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive = assemble(args.build, args.profile, args.ct_sha256, args.output)
    receipt = rehearse(archive)
    with (args.output / "recovery.json").open("x") as record:
        print(json.dumps(receipt, indent=2), file=record)
    print(json.dumps(receipt))
    print(f"{receipt['archive_sha256']}  {archive.name}")
