"""Assemble a private Linux pilot from a tested bare CPU profile."""

import argparse
import hashlib
import io
import json
import os
import tarfile
import tomllib
from pathlib import Path

if __package__:
    from .build_image import ROOT, git, wheel_record
else:
    from build_image import ROOT, git, wheel_record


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
    fixture = git("show", f"{head}:fixtures/oracle/coupled.rows")
    if (
        os.environ.get("GITHUB_SHA", head) != head
        or receipt.get("candidate") != head
        or receipt.get("profile") != "sdk-cpu"
        or receipt.get("status") != "PASS"
        or bare.get("oracle", {}).get("status") != "PASS"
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--ct-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive = assemble(args.build, args.profile, args.ct_sha256, args.output)
    print(f"{sha(archive.read_bytes())}  {archive.name}")
