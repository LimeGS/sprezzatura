"""Candidate image identity checks, with Docker and Git as the only simulated processes."""

import hashlib
import json
import subprocess
import zipfile

import pytest
from studio_contracts import candidate, freeze

REV = "a" * 40
TAG = f"sprezzatura-cli:cuda-{REV}-native"
IMAGE = "sha256:" + "b" * 64
REGISTRY = "registry.example/cli@sha256:" + "c" * 64


@pytest.mark.parametrize(
    "case",
    [
        "tag",
        "digest",
        "standard",
        "source",
        "revision",
        "tag_revision",
        "parser",
        "operations",
        "verifier",
        "profile",
        "hash",
        "files",
        "binary",
        "status",
        "partial",
        "suffix",
        "registry",
        "platform",
    ],
)
def test_native_capture(tmp_path, monkeypatch, case):
    monkeypatch.chdir(tmp_path)
    studio = tmp_path / "studio"
    studio.mkdir()
    monkeypatch.chdir(studio)
    profile = tmp_path / ("custom" if case == "digest" else "profiles")
    (profile / "dist").mkdir(parents=True)
    project = tmp_path / "python/sprezzatura"
    project.mkdir(parents=True)
    (project / "pyproject.toml").write_text('[project]\nversion = "1.0"')
    verifier = tmp_path / "deploy/native/verify_native.py"
    verifier.parent.mkdir(parents=True)
    verifier.write_text("verifier")
    wheel = profile / "dist/sprezzatura-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("sprezzatura/prepared.py", b"source")
    digest = freeze._file_sha(wheel)
    sdk = {
        "distribution": "sprezzatura",
        "version": "1.0",
        "wheel": wheel.name,
        "source_tree": REV,
        "sha256": digest,
        "files": {"sprezzatura/prepared.py": hashlib.sha256(b"source").hexdigest()},
    }
    summary = {
        "candidate": REV,
        "profile": "sdk-cpu",
        "status": "PASS",
        "source_tree": REV,
        "version": "1.0",
        "artifacts": {wheel.name: {"sha256": digest}},
    }
    sources = {key: REV for key in ("CMakeLists.txt", "engine", "apps/native", "deploy/native")}
    science = {"revision": REV, "variant": "cuda", "native_sources": sources, "sdk": sdk}
    native = {
        "revision": REV,
        "native_sources": sources,
        "sdk_sha256": digest,
        "binary_sha256": "d" * 64,
        "status": "PASS",
    }
    info = {"Id": IMAGE, "RepoDigests": [REGISTRY], "Os": "linux", "Architecture": "amd64"}
    image = TAG
    measured = freeze._file_sha(verifier)
    if case in ("digest", "registry"):
        image = REGISTRY
        if case == "registry":
            info["RepoDigests"] = []
    elif case == "source":
        sources["engine"] = "0" * 40
    elif case == "revision":
        native["revision"] = "0" * 40
    elif case == "tag_revision":
        image = TAG.replace(REV, "0" * 40)
    elif case == "verifier":
        measured = "0" * 64
    elif case == "profile":
        summary["candidate"] = "0" * 40
    elif case == "hash":
        sdk["sha256"] = "0" * 64
    elif case == "files":
        sdk["files"] = {}
    elif case == "binary":
        native["binary_sha256"] = "0" * 64
    elif case == "status":
        native["status"] = "FAIL"
    elif case == "partial":
        del science["sdk"]
    elif case in ("suffix", "standard"):
        del science["sdk"], science["native_sources"]
        if case == "standard":
            image = TAG.removesuffix("-native")
    elif case == "platform":
        info["Architecture"] = "arm64"
    (profile / "summary.json").write_text(json.dumps(summary))

    calls = []

    def output(argv, **kwargs):
        if argv[0] == "git":
            return "" if argv[1] == "status" else REV
        if argv[:3] == ["docker", "image", "inspect"]:
            assert argv[3] == image
            return json.dumps([info])
        assert argv[:5] == ["docker", "run", "--rm", "--network", "none"]
        assert argv[7] == IMAGE
        calls.append(argv)
        if argv[6] == "/usr/bin/sha256sum":
            assert argv[8:] == [candidate.NATIVE_CHECK, candidate.NATIVE_BINARY]
            return f"{measured}  {candidate.NATIVE_CHECK}\n{'d' * 64}  {candidate.NATIVE_BINARY}\n"
        assert argv[6] == freeze.IMAGE_PYTHON and argv[8] == "-I"
        return json.dumps(native if argv[9] == candidate.NATIVE_CHECK else science)

    monkeypatch.setattr(subprocess, "check_output", output)
    monkeypatch.setattr(candidate, "check_inputs", lambda *_: None)
    monkeypatch.setattr(freeze, "capture_contract", lambda *_: ({}, {}))
    matrix = tmp_path / "docs/migration/compatibility.csv"
    matrix.parent.mkdir(parents=True)
    matrix.write_text("operation_id,host_digest\nwf.run,reviewed\n")
    snapshot = {
        "runtime_identity": {},
        "contract_digest": "other" if case == "parser" else "reviewed",
        "operations": [{"operation_id": "wf.plan" if case == "operations" else "wf.run"}],
    }
    monkeypatch.setattr(candidate, "build_snapshot", lambda *_: snapshot)
    dist = tmp_path / "distributions"
    if case in ("tag", "digest"):
        result = candidate.capture_image(image, dist, profile if case == "digest" else None)
        identity = result["runtime_identity"]
        assert identity["sdk"]["sha256"] == digest
        assert identity["native"] == native
        assert identity["sdk_inventory_sha256"] == candidate.sdk_inventory(science["sdk"])
        assert len(calls) == 3
    elif case in ("parser", "operations"):
        with pytest.raises(ValueError, match="host operation matrix"):
            candidate.capture_image(image, dist)
    elif case == "standard":
        assert "native" not in candidate.capture_image(image, dist)["runtime_identity"]
        assert len(calls) == 1
    else:
        with pytest.raises(ValueError, match="native|CLI image|SDK"):
            candidate.capture_image(image, dist)


def test_preview_rechecks_actual_image_with_native_profile(tmp_path, monkeypatch):
    from copy import deepcopy

    from studio_contracts import preview_identity

    payload = {k: k for k in ("distribution", "source_tree", "wheel", "sha256", "version")}
    science = {
        "cli": payload.copy(),
        "core": payload.copy(),
        "sdk": {**payload, "files": {"sprezzatura/prepared.py": "e" * 64, "sprezzatura/cli.py": "d" * 64}},
        "variant": "cuda",
        "revision": REV,
        "native_sources": {"engine": "1" * 40},
    }
    verifier = tmp_path / "verify_native.py"
    verifier.write_text("measured")
    path = tmp_path / "science.json"
    receipt = {
        "status": "PASS",
        "revision": REV,
        "native_sources": science["native_sources"],
        "sdk_sha256": "sha256",
        "binary_sha256": "a" * 64,
    }
    lock = {
        **{k: v for k, v in science.items() if k != "native_sources"},
        "native": receipt,
        "native_verifier_sha256": freeze._file_sha(verifier),
        "sdk_inventory_sha256": preview_identity.sdk_inventory(science["sdk"]),
    }
    observed = receipt.copy()
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: json.dumps(observed))
    path.write_text(json.dumps(science))
    preview_identity.verify(lock, path)
    for change in ("cpu", "missing", "sdk", "source"):
        wrong = deepcopy(science)
        if change == "cpu":
            wrong["variant"] = "cpu"
        elif change == "missing":
            wrong.pop("sdk")
            wrong.pop("native_sources")
        elif change == "sdk":
            wrong["sdk"]["sha256"] = "bad"
        else:
            wrong["native_sources"]["engine"] = "bad"
        path.write_text(json.dumps(wrong))
        with pytest.raises(ValueError, match="preview"):
            preview_identity.verify(lock, path)
    path.write_text(json.dumps(science))
    for module in ("sprezzatura/cli.py", "sprezzatura/prepared.py"):
        incomplete = deepcopy(science)
        del incomplete["sdk"]["files"][module]
        path.write_text(json.dumps(incomplete))
        with pytest.raises(ValueError, match="SDK inventory"):
            preview_identity.verify(lock, path)
    path.write_text(json.dumps(science))
    observed["binary_sha256"] = "bad"
    with pytest.raises(ValueError, match="receipt"):
        preview_identity.verify(lock, path)
    verifier.write_text("changed")
    with pytest.raises(ValueError, match="native identity"):
        preview_identity.verify(lock, path)
