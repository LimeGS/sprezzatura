"""Candidate image identity checks, with Docker and Git as the only simulated processes."""

import hashlib
import json
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest
from studio_contracts import candidate, freeze, preview_identity, snapshot
from studio_worker import launcher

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
    verifier = tmp_path / "deploy/native" / preview_identity.LEGACY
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
        historical = f"/opt/runtime-provenance/{preview_identity.LEGACY}"
        if argv[6] == "/usr/bin/sha256sum":
            assert argv[8:] == [historical, candidate.NATIVE_BINARY]
            return f"{measured}  {historical}\n{'d' * 64}  {candidate.NATIVE_BINARY}\n"
        assert argv[6] == freeze.IMAGE_PYTHON
        if argv[9] == historical:
            assert argv[8:] == ["-IB", historical, "/opt/runtime-provenance"]
            return json.dumps(native)
        assert argv[8:] == ["-I", "/opt/runtime-provenance/docker/verify-science.py", candidate.PROVENANCE]
        return json.dumps(science)

    monkeypatch.setattr(subprocess, "check_output", output)
    monkeypatch.setattr(candidate, "check_inputs", lambda *_: None)
    monkeypatch.setattr(freeze, "capture_contract", lambda *_: ({}, {}))
    matrix = tmp_path / "records/compatibility.csv"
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

    payload = {k: k for k in ("distribution", "source_tree", "wheel", "sha256", "version")}
    science = {
        "cli": payload.copy(),
        "core": payload.copy(),
        "sdk": {**payload, "files": {"sprezzatura/prepared.py": "e" * 64, "sprezzatura/cli.py": "d" * 64}},
        "variant": "cuda",
        "revision": REV,
        "native_sources": {"engine": "1" * 40},
    }
    verifier = tmp_path / preview_identity.LEGACY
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


def test_sdk_image_matches_staged_wheel_and_both_verifiers(tmp_path, monkeypatch):
    """Use the real Git inputs and staging scripts. Simulate only Docker and the installed SDK."""
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(repo / "studio")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tree = subprocess.check_output(["git", "rev-parse", "HEAD:python/sprezzatura"], text=True).strip()
    version = tomllib.loads((repo / "python/sprezzatura/pyproject.toml").read_text())["project"]["version"]
    packages = tmp_path / "packages"
    profile = tmp_path / "profiles"
    (packages / "sdk").mkdir(parents=True)
    (profile / "dist").mkdir(parents=True)
    wheel = packages / "sdk" / f"sprezzatura-{version}-py3-none-any.whl"
    metadata = tmp_path / "METADATA"
    metadata.write_text(f"Name: sprezzatura\nVersion: {version}\n")
    subprocess.run(
        [
            "git",
            "archive",
            "--format=zip",
            f"--prefix=sprezzatura-{version}.dist-info/",
            f"--add-file={metadata}",
            "--prefix=",
            f"--output={wheel}",
            f"{tree}:src",
        ],
        cwd=repo,
        check=True,
    )
    (profile / "dist" / wheel.name).write_bytes(wheel.read_bytes())
    digest = freeze._file_sha(wheel)
    record = {"source_tree": tree, "artifacts": {wheel.name: {"sha256": digest}}}
    (packages / "packages.json").write_text(json.dumps({"sdk": record}))
    (packages / "science.txt").write_text(f"./sdk/{wheel.name} --hash=sha256:{digest}\n")
    (profile / "summary.json").write_text(
        json.dumps(
            {
                **record,
                "candidate": head,
                "version": version,
                "profile": "sdk-cpu",
                "status": "PASS",
            }
        )
    )
    context = tmp_path / "context"
    subprocess.run(["bash", "tools/packaging/build_image.sh", packages, "--stage-only", context], cwd=repo, check=True)
    root = context / "candidate"
    science = json.loads((root / "science.json").read_bytes())
    receipt = dict(
        status="PASS",
        revision=head,
        native_sources=science["native_sources"],
        sdk_sha256=digest,
        binary_sha256="d" * 64,
    )
    check_output = subprocess.check_output
    runs = []

    def output(argv, **kwargs):
        if argv[0] == "git":
            return check_output(argv, **kwargs)
        if argv[:3] == ["docker", "image", "inspect"]:
            assert argv[3] == REGISTRY
            return json.dumps([dict(Id=IMAGE, Os="linux", Architecture="amd64", RepoDigests=[REGISTRY])])
        if argv[0] == sys.executable:
            assert argv[1:] == ["-IB", str(root / "verify_runtime.py"), str(root)]
        else:
            assert argv[:6] == ["docker", "run", "--rm", "--network", "none", "--entrypoint"]
            assert argv[7] == IMAGE
            if argv[6] == "/bin/cat":
                return (root / Path(argv[8]).name).read_bytes()
            if argv[6] == "/usr/bin/sha256sum":
                assert argv[8:] == [
                    f"{candidate.RUNTIME}/verify_native.sh",
                    f"{candidate.RUNTIME}/verify_runtime.py",
                    candidate.NATIVE_BINARY,
                ]
                return (
                    "".join(f"{freeze._file_sha(root / Path(name).name)}  {name}\n" for name in argv[8:-1])
                    + f"{'d' * 64}  {argv[-1]}\n"
                )
            assert argv[6] == freeze.IMAGE_PYTHON
            assert argv[8:] == ["-IB", f"{candidate.RUNTIME}/verify_runtime.py", candidate.RUNTIME]
        runs.append(argv)
        return json.dumps(receipt)

    monkeypatch.setattr(subprocess, "check_output", output)
    lock = candidate.capture_sdk_image(REGISTRY, packages)
    assert lock["native"] == receipt and lock["variant"] == "cpu"
    assert preview_identity.verifier_pins(lock) == science["verifiers"]
    assert "cli" not in lock and "core" not in lock
    preview_identity.verify(lock, root / "science.json")
    assert len(runs) == 2
    for name in ("verify_native.sh", "verify_runtime.py"):
        path = root / name
        saved = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="verifier or binary"):
            candidate._native_identity(science, IMAGE, profile, repo)
        with pytest.raises(ValueError, match="native identity"):
            preview_identity.verify(lock, root / "science.json")
        path.write_bytes(saved)
    (root / "science.txt").write_text("-r other.txt\n")
    with pytest.raises(ValueError, match="SDK pin"):
        preview_identity.verify(lock, root / "science.json")
    with pytest.raises(ValueError, match="verified staging context"):
        candidate.capture_sdk_image(REGISTRY, packages)
    with pytest.raises(ValueError, match="CUDA"):
        candidate.check_inputs(science, packages, repo)
    assert len(runs) == 2


@pytest.mark.parametrize("historical", [False, True])
def test_worker_rechecks_pins_before_dispatch(tmp_path, monkeypatch, historical):
    monkeypatch.chdir(tmp_path)
    checks = ["verify_native.sh", "verify_runtime.py"] if not historical else [preview_identity.LEGACY]
    for name in checks:
        (tmp_path / name).write_text(name)
    pins = {name: freeze._file_sha(tmp_path / name) for name in checks}
    sdk = {"sha256": "a" * 64, "files": {"sprezzatura/prepared.py": "e" * 64}}
    science = {"sdk": sdk, "variant": "cuda", "revision": REV, "native_sources": {"engine": REV}}
    if not historical:
        science["verifiers"] = pins
    (tmp_path / "science.json").write_text(json.dumps(science))
    config = tmp_path / "surface-run.json"
    config.write_text("{}")
    native = {
        "status": "PASS",
        "revision": REV,
        "native_sources": science["native_sources"],
        "sdk_sha256": sdk["sha256"],
    }
    identity = {
        "variant": "cuda",
        "image_id": IMAGE,
        "native": native,
        "native_verifier_sha256": pins[checks[0]],
        "sdk_inventory_sha256": preview_identity.sdk_inventory(sdk),
    }
    if not historical:
        identity["sdk_verifier_sha256"] = pins[checks[-1]]
    monkeypatch.setitem(snapshot.load_contract().data, "runtime_identity", identity)
    monkeypatch.setattr(launcher, "_docker", lambda *a: subprocess.CompletedProcess(a, 0, stdout=IMAGE))
    output_path = str(tmp_path / "cli-output")
    tail = ["prepared", "build", "--engine", "native", "--config", str(config), "--output", output_path]
    env = {
        "STUDIO_WORKER_CONTAINER_IMAGE": REGISTRY,
        "STUDIO_EXPECTED_CLI_ID": IMAGE,
        "STUDIO_NATIVE_CONFIG_SHA256": freeze._file_sha(config),
        "STUDIO_NATIVE_INPUTS": json.dumps(
            {key: str(tmp_path / f"{key}.npy") for key in ("target", "weights", "observed")}
        ),
    }
    for path in json.loads(env["STUDIO_NATIVE_INPUTS"]).values():
        Path(path).touch()
    cmd = launcher.containerize(["winding-field", *tail], env, tmp_path, output_path=output_path)
    assert cmd[cmd.index("--network") + 1] == "none" and cmd[cmd.index("--entrypoint") + 2] == IMAGE
    monkeypatch.setattr(sys, "argv", ["-c", *cmd[cmd.index(launcher.NATIVE_EXEC) + 1 :]])
    identity["variant"] = "cpu"
    with pytest.raises(launcher.RuntimeImageRequired):
        launcher.containerize(["winding-field", *tail], env, tmp_path, output_path=output_path)
    calls = []

    def output(argv, **kwargs):
        assert argv == [sys.executable, "-IB", str(tmp_path / checks[-1]), str(tmp_path)]
        calls.append(argv)
        return json.dumps(native)

    monkeypatch.setattr(subprocess, "check_output", output)
    monkeypatch.setattr("os.execv", lambda path, argv: calls.append(argv))
    script = launcher.NATIVE_EXEC.replace("/opt/runtime-provenance", str(tmp_path))
    exec(script, {})
    assert calls[-1] == [sys.executable, "-I", "-m", "winding_field", *tail]
    for name in checks:
        (tmp_path / name).write_text("changed")
        with pytest.raises(SystemExit, match="Native verifier"):
            exec(script, {})
        (tmp_path / name).write_text(name)
    (tmp_path / "science.json").write_text(json.dumps({**science, "variant": "cpu"}))
    with pytest.raises(SystemExit, match="provenance"):
        exec(script, {})
    sdk["files"].clear()
    (tmp_path / "science.json").write_text(json.dumps(science))
    with pytest.raises(SystemExit, match="inventory"):
        exec(script, {})
    assert len(calls) == 2
