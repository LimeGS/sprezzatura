"""tools/cli_image.sh: published image by digest, else a local build from the release commit."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _release():
    lines = (ROOT / "deploy/cli-image.env").read_text().splitlines()
    return {k: v.strip("'") for k, v in (line.split("=", 1) for line in lines if line and not line.startswith("#"))}


DIGEST = _release()["CLI_REPOSITORY"] + "@sha256:" + "b" * 64


@pytest.fixture
def stack(tmp_path):
    root = tmp_path / "studio"
    (root / "tools").mkdir(parents=True)
    (root / "deploy").mkdir()
    shutil.copy(ROOT / "tools/cli_image.sh", root / "tools/cli_image.sh")
    shutil.copy(ROOT / "deploy/cli-image.env", root / "deploy/cli-image.env")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    calls = tmp_path / "calls"
    state = tmp_path / "state"
    state.mkdir()
    docker = binaries / "docker"
    # pull succeeds iff state/published exists; build creates state/local with the label.
    docker.write_text(f'''#!/bin/bash
printf '%s\\n' "$*" >> {shlex.quote(str(calls))}
state={shlex.quote(str(state))}
case "$1" in
  pull) [[ -e $state/published ]] || exit 1; echo pulled ;;
  image)
    if [[ "$*" == *RepoDigests* ]]; then echo {DIGEST}; exit 0; fi
    if [[ "$*" == *Labels* ]]; then cat "$state/local"; exit 0; fi
    [[ -e $state/local ]] ;;
  build) echo building; printf '%s' "{_release()["CLI_SOURCE_COMMIT"]}" > "$state/local" ;;
esac
''')
    docker.chmod(0o755)

    def run(**env):
        environment = {**os.environ, "PATH": f"{binaries}:{os.environ['PATH']}", **env}
        environment.pop("WINDING_FIELD_CLI_IMAGE", None) if "WINDING_FIELD_CLI_IMAGE" not in env else None
        result = subprocess.run(
            ["bash", str(root / "tools/cli_image.sh")], capture_output=True, text=True, env=environment, check=False
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip(), calls.read_text() if calls.exists() else ""

    return root, state, run


def test_published_image_is_used_by_registry_digest(stack):
    _, state, run = stack
    (state / "published").touch()
    image, calls = run()
    release = _release()
    assert image == DIGEST
    pinned = f"@{release['CLI_DIGEST']}" if release["CLI_DIGEST"] else f":{release['CLI_TAG']}"
    assert f"pull --quiet {release['CLI_REPOSITORY']}{pinned}" in calls
    assert "build" not in calls


def test_missing_published_image_is_built_once_from_the_release_commit(stack):
    _, _, run = stack
    release = _release()
    image, calls = run()
    assert image == release["CLI_LOCAL_TAG"]
    assert f"{release['CLI_SOURCE_REPO']}#{release['CLI_SOURCE_COMMIT']}" in calls
    assert f"--build-arg TORCH_VARIANT={release['CLI_BUILD_TORCH_VARIANT']}" in calls
    assert f"--build-arg NVIDIA_REQUIRE_CUDA={release['CLI_BUILD_NVIDIA_REQUIRE_CUDA']}" in calls
    assert calls.count("build ") == 1
    image, calls = run()  # the labelled local build is reused
    assert image == release["CLI_LOCAL_TAG"] and calls.count("build ") == 1


def test_explicit_image_wins_from_environment_or_env_file(stack):
    root, _, run = stack
    assert run(WINDING_FIELD_CLI_IMAGE="wf@sha256:" + "c" * 64)[0] == "wf@sha256:" + "c" * 64
    (root / ".env").write_text("STUDIO_ENV=dev\nWINDING_FIELD_CLI_IMAGE=wf@sha256:" + "d" * 64 + "\n")
    image, calls = run()
    assert image == "wf@sha256:" + "d" * 64 and "pull" not in calls
