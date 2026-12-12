import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def stack(tmp_path):
    script = tmp_path / "tools/cli_image.sh"
    script.parent.mkdir()
    shutil.copy(ROOT / "tools/cli_image.sh", script)
    env = os.environ.copy()
    env.pop("WINDING_FIELD_CLI_IMAGE", None)

    def resolve(**overrides):
        return subprocess.run(["bash", str(script)], capture_output=True, text=True, env={**env, **overrides})

    return tmp_path, resolve


def test_image_selection_requires_an_explicit_candidate(stack):
    _, resolve = stack
    result = resolve()
    assert result.returncode != 0 and "WINDING_FIELD_CLI_IMAGE" in result.stderr
    assert result.stdout == ""


def test_explicit_image_wins_from_environment_or_env_file(stack):
    root, resolve = stack
    image = "wf@sha256:" + "a" * 64
    (root / ".env").write_text(f"STUDIO_ENV=dev\nWINDING_FIELD_CLI_IMAGE={image}\n")
    assert resolve().stdout.strip() == image
    assert resolve(WINDING_FIELD_CLI_IMAGE="wf:candidate").stdout.strip() == "wf:candidate"
