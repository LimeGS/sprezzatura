"""Exercise installer ordering and filesystem safety without apt/network installs."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def installation(tmp_path):
    parent = tmp_path / "install with spaces"
    root = parent / "winding-field-studio"
    (root / "tools").mkdir(parents=True)
    (root / "apps/web").mkdir(parents=True)
    script = ROOT / "tools/install.sh"
    if script.exists():
        shutil.copy2(script, root / "tools/install.sh")
    (root / "deploy/candidate").mkdir(parents=True)
    from studio_contracts.freeze import contract_digest, normalized_contract

    capture = {"parsers": {}, "entrypoint_errors": {}, "cli_module_version": "fixture", "image": "fixture-id"}
    digest = contract_digest(normalized_contract([], capture))
    identity = {
        "contract_digest": digest,
        "variant": "cuda",
        "cli": {"version": "fixture"},
        "image": "fixture",
        "image_id": "fixture-id",
    }
    snapshot = {
        "schema": "winding-field-studio/cli-contract/v1",
        "contract_digest": digest,
        "operations": [],
        "capture": capture,
        "runtime_identity": identity,
        "cli": {"image": "fixture"},
    }
    (root / "deploy/candidate/cli-contract.snapshot.json").write_text(json.dumps(snapshot))
    (root / "deploy/candidate/runtime.lock.json").write_text(json.dumps(identity))
    (root / "pyproject.toml").write_text('[project]\nname="winding-field-studio"\n')
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(
        ["git", "-C", str(root), "remote", "add", "origin", "https://github.com/LimeGS/winding-field-studio.git"],
        check=True,
    )
    binaries = tmp_path / "bin"
    binaries.mkdir()
    log = tmp_path / "commands.log"

    def executable(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/bash\nset -e\n" + body)
        path.chmod(0o755)

    executable(binaries / "uname", '[[ "$1" == -m ]] && echo x86_64 || echo "${TEST_OS:-Linux}"\n')
    executable(
        binaries / "cat",
        'if [[ "$1" == /etc/os-release ]]; then printf \'ID=ubuntu\\nVERSION_ID="24.04"\\n\'; else exec /bin/cat "$@"; fi\n',
    )
    executable(binaries / "node", 'echo "${TEST_NODE:-v22.12.0}"\n')
    executable(
        binaries / "npm",
        'echo "npm $*" >> "$TEST_LOG"\nif [[ "${TEST_NPM_EXIT:-0}" != 0 ]]; then exit "$TEST_NPM_EXIT"; fi\nif [[ "$*" == "run build" ]]; then mkdir -p dist; echo "<html>Studio</html>" > dist/index.html; fi\n',
    )
    # The external upstream bootstrap provisions executable CLI/uv artifacts;
    # only its network/system installation boundary is replaced.
    upstream = tmp_path / "upstream.sh"
    upstream.write_text("""set -e
echo "cli-installer $PWD" >> "$TEST_LOG"
exit_code=${TEST_CLI_EXIT:-0}
if (( exit_code )); then exit "$exit_code"; fi
mkdir -p winding-field-cli/.venv/bin
if [[ ! -d winding-field-cli/.git ]]; then
 git init -q winding-field-cli
 git -C winding-field-cli remote add origin https://github.com/LimeGS/winding-field-cli.git
fi
cp "$TEST_UV" winding-field-cli/.venv/bin/uv
cp "$TEST_PYTHON" winding-field-cli/.venv/bin/python
printf '#!/bin/bash\\necho "cli-doctor" >> "$TEST_LOG"\\necho '\''{"version":"1.5.2"}'\''\\n' > winding-field-cli/.venv/bin/winding-field
chmod +x winding-field-cli/.venv/bin/*
""")
    uv = tmp_path / "uv"
    executable(
        uv,
        f"""echo "uv $*" >> "$TEST_LOG"
if [[ "$1" == venv ]]; then exec {shlex.quote(sys.executable)} -m venv --without-pip "${{@: -1}}"; fi
""",
    )
    python = tmp_path / "cli-python"
    executable(python, f'exec {shlex.quote(sys.executable)} "$@"\n')
    executable(
        binaries / "curl",
        """echo "download $*" >> "$TEST_LOG"
while [[ $# -gt 0 ]]; do
 if [[ "$1" == -o || "$1" == --output ]]; then dest=$2;shift 2;else shift;fi
done
if [[ "${TEST_DOWNLOAD_EXIT:-0}" != 0 ]]; then echo 'touch "$TEST_BAD_SCRIPT"' > "$dest";exit "$TEST_DOWNLOAD_EXIT";fi
cp "$TEST_UPSTREAM" "$dest"
""",
    )
    environment = dict(
        {key: value for key, value in os.environ.items() if not key.startswith(("STUDIO_", "WINDING_FIELD_"))},
        PATH=f"{binaries}:/usr/bin:/bin:/usr/sbin:/sbin",
        TEST_LOG=str(log),
        TEST_UV=str(uv),
        TEST_PYTHON=str(python),
        TEST_UPSTREAM=str(upstream),
        TEST_BAD_SCRIPT=str(tmp_path / "partial-executed"),
        PYTHONPATH=os.pathsep.join([str(ROOT / "packages/contracts"), sysconfig.get_paths()["purelib"]]),
    )

    def run(**overrides):
        result = subprocess.run(
            ["bash", str(root / "tools/install.sh")],
            cwd=tmp_path,
            env={**environment, **overrides},
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result, log.read_text() if log.exists() else ""

    return root, tmp_path, run


def test_cli_installer_precedes_studio_setup(installation):
    root, _, run = installation
    result, log = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert log.index("cli-installer") < log.index("uv venv") < log.index("npm ci")
    assert "pip install --python " + str(root / ".venv/bin/python") in log
    assert "Installed Studio" in result.stdout
    assert "tools/local_stack.sh" in result.stdout


def test_download_failure_never_executes_partial_script(installation):
    root, tmp, run = installation
    result, log = run(TEST_DOWNLOAD_EXIT="22")
    assert result.returncode == 22
    assert "cli-installer" not in log
    assert not (tmp / "partial-executed").exists()
    assert not (root / ".venv").exists()


def test_cli_failure_preserves_exit_status(installation):
    root, _, run = installation
    result, log = run(TEST_CLI_EXIT="43")
    assert result.returncode == 43
    assert "uv " not in log and "npm " not in log
    assert not (root / ".venv").exists()
    assert "Installed Studio" not in result.stdout


def test_npm_failure_never_reports_success_and_can_retry(installation):
    root, _, run = installation
    result, _ = run(TEST_NPM_EXIT="42")
    assert result.returncode == 42
    assert not (root / ".studio-runtime.sh").exists()
    assert "Installed Studio" not in result.stdout
    assert run()[0].returncode == 0


def test_install_resolves_parent_independent_of_cwd_and_spaces(installation):
    root, _, run = installation
    result, log = run()
    assert result.returncode == 0, result.stderr
    assert f"cli-installer {root.parent}\n" in log
    config = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; printf "%s\\n%s\\n%s" "$WINDING_FIELD_CLI_PYTHON" "$STUDIO_CONTRACT_PATH" "$STUDIO_WEB_ROOT"',
            "bash",
            str(root / ".studio-runtime.sh"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert config.stdout.splitlines() == [
        str(root.parent / "winding-field-cli/.venv/bin/python"),
        str(root / "deploy/candidate/cli-contract.snapshot.json"),
        str(root / "apps/web/dist"),
    ]


def test_rerun_preserves_config_data_and_dirty_source(installation):
    root, _, run = installation
    assert run()[0].returncode == 0
    config = (root / ".studio-runtime.sh").read_bytes()
    source = root / "user-edits.py"
    source.write_text("keep me")
    data = root / "studio-data/user.txt"
    data.parent.mkdir(exist_ok=True)
    data.write_text("keep data")
    result, log = run()
    assert result.returncode == 0, result.stderr
    assert (root / ".studio-runtime.sh").read_bytes() == config
    assert source.read_text() == "keep me" and data.read_text() == "keep data"
    assert "pull" not in log and "reset" not in log


@pytest.mark.parametrize("kind", ["incomplete", "symlink", "unrelated-cli"])
def test_unrelated_checkout_and_incomplete_venv_are_rejected(installation, kind):
    root, _, run = installation
    if kind == "incomplete":
        (root / ".venv").mkdir()
    elif kind == "symlink":
        (root / ".venv").symlink_to(root.parent, target_is_directory=True)
    else:
        (root.parent / "winding-field-cli").mkdir()
    result, log = run()
    assert result.returncode != 0
    assert "Refusing" in result.stderr
    assert "cli-installer" not in log


def test_runtime_config_private_and_preserves_existing_secrets(installation):
    root, _, run = installation
    (root / ".env").write_text("STUDIO_WORKER_TOKEN=existing-secret-value\n")
    result, _ = run()
    assert result.returncode == 0, result.stderr
    config = root / ".studio-runtime.sh"
    assert config.stat().st_mode & 0o777 == 0o600
    assert "existing-secret-value" in config.read_text()
    assert "existing-secret-value" not in result.stdout + result.stderr
    assert (root / ".env").read_text() == "STUDIO_WORKER_TOKEN=existing-secret-value\n"


def test_generated_relative_data_path_is_absolute(installation):
    root, _, run = installation
    (root / ".env").write_text("STUDIO_DATA_ROOT=./relative-data\n")
    result, _ = run()
    assert result.returncode == 0, result.stderr
    values = subprocess.run(
        ["bash", "-c", 'source "$1";printf "%s" "$STUDIO_DATA_ROOT"', "bash", str(root / ".studio-runtime.sh")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert values.stdout == str(root / "relative-data")


def test_config_write_failure_is_atomic_and_retryable(installation):
    root, tmp, run = installation
    injection = tmp / "fault-injection"
    injection.mkdir()
    (injection / "sitecustomize.py").write_text("""import os,sys
if os.environ.get('TEST_CONFIG_WRITE_LIMIT') and sys.argv[0]=='-':
 import resource,signal
 signal.signal(signal.SIGXFSZ,signal.SIG_IGN)
 resource.setrlimit(resource.RLIMIT_FSIZE,(128,128))
""")
    result, _ = run(
        TEST_CONFIG_WRITE_LIMIT="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(
            [str(injection), str(ROOT / "packages/contracts"), sysconfig.get_paths()["purelib"]]
        ),
    )
    assert result.returncode != 0
    assert not (root / ".studio-runtime.sh").exists(), "failed write published a partial runtime configuration"
    assert not list(root.glob(".studio-runtime.*.tmp"))
    assert run()[0].returncode == 0


def test_incomplete_existing_config_is_rejected_without_install(installation):
    root, _, run = installation
    config = root / ".studio-runtime.sh"
    config.write_text("export STUDIO_DATA_ROOT=/somewhere\n")
    result, log = run()
    assert result.returncode != 0
    assert "incomplete runtime" in result.stderr.lower()
    assert not log
    assert config.read_text() == "export STUDIO_DATA_ROOT=/somewhere\n"


@pytest.mark.parametrize("overrides", [{"TEST_OS": "Darwin"}, {"TEST_NODE": "v18.0.0"}])
def test_unsupported_host_and_node_are_actionable(installation, overrides):
    root, _, run = installation
    result, log = run(**overrides)
    assert result.returncode != 0
    assert "Ubuntu" in result.stderr or "Node" in result.stderr
    assert not log and not (root / ".venv").exists()
