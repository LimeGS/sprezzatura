"""Restricted process launcher.

The worker is the only component that creates solver processes, and every
solver process is a ``winding-field`` CLI call inside the pinned CLI image.
There is no host execution path: without ``STUDIO_WORKER_CONTAINER_IMAGE`` the
launcher refuses.  It never uses a shell, accepts only CLI argv, mounts only the
paths the attempt needs, and keeps stdout/stderr in the run workspace.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

MAX_ARGV = 512
MAX_ARG_BYTES = 8192
FORBIDDEN_ENV_PREFIXES = ("STUDIO_SECRET", "AWS_SECRET", "GITHUB_TOKEN", "OPENAI", "ANTHROPIC")
CLI_NAMES = frozenset({"winding-field", "winding-field-cli"})
# These two frozen operations have independent parsers, outside the console CLI.
CLI_MODULES = {
    "wf.patch_continue": "winding_field.flattening.patch_continue",
    "wf.tifxyz_build": "winding_field.tifxyz_build",
}
SAFE_ENV = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "CUDA_VISIBLE_DEVICES",
    "WINDING_CT_ROOTS",
    "STUDIO_PROGRESS_PATH",
    "STUDIO_ATTEMPT_ID",
    "STUDIO_OPERATION_ID",
    "DOCKER_HOST",
    "DOCKER_CONFIG",
    "DOCKER_CONTEXT",
)
# Forwarded into the container by name (values come from the docker client env).
CONTAINER_ENV = (
    "STUDIO_PROGRESS_PATH",
    "STUDIO_ATTEMPT_ID",
    "STUDIO_OPERATION_ID",
    "CUDA_VISIBLE_DEVICES",
    "WINDING_CT_ROOTS",
    "LANG",
    "LC_ALL",
)
DOCKER_TIMEOUT = 15


NATIVE_EXEC = """
import hashlib, json, os, pathlib, subprocess, sys
root = pathlib.Path("/opt/runtime-provenance")
pins, inventory = json.loads(sys.argv[1])
for name, digest in pins.items():
    check = root / name
    if check.is_symlink() or hashlib.sha256(check.read_bytes()).hexdigest() != digest:
        raise SystemExit("Native verifier differs from the Studio lock")
science = json.loads((root / "science.json").read_bytes())
expected = json.loads(sys.argv[2])
if (science["variant"] != "cuda" or science["revision"] != expected["revision"]
        or science["native_sources"] != expected["native_sources"]
        or science["sdk"]["sha256"] != expected["sdk_sha256"]):
    raise SystemExit("Native provenance differs from the Studio lock")
files = json.dumps(science["sdk"]["files"], sort_keys=True, separators=(",", ":"), allow_nan=False)
if hashlib.sha256(files.encode()).hexdigest() != inventory:
    raise SystemExit("SDK inventory differs from the Studio lock")
if "verify_runtime.py" in pins:
    if science.get("verifiers") != pins:
        raise SystemExit("Verifier pins differ from the Studio lock")
    check = root / "verify_runtime.py"
elif "verifiers" in science:
    raise SystemExit("Missing SDK verifier pin")
actual = subprocess.check_output([sys.executable, "-IB", str(check), str(root)], timeout=180)
if json.loads(actual) != expected:
    raise SystemExit("Installed native runtime differs from the Studio lock")
if hashlib.sha256(pathlib.Path("surface-run.json").read_bytes()).hexdigest() != sys.argv[3]:
    raise SystemExit("Prepared config changed before dispatch")
os.execv(sys.executable, [sys.executable, "-I", "-m", "winding_field", *sys.argv[4:]])
"""


CUDA_SLIM_EXEC = """
import os, sys
from winding_field.flattening import slim_cuda

identity = slim_cuda.identity()
if not (
    os.environ.get("WINDING_SLIM_BACKEND") == "cuda"
    and identity["recipe"] == slim_cuda.RECIPE == "cuda-resident-fp64-v1"
    and identity["backend"] == "cuda-resident"
    and identity["precision"] == "float64"
    and identity["source_sha256"] == sys.argv[1]
):
    raise SystemExit("Worker CUDA SLIM identity differs from the planned solver")
os.execv(sys.executable, [sys.executable, "-I", "-m", "winding_field", *sys.argv[2:]])
"""


class RuntimeImageRequired(ValueError):
    """The CLI image is not configured; host execution is disabled."""


@dataclass(frozen=True)
class LauncherPolicy:
    executables: tuple[str, ...]
    module_prefixes: tuple[str, ...] = ("winding_field",)


def docker_binary() -> str:
    return shutil.which(os.environ.get("STUDIO_WORKER_DOCKER", "docker")) or ""


def default_policy() -> LauncherPolicy:
    found = docker_binary()
    return LauncherPolicy(executables=(str(Path(found).resolve()),) if found else ())


def cli_tail(argv: list[str]) -> list[str] | None:
    """CLI arguments after the program, or None when argv is not a CLI call."""
    if len(argv) >= 3 and argv[1] == "-m":
        if argv[2] == "winding_field" or (argv[0] == "python" and argv[2] in CLI_MODULES.values()):
            return argv[3:]
        return None
    if argv and Path(argv[0]).name in CLI_NAMES:
        return argv[1:]
    return None


def validate_cli_argv(argv: list[str], policy: LauncherPolicy | None = None) -> list[str]:
    """Shape and allowlist checks on the logical CLI argv; host paths are never resolved."""
    if not isinstance(argv, list) or not argv or len(argv) > MAX_ARGV:
        raise ValueError("argv must be a non-empty list within the argument budget")
    for argument in argv:
        if (
            not isinstance(argument, str)
            or "\x00" in argument
            or "\n" in argument
            or len(argument.encode()) > MAX_ARG_BYTES
        ):
            raise ValueError("argv contains an invalid argument")
    prefixes = (policy or LauncherPolicy(())).module_prefixes
    if len(argv) >= 3 and argv[1] == "-m":
        module = argv[2]
        if not any(module == prefix or module.startswith(prefix + ".") for prefix in prefixes):
            raise ValueError(f"module is not allowlisted: {module}")
    tail = cli_tail(argv)
    if tail is None:
        raise ValueError("only winding-field CLI invocations may be launched")
    return tail


def validate_argv(argv: list[str], policy: LauncherPolicy) -> None:
    """The final argv must be the allowlisted docker client."""
    if not argv:
        raise ValueError("empty argv")
    resolved = str(Path(shutil.which(argv[0]) or argv[0]).resolve())
    if resolved not in policy.executables:
        raise ValueError(f"executable is not allowlisted: {argv[0]}")


def safe_env(server_env: Mapping[str, str] | None) -> dict[str, str]:
    env: dict[str, str] = {}
    for name in SAFE_ENV:
        value = os.environ.get(name)
        if value is not None:
            env[name] = value
    for name, value in (server_env or {}).items():
        if name not in SAFE_ENV:
            continue
        if any(name.startswith(prefix) for prefix in FORBIDDEN_ENV_PREFIXES):
            continue
        env[name] = value
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.pop("PYTHONSTARTUP", None)
    return env


def argv_digest(argv: list[str]) -> str:
    return hashlib.sha256("\0".join(argv).encode()).hexdigest()


def worker_label(env: Mapping[str, str]) -> str:
    return (env.get("STUDIO_WORKER_NAME") or socket.gethostname())[:128]


def container_name(attempt_id: str | None) -> str:
    safe = "".join(c if c.isalnum() or c in "_.-" else "-" for c in (attempt_id or "unknown"))[:64]
    return "studio-attempt-" + safe


def _split_roots(value: str) -> list[str]:
    return [item.strip() for chunk in value.split(",") for item in chunk.split(os.pathsep) if item.strip()]


def _configured_mounts(env: Mapping[str, str]) -> list[tuple[str, str]]:
    raw = env.get("STUDIO_WORKER_CONTAINER_MOUNTS", "")
    mounts = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        path, _, mode = item.partition(":")
        if mode not in ("", "ro", "rw"):
            raise ValueError(f"invalid container mount mode: {item}")
        mounts.append((path, mode or "ro"))
    return mounts


def _resolve_mount_path(raw: str | Path) -> str:
    raw_str = str(raw)
    if not raw_str or ":" in raw_str:
        raise ValueError(f"refusing container mount: {raw_str}")
    candidate = Path(raw_str).expanduser()
    if not candidate.is_absolute():
        raise ValueError(f"refusing container mount: {raw_str}")
    resolved = str(candidate.resolve())
    if not resolved.startswith("/") or resolved == "/" or ":" in resolved:
        raise ValueError(f"refusing container mount: {raw_str}")
    return resolved


def _covered(path: str, mounts: dict[str, str], mode: str) -> bool:
    candidate = Path(path)
    for existing, existing_mode in mounts.items():
        if (candidate == Path(existing) or candidate.is_relative_to(existing)) and (
            existing_mode == "rw" or mode == "ro"
        ):
            return True
    return False


def _tail_path_values(tail: list[str]) -> list[str]:
    values: list[str] = []
    for item in tail:
        if item.startswith("-"):
            if "=" in item:
                values.append(item.split("=", 1)[1])
            continue
        values.append(item)
    return values


def container_mounts(
    tail: list[str], env: Mapping[str, str], cwd: Path, output_path: str | None = None
) -> list[tuple[str, str]]:
    """Same-path binds: the attempt workspace and output read-write; allowlisted roots read-only."""
    wanted: list[tuple[str, str]] = [(_resolve_mount_path(cwd), "rw")]
    if output_path:
        wanted.append((_resolve_mount_path(output_path), "rw"))
    for path, mode in _configured_mounts(env):
        wanted.append((_resolve_mount_path(path), mode))
    if env.get("STUDIO_DATA_ROOT"):
        data_root = Path(_resolve_mount_path(env["STUDIO_DATA_ROOT"]))
        for value in _tail_path_values(tail):
            if not value or ":" in value:
                continue
            candidate = Path(value).expanduser()
            if not candidate.is_absolute():
                continue
            resolved = candidate.resolve()
            if resolved.is_relative_to(data_root):
                target = resolved if resolved.is_dir() else resolved.parent
                if target.is_relative_to(data_root):
                    wanted.append((_resolve_mount_path(target), "ro"))
    for root in _split_roots(env.get("WINDING_CT_ROOTS") or ""):
        if Path(root).is_absolute():
            wanted.append((_resolve_mount_path(root), "ro"))
    mounts: dict[str, str] = {}
    # Writable binds first so an input inside the workspace never downgrades it.
    for path, mode in sorted(wanted, key=lambda item: (item[1] != "rw", len(item[0]))):
        if not _covered(path, mounts, mode):
            mounts[path] = mode
    return sorted(mounts.items())


def containerize(argv: list[str], env: Mapping[str, str], cwd: Path, *, output_path: str | None = None) -> list[str]:
    """Launch the console CLI or a fixed operation module inside the selected image."""
    tail = validate_cli_argv(argv)
    module = CLI_MODULES.get(env.get("STUDIO_OPERATION_ID", ""))
    if module:
        if (
            argv[:3] != ["python", "-m", module]
            or env.get("STUDIO_NATIVE_INPUTS")
            or env.get("STUDIO_CUDA_SLIM_SHA256")
        ):
            raise ValueError("expected the dedicated CLI module for this operation")
    elif len(argv) >= 3 and argv[1] == "-m" and argv[2] != "winding_field":
        raise ValueError("CLI module requires its matching operation ID")
    image = env.get("STUDIO_WORKER_CONTAINER_IMAGE") or ""
    if not image:
        raise RuntimeImageRequired("STUDIO_WORKER_CONTAINER_IMAGE is not set; CLI calls run only in the CLI image")
    if env.get("STUDIO_ENV") == "production" and "@sha256:" not in image:
        raise RuntimeImageRequired("production requires the CLI image pinned by digest (image@sha256:...)")
    if expected_id := env.get("STUDIO_EXPECTED_CLI_ID"):
        inspected = _docker("image", "inspect", "--format", "{{.Id}}", image)
        if (
            inspected.returncode
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", expected_id)
            or inspected.stdout.strip() != expected_id
        ):
            raise RuntimeImageRequired("Worker CLI image ID differs from the Studio runtime lock")
        image = expected_id
    native = env.get("STUDIO_NATIVE_INPUTS")
    if (
        tail[:1] == ["prepared"]
        and (
            "--engine=native" in tail
            or any(key == "--engine" and value == "native" for key, value in zip(tail, tail[1:], strict=False))
        )
        and not native
    ):
        raise RuntimeImageRequired("Native prepared launches require registered inputs and a locked SDK")
    attempt = env.get("STUDIO_ATTEMPT_ID")
    args = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--name",
        container_name(attempt),
        "--label",
        f"studio.attempt={(attempt or 'unknown')[:128]}",
        "--label",
        f"studio.operation={(env.get('STUDIO_OPERATION_ID') or 'operation')[:128]}",
        "--label",
        f"studio.worker={worker_label(env)}",
        "--user",
        env.get("STUDIO_WORKER_CONTAINER_USER") or "1000:1000",
        "--network",
        "none" if native else env.get("STUDIO_WORKER_CONTAINER_NETWORK") or "none",
        "--security-opt",
        "no-new-privileges",
        "-e",
        "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
        "-e",
        "WINDING_SLIM_BACKEND=cuda",
        "-e",
        "TMPDIR=/tmp",
        "-e",
        "HOME=/tmp",
        "-e",
        "XDG_CACHE_HOME=/tmp/.cache",
    ]
    if native:
        from studio_contracts.preview_identity import verifier_pins
        from studio_contracts.snapshot import load_contract

        identity = load_contract().data.get("runtime_identity") or {}
        if (
            not expected_id
            or identity.get("image_id") != expected_id
            or identity.get("variant") != "cuda"
            or not identity.get("native")
            or identity["native"].get("status") != "PASS"
            or tail[:2] not in (["prepared", "build"], ["prepared", "resume"])
            or env.get("STUDIO_CUDA_SLIM_SHA256")
            or not output_path
            or Path(output_path).parent != cwd
            or not re.fullmatch("cli-output(?:-[0-9]+)?", Path(output_path).name)
            or not env.get("STUDIO_NATIVE_CONFIG_SHA256")
            or tail.count("--engine") != 1
            or tail[tail.index("--engine") + 1 :][:1] != ["native"]
            or tail.count("--config") != 1
            or tail[tail.index("--config") + 1 :][:1] != [str(cwd / "surface-run.json")]
            or tail.count("--output") != 1
            or tail[tail.index("--output") + 1 :][:1] != [output_path]
            or not cwd.is_absolute()
            or ":" in str(cwd)
            or cwd.resolve() != cwd
            or any(cwd.is_relative_to(parent) for parent in ("/opt", "/usr", "/etc", "/studio-prepared"))
            or cwd == Path("/")
        ):
            raise RuntimeImageRequired("Expected the current locked native image and managed workspace")
        inputs = json.loads(native)
        required = {"target", "weights", "observed"}
        if not isinstance(inputs, dict) or not required <= set(inputs) <= required | {"fixed", "constraints"}:
            raise ValueError("Invalid native inputs")
        # Only the parent is writable. An output bind creates an empty directory
        # before the SDK can atomically claim a new workspace.
        args += ["-v", f"{cwd}:{cwd}"]
        for name, path in sorted(inputs.items()):
            source = Path(path)
            if ":" in path or source.resolve() != source or not source.is_file():
                raise ValueError("Invalid native input path")
            suffix = ".npz" if name == "constraints" else ".npy"
            args += ["-v", f"{path}:/studio-prepared/{name}{suffix}:ro"]
    else:
        for path, mode in container_mounts(tail, env, cwd, output_path):
            args += ["-v", f"{path}:{path}" + (":ro" if mode == "ro" else "")]
    args += ["-w", str(cwd)]
    if env.get("STUDIO_WORKER_CONTAINER_MEMORY"):
        args += ["--memory", env["STUDIO_WORKER_CONTAINER_MEMORY"]]
    if env.get("STUDIO_WORKER_CONTAINER_MEMORY_SWAP"):
        args += ["--memory-swap", env["STUDIO_WORKER_CONTAINER_MEMORY_SWAP"]]
    if not native and env.get("STUDIO_WORKER_CONTAINER_GPUS"):
        args += ["--gpus", env["STUDIO_WORKER_CONTAINER_GPUS"]]
    for key in CONTAINER_ENV:
        if env.get(key):
            args += ["-e", key]
    # Recheck the image that executes the job. The science service can use a
    # different image or device from the worker. A stale CLI must stop before
    # opening any inputs or publishing a different solver's output.
    if native:
        args += [
            "--entrypoint",
            "/opt/winding-field/bin/python",
            image,
            "-I",
            "-c",
            NATIVE_EXEC,
            json.dumps([verifier_pins(identity), identity["sdk_inventory_sha256"]]),
            json.dumps(identity["native"], sort_keys=True),
            env["STUDIO_NATIVE_CONFIG_SHA256"],
            *tail,
        ]
    elif expected := env.get("STUDIO_CUDA_SLIM_SHA256"):
        if not re.fullmatch(r"[a-f0-9]{64}", expected) or not env.get("STUDIO_WORKER_CONTAINER_GPUS"):
            raise RuntimeImageRequired("CUDA SLIM requires its source hash and a configured worker GPU")
        args += ["--entrypoint", "/opt/winding-field/bin/python", image, "-I", "-c", CUDA_SLIM_EXEC, expected, *tail]
    elif module:
        args += ["--entrypoint", "/opt/winding-field/bin/python", image, "-I", "-m", module, *tail]
    else:
        args += [image, *tail]
    return args


def _docker(*args: str, timeout: float = DOCKER_TIMEOUT) -> subprocess.CompletedProcess:
    return subprocess.run(
        [docker_binary() or "docker", *args], capture_output=True, text=True, timeout=timeout, check=False
    )


def _start_token(pid: int) -> str:
    try:
        proc = Path(f"/proc/{pid}/stat")
        if proc.is_file():
            fields = proc.read_text().rsplit(")", 1)[1].split()
            return f"proc-start={fields[19]}"
    except (OSError, IndexError):
        pass
    try:
        return subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


class RunningProcess:
    """The docker client process plus the container it started."""

    def __init__(
        self,
        process: subprocess.Popen,
        logs: Path,
        argv: list[str],
        container: str | None = None,
        image: str | None = None,
    ) -> None:
        self.process = process
        self.logs = logs
        self.argv = argv
        self.container = container
        self.image = image
        self.pgid = os.getpgid(process.pid) if process.poll() is None else process.pid
        self.start_token = _start_token(process.pid)
        self._stdout = process.stdout
        self._stderr = process.stderr
        self._container_identity: dict = {}

    def identity(self) -> dict:
        identity = {
            "pid": self.process.pid,
            "pgid": self.pgid,
            "start_token": self.start_token,
            "argv_digest": argv_digest(self.argv),
        }
        if self.container:
            identity.update(container=self.container, image=self.image, **self.container_identity())
        return identity

    def container_identity(self) -> dict:
        """Host view of the container init (pid, cgroup) once docker reports it."""
        if self._container_identity or not self.container:
            return dict(self._container_identity)
        try:
            result = _docker("inspect", "--format", "{{.Id}} {{.State.Pid}} {{.Image}}", self.container, timeout=5)
            cid, pid, image_id = result.stdout.split()
            pid = int(pid)
        except (OSError, subprocess.SubprocessError, ValueError):
            return {}
        if result.returncode or pid <= 0:
            return {}
        cgroup = ""
        try:
            cgroup = Path(f"/proc/{pid}/cgroup").read_text()
        except OSError:
            pass
        self._container_identity = {
            "container_id": cid,
            "container_pid": pid,
            "image_id": image_id,
            "container_start_token": _start_token(pid),
            "cgroup": cgroup,
        }
        return dict(self._container_identity)

    def telemetry_identity(self) -> dict:
        """Sample the container's processes (by cgroup), not the docker client."""
        if not self.container:
            return self.identity()
        found = self.container_identity()
        if not found:
            return {"pid": -1, "pgid": -1}
        return {
            "pid": found["container_pid"],
            "pgid": -1,
            "start_token": found["container_start_token"],
            "cgroup": found["cgroup"],
        }

    def signal_group(self, signum: int) -> None:
        if self.container:
            name = signal.Signals(signum).name
            try:
                _docker("kill", "--signal", name, self.container)
            except (OSError, subprocess.SubprocessError):
                pass
            if signum != signal.SIGKILL:
                return
        try:
            os.killpg(self.pgid, signum)
        except ProcessLookupError:
            return

    def wait(self, timeout: float | None = None) -> int:
        code = self.process.wait(timeout=timeout)
        for stream in (self._stdout, self._stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        return code


def reap_orphans(env: Mapping[str, str] | None = None) -> list[str]:
    """Kill attempt containers this worker left behind (it cannot re-attach to them)."""
    env = env if env is not None else os.environ
    if not env.get("STUDIO_WORKER_CONTAINER_IMAGE") or not docker_binary():
        return []
    try:
        listed = _docker(
            "ps", "-q", "--filter", f"label=studio.worker={worker_label(env)}", "--filter", "name=studio-attempt-"
        )
        ids = listed.stdout.split() if listed.returncode == 0 else []
        if ids:
            _docker("kill", *ids)
    except (OSError, subprocess.SubprocessError):
        return []
    return ids


def launch(
    *,
    argv: list[str],
    env: Mapping[str, str],
    cwd: Path,
    logs: Path,
    policy: LauncherPolicy | None = None,
    output_path: str | None = None,
) -> RunningProcess:
    policy = policy or default_policy()
    merged = {**os.environ, **env}
    validate_cli_argv(argv, policy)
    docker_argv = containerize(argv, merged, cwd, output_path=output_path)
    validate_argv(docker_argv, policy)
    cwd.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    stdout = (logs / "stdout.log").open("ab", buffering=0)
    stderr = (logs / "stderr.log").open("ab", buffering=0)
    try:
        process = subprocess.Popen(
            docker_argv,
            cwd=str(cwd),
            env=safe_env(env),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            close_fds=True,
        )
    except BaseException:
        stdout.close()
        stderr.close()
        raise
    return RunningProcess(
        process,
        logs,
        docker_argv,
        container=container_name(merged.get("STUDIO_ATTEMPT_ID")),
        image=merged.get("STUDIO_WORKER_CONTAINER_IMAGE"),
    )
