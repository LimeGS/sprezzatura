"""Run the Linux CPU pilot and bind its checks to a clean revision."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main(destination, build):
    os.umask(0o077)
    build = Path(build).resolve()
    if destination:
        out = Path(destination).resolve()
        if out.is_relative_to(ROOT):
            raise ValueError("choose a fresh OUT outside the checkout")
        out.mkdir()
    else:
        if Path(tempfile.gettempdir()).resolve().is_relative_to(ROOT):
            raise ValueError("choose a fresh OUT outside the checkout")
        out = Path(tempfile.mkdtemp(prefix="private-pilot-"))
    head = git("rev-parse", "HEAD")
    report = {
        "candidate": head,
        "scope": "private Linux CPU",
        "checks": {},
        "status": "NO-GO",
    }
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", SPREZZATURA_NVML="")
    token = env.pop("STUDIO_SMOKE_BEARER_TOKEN", None)
    second = env.pop("PILOT_OTHER_TOKEN", None)
    env = {k: v for k, v in env.items() if not k.startswith("STUDIO_")}

    def run(name, *args, cwd=ROOT):
        log = out / (name + ".log")
        with log.open("xb") as stream:
            result = subprocess.run(
                args,
                cwd=cwd,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        report["checks"][name] = {"exit": result.returncode, "sha256": sha(log)}
        if result.returncode:
            raise ValueError(name)
        return log

    try:
        if (
            git("status", "--porcelain")
            or sys.platform != "linux"
            or platform.machine() != "x86_64"
        ):
            raise ValueError("requires clean Linux checkout")
        engine = build / "sprezzatura"
        cache = (build / "CMakeCache.txt").read_text().splitlines()
        if not all(
            item in cache
            for item in (
                f"CMAKE_HOME_DIRECTORY:INTERNAL={ROOT}",
                "CMAKE_BUILD_TYPE:STRING=Release",
                "WF_CUDA:BOOL=OFF",
                "WF_CT:BOOL=ON",
                "WF_WORKFLOW:BOOL=ON",
            )
        ):
            raise ValueError("configure a Release CPU build from this checkout")
        run(
            "build",
            "cmake",
            "--build",
            build,
            "--parallel",
            "3",
            "--target",
            "sprezzatura",
            "sprezzatura-mesh",
            "sprezzatura_sdk",
        )
        report["engine"] = sha(engine)
        report["sdk"] = sha(build / "libsprezzatura.so")
        run("queue", sys.executable, "-m", "unittest", "tests.unit.sdk_commands_test")
        run(
            "oidc",
            ".venv/bin/python",
            "-m",
            "pytest",
            "-q",
            "tests/integration/test_oidc_mcp.py",
            "tests/unit/test_settings.py",
            "tests/unit/test_oidc_roles.py",
            cwd=ROOT / "studio",
        )
        env["STUDIO_PILOT_POSTGRES"] = "1"
        run("web", "bash", "tools/ci/native_studio.sh", engine)
        run(
            "crop",
            "bash",
            "tests/scripts/native-real-crop.sh",
            build,
            out / "crop",
            "0",
        )
        run("restore", sys.executable, "-I", "studio/tools/check_docker_backup.py")
        images = report["images"] = {}
        for role in ("worker", "control", "preview"):
            image = out / (role + ".id")
            run(
                role,
                "docker",
                "build",
                "--network=host",
                "--secret",
                "id=ca,src=/etc/ssl/certs/ca-certificates.crt",
                "--build-context",
                "engine_src=.",
                "-f",
                "studio/deploy/Dockerfile",
                "--target",
                role,
                "--iidfile",
                image,
                "studio",
            )
            images[role] = image.read_text().strip()
            pin = (
                "/usr/share/doc/sprezzatura/engine.sha256"
                if role == "worker"
                else "/app/engine.sha256"
            )
            log = run(
                role + "-identity",
                "docker",
                "run",
                "--rm",
                "--network=none",
                "--read-only",
                "--entrypoint",
                "/bin/sh",
                images[role],
                "-ec",
                f'test "$(id -u)" = 10001; cat {pin}'
                + (
                    "; sha256sum /usr/local/bin/sprezzatura" if role == "worker" else ""
                ),
            )
            lines = log.read_text().splitlines()
            identity = lines[0] if lines else ""
            if role == "worker" and lines != [
                identity,
                identity + "  /usr/local/bin/sprezzatura",
            ]:
                raise ValueError("worker executable digest mismatch")
            if (
                len(identity) != 64
                or report.setdefault("container_engine", identity) != identity
            ):
                raise ValueError("inconsistent image identity")
        catalog = run(
            "contract",
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            images["control"],
            "python",
            "-I",
            "-c",
            "import json; from studio_api.routers.projects import native_catalog; print(json.dumps(native_catalog()))",
        )
        expected = json.loads(catalog.read_bytes())
        report["contract"] = expected["contract_digest"]
        if (
            sha(engine) != report["engine"]
            or sha(build / "libsprezzatura.so") != report["sdk"]
        ):
            raise ValueError("runtime changed")
        if git("rev-parse", "HEAD") != head or git("status", "--porcelain"):
            raise ValueError("checkout changed")
        report["local"] = "PASS"
        backup = env.get("PILOT_BACKUP")
        origin = env.get("PILOT_ORIGIN")
        project = env.get("PILOT_PROJECT")
        if not all(
            (backup, origin, token, project, second, env.get("PILOT_MANIFEST_SHA256"))
        ):
            report.update(
                status="BLOCKED", reason="private HTTPS, OIDC or backup unavailable"
            )
        else:
            archive = Path(backup).resolve(strict=True)
            manifest = archive / "manifest.json"
            if sha(manifest) != env.get("PILOT_MANIFEST_SHA256"):
                raise ValueError("untrusted backup manifest")
            snapshot = json.loads(manifest.read_bytes())
            deployed = snapshot["images"]
            if any(
                deployed[key] != images[role]
                for key, role in (
                    ("api", "control"),
                    ("scheduler", "control"),
                    ("worker", "worker"),
                    ("preview", "preview"),
                )
            ):
                raise ValueError("deployed images differ")
            run(
                "private-restore",
                sys.executable,
                "-I",
                "studio/tools/docker_backup.py",
                "restore-test",
                archive,
            )
            report["manifest"] = sha(manifest)
            if sha(manifest) != env["PILOT_MANIFEST_SHA256"]:
                raise ValueError("backup manifest changed")
            instance = live_instance(snapshot, env, report["container_engine"])
            expected["instance_sha256"] = instance
            check_origin(origin, report["container_engine"], project, second, expected)
            if instance != live_instance(snapshot, env, report["container_engine"]):
                raise ValueError("deployment changed")
            report.update(instance=instance, origin=origin)
            if git("rev-parse", "HEAD") != head or git("status", "--porcelain"):
                raise ValueError("checkout changed during deployment checks")
            report["status"] = "GO"
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        report["reason"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["status"], out / "result.json")
    return {"GO": 0, "NO-GO": 1, "BLOCKED": 2}[report["status"]]


def live_instance(snapshot, env, engine):
    services = ("api", "worker", "scheduler", "preview", "db")
    ids = subprocess.check_output(
        ["docker", "compose", "ps", "-q", *services],
        cwd=ROOT / "studio",
        env=env,
        text=True,
    ).split()
    if len(ids) != len(services):
        raise ValueError("expected live Compose deployment")
    containers = json.loads(
        subprocess.check_output(["docker", "inspect", *ids], env=env)
    )
    by_name = {
        item["Config"]["Labels"]["com.docker.compose.service"]: item
        for item in containers
    }
    for name in services:
        item = by_name[name]
        if item["Id"] != snapshot["containers"][name]:
            raise ValueError("deployment replaced since backup")
        if not item["State"]["Running"] or item["Image"] != snapshot["images"][name]:
            raise ValueError("live image mismatch")
        if name != "db" and not any(
            m["Type"] == "bind"
            and m["Source"] == m["Destination"] == snapshot["data_root"]
            for m in item["Mounts"]
        ):
            raise ValueError("live storage mismatch")
    worker = by_name["worker"]
    if (
        len(worker["Mounts"]) != 1
        or not worker["HostConfig"]["ReadonlyRootfs"]
        or worker["HostConfig"]["NetworkMode"] != "none"
    ):
        raise ValueError("worker isolation mismatch")
    paths = ["/proc/1/exe", "/usr/local/bin/sprezzatura"]
    actual = subprocess.check_output(
        ["docker", "exec", worker["Id"], "sha256sum", *paths], env=env, text=True
    )
    if actual.splitlines() != [engine + "  " + path for path in paths]:
        raise ValueError("live executable mismatch")
    api = by_name["api"]
    if (
        "STUDIO_ENV=production" not in api["Config"]["Env"]
        or api["Config"]["Hostname"] != api["Id"][:12]
    ):
        raise ValueError("expected production container identity")
    return hashlib.sha256(api["Id"][:12].encode()).hexdigest()


def check_origin(origin, expected, project, second, candidate):
    sys.path.insert(0, str(ROOT / "studio/tools"))
    import smoke

    headers = smoke.auth_headers(origin, None)
    if (
        "Authorization" not in headers
        or not project.isascii()
        or not project.replace("-", "").isalnum()
    ):
        raise ValueError("OIDC required")
    request = urllib.request.Request
    if not second.isascii() or not second.isprintable() or " " in second:
        raise ValueError("invalid second token")
    other = {"Authorization": "Bearer " + second}
    with smoke.OPENER.open(
        request(origin + "/v1/projects", headers=other), timeout=15
    ) as response:
        if response.status != 200:
            raise ValueError("second identity rejected")
    private = origin + "/v1/projects/" + project + "/engine/runs"
    with smoke.OPENER.open(request(private, headers=headers), timeout=15) as response:
        if not isinstance(json.load(response)["runs"], list):
            raise TypeError("private project unavailable")
    try:
        with smoke.OPENER.open(request(private, headers=other), timeout=15):
            raise ValueError("cross-project access")
    except urllib.error.HTTPError as exc:
        if exc.code not in (403, 404):
            raise ValueError("unexpected project denial") from exc
    try:
        with smoke.OPENER.open(request(origin + "/v1/projects"), timeout=15):
            raise ValueError("anonymous access")
    except urllib.error.HTTPError as exc:
        if exc.code != 401:
            raise ValueError("expected authentication challenge") from exc
    for path in ("/readyz", "/v1/operations"):
        with smoke.OPENER.open(
            request(origin + path, headers=headers), timeout=15
        ) as response:
            data = json.load(response)
        if path == "/readyz":
            if data["checks"]["worker"] != "ONLINE" or data["status"] != "ready":
                raise ValueError("deployment unavailable")
        elif data["runtime_identity"] != {
            "binary_sha256": expected,
            "cuda_sha256": None,
        }:
            raise ValueError("deployment runtime mismatch")
        else:
            expected_ops = json.loads(
                (ROOT / "apps/native/catalogue.json").read_bytes()
            )["queue"]
            if sorted(item["invocation"] for item in data["operations"]) != sorted(
                expected_ops
            ):
                raise ValueError("unexpected deployment operations")
            if data != candidate:
                raise ValueError("live instance or contract mismatch")
            smoke.check_mcp(origin, None, candidate["contract_digest"])


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
