"""Check the private Studio deployment against the restored backup and control image."""

import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from studio.tools import smoke

STUDIO = Path(__file__).resolve().parents[1]
ROOT = STUDIO.parent


def live_instance(snapshot, env, engine):
    services = ("api", "worker", "scheduler", "preview", "db")
    ids = subprocess.check_output(["docker", "compose", "ps", "-q", *services], cwd=STUDIO, env=env, text=True).split()
    if len(ids) != len(services):
        raise ValueError("expected live Compose deployment")
    # Inspection includes service credentials. Keep it out of the evidence logs.
    containers = json.loads(subprocess.check_output(["docker", "inspect", *ids], env=env))
    by_name = {item["Config"]["Labels"]["com.docker.compose.service"]: item for item in containers}
    for name in services:
        item = by_name[name]
        if item["Id"] != snapshot["containers"][name]:
            raise ValueError("deployment replaced since backup")
        if not item["State"]["Running"] or item["Image"] != snapshot["images"][name]:
            raise ValueError("live image mismatch")
        if name != "db" and not any(
            m["Type"] == "bind" and m["Source"] == m["Destination"] == snapshot["data_root"] for m in item["Mounts"]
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
    actual = subprocess.check_output(["docker", "exec", worker["Id"], "sha256sum", *paths], env=env, text=True)
    if actual.splitlines() != [engine + "  " + path for path in paths]:
        raise ValueError("live executable mismatch")
    api = by_name["api"]
    if "STUDIO_ENV=production" not in api["Config"]["Env"] or api["Config"]["Hostname"] != api["Id"][:12]:
        raise ValueError("expected production container identity")
    return hashlib.sha256(api["Id"][:12].encode()).hexdigest()


def check_origin(origin, expected, project, second, candidate):
    headers = smoke.auth_headers(origin, None)
    if "Authorization" not in headers or not project.isascii() or not project.replace("-", "").isalnum():
        raise ValueError("OIDC required")
    request = urllib.request.Request
    if not second or not second.isascii() or not second.isprintable() or " " in second:
        raise ValueError("invalid second token")
    other = {"Authorization": "Bearer " + second}
    with smoke.OPENER.open(request(origin + "/v1/projects", headers=other), timeout=15) as response:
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
        with smoke.OPENER.open(request(origin + path, headers=headers), timeout=15) as response:
            data = json.load(response)
        if path == "/readyz":
            if data["checks"]["worker"] != "ONLINE" or data["status"] != "ready":
                raise ValueError("deployment unavailable")
        elif data["runtime_identity"] != {"binary_sha256": expected, "cuda_sha256": None}:
            raise ValueError("deployment runtime mismatch")
        else:
            expected_ops = json.loads((ROOT / "apps/native/catalogue.json").read_bytes())["queue"]
            if sorted(item["invocation"] for item in data["operations"]) != sorted(expected_ops):
                raise ValueError("unexpected deployment operations")
            if data != candidate:
                raise ValueError("live instance or contract mismatch")
            smoke.check_mcp(origin, None, candidate["contract_digest"])


def check_deployment(manifest: Path, contract: Path, engine: str) -> str:
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != os.environ["PILOT_MANIFEST_SHA256"]:
        raise ValueError("backup manifest changed")
    snapshot = json.loads(data)
    expected = json.loads(contract.read_bytes())
    env = {k: v for k, v in os.environ.items() if k not in ("STUDIO_SMOKE_BEARER_TOKEN", "PILOT_OTHER_TOKEN")}
    instance = live_instance(snapshot, env, engine)
    expected["instance_sha256"] = instance
    check_origin(
        os.environ["PILOT_ORIGIN"], engine, os.environ["PILOT_PROJECT"], os.environ["PILOT_OTHER_TOKEN"], expected
    )
    if instance != live_instance(snapshot, env, engine):
        raise ValueError("deployment changed")
    return instance


if __name__ == "__main__":
    try:
        print(check_deployment(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc) if type(exc) is ValueError else type(exc).__name__) from None
