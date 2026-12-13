"""Live smoke test: create a project, plan and run the real CLI demo to completion.

Requires a running Studio stack with a worker that can execute the numerical
CLI (``make dev-up``).  This exercises HTTP, the scheduler, the restricted
worker launcher, receipt observation and artifact registration; it does not
simulate any of them.

For a disposable HTTPS deployment, provide STUDIO_SMOKE_BEARER_TOKEN in
the environment. The token must be an access token for this API audience.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone

RECIPE = "ct.demo.classical"
TERMINAL = {
    "COMPLETED",
    "FAILED",
    "PARTIAL",
    "BLOCKED",
    "STOPPED",
    "CANCELLED",
    "RECONCILIATION_REQUIRED",
}


class SmokeError(RuntimeError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(_NoRedirect)


def auth_headers(base: str, user: str | None) -> dict[str, str]:
    origin = urllib.parse.urlsplit(base)
    if not origin.hostname or origin.username is not None or origin.path or origin.query or origin.fragment:
        raise SmokeError("base URL must be an origin without credentials")
    token = os.environ.get("STUDIO_SMOKE_BEARER_TOKEN")
    if token is None:
        if origin.scheme != "http" or os.environ.get("STUDIO_AUTH_MODE") == "oidc":
            raise SmokeError("set STUDIO_SMOKE_BEARER_TOKEN for an authenticated HTTPS deployment")
        return {"X-Studio-User": user or "dev"}
    if origin.scheme != "https" or user is not None:
        raise SmokeError("bearer authentication requires HTTPS without --user")
    if not token or not token.isascii() or not token.isprintable() or " " in token:
        raise SmokeError("invalid STUDIO_SMOKE_BEARER_TOKEN")
    return {"Authorization": f"Bearer {token}"}


def request(base: str, user: str | None, method: str, path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    headers = {**auth_headers(base, user), "Accept": "application/json"}
    if path == "/mcp":
        headers["Accept"] = "application/json, text/event-stream"
        headers["MCP-Protocol-Version"] = "2025-11-25"
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with OPENER.open(req, timeout=60) as response:
            return json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        with error:
            detail = "" if "Authorization" in headers else ": " + error.read(600).decode(errors="replace")
        raise SmokeError(f"{method} {path} -> {error.code}{detail}") from error
    except json.JSONDecodeError as error:
        raise SmokeError(f"{method} {path} did not return JSON") from error


def check_mcp(base: str, user: str | None, digest: str) -> None:
    payload = request(
        base,
        user,
        "POST",
        "/mcp",
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "capabilities", "arguments": {}}},
    )
    result = payload.get("result") or {}
    content = result.get("structuredContent") or {}
    if (
        payload.get("jsonrpc") != "2.0"
        or "error" in payload
        or payload.get("id") != 1
        or result.get("isError") is not False
        or content.get("status") != 200
        or (content.get("body") or {}).get("contract_digest") != digest
    ):
        raise SmokeError("MCP and REST do not report the same contract")


def wait_ready(base: str, timeout: float, user: str | None = None) -> None:
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(base + "/readyz", headers=auth_headers(base, user))
            with OPENER.open(req, timeout=10) as response:
                payload = json.loads(response.read())
                if response.status == 200 and payload.get("status") == "ready":
                    return
                last = json.dumps(payload)
        except urllib.error.HTTPError as error:
            error.close()
            if error.code < 500:
                raise SmokeError(f"GET /readyz -> {error.code}") from error
            last = str(error)
        except (urllib.error.URLError, ConnectionError) as error:
            last = str(error)
        time.sleep(1)
    raise SmokeError(f"API did not become ready within {timeout:.0f}s: {last}")


def wait_run(base: str, user: str | None, project_id: str, run_id: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    state = {}
    while time.monotonic() < deadline:
        state = request(base, user, "GET", f"/v1/projects/{project_id}/runs/{run_id}/state")
        if state.get("state") in TERMINAL:
            return state
        time.sleep(2)
    raise SmokeError(f"run {run_id} did not reach a terminal state: {state}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--user", help="development identity (default dev)")
    parser.add_argument("--timeout", type=float, default=1200.0, help="run timeout in seconds")
    args = parser.parse_args(argv)
    base = args.base_url.rstrip("/")
    user = args.user
    checks: list[str] = []

    def ok(message: str) -> None:
        checks.append(message)
        print(f"  ok  {message}")

    auth_headers(base, user)
    print(f"smoke: {base}")
    wait_ready(base, timeout=120, user=user)
    ok("readyz")

    capabilities = request(base, user, "GET", "/v1/capabilities")
    if not capabilities.get("contract_digest"):
        raise SmokeError("capabilities did not report a contract digest")
    ok(f"contract {capabilities['contract_digest'][:16]}… · {capabilities['cli']['operation_count']} operations")
    check_mcp(base, user, capabilities["contract_digest"])
    ok("MCP and REST contract match")

    operations = request(base, user, "GET", "/v1/operations")["operations"]
    if len(operations) != capabilities["cli"]["operation_count"]:
        raise SmokeError("operations endpoint and contract disagree on operation count")
    ok(f"operations: {len(operations)}")

    recipes = request(base, user, "GET", "/v1/recipes")["recipes"]
    if RECIPE not in {recipe["id"] for recipe in recipes}:
        raise SmokeError(f"recipe {RECIPE} is missing")
    ok(f"recipes: {len(recipes)}")

    slug = f"smoke-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    project = request(base, user, "POST", "/v1/projects", {"name": f"Smoke {slug}", "slug": slug})
    project_id = project["id"]
    ok(f"project {project_id}")

    plan = request(
        base,
        user,
        "POST",
        f"/v1/projects/{project_id}/plans",
        {"recipe_id": RECIPE, "parameters": {}, "input_revisions": {}},
    )
    if plan["state"] != "READY":
        raise SmokeError(f"plan is {plan['state']}: {json.dumps(plan.get('preflight'))[:800]}")
    preview = plan.get("preview") or {}
    if "$OUTPUT" in " ".join(preview.get("argv") or []):
        raise SmokeError("plan preview leaked the unresolved $OUTPUT placeholder")
    ok(f"plan READY · {len(preview.get('argv') or [])} argv tokens")

    run = request(
        base,
        user,
        "POST",
        f"/v1/projects/{project_id}/runs",
        {"name": "smoke demo", "recipe_id": RECIPE, "parameters": {}, "input_revisions": {}, "plan_id": plan["id"]},
    )
    run_id = run["id"]
    ok(f"run {run_id} queued")

    state = wait_run(base, user, project_id, run_id, args.timeout)
    if state["state"] != "COMPLETED":
        raise SmokeError(f"run ended as {state['state']}: {json.dumps(state)[:800]}")
    ok(f"run COMPLETED · numerical {state['numerical_state']} · publication {state['publication_state']}")

    final = request(base, user, "GET", f"/v1/projects/{project_id}/runs/{run_id}")
    if final.get("publication_state") != "PUBLISHED":
        raise SmokeError(f"run did not publish receipts: {final.get('publication_state')}")
    ok(f"receipts: {', '.join(final.get('receipts') or []) or 'observed'}")

    artifacts = request(base, user, "GET", f"/v1/projects/{project_id}/artifacts?run_id={run_id}")["artifacts"]
    if not artifacts:
        raise SmokeError("run completed without registered artifacts")
    ok(f"artifacts: {len(artifacts)} ({', '.join(sorted({item['kind'] for item in artifacts}))})")

    events = request(base, user, "GET", f"/v1/projects/{project_id}/runs/{run_id}/events")["events"]
    types = {event["type"] for event in events}
    if not {"run.created", "run.finished"} <= types:
        raise SmokeError(f"run events are incomplete: {sorted(types)}")
    ok(f"events: {len(events)}")

    resources = request(base, user, "GET", f"/v1/projects/{project_id}/resources")["resources"]
    if not any(resource["kind"] == "run_bundle" for resource in resources):
        raise SmokeError("run bundle was not published as a resource")
    ok("run bundle resource")

    print(f"smoke: PASS ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SmokeError as error:
        print(f"smoke: FAIL: {error}", file=sys.stderr)
        raise SystemExit(1)
