"""Live smoke test: create a project, plan and run the real CLI demo to completion.

Requires a running Studio stack with a worker that can execute the numerical
CLI (``make dev-up``).  This exercises HTTP, the scheduler, the restricted
worker launcher, receipt observation and artifact registration; it does not
simulate any of them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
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


def request(base: str, user: str, method: str, path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    headers = {"X-Studio-User": user, "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            return json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise SmokeError(f"{method} {path} -> {error.code}: {detail[:600]}") from error


def wait_ready(base: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(base + "/readyz", timeout=10) as response:
                payload = json.loads(response.read())
                if response.status == 200 and payload.get("status") == "ready":
                    return
                last = json.dumps(payload)
        except (urllib.error.URLError, ConnectionError) as error:
            last = str(error)
        time.sleep(1)
    raise SmokeError(f"API did not become ready within {timeout:.0f}s: {last}")


def wait_run(base: str, user: str, project_id: str, run_id: str, timeout: float) -> dict:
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
    parser.add_argument("--user", default="dev")
    parser.add_argument("--timeout", type=float, default=1200.0, help="run timeout in seconds")
    args = parser.parse_args(argv)
    base = args.base_url.rstrip("/")
    user = args.user
    checks: list[str] = []

    def ok(message: str) -> None:
        checks.append(message)
        print(f"  ok  {message}")

    print(f"smoke: {base}")
    wait_ready(base, timeout=120)
    ok("readyz")

    capabilities = request(base, user, "GET", "/v1/capabilities")
    if not capabilities.get("contract_digest"):
        raise SmokeError("capabilities did not report a contract digest")
    ok(f"contract {capabilities['contract_digest'][:16]}… · {capabilities['cli']['operation_count']} operations")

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
