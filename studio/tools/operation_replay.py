"""Check Studio routes and worker argument vectors against an installed CLI."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / "studio"
MATRIX = ROOT / "records/compatibility.csv"
BASE_MATRIX = ROOT / "records/compatibility-59.csv"
BASE_SHA = "fdab3b526bc74b0ae0f474ea18de45bf2c5b4d1bc1627d59896f2fdb97e00a92"
HEADERS = {"X-Studio-User": "dev"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(items, key):
    result = {}
    for row in items:
        name = row[key]
        require(name and name not in result, f"missing or duplicate {key}: {name}")
        result[name] = row
    return result


def reviewed_routes():
    archived = BASE_MATRIX.read_bytes()
    require(hashlib.sha256(archived).hexdigest() == BASE_SHA, "Changed historical operation matrix")
    rows = list(csv.DictReader(archived.decode().splitlines()))
    routes = {row["host_path"]: row["operation_id"] for row in rows}
    require(
        len(rows) == len(routes) == len(set(routes.values())) == 59 and all(routes) and all(routes.values()),
        "Unexpected operation matrix",
    )
    routes["scroll surface"] = "wf.scroll_surface"
    with MATRIX.open(newline="") as stream:
        active = list(csv.DictReader(stream))
    require(
        len(active) == 60 and {row["host_path"]: row["operation_id"] for row in active} == routes,
        "Unexpected candidate operation matrix",
    )
    return routes


def capture(cli, work):
    from studio_contracts import freeze

    program = freeze.introspection_program(str(STUDIO / "packages/contracts"))
    raw = json.loads(subprocess.check_output([cli, "-I", "-c", program], cwd=work))
    require(not raw["errors"], raw["errors"])
    freeze.normalize_host_defaults(raw["captures"])
    source = {
        "cli_module_version": raw["version"],
        "parsers": raw["captures"],
        "entrypoint_errors": {},
    }
    ops = freeze.build_operations(source)
    digest = freeze.contract_digest(freeze.normalized_contract(ops, source))
    freeze.check_host_matrix(MATRIX, ops, digest)
    # Bind both inventories to the installed entry points, even for module commands.
    require(
        {(" ".join(op["invocation"]) or op["module"]): op["operation_id"] for op in ops} == reviewed_routes(),
        "installed operation paths differ from the historical inventory and reviewed extension",
    )
    contract = work / "contract.json"
    freeze.write_json(
        contract,
        {
            "schema": freeze.SCHEMA,
            "contract_digest": digest,
            "capture": source,
            "operations": ops,
            "scope": "host parser replay only",
        },
    )
    os.environ["STUDIO_CONTRACT_PATH"] = str(contract)
    return digest, indexed(ops, "operation_id")


def replay_argv():
    """Keep the real parser objects in the CLI process. Never invoke the solver."""
    import contextlib
    import io

    from studio_contracts import introspect

    parsers = []

    def keep(parser):
        parsers.append(parser)
        return len(parsers) - 1

    introspect.parser_dict = keep
    with contextlib.redirect_stdout(io.StringIO()) as output:
        introspect.main()
    raw = json.loads(output.getvalue())
    require(not raw["errors"], raw["errors"])
    available = {key: parsers[value] for key, value in raw["captures"].items()}
    for op, case in json.load(sys.stdin).items():
        tail = case["args"]
        key = "root"
        if case["module"]:
            key = case["module"].rsplit(".", 1)[-1]
        elif tail[0] in available:
            key = tail[0]
            tail = tail[1:]
            if case["source"] == "winding_field.surface_workflow":
                key = "prepared.surface"
        try:
            available[key].parse_args(tail)
        except SystemExit as exc:
            raise ValueError(f"CLI rejected {op} via {key}") from exc


def worker_arguments(ops, work):
    from studio_adapters.generic import validate_parameters
    from studio_adapters.registry import registry
    from studio_worker.launcher import containerize, validate_cli_argv

    sys.path.insert(0, str(STUDIO / "tests/integration"))
    from candidate_contract import _required_value

    args = {}
    for op, spec in ops.items():
        adapter = registry().get(op)
        values = {name: _required_value(name, p, work) for name, p in spec["parameters"].items() if p["required"]}
        require(validate_parameters(adapter, values).ok, f"invalid sample {op}")
        bad = validate_parameters(adapter, {**values, "__invalid_studio_option": True})
        require(
            any(e.code == "UNKNOWN_PARAMETER" for e in bad.errors),
            f"unknown option accepted by {op}",
        )
        command = adapter.compile(values, "candidate")
        tail = validate_cli_argv(command.argv)
        image = "wf-cli@sha256:" + "a" * 64
        env = {
            "STUDIO_WORKER_CONTAINER_IMAGE": image,
            "STUDIO_ENV": "production",
            "STUDIO_OPERATION_ID": op,
        }
        docker = containerize(command.argv, env, work, output_path=command.output_path)
        invocation = spec["invocation"]
        module = spec["module"]
        if module:
            expected = [
                "--entrypoint",
                "/opt/winding-field/bin/python",
                image,
                "-I",
                "-m",
                module,
                *tail,
            ]
        else:
            require(
                invocation and tail[: len(invocation)] == invocation,
                f"wrong operation {op}",
            )
            expected = [image, *tail]
        require(
            docker[-len(expected) :] == expected and f"studio.operation={op}" in docker,
            f"wrong worker route {op}",
        )
        args[op] = {"args": tail, "module": module, "source": spec["source"]}
    return args


def mcp(client, method, params):
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "method": method, "id": 1, "params": params},
        headers={
            **HEADERS,
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2025-11-25",
        },
    )
    response.raise_for_status()
    return response.json()["result"]


def catalog(client, name):
    api = client.get("/v1/" + name, headers=HEADERS)
    api.raise_for_status()
    result = mcp(client, "tools/call", {"name": name, "arguments": {}})
    require(
        not result["isError"] and result["structuredContent"]["body"] == api.json(),
        f"REST/MCP mismatch for {name}",
    )
    return api.json()


def web_routes(tools, schema, screens):
    """Verify the generated client binding actually referenced by each screen."""
    for tool, method, path, screen in (
        ("operations", "get", "/v1/operations", "Catalog"),
        ("recipes", "get", "/v1/recipes", "Catalog"),
        ("create_plan", "post", "/v1/projects/{project_id}/plans", "Plan"),
        (
            "run_action",
            "post",
            "/v1/projects/{project_id}/runs/{run_id}/actions",
            "Run",
        ),
    ):
        require(
            tools[tool]["description"].split()[:2] == [method.upper(), path],
            f"wrong MCP path for {tool}",
        )
        routes = [
            line.split(":")[0].strip()
            for line in schema.splitlines()
            if f'method: "{method}", path: "{path}"' in line
        ]
        require(
            len(routes) == 1 and f'"{routes[0]}"' in screens[screen],
            f"wrong generated client route for {tool}",
        )


def seed_host(project, host, label="invalid", state="COMPLETED"):
    from studio_api.db import SessionLocal
    from studio_api.models import Run
    from studio_api.services.paths import run_output_path

    with SessionLocal() as session:
        run = Run(
            project_id=project,
            name=f"{host}-{label}",
            operation_id=host,
            workspace_rel=host,
            state=state,
            created_by="dev",
        )
        session.add(run)
        session.commit()
        run_output_path(run.id).mkdir(parents=True)
        return run.id, run.revision


def rejected(client, op, tool, path, body, status, code):
    url = f"/v1/projects/{path['project_id']}"
    url += f"/runs/{path['run_id']}/actions" if "run_id" in path else "/plans"
    response = client.post(url, headers=HEADERS, json=body)
    require(
        response.status_code == status,
        f"unexpected REST status for {op}: {response.text[:300]}",
    )
    error = response.json()["error"]
    require(
        error["code"] == code and error.get("operation_id") in (op, None, "wf.run" if op == "wf.resume" else op),
        f"wrong rejection for {op}: {error}",
    )
    result = mcp(client, "tools/call", {"name": tool, "arguments": {"path": path, "body": body}})
    content = result["structuredContent"]
    require(
        result["isError"]
        and content["status"] == status
        and all(
            content["body"]["error"][key] == error[key]
            for key in ("code", "operation_id", "field_path", "message")
        ),
        f"REST/MCP rejection mismatch for {op}",
    )
    return code


def accepted_action(client, project, op, host, action):
    """Pair REST dispatch with an MCP retry against the same run revision."""
    run, revision = seed_host(project, host, op, "PAUSED" if action == "resume" else "COMPLETED")
    body = {"action": action, "expected_revision": revision}
    if action == "stage":
        body["payload"] = {"operation_id": op}
    url = f"/v1/projects/{project}/runs/{run}/actions"
    response = client.post(url, headers=HEADERS, json=body)
    require(
        response.status_code == 202,
        f"REST dispatch failed for {op} on {host}: {response.text[:300]}",
    )
    receipt = response.json()
    expected = receipt["result"]["stage"] if action == "stage" else receipt["result"]["route"]["operation_id"]
    require(
        not receipt["replayed"] and receipt["run_state"] == "QUEUED" and expected == op,
        f"misrouted {op}",
    )
    path = {"project_id": project, "run_id": run}
    result = mcp(
        client,
        "tools/call",
        {"name": "run_action", "arguments": {"path": path, "body": body}},
    )
    content = result["structuredContent"]
    require(
        not result["isError"] and content["status"] == 202 and content["body"] == {**receipt, "replayed": True},
        f"action replay failed for {op}",
    )
    return "QUEUED_AND_REPLAYED"


def stable_preflight(data):
    """The metadata write between plan requests can change the free byte count."""
    for issue in data["errors"]:
        if issue["code"] == "INSUFFICIENT_STORAGE":
            free = issue["reason_details"].pop("free_bytes")
            require(isinstance(free, int) and free >= 0, "invalid storage observation")
    return data


def empty_plan(client, project, op, recipe, digest):
    """No resources exist in the test project. Neither transport may authorize execution."""
    body = {"recipe_id": recipe}
    response = client.post(f"/v1/projects/{project}/plans", headers=HEADERS, json=body)
    data = response.json()
    result = mcp(
        client,
        "tools/call",
        {
            "name": "create_plan",
            "arguments": {"path": {"project_id": project}, "body": body},
        },
    )
    content = result["structuredContent"]
    require(content["status"] == response.status_code, f"plan status differs for {recipe}")
    if response.status_code == 422:
        code = "MESH_SOURCE_REQUIRED" if recipe == "prepared.field.mesh" else "INPUT_REQUIRED"
        require(
            result["isError"]
            and data["error"]["code"] == code
            and all(
                content["body"]["error"][key] == data["error"][key]
                for key in ("code", "operation_id", "field_path", "message")
            ),
            f"missing input mismatch for {recipe}",
        )
        return code
    require(
        response.status_code == 201
        and not result["isError"]
        and data["operation_id"] == op
        and data["contract_digest"] == digest
        and data["recipe_id"] == recipe
        and data["state"] == "INVALID"
        and data["preflight"]["errors"],
        f"invalid plan expected for {recipe}",
    )
    require(
        stable_preflight(content["body"]["preflight"]) == stable_preflight(data["preflight"]),
        f"preflight differs for {recipe}",
    )
    for key in ("state", "operation_id", "recipe_id", "contract_digest"):
        require(content["body"][key] == data[key], f"plan {key} differs for {recipe}")
    return "INVALID_PLAN"


def routes(ops, digest):
    """Keep science offline even when a preview server runs on the same host."""
    import httpx
    from studio_api.services import science

    def offline(request):
        raise httpx.ConnectError("offline operation replay", request=request)

    with httpx.Client(base_url="http://offline", transport=httpx.MockTransport(offline)) as unavailable:
        science.use_client(unavailable)
        try:
            return replay_routes(ops, digest)
        finally:
            science.use_client(None)


def replay_routes(ops, digest):
    from fastapi.testclient import TestClient
    from studio_adapters.stages import ACTION_OPERATIONS, stage_hosts
    from studio_api.main import app

    with TestClient(app) as client:
        inventory = catalog(client, "operations")
        recipes = indexed(catalog(client, "recipes")["recipes"], "id")
        tools = indexed(mcp(client, "tools/list", {})["tools"], "name")
        src = STUDIO / "apps/web/src"
        web_routes(
            tools,
            (src / "api/schema.ts").read_text(),
            {
                screen: (src / "screens" / f"{screen}.tsx").read_text()
                for screen in ("Catalog", "Plan", "Run")
            },
        )
        require(inventory["contract_digest"] == digest, "wrong API contract")
        advertised = indexed(inventory["operations"], "operation_id")
        coverage = indexed(inventory["coverage"], "operation_id")
        require(ops.keys() == advertised.keys() == coverage.keys(), "operation set differs")
        project = client.get("/v1/projects", headers=HEADERS).json()["projects"][0]["id"]
        result = {}
        hosts = {}
        for op, spec in sorted(ops.items()):
            route = coverage[op]
            require(
                route["implementation_status"] == "IMPLEMENTED" and route["endpoint"] and route["screen"],
                f"incomplete route {op}",
            )
            require(
                all(advertised[op][key] == spec[key] for key in advertised[op]),
                f"API schema differs for {op}",
            )
            result[op] = {
                "endpoint": route["endpoint"],
                "rejections": {},
                "dispatch": {},
            }
        for recipe_id, recipe in recipes.items():
            op = recipe["operation_id"]
            require(
                recipe_id in coverage[op]["endpoint"].split(),
                f"unregistered recipe {recipe_id}",
            )
            require(
                recipe["parameters"]["properties"].keys() == ops[op]["parameters"].keys(),
                f"recipe flags differ for {recipe_id}",
            )
            detail = client.get(f"/v1/recipes/{recipe_id}", headers=HEADERS)
            detail.raise_for_status()
            result_rpc = mcp(
                client,
                "tools/call",
                {
                    "name": "recipe_detail",
                    "arguments": {"path": {"recipe_id": recipe_id}},
                },
            )
            require(
                not result_rpc["isError"] and result_rpc["structuredContent"]["body"] == detail.json() == recipe,
                f"recipe mismatch {recipe_id}",
            )
            result[op]["dispatch"][recipe_id] = empty_plan(client, project, op, recipe_id, digest)
            code = "PARAMETER_NOT_ALLOWED" if op == "wf.tifxyz_build" else "SERVER_OWNED_PATH"
            result[op]["rejections"][recipe_id] = rejected(
                client,
                op,
                "create_plan",
                {"project_id": project},
                {"recipe_id": recipe_id, "parameters": {"output": "unmanaged"}},
                422,
                code,
            )
        for op, row in result.items():
            for host in stage_hosts(op):
                if host not in hosts:
                    hosts[host] = seed_host(project, host)
                run, revision = hosts[host]
                body = {
                    "action": "stage",
                    "expected_revision": revision,
                    "payload": {
                        "operation_id": op,
                        "parameters": {"output": "unmanaged"},
                    },
                }
                row["rejections"]["stage:" + host] = rejected(
                    client,
                    op,
                    "run_action",
                    {"project_id": project, "run_id": run},
                    body,
                    422,
                    "STAGE_PARAMETER_NOT_ALLOWED",
                )
                row["dispatch"]["stage:" + host] = accepted_action(client, project, op, host, "stage")
            if op in ACTION_OPERATIONS:
                if "wf.run" not in hosts:
                    hosts["wf.run"] = seed_host(project, "wf.run")
                run, revision = hosts["wf.run"]
                action = ACTION_OPERATIONS[op]
                row["rejections"][action] = rejected(
                    client,
                    op,
                    "run_action",
                    {"project_id": project, "run_id": run},
                    {"action": action, "expected_revision": revision},
                    409,
                    "ACTION_NOT_ALLOWED",
                )
                row["dispatch"][action] = accepted_action(client, project, op, "wf.run", action)
        return result


def report(digest, ops, rows):
    extension = "wf.scroll_surface"
    require(
        len(ops) == 60 and extension in ops and ops.keys() == rows.keys(),
        "incomplete host replay",
    )
    stage = "stage:wf.scroll_plan"
    require(
        rows[extension]["dispatch"] == {stage: "QUEUED_AND_REPLAYED"}
        and rows[extension]["rejections"] == {stage: "STAGE_PARAMETER_NOT_ALLOWED"}
        and ops[extension]["invocation"] == ["scroll", "surface"],
        "incomplete scroll.surface stage replay",
    )
    counts = Counter()
    for op, spec in ops.items():
        row = rows[op]
        require(
            row["rejections"] and row["rejections"].keys() == row["dispatch"].keys(),
            f"no dispatch test for {op}",
        )
        if op != extension:
            counts.update(row["dispatch"].values())
        row["cli"] = {
            "invocation": spec["invocation"],
            "module": spec["module"],
            "parser": "ACCEPTED",
        }
    require(
        counts
        == Counter(
            INVALID_PLAN=45,
            INPUT_REQUIRED=25,
            MESH_SOURCE_REQUIRED=1,
            QUEUED_AND_REPLAYED=12,
        ),
        "route count differs: " + str(counts),
    )
    return {
        "schema": "sprezzatura-host-operation-replay-v2",
        "status": "HOST_CHECKS_PASSED",
        "qualified": False,
        "browser": "NOT_RUN",
        "container_execution": "NOT_RUN",
        "science": "NOT_RUN",
        "preflight_runtime": "OFFLINE",
        "web": "STATIC_CLIENT_BINDINGS",
        "parser_digest": digest,
        "host_matrix_sha256": hashlib.sha256(MATRIX.read_bytes()).hexdigest(),
        "counts": dict(counts),
        "operations": {op: row for op, row in rows.items() if op != extension},
        "extensions": {extension: rows[extension]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cli = args.cli_python.absolute()
    target = args.output.absolute()
    require(not target.exists(), "choose a new output file")
    for name in list(os.environ):
        if name.startswith(("STUDIO_", "WINDING_FIELD_")):
            del os.environ[name]
    sys.path.insert(0, str(ROOT))
    for parent in ("services", "packages"):
        sys.path[:0] = [str(p) for p in sorted((STUDIO / parent).iterdir()) if p.is_dir()]
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        os.chdir(work)
        os.environ.update(
            STUDIO_NATIVE_ONLY="0",
            STUDIO_DATABASE_URL="sqlite:///" + str(work / "replay.db"),
            STUDIO_DATA_ROOT=str(work / "data"),
            STUDIO_MCP_ALLOWED_HOSTS="testserver",
            STUDIO_LOG_LEVEL="WARNING",
        )
        digest, ops = capture(cli, work)
        arguments = worker_arguments(ops, work)
        program = f"import sys;sys.path[:0]={[str(ROOT), str(STUDIO / 'packages/contracts')]!r};from studio.tools.operation_replay import replay_argv;replay_argv()"
        subprocess.run(
            [cli, "-I", "-c", program],
            input=json.dumps(arguments),
            text=True,
            check=True,
        )
        rows = routes(ops, digest)
        evidence = report(digest, ops, rows)
        with target.open("x") as f:
            json.dump(evidence, f, indent=2, sort_keys=True)
            f.write("\n")
        print(len(rows), "host operations checked", evidence["counts"])


if __name__ == "__main__":
    main()
