"""MCP transport and schema catalog; all operations still run through the REST API."""

from __future__ import annotations

import base64
import json
import logging
import re
from contextlib import asynccontextmanager
from importlib.resources import files
from urllib.parse import quote, urlencode

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import JSONResponse

from .auth import current_principal
from .errors import ApiError
from .settings import settings

log = logging.getLogger(__name__)
MAX_BODY_BYTES = 1 << 20
MAX_RESPONSE_BYTES = 4 << 20
IDENTITY_HEADERS = ("authorization", "x-studio-user")


def _schema(value, definitions):
    if isinstance(value, list):
        return [_schema(item, definitions) for item in value]
    if not isinstance(value, dict):
        return value
    if "$ref" in value:
        return _schema(definitions[value["$ref"].rsplit("/", 1)[1]], definitions)
    return {key: _schema(item, definitions) for key, item in value.items()}


def _catalog(app):
    schema = app.openapi()
    operations = {}
    for route_path, methods in schema["paths"].items():
        if route_path.startswith("/v1/workers"):
            continue
        for verb, operation in methods.items():
            if verb not in ("get", "post", "put", "patch", "delete"):
                continue
            method = verb.upper()
            name = operation["operationId"].removesuffix(re.sub(r"\W", "_", route_path) + "_" + verb)
            properties, required = {}, []
            for group in ("path", "query", "header"):
                parameters = [
                    p
                    for p in operation.get("parameters", [])
                    if p["in"] == group and p["name"].lower() not in IDENTITY_HEADERS
                ]
                if not parameters:
                    continue
                key = "headers" if group == "header" else group
                needed = [p["name"] for p in parameters if p.get("required")]
                properties[key] = {
                    "type": "object",
                    "properties": {p["name"]: p["schema"] for p in parameters},
                    "additionalProperties": False,
                    "required": needed,
                }
                if needed:
                    required.append(key)
            body = operation.get("requestBody", {})
            if body:
                properties["body"] = body["content"]["application/json"]["schema"]
                if body.get("required"):
                    required.append("body")
            if name == "append_chunk":
                properties["body_base64"] = {
                    "type": "string",
                    "maxLength": ((MAX_BODY_BYTES + 2) // 3) * 4,
                    "description": "Base64 bytes, at most 1 MiB decoded per upload chunk.",
                }
                required.append("body_base64")
            if name in ("download_artifact", "run_output_file", "download_engine_product"):
                properties.setdefault("headers", {"type": "object", "properties": {}, "additionalProperties": False})[
                    "properties"
                ]["Range"] = {
                    "type": "string",
                    "pattern": r"^bytes=\d+-\d*$",
                    "description": "Read a byte range. Defaults to bytes=0-1048575; use Content-Range to continue.",
                }
            input_schema = _schema(
                {"type": "object", "properties": properties, "required": required, "additionalProperties": False},
                schema["components"]["schemas"],
            )
            if name in operations:
                raise RuntimeError("Duplicate MCP tool name: " + name)
            tool = types.Tool(
                name=name,
                description=f"{method} {route_path} " + operation.get("description", operation.get("summary", "")),
                inputSchema=input_schema,
                annotations=types.ToolAnnotations(
                    readOnlyHint=method == "GET",
                    destructiveHint=method != "GET",
                    idempotentHint=method == "GET",
                    openWorldHint=True,
                ),
            )
            operations[name] = (tool, method, route_path)
    return operations


class ResponseLimitError(ValueError):
    pass


async def _dispatch(app, method, path, *, query, headers, body):
    """Bound response buffering before accepting each ASGI chunk, including files."""
    status, response_headers, chunks, size = 500, {}, [], 0
    complete = anyio.Event()
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await complete.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status, response_headers, size
        if message["type"] == "http.response.start":
            status = message["status"]
            response_headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in message["headers"]}
        elif message["type"] == "http.response.body":
            size += len(message.get("body", b""))
            if size > MAX_RESPONSE_BYTES:
                raise ResponseLimitError(
                    "Response exceeds 4 MiB. Use pagination or a download byte Range; mutations must not be blindly retried."
                )
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                complete.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "root_path": "",
        "query_string": urlencode(query, doseq=True).encode(),
        "headers": [(k.lower().encode("ascii"), str(v).encode("latin-1")) for k, v in headers.items()],
        "server": ("studio.internal", 80),
        "client": ("127.0.0.1", 0),
        "state": {},
    }
    try:
        await app(scope, receive, send)
    except ResponseLimitError:
        raise
    except Exception:
        # The API's error handler has already sent the structured 500 before re-raising.
        if not chunks:
            raise
        log.warning("MCP call %s %s failed", method, path, exc_info=True)
    return status, response_headers, b"".join(chunks)


class StudioMCP:
    def __init__(self, app):
        self.app = app
        self.manager = None

    @asynccontextmanager
    async def run(self):
        operations = _catalog(self.app)
        server = Server(
            "Winding Field Studio",
            instructions="Use the same project IDs and API validation as Studio. "
            "Mutating calls can start real work or delete data; obtain user intent. Supply idempotency headers and revision confirmations when required. "
            "Read events as finite JSON snapshots. Binary uploads use body_base64; file downloads use bounded byte Range continuation.",
        )

        @server.list_tools()
        async def list_tools():
            return [value[0] for value in operations.values()]

        @server.list_resources()
        async def list_resources():
            return [
                types.Resource(uri="studio://public-scans", name="Public CT acquisitions", mimeType="application/json")
            ]

        @server.read_resource()
        async def read_resource(uri):
            if str(uri) != "studio://public-scans":
                raise ValueError("Unknown Studio resource")
            return [
                ReadResourceContents(
                    content=files("studio_api").joinpath("public_scans.json").read_text(), mime_type="application/json"
                )
            ]

        @server.call_tool()
        async def call_tool(name, arguments):
            try:
                if name not in operations:
                    raise ValueError("Unknown or worker-only operation")
                _, method, path = operations[name]
                for key, value in arguments.get("path", {}).items():
                    value = str(value)
                    if not value or value in (".", "..") or any(c in value for c in "/\\%?#\x00\r\n"):
                        raise ValueError("Path arguments must be single identifiers, not paths or URLs")
                    path = path.replace("{" + key + "}", quote(value, safe=""))
                request = server.request_context.request
                headers = {key: request.headers[key] for key in IDENTITY_HEADERS if key in request.headers}
                for key, value in arguments.get("headers", {}).items():
                    if value is None:
                        continue
                    if key.lower() in IDENTITY_HEADERS or any(c in str(value) for c in "\r\n\x00"):
                        raise ValueError("Authentication overrides and control characters are not permitted")
                    headers[key] = str(value)
                headers["Accept"] = "application/json"
                if name in ("download_artifact", "run_output_file", "download_engine_product"):
                    headers.setdefault("Range", "bytes=0-1048575")
                if name == "append_chunk":
                    body = base64.b64decode(arguments["body_base64"], validate=True)
                    headers["Content-Type"] = "application/octet-stream"
                elif "body" in arguments:
                    body = json.dumps(arguments["body"], allow_nan=False).encode()
                    headers["Content-Type"] = "application/json"
                else:
                    body = b""
                if len(body) > MAX_BODY_BYTES:
                    raise ValueError("Request body exceeds 1 MiB; split uploads into smaller chunks")
                query = {
                    key: str(value).lower() if isinstance(value, bool) else value
                    for key, value in arguments.get("query", {}).items()
                    if value is not None
                }
                status, received_headers, raw = await _dispatch(
                    self.app, method, path, query=query, headers=headers, body=body
                )
                result = {
                    "status": status,
                    "headers": {
                        k: v
                        for k, v in received_headers.items()
                        if k
                        in (
                            "content-type",
                            "content-length",
                            "content-range",
                            "accept-ranges",
                            "etag",
                            "x-correlation-id",
                        )
                    },
                }
                if not raw:
                    result["body"] = None
                elif status < 400 and name in ("download_artifact", "run_output_file", "download_engine_product"):
                    result["body_base64"] = base64.b64encode(raw).decode()
                elif "json" in received_headers.get("content-type", ""):
                    result["body"] = json.loads(raw)
                elif received_headers.get("content-type", "").startswith("text/"):
                    result["body"] = raw.decode("utf-8", errors="replace")
                else:
                    result["body_base64"] = base64.b64encode(raw).decode()
                return types.CallToolResult(
                    content=[types.TextContent(type="text", text=json.dumps(result))],
                    structuredContent=result,
                    isError=status >= 400,
                )
            except (ValueError, KeyError) as error:
                return types.CallToolResult(content=[types.TextContent(type="text", text=str(error))], isError=True)

        config = settings()
        self.manager = StreamableHTTPSessionManager(
            server,
            stateless=True,
            json_response=True,
            security_settings=TransportSecuritySettings(
                allowed_hosts=config.mcp_allowed_host_list, allowed_origins=config.mcp_allowed_origin_list
            ),
        )
        async with self.manager.run():
            yield
        self.manager = None

    async def __call__(self, scope, receive, send):
        request = Request(scope, receive)
        try:
            # The OIDC verifier may fetch signing keys synchronously on a cold cache or key rotation.
            await anyio.to_thread.run_sync(current_principal, request, request.headers.get("authorization"))
        except ApiError as error:
            await JSONResponse(
                {"error": {"code": error.code, "message": error.message}}, status_code=error.status_code
            )(scope, receive, send)
            return
        await self.manager.handle_request(scope, receive, send)
