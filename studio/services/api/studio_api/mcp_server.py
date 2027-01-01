"""MCP transport and schema catalog; all operations still run through the REST API."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from importlib.resources import files
from urllib.parse import quote, unquote, urlencode

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from sprezzatura.worker import decode_json
from starlette.requests import Request
from starlette.responses import JSONResponse

from .auth import current_principal
from .errors import ApiError
from .result_schemas import DOWNLOADS, RESPONSE_HEADERS, operation_name, output_schema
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


def _parameter_schema(parameter):
    schema = parameter["schema"]
    if parameter["in"] == "path":
        return schema
    return {
        "anyOf": [*schema.get("anyOf", [schema]), {"type": ["string", "number", "boolean", "null"]}],
        "description": "HTTP scalar. Null omits the parameter. The API validates the wire value.",
    }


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
            name = operation_name(operation, route_path, verb)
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
                    "properties": {p["name"]: _parameter_schema(p) for p in parameters},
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
            headers = properties.setdefault(
                "headers", {"type": "object", "properties": {}, "additionalProperties": False}
            )["properties"]
            correlation = {
                "type": ["string", "number", "boolean", "null"],
                "pattern": r"^[A-Za-z0-9._:-]{1,64}$",
                "description": "Convert scalars to HTTP text before validation. Null omits the header.",
            }
            headers["X-Correlation-ID"] = correlation
            headers["x-correlation-id"] = correlation
            if name in DOWNLOADS:
                headers["Range"] = {
                    "type": "string",
                    "maxLength": 4096,
                    "pattern": r"^bytes=(?:[0-9]+-[0-9]*|-[0-9]+)(?:, *(?:[0-9]+-[0-9]*|-[0-9]+))*$",
                    "description": "Defaults to bytes=0-1048575. For 206, continue to the Content-Range total with If-Range set to the first ETag. Discard partial data on a 200 or changed mesh binding.",
                }
                headers["If-Range"] = {"type": "string", "maxLength": 256}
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
                outputSchema=output_schema(name, operation, schema["components"]["schemas"]),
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


def iter_download(
    read: Callable[[dict[str, str]], dict], *, binding: str | None = None, sha256: str | None = None
) -> Iterator[bytes]:
    """Read structuredContent for one fixed tool and path. Publish only after the iterator finishes."""
    offset = 0
    total = etag = None
    digest = hashlib.sha256()
    while True:
        headers = {"Range": f"bytes={offset}-{offset + MAX_BODY_BYTES - 1}"}
        if etag:
            headers["If-Range"] = etag
        result = read(headers)
        meta = result.get("headers", {})
        match = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", meta.get("content-range", ""))
        if result.get("status") != 206 or not match:
            raise ValueError("Expected a single partial download")
        start, end, size = map(int, match.groups())
        if not offset:
            total, etag = size, meta.get("etag")
            if not etag or etag.startswith("W/"):
                raise ValueError("Missing strong download ETag")
            if binding is None:
                binding = meta.get("x-studio-mesh-binding")
        if size != total or etag != meta.get("etag") or binding != meta.get("x-studio-mesh-binding"):
            raise ValueError("Download version changed")
        chunk = base64.b64decode(result.get("body_base64", ""), validate=True)
        if start != offset or not start <= end < min(size, start + MAX_BODY_BYTES) or len(chunk) != end - start + 1:
            raise ValueError("Invalid download range")
        digest.update(chunk)
        offset = end + 1
        if offset == size and sha256 is not None and digest.hexdigest() != sha256:
            raise ValueError("Download SHA-256 mismatch")
        yield chunk
        if offset == size:
            return


async def _dispatch(app, method, path, *, query, headers, body, correlation_id=None, scheme="http"):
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
        "scheme": scheme,
        "path": unquote(path, errors="strict"),
        "raw_path": path.encode("ascii"),
        "root_path": "",
        "query_string": urlencode(query, doseq=True).encode(),
        "headers": [(k.lower().encode("ascii"), str(v).encode("latin-1")) for k, v in headers.items()],
        "server": ("studio.internal", 443 if scheme == "https" else 80),
        "client": ("127.0.0.1", 0),
        "state": {"correlation_id": correlation_id},
    }
    try:
        await app(scope, receive, send)
    except ResponseLimitError:
        raise
    except Exception:
        # The API's error handler has already sent the structured 500 before re-raising.
        if not complete.is_set():
            raise ValueError("Incomplete API response") from None
        if status < 400:
            raise
        log.warning("MCP call %s %s failed", method, path, exc_info=True)
    if not complete.is_set() or int(response_headers.get("content-length", size)) != size:
        raise ValueError("Incomplete API response")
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

        # Validate the transport envelope here. FastAPI owns field validation and its 422 details.
        @server.call_tool(validate_input=False)
        async def call_tool(name, arguments):
            try:
                if name not in operations:
                    raise ValueError("Unknown or worker-only operation")
                tool, method, path = operations[name]
                fields = tool.inputSchema["properties"]
                if arguments.keys() - fields.keys():
                    raise ValueError("Unknown tool argument")
                for group in ("path", "query", "headers"):
                    values = arguments.get(group, {})
                    if not isinstance(values, dict) or any(isinstance(v, (list, dict)) for v in values.values()):
                        raise ValueError("Expected scalar HTTP parameters")
                    allowed = fields.get(group, {}).get("properties", {})
                    if group == "path" and values.keys() != allowed.keys():
                        raise ValueError("Expected all path identifiers")
                    if group == "headers" and values.keys() - allowed.keys():
                        raise ValueError("Unknown request header")
                for key, value in arguments.get("path", {}).items():
                    if not isinstance(value, str) or not value or value in (".", ".."):
                        raise ValueError("Expected a single path identifier")
                    if any(c in value for c in "/\\%?#\x00\r\n"):
                        raise ValueError("Path arguments must be single identifiers, not paths or URLs")
                    path = path.replace("{" + key + "}", quote(value, safe=""))
                request = server.request_context.request
                headers = {
                    key: request.headers[key]
                    for key in (*IDENTITY_HEADERS, "x-correlation-id")
                    if key in request.headers
                }
                for key, value in arguments.get("headers", {}).items():
                    if value is None:
                        continue
                    if key.lower() in IDENTITY_HEADERS or re.search(r"[\x00-\x1f\x7f]", str(value)):
                        raise ValueError("Authentication overrides and control characters are not permitted")
                    if key.lower() == "x-correlation-id":
                        key = key.lower()
                        value = str(value)
                        if headers.get(key, value) != value:
                            raise ValueError("Conflicting X-Correlation-ID")
                    if key in ("Range", "If-Range"):
                        rule = fields["headers"]["properties"][key]
                        if not isinstance(value, str) or len(value) > rule["maxLength"]:
                            raise ValueError("Invalid range header")
                        if key == "Range" and not re.fullmatch(rule["pattern"], value):
                            raise ValueError("Invalid byte range")
                    headers[key] = str(value)
                headers["Accept"] = "application/json"
                if name in DOWNLOADS:
                    headers.setdefault("Range", "bytes=0-1048575")
                if name == "append_chunk":
                    if not isinstance(arguments.get("body_base64"), str):
                        raise ValueError("Expected a base64 upload chunk")
                    body = base64.b64decode(arguments["body_base64"], validate=True)
                    headers["Content-Type"] = "application/octet-stream"
                elif "body" in arguments:
                    body = json.dumps(
                        arguments["body"], allow_nan=False, ensure_ascii=False, separators=(",", ":")
                    ).encode()
                    headers["Content-Type"] = "application/json"
                else:
                    body = b""
                if len(body) > MAX_BODY_BYTES:
                    raise ValueError("Request body exceeds 1 MiB; split uploads into smaller chunks")
                declared = fields.get("query", {}).get("properties", {})
                query = {
                    key: str(value).lower() if isinstance(value, bool) else value
                    for key, value in arguments.get("query", {}).items()
                    if value is not None or key not in declared
                }
                status, received_headers, raw = await _dispatch(
                    self.app,
                    method,
                    path,
                    query=query,
                    headers=headers,
                    body=body,
                    correlation_id=request.state.correlation_id,
                    scheme=getattr(request.state, "effective_scheme", request.url.scheme),
                )
                result = {
                    "status": status,
                    "headers": {k: v for k, v in received_headers.items() if k in RESPONSE_HEADERS},
                }
                if not raw:
                    result["body"] = None
                elif status < 400 and name in DOWNLOADS:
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
        if request.method == "POST":
            raw = bytearray()
            async for chunk in request.stream():
                if len(raw) + len(chunk) > 4 << 20:
                    await JSONResponse({"error": "MCP message too large"}, 413)(scope, receive, send)
                    return
                raw.extend(chunk)
            try:
                decode_json(bytes(raw))
            except (ValueError, RecursionError):
                await JSONResponse({"error": "Invalid or ambiguous UTF-8 JSON"}, 422)(scope, receive, send)
                return

            async def replay():
                nonlocal raw
                if raw is not None:
                    body, raw = raw, None
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await self.manager.handle_request(scope, replay, send)
        else:
            await self.manager.handle_request(scope, receive, send)
