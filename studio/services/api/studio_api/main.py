"""Winding Field Studio API entrypoint."""

from __future__ import annotations

import ipaddress
import logging
import re
import uuid
from contextlib import asynccontextmanager

import anyio
from fastapi import Depends, FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sprezzatura.worker import QueueError, decode_json
from sqlalchemy import text
from starlette.routing import Route

from .bootstrap import seed_default_project
from .db import SessionLocal, engine, init_db
from .errors import ApiError, error_response
from .mcp_server import StudioMCP
from .result_schemas import publish_results
from .routers import admin, execution, experiments, library, mesh, projects, resources, storage, viewer, workers
from .routers import engine as engine_routes
from .services.engine import reconcile
from .services.storage_admin import storage_roots_seed
from .settings import settings

logging.basicConfig(level=settings().log_level)
log = logging.getLogger("studio")


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = settings()
    config.ensure_directories()
    init_db()
    with SessionLocal() as session:
        storage_roots_seed(session, config)
        project = seed_default_project(session, config)
        session.commit()
        if config.engine_sha256:
            reconcile(session)
    log.info(
        "studio api ready", extra={"data_root": str(config.data_root), "project": project.slug if project else None}
    )
    async with app.state.mcp.run():
        yield


async def declared_query(request: Request):
    if not request.query_params:
        return
    pending = [request.scope["route"].dependant]
    declared = set()
    while pending:
        dependant = pending.pop()
        declared.update(field.alias for field in dependant.query_params)
        pending.extend(dependant.dependencies)
    errors = [
        {"type": "extra_forbidden", "loc": ("query", key), "msg": "Extra inputs are not permitted"}
        for key in request.query_params
        if key not in declared
    ]
    if errors:
        raise RequestValidationError(errors)


class StudioAPI(FastAPI):
    def openapi(self) -> dict:
        document = super().openapi()
        if "x-studio-result-version" not in document["info"]:
            publish_results(document, native_only=settings().native_only)
        return document


app = StudioAPI(
    title="Winding Field Studio",
    version="1.2.0",
    lifespan=lifespan,
    docs_url=None if settings().env == "production" else "/docs",
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings().cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Studio-User",
        "Idempotency-Key",
        "Last-Event-ID",
        "X-Correlation-ID",
        "X-Upload-Offset",
        "Range",
        "If-Range",
    ],
    expose_headers=[
        "X-Correlation-ID",
        "X-Output-Count",
        "X-Studio-Mesh-Binding",
        "Content-Range",
        "ETag",
        "Accept-Ranges",
    ],
)


_HSTS_HEADER = "max-age=31536000; includeSubDomains"
_LOOPBACK_HEALTH_PATHS = frozenset({"/healthz", "/readyz"})


def _client_ip(request: Request) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if request.client is None or not request.client.host:
        return None
    try:
        addr = ipaddress.ip_address(request.client.host)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _forwarded_proto_is_https(request: Request) -> bool:
    values = request.headers.getlist("x-forwarded-proto")
    return len(values) == 1 and values[0].strip().lower() == "https"


def _effective_https(
    request: Request,
    trusted_networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> tuple[bool, ipaddress.IPv4Address | ipaddress.IPv6Address | None]:
    client_ip = _client_ip(request)
    if request.url.scheme.lower() == "https":
        return True, client_ip
    if client_ip is not None and any(client_ip in network for network in trusted_networks):
        return _forwarded_proto_is_https(request), client_ip
    return False, client_ip


def _apply_security_headers(response, *, require_https: bool, effective_https: bool) -> None:
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if require_https and effective_https:
        response.headers["Strict-Transport-Security"] = _HSTS_HEADER


@app.middleware("http")
async def request_context(request: Request, call_next):
    config = settings()
    effective_https, client_ip = _effective_https(request, config.trusted_proxy_networks)
    request.state.effective_scheme = "https" if effective_https else request.url.scheme
    if config.require_https and not effective_https:
        if not (request.url.path in _LOOPBACK_HEALTH_PATHS and client_ip is not None and client_ip.is_loopback):
            response = error_response(request, ApiError(426, "HTTPS_REQUIRED", "HTTPS is required"))
            _apply_security_headers(response, require_https=True, effective_https=False)
            return response
    supplied = request.headers.getlist("X-Correlation-ID")
    if supplied and (len(supplied) != 1 or not re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", supplied[0])):
        request.state.correlation_id = None
        message = "Invalid X-Correlation-ID"
        detail = {"type": "value_error", "loc": ["header", "x-correlation-id"], "msg": message}
        response = error_response(
            request, ApiError(422, "INVALID_REQUEST", message, reason_details={"errors": [detail]})
        )
        _apply_security_headers(response, require_https=config.require_https, effective_https=effective_https)
        return response
    # A generated trace belongs to the request and its audit records, never to the caller's arguments.
    correlation = supplied[0] if supplied else getattr(request.state, "correlation_id", None) or uuid.uuid4().hex
    request.state.correlation_id = correlation
    media = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if (
        request.method in {"POST", "PATCH", "PUT"}
        and request.url.path != "/mcp"
        and not (request.method == "PUT" and re.fullmatch(r"/v1/projects/[^/]+/uploads/[^/]+/chunks", request.url.path))
        and (not media or media == "application/json" or media.endswith("+json"))
    ):
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > 4 << 20:
                response = error_response(request, ApiError(413, "REQUEST_TOO_LARGE", "JSON message exceeds 4 MiB"))
                _apply_security_headers(response, require_https=config.require_https, effective_https=effective_https)
                return response
            data.extend(chunk)
        # Starlette replays the cached bytes to FastAPI after the stream is consumed.
        request._body = raw = bytes(data)
        del data
        if raw:
            try:
                await anyio.to_thread.run_sync(decode_json, raw)
            except (ValueError, RecursionError):
                response = error_response(request, ApiError(422, "INVALID_REQUEST", "Invalid or ambiguous UTF-8 JSON"))
                response.headers["X-Correlation-ID"] = correlation
                _apply_security_headers(response, require_https=config.require_https, effective_https=effective_https)
                return response
    response = await call_next(request)
    # Commit before the response leaves so a follow-up request (worker claim,
    # plan after project create) never reads the previous snapshot.
    session = getattr(request.state, "db_session", None)
    if session is not None:
        if response.status_code < 400:
            await anyio.to_thread.run_sync(session.commit)
        else:
            await anyio.to_thread.run_sync(session.rollback)
    response.headers["X-Correlation-ID"] = correlation
    _apply_security_headers(response, require_https=config.require_https, effective_https=effective_https)
    return response


@app.exception_handler(QueueError)
async def queue_error_handler(request: Request, error: QueueError):
    status = {"ENGINE_INPUT": 422, "ENGINE_ROOT": 503, "ENGINE_NOT_FOUND": 404, "ENGINE_PRODUCT_UNKNOWN": 404}
    code = "ENGINE_PRODUCT" if error.code == "ENGINE_PRODUCT_UNKNOWN" else error.code
    return error_response(request, ApiError(status.get(error.code, 409), code, str(error), field_path=error.field_path))


@app.exception_handler(ApiError)
async def api_error_handler(request: Request, error: ApiError):
    return error_response(request, error)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, error: RequestValidationError):
    details = {"errors": jsonable_encoder(error.errors())}
    return error_response(
        request, ApiError(422, "INVALID_REQUEST", "request validation failed", reason_details=details)
    )


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, error: Exception):
    # Starlette re-raises after this response, so the server log keeps the traceback.
    return error_response(request, ApiError(500, "INTERNAL_ERROR", "internal server error"))


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "service": "studio-api"}


@app.get("/readyz")
def readyz() -> JSONResponse:
    config = settings()
    checks: dict[str, object] = {}
    try:
        with engine().connect() as connection:
            connection.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as error:  # pragma: no cover - exercised by deployment checks
        checks["database"] = f"error: {type(error).__name__}"
    checks["data_root"] = "ok" if config.data_root.is_dir() else "missing"
    ready = checks["database"] == "ok" and checks["data_root"] == "ok"
    if config.native_only:
        checks["worker"] = admin.native_worker_status(config.data_root / "engine/pending")
        if checks["worker"] == "ONLINE" and config.engine_sha256:
            try:
                engine_routes.queue().check_runtime()
            except (QueueError, ApiError, OSError):
                checks["worker"] = "INCOMPATIBLE"
        ready = ready and bool(config.engine_sha256) and checks["worker"] == "ONLINE"
    return JSONResponse(
        status_code=200 if ready else 503, content={"status": "ready" if ready else "degraded", "checks": checks}
    )


for router in (
    projects.router,
    resources.router,
    mesh.router,
    viewer.router,
    storage.router,
    execution.router,
    engine_routes.router,
    experiments.router,
    admin.router,
    library.router,
    workers.router,
):
    if settings().native_only:
        # Keep archived run and experiment reads. Never dispatch a legacy job
        # or advertise its tools through OpenAPI and MCP in the native stack.
        if router is workers.router:
            continue
        archived = {
            projects.recipes,
            projects.recipe_detail,
            execution.validate,
            execution.create_plan,
            execution.create_run,
            execution.run_action,
            experiments.create_experiment,
            experiments.launch_experiment,
        }
        from fastapi import APIRouter

        router = APIRouter(routes=[route for route in router.routes if route.endpoint not in archived])
    app.include_router(router, prefix="/v1", dependencies=[] if router is workers.router else [Depends(declared_query)])

app.state.mcp = StudioMCP(app)
app.routes.append(Route("/mcp", endpoint=app.state.mcp, methods=["GET", "POST", "DELETE"], include_in_schema=False))

if settings().web_root is not None:
    from .web import mount_web

    mount_web(app, settings().web_root)


def run() -> None:
    import uvicorn

    config = settings()
    uvicorn.run(
        "studio_api.main:app",
        host=config.bind_host,
        port=int(__import__("os").environ.get("STUDIO_API_PORT", "8000")),
        log_level=config.log_level.lower(),
    )
