"""Winding Field Studio API entrypoint."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sprezzatura.worker import QueueError
from sqlalchemy import text
from starlette.routing import Route

from .bootstrap import seed_default_project
from .db import SessionLocal, engine, init_db
from .errors import ApiError, error_response
from .mcp_server import StudioMCP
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


app = FastAPI(
    title="Winding Field Studio",
    version="1.0.0",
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
        "X-Correlation-ID",
        "X-Upload-Offset",
    ],
    expose_headers=["X-Correlation-ID", "X-Output-Count"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    correlation = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex
    request.state.correlation_id = correlation
    response = await call_next(request)
    # Commit before the response leaves so a follow-up request (worker claim,
    # plan after project create) never reads the previous snapshot.
    session = getattr(request.state, "db_session", None)
    if session is not None:
        if response.status_code < 400:
            session.commit()
        else:
            session.rollback()
    response.headers["X-Correlation-ID"] = correlation
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.exception_handler(QueueError)
async def queue_error_handler(request: Request, error: QueueError):
    status = {"ENGINE_INPUT": 422, "ENGINE_ROOT": 503, "ENGINE_NOT_FOUND": 404, "ENGINE_PRODUCT_UNKNOWN": 404}
    code = "ENGINE_PRODUCT" if error.code == "ENGINE_PRODUCT_UNKNOWN" else error.code
    return error_response(request, ApiError(status.get(error.code, 409), code, str(error)))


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
            mesh.flatten_mesh,
        }
        from fastapi import APIRouter

        router = APIRouter(routes=[route for route in router.routes if route.endpoint not in archived])
    app.include_router(router, prefix="/v1")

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
