"""Publish project-owned inputs to the private Sprezzatura C++ queue."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import uuid
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Header, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ..audit import audit
from ..auth import DbSession
from ..errors import ApiError
from ..models import ResourceRevision
from ..services import idempotency
from ..services.resources import resolve_revision_path
from ..settings import settings
from .deps import OperatorProject, ViewerProject

router = APIRouter(prefix="/projects/{project_id}/engine", tags=["engine"])
RequestKey = Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=200)]
RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Iterations = Annotated[int, Field(strict=True, ge=0, le=1_000_000)]
Stage = Literal["prepare", "field", "mesh", "flatten", "render"]
Operations = Literal[
    "run", "prepared build", "sheets", "scroll prepare", "scroll solve", "scroll run", "scroll tiles", "scroll merge"
]


class StartEngine(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Operations = "run"
    recipe: dict[str, JsonValue]
    inputs: dict[str, str] = Field(min_length=1, max_length=256)
    source: dict[str, JsonValue] | None = None
    iterations: Iterations | None = None
    until: Stage | None = None


class ContinueEngine(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["resume", "verify"]
    iterations: Iterations | None = None
    until: Stage | None = None
    chunk: Annotated[int, Field(strict=True, ge=1, le=65536)] | None = None


PRODUCTS = {
    "mesh.obj": "mesh/data/mesh.obj",
    "field.npy": "field/data/field.npy",
    "observed.npy": "prepare/data/observed.npy",
    "uv.obj": "flatten/data/uv.obj",
    "xyz.npy": "flatten/data/xyz.npy",
    "mask.npy": "flatten/data/mask.npy",
    "normals.npy": "flatten/data/normals.npy",
}


def invalid(message: str):
    return ApiError(422, "ENGINE_INPUT", message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(value) -> bytes:
    try:
        data = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    except (RecursionError, ValueError) as exc:
        raise invalid("Invalid native JSON") from exc
    if len(data) > 1 << 20:
        raise invalid("Native JSON exceeds 1 MiB")
    return data


def private(path: Path) -> Path:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ApiError(503, "ENGINE_ROOT", "Expected an owned private queue directory")
    return path


def root_dir() -> Path:
    root = settings().data_root / "engine"
    if not settings().engine_sha256 or not root.exists():
        raise ApiError(503, "ENGINE_UNAVAILABLE", "Configure the native worker and its executable digest")
    return private(root)


def project_dir(project_id: str) -> Path:
    folder = root_dir() / digest(project_id.encode())
    folder.mkdir(mode=0o700, exist_ok=True)
    return private(folder)


def sync_dir(folder: Path):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path: Path, data: bytes):
    with path.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def stage_inputs(session, project_id, work, bindings):
    total = 0
    for name, revision_id in bindings.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,126}\.(npy|npz|bin|tif|tiff|obj|ply)", name):
            raise invalid("Bind a simple local data filename to each revision")
        path = resolve_revision_path(session, project_id, revision_id)
        revision = session.get(ResourceRevision, revision_id)
        total += revision.bytes
        if total > settings().max_import_bytes or path.is_symlink() or not path.is_file():
            raise invalid("Expected bounded regular files")
        sha = hashlib.sha256()
        with path.open("rb") as source, (work / name).open("xb") as target:
            size = 0
            while block := source.read(1 << 20):
                size += len(block)
                if size > revision.bytes:
                    raise invalid("Revision size changed")
                sha.update(block)
                target.write(block)
            if size != revision.bytes or sha.hexdigest() != revision.content_sha256:
                raise invalid("Revision checksum changed")
            target.flush()
            os.fsync(target.fileno())


def options(op, payload):
    args = []
    if payload.until:
        if op not in ("run", "resume"):
            raise invalid("A stage requires a workflow")
        args.extend(["--until", payload.until])
    if payload.iterations is not None:
        if op in ("scroll prepare", "scroll merge") or op.endswith("verify"):
            raise invalid("This operation has no iteration budget")
        flag = "--sweeps" if op in ("scroll run", "scroll solve") else "--iterations"
        args.extend([flag, str(payload.iterations)])
    if isinstance(payload, ContinueEngine) and payload.chunk is not None:
        if not op.endswith("verify"):
            raise invalid("A chunk requires verification")
        args.extend(["--chunk", str(payload.chunk)])
    return args


def begin_request(session, context, payload, key, run_id="start"):
    scope = f"engine:{context.project.id}:{run_id}"
    return idempotency.begin(session, scope, key, digest(encode(payload.model_dump())))


def publish(session, context, folder, metadata, op, payload, request_record, manifest=None):
    root = root_dir()
    queue = private(root / "pending")
    inbox = private(queue / "inbox")
    work = folder / "work"
    attempt = uuid.uuid4().hex
    argv = ["sprezzatura", *op.split(), "--output", "product", *options(op, payload)]
    assignment = dict(
        schema="sprezzatura-attempt-v1",
        attempt_id=attempt,
        workspace=str(work.relative_to(root)),
        workspace_only=True,
        output_path="product",
        binary_sha256=settings().engine_sha256,
        argv=argv,
    )
    if "cuda_sha256" in metadata:
        if metadata["cuda_sha256"] != settings().engine_cuda_sha256:
            raise ApiError(409, "ENGINE_CHANGED", "The original CUDA plugin is required")
        assignment["cuda_sha256"] = metadata["cuda_sha256"]
    if op.startswith("prepared "):
        argv.extend(["--engine", "native"])
    if op == metadata["operation"] or (op == "scroll verify" and metadata["operation"] == "scroll solve"):
        argv.extend(["--config", "recipe.json"])
        assignment["config_sha256"] = metadata["config_sha256"]
        if op == "scroll run":
            assignment["source_sha256"] = metadata["source_sha256"]
    if manifest:
        assignment["manifest_sha256"] = manifest
    raw = encode(assignment)
    metadata.update(
        attempt_id=attempt,
        command=op,
        binary_sha256=settings().engine_sha256,
        assignment_sha256=digest(raw),
        argv_sha256=digest("\0".join(argv).encode()),
    )
    audit(
        session,
        project_id=context.project.id,
        actor=context.principal.subject,
        action="engine.submit",
        object_type="engine_run",
        object_id=folder.name,
        detail=metadata.copy(),
    )
    response = {"run_id": folder.name, "attempt_id": attempt, "status": "QUEUED"}
    idempotency.store(
        session,
        request_record,
        response_code=202,
        response=response,
        resource_type="engine_run",
        resource_id=folder.name,
    )
    session.flush()
    tmp = inbox / ("." + attempt)
    write(tmp, raw)
    record = folder / ("." + attempt)
    write(record, encode(metadata))
    os.replace(record, folder / "current.json")
    sync_dir(folder)
    # UUIDs are generated here. Never replace a published attempt.
    final = inbox / (attempt + ".json")
    if final.exists():
        raise ApiError(409, "ENGINE_CONFLICT", "Attempt already published")
    tmp.rename(final)
    sync_dir(inbox)
    return response


def read_run(folder):
    if not folder.exists() or not (private(folder) / "current.json").is_file():
        raise ApiError(404, "ENGINE_NOT_FOUND", "Unknown native run")
    meta = json.loads((folder / "current.json").read_bytes())
    attempt = meta["attempt_id"]
    queue = root_dir() / "pending"
    results = queue / "results" / attempt
    response = {"run_id": folder.name, **meta}
    if not results.exists():
        rejection = queue / "rejected" / attempt / "event.json"
        if rejection.exists():
            event = json.loads(rejection.read_bytes())
            if event.get("status") != "REJECTED" or event.get("entry") != attempt + ".json":
                raise ApiError(409, "ENGINE_RECEIPT", "Invalid queue rejection")
            return {**response, "status": "REJECTED"}
        running = (queue / "claimed" / (attempt + ".json")).exists()
        return {**response, "status": "RUNNING" if running else "QUEUED"}
    event = json.loads((results / "event.json").read_bytes())
    raw = (results / "result.json").read_bytes()
    mismatch = ApiError(409, "ENGINE_RECEIPT", "Native receipt failed integrity checks")
    if event.get("schema") != "sprezzatura-queue-event-v1" or digest(raw) != event.get("result_sha256"):
        raise mismatch
    result = json.loads(raw)
    for record in (event, result):
        if record.get("attempt_id") != attempt or record.get("assignment_sha256") != meta["assignment_sha256"]:
            raise mismatch
    status = event["status"]
    if status in ("FAILED", "RECONCILIATION_REQUIRED"):
        if result.get("status") != status:
            raise mismatch
        return {**response, "status": status}
    identity = result.get("process_identity", {})
    if (
        result.get("schema") != "sprezzatura-completion-v1"
        or identity.get("binary_sha256") != meta["binary_sha256"]
        or result.get("cuda_sha256") != meta.get("cuda_sha256")
        or identity.get("argv_sha256") != meta["argv_sha256"]
        or result.get("exit_code") != event.get("exit_code")
        or {0: "SUCCEEDED", 3: "PAUSED", 4: "AUDIT_FAILED"}.get(event["exit_code"]) != status
        or not re.fullmatch("[0-9a-f]{64}", result.get("manifest_sha256", ""))
    ):
        raise mismatch
    products = result.get("products", {})
    if not isinstance(products, dict) or any(
        path not in PRODUCTS.values() or not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
        for path, value in products.items()
    ):
        raise mismatch
    return {
        **response,
        "status": status,
        "manifest_sha256": result["manifest_sha256"],
        "result": result["result"],
        "products": {Path(path).name: value for path, value in products.items()},
    }


@router.post("/runs", status_code=202)
def start_engine_run(
    payload: StartEngine, context: OperatorProject, session: DbSession, idempotency_key: RequestKey = None
) -> dict:
    """Queue a native recipe. Bind local data filenames to registered project revision IDs."""
    if (payload.operation == "scroll run") != (payload.source is not None):
        raise invalid("Supply a source recipe only for scroll run")
    if payload.source is not None and payload.recipe.get("source") != "source.json":
        raise invalid("The volume source must be source.json")
    options(payload.operation, payload)
    record = begin_request(session, context, payload, idempotency_key)
    if record and record.response:
        return record.response
    solver = payload.recipe.get("solver")
    cuda = isinstance(solver, dict) and solver.get("device", "cpu") != "cpu"
    if cuda:
        if (
            payload.operation != "run"
            or solver.get("device") != "cuda:0"
            or solver.get("mode") != "resident"
            or solver.get("method", "pcg") != "pcg"
            or solver.get("dtype", "float64") != "float64"
            or solver.get("preconditioner", "jacobi") != "jacobi"
        ):
            raise invalid("CUDA requires run with resident FP64 Jacobi PCG on cuda:0")
        if not settings().engine_cuda_sha256:
            raise invalid("This queue has no authorized CUDA field plugin")
    folder = project_dir(context.project.id) / uuid.uuid4().hex
    folder.mkdir(mode=0o700)
    work = folder / "work"
    work.mkdir(mode=0o700)
    try:
        stage_inputs(session, context.project.id, work, payload.inputs)
        recipe = encode(payload.recipe)
        write(work / "recipe.json", recipe)
        meta = dict(operation=payload.operation, inputs=payload.inputs, config_sha256=digest(recipe))
        if cuda:
            meta["cuda_sha256"] = settings().engine_cuda_sha256
        if payload.source is not None:
            data = encode(payload.source)
            write(work / "source.json", data)
            meta["source_sha256"] = digest(data)
        sync_dir(work)
        sync_dir(folder.parent)
        return publish(session, context, folder, meta, payload.operation, payload, record)
    except Exception:
        if not (folder / "current.json").exists():
            shutil.rmtree(folder)
        raise


@router.get("/runs")
def list_engine_runs(context: ViewerProject, limit: int = Query(25, ge=1, le=100), cursor: RunId | None = None) -> dict:
    """List project jobs by run ID. Supply next_cursor to read another page."""
    folder = project_dir(context.project.id)
    ids = sorted(
        entry.name
        for entry in folder.iterdir()
        if re.fullmatch("[0-9a-f]{32}", entry.name)
        and (cursor is None or entry.name > cursor)
        and (entry / "current.json").is_file()
    )
    items = []
    for run_id in ids[:limit]:
        try:
            run = read_run(folder / run_id)
            items.append({key: run[key] for key in ("run_id", "operation", "command", "status", "attempt_id")})
        except ApiError as error:
            if error.code != "ENGINE_RECEIPT":
                raise
            items.append({"run_id": run_id, "status": "INVALID_RECEIPT"})
    return {"runs": items, "next_cursor": ids[limit - 1] if len(ids) > limit else None}


@router.get("/runs/{run_id}/products/{name}")
def download_engine_product(run_id: RunId, name: str, context: ViewerProject) -> FileResponse:
    """Download a published native product. Range requests support bounded MCP reads."""
    folder = project_dir(context.project.id) / run_id
    state = read_run(folder)
    if state["status"] != "SUCCEEDED" or name not in PRODUCTS or name not in state.get("products", {}):
        raise ApiError(404, "ENGINE_PRODUCT", "Unknown product")
    path = folder / "work" / "product" / PRODUCTS[name]
    expected = state["products"][name]
    mismatch = ApiError(409, "ENGINE_PRODUCT", "Product no longer matches the worker receipt")
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise mismatch
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise mismatch
    return FileResponse(
        path,
        filename=name,
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store", "ETag": f'"{expected}"', "X-Studio-Mesh-Binding": expected},
    )


@router.get("/runs/{run_id}")
def get_engine_run(run_id: RunId, context: ViewerProject) -> dict:
    """Read native queue state and the verified completion for this project."""
    return read_run(project_dir(context.project.id) / run_id)


@router.post("/runs/{run_id}", status_code=202)
def continue_engine_run(
    run_id: RunId,
    payload: ContinueEngine,
    context: OperatorProject,
    session: DbSession,
    idempotency_key: RequestKey = None,
) -> dict:
    """Resume or verify using the last signed-off workspace digest."""
    record = begin_request(session, context, payload, idempotency_key, run_id)
    if record and record.response:
        return record.response
    folder = project_dir(context.project.id) / run_id
    if not folder.exists():
        raise ApiError(404, "ENGINE_NOT_FOUND", "Unknown native run")
    with (private(folder) / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_run(folder)
        if "manifest_sha256" not in state or settings().engine_sha256 != state["binary_sha256"]:
            raise ApiError(409, "ENGINE_BUSY", "A valid completion from this engine is required")
        original = state["operation"]
        if payload.action == "verify":
            op = {
                "run": "verify",
                "prepared build": "prepared verify",
                "scroll tiles": "scroll verify",
                "scroll solve": "scroll verify",
                "scroll merge": "verify",
            }.get(original)
        else:
            op = {"run": "resume", "prepared build": "prepared resume", "scroll merge": "resume"}.get(
                original, original
            )
        if original == "scroll solve" and payload.chunk is not None:
            raise invalid("A sweep audit uses its saved chunk size")
        if not op:
            raise invalid("No separate verifier for this workflow")
        manifest = state.pop("manifest_sha256")
        for key in ("run_id", "result", "status", "products"):
            state.pop(key)
        return publish(session, context, folder, state, op, payload, record, manifest)
