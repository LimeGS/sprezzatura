"""Project-scoped, immutable field sources for native C++ sprezzatura mesh extraction."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path

from sprezzatura.worker import QueueError
from sqlalchemy import func, select, update

from ..errors import ApiError
from ..models import AuditEvent, Resource, ResourceLocation, ResourceRevision
from ..storage import npy_header, secure_join
from . import science
from .resources import resolve_loaded_revision_path, resolve_revision_path

KINDS = {"field_array": "npy", "field_zarr": "zarr"}
ENGINE_SOURCE_RE = re.compile(r"^engine:([0-9a-f]{32})/([A-Za-z0-9][A-Za-z0-9_.~-]{0,255})$")


def metadata(path, *, limit=1 << 20):
    """One bounded file snapshot; never follow a symlink or read payload arrays."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("not bounded metadata")
        raw = stream.read(limit + 1)
    value = json.loads(raw)
    if len(raw) > limit or not isinstance(value, dict):
        raise ValueError("invalid metadata")
    return value, hashlib.sha256(raw).hexdigest()


def geometry(value, shape):
    if not isinstance(value, dict):
        raise ApiError(422, "MESH_GEOMETRY_REQUIRED", "Explicit field geometry is required.")
    if (
        not isinstance(value.get("frame"), str)
        or not value["frame"].strip()
        or len(value["frame"]) > 300
        or value.get("shape_zyx") != shape
        or not isinstance(shape, list)
        or len(shape) != 3
        or any(type(n) is not int or n < 2 or n > 2**31 for n in shape)
    ):
        raise ApiError(422, "MESH_GEOMETRY_INVALID", "Field frame or ZYX shape is invalid.")

    def finite(n):
        return type(n) in (float, int) and math.isfinite(n) and abs(n) <= 1e30

    for key in ("origin_xyz", "spacing_xyz"):
        vector = value.get(key)
        if (
            not isinstance(vector, list)
            or len(vector) != 3
            or not all(finite(n) for n in vector)
            or key == "spacing_xyz"
            and min(vector) <= 0
        ):
            raise ApiError(422, "MESH_GEOMETRY_INVALID", "Require finite origin and positive XYZ spacing.")
    for key in ("voxel_um", "sheet_step"):
        if not finite(value.get(key)) or value[key] <= 0:
            raise ApiError(422, "MESH_GEOMETRY_INVALID", "Require positive voxel units and sheet step.")
    return {k: value[k] for k in ("frame", "voxel_um", "origin_xyz", "spacing_xyz", "shape_zyx", "sheet_step")}


def _engine_recipe_geometry(folder: Path) -> tuple[dict | None, list[int] | None]:
    recipe_path = folder / "work" / "recipe.json"
    if not recipe_path.is_file() or recipe_path.is_symlink():
        return None, None
    try:
        recipe, _ = metadata(recipe_path)
    except (OSError, ValueError):
        return None, None
    grid = recipe.get("grid")
    if not isinstance(grid, dict):
        return None, None
    shape = grid.get("shape_zyx")
    spacing = grid.get("spacing_xyz")
    origin = grid.get("origin_xyz", [0.0, 0.0, 0.0])
    step = recipe.get("sheet_step")
    frame = recipe.get("frame")
    if (
        isinstance(shape, list)
        and len(shape) == 3
        and isinstance(spacing, list)
        and len(spacing) == 3
        and all(type(n) in (int, float) and math.isfinite(n) and n > 0 for n in spacing)
        and isinstance(origin, list)
        and len(origin) == 3
        and type(step) in (int, float)
        and isinstance(frame, str)
        and frame.strip()
    ):
        cand = {
            "frame": frame,
            "voxel_um": min(float(v) for v in spacing),
            "origin_xyz": origin,
            "spacing_xyz": spacing,
            "shape_zyx": shape,
            "sheet_step": step,
        }
        try:
            return geometry(cand, shape), shape
        except ApiError:
            return None, shape
    return None, shape if isinstance(shape, list) and len(shape) == 3 else None


def _engine_field_products(state: dict) -> list[str]:
    products = state.get("products") or {}
    if not isinstance(products, dict):
        return []
    matches = [name for name in products if name == "field.npy" or name.endswith("~field.npy")]
    matches.sort(key=lambda n: (0 if n == "field.npy" else 1, n))
    return matches


def _engine_context(session, project_id: str, run_id: str) -> Path:
    from .engine import project_dir

    owned = session.scalar(
        select(AuditEvent.object_id).where(
            AuditEvent.project_id == project_id,
            AuditEvent.action == "engine.submit",
            AuditEvent.object_type == "engine_run",
            AuditEvent.object_id == run_id,
        )
    )
    if owned is None:
        raise ApiError(404, "MESH_SOURCE_NOT_FOUND", "Field source not found.")
    folder = project_dir(project_id) / run_id
    if not (folder / "current.json").is_file():
        raise ApiError(404, "MESH_SOURCE_NOT_FOUND", "Field source not found.")
    return folder


def _resolve_asset_source(
    session,
    project_id: str,
    source_id: str,
    revision: ResourceRevision | None,
    resource: Resource | None,
    location: ResourceLocation | None,
    *,
    import_roots: list[Path] | None = None,
    use_preloaded_location: bool = False,
) -> dict:
    result = dict(id=source_id, available=True, reason=None, diagnostic=True, geometry=None, shape_zyx=None, url=None)
    try:
        if revision is None or resource is None or resource.project_id != project_id:
            raise ApiError(404, "MESH_SOURCE_NOT_FOUND", "Field source not found.")
        if resource.kind not in KINDS:
            raise ApiError(422, "MESH_SOURCE_UNSUPPORTED", "Unsupported field format.")
        if use_preloaded_location:
            path = resolve_loaded_revision_path(
                session, project_id, revision, resource, location, import_roots=import_roots
            )
        else:
            path = resolve_revision_path(session, project_id, revision.id)
        inspection = (revision.scientific_meta or {}).get("inspection") or {}
        info = path.stat()
        result.update(
            name=resource.name,
            kind=KINDS[resource.kind],
            binding=dict(
                revision_id=revision.id,
                sha256=revision.content_sha256,
                stat=[info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns],
            ),
        )
        if result["kind"] == "zarr":
            descriptor, sha = metadata(path)
            if sha != revision.content_sha256:
                raise ApiError(409, "MESH_SOURCE_CHANGED", "Stream descriptor changed.")
            source_info = descriptor.get("source") if isinstance(descriptor.get("source"), dict) else {}
            result.update(
                geometry=descriptor["geometry"],
                shape_zyx=descriptor["geometry"]["shape_zyx"],
                url=source_info.get("base_url") or source_info.get("url") or descriptor.get("url"),
                field=dict(kind="zarr", path=str(path), sha256=sha),
            )
        else:
            result.update(
                shape_zyx=inspection.get("shape") or inspection.get("shape_zyx"),
                geometry=inspection.get("geometry") or (revision.scientific_meta or {}).get("declared_geometry"),
                field=dict(kind="npy", path=str(path), sha256=revision.content_sha256),
            )
            sidecar = path.with_name(path.name + ".json")
            if sidecar.exists():
                declared, sidecar_sha = metadata(sidecar)
                if declared.get("field_sha256") != revision.content_sha256:
                    raise ApiError(
                        409, "MESH_GEOMETRY_UNBOUND", "Field sidecar is not bound to the selected field bytes."
                    )
                result["geometry"] = {
                    key: declared.get(key) for key in ("frame", "voxel_um", "origin_xyz", "spacing_xyz", "shape_zyx")
                }
                result["geometry"]["sheet_step"] = declared.get("sheet_step", declared.get("step"))
                result["binding"]["sidecar_sha256"] = sidecar_sha
        if result["geometry"] is not None:
            result["geometry"] = geometry(result["geometry"], result["shape_zyx"])
        return result
    except (OSError, ValueError, KeyError, TypeError, QueueError) as error:
        raise ApiError(409, "MESH_SOURCE_UNAVAILABLE", "Field metadata is missing, changed or incompatible.") from error


def _resolve_engine_source(
    source_id: str,
    run_id: str,
    product_name: str,
    folder: Path,
    state: dict,
    *,
    recipe_cache: dict[str, tuple[dict | None, list[int] | None]] | None = None,
) -> dict:
    result = dict(id=source_id, available=True, reason=None, diagnostic=True, geometry=None, shape_zyx=None, url=None)
    try:
        if state["status"] not in {"SUCCEEDED", "PAUSED"}:
            raise ApiError(409, "MESH_SOURCE_ACTIVE", "Native engine run is not complete or paused.")
        if product_name not in (state.get("products") or {}):
            raise ApiError(404, "MESH_SOURCE_NOT_FOUND", "Field product not found on native engine run.")
        if recipe_cache is not None and run_id in recipe_cache:
            geom, shape = recipe_cache[run_id]
        else:
            geom, shape = _engine_recipe_geometry(folder)
            if recipe_cache is not None:
                recipe_cache[run_id] = (geom, shape)
        result.update(
            name=f"C++ {state['command']} · {run_id[:8]} · {product_name}",
            kind="npy",
            diagnostic=False,
            geometry=geom,
            shape_zyx=shape,
            field=dict(
                kind="engine",
                run_id=run_id,
                product=product_name,
                sha256=state["products"][product_name],
            ),
            binding=dict(run_id=run_id, product=product_name, sha256=state["products"][product_name]),
        )
        if result["geometry"] is not None:
            result["geometry"] = geometry(result["geometry"], result["shape_zyx"])
        return result
    except (OSError, ValueError, KeyError, TypeError, QueueError) as error:
        raise ApiError(409, "MESH_SOURCE_UNAVAILABLE", "Field metadata is missing, changed or incompatible.") from error


def resolve_source(session, project_id, source_id, *, lock=False):
    if not isinstance(source_id, str) or ":" not in source_id:
        raise ApiError(422, "MESH_SOURCE_REQUIRED", "Select an existing field.")
    kind, identifier = source_id.split(":", 1)
    if kind == "asset":
        revision = session.get(ResourceRevision, identifier)
        resource = session.get(Resource, revision.resource_id) if revision else None
        return _resolve_asset_source(
            session, project_id, source_id, revision, resource, None, use_preloaded_location=False
        )
    if kind == "engine":
        match = ENGINE_SOURCE_RE.fullmatch(source_id)
        if not match or ".." in match.group(2) or not match.group(2).endswith(".npy"):
            raise ApiError(422, "MESH_SOURCE_UNSUPPORTED", "Select a valid native C++ engine field product.")
        run_id, product_name = match.groups()
        from .engine import queue

        try:
            folder = _engine_context(session, project_id, run_id)
            state = queue().status(folder)
        except (OSError, ValueError, KeyError, TypeError, QueueError) as error:
            raise ApiError(
                409, "MESH_SOURCE_UNAVAILABLE", "Field metadata is missing, changed or incompatible."
            ) from error
        return _resolve_engine_source(source_id, run_id, product_name, folder, state)
    if kind == "run":
        raise ApiError(
            422,
            "MESH_SOURCE_UNSUPPORTED",
            "Legacy winding-field Python runs are unsupported; use a native C++ engine run or registered field asset.",
        )
    raise ApiError(422, "MESH_SOURCE_UNSUPPORTED", "Unsupported source selection.")


def public_source(value):
    return {
        k: value.get(k)
        for k in ("id", "name", "kind", "available", "reason", "diagnostic", "geometry", "shape_zyx", "url")
    }


RANGE_NODES = 1 << 28


def field_range(session, project_id, source_id):
    """Bounded read-only min/max of stored phi, so the UI can propose W levels.

    For engine products, the preview/science service must have read access to the
    private data_root/engine mount (single-host/shared UID deployment).
    """
    source = resolve_source(session, project_id, source_id)
    kind = source["field"]["kind"]
    if kind == "engine":
        from .engine import project_dir, queue

        folder = project_dir(project_id) / source["field"]["run_id"]
        stream = None
        try:
            stream, _expected = queue().open_product(folder, source["field"]["product"])
            path = stream.name
            shape = source.get("shape_zyx") or []
            if len(shape) == 3 and math.prod(shape) > RANGE_NODES:
                return {"available": False, "reason": "Field is too large to scan for a range proposal."}
            lo, hi = science.call("field.range", kind="npy", path=str(path))
            if lo is None or hi is None:
                return {"available": False, "reason": "Field has no finite phi values."}
            if len(shape) != 3:
                try:
                    header = npy_header(Path(path))
                    cand = header.get("shape")
                    shape = [int(d) for d in cand] if isinstance(cand, list) else []
                except (ApiError, OSError, ValueError, KeyError):
                    shape = []
            return {"available": True, "phi_min": lo, "phi_max": hi, "shape_zyx": shape}
        except (ApiError, QueueError, OSError, ValueError, KeyError, TypeError):
            return {"available": False, "reason": "Field range could not be read from this source."}
        finally:
            if stream is not None:
                stream.close()
    if kind != "npy":
        return {"available": False, "reason": "Field range is unavailable for streamed sources; enter raw phi levels."}
    shape = source.get("shape_zyx") or []
    if len(shape) != 3 or math.prod(shape) > RANGE_NODES:
        return {"available": False, "reason": "Field is too large to scan for a range proposal."}
    try:
        lo, hi = science.call("field.range", kind=kind, path=str(source["field"]["path"]))
    except (OSError, ValueError, KeyError, TypeError):
        return {"available": False, "reason": "Field range could not be read from this source."}
    if lo is None or hi is None:
        return {"available": False, "reason": "Field has no finite phi values."}
    return {"available": True, "phi_min": lo, "phi_max": hi, "shape_zyx": shape}


def _encode_source_cursor(phase: str, key: str, product: str | None = None) -> str:
    payload: dict[str, str] = {"p": phase, "k": key}
    if product is not None:
        payload["prod"] = product
    raw = json.dumps(payload, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode()


def _decode_source_cursor(cursor: str | None) -> tuple[str, str | None, str | None]:
    if not cursor or not isinstance(cursor, str) or len(cursor) > 1024:
        return "asset", None, None
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode()).decode())
    except (ValueError, UnicodeDecodeError):
        return "asset", None, None
    if not isinstance(payload, dict):
        return "asset", None, None
    phase = payload.get("p")
    key = payload.get("k")
    product = payload.get("prod")
    if phase not in {"asset", "engine"} or not isinstance(key, str) or "\x00" in key or len(key) > 256:
        return "asset", None, None
    if product is not None and (
        phase != "engine" or not isinstance(product, str) or not product or "\x00" in product or len(product) > 256
    ):
        return "asset", None, None
    return phase, key, product


def _batch_asset_rows(
    session, project_id: str, limit: int, after_revision_id: str | None
) -> list[tuple[ResourceRevision, Resource, ResourceLocation | None]]:
    """Fetch up to limit + 1 latest field-asset revisions with their Resource and ResourceLocation in one query."""
    latest_rev = (
        select(
            ResourceRevision.resource_id,
            func.max(ResourceRevision.revision_no).label("max_revision_no"),
        )
        .join(Resource, Resource.id == ResourceRevision.resource_id)
        .where(Resource.project_id == project_id, Resource.kind.in_(KINDS))
        .group_by(ResourceRevision.resource_id)
        .subquery()
    )
    page_revs = (
        select(ResourceRevision.id)
        .join(Resource, Resource.id == ResourceRevision.resource_id)
        .join(
            latest_rev,
            (latest_rev.c.resource_id == ResourceRevision.resource_id)
            & (latest_rev.c.max_revision_no == ResourceRevision.revision_no),
        )
        .where(Resource.project_id == project_id, Resource.kind.in_(KINDS))
    )
    if after_revision_id:
        page_revs = page_revs.where(ResourceRevision.id > after_revision_id)
    page_revs_sq = page_revs.order_by(ResourceRevision.id).limit(limit + 1).subquery()
    first_loc = (
        select(
            ResourceLocation.revision_id,
            func.min(ResourceLocation.id).label("location_id"),
        )
        .where(ResourceLocation.revision_id.in_(select(page_revs_sq.c.id)))
        .group_by(ResourceLocation.revision_id)
        .subquery()
    )
    stmt = (
        select(ResourceRevision, Resource, ResourceLocation)
        .join(page_revs_sq, page_revs_sq.c.id == ResourceRevision.id)
        .join(Resource, Resource.id == ResourceRevision.resource_id)
        .outerjoin(first_loc, first_loc.c.revision_id == ResourceRevision.id)
        .outerjoin(ResourceLocation, ResourceLocation.id == first_loc.c.location_id)
        .order_by(ResourceRevision.id)
    )
    return list(session.execute(stmt).all())


def _native_engine_sources_page(
    session,
    project_id: str,
    target_count: int,
    after_run_id: str | None = None,
    after_product: str | None = None,
) -> list[tuple[str, str, str, str, Path, dict, bool]]:
    """Collect up to target_count eligible native engine field outputs using keyset batches.

    Returns tuples of (source_id, fallback_name, run_id, product, folder, state, has_more_products_in_run).
    """
    if target_count <= 0:
        return []
    try:
        from .engine import project_dir, queue

        folder_root = project_dir(project_id)
        client = queue()
    except (ApiError, QueueError, OSError):
        return []

    base_query = (
        select(AuditEvent.object_id)
        .where(
            AuditEvent.project_id == project_id,
            AuditEvent.action == "engine.submit",
            AuditEvent.object_type == "engine_run",
        )
        .distinct()
        .order_by(AuditEvent.object_id)
    )
    batch_size = max(target_count, 50)
    found: list[tuple[str, str, str, str, Path, dict, bool]] = []
    scan_key = after_run_id or None
    inclusive_first = bool(scan_key and after_product)

    while len(found) < target_count:
        page_query = base_query
        if scan_key is not None:
            if inclusive_first:
                page_query = page_query.where(AuditEvent.object_id >= scan_key)
                inclusive_first = False
            else:
                page_query = page_query.where(AuditEvent.object_id > scan_key)
        batch = session.scalars(page_query.limit(batch_size)).all()
        if not batch:
            break
        for run_id in batch:
            if not re.fullmatch(r"[0-9a-f]{32}", run_id):
                continue
            folder = folder_root / run_id
            if not (folder / "current.json").is_file():
                continue
            try:
                state = client.status(folder)
            except (QueueError, OSError):
                continue
            if state.get("status") not in {"SUCCEEDED", "PAUSED"}:
                continue
            products = _engine_field_products(state)
            if after_product and run_id == after_run_id:
                after_rank = (0 if after_product == "field.npy" else 1, after_product)
                products = [p for p in products if (0 if p == "field.npy" else 1, p) > after_rank]
            for index, product in enumerate(products):
                has_more_in_run = index + 1 < len(products)
                found.append(
                    (
                        f"engine:{run_id}/{product}",
                        f"C++ {state.get('command', 'run')} · {run_id[:8]} · {product}",
                        run_id,
                        product,
                        folder,
                        state,
                        has_more_in_run,
                    )
                )
                if len(found) >= target_count:
                    return found
        if len(batch) < batch_size:
            break
        scan_key = batch[-1]
    return found


def sources(session, project_id, limit, cursor: str | None = None):
    """Page catalog field assets, then completed native C++ engine field outputs via keyset cursor."""
    limit = max(1, min(int(limit), 200))
    phase, key, after_product = _decode_source_cursor(cursor)

    entries: list[tuple[str, tuple]] = []
    if phase == "asset":
        asset_rows = _batch_asset_rows(session, project_id, limit, key)
        for revision, resource, location in asset_rows:
            entries.append(("asset", (revision, resource, location)))

    if len(entries) <= limit:
        remaining = limit + 1 - len(entries)
        engine_after_run = key if phase == "engine" else None
        engine_after_product = after_product if phase == "engine" else None
        for item in _native_engine_sources_page(
            session, project_id, remaining, after_run_id=engine_after_run, after_product=engine_after_product
        ):
            entries.append(("engine", item))

    more = len(entries) > limit
    page_entries = entries[:limit]
    values = []
    import_roots_cache: list[Path] | None = None
    recipe_cache: dict[str, tuple[dict | None, list[int] | None]] = {}

    for kind, payload in page_entries:
        if kind == "asset":
            revision, resource, location = payload
            identifier = "asset:" + revision.id
            if location is not None and not location.is_managed and import_roots_cache is None:
                from ..settings import settings
                from .import_roots import effective_import_roots

                import_roots_cache = effective_import_roots(session, project_id, settings())
            try:
                resolved = _resolve_asset_source(
                    session,
                    project_id,
                    identifier,
                    revision,
                    resource,
                    location,
                    import_roots=import_roots_cache,
                    use_preloaded_location=True,
                )
                values.append(public_source(resolved))
            except ApiError as error:
                values.append(
                    dict(
                        id=identifier,
                        name=getattr(resource, "name", identifier),
                        kind=KINDS.get(getattr(resource, "kind", ""), "npy"),
                        available=False,
                        reason=error.message,
                        diagnostic=True,
                        geometry=None,
                        shape_zyx=None,
                        url=None,
                    )
                )
        else:
            identifier, fallback_name, run_id, product_name, folder, state, _has_more_in_run = payload
            try:
                resolved = _resolve_engine_source(
                    identifier, run_id, product_name, folder, state, recipe_cache=recipe_cache
                )
                values.append(public_source(resolved))
            except ApiError as error:
                values.append(
                    dict(
                        id=identifier,
                        name=fallback_name,
                        kind="npy",
                        available=False,
                        reason=error.message,
                        diagnostic=True,
                        geometry=None,
                        shape_zyx=None,
                        url=None,
                    )
                )

    next_page_cursor: str | None = None
    if more and page_entries:
        last_kind, last_payload = page_entries[-1]
        next_kind, _next_payload = entries[limit]
        if last_kind == "asset":
            if next_kind == "asset":
                last_revision = last_payload[0]
                next_page_cursor = _encode_source_cursor("asset", last_revision.id)
            else:
                next_page_cursor = _encode_source_cursor("engine", "")
        else:
            _id, _label, run_id, product_name, _folder, _state, has_more_in_run = last_payload
            if has_more_in_run:
                next_page_cursor = _encode_source_cursor("engine", run_id, product_name)
            else:
                next_page_cursor = _encode_source_cursor("engine", run_id)

    return values, next_page_cursor


def register_stream(session, project_id, actor, url, name):
    try:
        descriptor = science.call("stream.inspect", url=url)
    except (ValueError, OSError) as error:
        raise ApiError(422, "MESH_STREAM_INVALID", str(error)[:300]) from error
    resource = Resource(
        project_id=project_id, name=name or "Streamed field", kind="field_zarr", status="AVAILABLE", created_by=actor
    )
    session.add(resource)
    session.flush()
    from .paths import managed_data_root

    directory = secure_join(managed_data_root(project_id), resource.id)
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "stream.json"
    raw = json.dumps(descriptor, sort_keys=True, allow_nan=False).encode()
    if len(raw) > 1 << 20:
        raise ApiError(413, "MESH_STREAM_TOO_LARGE", "Stream metadata exceeds the descriptor budget.")
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    sha = hashlib.sha256(raw).hexdigest()
    revision = ResourceRevision(
        resource_id=resource.id,
        revision_no=1,
        content_sha256=sha,
        bytes=len(raw),
        scientific_meta={
            "resource_kind": "field_zarr",
            "verification_scope": "FULL_FILE_SHA256",
            "inspection": {
                "kind": "field_zarr",
                "geometry": descriptor["geometry"],
                "streaming_field": True,
            },
        },
        created_by=actor,
    )
    session.add(revision)
    session.flush()
    session.add(
        ResourceLocation(
            revision_id=revision.id, path=str(path), size=len(raw), is_managed=True, read_only=True, verified_sha256=sha
        )
    )
    session.flush()
    return public_source(resolve_source(session, project_id, "asset:" + revision.id))


def declare_geometry(session, project_id, actor, source_id, value):
    """Store the geometry of a bare .npy field asset once, so the Mesh extractor prefills it."""
    from ..audit import audit

    source = resolve_source(session, project_id, source_id, lock=True)
    if not source_id.startswith("asset:") or source["kind"] != "npy":
        raise ApiError(422, "MESH_GEOMETRY_NOT_DECLARABLE", "Only .npy field assets take a declared geometry.")
    if not isinstance(value, dict):
        raise ApiError(422, "MESH_GEOMETRY_REQUIRED", "Explicit field geometry is required.")
    extra = value.keys() - {"frame", "voxel_um", "origin_xyz", "spacing_xyz", "shape_zyx", "sheet_step"}
    if extra:
        key = min(extra)
        raise ApiError(422, "MESH_GEOMETRY_INVALID", f"Unknown geometry key: {key}", field_path=f"geometry.{key}")
    shape = value.get("shape_zyx", source["shape_zyx"])
    if shape != source["shape_zyx"] or not isinstance(shape, list) or any(type(n) is not int for n in shape):
        raise ApiError(422, "MESH_GEOMETRY_INVALID", "shape_zyx must match the field.", field_path="geometry.shape_zyx")
    chosen = geometry({**value, "shape_zyx": shape}, source["shape_zyx"])
    if source["geometry"] is not None:
        if source["geometry"] == chosen:
            return public_source(source)
        raise ApiError(409, "MESH_GEOMETRY_KNOWN", "This field already has its geometry.")
    revision = session.get(ResourceRevision, source_id.split(":", 1)[1], populate_existing=True, with_for_update=True)
    meta = dict(revision.scientific_meta or {})
    if (
        meta.get("declared_geometry") is not None
        or not session.execute(
            update(ResourceRevision)
            .where(ResourceRevision.id == revision.id, ResourceRevision.scientific_meta == meta)
            .values(scientific_meta={**meta, "declared_geometry": chosen, "declared_geometry_by": actor})
            .execution_options(synchronize_session=False)
        ).rowcount
    ):
        session.refresh(revision)
        current = resolve_source(session, project_id, source_id)
        if current["geometry"] == chosen:
            return public_source(current)
        raise ApiError(409, "MESH_GEOMETRY_KNOWN", "Field metadata changed during declaration.")
    session.refresh(revision)
    audit(
        session,
        project_id=project_id,
        actor=actor,
        action="field.geometry.declare",
        object_type="revision",
        object_id=revision.id,
        detail={"geometry": chosen},
    )
    session.flush()
    return public_source(resolve_source(session, project_id, source_id))
