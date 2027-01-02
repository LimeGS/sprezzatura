"""Studio result contracts. Describe serialized values without filtering response data."""

from __future__ import annotations

import re

VERSION = "1.0.0"
STRING = {"type": "string"}
INTEGER = {"type": "integer"}
NUMBER = {"type": "number"}
BOOLEAN = {"type": "boolean"}
NULL = {"type": "null"}
SHA256 = {"type": "string", "pattern": "^[a-f0-9]{64}$"}


def array(item: dict) -> dict:
    return {"type": "array", "items": item}


def mapping(item: dict) -> dict:
    return {"type": "object", "additionalProperties": item}


def nullable(item: dict) -> dict:
    return {"anyOf": [item, NULL]}


def record(*, optional: dict | None = None, **fields: dict) -> dict:
    return {
        "type": "object",
        "properties": {**fields, **(optional or {})},
        "required": list(fields),
        "additionalProperties": False,
    }


def page(name: str, item: dict, **extra: dict) -> dict:
    return record(**{name: array(item)}, next_cursor=nullable(STRING), **extra)


STRINGS = array(STRING)
TEXT = nullable(STRING)
COUNT = nullable(INTEGER)
MEASURE = nullable(NUMBER)
# Persisted user settings and producer-specific receipt fields can contain nested JSON.
VALUE = {"$ref": "#/components/schemas/StudioJsonValueV1"}
METADATA = mapping(VALUE)
JSON_VALUE = {"anyOf": [{"type": ["string", "number", "boolean", "null"]}, array(VALUE), METADATA]}
ISSUE = dict(code=STRING, message=STRING, field_path=TEXT, reason_details=METADATA)
ERROR = record(error=record(**ISSUE, operation_id=TEXT, allowed_actions=STRINGS, correlation_id=TEXT))
CHECKS = record(database=STRING, data_root=STRING, optional={"worker": STRING})
PROJECT = record(id=STRING, slug=STRING, name=STRING, description=TEXT, created_by=STRING, created_at=STRING, role=TEXT)
MEMBER = dict(id=STRING, subject=STRING, role=STRING)
BOOKMARK = dict(id=STRING, name=STRING, target_type=STRING, target_id=STRING, view=METADATA, created_at=STRING)
RUNTIME = record(
    id=STRING,
    name=STRING,
    kind=STRING,
    platform=STRING,
    python_executable=TEXT,
    cli_executable=TEXT,
    cuda=BOOLEAN,
    status=STRING,
    capabilities=METADATA,
    created_at=STRING,
)
WORKER = record(
    id=STRING,
    name=STRING,
    status=STRING,
    hostname=TEXT,
    capabilities=METADATA,
    last_heartbeat=TEXT,
    started_at=TEXT,
)
MODEL_TOOL = record(
    id=STRING,
    name=STRING,
    kind=STRING,
    version=STRING,
    sha256=TEXT,
    path=TEXT,
    trust=STRING,
    status=STRING,
    capabilities=METADATA,
    created_at=STRING,
)
AUDIT = record(
    id=INTEGER,
    project_id=TEXT,
    actor=STRING,
    action=STRING,
    object_type=STRING,
    object_id=STRING,
    detail=METADATA,
    correlation_id=STRING,
    created_at=STRING,
)
PROGRESS = nullable(
    record(
        attempt_id=STRING,
        stage=STRING,
        phase=STRING,
        status={"enum": ["running", "exited", "failed", "paused"]},
        unit=TEXT,
        completed=NUMBER,
        total=MEASURE,
        activity_at=NUMBER,
        advanced_at=MEASURE,
        phase_started_at=NUMBER,
        rate_per_second=MEASURE,
        eta_seconds=MEASURE,
        elapsed_seconds=NUMBER,
        counters=mapping(NUMBER),
    )
)
ARCHIVE = record(
    id=STRING, sha256=SHA256, bytes=INTEGER, progress=PROGRESS, created_at=STRING, optional={"path": STRING}
)
RESTORE = record(
    id=STRING,
    archive_id=STRING,
    target=STRING,
    project_id=STRING,
    state=STRING,
    progress=PROGRESS,
    request=record(target_root=TEXT),
    result={
        "oneOf": [
            record(),
            record(error=STRING),
            record(files=INTEGER, bytes=INTEGER, target=STRING, manifest_verified=BOOLEAN, sample_restored=BOOLEAN),
        ]
    },
    created_by=STRING,
    created_at=STRING,
    updated_at=STRING,
)
ROOT = record(
    id=STRING,
    name=STRING,
    kind=STRING,
    managed=BOOLEAN,
    read_only=BOOLEAN,
    total_bytes=INTEGER,
    used_bytes=INTEGER,
    free_bytes=INTEGER,
    reserved_bytes=INTEGER,
    optional={"path": STRING},
)
USAGE = record(
    run_count=INTEGER, workspace_bytes=INTEGER, published_bytes=INTEGER, reserved_bytes=INTEGER, pin_count=INTEGER
)
RESERVATION = dict(id=STRING, run_id=TEXT, bytes=INTEGER, state=STRING, expires_at=TEXT)
PIN = dict(id=STRING, revision_id=STRING, reason=TEXT, created_at=STRING)
RETENTION = record(
    dry_run={"const": True},
    grace_days=INTEGER,
    candidate_bytes=INTEGER,
    active_runs=STRINGS,
    candidates=array(
        {
            "oneOf": [
                record(
                    kind={"const": "workspace"},
                    run_id=STRING,
                    bytes=INTEGER,
                    state=STRING,
                    reason=STRING,
                    optional={"path": STRING},
                ),
                record(kind={"const": "cache"}, bytes=INTEGER, reason=STRING, optional={"path": STRING}),
            ]
        }
    ),
    protected=array(record(kind=STRING, run_id=STRING, reason=STRING)),
)
IMPORT_ROOT = record(id=STRING, path=STRING, read_only={"const": True})
UPLOAD = record(
    id=STRING,
    filename=STRING,
    expected_bytes=INTEGER,
    expected_sha256=TEXT,
    offset=INTEGER,
    state=STRING,
    progress=PROGRESS,
    created_at=STRING,
)
RESOURCE = dict(
    id=STRING,
    project_id=STRING,
    name=STRING,
    kind=STRING,
    component_kind=STRING,
    status=STRING,
    tags=STRINGS,
    created_by=STRING,
    created_at=STRING,
    updated_at=STRING,
    latest_revision_id=TEXT,
    latest_revision_no=COUNT,
    verification_scope=TEXT,
    source=record(kind=STRING, uri=TEXT),
)
IMPORT = record(
    id=STRING,
    project_id=STRING,
    state=STRING,
    source_kind=STRING,
    name=TEXT,
    mode=STRING,
    source=TEXT,
    resource_id=TEXT,
    producer_run_id=TEXT,
    progress=PROGRESS,
    resource=nullable(record(**RESOURCE)),
    error=TEXT,
    created_by=STRING,
    created_at=STRING,
    updated_at=STRING,
)
GEOMETRY = record(
    frame_id=STRING,
    shape_zyx=array(INTEGER),
    origin_xyz_um=array(NUMBER),
    spacing_xyz_um=array(NUMBER),
    ct_pyramid_level=COUNT,
    roi_zyx_half_open=nullable(array(INTEGER)),
    field_roi_nodes_zyx_half_open=nullable(array(INTEGER)),
    dtype=TEXT,
    sentinel=MEASURE,
    masks=METADATA,
    support=METADATA,
    sheet_step=MEASURE,
    raw_field_units=METADATA,
    checks=METADATA,
)
LOCATION = record(
    scheme=STRING,
    size=INTEGER,
    is_managed=BOOLEAN,
    read_only=BOOLEAN,
    verified_sha256=TEXT,
    optional={"path": STRING},
)
VERIFICATION = dict(id=STRING, method=STRING, status=STRING, created_at=STRING)
REVISION = dict(id=STRING, revision_no=INTEGER, content_sha256=SHA256, bytes=INTEGER, created_at=STRING)
SHAPE = {**array(INTEGER), "minItems": 3, "maxItems": 3}
VECTOR = {**array(NUMBER), "minItems": 3, "maxItems": 3}
MESH_GEOMETRY = record(
    frame=STRING,
    voxel_um=NUMBER,
    origin_xyz=VECTOR,
    spacing_xyz=VECTOR,
    shape_zyx=SHAPE,
    sheet_step=NUMBER,
)
SCIENTIFIC_METADATA = record(
    optional=dict(
        inspection=METADATA,
        resource_kind=STRING,
        source_kind=STRING,
        metadata_verified=BOOLEAN,
        payload_verified=BOOLEAN,
        verification_scope=STRING,
        declared_geometry=MESH_GEOMETRY,
        declared_geometry_by=STRING,
        run_id=STRING,
        operation_id=STRING,
        execution_state=STRING,
        publication_state=STRING,
        numerical_state=STRING,
        physical_review=STRING,
        members=array(record(path=STRING, sha256=STRING, kind=STRING)),
        notice=STRING,
        level=MEASURE,
        faces=COUNT,
        vertices=COUNT,
        area_world2=MEASURE,
        geometry=nullable(METADATA),
    )
)
REVISION_DETAIL = record(
    **REVISION,
    resource_id=STRING,
    resource_name=TEXT,
    resource_kind=TEXT,
    resource_status=TEXT,
    media_type=TEXT,
    schema=TEXT,
    scientific_metadata=SCIENTIFIC_METADATA,
    raw_receipt_preserved=BOOLEAN,
    verification_progress=PROGRESS,
    created_by=STRING,
    geometry=nullable(GEOMETRY),
    locations=array(LOCATION),
    verifications=array(record(**VERIFICATION)),
)
EDGES = array(record(revision_id=STRING, relation=STRING, detail=METADATA))
FILES = array(record(path=STRING, bytes=INTEGER))
ARRAY_INFO = record(level=STRING, levels=STRINGS, shape_zyx=array(INTEGER), chunks_zyx=array(INTEGER), dtype=STRING)
ARTIFACT = record(
    id=STRING,
    project_id=STRING,
    run_id=TEXT,
    run_name=TEXT,
    kind=STRING,
    relative_path=STRING,
    sha256=STRING,
    bytes=INTEGER,
    schema=TEXT,
    verified=BOOLEAN,
    raw_preserved=BOOLEAN,
    created_at=STRING,
    metadata=record(
        optional=dict(
            reason=TEXT,
            publication_state=STRING,
            raw_interpretation=nullable(METADATA),
            output_path=STRING,
            observed_at=STRING,
        )
    ),
)
SOURCE = record(
    id=STRING,
    name=STRING,
    kind=STRING,
    available=BOOLEAN,
    reason=TEXT,
    diagnostic=BOOLEAN,
    geometry=nullable(MESH_GEOMETRY),
    shape_zyx=nullable(SHAPE),
    optional=dict(url=TEXT),
)
MODEL = record(
    id=STRING,
    name=STRING,
    path=STRING,
    format=STRING,
    bytes=INTEGER,
    binding=SHA256,
    modes=mapping(record(available=BOOLEAN, reason=TEXT)),
    optional=dict(faces=INTEGER, notice=STRING, texture=record(width=INTEGER, height=INTEGER)),
)
REGIONS = array({**array(INTEGER), "minItems": 6, "maxItems": 6})
COVERAGE = record(
    status={"enum": ["none", "known", "intrinsic", "incompatible", "unknown"]},
    regions=REGIONS,
    inputs=array(record(parameter=STRING, revision_id=STRING, name=STRING, optional={"regions": REGIONS})),
    errors=array(record(code=STRING, message=STRING, field_path=STRING)),
    optional={"shape_zyx": SHAPE},
)

# Catalogues and plans. Parameter names are chosen by the adapter, never by the transport.
NATIVE_IDENTITY = record(
    binary_sha256=TEXT,
    cuda_sha256=TEXT,
    surface_cuda_sha256=TEXT,
    cudss_sha256=TEXT,
    provider_sha256=TEXT,
)
NATIVE_OPERATION = record(
    operation_id=STRING,
    invocation=STRING,
    summary=STRING,
    budget=TEXT,
    stages=BOOLEAN,
    verify=BOOLEAN,
    classification={"const": "native"},
    execution={"const": "start_engine_run"},
    optional=dict(
        resume=BOOLEAN,
        resume_stages=BOOLEAN,
        keep_sweeps=BOOLEAN,
        requires_provider=BOOLEAN,
        inline_options=nullable(mapping(STRING)),
        input_fields=nullable(STRINGS),
    ),
)
CAPABILITY_FIELDS = dict(contract_digest=STRING, operation_categories=STRINGS, recipe_count=INTEGER)
ENGINE = record(
    operation_count=INTEGER,
    queue={"const": "native"},
    worker_status=STRING,
    release_qualified=BOOLEAN,
    optional=dict(
        cuda_authorized=BOOLEAN,
        cuda_probe_succeeded=BOOLEAN,
        cuda_probe_matches=BOOLEAN,
        cuda_slim_authorized=BOOLEAN,
        surface_cuda_authorized=BOOLEAN,
        surface_cuda_probe_matches=BOOLEAN,
        cudss_authorized=BOOLEAN,
        online_fetch_compiled=BOOLEAN,
        online_fetch_authorized=BOOLEAN,
        provider_identity_matches=BOOLEAN,
        inference_authorized=BOOLEAN,
        inference_cuda_authorized=BOOLEAN,
        inference_cuda_count=INTEGER,
    ),
)
ACCELERATORS = record(
    cpu=record(available=BOOLEAN, qualified=BOOLEAN, note=STRING),
    cuda=record(available=BOOLEAN, qualified=BOOLEAN, devices=STRINGS, reason=STRING),
    mps=record(available=BOOLEAN, qualified=BOOLEAN, reason=STRING),
)
LEGACY_CAPABILITIES = record(
    **CAPABILITY_FIELDS,
    runtime_identity=nullable(METADATA),
    cli=record(commit=TEXT, dirty=nullable(BOOLEAN), operation_count=INTEGER),
    core=METADATA,
    accelerators=ACCELERATORS,
    native_tools=nullable(mapping(nullable(record(path=STRING)))),
    declared_but_absent=nullable(STRINGS),
)
CLI_PARAMETER = record(
    dest=STRING,
    flag=TEXT,
    action=STRING,
    option_strings=STRINGS,
    required=BOOLEAN,
    default=VALUE,
    choices=nullable(array(VALUE)),
    type=TEXT,
    help=TEXT,
    metavar={"anyOf": [STRING, STRINGS, NULL]},
    nargs={"type": ["integer", "string", "null"]},
    value_kind=STRING,
    const=VALUE,
    deprecated=BOOLEAN,
    mutually_exclusive_group=COUNT,
    optional={"bool_flags": mapping(STRING)},
)
CLI_OPERATION = record(
    operation_id=STRING,
    cli_path=STRINGS,
    classification=STRING,
    description=TEXT,
    parameters=mapping(CLI_PARAMETER),
    mutually_exclusive_groups=nullable(array(STRINGS)),
    source=TEXT,
    execution=TEXT,
)
ADAPTER = record(
    operation_id=STRING,
    adapter=STRING,
    endpoint=STRING,
    screen=STRING,
    tests=STRING,
    evidence=STRING,
    implementation_status=STRING,
    runtime_qualification=STRING,
    cli_path=STRING,
    classification=STRING,
)
PARAMETERS = mapping(METADATA)
RECIPE = record(
    id=STRING,
    title=STRING,
    operation_id=STRING,
    category=STRING,
    description=STRING,
    terminal=STRING,
    parameters=record(type={"const": "object"}, properties=PARAMETERS, required=STRINGS, additionalProperties=BOOLEAN),
    defaults=METADATA,
    runtime_requirements=METADATA,
    compatibility_rules=STRINGS,
    notes=STRINGS,
    run_references=mapping(STRINGS),
    contract_version=STRING,
)
PREFLIGHT = dict(
    ok=BOOLEAN, errors=array(record(**ISSUE)), warnings=array(record(**ISSUE)), runtime_requirements=METADATA
)
COMMAND = record(
    argv=STRINGS,
    env=mapping(STRING),
    output_path=TEXT,
    writes=STRINGS,
    effective_parameters=METADATA,
    parameter_digest=STRING,
    stable_namespace=STRING,
    modules=STRINGS,
    notes=STRINGS,
)
PLAN_FIELDS = dict(
    id=STRING,
    project_id=STRING,
    state=STRING,
    recipe_revision_id=STRING,
    recipe_revision=COUNT,
    request_digest=STRING,
    expires_at=STRING,
    created_by=STRING,
    created_at=STRING,
)
PLAN = record(
    **PLAN_FIELDS,
    recipe_id=STRING,
    operation_id=STRING,
    contract_digest=STRING,
    input_revisions=mapping(STRING),
    resolved_inputs=mapping(record(revision_id=STRING, kind=TEXT)),
    preflight=record(**PREFLIGHT),
    workspace_policy=STRING,
    preview=nullable(COMMAND),
    reservation_estimate_bytes=COUNT,
)
# plan_dict projects an empty stored payload as a single, all-null variant.
EMPTY_PLAN = record(
    **PLAN_FIELDS,
    recipe_id=NULL,
    operation_id=NULL,
    contract_digest=NULL,
    input_revisions=NULL,
    resolved_inputs=record(),
    preflight=NULL,
    workspace_policy=NULL,
    preview=NULL,
    reservation_estimate_bytes=NULL,
)

# Run detail can omit compiled commands for readers. Its latest attempt instead returns null.
ATTEMPT = dict(
    id=STRING,
    attempt_no=INTEGER,
    action=STRING,
    state=STRING,
    worker_id=TEXT,
    runtime_profile_id=TEXT,
    process_identity=METADATA,
    reason=TEXT,
    exit_code=COUNT,
    observation=METADATA,
    started_at=TEXT,
    ended_at=TEXT,
    heartbeat_at=TEXT,
    created_at=STRING,
)
STATE = dict(
    id=STRING,
    state=STRING,
    execution_state=STRING,
    requested_goal=TEXT,
    publication_state=STRING,
    numerical_state=STRING,
    physical_review=STRING,
    revision=INTEGER,
    stop_requested=BOOLEAN,
    allowed_actions=STRINGS,
)
RUN = dict(
    **STATE,
    project_id=STRING,
    name=STRING,
    operation_id=STRING,
    recipe_revision_id=TEXT,
    created_by=STRING,
    created_at=STRING,
    updated_at=STRING,
    attempt_count=INTEGER,
    latest_attempt=nullable(record(**ATTEMPT, compiled=nullable(METADATA))),
    stage_operations=STRINGS,
    stage_parameters=mapping(PARAMETERS),
    resume_parameters=PARAMETERS,
)
PUBLIC_RUN = dict(**RUN, frozen_request=nullable(METADATA))
ACTION_RESULT = {
    "oneOf": [
        record(state=STRING),
        record(cooperative_stop=BOOLEAN, stop_grace_seconds=NUMBER),
        record(force_kill_requested=BOOLEAN),
        record(resume_parameters=STRING, route=record(operation_id=STRING, route=STRING, adapter=STRING)),
        record(new_output=STRING),
        record(stage=STRING, route=STRING),
        record(reconciled=BOOLEAN, note=STRING),
        record(status=STRING, note=STRING),
        record(clone_run_id=STRING, name=STRING),
    ]
}
ACTION = dict(id=STRING, action=STRING, state=STRING, result=ACTION_RESULT)
ACTION_HISTORY = dict(**ACTION, created_by=STRING, created_at=STRING)
EVENT = record(
    id=INTEGER, project_id=STRING, run_id=TEXT, attempt_id=TEXT, type=STRING, payload=METADATA, created_at=TEXT
)
LOG = dict(stream=STRING, offset=INTEGER, next_offset=INTEGER, data=STRING)
CHUNK = record(**LOG, optional=dict(size=INTEGER, updated_at=NUMBER, attempt_id=TEXT))
LOGS = {
    "oneOf": [
        CHUNK,
        record(
            **LOG,
            size=INTEGER,
            updated_at=NUMBER,
            attempt_id=TEXT,
            ordering={"const": "grouped-by-stream"},
            next_cursor=STRING,
            streams=mapping(CHUNK),
        ),
    ]
}
RATE = dict(rate_per_second=MEASURE, eta_seconds=MEASURE, last_progress_at=MEASURE)
MESH_MONITOR = record(
    **RATE,
    phase=STRING,
    unit=STRING,
    completed=COUNT,
    total=COUNT,
    finished=BOOLEAN,
    sheet_step=MEASURE,
    requested=array(record(phi=NUMBER, w=MEASURE)),
    levels=nullable(array(record(level=NUMBER, faces=COUNT, vertices=COUNT, components=COUNT, empty=BOOLEAN))),
)
FIELD_RESULT = record(
    execution_finished=BOOLEAN,
    global_converged=BOOLEAN,
    ready=BOOLEAN,
    completed_sweeps=INTEGER,
    sweep_budget=INTEGER,
    completed_solves=INTEGER,
    blocks_per_sweep=INTEGER,
    specs=array(record(label=STRING, value=VALUE)),
    optional={
        "continuation": {
            "oneOf": [
                record(available={"const": True}, reason=NULL, budget=INTEGER, max_total=INTEGER, python=STRING),
                record(available={"const": False}, reason=STRING),
            ]
        }
    },
)
SWEEP_CHECK = record(
    relative_residual=NUMBER,
    residual_l2=NUMBER,
    rhs_l2=NUMBER,
    rtol=NUMBER,
    global_converged=BOOLEAN,
    checkpoint_sha256=SHA256,
    sweep_budget=INTEGER,
    attempt_id=STRING,
    attempt_no=INTEGER,
    observed_at=NUMBER,
)
SWEEP_HISTORY = record(
    checkpoint_sha256=SHA256,
    sweep_budget=INTEGER,
    blocks_per_sweep=INTEGER,
    completed_sweeps=INTEGER,
    omitted_sweeps=INTEGER,
    rows=array(record(sweep=INTEGER, cores=INTEGER, max_core_update=MEASURE, verification=nullable(SWEEP_CHECK))),
)
FIELD_MONITOR = record(
    **RATE,
    phase=STRING,
    phases=array(record(id=STRING, label=STRING, state=STRING, completed=COUNT, total=COUNT, unit=TEXT)),
    result=nullable(FIELD_RESULT),
    last_pair_id=COUNT,
    sweep=COUNT,
    sweeps=COUNT,
    blocks_per_sweep=COUNT,
    latest_solver=mapping(NUMBER),
    active_block=COUNT,
    sweep_history=nullable(SWEEP_HISTORY),
    updated_at=MEASURE,
    schwarz=nullable(
        record(
            coarse_factor=INTEGER,
            step=TEXT,
            coarse=mapping({"type": ["string", "number"]}),
            residual_history=array(record(sweep=INTEGER, relative_residual=MEASURE, coarse_s=MEASURE)),
        )
    ),
    memory=nullable(
        record(
            tier=STRING,
            requested=TEXT,
            source=TEXT,
            checkpoint=TEXT,
            warning=TEXT,
            note=TEXT,
            available_bytes=COUNT,
            reserve_bytes=COUNT,
            usable_bytes=COUNT,
            field_bytes=COUNT,
            observation_bytes=COUNT,
            field_cache_bytes=COUNT,
            observation_cache_bytes=COUNT,
            observations_cached_fraction=MEASURE,
        )
    ),
    checkpoint_policy=nullable(
        record(
            policy=STRING,
            running=nullable(BOOLEAN),
            pending_chunks=COUNT,
            flushes=COUNT,
            chunks=COUNT,
            bytes=COUNT,
            seconds=MEASURE,
            last_s=MEASURE,
        )
    ),
    verification=record(global_converged=nullable(BOOLEAN), residual_l2=MEASURE, rhs_l2=MEASURE),
)
STAGE = record(
    id=STRING,
    label=STRING,
    state=STRING,
    mode=STRING,
    seconds=MEASURE,
    counters=mapping(NUMBER),
    checkpoint=nullable(record(file=STRING, updated_at=MEASURE, verified=BOOLEAN, note=STRING)),
    detail=STRING,
    progress_inherited=BOOLEAN,
    optional=dict(phase=STRING, progress=PROGRESS, field_monitor=FIELD_MONITOR, mesh_monitor=MESH_MONITOR),
)
MONITOR = record(
    generated_at=NUMBER,
    historical=BOOLEAN,
    attempt_id=TEXT,
    stages=array(STAGE),
    inputs=record(lasagna=STRING, fibres=STRING),
    activity=STRING,
    timing=record(
        created_at=NUMBER,
        started_at=MEASURE,
        ended_at=MEASURE,
        elapsed_seconds=NUMBER,
        attempt_seconds=MEASURE,
        queue_seconds=MEASURE,
        claim_to_start_seconds=MEASURE,
    ),
    heartbeat=record(at=MEASURE, age_seconds=MEASURE, stale=BOOLEAN),
    last_progress_at=MEASURE,
    last_activity_at=MEASURE,
    resources_stale=BOOLEAN,
    resources=record(
        optional=dict(
            sampled_at=NUMBER,
            process_count=NUMBER,
            cpu_percent=NUMBER,
            cpu_seconds=NUMBER,
            rss_bytes=NUMBER,
            read_bytes=NUMBER,
            write_bytes=NUMBER,
            disk_free_bytes=NUMBER,
            disk_total_bytes=NUMBER,
            gpu_memory_bytes=NUMBER,
            host_gpu_max_utilization_percent=NUMBER,
            scope=STRING,
            gpu_metrics_available=BOOLEAN,
            process_metrics_available=BOOLEAN,
        )
    ),
    warnings=STRINGS,
    diagnostics=STRINGS,
    io=mapping(NUMBER),
    progress_source=STRING,
)
EVALUATION = dict(id=STRING, method=STRING, result=METADATA, created_at=STRING)
TRIAL = record(
    id=STRING,
    index=INTEGER,
    state=STRING,
    parameters=METADATA,
    run_id=TEXT,
    run_state=TEXT,
    execution_state=TEXT,
    numerical_state=TEXT,
    physical_review=TEXT,
    evaluations=array(record(**EVALUATION)),
)
EXPERIMENT_FIELDS = dict(
    id=STRING,
    project_id=STRING,
    name=STRING,
    state=STRING,
    evaluation=METADATA,
    created_by=STRING,
    created_at=STRING,
    trials=array(TRIAL),
    coverage=record(planned=INTEGER, queued=INTEGER, blocked=INTEGER),
)
EXPERIMENT = record(
    **EXPERIMENT_FIELDS,
    frozen_inputs=record(input_revisions=mapping(STRING), base_parameters=METADATA),
    plan=record(
        recipe_id=STRING, sweep=mapping(array(VALUE)), max_trials=INTEGER, budget_seconds=MEASURE, trials=INTEGER
    ),
)
STORED_EXPERIMENT = {"oneOf": [EXPERIMENT, record(**EXPERIMENT_FIELDS, frozen_inputs=record(), plan=record())]}
ASSIGNMENT = record(
    run_id=STRING,
    run_name=STRING,
    attempt_id=STRING,
    attempt_no=INTEGER,
    action=STRING,
    operation_id=STRING,
    workspace=STRING,
    logs_path=STRING,
    output_path=TEXT,
    argv=STRINGS,
    env=mapping(STRING),
    modules=STRINGS,
    supports_stop=BOOLEAN,
    stop_grace_seconds=NUMBER,
    kill_after_seconds=NUMBER,
    fencing_token=STRING,
    parameter_digest=STRING,
)
ENGINE_IDS = dict(run_id=STRING, attempt_id=STRING)
ENGINE_SUMMARY = dict(**ENGINE_IDS, operation=STRING, command=STRING, status=STRING)
SESSION_CURSOR = record(iterations=INTEGER, default_iterations=INTEGER)
PIPELINE_RESULT = record(
    status={"enum": ["COMPLETE", "PAUSED"]},
    last_stage=STRING,
    reason=STRING,
    result=nullable(METADATA),
    physical_review={"const": "unassessed"},
    receipt_sha256=SHA256,
    optional={"streamed": METADATA, "session_cursor": SESSION_CURSOR},
)
ENGINE_RUN = record(
    **ENGINE_SUMMARY,
    config_sha256=SHA256,
    binary_sha256=SHA256,
    assignment_sha256=SHA256,
    argv_sha256=SHA256,
    optional=dict(
        inputs=mapping(STRING),
        document_revisions=mapping(STRING),
        source_sha256=SHA256,
        cuda_sha256=SHA256,
        surface_cuda_sha256=SHA256,
        cudss_sha256=SHA256,
        provider_sha256=SHA256,
        checkpoint_sha256=SHA256,
        precision_profile_sha256=SHA256,
        inference_cuda=BOOLEAN,
        online=BOOLEAN,
        manifest_sha256=SHA256,
        session_sha256=SHA256,
        publication_attempt_id=STRING,
        products=mapping(SHA256),
        controls=record(optional=dict(iterations=COUNT, until=TEXT, chunk=COUNT, keep_sweeps=COUNT)),
        verification_refused=BOOLEAN,
        sweep_cursor=INTEGER,
        session_cursor=SESSION_CURSOR,
        partial=BOOLEAN,
        result=METADATA,
        stop_requested=BOOLEAN,
        exit_code=INTEGER,
        diagnostic=record(category=STRING, field=STRING, hint=STRING),
    ),
)
# Native commands return their own receipts. The run pipeline has a stable outer result even before its first stage.
ENGINE_RUN["if"] = {"properties": {"operation": {"const": "run"}, "command": {"const": "run"}}}
ENGINE_RUN["then"] = {"properties": {"result": PIPELINE_RESULT}}

RESULTS = {
    "healthz": record(status={"const": "ok"}, service={"const": "studio-api"}),
    "readyz": record(status={"const": "ready"}, checks=CHECKS),
    "list_projects": record(projects=array(PROJECT)),
    "create_project": PROJECT,
    "get_project": PROJECT,
    "list_memberships": record(memberships=array(record(**MEMBER, created_at=STRING))),
    "add_membership": record(**MEMBER),
    "update_membership": record(**MEMBER),
    "list_bookmarks": record(bookmarks=array(record(**BOOKMARK, created_by=STRING, version=INTEGER))),
    "create_bookmark": record(**BOOKMARK),
    "list_runtimes": record(runtimes=array(RUNTIME)),
    "create_runtime": RUNTIME,
    "list_workers": record(workers=array(WORKER)),
    "list_model_tools": record(model_tools=array(MODEL_TOOL)),
    "create_model_tool": MODEL_TOOL,
    "audit_events": record(events=array(AUDIT)),
    "list_archives": record(archives=array(ARCHIVE)),
    "create_archive": ARCHIVE,
    "list_restores": record(restores=array(RESTORE)),
    "create_restore": RESTORE,
    "get_restore": RESTORE,
    "roots": record(roots=array(ROOT), usage=USAGE),
    "reservations": record(reservations=array(record(**RESERVATION, created_at=STRING, released_at=TEXT))),
    "create_reservation": record(**RESERVATION),
    "release_reservation": record(id=STRING, state=STRING),
    "pins": record(pins=array(record(**PIN, created_by=STRING))),
    "create_pin": record(**PIN),
    "retention_preview": RETENTION,
    "retention_apply": record(dry_run={"const": False}, removed=INTEGER, freed_bytes=INTEGER, preview=RETENTION),
    "import_roots": record(authorization_root=TEXT, roots=array(IMPORT_ROOT)),
    "authorize_import_root": IMPORT_ROOT,
    "create_import": IMPORT,
    "get_import": IMPORT,
    "list_imports": page("imports", IMPORT, total=INTEGER),
    "begin_upload": UPLOAD,
    "get_upload": UPLOAD,
    "append_chunk": UPLOAD,
    "complete_upload": UPLOAD,
    "list_resources": page("resources", record(**RESOURCE)),
    "get_resource": record(**RESOURCE, latest_revision=nullable(REVISION_DETAIL), revisions=array(record(**REVISION))),
    "patch_resource": record(**RESOURCE),
    "archive_resource": record(**RESOURCE),
    "get_revision": REVISION_DETAIL,
    "revision_array": ARRAY_INFO,
    "verify_revision": record(
        **VERIFICATION,
        raw=record(scope=TEXT, optional=dict(error=STRING, sha256=SHA256, bytes=INTEGER, notice=STRING)),
    ),
    "revision_lineage": record(revision_id=STRING, parents=EDGES, children=EDGES),
    "run_outputs": record(
        run_id=STRING, output_root=STRING, exists=BOOLEAN, sheets=FILES, meshes=FILES, truncated=BOOLEAN
    ),
    "list_mesh_sources": page("sources", SOURCE),
    "mesh_field_range": {
        "oneOf": [
            record(available={"const": True}, phi_min=NUMBER, phi_max=NUMBER, shape_zyx=SHAPE),
            record(available={"const": False}, reason=STRING),
        ]
    },
    "register_mesh_stream": SOURCE,
    "declare_mesh_geometry": SOURCE,
    "flatten_mesh": ENGINE_RUN,
    "list_mesh_runs": page(
        "runs",
        record(
            id=STRING,
            project_id=STRING,
            name=STRING,
            source={"enum": ["native", "legacy"]},
            status=STRING,
            operation=STRING,
            command=STRING,
            created_at=STRING,
        ),
    ),
    "get_mesh_run": record(
        id=STRING,
        project_id=STRING,
        name=STRING,
        source={"enum": ["native", "legacy"]},
        status=STRING,
        operation=STRING,
        command=STRING,
        created_at=STRING,
    ),
    "list_mesh_models": page("models", MODEL),
    "get_mesh_model": MODEL,
    "recipes": record(recipes=array(RECIPE)),
    "recipe_detail": RECIPE,
    "validate": record(recipe_id=STRING, operation_id=STRING, **PREFLIGHT, effective_defaults=METADATA),
    "input_coverage": COVERAGE,
    "create_plan": PLAN,
    "get_plan": {"oneOf": [PLAN, EMPTY_PLAN]},
    "create_run": record(**PUBLIC_RUN, plan_id=STRING),
    "list_runs": page("runs", record(**PUBLIC_RUN), total=INTEGER),
    "get_run": record(
        **PUBLIC_RUN,
        attempts=array(record(**ATTEMPT, optional={"compiled": METADATA})),
        actions=array(record(**ACTION_HISTORY)),
    ),
    "run_monitoring": MONITOR,
    "run_state": record(**STATE),
    "run_action": record(
        **ACTION, run_id=STRING, replayed=BOOLEAN, run_state=STRING, run_revision=INTEGER, allowed_actions=STRINGS
    ),
    "list_actions": record(actions=array(record(**ACTION_HISTORY, expected_revision=INTEGER))),
    "run_events": record(events=array(EVENT), run_id=STRING),
    "run_logs": LOGS,
    "list_artifacts": page("artifacts", ARTIFACT),
    "get_artifact": ARTIFACT,
    "artifact_array": ARRAY_INFO,
    "list_experiments": record(experiments=array(STORED_EXPERIMENT)),
    "create_experiment": EXPERIMENT,
    "get_experiment": STORED_EXPERIMENT,
    "launch_experiment": record(created=array(record(trial=INTEGER, run_id=STRING)), count=INTEGER),
    "comparison": record(
        experiment_id=STRING,
        evaluation_protocol=METADATA,
        trials=array(TRIAL),
        notice=STRING,
        denominators=record(
            planned=INTEGER, executed=INTEGER, blocked=INTEGER, with_evaluation=INTEGER, empty_diagnostic=INTEGER
        ),
    ),
    "add_evaluation": record(**EVALUATION, trial_id=STRING),
    "experiment_runs": record(runs=array(record(**RUN))),
    "start_engine_run": record(**ENGINE_IDS, status={"const": "QUEUED"}),
    "continue_engine_run": record(**ENGINE_IDS, status=STRING),
    "get_engine_run": ENGINE_RUN,
    "list_engine_runs": page(
        "runs",
        {
            "oneOf": [
                record(**ENGINE_SUMMARY, submitted_at=STRING),
                record(run_id=STRING, status={"const": "INVALID_RECEIPT"}, submitted_at=STRING),
            ]
        },
    ),
    "register": record(worker_id=STRING, name=STRING, token=STRING, heartbeat_seconds=NUMBER),
    "claim": record(assignment=nullable(ASSIGNMENT)),
    "heartbeat": record(stop=BOOLEAN, force_kill=BOOLEAN, state=TEXT, fencing_token=STRING),
    "complete": {
        "oneOf": [
            record(state=STRING, idempotent={"const": True}),
            record(
                run_id=STRING,
                attempt_state=STRING,
                run_state=STRING,
                publication_state=STRING,
                numerical_state=STRING,
                artifacts_created=INTEGER,
            ),
        ]
    },
    "attempt": record(attempt_id=STRING, attempt_state=STRING, run_state=TEXT, stop_requested=BOOLEAN),
}

DOWNLOADS = {
    "download_artifact": ("application/octet-stream",),
    "download_engine_product": ("application/octet-stream",),
    "run_output_file": ("text/plain", "image/png", "image/jpeg", "image/webp", "application/octet-stream"),
    "mesh_model_component": ("application/octet-stream", "text/plain", "image/png"),
}
IMAGES = {"artifact_tile", "revision_tile", "render_artifact"}
EMPTY = {"delete_membership", "delete_pin", "delete_bookmark"}
MODELED = {
    "list_engine_attempts",
    "engine_attempt_events",
    "engine_attempt_logs",
    "engine_attempt_report",
    "list_engine_products",
}
JSON = "application/json"
BINARY = {"type": "string", "format": "binary"}


def operation_name(operation: dict, path: str, verb: str) -> str:
    return operation["operationId"].removesuffix(re.sub(r"\W", "_", path) + "_" + verb)


def _response(description: str, schema: dict) -> dict:
    return {"description": description, "content": {JSON: {"schema": schema}}}


def _responses(name: str, existing: dict, results: dict) -> dict:
    code = next(key for key in existing if key.startswith("2"))
    error = _response("Studio error", ERROR)
    responses = {"4XX": error, "422": error, "5XX": error}
    if name in EMPTY:
        if code != "204":
            raise ValueError(f"Expected no content for {name}")
        responses[code] = {"description": "No content"}
    elif name in DOWNLOADS or name in IMAGES:
        media = {mime: {"schema": BINARY} for mime in DOWNLOADS.get(name, ("image/png",))}
        responses[code] = {"description": "File", "content": media}
        if name in DOWNLOADS:
            partial = {**media, "multipart/byteranges": {"schema": BINARY}}
            responses["206"] = {"description": "Byte ranges", "content": partial}
            # Starlette FileResponse handles malformed and unsatisfiable ranges itself.
            for status, description in (("400", "Malformed range"), ("416", "Range not satisfiable")):
                responses[status] = {
                    "description": description,
                    "content": {
                        **error["content"],
                        "text/plain": {"schema": {**STRING, "contentMediaType": "text/plain"}},
                    },
                }
    else:
        schema = existing[code]["content"][JSON]["schema"] if name in MODELED else results[name]
        responses[code] = _response("Successful response", schema)
        if name == "run_events":
            responses[code]["content"]["text/event-stream"] = {"schema": STRING}
        if name == "readyz":
            responses["503"] = _response("Degraded", record(status={"const": "degraded"}, checks=CHECKS))
    return responses


def publish_results(document: dict, *, native_only: bool) -> None:
    """Add documentation after FastAPI has built the deployment's actual route set."""
    results = RESULTS.copy()
    if native_only:
        results["capabilities"] = record(**CAPABILITY_FIELDS, runtime_identity=NATIVE_IDENTITY, engine=ENGINE)
        results["operations"] = record(
            contract_digest=SHA256,
            operations=array(NATIVE_OPERATION),
            runtime_identity=NATIVE_IDENTITY,
            instance_sha256=SHA256,
            request_schema=record(
                type={"const": "object"},
                properties=PARAMETERS,
                required=STRINGS,
                title=STRING,
                additionalProperties=BOOLEAN,
                optional={"$defs": PARAMETERS},
            ),
        )
    else:
        results["capabilities"] = LEGACY_CAPABILITIES
        results["operations"] = record(
            contract_digest=STRING,
            operations=array(CLI_OPERATION),
            native_operations=array(NATIVE_OPERATION),
            coverage=array(ADAPTER),
        )
    document["components"]["schemas"]["StudioJsonValueV1"] = {**JSON_VALUE, "x-studio-result-version": VERSION}
    for path, methods in document["paths"].items():
        for verb, operation in methods.items():
            if verb in ("get", "post", "put", "patch", "delete"):
                name = operation_name(operation, path, verb)
                operation["responses"] = _responses(name, operation["responses"], results)
                operation["x-studio-result-version"] = VERSION
    document["info"]["x-studio-result-version"] = VERSION


RESPONSE_HEADERS = (
    "content-type",
    "content-length",
    "content-range",
    "accept-ranges",
    "etag",
    "last-modified",
    "x-studio-mesh-binding",
    "x-correlation-id",
)
HEADERS = record(optional=dict.fromkeys(RESPONSE_HEADERS, STRING))
BASE64 = {
    "type": "string",
    "contentEncoding": "base64",
    "minLength": 4,
    "pattern": r"^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$",
}


def output_schema(name: str, operation: dict, components: dict) -> dict:
    """Move reachable OpenAPI references into this tool's own JSON Schema document."""
    definitions = {}

    def local(node):
        if isinstance(node, list):
            return [local(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            key = node["$ref"].removeprefix("#/components/schemas/")
            if key not in definitions:
                definitions[key] = None
                definitions[key] = local(components[key])
            node = {**node, "$ref": "#/$defs/" + key}
        return {key: local(value) for key, value in node.items()}

    responses = operation["responses"]
    variants = []
    for code, reply in responses.items():
        if code in ("4XX", "5XX"):
            start = int(code[0]) * 100
            status = {"type": "integer", "minimum": start, "maximum": start + 99}
        else:
            status = {"const": int(code)}
        media = reply.get("content", {})
        if not media:
            variants.append(record(status=status, headers=HEADERS, body=NULL))
        elif code.startswith("2") and (name in DOWNLOADS or name in IMAGES):
            variants.append(record(status=status, headers=HEADERS, body_base64=BASE64))
            if code == "200" and name in DOWNLOADS:
                variants.append(record(status=status, headers=HEADERS, body=NULL))
        else:
            # MCP always asks for the finite JSON event snapshot.
            # The class response already covers the JSON part of explicit range and validation errors.
            if JSON in media and (code.endswith("XX") or media[JSON]["schema"] != ERROR):
                variants.append(record(status=status, headers=HEADERS, body=media[JSON]["schema"]))
            if "text/plain" in media:
                variants.append(record(status=status, headers=HEADERS, body=nullable(STRING)))
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"Studio {name} result v{VERSION}",
        "x-studio-result-version": VERSION,
        "type": "object",
        "oneOf": local(variants),
        "$defs": definitions,
    }
