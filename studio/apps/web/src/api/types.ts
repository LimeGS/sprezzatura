/** Response views. The API leaves response bodies unmodelled, so these are the
 *  contract the UI relies on; every field the UI reads is listed here. */

export interface Project {
  id: string;
  slug: string;
  name: string;
  description: string | null;
  created_by: string;
  created_at: string;
  role: string;
}

export interface ViewerRun {
  id: string;
  project_id: string;
  name: string;
  source?: "native" | "legacy";
  status?: string;
  state?: string;
  operation?: string;
  command?: string;
  created_at?: string;
}

export interface MeshSource {
  id: string;
  name: string;
  kind: "npy" | "chunks" | "zarr";
  available: boolean;
  reason: string | null;
  diagnostic: boolean;
  shape_zyx: number[] | null;
  url?: string | null;
  geometry: {
    frame: string;
    voxel_um: number;
    origin_xyz: number[];
    spacing_xyz: number[];
    shape_zyx: number[];
    sheet_step: number;
  } | null;
}

export type MeshFieldRange =
  { available: true; phi_min: number; phi_max: number; shape_zyx: number[] } | { available: false; reason: string };

export interface Capability {
  available: boolean;
  qualified: boolean;
  reason?: string;
}

export interface Capabilities {
  contract_digest: string;
  cli: { commit: string; dirty: boolean; operation_count: number };
  core: {
    pinned_revision: string;
    matches_pinned_revision: boolean;
    root: string;
    dirty: boolean;
  };
  accelerators: Record<string, Capability>;
  runtime: Record<string, unknown>;
}

export interface ParameterSpec {
  flag: string | null;
  value_kind: string;
  required: boolean;
  default: unknown;
  choices: unknown[] | null;
  help: string | null;
  metavar: string | null;
}

export interface Operation {
  operation_id: string;
  cli_path: string[];
  classification: string;
  description: string | null;
  parameters: Record<string, ParameterSpec>;
}

export interface Recipe {
  id: string;
  title: string;
  operation_id: string;
  category: string;
  description: string;
  terminal: string;
  parameters: JsonSchema;
  defaults: Record<string, unknown>;
  runtime_requirements: { runtime_profile?: string; requires?: string[] };
  compatibility_rules: Array<Record<string, unknown>>;
  notes: string[];
  /** Inputs read from an earlier completed run: parameter -> producing operations. */
  run_references?: Record<string, string[]>;
}

export interface JsonSchema {
  type?: string;
  readOnly?: boolean;
  pattern?: string;
  title?: string;
  description?: string;
  properties?: Record<string, JsonSchema>;
  required?: string[];
  enum?: unknown[];
  default?: unknown;
  minimum?: number;
  maximum?: number;
  additionalProperties?: boolean | JsonSchema;
  items?: JsonSchema;
}

export interface Resource {
  id: string;
  project_id: string;
  name: string;
  kind: string;
  component_kind?: string;
  status: string;
  tags: string[];
  created_by: string;
  created_at: string;
  updated_at: string;
  latest_revision_id: string | null;
  latest_revision_no: number | null;
  verification_scope: string | null;
  source?: { kind: "local" | "remote" | "mixed" | "unknown"; uri: string | null };
}

export interface ResourceLocation {
  scheme: string;
  path: string;
  size: number;
  is_managed: boolean;
  read_only: boolean;
  verified_sha256: string | null;
}

export interface Geometry {
  shape_zyx: number[];
  origin_xyz_um: number[];
  spacing_xyz_um: number[];
  ct_pyramid_level: number;
  roi_zyx_half_open: number[];
  dtype: string | null;
  sentinel: unknown;
}

export interface ResourceRevision {
  id: string;
  resource_id: string;
  resource_name: string;
  resource_kind: string;
  resource_status: string;
  revision_no: number;
  content_sha256: string;
  bytes: number;
  media_type: string | null;
  schema: string | null;
  scientific_metadata: Record<string, unknown>;
  raw_receipt_preserved: boolean;
  created_by: string;
  created_at: string;
  geometry: Geometry | null;
  locations: ResourceLocation[];
  verifications: Array<{ id: string; method: string; status: string; created_at: string }>;
  verification_progress?: RuntimeProgress | null;
}

export interface ResourceDetail extends Resource {
  latest_revision: ResourceRevision | null;
  revisions: Array<{
    id: string;
    revision_no: number;
    content_sha256: string;
    bytes: number;
    created_at: string;
  }>;
}

export interface ImportJob {
  progress?: RuntimeProgress | null;
  producer_run_id?: string | null;
  id: string;
  project_id: string;
  name: string;
  state: string;
  mode: string;
  source: string | null;
  error: string | null;
  created_at: string;
  updated_at: string | null;
  result: Record<string, unknown> | null;
}

export interface Issue {
  code: string;
  message: string;
  field_path: string | null;
  reason_details: Record<string, unknown>;
}

export interface Preflight {
  ok: boolean;
  errors: Issue[];
  warnings: Issue[];
  runtime_requirements: {
    runtime_profile?: string;
    cuda?: boolean;
    native_tools?: string[];
  };
}

export interface CommandPreview {
  argv: string[];
  env: Record<string, string>;
  effective_parameters: Record<string, unknown>;
  parameter_digest: string;
  output_path?: string;
  notes?: string[];
}

export interface Plan {
  id: string;
  project_id: string;
  state: string;
  recipe_id: string;
  operation_id: string;
  recipe_revision_id: string;
  recipe_revision: number | null;
  request_digest: string;
  contract_digest: string;
  input_revisions: Record<string, string>;
  resolved_inputs: Record<string, { revision_id: string; kind: string | null }>;
  preflight: Preflight;
  workspace_policy: string;
  preview: CommandPreview | null;
  reservation_estimate_bytes: number | null;
  expires_at: string;
  created_by: string;
  created_at: string;
}

export interface CompiledCommand {
  argv: string[];
  env: Record<string, string>;
  output_path: string;
  writes: string[];
  effective_parameters: Record<string, unknown>;
  parameter_digest: string;
  stable_namespace: string;
  notes: string[];
}

export interface Observation {
  progress?: { field?: { local_solves_converged?: boolean | null; global_converged?: boolean | null } };
  execution_state?: string;
  publication_state?: string;
  numerical_state?: string;
  physical_review?: string;
  publication?: Record<string, unknown>;
  receipts?: Record<string, unknown>;
  verification_scope?: string;
  missing?: string[];
  [key: string]: unknown;
}

export interface Attempt {
  id: string;
  attempt_no: number;
  action: string;
  state: string;
  worker_id: string | null;
  runtime_profile_id: string | null;
  compiled: CompiledCommand;
  process_identity: Record<string, unknown>;
  reason: string | null;
  exit_code: number | null;
  observation: Observation | null;
  started_at?: string | null;
  ended_at?: string | null;
  heartbeat_at?: string | null;
  finished_at?: string | null;
}

export interface Run {
  id: string;
  project_id: string;
  name: string;
  operation_id: string;
  recipe_revision_id: string;
  state: string;
  execution_state: string;
  requested_goal: string;
  publication_state: string;
  numerical_state: string;
  physical_review: string;
  revision: number;
  stop_requested: boolean;
  created_by: string;
  created_at: string;
  updated_at: string;
  attempt_count: number;
  latest_attempt: Attempt | null;
  allowed_actions: string[];
  /** CLI commands that can run on this run's own output through the `stage` action. */
  stage_operations?: string[];
  /** Per stage command, the flags a client may set on it (the run directory is Studio's). */
  stage_parameters?: Record<string, Record<string, JsonSchema>>;
  /** Resume flags that may change on resume (sent as payload.parameters of the resume action). */
  resume_parameters?: Record<string, JsonSchema>;
  frozen_request: Record<string, unknown>;
  plan_id: string | null;
}

export interface RunState {
  id: string;
  state: string;
  execution_state: string;
  requested_goal: string;
  publication_state: string;
  numerical_state: string;
  physical_review: string;
  revision: number;
  stop_requested: boolean;
  allowed_actions: string[];
}

export interface Artifact {
  id: string;
  project_id: string;
  run_id: string | null;
  run_name: string | null;
  kind: string;
  relative_path: string;
  sha256: string;
  bytes: number;
  schema: string | null;
  verified: boolean;
  metadata: Record<string, unknown>;
  raw_preserved: boolean;
  created_at: string;
}

export interface Logs {
  stream: "stdout" | "stderr" | "both" | "lasagna" | "lasagna_bounded" | "fibres" | "surfaces";
  ordering?: string;
  size?: number;
  updated_at?: number;
  offset: number;
  next_offset: number;
  data: string;
}

export interface RunMonitoring {
  generated_at: number;
  historical?: boolean;
  attempt_id: string | null;
  activity: string;
  inputs: { lasagna: string; fibres: string };
  timing: {
    elapsed_seconds: number;
    attempt_seconds: number | null;
    queue_seconds: number | null;
    started_at?: number | null;
    ended_at?: number | null;
  };
  heartbeat: { at?: number | null; age_seconds: number | null; stale: boolean };
  last_progress_at: number | null;
  last_activity_at?: number | null;
  resources_stale?: boolean;
  resources: Record<string, number | string | boolean>;
  warnings: string[];
  diagnostics: string[];
  stages: Array<{
    id: string;
    label: string;
    state: string;
    mode: string;
    seconds: number | null;
    detail: string;
    counters: Record<string, number>;
    phase?: string;
    progress_inherited?: boolean;
    progress?: RuntimeProgress;
    field_monitor?: FieldMonitor;
    mesh_monitor?: MeshMonitor;
    checkpoint?: { file: string; updated_at?: number; verified: boolean; note: string } | null;
  }>;
}

export interface MeshMonitor {
  phase: string;
  unit: "tiles";
  completed: number | null;
  total: number | null;
  rate_per_second: number | null;
  eta_seconds: number | null;
  last_progress_at: number | null;
  finished: boolean;
  sheet_step: number | null;
  requested: Array<{ phi: number; w: number | null }>;
  levels: Array<{
    level: number;
    faces: number | null;
    vertices: number | null;
    components: number | null;
    empty: boolean;
  }> | null;
}

export interface FieldMonitor {
  result_retained?: boolean;
  history_retained_at?: number;
  sweep_history?: {
    checkpoint_sha256: string;
    sweep_budget: number;
    blocks_per_sweep: number;
    completed_sweeps: number;
    omitted_sweeps: number;
    rows: Array<{
      sweep: number;
      cores: number;
      max_core_update: number | null;
      verification: {
        relative_residual: number;
        residual_l2: number;
        rhs_l2: number;
        rtol: number;
        global_converged: boolean;
        checkpoint_sha256: string;
        sweep_budget: number;
        attempt_id: string;
        attempt_no: number;
        observed_at: number;
      } | null;
    }>;
  } | null;
  result?: {
    execution_finished: boolean;
    global_converged: boolean;
    ready: boolean;
    completed_sweeps: number;
    sweep_budget: number;
    completed_solves: number;
    blocks_per_sweep: number;
    specs: Array<{ label: string; value: string | number | number[] | null }>;
    continuation?: { available: boolean; reason?: string | null; budget?: number; max_total?: number };
  } | null;
  phase: string;
  phases: Array<{
    id: string;
    label: string;
    state: string;
    completed: number | null;
    total: number | null;
    unit: string;
  }>;
  last_pair_id: number | null;
  sweep: number | null;
  sweeps: number | null;
  blocks_per_sweep: number | null;
  active_block?: number | null;
  schwarz?: {
    coarse_factor: number;
    step: "coarse-residual" | "coarse-solve" | "coarse-apply" | "tiles" | null;
    coarse: {
      size?: number;
      setup_s?: number;
      residual_norm?: number;
      relative_residual?: number;
      solve_s?: number;
      sweep?: number;
      next_block?: number;
      method?: string;
      stage?: string;
    };
    residual_history: Array<{ sweep: number; relative_residual: number | null; coarse_s: number | null }>;
  } | null;
  memory?: {
    tier: "disk" | "field" | "all";
    requested: string | null;
    source: string | null;
    checkpoint: "block" | "sweep" | null;
    warning: string | null;
    note: string | null;
    available_bytes: number | null;
    reserve_bytes: number | null;
    usable_bytes: number | null;
    field_bytes: number | null;
    observation_bytes: number | null;
    field_cache_bytes: number | null;
    observation_cache_bytes: number | null;
    observations_cached_fraction: number | null;
  } | null;
  checkpoint_policy?: {
    policy: "block" | "sweep";
    running: boolean | null;
    pending_chunks: number | null;
    flushes: number | null;
    chunks: number | null;
    bytes: number | null;
    seconds: number | null;
    last_s: number | null;
  } | null;
  latest_solver: { iterations?: number; relative_residual?: number; residual_norm?: number };
  verification: { global_converged: boolean | null; residual_l2: number | null; rhs_l2: number | null };
  rate_per_second: number | null;
  eta_seconds: number | null;
  last_progress_at: number | null;
  updated_at: number | null;
}

export interface RuntimeProgress {
  phase: string;
  status?: string;
  completed: number;
  total: number | null;
  unit: string | null;
  elapsed_seconds: number;
  rate_per_second: number | null;
  eta_seconds: number | null;
  activity_at?: number;
  advanced_at?: number | null;
  counters: Record<string, number>;
}

export interface RunOutputFile {
  path: string;
  bytes: number;
}

export interface RunOutputs {
  run_id: string;
  output_root: string;
  exists: boolean;
  sheets: RunOutputFile[];
  meshes: RunOutputFile[];
  truncated: boolean;
}

export interface ExperimentTrial {
  id: string;
  index: number;
  state: string;
  parameters: Record<string, unknown>;
  run_id: string | null;
  run_state: string | null;
  execution_state: string | null;
  numerical_state: string | null;
  physical_review: string | null;
  evaluations: Array<{ id: string; method: string; result: Record<string, unknown>; created_at: string }>;
}

export interface Experiment {
  id: string;
  project_id: string;
  name: string;
  state: string;
  frozen_inputs: { input_revisions: Record<string, string>; base_parameters: Record<string, unknown> };
  evaluation: Record<string, unknown>;
  plan: {
    recipe_id: string;
    sweep: Record<string, unknown[]>;
    max_trials: number;
    budget_seconds: number | null;
    trials: number;
  };
  created_by: string;
  created_at: string;
  trials: ExperimentTrial[];
  coverage: { planned: number; queued: number; blocked: number };
}

export interface Comparison {
  experiment_id: string;
  evaluation_protocol: Record<string, unknown>;
  denominators: Record<string, number>;
  trials: ExperimentTrial[];
  notice?: string;
}

export interface Worker {
  id: string;
  name: string;
  status: string;
  hostname: string | null;
  capabilities: Record<string, unknown>;
  last_heartbeat: string | null;
  started_at: string | null;
}

export interface RuntimeProfile {
  id: string;
  name: string;
  kind: string;
  platform: string;
  python_executable: string | null;
  cli_executable: string | null;
  cuda: boolean;
  status: string;
  capabilities: Record<string, unknown>;
  created_at: string;
}

export interface AuditEvent {
  id: number;
  project_id: string | null;
  actor: string;
  action: string;
  object_type: string;
  object_id: string | null;
  detail: Record<string, unknown>;
  correlation_id: string;
  created_at: string;
}

export interface StorageRoot {
  id: string;
  name: string;
  path?: string;
  kind: string;
  managed: boolean;
  read_only: boolean;
  total_bytes: number;
  used_bytes: number;
  free_bytes: number;
  reserved_bytes: number;
}

export interface Reservation {
  id: string;
  run_id: string | null;
  bytes: number;
  state: string;
  expires_at: string | null;
  created_at: string;
  released_at: string | null;
}

export interface Pin {
  id: string;
  revision_id: string;
  reason: string | null;
  created_by: string;
  created_at: string;
}

export interface RetentionCandidate {
  kind: string;
  run_id?: string;
  path?: string;
  bytes: number;
  reason: string;
  state?: string;
}

export interface RetentionPreview {
  dry_run: boolean;
  grace_days: number;
  candidates: RetentionCandidate[];
  protected: Array<{ kind: string; run_id?: string; reason: string }>;
  candidate_bytes: number;
  active_runs: string[];
}

export interface RetentionApply {
  dry_run: false;
  removed: number;
  freed_bytes: number;
  preview: RetentionPreview;
}

export interface Archive {
  id: string;
  path?: string;
  sha256: string;
  bytes: number;
  created_at: string;
}

export interface RestoreJob {
  id: string;
  archive_id: string;
  project_id: string;
  state: string;
  request: Record<string, unknown>;
  result: Record<string, unknown> | null;
  created_by: string;
  created_at: string;
  updated_at: string;
}

export interface StorageUsage {
  run_count: number;
  workspace_bytes: number;
  published_bytes: number;
  reserved_bytes: number;
  pin_count: number;
}

export interface Bookmark {
  id: string;
  name: string;
  target_type: string;
  target_id: string;
  view: Record<string, unknown>;
  version: number;
  created_by: string;
  created_at: string;
}

export interface ModelTool {
  id: string;
  name: string;
  kind: string;
  version: string;
  sha256: string | null;
  path: string | null;
  trust: string;
  status: string;
  capabilities: Record<string, unknown>;
  created_at: string;
}
export type RoiBounds = [number, number, number, number, number, number];

export interface InputCoverage {
  status: "none" | "known" | "unknown" | "incompatible" | "intrinsic";
  regions: RoiBounds[];
  shape_zyx?: [number, number, number];
  inputs: Array<{ parameter: string; revision_id: string; name: string; regions?: RoiBounds[] }>;
  errors: Array<{ code: string; message: string; field_path: string }>;
}
