import type { EngineEvent, EngineLogs } from "../api/schema";
import type { MeshModel } from "../mesh/geometry";

export const PRODUCT_ENDPOINT =
  "download_engine_product_v1_projects__project_id__engine_runs__run_id__products__name__get" as const;

export type ComputeMode = "auto" | "gpu" | "cpu";

export interface SimpleWorkflowPreset {
  id: string;
  operation: string;
  title: string;
  description: string;
  inputLabel: string;
  defaultFilename: string;
  requiresInput: boolean;
}

export const SIMPLE_WORKFLOW_PRESETS: readonly SimpleWorkflowPreset[] = [
  {
    id: "full-ct",
    operation: "run",
    title: "Full CT workflow",
    description: "Run reconstruction and surface extraction",
    inputLabel: "CT scan revision",
    defaultFilename: "ct.npy",
    requiresInput: true,
  },
  {
    id: "extract-sheet",
    operation: "extract-sheet",
    title: "Extract sheet",
    description: "Generate meshes from a winding field",
    inputLabel: "Winding field revision",
    defaultFilename: "field.npy",
    requiresInput: true,
  },
  {
    id: "system-check",
    operation: "demo",
    title: "System check",
    description: "Run diagnostics and offline demo",
    inputLabel: "Project input",
    defaultFilename: "",
    requiresInput: false,
  },
] as const;

export function workflowLabelForOperation(operation?: string, fallback?: string): string {
  const preset = SIMPLE_WORKFLOW_PRESETS.find((item) => item.operation === operation);
  if (preset) return preset.title;
  if (operation === "doctor") return "System check";
  if (operation === "sheets") return "Extract sheet";
  return fallback || operation || "Native run";
}

export function autoBindInputFilename(
  resourceName: string | undefined,
  operation: string,
  inputFields?: string[] | null,
): string {
  if (inputFields && inputFields.length > 0 && inputFields[0]) {
    return inputFields[0];
  }
  const preset = SIMPLE_WORKFLOW_PRESETS.find((item) => item.operation === operation);
  const fallback = preset?.defaultFilename || "ct.npy";
  if (!resourceName) return fallback;
  const base = resourceName.split(/[\\/]/).pop()?.trim() ?? "";
  if (operation === "run" && (!base || /\.npy$/i.test(base))) {
    return "ct.npy";
  }
  const cleaned = base.replace(/[^A-Za-z0-9_.-]+/g, "_").replace(/^[^A-Za-z0-9]+/, "");
  const reserved = new Set(["recipe.json", "source.json", "product.events.jsonl", "product", "stop"]);
  if (!cleaned || reserved.has(cleaned.toLowerCase())) return fallback;
  return cleaned.slice(0, 132);
}

export function starterRecipeForOperation(
  operation: string,
  inputName?: string,
  inputFields?: string[] | null,
): Record<string, unknown> {
  const boundName =
    inputName ||
    (inputFields?.[0] ?? (operation === "extract-sheet" || operation === "sheets" ? "field.npy" : "ct.npy"));
  if (["demo", "doctor", "resources inspect"].includes(operation)) {
    return {};
  }
  if (["run", "plan", "prepared build"].includes(operation)) {
    return { ...SAMPLE_RECIPE, ct: boundName };
  }
  if (operation === "extract-sheet") {
    return {
      schema: "sprezzatura-extract-sheet-v1",
      source: boundName,
      level: 0,
      extractor: "surface-nets",
    };
  }
  if (operation === "sheets") {
    return {
      schema: "sprezzatura-sheets-v1",
      field: boundName,
      levels: [0],
    };
  }
  if (operation.startsWith("scroll ")) {
    return {
      schema: "sprezzatura-scroll-v1",
      frame: SAMPLE_RECIPE.frame,
      sheet_step: SAMPLE_RECIPE.sheet_step,
    };
  }
  if (operation === "fetch-zarr") {
    return { schema: "sprezzatura-fetch-zarr-v1", online: false };
  }
  if (operation === "benchmark") {
    return { schema: "sprezzatura-benchmark-v1" };
  }
  if (operation === "wfrows") {
    return { schema: "sprezzatura-wfrows-v1", source: boundName };
  }
  return inputFields && inputFields.length > 0 ? { [inputFields[0]]: boundName } : {};
}

export function starterSourceForOperation(operation: string, inputName = "ct.npy"): string {
  if (operation === "scroll run") {
    return JSON.stringify({ volume: inputName }, null, 2);
  }
  return "";
}

export function buildSimpleModeRecipe(args: {
  operation: string;
  inputName?: string;
  computeMode: ComputeMode;
  cudaAvailable?: boolean;
}): Record<string, unknown> {
  const base = starterRecipeForOperation(args.operation, args.inputName);
  if (args.operation !== "run") return base;
  const useGpu = args.computeMode === "gpu" || (args.computeMode === "auto" && Boolean(args.cudaAvailable));
  return {
    ...base,
    solver: useGpu ? { ...GPU_SAMPLE_RECIPE.solver } : { ...SAMPLE_RECIPE.solver },
  };
}

export interface FormattedEngineEvent {
  timestamp: string | null;
  stage: string | null;
  level: string | null;
  message: string;
}

export function formatEngineEvent(item: EngineEvent): FormattedEngineEvent {
  const timestamp = item.ts ?? (typeof item.elapsed_s === "number" ? `${item.elapsed_s.toFixed(1)}s` : null);
  const stage = item.stage ?? item.component ?? null;
  const level = item.level ?? null;
  const rawType = (item as { type?: unknown }).type;
  const label = item.message || item.event || (typeof rawType === "string" ? rawType : "event");
  const details: string[] = [label];
  if (typeof item.done === "number" && typeof item.total === "number" && item.total > 0) {
    details.push(`${item.done}/${item.total}`);
  }
  if (typeof item.residual === "number") {
    details.push(`residual ${item.residual.toExponential(2)}`);
  }
  if (typeof item.exit_code === "number") {
    details.push(`exit ${item.exit_code}`);
  }
  return { timestamp, stage, level, message: details.join(" · ") };
}

export interface EngineOperation {
  invocation: string;
  summary: string;
  budget: string | null;
  stages: boolean;
  resume: boolean;
  resume_stages: boolean;
  keep_sweeps: boolean;
  verify: boolean;
  requires_provider?: boolean;
  inline_options?: Record<string, string> | null;
  input_fields?: string[] | null;
}

export interface EngineRun {
  run_id: string;
  attempt_id: string;
  publication_attempt_id?: string;
  operation: string;
  command: string;
  status: string;
  stop_requested?: boolean;
  submitted_at?: string;
  result?: Record<string, unknown>;
  manifest_sha256?: string;
  products?: Record<string, string>;
  partial?: boolean;
  diagnostic?: { category: string; field: string; hint: string };
  binary_sha256: string;
  cuda_sha256?: string;
  surface_cuda_sha256?: string;
  cudss_sha256?: string;
}

export const SAMPLE_RECIPE = {
  schema: "sprezzatura-native-v1",
  frame: "synthetic/planar",
  calibration: "Two bright and two dark samples per period",
  sheet_step: 1,
  grid: { shape_zyx: [6, 8, 32], spacing_xyz: [1.5, 2.75, 3.75] },
  ct: "ct.npy",
  solver: { mode: "session", maxiter: 1000 },
  surface: { level: 2.15, pitch_um: 1, offsets_um: [-1.5, 0, 1.5] },
};

export const GPU_SAMPLE_RECIPE = {
  ...SAMPLE_RECIPE,
  solver: {
    device: "cuda:0",
    mode: "resident",
    dtype: "float64",
    method: "pcg",
    preconditioner: "jacobi",
    rtol: 1e-10,
    maxiter: 4000,
  },
};

export function buildInlineRecipe(sourceName?: string) {
  return {
    schema: "sprezzatura-inline-v1",
    source: sourceName,
    "voxel-um": 1,
    "sheet-step": SAMPLE_RECIPE.sheet_step,
    frame: SAMPLE_RECIPE.frame,
    calibration: SAMPLE_RECIPE.calibration,
    mode: "session",
  };
}

export function documentText(text: string): string {
  // Check the syntax, then let the server validate duplicate keys and exact numbers.
  const value = JSON.parse(text);
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Expected a JSON object.");
  return text;
}

export function sortObjProducts(products?: Record<string, string>): string[] {
  const names = Object.keys(products ?? {}).filter((name) => name.endsWith(".obj"));
  const rank = (n: string) => (n === "mesh.obj" ? 0 : n === "data~mesh.obj" ? 1 : n.endsWith("~mesh.obj") ? 2 : 3);
  names.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  return names;
}

export function buildNativeMeshModel(activeMesh: string, binding?: string): MeshModel | undefined {
  if (!binding || !activeMesh) return undefined;
  return {
    id: "native",
    binding,
    name: activeMesh,
    path: activeMesh,
    format: "obj",
    bytes: 0,
    modes: {
      "3d": { available: true, reason: null },
      flat: {
        available: false,
        reason:
          "Flattened view is unavailable in inline raw OBJ preview. Open in Mesh viewer to inspect flattened coordinates.",
      },
      "3d-ct": {
        available: false,
        reason:
          "CT texture is unavailable in inline raw OBJ preview. Open in Mesh viewer to inspect saved CT textures.",
      },
      "flat-ct": {
        available: false,
        reason:
          "Flattened CT view is unavailable in inline raw OBJ preview. Open in Mesh viewer to inspect flattened CT textures.",
      },
    },
  };
}

export function canFlattenEngineRun(run?: Pick<EngineRun, "status" | "products">): boolean {
  if (!run || !["SUCCEEDED", "PAUSED"].includes(run.status)) return false;
  if (run.products !== undefined) return sortObjProducts(run.products).length > 0;
  return true;
}

export function flattenDisabledReason(run?: Pick<EngineRun, "status" | "products">): string {
  if (!run || ["QUEUED", "RUNNING", "STOP_REQUESTED"].includes(run.status)) {
    return "Waiting for extraction to finish before flattening.";
  }
  if (!["SUCCEEDED", "PAUSED"].includes(run.status)) {
    return `Extraction ended with status ${run.status} and has no .obj meshes to flatten.`;
  }
  return "This run produced no .obj mesh products to flatten.";
}

export function assertProductMatchesReceipt(
  name: string,
  sha256: string,
  run: Pick<EngineRun, "products" | "publication_attempt_id" | "attempt_id">,
  productAttemptId?: string,
): void {
  const attempt = run.publication_attempt_id ?? run.attempt_id;
  if (sha256 !== run.products?.[name] || productAttemptId !== attempt) {
    throw new Error("Product no longer matches the completion receipt.");
  }
}

export function canVerifyChunkForOperation(operation?: string): boolean {
  return ["run", "prepared build", "scroll tiles", "scroll merge"].includes(operation ?? "");
}

export function allowZeroInputsForOperation(operation: string): boolean {
  return [
    "scroll plan",
    "fetch-zarr",
    "benchmark",
    "extract-sheet",
    "fibres",
    "winding",
    "calibrate-spiral",
    "audit-surface",
  ].includes(operation);
}

export function initialFormStateForOperation(
  nextOp: string,
  operations: EngineOperation[],
): { recipe: string; source: string; inputs: Array<{ name: string; id: string }> } {
  const fields = operations.find((op) => op.invocation === nextOp)?.input_fields;
  const emptyInputs =
    fields?.length === 0 || ["scroll plan", "demo", "doctor", "resources inspect", "benchmark"].includes(nextOp);
  const defaultInputName = emptyInputs ? "" : autoBindInputFilename(undefined, nextOp, fields);
  const starter = starterRecipeForOperation(nextOp, defaultInputName || undefined, fields);
  return {
    recipe: Object.keys(starter).length === 0 ? "{}" : JSON.stringify(starter, null, 2),
    source: starterSourceForOperation(nextOp, defaultInputName || "ct.npy"),
    inputs: emptyInputs ? [] : [{ name: defaultInputName, id: "" }],
  };
}

export function buildEngineActionOptions(
  selected: EngineOperation | undefined,
  args: { budget: string; keep: string; until: string; isRunView: boolean },
): Record<string, unknown> {
  return {
    ...(selected?.budget && args.budget !== "" ? { iterations: Number(args.budget) } : {}),
    ...(selected?.keep_sweeps && args.keep !== "" ? { keep_sweeps: Number(args.keep) } : {}),
    ...((args.isRunView ? selected?.resume_stages : selected?.stages) && args.until ? { until: args.until } : {}),
  };
}

export function buildEngineContinueBody(
  action: "verify" | "resume" | "stop",
  args: {
    expectedAttemptId?: string;
    canChunk: boolean;
    chunk: string;
    options: Record<string, unknown>;
  },
): Record<string, unknown> {
  if (action === "stop") return { action, expected_attempt_id: args.expectedAttemptId };
  if (action === "verify") return { action, ...(args.canChunk && args.chunk ? { chunk: Number(args.chunk) } : {}) };
  return { action, ...args.options };
}

export function buildEngineStartPayload(
  operation: string,
  inputs: Array<{ name: string; id: string }>,
  options: Record<string, unknown>,
  recipe: string,
  source: string,
): string {
  const bindings = Object.fromEntries(inputs.map(({ name, id }) => [name, id]));
  if (Object.keys(bindings).length !== inputs.length) throw new Error("Use a distinct filename for every input.");
  const fields = JSON.stringify({ operation, inputs: bindings, ...options }).slice(0, -1);
  const volume = operation === "scroll run" ? `,"source":${documentText(source)}` : "";
  return `${fields},"recipe":${documentText(recipe)}${volume}}`;
}

export function filterCompletedWfrowsRuns(runs?: EngineRun[]): EngineRun[] {
  return (runs ?? []).filter((r) => r.operation === "wfrows" && r.status === "SUCCEEDED");
}

export const LIVE_TAIL_MAX_ITEMS = 500;
export const LOG_EXPORT_PAGE_LIMIT = 100;
export const LOG_EXPORT_MAX_PAGES = 100;
export const LOG_EXPORT_MAX_LINES = 10_000;

function fallbackTailKey(item: { seq?: number | null }): string {
  const rec = item as Record<string, unknown>;
  return JSON.stringify([
    rec.ts ?? null,
    rec.event ?? null,
    rec.stage ?? null,
    rec.level ?? null,
    rec.component ?? null,
    rec.message ?? null,
  ]);
}

export function appendTailEntries<T extends { seq?: number | null }>(
  prev: T[],
  batch: T[],
  maxItems = LIVE_TAIL_MAX_ITEMS,
): T[] {
  if (!batch.length) return prev;
  const seenSeqs = new Set<number>();
  const seenFallback = new Set<string>();
  for (const item of prev) {
    if (typeof item.seq === "number") seenSeqs.add(item.seq);
    else seenFallback.add(fallbackTailKey(item));
  }
  const additions: T[] = [];
  for (const item of batch) {
    if (typeof item.seq === "number") {
      if (seenSeqs.has(item.seq)) continue;
      seenSeqs.add(item.seq);
    } else {
      const key = fallbackTailKey(item);
      if (seenFallback.has(key)) continue;
      seenFallback.add(key);
    }
    additions.push(item);
  }
  if (!additions.length) return prev;
  const combined = prev.length ? [...prev, ...additions] : additions;
  return combined.length > maxItems ? combined.slice(-maxItems) : combined;
}

export function formatStructuredLogLine(item: EngineEvent): string {
  return `${item.ts ? `[${item.ts}] ` : ""}${item.level ? `[${item.level}] ` : ""}${item.component ? `[${item.component}] ` : ""}${item.message ?? formatEngineEvent(item).message}`;
}

export interface LogFilterState {
  level: string;
  stage: string;
  component: string;
  heartbeats: boolean;
}

export function describeActiveLogFilters(filters: LogFilterState): string[] {
  const parts: string[] = [];
  if (filters.level) parts.push(`level=${filters.level}`);
  if (filters.stage.trim()) parts.push(`stage=${filters.stage.trim()}`);
  if (filters.component.trim()) parts.push(`component=${filters.component.trim()}`);
  if (filters.heartbeats) parts.push("heartbeats=on");
  return parts;
}

export interface LogExportProgress {
  pagesFetched: number;
  linesFetched: number;
}

export interface LogExportResult {
  lines: string[];
  pagesFetched: number;
  truncated: boolean;
}

function createExportAbortError(signal?: AbortSignal): Error | DOMException {
  if (signal?.reason instanceof Error || signal?.reason instanceof DOMException) {
    return signal.reason;
  }
  return new DOMException("Log export aborted.", "AbortError");
}

export async function fetchAllAttemptLogs(options: {
  fetchPage: (cursor: number, limit: number, signal?: AbortSignal) => Promise<EngineLogs>;
  formatLine?: (item: EngineLogs["logs"][number]) => string;
  signal?: AbortSignal;
  onProgress?: (progress: LogExportProgress) => void;
  pageLimit?: number;
  maxPages?: number;
  maxLines?: number;
}): Promise<LogExportResult> {
  const {
    fetchPage,
    formatLine = formatStructuredLogLine,
    signal,
    onProgress,
    pageLimit = LOG_EXPORT_PAGE_LIMIT,
    maxPages = LOG_EXPORT_MAX_PAGES,
    maxLines = LOG_EXPORT_MAX_LINES,
  } = options;

  const lines: string[] = [];
  let cursor = 0;
  let pagesFetched = 0;
  let truncated = false;

  while (true) {
    if (signal?.aborted) throw createExportAbortError(signal);
    const page = await fetchPage(cursor, pageLimit, signal);
    if (signal?.aborted) throw createExportAbortError(signal);

    pagesFetched += 1;
    for (const item of page.logs) {
      if (lines.length >= maxLines) {
        truncated = true;
        break;
      }
      lines.push(formatLine(item));
    }

    onProgress?.({ pagesFetched, linesFetched: lines.length });

    if (truncated) break;

    const nextCursor = page.next_cursor;
    if (nextCursor === null || nextCursor === undefined || nextCursor <= cursor) {
      break;
    }

    if (pagesFetched >= maxPages) {
      truncated = true;
      break;
    }

    cursor = nextCursor;
  }

  return { lines, pagesFetched, truncated };
}

export interface EngineLaunchPreflight {
  blocked: boolean;
  reasons: string[];
  message: string | null;
  showImportLink: boolean;
}

export function requiresInputForEngineForm(args: {
  view: "simple" | "expert";
  operation: string;
  inputFields?: string[] | null;
}): boolean {
  if (args.view === "simple") {
    const preset = SIMPLE_WORKFLOW_PRESETS.find((item) => item.operation === args.operation);
    if (preset) return preset.requiresInput;
  }
  if (args.inputFields?.length === 0) return false;
  return !allowZeroInputsForOperation(args.operation);
}

export function computeEngineLaunchBlockers(args: {
  role?: string | null;
  workerStatus?: string | null;
  capabilitiesPending?: boolean;
  capabilitiesError?: boolean;
  resourcesPending?: boolean;
  resourcesError?: boolean;
  providerUnavailable?: boolean;
  requiresInput: boolean;
  noAvailableRevisions: boolean;
  hasMissingInputSelection: boolean;
}): EngineLaunchPreflight {
  const reasons: string[] = [];
  const canOperate = args.role === "operator" || args.role === "admin";
  if (!canOperate) {
    reasons.push("your project role is read-only (operator or admin required)");
  }
  if (args.workerStatus !== "ONLINE") {
    if (args.capabilitiesError && !args.workerStatus) {
      reasons.push("Engine worker capabilities could not be loaded");
    } else if (args.capabilitiesPending && !args.workerStatus) {
      reasons.push("checking Engine worker status");
    } else {
      reasons.push("Engine worker is offline");
    }
  }
  if (args.providerUnavailable) {
    reasons.push("no authorized inference provider is available");
  }
  let showImportLink = false;
  if (args.requiresInput && args.resourcesPending) {
    reasons.push("loading project assets");
  } else if (args.requiresInput && args.resourcesError) {
    reasons.push("project assets could not be loaded");
  } else if (args.requiresInput && args.noAvailableRevisions) {
    reasons.push("no project assets are available");
    showImportLink = true;
  } else if (args.hasMissingInputSelection) {
    reasons.push("select a project input revision");
  }

  if (reasons.length === 0) {
    return { blocked: false, reasons, message: null, showImportLink: false };
  }
  const joined =
    reasons.length === 1
      ? reasons[0]
      : reasons.length === 2
        ? `${reasons[0]} and ${reasons[1]}`
        : `${reasons.slice(0, -1).join(", ")}, and ${reasons[reasons.length - 1]}`;
  return {
    blocked: true,
    reasons,
    message: `Run cannot be queued yet: ${joined}.`,
    showImportLink,
  };
}
