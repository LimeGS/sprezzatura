import type { MeshModel } from "../mesh/geometry";

export const PRODUCT_ENDPOINT =
  "download_engine_product_v1_projects__project_id__engine_runs__run_id__products__name__get" as const;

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
  const disabled = { available: false, reason: null };
  return {
    id: "native",
    binding,
    name: activeMesh,
    path: activeMesh,
    format: "obj",
    bytes: 0,
    modes: { "3d": { available: true, reason: null }, flat: disabled, "3d-ct": disabled, "flat-ct": disabled },
  };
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

export function needsCapabilitiesForOperation(
  operation: string,
  runtimeData?: {
    operations: EngineOperation[];
    runtime_identity?: {
      cuda_sha256?: string;
      surface_cuda_sha256?: string;
      cudss_sha256?: string;
    };
  },
): boolean {
  return (
    !!runtimeData?.runtime_identity?.cuda_sha256 ||
    !!runtimeData?.runtime_identity?.surface_cuda_sha256 ||
    !!runtimeData?.runtime_identity?.cudss_sha256 ||
    ["fetch-zarr", "extract-sheet", "reconstruct", "benchmark", "calibrate-spiral", "audit-surface"].includes(
      operation,
    ) ||
    !!runtimeData?.operations.find((item) => item.invocation === operation)?.requires_provider
  );
}

export function initialFormStateForOperation(
  nextOp: string,
  operations: EngineOperation[],
): { recipe: string; inputs: Array<{ name: string; id: string }> } {
  const fields = operations.find((op) => op.invocation === nextOp)?.input_fields;
  const emptyInputs =
    fields?.length === 0 || ["scroll plan", "demo", "doctor", "resources inspect", "benchmark"].includes(nextOp);
  return {
    recipe: ["demo", "doctor", "resources inspect"].includes(nextOp) ? "{}" : "",
    inputs: emptyInputs ? [] : [{ name: fields ? "" : "ct.npy", id: "" }],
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
