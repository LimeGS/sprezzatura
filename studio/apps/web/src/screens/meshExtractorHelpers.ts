import type { MeshSource, Plan } from "../api/types";

export function numbers(raw: string, label = "Values"): number[] {
  if (!raw.trim() || raw.split(",").some((part) => !part.trim()))
    throw new Error(`${label}: enter finite numbers; blank entries are not allowed.`);
  const values = raw
    .trim()
    .split(/[,\s]+/)
    .map(Number);
  if (values.some((value) => !Number.isFinite(value))) throw new Error(`${label}: all values must be finite numbers.`);
  return values;
}

export function levelsFor(mode: string, list: string, start: string, end: string, step: string): number[] {
  let levels: number[];
  if (mode === "list") {
    levels = numbers(list, "Raw phi levels");
  } else {
    if ([start, end, step].some((value) => !value.trim()))
      throw new Error("Enter range start, end and a positive step.");
    const lo = Number(start),
      hi = Number(end),
      stride = Number(step);
    if (![lo, hi, stride].every(Number.isFinite) || stride <= 0 || hi < lo) {
      throw new Error("Range requires finite start ≤ end and a positive step.");
    }
    const intervals = (hi - lo) / stride;
    const count = Math.floor(intervals + Number.EPSILON * Math.abs(intervals) * 4) + 1;
    if (!Number.isSafeInteger(count) || count < 1 || count > 4096)
      throw new Error("Request between 1 and 4096 distinct levels.");
    levels = Array.from({ length: count }, (_, index) => lo + index * stride);
  }
  if (levels.length > 4096 || !levels.every(Number.isFinite) || new Set(levels).size !== levels.length) {
    throw new Error("Request between 1 and 4096 finite, distinct levels.");
  }
  return levels;
}

export function windingsFor(start: string, end: string, step: string): number[] {
  if ([start, end, step].some((value) => !value.trim()))
    throw new Error("Enter W start, end and a positive integer step.");
  const lo = Number(start),
    hi = Number(end),
    stride = Number(step);
  if (![lo, hi, stride].every(Number.isSafeInteger)) throw new Error("W start, end and step must be integers.");
  if (stride <= 0 || hi < lo) throw new Error("W range requires start ≤ end and a positive integer step.");
  const count = Math.floor((hi - lo) / stride) + 1;
  if (!Number.isSafeInteger(count) || count < 1 || count > 4096)
    throw new Error("Request between 1 and 4096 W levels.");
  return Array.from({ length: count }, (_, index) => lo + index * stride);
}

export function spread(values: number[], count = 10): number[] {
  if (values.length <= count) return values;
  const picks = new Set<number>();
  for (let index = 0; index < count; index++)
    picks.add(values[Math.round((index * (values.length - 1)) / (count - 1))]);
  return [...picks];
}

export const EXECUTION_DEFAULTS = {
  tile: "128",
  level_batch: "4",
  cache_bytes: "0",
  mesh_bytes: "536870912",
  reserve_bytes: "0",
};

export const EXECUTION_LABELS: Record<keyof typeof EXECUTION_DEFAULTS, string> = {
  tile: "Tile size",
  level_batch: "Level batch",
  cache_bytes: "Field cache bytes",
  mesh_bytes: "Mesh memory bytes",
  reserve_bytes: "Disk reserve bytes",
};

export function expiresAt(plan: Pick<Plan, "expires_at">): number {
  return Date.parse(/[Zz]|[+-]\d\d:\d\d$/.test(plan.expires_at) ? plan.expires_at : `${plan.expires_at}Z`);
}

export type NativeFlatteningMode = "cuda-slim" | "fibre-slim" | "slim" | "lscm";
export type NativeExtractorMode = "surface-nets" | "tetra";

export interface NativeExtractionInput {
  source: MeshSource;
  geometry: {
    frame: string;
    voxel_um: number;
    origin_xyz: number[];
    spacing_xyz: number[];
    shape_zyx: number[];
    sheet_step: number;
  };
  levels: number[];
  extractor: NativeExtractorMode;
  chain: boolean;
  sheetLock: boolean;
  flattening: NativeFlatteningMode;
  pitchUm: number;
  ctRevisionId?: string;
  cudssSha256?: string;
  surfaceCudaSha256?: string;
  cudssAuthorized?: boolean;
  surfaceCudaAuthorized?: boolean;
  onlineFetchAuthorized?: boolean;
}

export interface NativeExtractionPayload {
  operation: "run" | "sheets" | "extract-sheet";
  inputs: Record<string, string>;
  recipe: Record<string, unknown>;
  until?: "mesh";
}

function fieldInputBinding(source: MeshSource): string {
  return source.id.startsWith("asset:") ? source.id.slice("asset:".length) : source.id;
}

export function buildNativeExtractionSubmission(input: NativeExtractionInput): NativeExtractionPayload {
  const { source, geometry, levels, extractor, chain, sheetLock, flattening, pitchUm } = input;
  if (!levels.length) throw new Error("Select at least one winding level.");
  if (!Number.isFinite(pitchUm) || pitchUm <= 0) throw new Error("Pixel pitch must be a positive finite number.");

  const inputs: Record<string, string> = {};
  if (input.ctRevisionId) {
    inputs["ct.npy"] = input.ctRevisionId;
  }

  if (source.kind === "zarr" || sheetLock) {
    if (source.kind === "zarr") {
      if (!source.url) throw new Error("Streamed Zarr source is missing its URL descriptor.");
      if (!input.onlineFetchAuthorized) {
        throw new Error("Remote Zarr streaming requires online fetch authorization on the C++ worker.");
      }
    } else {
      inputs["field.npy"] = fieldInputBinding(source);
    }
    const recipe: Record<string, unknown> = {
      schema: "sprezzatura-sheet-extract-v1",
      field: source.kind === "zarr" ? { url: source.url, cache_dir: "zarr-cache", online: true } : "field.npy",
      grid: {
        origin_xyz: geometry.origin_xyz,
        spacing_xyz: geometry.spacing_xyz,
      },
      sheet_step: geometry.sheet_step,
      sheet_lock: sheetLock,
      pitch_um: pitchUm,
      flattening: flattening === "fibre-slim" ? "fibre-slim" : "auto",
    };
    if (flattening === "cuda-slim") {
      if (input.cudssAuthorized && input.cudssSha256) recipe.cudss = input.cudssSha256;
      else if (input.surfaceCudaAuthorized && input.surfaceCudaSha256) recipe.surface_cuda = input.surfaceCudaSha256;
      else throw new Error("CUDA SLIM is not authorized on this C++ worker.");
    } else if (flattening === "fibre-slim" && input.surfaceCudaAuthorized && input.surfaceCudaSha256) {
      recipe.surface_cuda = input.surfaceCudaSha256;
    }
    if (levels.length === 1) recipe.level = levels[0];
    else recipe.levels = levels;
    if (input.ctRevisionId) recipe.ct = "ct.npy";
    return { operation: "extract-sheet", inputs, recipe };
  }

  inputs["field.npy"] = fieldInputBinding(source);
  const surface: Record<string, unknown> = {
    extractor,
    pitch_um: pitchUm,
  };
  if (chain) {
    surface.flattening = flattening;
    if (flattening === "cuda-slim") {
      if (input.cudssAuthorized && input.cudssSha256) surface.cudss = input.cudssSha256;
      else if (input.surfaceCudaAuthorized && input.surfaceCudaSha256) surface.surface_cuda = input.surfaceCudaSha256;
      else throw new Error("CUDA SLIM is not authorized on this C++ worker.");
    } else if (flattening === "fibre-slim" && input.surfaceCudaAuthorized && input.surfaceCudaSha256) {
      surface.surface_cuda = input.surfaceCudaSha256;
    }
    if (input.ctRevisionId) surface.offsets_um = [0.0];
  } else {
    surface.flattening = "lscm";
  }

  if (levels.length > 1) {
    if (!chain) throw new Error("Multi-level mesh extraction without flattening requires sheet-lock (extract-sheet).");
    if (!input.ctRevisionId) throw new Error("Multi-level C++ sheets extraction requires a CT volume revision.");
    surface.levels = levels;
    const recipe: Record<string, unknown> = {
      schema: "sprezzatura-native-v1",
      frame: geometry.frame,
      calibration: "mesh-extractor",
      sheet_step: geometry.sheet_step,
      grid: {
        shape_zyx: geometry.shape_zyx,
        origin_xyz: geometry.origin_xyz,
        spacing_xyz: geometry.spacing_xyz,
      },
      field: "field.npy",
      ct: "ct.npy",
      surface,
    };
    return { operation: "sheets", inputs, recipe };
  }

  surface.level = levels[0];
  const recipe: Record<string, unknown> = {
    schema: "sprezzatura-native-v1",
    frame: geometry.frame,
    calibration: "mesh-extractor",
    sheet_step: geometry.sheet_step,
    grid: {
      shape_zyx: geometry.shape_zyx,
      origin_xyz: geometry.origin_xyz,
      spacing_xyz: geometry.spacing_xyz,
    },
    field: "field.npy",
    ...(input.ctRevisionId ? { ct: "ct.npy" } : {}),
    surface,
  };
  return {
    operation: "run",
    inputs,
    recipe,
    ...(chain ? {} : { until: "mesh" }),
  };
}
