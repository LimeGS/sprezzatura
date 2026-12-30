import type { Plan } from "../api/types";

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
