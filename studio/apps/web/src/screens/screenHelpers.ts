import type { Resource } from "../api/types";

export type Plane = "xy" | "xz" | "yz";

export interface WindowValues {
  row0: number;
  row1: number;
  col0: number;
  col1: number;
}

export const MAX_DISPLAY = 512;

export const AXES: Record<Plane, { index: number; row: number; col: number; title: string }> = {
  xy: { index: 0, row: 1, col: 2, title: "Y across · X down at Z" },
  xz: { index: 1, row: 0, col: 2, title: "Z across · X down at Y" },
  yz: { index: 2, row: 0, col: 1, title: "Z across · Y down at X" },
};

export function initialWindow(shape: number[], plane: Plane): WindowValues {
  const axes = AXES[plane];
  return {
    row0: 0,
    row1: Math.min(shape[axes.row], MAX_DISPLAY),
    col0: 0,
    col1: Math.min(shape[axes.col], MAX_DISPLAY),
  };
}

export function arrayShapeName(shape: number[]): string {
  return shape.length === 3 ? "ZYX" : "YX";
}

export function clampInt(value: number, low: number, high: number): number {
  if (Number.isNaN(value)) return low;
  return Math.min(high, Math.max(low, Math.trunc(value)));
}

export function parseObject(text: string, label: string): Record<string, unknown> {
  const trimmed = text.trim();
  if (!trimmed) return {};
  const value = JSON.parse(trimmed) as unknown;
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error(`${label} must be a JSON object`);
  }
  return value as Record<string, unknown>;
}

export const COMPONENT_KINDS = ["fibres_afv", "lasagna", "field_array", "mesh", "tifxyz_tiff", "render", "ct", "other"];

export const COMPONENT_ALIASES: Record<string, string> = {
  afv_descriptor: "fibres_afv",
  field_blocks_checkpoint: "field_array",
  image_tiff: "render",
  image_volume: "ct",
};

export function componentKind(resource: Pick<Resource, "kind" | "component_kind">): string {
  return (
    resource.component_kind ??
    COMPONENT_ALIASES[resource.kind] ??
    (COMPONENT_KINDS.includes(resource.kind) ? resource.kind : "other")
  );
}

export function defaultRunName(title: string, now: Date = new Date()): string {
  return `${title} · ${now.toISOString().slice(11, 19)}`;
}

export function displayState(value: string): string {
  return value
    .toLowerCase()
    .replaceAll("_", " ")
    .replace(/^./, (c) => c.toUpperCase());
}
