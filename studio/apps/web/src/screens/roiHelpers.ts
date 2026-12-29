import type { RoiBounds } from "../api/types";

export type RoiKey = "z0" | "z1" | "y0" | "y1" | "x0" | "x1";

export interface Box {
  z0: number;
  z1: number;
  y0: number;
  y1: number;
  x0: number;
  x1: number;
}

export const ROI_FIELDS: Array<[RoiKey, string]> = [
  ["z0", "Z start"],
  ["z1", "Z end"],
  ["y0", "Y start"],
  ["y1", "Y end"],
  ["x0", "X start"],
  ["x1", "X end"],
];

export const ROI_KEYS: RoiKey[] = ["z0", "z1", "y0", "y1", "x0", "x1"];
export const MIN_VOXELS = 2;
export const DEFAULT_SIDE = 48;

export function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value));
}

export function emptyRoi(): Record<RoiKey, string> {
  return { z0: "", z1: "", y0: "", y1: "", x0: "", x1: "" };
}

export function boundedRoi(roi: Record<string, string>, limits: RoiBounds): Record<RoiKey, string> {
  const next = emptyRoi();
  for (const [axis, i] of [
    ["z", 0],
    ["y", 2],
    ["x", 4],
  ] as const) {
    const span = Math.min(MIN_VOXELS, limits[i + 1] - limits[i]);
    const from = roi[`${axis}0`]?.trim();
    const to = roi[`${axis}1`]?.trim();
    const low = clamp(
      from && Number.isFinite(Number(from)) ? Math.round(Number(from)) : limits[i],
      limits[i],
      limits[i + 1] - span,
    );
    const high = clamp(
      to && Number.isFinite(Number(to)) ? Math.round(Number(to)) : limits[i + 1],
      low + span,
      limits[i + 1],
    );
    next[`${axis}0`] = String(low);
    next[`${axis}1`] = String(high);
  }
  return next;
}

export function axisRange(size: number, length: number): [number, number] {
  const span = Math.min(length, size);
  const start = Math.max(0, Math.floor((size - span) / 2));
  return [start, start + span];
}

export function centredRoi(shape: [number, number, number], length = DEFAULT_SIDE): Record<RoiKey, string> {
  const [z0, z1] = axisRange(shape[0], length);
  const [y0, y1] = axisRange(shape[1], length);
  const [x0, x1] = axisRange(shape[2], length);
  return { z0: String(z0), z1: String(z1), y0: String(y0), y1: String(y1), x0: String(x0), x1: String(x1) };
}

export function bandRoi(shape: [number, number, number]): Record<RoiKey, string> {
  return { ...centredRoi(shape), y0: "0", y1: String(shape[1]), x0: "0", x1: String(shape[2]) };
}

export function wholeRoi(shape: [number, number, number]): Record<RoiKey, string> {
  return { z0: "0", z1: String(shape[0]), y0: "0", y1: String(shape[1]), x0: "0", x1: String(shape[2]) };
}

export function thirdRoi(shape: [number, number, number], part: 0 | 1 | 2): Record<RoiKey, string> {
  const z0 = Math.floor((shape[0] * part) / 3);
  const z1 = Math.max(z0 + 1, Math.floor((shape[0] * (part + 1)) / 3));
  return { ...wholeRoi(shape), z0: String(z0), z1: String(z1) };
}

export function numberBox(roi: Record<string, string>): Box | null {
  const values = ROI_KEYS.map((key) => (roi[key] ?? "").trim());
  if (values.some((value) => value === "" || !Number.isInteger(Number(value)))) return null;
  const [z0, z1, y0, y1, x0, x1] = values.map(Number);
  return { z0, z1, y0, y1, x0, x1 };
}

export function inside(box: Box, shape: [number, number, number]): boolean {
  return (
    box.z0 >= 0 &&
    box.y0 >= 0 &&
    box.x0 >= 0 &&
    box.z1 <= shape[0] &&
    box.y1 <= shape[1] &&
    box.x1 <= shape[2] &&
    box.z0 < box.z1 &&
    box.y0 < box.y1 &&
    box.x0 < box.x1
  );
}

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function popcount(value: number): number {
  let count = 0;
  for (let bits = value; bits; bits >>= 1) count += bits & 1;
  return count;
}
