import type { Experiment, ImportJob, Resource, Run } from "../api/types";

export type Plane = "xy" | "xz" | "yz";

export interface WindowValues {
  row0: number;
  row1: number;
  col0: number;
  col1: number;
}

export const MAX_DISPLAY = 512;

export type AxisName = "Z" | "Y" | "X";

export interface PlaneAxes {
  index: number;
  row: number;
  col: number;
  indexAxis: AxisName;
  rowAxis: AxisName;
  colAxis: AxisName;
  title: string;
}

export const AXES: Record<Plane, PlaneAxes> = {
  xy: { index: 0, row: 1, col: 2, indexAxis: "Z", rowAxis: "Y", colAxis: "X", title: "X across · Y down at Z" },
  xz: { index: 1, row: 0, col: 2, indexAxis: "Y", rowAxis: "Z", colAxis: "X", title: "X across · Z down at Y" },
  yz: { index: 2, row: 0, col: 1, indexAxis: "X", rowAxis: "Z", colAxis: "Y", title: "Y across · Z down at X" },
};

export type WindowKey = keyof WindowValues;

export function windowFieldLabel(plane: Plane, key: WindowKey): string {
  const axes = AXES[plane];
  switch (key) {
    case "row0":
      return `${axes.rowAxis} start`;
    case "row1":
      return `${axes.rowAxis} end`;
    case "col0":
      return `${axes.colAxis} start`;
    case "col1":
      return `${axes.colAxis} end`;
  }
}

export function latestRevisionIdForResource(
  resource: Pick<Resource, "latest_revision_id"> | undefined,
  revisions?: ReadonlyArray<{ id: string; revision_no: number }>,
): string | null {
  if (resource?.latest_revision_id) return resource.latest_revision_id;
  if (!revisions?.length) return null;
  let newest = revisions[0];
  for (let i = 1; i < revisions.length; i += 1) {
    if (revisions[i].revision_no > newest.revision_no) {
      newest = revisions[i];
    }
  }
  return newest.id;
}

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

export const TERMINAL_RUN_STATES = ["COMPLETED", "FAILED", "CANCELLED", "EXITED_NO_RECEIPT"] as const;

export function isTerminalRunState(state: string | null | undefined): boolean {
  return Boolean(state && (TERMINAL_RUN_STATES as readonly string[]).includes(state));
}

export function runsRefetchInterval(runs?: ReadonlyArray<Pick<Run, "state">> | null): number | false {
  return runs?.some((run) => !isTerminalRunState(run.state)) ? 4_000 : false;
}

export const TERMINAL_IMPORT_STATES = ["COMPLETED", "FAILED"] as const;

export function isTerminalImportState(state: string | null | undefined): boolean {
  return Boolean(state && (TERMINAL_IMPORT_STATES as readonly string[]).includes(state));
}

export function hasActiveImports(imports?: ReadonlyArray<Pick<ImportJob, "state">> | null): boolean {
  return Boolean(imports?.some((job) => !isTerminalImportState(job.state)));
}

export function importsRefetchInterval(imports?: ReadonlyArray<Pick<ImportJob, "state">> | null): number | false {
  return hasActiveImports(imports) ? 2_000 : false;
}

export function resourcesRefetchInterval(importsActive: boolean): number | false {
  return importsActive ? 8_000 : false;
}

export function didActiveImportFinish(
  prevActiveIds: ReadonlySet<string>,
  imports?: ReadonlyArray<Pick<ImportJob, "id" | "state">> | null,
): { finished: boolean; nextActiveIds: Set<string> } {
  const nextActiveIds = new Set<string>();
  for (const job of imports ?? []) {
    if (!isTerminalImportState(job.state)) {
      nextActiveIds.add(job.id);
    }
  }
  let finished = false;
  for (const id of prevActiveIds) {
    if (!nextActiveIds.has(id)) {
      finished = true;
      break;
    }
  }
  return { finished, nextActiveIds };
}

export function isExperimentActive(experiment: Pick<Experiment, "state" | "trials"> | null | undefined): boolean {
  if (!experiment) return false;
  const trials = experiment.trials ?? [];
  if (trials.some((trial) => Boolean(trial.run_state && !isTerminalRunState(trial.run_state)))) {
    return true;
  }
  if (experiment.state !== "RUNNING") return false;
  const launchedTrials = trials.filter(
    (trial) => trial.run_id != null || trial.run_state != null || trial.state === "QUEUED",
  );
  if (launchedTrials.length === 0) return true;
  return launchedTrials.some((trial) => !isTerminalRunState(trial.run_state));
}

export function experimentsRefetchInterval(
  experiments?: ReadonlyArray<Pick<Experiment, "state" | "trials">> | null,
): number | false {
  return experiments?.some((experiment) => isExperimentActive(experiment)) ? 6_000 : false;
}

export function experimentDetailRefetchInterval(
  experiment: Pick<Experiment, "state" | "trials"> | null | undefined,
): number | false {
  return isExperimentActive(experiment) ? 5_000 : false;
}
