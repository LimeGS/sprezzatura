import type { QueryClient } from "@tanstack/react-query";
import { api, type DownloadStage } from "../api/client";
import { fetchAllCursorPages, type CursorPage } from "../api/pagination";
import type { ViewerRun } from "../api/types";
import type { MeshModel, ViewMode } from "../mesh/geometry";
import { formatBytes } from "../ui";

export { fetchAllCursorPages, type CursorPage };

export const VIEWER_QUERY_STALE_TIME_MS = 60_000;

const VIEW_MODES: readonly ViewMode[] = ["3d", "flat", "3d-ct", "flat-ct"];

export function viewerRunSource(run: ViewerRun): "native" | "legacy" {
  return run.source ?? "legacy";
}

export function viewerRunStatus(run: ViewerRun): string {
  return run.status ?? run.state ?? "UNKNOWN";
}

export function formatViewerRunOption(run: ViewerRun): string {
  const sourceLabel = viewerRunSource(run) === "native" ? "Native C++" : "Legacy";
  return `${run.name} (${sourceLabel})`;
}

export function formatViewerMeshOption(model: MeshModel): string {
  if (model.modes["flat-ct"].available) return `${model.name} (flattened + CT)`;
  if (model.modes["3d-ct"].available) return `${model.name} (3D + CT)`;
  if (model.modes.flat.available) return `${model.name} (flattened)`;
  return model.name;
}

export function fallbackModeReason(mode: ViewMode): string {
  switch (mode) {
    case "3d":
      return "3D mesh geometry is unavailable for this model.";
    case "flat":
      return "Flattened UV coordinates are unavailable for this mesh.";
    case "3d-ct":
      return "CT texture is unavailable for this mesh.";
    case "flat-ct":
      return "Flattened CT texture is unavailable for this mesh.";
  }
}

export function modeReason(model: MeshModel, mode: ViewMode): string | null {
  const entry = model.modes[mode];
  if (entry.available) return null;
  const trimmed = entry.reason?.trim();
  return trimmed ? trimmed : fallbackModeReason(mode);
}

export function progressPercent(loaded: number, total: number | null): number | null {
  if (total === null || !Number.isFinite(total) || total <= 0) return null;
  return Math.max(0, Math.min(100, Math.round((loaded / total) * 100)));
}

export function formatTransferReadout(loaded: number, total: number | null): string {
  if (total !== null && Number.isFinite(total) && total > 0) {
    return `${formatBytes(loaded)} / ${formatBytes(total)}`;
  }
  return loaded > 0 ? formatBytes(loaded) : "";
}

export function formatDownloadBusyLabel(stage: DownloadStage): string {
  if (stage.phase === "verifying") return "Verifying checksum…";
  const readout = formatTransferReadout(stage.loaded, stage.total);
  return readout ? `Downloading (${readout})…` : "Downloading…";
}

export function normalizeLinkedMeshPath(linkedMesh: string | null): string | null {
  return linkedMesh?.endsWith("-flat.obj") ? linkedMesh.slice(0, -9) + ".obj" : linkedMesh;
}

export function mergeAvailableRuns(projectId: string, runs?: ViewerRun[], linkedRun?: ViewerRun): ViewerRun[] {
  return linkedRun?.project_id === projectId && !runs?.some((run) => run.id === linkedRun.id)
    ? [linkedRun, ...(runs ?? [])]
    : (runs ?? []);
}

export function mergeAvailableModels(models?: MeshModel[], linkedModels?: MeshModel[]): MeshModel[] {
  if (!linkedModels?.length) return models ?? [];
  const base = models ?? [];
  const missing = linkedModels.filter((item) => !base.some((existing) => existing.id === item.id));
  return missing.length ? [...missing, ...base] : base;
}

export function resolveActiveRunId(pickedRun: string, linkedRunId: string | null, availableRuns: ViewerRun[]): string {
  return (
    pickedRun ||
    (linkedRunId
      ? availableRuns.some((run) => run.id === linkedRunId)
        ? linkedRunId
        : ""
      : (availableRuns[0]?.id ?? ""))
  );
}

export function resolveActiveModel(
  models: MeshModel[] | undefined,
  pickedModel: string,
  pickedRun: string,
  linkedPath: string | null,
): MeshModel | undefined {
  return pickedModel
    ? models?.find((item) => item.id === pickedModel)
    : linkedPath && !pickedRun
      ? models?.find(
          (item) => item.path === linkedPath || item.name === linkedPath || item.path.endsWith("/" + linkedPath),
        )
      : models?.[0];
}

export function collectModeReasons(model: MeshModel): string[] {
  const explicit = VIEW_MODES.map((mode) => model.modes[mode].reason?.trim()).filter((reason): reason is string =>
    Boolean(reason),
  );
  if (explicit.length > 0) {
    const reasons = VIEW_MODES.map((mode) => {
      const entry = model.modes[mode];
      if (entry.available) return null;
      return entry.reason?.trim() || (model.modes["3d"].available ? fallbackModeReason(mode) : null);
    }).filter((reason): reason is string => Boolean(reason));
    return [...new Set(reasons)];
  }
  return [...new Set(VIEW_MODES.map((mode) => modeReason(model, mode)).filter((r): r is string => Boolean(r)))];
}

export function validatePngTextureHeader(bytes: ArrayBuffer, expectedWidth: number, expectedHeight: number): void {
  const header = new DataView(bytes);
  if (
    header.byteLength < 24 ||
    header.getUint32(16) !== expectedWidth ||
    header.getUint32(20) !== expectedHeight ||
    Math.max(header.getUint32(16), header.getUint32(20)) > 4096
  ) {
    throw new Error("CT texture dimensions differ from its publication.");
  }
}

async function fetchRunsPage(
  projectId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<CursorPage<ViewerRun>> {
  const page = await api<{ runs: ViewerRun[]; next_cursor: string | null }>(
    "list_mesh_runs_v1_projects__project_id__mesh_runs_get",
    {
      path: { project_id: projectId },
      query: { limit: 100, cursor },
      signal,
    },
  );
  return { items: page.runs, next_cursor: page.next_cursor };
}

async function fetchModelsPage(
  projectId: string,
  runId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<CursorPage<MeshModel>> {
  const page = await api<{ models: MeshModel[]; next_cursor: string | null }>(
    "list_mesh_models_v1_projects__project_id__runs__run_id__mesh_models_get",
    { path: { project_id: projectId, run_id: runId }, query: { cursor, limit: 100 }, signal },
  );
  return { items: page.models, next_cursor: page.next_cursor };
}

export function viewerRunsFirstPageQueryOptions(projectId: string) {
  return {
    queryKey: ["mesh-viewer-runs-page-1", projectId] as const,
    queryFn: ({ signal }: { signal?: AbortSignal }) => fetchRunsPage(projectId, null, signal),
    staleTime: VIEWER_QUERY_STALE_TIME_MS,
  };
}

export function viewerRunsQueryOptions(queryClient: QueryClient, projectId: string, enabled: boolean) {
  return {
    queryKey: ["mesh-viewer-runs", projectId] as const,
    queryFn: async ({ signal }: { signal?: AbortSignal }) => {
      const firstPage = queryClient.getQueryData<CursorPage<ViewerRun>>(["mesh-viewer-runs-page-1", projectId]);
      if (!firstPage) {
        return fetchAllCursorPages<ViewerRun>(
          (cursor) => fetchRunsPage(projectId, cursor, signal),
          "Run pagination repeated a cursor.",
        );
      }
      if (!firstPage.next_cursor) return firstPage.items;
      const rest = await fetchAllCursorPages<ViewerRun>(
        (cursor) => fetchRunsPage(projectId, cursor, signal),
        "Run pagination repeated a cursor.",
        firstPage.next_cursor,
      );
      return [...firstPage.items, ...rest];
    },
    enabled,
    staleTime: VIEWER_QUERY_STALE_TIME_MS,
  };
}

export function viewerLinkedRunQueryOptions(projectId: string, linkedRunId: string | null, enabled: boolean) {
  return {
    queryKey: ["mesh-viewer-linked-run", projectId, linkedRunId] as const,
    queryFn: ({ signal }: { signal?: AbortSignal }) =>
      api<ViewerRun>("get_mesh_run_v1_projects__project_id__mesh_runs__run_id__get", {
        path: { project_id: projectId, run_id: linkedRunId! },
        signal,
      }),
    enabled,
    staleTime: VIEWER_QUERY_STALE_TIME_MS,
  };
}

export function viewerModelsFirstPageQueryOptions(projectId: string, runId: string) {
  return {
    queryKey: ["mesh-viewer-models-page-1", projectId, runId] as const,
    queryFn: ({ signal }: { signal?: AbortSignal }) => fetchModelsPage(projectId, runId, null, signal),
    enabled: Boolean(runId),
    staleTime: VIEWER_QUERY_STALE_TIME_MS,
  };
}

export function viewerModelsQueryOptions(queryClient: QueryClient, projectId: string, runId: string, enabled: boolean) {
  return {
    queryKey: ["mesh-viewer-models", projectId, runId] as const,
    queryFn: async ({ signal }: { signal?: AbortSignal }) => {
      const firstPage = queryClient.getQueryData<CursorPage<MeshModel>>([
        "mesh-viewer-models-page-1",
        projectId,
        runId,
      ]);
      if (!firstPage) {
        return fetchAllCursorPages<MeshModel>(
          (cursor) => fetchModelsPage(projectId, runId, cursor, signal),
          "Model pagination repeated a cursor.",
        );
      }
      if (!firstPage.next_cursor) return firstPage.items;
      const rest = await fetchAllCursorPages<MeshModel>(
        (cursor) => fetchModelsPage(projectId, runId, cursor, signal),
        "Model pagination repeated a cursor.",
        firstPage.next_cursor,
      );
      return [...firstPage.items, ...rest];
    },
    enabled,
    staleTime: VIEWER_QUERY_STALE_TIME_MS,
  };
}

export function viewerLinkedModelQueryOptions(
  projectId: string,
  linkedRunId: string | null,
  linkedPath: string | null,
  enabled: boolean,
) {
  return {
    queryKey: ["mesh-viewer-linked-model", projectId, linkedRunId, linkedPath] as const,
    queryFn: async ({ signal }: { signal?: AbortSignal }) => {
      const page = await api<{ models: MeshModel[]; next_cursor: string | null }>(
        "list_mesh_models_v1_projects__project_id__runs__run_id__mesh_models_get",
        {
          path: { project_id: projectId, run_id: linkedRunId! },
          query: { mesh: linkedPath!, limit: 10 },
          signal,
        },
      );
      return page.models;
    },
    enabled,
    staleTime: VIEWER_QUERY_STALE_TIME_MS,
  };
}

export async function refreshViewerQueries(
  queryClient: QueryClient,
  projectId: string,
  runId: string,
  linkedRunId: string | null,
  linkedPath: string | null,
): Promise<void> {
  await Promise.all([
    queryClient.invalidateQueries({ queryKey: ["mesh-viewer-runs-page-1", projectId] }),
    ...(linkedRunId
      ? [queryClient.invalidateQueries({ queryKey: ["mesh-viewer-linked-run", projectId, linkedRunId] })]
      : []),
    ...(runId ? [queryClient.invalidateQueries({ queryKey: ["mesh-viewer-models-page-1", projectId, runId] })] : []),
    ...(linkedRunId && linkedPath
      ? [queryClient.invalidateQueries({ queryKey: ["mesh-viewer-linked-model", projectId, linkedRunId, linkedPath] })]
      : []),
  ]);
  await Promise.all([
    queryClient.invalidateQueries({ queryKey: ["mesh-viewer-runs", projectId] }),
    ...(runId ? [queryClient.invalidateQueries({ queryKey: ["mesh-viewer-models", projectId, runId] })] : []),
  ]);
}
