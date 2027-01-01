import type { QueryClient } from "@tanstack/react-query";
import { api, type DownloadStage } from "../api/client";
import type { Run } from "../api/types";
import type { MeshModel } from "../mesh/geometry";
import { formatBytes } from "../ui";

export const VIEWER_QUERY_STALE_TIME_MS = 60_000;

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

export interface CursorPage<T> {
  items: T[];
  next_cursor: string | null;
}

export function normalizeLinkedMeshPath(linkedMesh: string | null): string | null {
  return linkedMesh?.endsWith("-flat.obj") ? linkedMesh.slice(0, -9) + ".obj" : linkedMesh;
}

export function mergeAvailableRuns(projectId: string, runs?: Run[], linkedRun?: Run): Run[] {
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

export function resolveActiveRunId(pickedRun: string, linkedRunId: string | null, availableRuns: Run[]): string {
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
      ? models?.find((item) => item.path === linkedPath)
      : models?.[0];
}

export function collectModeReasons(model: MeshModel): string[] {
  return [
    ...new Set(
      Object.values(model.modes)
        .map((item) => item.reason)
        .filter((reason): reason is string => Boolean(reason)),
    ),
  ];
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

export async function fetchAllCursorPages<T>(
  fetchPage: (cursor: string | null) => Promise<CursorPage<T>>,
  repeatedMessage: string,
  initialCursor: string | null = null,
): Promise<T[]> {
  const result: T[] = [];
  const cursors = new Set<string>();
  let cursor: string | null = initialCursor;
  if (cursor) cursors.add(cursor);
  do {
    const page = await fetchPage(cursor);
    result.push(...page.items);
    cursor = page.next_cursor;
    if (cursor && cursors.has(cursor)) throw new Error(repeatedMessage);
    if (cursor) cursors.add(cursor);
  } while (cursor);
  return result;
}

async function fetchRunsPage(projectId: string, cursor: string | null, signal?: AbortSignal): Promise<CursorPage<Run>> {
  const page = await api<{ runs: Run[]; next_cursor: string | null }>("list_runs_v1_projects__project_id__runs_get", {
    path: { project_id: projectId },
    query: { limit: 100, cursor },
    signal,
  });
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
      const firstPage = queryClient.getQueryData<CursorPage<Run>>(["mesh-viewer-runs-page-1", projectId]);
      if (!firstPage) {
        return fetchAllCursorPages<Run>(
          (cursor) => fetchRunsPage(projectId, cursor, signal),
          "Run pagination repeated a cursor.",
        );
      }
      if (!firstPage.next_cursor) return firstPage.items;
      const rest = await fetchAllCursorPages<Run>(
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
      api<Run>("get_run_v1_projects__project_id__runs__run_id__get", {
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
