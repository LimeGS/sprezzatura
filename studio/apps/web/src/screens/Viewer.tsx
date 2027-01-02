import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2, Play } from "lucide-react";
import { apiUrl, downloadBoundFile, sessionHeaders, studioFetch, type DownloadStage } from "../api/client";
import { MeshCanvas } from "../mesh/MeshCanvas";
import type { MeshGeometry, MeshModel, ViewMode } from "../mesh/geometry";
import { admitTexture, readBounded } from "../mesh/geometry";
import type { MeshLoadProgress, MeshWorkerMessage } from "../mesh/mesh.worker";
import { Link, useSearchParam } from "../router";
import { Badge, Button, Empty, ErrorNotice, Field, Loading, PageHeader, Panel, Select, useProject } from "../ui";
import {
  collectModeReasons,
  formatDownloadBusyLabel,
  formatTransferReadout,
  formatViewerMeshOption,
  formatViewerRunOption,
  mergeAvailableModels,
  mergeAvailableRuns,
  modeReason,
  normalizeLinkedMeshPath,
  progressPercent,
  refreshViewerQueries,
  resolveActiveModel,
  resolveActiveRunId,
  validatePngTextureHeader,
  viewerLinkedModelQueryOptions,
  viewerLinkedRunQueryOptions,
  viewerModelsFirstPageQueryOptions,
  viewerModelsQueryOptions,
  viewerRunSource,
  viewerRunStatus,
  viewerRunsFirstPageQueryOptions,
  viewerRunsQueryOptions,
} from "./viewerHelpers";

const names: Record<ViewMode, string> = {
  "3d": "3D",
  flat: "Flattened",
  "3d-ct": "3D + CT",
  "flat-ct": "Flattened + CT",
};
const componentOperation =
  "mesh_model_component_v1_projects__project_id__runs__run_id__mesh_models__model_id__components__part__get";

export function ViewerScreen() {
  const { project } = useProject();
  return <MeshViewer key={project.id} projectId={project.id} />;
}

function MeshViewer({ projectId }: { projectId: string }) {
  const queryClient = useQueryClient();
  const linkedRunId = useSearchParam("run"),
    linkedMesh = useSearchParam("mesh");
  const legacyView = useSearchParam("view");
  const [pickedRun, setPickedRun] = useState(""),
    [pickedModel, setPickedModel] = useState("");
  useEffect(() => {
    setPickedRun("");
    setPickedModel("");
  }, [linkedRunId, linkedMesh]);
  const runsFirstPage = useQuery(viewerRunsFirstPageQueryOptions(projectId));
  const runs = useQuery(viewerRunsQueryOptions(queryClient, projectId, Boolean(runsFirstPage.data)));
  const effectiveRuns = runs.data ?? runsFirstPage.data?.items;
  const linkedRun = useQuery(
    viewerLinkedRunQueryOptions(
      projectId,
      linkedRunId,
      Boolean(linkedRunId && !effectiveRuns?.some((run) => run.id === linkedRunId)),
    ),
  );
  const availableRuns = mergeAvailableRuns(projectId, effectiveRuns, linkedRun.data);
  const runId = resolveActiveRunId(pickedRun, linkedRunId, availableRuns);
  const activeRun = availableRuns.find((run) => run.id === runId);
  const activeSource = activeRun ? viewerRunSource(activeRun) : null;
  const activeStatus = activeRun ? viewerRunStatus(activeRun) : null;
  const modelsFirstPage = useQuery(viewerModelsFirstPageQueryOptions(projectId, runId));
  const models = useQuery(
    viewerModelsQueryOptions(queryClient, projectId, runId, Boolean(runId && modelsFirstPage.data)),
  );
  const linkedPath = normalizeLinkedMeshPath(linkedMesh);
  const effectiveModels = models.data ?? modelsFirstPage.data?.items;
  const hasCachedLinkedModel = Boolean(
    runId === linkedRunId && effectiveModels?.some((item) => item.path === linkedPath),
  );
  const linkedModel = useQuery(
    viewerLinkedModelQueryOptions(
      projectId,
      linkedRunId,
      linkedPath,
      Boolean(linkedRunId && linkedPath && !pickedRun && !pickedModel && !hasCachedLinkedModel),
    ),
  );
  const canUseLinkedModel = Boolean(runId && runId === linkedRunId && linkedPath && !pickedRun && !pickedModel);
  const availableModels = mergeAvailableModels(effectiveModels, canUseLinkedModel ? linkedModel.data : undefined);
  const model = resolveActiveModel(availableModels, pickedModel, pickedRun, linkedPath);
  const runsError = runs.error || runsFirstPage.error || linkedRun.error;
  const waitingForLinkedRun = Boolean(linkedRunId && linkedRun.isPending && !linkedRun.error && !availableRuns.length);
  const runsLoading =
    !availableRuns.length &&
    !runsError &&
    (waitingForLinkedRun || (effectiveRuns === undefined && (runsFirstPage.isPending || runs.isPending)));
  const modelsError = models.error || modelsFirstPage.error || (canUseLinkedModel ? linkedModel.error : null);
  const modelsReady = Boolean(runId && (models.data !== undefined || modelsFirstPage.data !== undefined));
  const linkedModelResolved = Boolean(canUseLinkedModel && linkedModel.isSuccess);
  const modelsLoading = Boolean(
    runId &&
    !model &&
    !modelsError &&
    ((canUseLinkedModel && linkedModel.isPending) || (!modelsReady && (modelsFirstPage.isPending || models.isPending))),
  );
  return (
    <div className="space-y-6 pt-3">
      <PageHeader
        title="Mesh viewer"
        description="Inspect saved 3D and flattened meshes, with existing CT textures. Viewing never starts processing."
      />
      {runsLoading ? <Loading label="Loading runs" /> : null}
      {runsError ? (
        <ErrorNotice
          error={runsError}
          onRetry={() => {
            if (runs.error) void runs.refetch();
            if (runsFirstPage.error) void runsFirstPage.refetch();
            if (linkedRun.error) void linkedRun.refetch();
          }}
        />
      ) : null}
      {!runsLoading && !availableRuns.length ? (
        <Empty
          title="No runs available"
          action={
            <Button asChild variant="primary" size="sm">
              <Link to="/engine">
                <Play className="size-4" aria-hidden="true" />
                Start a run
              </Link>
            </Button>
          }
        >
          Existing authorized mesh outputs appear here.
        </Empty>
      ) : null}
      {availableRuns.length ? (
        <Panel title="Saved mesh models">
          <div className="grid gap-5 lg:grid-cols-[270px_minmax(0,1fr)]">
            <aside className="flex flex-col gap-4 rounded-lg border border-border/80 bg-background/60 p-4">
              <div className="space-y-2">
                <Field label="Run">
                  <Select
                    aria-label="Run"
                    value={runId}
                    onChange={(event) => {
                      setPickedRun(event.target.value);
                      setPickedModel("");
                    }}
                  >
                    {availableRuns.map((run) => (
                      <option key={run.id} value={run.id}>
                        {formatViewerRunOption(run)}
                      </option>
                    ))}
                  </Select>
                </Field>
                {activeRun && activeSource && activeStatus ? (
                  <div>
                    <Badge tone="neutral">
                      {activeSource === "native" ? "Native C++" : "Legacy"} · {activeStatus}
                    </Badge>
                  </div>
                ) : null}
              </div>
              <Field label="Mesh">
                <Select
                  aria-label="Mesh"
                  value={model?.id ?? ""}
                  disabled={!availableModels.length}
                  onChange={(event) => setPickedModel(event.target.value)}
                >
                  {!availableModels.length ? (
                    <option value="">no meshes</option>
                  ) : (
                    availableModels.map((item) => (
                      <option key={item.id} value={item.id}>
                        {formatViewerMeshOption(item)}
                      </option>
                    ))
                  )}
                </Select>
              </Field>
              <Button
                variant="subtle"
                className="w-full"
                onClick={() => {
                  void refreshViewerQueries(queryClient, projectId, runId, linkedRunId, linkedPath);
                }}
              >
                Refresh models
              </Button>
              {runId && activeSource ? (
                <>
                  <hr className="border-border/80" />
                  <div className="flex flex-col gap-2 text-xs">
                    {activeSource === "native" ? (
                      <>
                        <Link
                          className="text-muted-foreground transition-colors hover:text-foreground"
                          to={`/mesh-flattener?run=${encodeURIComponent(runId)}`}
                        >
                          Open in Mesh flattener
                        </Link>
                        <Link
                          className="text-muted-foreground transition-colors hover:text-foreground"
                          to={`/engine?run=${encodeURIComponent(runId)}`}
                        >
                          Open in C++ engine
                        </Link>
                      </>
                    ) : (
                      <Link
                        className="text-muted-foreground transition-colors hover:text-foreground"
                        to={`/runs/${encodeURIComponent(runId)}`}
                      >
                        Open run details
                      </Link>
                    )}
                  </div>
                </>
              ) : null}
              {legacyView === "sheets" ? (
                <p className="text-xs text-muted-foreground">
                  Rendered images remain in Run outputs. Mesh viewer displays saved geometry, not screenshots.
                </p>
              ) : null}
            </aside>
            <div className="min-w-0">
              {modelsLoading ? <Loading label="Loading mesh models" /> : null}
              {modelsError ? (
                <ErrorNotice
                  error={modelsError}
                  onRetry={() => {
                    if (models.error) void models.refetch();
                    if (modelsFirstPage.error) void modelsFirstPage.refetch();
                    if (canUseLinkedModel && linkedModel.error) void linkedModel.refetch();
                  }}
                />
              ) : null}
              {runId && linkedPath && !pickedRun && !pickedModel && (linkedModelResolved || modelsReady) && !model ? (
                <Empty title="Linked mesh unavailable">
                  The requested mesh is not published in this run. Select another mesh explicitly.
                </Empty>
              ) : null}
              {runId && modelsReady && !availableModels.length && !modelsError ? (
                <Empty title="No published meshes">This run has no committed mesh models available.</Empty>
              ) : null}
              {runId && model ? (
                <ModelView
                  key={`${projectId}:${runId}:${model.id}:${model.binding}`}
                  projectId={projectId}
                  runId={runId}
                  model={model}
                  initiallyFlat={Boolean(linkedMesh?.endsWith("-flat.obj"))}
                />
              ) : null}
            </div>
          </div>
        </Panel>
      ) : null}
    </div>
  );
}

export function ModelView({
  nativeUrl,
  projectId,
  runId,
  model,
  initiallyFlat,
}: {
  projectId: string;
  runId: string;
  model: MeshModel;
  initiallyFlat: boolean;
  nativeUrl?: string;
}) {
  const [mode, setMode] = useState<ViewMode>(initiallyFlat && model.modes.flat.available ? "flat" : "3d");
  const [geometry, setGeometry] = useState<MeshGeometry | null>(null),
    [error, setError] = useState<unknown>(null);
  const [errorSource, setErrorSource] = useState<"texture" | "download" | null>(null);
  const [loadError, setLoadError] = useState<unknown>(null);
  const [graphicsError, setGraphicsError] = useState<unknown>(null);
  const [contextLost, setContextLost] = useState(false);
  const [geometryAttempt, setGeometryAttempt] = useState(0);
  const [textureAttempt, setTextureAttempt] = useState(0);
  const [canvasGeneration, setCanvasGeneration] = useState(0);
  const [meshProgress, setMeshProgress] = useState<MeshLoadProgress | null>(null);
  const [bitmap, setBitmap] = useState<ImageBitmap>(),
    [loadingTexture, setLoadingTexture] = useState(false);
  const [textureProgress, setTextureProgress] = useState<{
    phase: "downloading" | "decoding";
    loaded: number;
    total: number | null;
  } | null>(null);
  const [downloadStage, setDownloadStage] = useState<DownloadStage | null>(null);
  const downloadingRef = useRef(false);
  const stallTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const path = { project_id: projectId, run_id: runId, model_id: model.id };
  const geometryUrl = nativeUrl ?? apiUrl(componentOperation, { path: { ...path, part: "geometry" } });
  const textureUrl = apiUrl(componentOperation, { path: { ...path, part: "texture" } });

  const clearStallTimer = useCallback(() => {
    if (stallTimerRef.current !== null) {
      clearTimeout(stallTimerRef.current);
      stallTimerRef.current = null;
    }
  }, []);

  useEffect(() => () => clearStallTimer(), [clearStallTimer]);

  const handleContextStateChange = useCallback(
    (state: "lost" | "restored") => {
      clearStallTimer();
      if (state === "lost") {
        setContextLost(true);
        stallTimerRef.current = setTimeout(() => {
          stallTimerRef.current = null;
          setGraphicsError(
            new Error(
              "Graphics context did not restore automatically. Reload the viewer; original downloads remain available.",
            ),
          );
        }, 6000);
      } else {
        setContextLost(false);
        setGraphicsError(null);
      }
    },
    [clearStallTimer],
  );

  const reloadViewer = useCallback(() => {
    clearStallTimer();
    setContextLost(false);
    setGraphicsError(null);
    setCanvasGeneration((n) => n + 1);
  }, [clearStallTimer]);

  useEffect(() => {
    setGeometry(null);
    setLoadError(null);
    setMeshProgress(null);
    if (!model.modes["3d"].available) return;
    setMeshProgress({ phase: "downloading", loaded: 0, total: model.bytes > 0 ? model.bytes : null });
    const worker = new Worker(new URL("../mesh/mesh.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (event: MessageEvent<MeshWorkerMessage>) => {
      const payload = event.data;
      if (payload.type === "progress") {
        setMeshProgress({ phase: payload.phase, loaded: payload.loaded, total: payload.total });
        return;
      }
      if ("error" in payload && payload.error) {
        setLoadError(new Error(payload.error));
        setMeshProgress(null);
      } else if ("geometry" in payload) {
        setGeometry(payload.geometry);
        setMeshProgress(null);
      }
      worker.terminate();
    };
    worker.onerror = () => {
      setLoadError(new Error("Mesh worker failed. Original download remains available."));
      setMeshProgress(null);
      worker.terminate();
    };
    worker.postMessage({ url: geometryUrl, headers: sessionHeaders(), model });
    return () => {
      worker.onmessage = null;
      worker.terminate();
    };
  }, [geometryUrl, model, geometryAttempt]);

  const ct = mode.endsWith("-ct");
  useEffect(() => {
    setBitmap(undefined);
    setLoadingTexture(false);
    setTextureProgress(null);
    if (!ct || !geometry) return;
    const controller = new AbortController();
    let image: ImageBitmap | undefined;
    setLoadingTexture(true);
    setTextureProgress({ phase: "downloading", loaded: 0, total: null });
    setError(null);
    setErrorSource(null);
    void (async () => {
      if (!model.texture) throw new Error("CT texture unavailable.");
      admitTexture(geometry, model.texture.width, model.texture.height);
      const response = await studioFetch(textureUrl, { signal: controller.signal });
      if (!response.ok || response.headers.get("X-Studio-Mesh-Binding") !== model.binding)
        throw new Error("CT texture changed or is unavailable.");
      const bytes = await readBounded(response, 80 << 20, ({ loaded, total }) => {
        if (!controller.signal.aborted) {
          setTextureProgress({ phase: "downloading", loaded, total });
        }
      });
      if (!controller.signal.aborted) {
        setTextureProgress({ phase: "decoding", loaded: bytes.byteLength, total: bytes.byteLength });
      }
      validatePngTextureHeader(bytes, model.texture.width, model.texture.height);
      image = await createImageBitmap(new Blob([bytes], { type: "image/png" }), {
        imageOrientation: "none",
        premultiplyAlpha: "none",
        colorSpaceConversion: "none",
      });
      if (controller.signal.aborted) {
        image.close();
        return;
      }
      setBitmap(image);
      setLoadingTexture(false);
      setTextureProgress(null);
    })().catch((reason) => {
      if (!controller.signal.aborted) {
        setError(reason);
        setErrorSource("texture");
        setLoadingTexture(false);
        setTextureProgress(null);
      }
    });
    return () => {
      controller.abort();
      image?.close();
    };
  }, [ct, textureUrl, model, geometry, textureAttempt]);

  const download = async () => {
    if (downloadingRef.current) return;
    downloadingRef.current = true;
    setDownloadStage({
      phase: "downloading",
      loaded: 0,
      total: nativeUrl ? null : model.bytes > 0 ? model.bytes : null,
    });
    try {
      setError(null);
      setErrorSource(null);
      await downloadBoundFile(
        nativeUrl ?? apiUrl(componentOperation, { path: { ...path, part: "original" } }),
        model.path.split("/").pop() ?? "mesh.obj",
        model.binding,
        Boolean(nativeUrl),
        nativeUrl ? undefined : model.bytes,
        setDownloadStage,
      );
    } catch (reason) {
      setError(reason);
      setErrorSource("download");
    } finally {
      downloadingRef.current = false;
      setDownloadStage(null);
    }
  };

  const downloading = downloadStage !== null;
  const meshPercent = meshProgress ? progressPercent(meshProgress.loaded, meshProgress.total) : null;
  const meshReadout = meshProgress ? formatTransferReadout(meshProgress.loaded, meshProgress.total) : "";
  const texturePercent = textureProgress ? progressPercent(textureProgress.loaded, textureProgress.total) : null;
  const textureReadout = textureProgress ? formatTransferReadout(textureProgress.loaded, textureProgress.total) : "";

  const stageOverlay = (
    <>
      {loadingTexture ? (
        <div
          role="status"
          aria-live="polite"
          data-texture-progress="true"
          className="pointer-events-none absolute top-3.5 right-3.5 z-10 w-60 rounded-lg border border-zinc-700/60 bg-zinc-900/85 px-3 py-2.5 shadow-xl backdrop-blur-md"
        >
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <span className="text-[11px] font-medium text-zinc-200">
              {textureProgress?.phase === "decoding" ? "Decoding saved CT texture" : "Loading saved CT texture"}
            </span>
          </div>
          <div
            role="progressbar"
            aria-label="Loading saved CT texture"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={texturePercent ?? undefined}
            className="mb-1.5 h-1.5 w-full overflow-hidden rounded-full bg-zinc-800"
          >
            <div
              className={
                texturePercent !== null
                  ? "h-full rounded-full bg-amber-500 transition-[width] duration-150"
                  : "h-full w-1/3 animate-pulse rounded-full bg-amber-500"
              }
              style={texturePercent !== null ? { width: `${texturePercent}%` } : undefined}
            />
          </div>
          {textureReadout ? (
            <div className="flex items-center justify-end">
              <span className="text-[11px] text-zinc-400 tabular-nums">{textureReadout}</span>
            </div>
          ) : null}
        </div>
      ) : null}
      {graphicsError || contextLost ? (
        <div
          data-recovery-overlay="true"
          className="absolute inset-0 z-20 flex items-center justify-center bg-black/75 p-6 backdrop-blur-sm"
        >
          <div className="w-full max-w-md">
            {graphicsError ? (
              <div
                role="alert"
                className="space-y-3 rounded-lg border border-rose-500/30 bg-zinc-950/90 p-5 text-sm shadow-xl"
              >
                <p className="font-semibold text-rose-200">3D viewer graphics unavailable</p>
                <p className="text-xs leading-relaxed text-zinc-300">
                  {graphicsError instanceof Error ? graphicsError.message : String(graphicsError)}
                </p>
                <Button
                  size="sm"
                  variant="subtle"
                  className="border-rose-500/30 bg-transparent text-rose-200 hover:bg-rose-500/10 hover:text-rose-100"
                  onClick={reloadViewer}
                >
                  Reload viewer
                </Button>
              </div>
            ) : (
              <div
                role="status"
                aria-live="polite"
                className="space-y-3 rounded-lg border border-amber-500/30 bg-zinc-950/90 p-5 text-sm shadow-xl"
              >
                <div className="flex items-center gap-2.5 text-amber-200">
                  <Loader2 className="size-4 shrink-0 animate-spin" aria-hidden="true" />
                  <p className="font-semibold">Restoring graphics context…</p>
                </div>
                <p className="text-xs leading-relaxed text-zinc-300">
                  WebGL context was interrupted. Rebuilding buffers and textures while preserving your camera view.
                </p>
                <Button size="sm" variant="subtle" onClick={reloadViewer}>
                  Reload viewer
                </Button>
              </div>
            )}
          </div>
        </div>
      ) : null}
    </>
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div role="group" aria-label="Mesh display mode" className="flex flex-wrap gap-2">
          {(Object.keys(names) as ViewMode[]).map((value) => {
            const disabledReason = modeReason(model, value);
            return (
              <Button
                key={value}
                size="sm"
                variant={mode === value ? "primary" : "subtle"}
                aria-pressed={mode === value}
                disabled={!model.modes[value].available}
                title={disabledReason ?? undefined}
                onClick={() => {
                  setError(null);
                  setErrorSource(null);
                  setMode(value);
                }}
              >
                {names[value]}
              </Button>
            );
          })}
        </div>
        <Button
          size="sm"
          variant="subtle"
          disabled={downloading}
          aria-busy={downloading || undefined}
          onClick={() => void download()}
        >
          {downloading ? <Loader2 className="size-3.5 animate-spin" aria-hidden="true" /> : null}
          {downloadStage ? formatDownloadBusyLabel(downloadStage) : "Download original"}
        </Button>
      </div>
      {collectModeReasons(model).map((reason) => (
        <p key={reason} className="text-sm text-muted-foreground">
          {reason}
        </p>
      ))}
      {model.notice ? <p className="text-xs text-muted-foreground">{model.notice}</p> : null}
      {error ? (
        <ErrorNotice
          error={error}
          onRetry={
            errorSource === "download"
              ? () => void download()
              : () => {
                  setError(null);
                  setErrorSource(null);
                  setTextureAttempt((n) => n + 1);
                }
          }
        />
      ) : null}
      {geometry ? (
        <>
          <MeshCanvas
            key={canvasGeneration}
            geometry={geometry}
            mode={mode}
            texture={bitmap}
            onError={setGraphicsError}
            onContextStateChange={handleContextStateChange}
            overlay={stageOverlay}
            footerExtra={<Badge>{(geometry.indices.length / 3).toLocaleString()} faces</Badge>}
          />
          {model.modes["3d-ct"].available || model.modes["flat-ct"].available ? (
            <p className="text-xs text-muted-foreground">
              {!graphicsError && !contextLost ? "All admitted faces shown. " : ""}CT is saved texture, not ink or
              physical validation; unsupported pixels are neutral grey.
            </p>
          ) : !graphicsError && !contextLost ? (
            <p className="text-xs text-muted-foreground">All admitted faces shown.</p>
          ) : null}
        </>
      ) : model.modes["3d"].available ? (
        <div
          data-mesh-stage="true"
          className="relative flex h-[60vh] min-h-80 w-full items-center justify-center overflow-hidden rounded-xl border border-border/80 bg-[#0c1524] p-6"
        >
          {loadError ? (
            <div className="w-full max-w-md">
              <ErrorNotice error={loadError} onRetry={() => setGeometryAttempt((n) => n + 1)} />
            </div>
          ) : (
            <div
              role="status"
              aria-live="polite"
              data-mesh-progress="true"
              className="w-full max-w-sm space-y-2.5 rounded-lg border border-zinc-800 bg-zinc-900/85 p-4 shadow-xl"
            >
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="font-medium text-zinc-100">Loading full mesh</span>
                <span className="text-zinc-400">
                  {meshProgress?.phase === "parsing" ? "Parsing geometry…" : "Downloading…"}
                </span>
              </div>
              <div
                role="progressbar"
                aria-label="Loading full mesh"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={meshPercent ?? undefined}
                className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800"
              >
                <div
                  className={
                    meshPercent !== null
                      ? "h-full rounded-full bg-amber-500 transition-[width] duration-150"
                      : "h-full w-1/3 animate-pulse rounded-full bg-amber-500"
                  }
                  style={meshPercent !== null ? { width: `${meshPercent}%` } : undefined}
                />
              </div>
              <div className="flex items-center justify-between gap-2 text-[11px] text-zinc-400 tabular-nums">
                <span>{meshReadout || "Preparing stream…"}</span>
                <span>{meshPercent !== null ? `${meshPercent}%` : ""}</span>
              </div>
            </div>
          )}
        </div>
      ) : null}
    </div>
  );
}
