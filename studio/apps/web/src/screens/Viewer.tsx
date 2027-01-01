import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Play } from "lucide-react";
import { apiUrl, downloadBoundFile, sessionHeaders, studioFetch } from "../api/client";
import { MeshCanvas } from "../mesh/MeshCanvas";
import type { MeshGeometry, MeshModel, ViewMode } from "../mesh/geometry";
import { admitTexture, readBounded } from "../mesh/geometry";
import { Link, useSearchParam } from "../router";
import { Badge, Button, Empty, ErrorNotice, Field, Loading, PageHeader, Panel, Select, useProject } from "../ui";
import {
  collectModeReasons,
  mergeAvailableModels,
  mergeAvailableRuns,
  normalizeLinkedMeshPath,
  refreshViewerQueries,
  resolveActiveModel,
  resolveActiveRunId,
  validatePngTextureHeader,
  viewerLinkedModelQueryOptions,
  viewerLinkedRunQueryOptions,
  viewerModelsFirstPageQueryOptions,
  viewerModelsQueryOptions,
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
          <div className="grid gap-5 lg:grid-cols-[280px_minmax(0,1fr)]">
            <div className="space-y-4">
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
                      {run.name}
                    </option>
                  ))}
                </Select>
              </Field>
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
                        {item.name}
                      </option>
                    ))
                  )}
                </Select>
              </Field>
              <Button
                variant="subtle"
                onClick={() => {
                  void refreshViewerQueries(queryClient, projectId, runId, linkedRunId, linkedPath);
                }}
              >
                Refresh models
              </Button>
              {legacyView === "sheets" ? (
                <p className="text-xs text-muted-foreground">
                  Rendered images remain in Run outputs. Mesh viewer displays saved geometry, not screenshots.
                </p>
              ) : null}
            </div>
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
  const [geometryAttempt, setGeometryAttempt] = useState(0);
  const [textureAttempt, setTextureAttempt] = useState(0);
  const [canvasGeneration, setCanvasGeneration] = useState(0);
  const [bitmap, setBitmap] = useState<ImageBitmap>(),
    [loadingTexture, setLoadingTexture] = useState(false);
  const path = { project_id: projectId, run_id: runId, model_id: model.id };
  const geometryUrl = nativeUrl ?? apiUrl(componentOperation, { path: { ...path, part: "geometry" } });
  const textureUrl = apiUrl(componentOperation, { path: { ...path, part: "texture" } });
  useEffect(() => {
    setGeometry(null);
    setLoadError(null);
    if (!model.modes["3d"].available) return;
    const worker = new Worker(new URL("../mesh/mesh.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (event) => {
      if (event.data.error) setLoadError(new Error(event.data.error));
      else setGeometry(event.data.geometry);
      worker.terminate();
    };
    worker.onerror = () => {
      setLoadError(new Error("Mesh worker failed. Original download remains available."));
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
    if (!ct || !geometry) return;
    const controller = new AbortController();
    let image: ImageBitmap | undefined;
    setLoadingTexture(true);
    setError(null);
    setErrorSource(null);
    void (async () => {
      if (!model.texture) throw new Error("CT texture unavailable.");
      admitTexture(geometry, model.texture.width, model.texture.height);
      const response = await studioFetch(textureUrl, { signal: controller.signal });
      if (!response.ok || response.headers.get("X-Studio-Mesh-Binding") !== model.binding)
        throw new Error("CT texture changed or is unavailable.");
      const bytes = await readBounded(response, 80 << 20);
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
    })().catch((reason) => {
      if (!controller.signal.aborted) {
        setError(reason);
        setErrorSource("texture");
        setLoadingTexture(false);
      }
    });
    return () => {
      controller.abort();
      image?.close();
    };
  }, [ct, textureUrl, model, geometry, textureAttempt]);
  const download = async () => {
    try {
      setError(null);
      setErrorSource(null);
      await downloadBoundFile(
        nativeUrl ?? apiUrl(componentOperation, { path: { ...path, part: "original" } }),
        model.path.split("/").pop() ?? "mesh.obj",
        model.binding,
        Boolean(nativeUrl),
        nativeUrl ? undefined : model.bytes,
      );
    } catch (reason) {
      setError(reason);
      setErrorSource("download");
    }
  };
  return (
    <div className="space-y-4">
      <div role="group" aria-label="Mesh display mode" className="flex flex-wrap gap-2">
        {(Object.keys(names) as ViewMode[]).map((value) => (
          <Button
            key={value}
            size="sm"
            variant={mode === value ? "primary" : "subtle"}
            aria-pressed={mode === value}
            disabled={!model.modes[value].available}
            title={model.modes[value].reason ?? undefined}
            onClick={() => {
              setError(null);
              setErrorSource(null);
              setMode(value);
            }}
          >
            {names[value]}
          </Button>
        ))}
      </div>
      {collectModeReasons(model).map((reason) => (
        <p key={reason} className="text-sm text-muted-foreground">
          {reason}
        </p>
      ))}
      <Button size="sm" onClick={() => void download()}>
        Download original
      </Button>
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
      {loadError ? <ErrorNotice error={loadError} onRetry={() => setGeometryAttempt((n) => n + 1)} /> : null}
      {graphicsError ? (
        <ErrorNotice
          error={graphicsError}
          retryLabel="Reload viewer"
          onRetry={() => {
            setGraphicsError(null);
            setCanvasGeneration((n) => n + 1);
          }}
        />
      ) : null}
      {!geometry && model.modes["3d"].available && !loadError ? <Loading label="Loading full mesh" /> : null}
      {loadingTexture ? <Loading label="Loading saved CT texture" /> : null}
      {geometry ? (
        <>
          {!graphicsError ? (
            <MeshCanvas
              key={canvasGeneration}
              geometry={geometry}
              mode={mode}
              texture={bitmap}
              onError={setGraphicsError}
            />
          ) : null}
          <Badge>{geometry.indices.length / 3} faces</Badge>
          <p className="text-xs text-muted-foreground">
            {!graphicsError ? "All admitted faces shown. " : ""}CT is saved texture, not ink or physical validation;
            unsupported pixels are neutral grey.
          </p>
        </>
      ) : null}
    </div>
  );
}
