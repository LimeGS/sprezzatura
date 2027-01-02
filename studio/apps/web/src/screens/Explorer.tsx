import { useEffect, useMemo, useRef, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { api, apiBlob, ApiError } from "../api/client";
import { listResources } from "../api/resources";
import type { Artifact, ResourceDetail } from "../api/types";
import {
  Badge,
  Button,
  Empty,
  ErrorNotice,
  Field,
  InlineNotice,
  Input,
  KeyValue,
  Loading,
  PageHeader,
  Panel,
  Select,
  SplitLayout,
  formatBytes,
  useProject,
} from "../ui";
import { Link, useLocation } from "../router";
import { Database, Layers, SlidersHorizontal, Scan, Box, Play, RotateCcw } from "lucide-react";
import {
  arrayShapeName,
  AXES,
  clampInt as clamp,
  initialWindow,
  latestRevisionIdForResource,
  windowFieldLabel,
  type Plane,
  type WindowValues,
} from "./screenHelpers";

interface ArrayInfo {
  level: string;
  levels: string[];
  shape_zyx: number[];
  chunks_zyx: number[];
  dtype: string;
}

export function ExplorerScreen() {
  const { project } = useProject();
  const location = useLocation();
  const params = new URLSearchParams(location.split("?")[1] ?? "");
  const requested = params.get("artifact");
  const requestedResource = params.get("resource");

  const artifacts = useQuery({
    queryKey: ["artifacts", project.id],
    queryFn: () =>
      api<{ artifacts: Artifact[] }>("list_artifacts_v1_projects__project_id__artifacts_get", {
        path: { project_id: project.id },
        query: { limit: 200 },
      }),
  });
  const resources = useQuery({
    queryKey: ["resources", project.id],
    queryFn: () => listResources(project.id),
  });

  const [source, setSource] = useState<string>(() => (requested ? `artifact:${requested}` : ""));
  const [resourceId, setResourceId] = useState("");
  const appliedResourceParamRef = useRef<string | null>(null);
  const [missingLinkedResource, setMissingLinkedResource] = useState<string | null>(null);
  const [plane, setPlane] = useState<Plane>("xy");
  const [level, setLevel] = useState("0");
  const [index, setIndex] = useState(0);
  const [debouncedIndex, setDebouncedIndex] = useState(0);
  const [windowValues, setWindowValues] = useState<WindowValues>({ row0: 0, row1: 256, col0: 0, col1: 256 });
  const [vmin, setVmin] = useState("");
  const [vmax, setVmax] = useState("");
  const [objectUrl, setObjectUrl] = useState<string | null>(null);
  const activeBlobRef = useRef<{ blob: Blob; url: string } | null>(null);
  const pendingAutoSelectResourceRef = useRef<string | null>(null);

  const resetIndex = () => {
    setIndex(0);
    setDebouncedIndex(0);
  };

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedIndex(index);
    }, 120);
    return () => {
      window.clearTimeout(timer);
    };
  }, [index]);

  const revisionResource = useQuery({
    queryKey: ["resource", project.id, resourceId],
    queryFn: () =>
      api<ResourceDetail>("get_resource_v1_projects__project_id__resources__resource_id__get", {
        path: { project_id: project.id, resource_id: resourceId },
      }),
    enabled: Boolean(resourceId),
  });

  useEffect(() => {
    if (!resourceId || pendingAutoSelectResourceRef.current !== resourceId) return;
    if (!revisionResource.data || revisionResource.data.id !== resourceId) return;
    pendingAutoSelectResourceRef.current = null;
    const fallbackId = latestRevisionIdForResource(revisionResource.data, revisionResource.data.revisions);
    if (fallbackId) {
      setSource(`revision:${fallbackId}`);
      resetIndex();
    }
  }, [resourceId, revisionResource.data]);

  useEffect(() => {
    if (requested || !requestedResource) {
      appliedResourceParamRef.current = null;
      setMissingLinkedResource(null);
      return;
    }
    const requestKey = `${project.id}:${requestedResource}`;
    if (appliedResourceParamRef.current === requestKey) return;
    if (resources.error) {
      appliedResourceParamRef.current = requestKey;
      setResourceId("");
      setSource("");
      setMissingLinkedResource(`Linked asset ${requestedResource} could not be loaded.`);
      return;
    }
    if (!resources.data) return;
    const matched = resources.data.resources.find((item) => item.id === requestedResource);
    if (!matched) {
      appliedResourceParamRef.current = requestKey;
      setResourceId("");
      setSource("");
      setMissingLinkedResource(`Linked asset ${requestedResource} was not found in this project.`);
      return;
    }
    const latestId = latestRevisionIdForResource(matched);
    if (latestId) {
      appliedResourceParamRef.current = requestKey;
      setMissingLinkedResource(null);
      setResourceId(requestedResource);
      setSource(`revision:${latestId}`);
      resetIndex();
      return;
    }
    if (resourceId !== requestedResource) {
      setResourceId(requestedResource);
      setSource("");
      setVmin("");
      setVmax("");
      resetIndex();
      return;
    }
    if (revisionResource.error) {
      appliedResourceParamRef.current = requestKey;
      setMissingLinkedResource(`Linked asset ${requestedResource} could not be loaded.`);
      return;
    }
    if (revisionResource.data?.id === requestedResource) {
      appliedResourceParamRef.current = requestKey;
      const fallbackId = latestRevisionIdForResource(revisionResource.data, revisionResource.data.revisions);
      if (fallbackId) {
        setMissingLinkedResource(null);
        setSource(`revision:${fallbackId}`);
        resetIndex();
      } else {
        setMissingLinkedResource(`Linked asset ${requestedResource} has no revisions available.`);
      }
    }
  }, [
    project.id,
    requested,
    requestedResource,
    resourceId,
    revisionResource.data,
    revisionResource.error,
    resources.data,
    resources.error,
  ]);

  const [kind, id] = source.split(":") as [string, string];
  const isArtifact = kind === "artifact" && Boolean(id);
  const isRevision = kind === "revision" && Boolean(id);

  const metadata = useQuery({
    queryKey: ["array-info", project.id, source, level],
    queryFn: ({ signal }) =>
      isArtifact
        ? api<ArrayInfo>("artifact_array_v1_projects__project_id__artifacts__artifact_id__array_get", {
            path: { project_id: project.id, artifact_id: id },
            query: { level },
            signal,
          })
        : api<ArrayInfo>("revision_array_v1_projects__project_id__revisions__revision_id__array_get", {
            path: { project_id: project.id, revision_id: id },
            query: { level },
            signal,
          }),
    enabled: isArtifact || isRevision,
    retry: false,
  });

  // A new array starts at the largest useful plane window instead of a stale one.
  useEffect(() => {
    if (!metadata.data) return;
    setWindowValues(initialWindow(metadata.data.shape_zyx, plane));
    resetIndex();
  }, [metadata.data?.shape_zyx.join(","), metadata.data?.level]);

  useEffect(() => {
    const info = metadata.data;
    if (!info) return;
    if (!info.levels.includes(level)) setLevel(info.levels[0] ?? "0");
  }, [metadata.data?.levels, level]);

  const axes = AXES[plane];
  const shape = metadata.data?.shape_zyx ?? [1, 1, 1];
  const is3d = shape.length === 3;
  const planeCount = is3d ? shape[axes.index] : 1;
  const validWindow =
    windowValues.row1 > windowValues.row0 &&
    windowValues.col1 > windowValues.col0 &&
    windowValues.row1 <= (shape[axes.row] ?? 0) &&
    windowValues.col1 <= (shape[axes.col] ?? 0) &&
    index < planeCount &&
    debouncedIndex < planeCount;

  const tile = useQuery({
    queryKey: [
      "tile",
      project.id,
      source,
      level,
      plane,
      debouncedIndex,
      windowValues.row0,
      windowValues.row1,
      windowValues.col0,
      windowValues.col1,
      vmin,
      vmax,
    ],
    queryFn: ({ signal }) => {
      const query = {
        level,
        plane,
        index: debouncedIndex,
        y0: windowValues.row0,
        y1: windowValues.row1,
        x0: windowValues.col0,
        x1: windowValues.col1,
        vmin: vmin === "" ? undefined : Number(vmin),
        vmax: vmax === "" ? undefined : Number(vmax),
      };
      return isArtifact
        ? apiBlob("artifact_tile_v1_projects__project_id__artifacts__artifact_id__tiles_get", {
            path: { project_id: project.id, artifact_id: id },
            query,
            signal,
          })
        : apiBlob("revision_tile_v1_projects__project_id__revisions__revision_id__tiles_get", {
            path: { project_id: project.id, revision_id: id },
            query,
            signal,
          });
    },
    enabled: (isArtifact || isRevision) && Boolean(metadata.data) && is3d && validWindow,
    placeholderData: (previousData, previousQuery) => {
      const prevKey = previousQuery?.queryKey;
      if (
        Array.isArray(prevKey) &&
        prevKey[0] === "tile" &&
        prevKey[1] === project.id &&
        prevKey[2] === source &&
        prevKey[3] === level &&
        prevKey[4] === plane
      ) {
        return keepPreviousData(previousData);
      }
      return undefined;
    },
    retry: false,
    staleTime: 20_000,
  });

  const previewValid = (isArtifact || isRevision) && Boolean(metadata.data) && is3d && validWindow && !tile.error;
  const isUpdatingTile = Boolean(objectUrl) && previewValid && (tile.isFetching || index !== debouncedIndex);

  useEffect(() => {
    if (!previewValid || !tile.data) {
      if (activeBlobRef.current) {
        URL.revokeObjectURL(activeBlobRef.current.url);
        activeBlobRef.current = null;
      }
      setObjectUrl(null);
      return;
    }
    if (activeBlobRef.current?.blob === tile.data) {
      return;
    }
    const nextUrl = URL.createObjectURL(tile.data);
    const previous = activeBlobRef.current;
    activeBlobRef.current = { blob: tile.data, url: nextUrl };
    setObjectUrl(nextUrl);
    if (previous) {
      URL.revokeObjectURL(previous.url);
    }
  }, [tile.data, previewValid]);

  useEffect(() => {
    return () => {
      if (activeBlobRef.current) {
        URL.revokeObjectURL(activeBlobRef.current.url);
        activeBlobRef.current = null;
      }
    };
  }, []);

  const artifactOptions = useMemo(() => artifacts.data?.artifacts ?? [], [artifacts.data]);
  const resourceOptions = useMemo(() => resources.data?.resources ?? [], [resources.data]);
  const bothSourcesEmpty =
    !artifacts.isPending &&
    !resources.isPending &&
    !artifacts.error &&
    !resources.error &&
    artifactOptions.length === 0 &&
    resourceOptions.length === 0;
  const revisionOptions = useMemo(
    () => (revisionResource.data?.revisions ?? []).slice().reverse(),
    [revisionResource.data],
  );

  return (
    <div className="space-y-6 pt-3">
      <PageHeader
        title="Explorer"
        description="Tiles are rendered by the isolated preview pool from managed Zarr stores only. Missing chunks are marked red, never painted as measured air."
        actions={
          <Button asChild>
            <Link to="/resources">
              <Box />
              Assets
            </Link>
          </Button>
        }
      />

      <SplitLayout ratio="sidebar-left">
        <div className="min-w-0 space-y-4">
          <Panel title="Source" icon={<Database className="size-5" />}>
            <div className="space-y-3">
              <Field label="Artifact" hint="run outputs and published bundles">
                <Select
                  value={isArtifact ? id : ""}
                  onChange={(event) => {
                    const value = event.target.value;
                    pendingAutoSelectResourceRef.current = null;
                    setMissingLinkedResource(null);
                    setSource(value ? `artifact:${value}` : "");
                    setResourceId("");
                    setVmin("");
                    setVmax("");
                    resetIndex();
                  }}
                >
                  <option value="">select an artifact…</option>
                  {artifactOptions.map((artifact) => (
                    <option key={artifact.id} value={artifact.id}>
                      {artifact.relative_path} · {artifact.kind} · {formatBytes(artifact.bytes)}
                    </option>
                  ))}
                </Select>
              </Field>
              {artifacts.error ? (
                <ErrorNotice error={artifacts.error} onRetry={() => void artifacts.refetch()} />
              ) : null}

              <Field label="Asset revision" hint="managed imports only">
                <Select
                  value={resourceId}
                  onChange={(event) => {
                    const nextResourceId = event.target.value;
                    const selected = resourceOptions.find((item) => item.id === nextResourceId);
                    const latestId = latestRevisionIdForResource(selected);
                    pendingAutoSelectResourceRef.current = nextResourceId && !latestId ? nextResourceId : null;
                    setMissingLinkedResource(null);
                    setResourceId(nextResourceId);
                    setSource(latestId ? `revision:${latestId}` : "");
                    setVmin("");
                    setVmax("");
                    resetIndex();
                  }}
                >
                  <option value="">select an asset…</option>
                  {(resources.data?.resources ?? []).map((resource) => (
                    <option key={resource.id} value={resource.id}>
                      {resource.name} · {resource.kind} · rev {resource.latest_revision_no ?? "—"}
                    </option>
                  ))}
                </Select>
              </Field>
              {resources.error ? (
                <ErrorNotice error={resources.error} onRetry={() => void resources.refetch()} />
              ) : null}
              {missingLinkedResource ? <InlineNotice tone="warning">{missingLinkedResource}</InlineNotice> : null}

              {resourceId ? (
                <>
                  <Field label="Revision">
                    <Select
                      value={isRevision ? id : ""}
                      onChange={(event) => {
                        pendingAutoSelectResourceRef.current = null;
                        setMissingLinkedResource(null);
                        setSource(event.target.value ? `revision:${event.target.value}` : "");
                        resetIndex();
                      }}
                    >
                      <option value="">select a revision…</option>
                      {revisionOptions.map((revision) => (
                        <option key={revision.id} value={revision.id}>
                          rev {revision.revision_no} · {formatBytes(revision.bytes)} ·{" "}
                          {revision.created_at.slice(0, 16)}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  {revisionResource.error ? (
                    <ErrorNotice error={revisionResource.error} onRetry={() => void revisionResource.refetch()} />
                  ) : null}
                </>
              ) : null}

              {metadata.error ? <ErrorNotice error={metadata.error} onRetry={() => void metadata.refetch()} /> : null}
              {metadata.error instanceof ApiError && metadata.error.code === "PREVIEW_REQUIRES_COPY" ? (
                <p className="text-xs text-muted-foreground">
                  Registered read-only inputs are not rendered in place. Copy the input into managed storage to preview
                  it.
                </p>
              ) : null}
            </div>
          </Panel>

          {metadata.data ? (
            <Panel title="Array" icon={<Layers className="size-5" />}>
              <KeyValue
                rows={[
                  ["Shape", `${arrayShapeName(metadata.data.shape_zyx)} · ${metadata.data.shape_zyx.join(" × ")}`],
                  ["Chunks", metadata.data.chunks_zyx.join(" × ")],
                  ["Dtype", metadata.data.dtype],
                  ["Levels", metadata.data.levels.join(", ") || "—"],
                  ["Source", isArtifact ? "artifact" : "managed revision"],
                ]}
              />
              <div className="mt-4 space-y-3">
                <Field label="Level">
                  <Select
                    value={level}
                    onChange={(event) => {
                      setLevel(event.target.value);
                      resetIndex();
                    }}
                  >
                    {(metadata.data.levels.length ? metadata.data.levels : ["0"]).map((item) => (
                      <option key={item} value={item}>
                        {item}
                      </option>
                    ))}
                  </Select>
                </Field>
                <div className="space-y-1.5">
                  <p className="text-sm font-medium text-stone-200">Plane</p>
                  <div
                    role="group"
                    aria-label="Plane"
                    className="grid grid-cols-3 gap-1 rounded-md border border-input bg-black/20 p-1"
                  >
                    {(Object.keys(AXES) as Plane[]).map((item) => (
                      <Button
                        key={item}
                        size="sm"
                        className="w-full"
                        aria-pressed={plane === item}
                        variant={plane === item ? "primary" : "ghost"}
                        onClick={() => {
                          setPlane(item);
                          setWindowValues(initialWindow(metadata.data!.shape_zyx, item));
                          resetIndex();
                        }}
                      >
                        {item.toUpperCase()}
                      </Button>
                    ))}
                  </div>
                </div>
              </div>
              <p className="mt-3 text-xs text-muted-foreground">{axes.title}</p>
            </Panel>
          ) : null}

          {metadata.data && is3d ? (
            <Panel title="View" icon={<SlidersHorizontal className="size-5" />}>
              <div className="grid grid-cols-2 gap-3">
                <Field label={`Index (${axes.indexAxis})`} hint={`0 – ${planeCount - 1}`}>
                  <Input
                    type="number"
                    min={0}
                    max={planeCount - 1}
                    value={index}
                    onChange={(event) => setIndex(clamp(Number(event.target.value), 0, planeCount - 1))}
                  />
                </Field>
                <div className="flex items-end">
                  <input
                    type="range"
                    aria-label="Slice index"
                    min={0}
                    max={Math.max(0, planeCount - 1)}
                    value={index}
                    onChange={(event) => setIndex(Number(event.target.value))}
                    className="w-full accent-amber-300"
                  />
                </div>
                {(["row0", "row1", "col0", "col1"] as const).map((key) => (
                  <Field key={key} label={windowFieldLabel(plane, key)}>
                    <Input
                      type="number"
                      min={0}
                      max={key.startsWith("row") ? shape[axes.row] : shape[axes.col]}
                      value={windowValues[key]}
                      aria-invalid={!validWindow}
                      aria-describedby={!validWindow ? "explorer-window-error" : undefined}
                      onChange={(event) =>
                        setWindowValues((current) => ({ ...current, [key]: Number(event.target.value) }))
                      }
                    />
                  </Field>
                ))}
                <div className="col-span-2 flex flex-wrap items-end gap-2">
                  <Field label="vmin" hint="optional">
                    <Input value={vmin} onChange={(event) => setVmin(event.target.value)} placeholder="auto" />
                  </Field>
                  <Field label="vmax" hint="optional">
                    <Input value={vmax} onChange={(event) => setVmax(event.target.value)} placeholder="auto" />
                  </Field>
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => {
                      setWindowValues(initialWindow(shape, plane));
                      setVmin("");
                      setVmax("");
                    }}
                  >
                    <RotateCcw />
                    Reset window
                  </Button>
                </div>
              </div>
              {!validWindow ? (
                <InlineNotice id="explorer-window-error" as="p" tone="error" className="mt-2 text-xs text-rose-300">
                  The window must be a non-empty half-open box inside the plane.
                </InlineNotice>
              ) : null}
            </Panel>
          ) : null}
        </div>

        <Panel
          title={isArtifact || isRevision ? "Plane preview" : "Preview"}
          icon={<Scan className="size-5" />}
          actions={
            isUpdatingTile || (objectUrl && tile.data) ? (
              <>
                {isUpdatingTile ? (
                  <span role="status" aria-live="polite" aria-atomic="true">
                    <Badge tone="warn">
                      <span
                        className="mr-1.5 inline-block size-1.5 animate-pulse rounded-full bg-amber-400"
                        aria-hidden="true"
                      />
                      Updating tile
                    </Badge>
                  </span>
                ) : null}
                {objectUrl && tile.data ? <Badge tone="neutral">{formatBytes(tile.data.size)} PNG</Badge> : null}
              </>
            ) : null
          }
        >
          {!isArtifact && !isRevision ? (
            <Empty
              title={bothSourcesEmpty ? "No previewable sources yet" : "Choose a Zarr artifact or a managed revision"}
              action={
                bothSourcesEmpty ? (
                  <>
                    <Button asChild variant="primary" size="sm">
                      <Link to="/resources">
                        <Box className="size-4" aria-hidden="true" />
                        Import assets
                      </Link>
                    </Button>
                    <Button asChild variant="subtle" size="sm">
                      <Link to="/engine">
                        <Play className="size-4" aria-hidden="true" />
                        Run C++ engine
                      </Link>
                    </Button>
                  </>
                ) : undefined
              }
            >
              {bothSourcesEmpty
                ? "Import a managed asset or run a C++ workflow to generate Zarr outputs for plane inspection."
                : "Array metadata is read first; the preview pool only decodes the requested window."}
            </Empty>
          ) : null}
          {previewValid && tile.isLoading && !objectUrl ? (
            <div className="flex min-h-[540px] items-center justify-center rounded border border-white/[0.07] bg-black/50">
              <Loading label="Rendering tile" />
            </div>
          ) : null}
          {tile.error ? <ErrorNotice error={tile.error} onRetry={() => void tile.refetch()} /> : null}
          {objectUrl ? (
            <div className="space-y-2">
              <div className="flex min-h-[540px] items-center justify-center overflow-auto rounded border border-white/[0.07] bg-black/50 p-2">
                <img
                  src={objectUrl}
                  alt={`${plane.toUpperCase()} plane at ${axes.indexAxis} ${index} preview`}
                  className="max-h-full max-w-full object-contain [image-rendering:pixelated]"
                />
              </div>
              <p className="font-mono text-xs text-muted-foreground">
                {plane.toUpperCase()} · {axes.indexAxis} {index} · {axes.rowAxis} {windowValues.row0}–
                {windowValues.row1} · {axes.colAxis} {windowValues.col0}–{windowValues.col1} · missing chunks render red
              </p>
            </div>
          ) : null}
          {metadata.data && !is3d ? (
            <Empty title="This array is not 3D">
              Plane tiles require a ZYX array. Use the array metadata above to inspect this store.
            </Empty>
          ) : null}
        </Panel>
      </SplitLayout>
    </div>
  );
}
