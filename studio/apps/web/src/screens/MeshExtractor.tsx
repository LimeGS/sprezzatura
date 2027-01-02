import { useEffect, useMemo, useRef, useState } from "react";
import { useInfiniteQuery, useQuery, useQueryClient, type InfiniteData } from "@tanstack/react-query";
import { api, apiJson } from "../api/client";
import { listResources } from "../api/resources";
import type { MeshFieldRange, MeshSource } from "../api/types";
import { FlatteningControls, OptionalCtVolumeField } from "../components/NativeMeshControls";
import {
  filterAvailableResources,
  useEngineCapabilities,
  useIdempotentNativeSubmit,
} from "../components/nativeMeshHooks";
import { NativeRunMonitor } from "../components/NativeRunMonitor";
import { Link } from "../router";
import {
  Badge,
  Button,
  Disclosure,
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
  useProject,
} from "../ui";
import { canFlattenEngineRun, flattenDisabledReason, sortObjProducts, type EngineRun } from "./engineHelpers";
import {
  buildNativeExtractionSubmission,
  levelsFor,
  numbers,
  spread,
  windingsFor,
  type NativeExtractorMode,
  type NativeFlatteningMode,
} from "./meshExtractorHelpers";

const W_PAGE_SIZE = 200;
const MESH_SOURCES_STALE_MS = 30_000;

type MeshSourcesPage = { sources: MeshSource[]; next_cursor: string | null };

export function MeshExtractorScreen() {
  const { project, role } = useProject();
  const queryClient = useQueryClient();
  const canOperate = role === "operator" || role === "admin";
  const [search, setSearch] = useState("");
  const [sourceId, setSourceId] = useState("");
  const [extraSources, setExtraSources] = useState<MeshSource[]>([]);
  const [ctRevisionId, setCtRevisionId] = useState("");
  const [mode, setMode] = useState("w");
  const [wStart, setWStart] = useState("0");
  const [wEnd, setWEnd] = useState("0");
  const [wStep, setWStep] = useState("1");
  const [wSearch, setWSearch] = useState("");
  const [wVisibleLimit, setWVisibleLimit] = useState(W_PAGE_SIZE);
  const [showCustom, setShowCustom] = useState(true);
  const [extractor, setExtractor] = useState<NativeExtractorMode>("surface-nets");
  const [chain, setChain] = useState(false);
  const [sheetLock, setSheetLock] = useState(false);
  const [flattening, setFlattening] = useState<NativeFlatteningMode>("slim");
  const [pitchUm, setPitchUm] = useState("19.2");
  const [omittedW, setOmittedW] = useState<Set<number>>(() => new Set());
  const [wTouched, setWTouched] = useState(false);
  const [list, setList] = useState("0");
  const [rangeStart, setRangeStart] = useState("0");
  const [rangeEnd, setRangeEnd] = useState("0");
  const [rangeStep, setRangeStep] = useState("1");
  const [frame, setFrame] = useState("");
  const [voxel, setVoxel] = useState("");
  const [origin, setOrigin] = useState("0,0,0");
  const [spacing, setSpacing] = useState("");
  const [sheetStep, setSheetStep] = useState("1");
  const [saveGeometry, setSaveGeometry] = useState(true);
  const [streamUrl, setStreamUrl] = useState("");
  const [streamName, setStreamName] = useState("");
  const [registering, setRegistering] = useState(false);
  const [streamError, setStreamError] = useState<unknown>(null);
  const [activeRunId, setActiveRunId] = useState<string>("");
  const registerLock = useRef(false);
  const prevProjectId = useRef(project.id);
  const { alive, starting, error, setError, resetRetryKey, run: submitNative } = useIdempotentNativeSubmit();

  useEffect(() => {
    if (prevProjectId.current === project.id) return;
    prevProjectId.current = project.id;
    resetRetryKey();
    appliedRange.current = "";
    setSearch("");
    setSourceId("");
    setExtraSources([]);
    setCtRevisionId("");
    setWStart("0");
    setWEnd("0");
    setWStep("1");
    setWSearch("");
    setWVisibleLimit(W_PAGE_SIZE);
    setOmittedW(new Set());
    setWTouched(false);
    setFrame("");
    setVoxel("");
    setOrigin("0,0,0");
    setSpacing("");
    setSheetStep("1");
    setActiveRunId("");
    setError(null);
    setStreamError(null);
  }, [project.id]);

  const catalog = useInfiniteQuery<
    MeshSourcesPage,
    Error,
    InfiniteData<MeshSourcesPage, string | null>,
    readonly [string, string],
    string | null
  >({
    queryKey: ["mesh-sources", project.id] as const,
    initialPageParam: null,
    queryFn: async ({ pageParam, signal }) =>
      api<MeshSourcesPage>("list_mesh_sources_v1_projects__project_id__mesh_sources_get", {
        path: { project_id: project.id },
        query: pageParam ? { cursor: pageParam } : {},
        signal,
      }),
    getNextPageParam: (lastPage) => lastPage.next_cursor ?? undefined,
    staleTime: MESH_SOURCES_STALE_MS,
  });

  const allSources = useMemo(() => {
    const pages = Array.isArray(catalog.data?.pages) ? catalog.data.pages : [];
    const seen = new Set<string>();
    const items: MeshSource[] = [];
    for (const page of pages) {
      for (const item of page.sources) {
        if (!seen.has(item.id)) {
          seen.add(item.id);
          items.push(item);
        }
      }
    }
    for (const item of extraSources) {
      if (!seen.has(item.id)) {
        seen.add(item.id);
        items.push(item);
      }
    }
    return items;
  }, [catalog.data, extraSources]);

  const resources = useQuery({
    queryKey: ["mesh-extractor-ct", project.id],
    queryFn: () => listResources(project.id),
  });
  const ctAssets = filterAvailableResources(resources.data?.resources, "ct");

  const runtime = useQuery({
    queryKey: ["engine-runtime"],
    queryFn: () =>
      api<{
        runtime_identity?: {
          surface_cuda_sha256?: string;
          cudss_sha256?: string;
        };
      }>("operations_v1_operations_get"),
    retry: false,
  });

  const { cudssOk, surfCudaOk, onlineFetchOk } = useEngineCapabilities();

  const recentRuns = useQuery({
    queryKey: ["engine-history", project.id, "mesh-extractor"],
    queryFn: () =>
      api<{ runs: EngineRun[]; next_cursor: string | null }>(
        "list_engine_runs_v1_projects__project_id__engine_runs_get",
        { path: { project_id: project.id }, query: { limit: 25 } },
      ),
    retry: false,
  });

  const extractionRuns = (recentRuns.data?.runs ?? []).filter((r) =>
    ["run", "sheets", "extract-sheet"].includes(r.operation),
  );

  const source = allSources.find((item) => item.id === sourceId);
  const declarable = Boolean(source && !source.geometry && source.kind === "npy" && source.id.startsWith("asset:"));

  const fieldRange = useQuery({
    queryKey: ["mesh-field-range", project.id, sourceId],
    enabled: mode === "w" && Boolean(source?.available),
    staleTime: Infinity,
    gcTime: 0,
    queryFn: async ({ signal }) =>
      api<MeshFieldRange>("mesh_field_range_v1_projects__project_id__mesh_field_range_get", {
        path: { project_id: project.id },
        query: { source_id: sourceId },
        signal,
      }),
  });

  const detected = fieldRange.data?.available ? fieldRange.data : null;
  const sheetStepValue = Number(source?.geometry?.sheet_step ?? sheetStep);
  const detectedW =
    detected && Number.isFinite(sheetStepValue) && sheetStepValue > 0
      ? {
          lo: Math.ceil(detected.phi_min / sheetStepValue + 1e-9),
          hi: Math.floor(detected.phi_max / sheetStepValue - 1e-9),
        }
      : null;
  const detectedKey = detectedW ? `${sourceId}:${sheetStepValue}:${detectedW.lo}:${detectedW.hi}` : "";
  const appliedRange = useRef("");

  const applyDetected = () => {
    if (!detectedW || detectedW.hi < detectedW.lo) return;
    appliedRange.current = detectedKey;
    setWTouched(true);
    setWVisibleLimit(W_PAGE_SIZE);
    const span = detectedW.hi - detectedW.lo + 1;
    const stride = span > 200 ? 5 : 1;
    setWStart(String(detectedW.lo));
    setWEnd(String(detectedW.hi));
    setWStep(String(stride));
    const all = Array.from(
      { length: Math.floor((detectedW.hi - detectedW.lo) / stride) + 1 },
      (_, index) => detectedW.lo + index * stride,
    );
    const singleLevelDefault = !chain || !ctRevisionId || sheetLock || source?.kind === "zarr";
    const midpoint = all[Math.floor((all.length - 1) / 2)];
    const picks = new Set(singleLevelDefault ? [midpoint] : all.length <= 128 ? all : spread(all));
    setOmittedW(new Set(all.filter((value) => !picks.has(value))));
  };

  useEffect(() => {
    if (!detectedW || detectedW.hi < detectedW.lo || appliedRange.current === detectedKey || wTouched) return;
    applyDetected();
  }, [detectedKey, wTouched]); // eslint-disable-line react-hooks/exhaustive-deps

  const selectSource = (id: string, chosenSource?: MeshSource) => {
    setError(null);
    setSourceId(id);
    appliedRange.current = "";
    const chosen = chosenSource ?? allSources.find((item) => item.id === id);
    if (chosen?.kind === "zarr") setFlattening("fibre-slim");
    setFrame("");
    setVoxel("");
    setOrigin("0,0,0");
    setSpacing("");
    setSheetStep("1");
    setWVisibleLimit(W_PAGE_SIZE);
    setOmittedW(new Set());
    setWTouched(false);
  };

  const singleLevelOnly = sheetLock || source?.kind === "zarr";
  const detectedLevels = detectedW
    ? Array.from({ length: detectedW.hi - detectedW.lo + 1 }, (_, index) => detectedW.lo + index)
    : [];
  const stride = Number(wStep);
  const countFor = (step: number) => (detectedW ? Math.floor((detectedW.hi - detectedW.lo) / step) + 1 : 0);
  const applyStride = (step: number) => {
    if (!detectedW || detectedW.hi < detectedW.lo) return;
    if (singleLevelOnly && countFor(step) > 1) return;
    appliedRange.current = detectedKey;
    setWTouched(true);
    setMode("w");
    setWStart(String(detectedW.lo));
    setWEnd(String(detectedW.hi));
    setWStep(String(step));
    setWVisibleLimit(W_PAGE_SIZE);
    setOmittedW(new Set());
  };

  let levels: number[] = [];
  let levelError = "";
  let windings: number[] = [];
  let windingCandidates: number[] = [];
  let windingRangeError = "";
  try {
    windingCandidates = windingsFor(wStart, wEnd, wStep);
  } catch (reason) {
    windingRangeError = (reason as Error).message;
  }
  try {
    if (mode === "w") {
      if (windingRangeError) throw new Error(windingRangeError);
      windings = windingCandidates.filter((value) => !omittedW.has(value));
      if (!windings.length) throw new Error("Select at least one W level.");
      const step = Number(source?.geometry?.sheet_step ?? sheetStep);
      if (!Number.isFinite(step) || step <= 0) throw new Error("Enter a positive sheet step to convert W to raw phi.");
      levels = windings.map((value) => value * step);
    } else {
      levels = levelsFor(mode, list, rangeStart, rangeEnd, rangeStep);
    }
  } catch (reason) {
    levelError = (reason as Error).message;
  }

  let submission: ReturnType<typeof buildNativeExtractionSubmission> | null = null;
  let declaredGeometry: MeshSource["geometry"] = null;
  let validation = "";
  try {
    if (!source) throw new Error("Select a field source.");
    if (!source.available) throw new Error(source.reason ?? "This source is unavailable.");
    if (levelError) throw new Error(levelError);
    let geometry = source.geometry;
    if (!geometry) {
      if (!source.shape_zyx) throw new Error("Field shape is unknown.");
      const voxelUm = Number(voxel);
      const calibration = Number(sheetStep);
      const originXYZ = numbers(origin, "Origin XYZ");
      const spacingXYZ = numbers(spacing, "Spacing XYZ");
      if (!frame.trim()) throw new Error("Enter the coordinate frame.");
      if (!Number.isFinite(voxelUm) || voxelUm <= 0) throw new Error("Micrometres per world unit must be positive.");
      if (!Number.isFinite(calibration) || calibration <= 0) throw new Error("Sheet step must be positive.");
      if (originXYZ.length !== 3 || spacingXYZ.length !== 3 || spacingXYZ.some((value) => value <= 0)) {
        throw new Error("Origin and positive spacing require 3 values each.");
      }
      geometry = {
        frame: frame.trim(),
        voxel_um: voxelUm,
        origin_xyz: originXYZ,
        spacing_xyz: spacingXYZ,
        shape_zyx: source.shape_zyx,
        sheet_step: calibration,
      };
      declaredGeometry = geometry;
    }
    const parsedPitch = Number(pitchUm);
    submission = buildNativeExtractionSubmission({
      source,
      geometry,
      levels,
      extractor,
      chain,
      sheetLock,
      flattening,
      pitchUm: parsedPitch,
      ctRevisionId: ctRevisionId || undefined,
      cudssSha256: runtime.data?.runtime_identity?.cudss_sha256,
      surfaceCudaSha256: runtime.data?.runtime_identity?.surface_cuda_sha256,
      cudssAuthorized: cudssOk,
      surfaceCudaAuthorized: surfCudaOk,
      onlineFetchAuthorized: onlineFetchOk,
    });
  } catch (reason) {
    validation = (reason as Error).message;
  }

  const start = async () => {
    if (!canOperate || !submission) return;
    await submitNative({
      beforeSubmit:
        saveGeometry && declarable && declaredGeometry && source
          ? async () => {
              const { shape_zyx: _shape, ...values } = declaredGeometry;
              await api("declare_mesh_geometry_v1_projects__project_id__mesh_sources_geometry_put", {
                path: { project_id: project.id },
                body: { source_id: source.id, geometry: values },
              });
              void queryClient.invalidateQueries({ queryKey: ["mesh-sources", project.id] });
            }
          : undefined,
      fingerprint: [project.id, submission],
      submit: (idempotencyKey) => {
        const bodyObj: Record<string, unknown> = {
          operation: submission.operation,
          inputs: submission.inputs,
          recipe: submission.recipe,
          ...(submission.until ? { until: submission.until } : {}),
        };
        return apiJson<EngineRun>(
          "start_engine_run_v1_projects__project_id__engine_runs_post",
          { path: { project_id: project.id }, headers: { "Idempotency-Key": idempotencyKey } },
          JSON.stringify(bodyObj),
        );
      },
      onSuccess: (run) => {
        setActiveRunId(run.run_id);
        void recentRuns.refetch();
      },
    });
  };

  const register = async () => {
    if (!canOperate || !streamUrl.trim() || registerLock.current) return;
    registerLock.current = true;
    setRegistering(true);
    setStreamError(null);
    try {
      const result = await api<MeshSource>("register_mesh_stream_v1_projects__project_id__mesh_streams_post", {
        path: { project_id: project.id },
        body: { url: streamUrl.trim(), ...(streamName.trim() ? { name: streamName.trim() } : {}) },
      });
      if (!alive.current) return;
      setExtraSources((prev) => [result, ...prev.filter((item) => item.id !== result.id)]);
      await queryClient.invalidateQueries({ queryKey: ["mesh-sources", project.id] });
      if (!alive.current) return;
      setSearch("");
      selectSource(result.id, result);
    } catch (reason) {
      if (alive.current) setStreamError(reason);
    } finally {
      registerLock.current = false;
      if (alive.current) setRegistering(false);
    }
  };

  const hasSources = allSources.length > 0;
  const isMultiLevel = levels.length > 1;
  const isMultiLevelValidationError = Boolean(isMultiLevel && validation && validation.startsWith("Multi-level"));
  const showWSearch = windingCandidates.length > 1;
  const detectedDefaultStride = detectedW && detectedW.hi - detectedW.lo + 1 > 200 ? 5 : 1;
  const detectedMidpoint = (() => {
    if (!detectedW || detectedW.hi < detectedW.lo) return null;
    const all = Array.from(
      { length: Math.floor((detectedW.hi - detectedW.lo) / detectedDefaultStride) + 1 },
      (_, index) => detectedW.lo + index * detectedDefaultStride,
    );
    return all[Math.floor((all.length - 1) / 2)] ?? null;
  })();
  const isMidpointOnly =
    mode === "w" &&
    windings.length === 1 &&
    detectedMidpoint !== null &&
    windings[0] === detectedMidpoint &&
    (windingCandidates.length > 1 || detectedLevels.length <= 1);

  const selectDetectedMidpoint = () => {
    if (!detectedW || detectedW.hi < detectedW.lo) return;
    appliedRange.current = detectedKey;
    setWTouched(true);
    setMode("w");
    const span = detectedW.hi - detectedW.lo + 1;
    const nextStride = span > 200 ? 5 : 1;
    setWStart(String(detectedW.lo));
    setWEnd(String(detectedW.hi));
    setWStep(String(nextStride));
    setWVisibleLimit(W_PAGE_SIZE);
    const all = Array.from(
      { length: Math.floor((detectedW.hi - detectedW.lo) / nextStride) + 1 },
      (_, index) => detectedW.lo + index * nextStride,
    );
    const midpoint = all[Math.floor((all.length - 1) / 2)];
    setOmittedW(new Set(all.filter((value) => value !== midpoint)));
  };

  const selectMidpoint = () => {
    if (mode === "w" && windingCandidates.length > 0) {
      setWTouched(true);
      const midpoint = windingCandidates[Math.floor((windingCandidates.length - 1) / 2)];
      setOmittedW(new Set(windingCandidates.filter((value) => value !== midpoint)));
      return;
    }
    if (mode !== "w" && levels.length > 0) {
      const midpoint = levels[Math.floor((levels.length - 1) / 2)];
      setMode("list");
      setList(String(midpoint));
      return;
    }
    selectDetectedMidpoint();
  };

  const visibleSources = allSources.filter(
    (item) =>
      item.id === sourceId ||
      `${item.name} ${item.id} ${item.kind} ${item.reason ?? ""}`.toLowerCase().includes(search.toLowerCase()),
  );
  const wFiltered = windingCandidates.filter(
    (value) => !showWSearch || !wSearch.trim() || String(value).includes(wSearch.trim()),
  );
  const wVisible = wFiltered.slice(0, wVisibleLimit);
  const wHidden = wFiltered.slice(wVisibleLimit);
  const hiddenSelectedCount = wHidden.filter((value) => !omittedW.has(value)).length;
  const nextWBatch = Math.min(W_PAGE_SIZE, wHidden.length);

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Sprezzatura · C++"
        title="Mesh extractor"
        description="Extract meshes (OBJ) and optionally flatten them to TIFXYZ sheets using the native C++ sprezzatura worker."
        actions={
          <Button asChild>
            <Link to="/mesh-flattener">Mesh flattener</Link>
          </Button>
        }
      />

      {activeRunId ? (
        <section aria-label="Submitted extraction" className="space-y-4">
          <NativeRunMonitor
            key={`${project.id}:${activeRunId}`}
            projectId={project.id}
            runId={activeRunId}
            title="Extraction job"
            actions={(run) => {
              const flattenReady = canFlattenEngineRun(run);
              const firstMesh = sortObjProducts(run?.products)[0];
              return (
                <div className="flex flex-wrap gap-2">
                  {flattenReady ? (
                    <Button asChild>
                      <Link to={`/mesh-flattener?run=${encodeURIComponent(activeRunId)}`}>Flatten these meshes</Link>
                    </Button>
                  ) : (
                    <Button disabled title={flattenDisabledReason(run)}>
                      Flatten these meshes
                    </Button>
                  )}
                  {flattenReady && firstMesh ? (
                    <Button asChild variant="subtle">
                      <Link to={`/viewer?run=${encodeURIComponent(activeRunId)}&mesh=${encodeURIComponent(firstMesh)}`}>
                        Open in Mesh viewer
                      </Link>
                    </Button>
                  ) : null}
                  <Button asChild>
                    <Link to={`/engine?run=${encodeURIComponent(activeRunId)}`}>Open in C++ engine</Link>
                  </Button>
                </div>
              );
            }}
          />
        </section>
      ) : null}

      <SplitLayout ratio="equal">
        <div className="min-w-0 space-y-6">
          <Panel
            title="Field source"
            actions={
              <Button
                disabled={catalog.isFetching}
                onClick={() => {
                  setExtraSources([]);
                  void queryClient.invalidateQueries({ queryKey: ["mesh-sources", project.id] });
                }}
              >
                Refresh sources
              </Button>
            }
          >
            <div className="space-y-4">
              {hasSources ? (
                <>
                  <Field label="Search sources">
                    <Input
                      value={search}
                      onChange={(event) => setSearch(event.target.value)}
                      placeholder="Filter fields"
                    />
                  </Field>
                  <Field
                    label="Field source"
                    hint="Registered .npy field assets, streamed Zarr v2 fields, or completed C++ engine runs."
                  >
                    <Select
                      aria-label="Field source"
                      value={sourceId}
                      onChange={(event) => selectSource(event.target.value)}
                    >
                      <option value="">Select a field source…</option>
                      {visibleSources.map((item) => (
                        <option key={item.id} value={item.id} disabled={!item.available}>
                          {item.name} · {item.kind}
                          {item.available ? "" : " (unavailable)"}
                        </option>
                      ))}
                    </Select>
                  </Field>
                </>
              ) : null}
              {catalog.hasNextPage ? (
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
                  <span>
                    Showing {allSources.length} loaded {allSources.length === 1 ? "source" : "sources"} · more available
                  </span>
                  <Button
                    size="sm"
                    variant="subtle"
                    disabled={catalog.isFetchingNextPage}
                    onClick={() => void catalog.fetchNextPage()}
                  >
                    {catalog.isFetchingNextPage ? "Loading more…" : "Load more"}
                  </Button>
                </div>
              ) : null}
              {catalog.isPending ? <Loading label="Loading field sources" /> : null}
              {catalog.error ? (
                <ErrorNotice
                  error={catalog.error}
                  onRetry={() => void (catalog.isFetchNextPageError ? catalog.fetchNextPage() : catalog.refetch())}
                />
              ) : null}
              {catalog.data && !allSources.length ? (
                <Empty title="No compatible fields registered">
                  Run a field solve in the{" "}
                  <Link to="/engine" className="underline">
                    C++ engine
                  </Link>
                  , import a field asset in{" "}
                  <Link to="/resources" className="underline">
                    Assets
                  </Link>
                  , or register a public Zarr v2 field stream below.
                </Empty>
              ) : null}
              {source ? (
                <KeyValue
                  rows={[
                    ["Source", source.id],
                    ["Format", source.kind],
                    ["Shape (ZYX)", source.shape_zyx ? source.shape_zyx.join(" × ") : "Unknown"],
                    ["Frame", source.geometry?.frame ?? "Required below"],
                  ]}
                />
              ) : null}
              <Disclosure summary="Register Zarr stream" variant="bordered" contentClassName="space-y-3">
                <Field label="Public stream URL">
                  <Input
                    value={streamUrl}
                    onChange={(event) => setStreamUrl(event.target.value)}
                    placeholder="https://…/field.zarr"
                  />
                </Field>
                <Field label="Stream name (optional)">
                  <Input
                    value={streamName}
                    onChange={(event) => setStreamName(event.target.value)}
                    placeholder="Public field"
                  />
                </Field>
                <Button disabled={!canOperate || !streamUrl.trim() || registering} onClick={() => void register()}>
                  {registering ? "Registering…" : "Register stream"}
                </Button>
                {streamError ? <ErrorNotice error={streamError} onRetry={() => void register()} /> : null}
              </Disclosure>
            </div>
          </Panel>

          <Panel
            title="CT volume"
            actions={
              isMultiLevel && !singleLevelOnly && !ctRevisionId ? (
                <Badge tone="warn">Required for multi-layer</Badge>
              ) : undefined
            }
          >
            <div className="space-y-3">
              <OptionalCtVolumeField
                label="CT volume"
                hint={
                  isMultiLevel
                    ? "Required when extracting more than one W layer."
                    : "Optional: attach a registered CT asset to render TIFXYZ texture layers or run multi-level sheets."
                }
                ariaLabel="CT volume"
                emptyOptionLabel="None (mesh / UV only)"
                value={ctRevisionId}
                onChange={setCtRevisionId}
                assets={ctAssets}
                error={resources.error}
                onRetry={() => void resources.refetch()}
              />
            </div>
          </Panel>

          <Panel title="Geometry">
            {!source ? (
              <p className="text-sm text-muted-foreground">
                Select a field source to view its geometry or declare missing grid metadata.
              </p>
            ) : source.geometry ? (
              <KeyValue
                rows={[
                  ["Coordinate frame", source.geometry.frame],
                  ["Micrometres per world unit", String(source.geometry.voxel_um)],
                  ["Origin XYZ", source.geometry.origin_xyz.join(", ")],
                  ["Spacing XYZ", source.geometry.spacing_xyz.join(", ")],
                  ["Sheet step", String(source.geometry.sheet_step)],
                ]}
              />
            ) : (
              <div className="space-y-3">
                <div className="grid gap-3 sm:grid-cols-2">
                  <Field label="Coordinate frame">
                    <Input value={frame} onChange={(e) => setFrame(e.target.value)} placeholder="scroll/ct-frame" />
                  </Field>
                  <Field label="Micrometres per world unit">
                    <Input value={voxel} onChange={(e) => setVoxel(e.target.value)} placeholder="8.64" />
                  </Field>
                  <Field label="Origin XYZ">
                    <Input value={origin} onChange={(e) => setOrigin(e.target.value)} placeholder="0,0,0" />
                  </Field>
                  <Field label="Spacing XYZ">
                    <Input value={spacing} onChange={(e) => setSpacing(e.target.value)} placeholder="8.64,8.64,8.64" />
                  </Field>
                  <Field label="Sheet step">
                    <Input value={sheetStep} onChange={(e) => setSheetStep(e.target.value)} placeholder="1" />
                  </Field>
                </div>
                {declarable ? (
                  <label className="flex items-center gap-2 text-xs text-muted-foreground">
                    <input type="checkbox" checked={saveGeometry} onChange={(e) => setSaveGeometry(e.target.checked)} />
                    Save this geometry on the field asset so future extractions prefill it.
                  </label>
                ) : null}
              </div>
            )}
          </Panel>
        </div>

        <div className="min-w-0 space-y-6">
          <Panel title="Which layers?">
            <div className="space-y-4">
              {fieldRange.isFetching ? <Loading label="Scanning field range" /> : null}
              {fieldRange.error ? (
                <ErrorNotice error={fieldRange.error} onRetry={() => void fieldRange.refetch()} />
              ) : null}
              {detectedW && detectedW.hi >= detectedW.lo ? (
                <div className="space-y-2">
                  <p className="text-xs text-muted-foreground">
                    Detected W {detectedW.lo} … W {detectedW.hi} ({detectedLevels.length} layers)
                  </p>
                  <div role="group" aria-label="Layer sampling" className="flex flex-wrap items-center gap-2">
                    <Button
                      size="sm"
                      variant={isMidpointOnly ? "primary" : "subtle"}
                      aria-pressed={isMidpointOnly}
                      onClick={selectDetectedMidpoint}
                    >
                      Midpoint only
                    </Button>
                    {[1, 2, 5, 10].map((step) => {
                      const count = countFor(step);
                      const disabled = singleLevelOnly && count > 1;
                      const active =
                        !isMidpointOnly &&
                        mode === "w" &&
                        wStart === String(detectedW.lo) &&
                        wEnd === String(detectedW.hi) &&
                        stride === step &&
                        windings.length === windingCandidates.length;
                      return (
                        <Button
                          key={step}
                          size="sm"
                          variant={active ? "primary" : "subtle"}
                          aria-pressed={active}
                          disabled={disabled}
                          onClick={() => applyStride(step)}
                        >
                          Every {step} ({count})
                        </Button>
                      );
                    })}
                  </div>
                  {singleLevelOnly ? (
                    <p className="text-xs text-muted-foreground">
                      {source?.kind === "zarr"
                        ? "Streamed Zarr fields extract one level per run. Multi-layer presets are disabled."
                        : "Sheet-lock to CT (extract-sheet) extracts one level per run. Multi-layer presets are disabled."}
                    </p>
                  ) : detectedLevels.length > 1 && (!chain || !ctRevisionId) ? (
                    <p className="text-xs text-muted-foreground">
                      Multi-layer presets require enabling flattening and selecting a CT volume.
                    </p>
                  ) : null}
                </div>
              ) : null}

              <Field label="Level entry">
                <Select aria-label="Level entry" value={mode} onChange={(e) => setMode(e.target.value)}>
                  <option value="w">W winding levels</option>
                  <option value="list">Raw phi list</option>
                  <option value="range">Raw phi range</option>
                </Select>
              </Field>

              {mode === "w" ? (
                <div className="space-y-3">
                  <div className="grid gap-3 sm:grid-cols-3">
                    <Field label="W start">
                      <Input
                        aria-label="W start"
                        value={wStart}
                        onChange={(e) => {
                          setWTouched(true);
                          setWStart(e.target.value);
                        }}
                      />
                    </Field>
                    <Field label="W end">
                      <Input
                        aria-label="W end"
                        value={wEnd}
                        onChange={(e) => {
                          setWTouched(true);
                          setWEnd(e.target.value);
                        }}
                      />
                    </Field>
                    <Field label="W step">
                      <Input
                        aria-label="W step"
                        value={wStep}
                        onChange={(e) => {
                          setWTouched(true);
                          setWStep(e.target.value);
                        }}
                      />
                    </Field>
                  </div>
                  <Disclosure
                    open={showCustom}
                    onOpenChange={setShowCustom}
                    summary={`${windings.length} W ${windings.length === 1 ? "level" : "levels"} selected`}
                    variant="subtle"
                    contentClassName="space-y-2"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <Button
                        size="sm"
                        variant="subtle"
                        disabled={windingCandidates.length === 0}
                        onClick={selectMidpoint}
                      >
                        Midpoint only
                      </Button>
                      <Button
                        size="sm"
                        variant="subtle"
                        disabled={
                          windingCandidates.length === 0 ||
                          (singleLevelOnly && windingCandidates.length > 1) ||
                          windings.length === windingCandidates.length
                        }
                        onClick={() => {
                          setWTouched(true);
                          setOmittedW(new Set());
                        }}
                      >
                        Select all
                      </Button>
                      <Button
                        size="sm"
                        variant="subtle"
                        disabled={windings.length === 0}
                        onClick={() => {
                          setWTouched(true);
                          setOmittedW(new Set(windingCandidates));
                        }}
                      >
                        Clear
                      </Button>
                    </div>
                    {showWSearch ? (
                      <Field label="Search W">
                        <Input
                          aria-label="Search W levels"
                          value={wSearch}
                          onChange={(e) => {
                            setWSearch(e.target.value);
                            setWVisibleLimit(W_PAGE_SIZE);
                          }}
                          placeholder="Filter W"
                        />
                      </Field>
                    ) : null}
                    <div className="max-h-40 overflow-auto rounded border border-border p-2">
                      <ul className="flex flex-wrap gap-2" aria-label="Winding levels">
                        {wVisible.map((value) => {
                          const checked = !omittedW.has(value);
                          return (
                            <li key={value}>
                              <label className="flex min-h-6 min-w-6 cursor-pointer items-center gap-1.5 rounded px-1.5 py-0.5 font-mono text-xs">
                                <input
                                  type="checkbox"
                                  checked={checked}
                                  onChange={() => {
                                    setWTouched(true);
                                    setOmittedW((prev) => {
                                      const next = new Set(prev);
                                      if (next.has(value)) next.delete(value);
                                      else next.add(value);
                                      return next;
                                    });
                                  }}
                                />
                                {value}
                              </label>
                            </li>
                          );
                        })}
                      </ul>
                    </div>
                    {wHidden.length > 0 ? (
                      <div
                        role="status"
                        className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-background/60 px-2.5 py-1.5 text-xs text-muted-foreground"
                      >
                        <span>
                          Showing {wVisible.length} of {wFiltered.length} matching W levels ·{" "}
                          {hiddenSelectedCount > 0
                            ? `${hiddenSelectedCount} hidden ${hiddenSelectedCount === 1 ? "level remains" : "levels remain"} selected`
                            : "0 hidden levels selected"}
                        </span>
                        <div className="flex shrink-0 items-center gap-1.5">
                          <Button
                            size="sm"
                            variant="subtle"
                            onClick={() => setWVisibleLimit((prev) => prev + W_PAGE_SIZE)}
                          >
                            Show {nextWBatch} more
                          </Button>
                          {hiddenSelectedCount > 0 ? (
                            <Button
                              size="sm"
                              variant="subtle"
                              onClick={() => {
                                setWTouched(true);
                                setOmittedW((prev) => {
                                  const next = new Set(prev);
                                  for (const value of wHidden) next.add(value);
                                  return next;
                                });
                              }}
                            >
                              Deselect hidden
                            </Button>
                          ) : null}
                        </div>
                      </div>
                    ) : null}
                  </Disclosure>
                </div>
              ) : mode === "list" ? (
                <Field label="Raw phi levels" hint="Comma or whitespace separated; 1–4096 finite, distinct values.">
                  <Input aria-label="Raw phi levels" value={list} onChange={(e) => setList(e.target.value)} />
                </Field>
              ) : (
                <div className="grid gap-3 sm:grid-cols-3">
                  <Field label="Range start">
                    <Input value={rangeStart} onChange={(e) => setRangeStart(e.target.value)} />
                  </Field>
                  <Field label="Range end">
                    <Input value={rangeEnd} onChange={(e) => setRangeEnd(e.target.value)} />
                  </Field>
                  <Field label="Range step">
                    <Input value={rangeStep} onChange={(e) => setRangeStep(e.target.value)} />
                  </Field>
                </div>
              )}
              {levelError ? (
                <InlineNotice as="p" tone="error" className="text-xs text-amber-200">
                  {levelError}
                </InlineNotice>
              ) : null}
            </div>
          </Panel>

          <Panel title="C++ Engine & Flattening">
            <div className="space-y-4">
              <Field label="Surface extractor">
                <Select
                  aria-label="Surface extractor"
                  value={extractor}
                  onChange={(e) => setExtractor(e.target.value as NativeExtractorMode)}
                >
                  <option value="surface-nets">Dual Surface Nets (C++)</option>
                  <option value="tetra">Tetrahedral isosurface (C++)</option>
                </Select>
              </Field>
              <label className="flex items-start gap-2 text-sm">
                <input
                  type="checkbox"
                  className="mt-1"
                  checked={chain}
                  onChange={(event) => setChain(event.target.checked)}
                />
                <span>
                  <span className="font-medium">Continue with flattening and CT render</span>
                  <span className="mt-0.5 block text-xs text-muted-foreground">
                    Runs mesh, flatten{ctRevisionId ? ", and render" : ""} directly in C++ sprezzatura. Or flatten later
                    in the{" "}
                    <Link to="/mesh-flattener" className="underline">
                      Mesh flattener
                    </Link>
                    .
                  </span>
                </span>
              </label>
              <label className="flex items-start gap-2 text-sm">
                <input
                  type="checkbox"
                  className="mt-1"
                  checked={sheetLock}
                  onChange={(event) => {
                    const checked = event.target.checked;
                    setSheetLock(checked);
                    if (checked) setFlattening("fibre-slim");
                  }}
                />
                <span>
                  <span className="font-medium">Sheet-lock to CT (extract-sheet)</span>
                  <span className="mt-0.5 block text-xs text-muted-foreground">
                    Uses native C++ <code>extract-sheet</code> with single-level <code>fibre-slim</code> (required for
                    streamed Zarr fields).
                  </span>
                </span>
              </label>
              {levels.length > 1 && (!chain || !ctRevisionId) && !singleLevelOnly ? (
                <div className="space-y-2 rounded-md border border-amber-500/20 bg-amber-500/5 px-3 py-2 text-xs leading-relaxed text-amber-300/90">
                  <p>
                    Multi-level extraction requires enabling flattening and selecting a CT volume, or selecting a single
                    W level.
                  </p>
                  <div className="flex flex-wrap items-center gap-2">
                    {!chain ? (
                      <Button size="sm" variant="subtle" onClick={() => setChain(true)}>
                        Enable flattening
                      </Button>
                    ) : null}
                    <Button size="sm" variant="subtle" onClick={selectMidpoint}>
                      Reset to midpoint
                    </Button>
                  </div>
                </div>
              ) : null}
              {chain || sheetLock || source?.kind === "zarr" ? (
                <FlatteningControls
                  flattening={flattening}
                  onFlatteningChange={setFlattening}
                  pitchUm={pitchUm}
                  onPitchUmChange={setPitchUm}
                  cudaAllowed={cudssOk || surfCudaOk}
                  lockedFibreSlim={sheetLock || source?.kind === "zarr"}
                />
              ) : null}
            </div>
          </Panel>

          <Panel title="Launch">
            <div className="space-y-4">
              {!canOperate ? (
                <p className="text-sm text-muted-foreground">
                  Read-only · requires operator or admin role to start extraction.
                </p>
              ) : null}
              {validation ? (
                <div className="space-y-2">
                  <p role="status" className="text-sm text-amber-200">
                    {validation}
                  </p>
                  {isMultiLevelValidationError ? (
                    <div className="flex flex-wrap items-center gap-2">
                      {!singleLevelOnly && !chain ? (
                        <Button size="sm" variant="subtle" onClick={() => setChain(true)}>
                          Enable flattening
                        </Button>
                      ) : null}
                      <Button size="sm" variant="subtle" onClick={selectMidpoint}>
                        Reset to midpoint
                      </Button>
                    </div>
                  ) : null}
                </div>
              ) : submission ? (
                <KeyValue
                  rows={[
                    ["C++ operation", submission.operation],
                    ["Levels", levels.length <= 6 ? levels.join(", ") : `${levels.length} levels`],
                    ["Stop after", submission.until ?? "Full route"],
                  ]}
                />
              ) : null}
              <Button variant="primary" disabled={!canOperate || !submission || starting} onClick={() => void start()}>
                {starting ? "Starting…" : "Start C++ extraction"}
              </Button>
              {error ? <ErrorNotice error={error} onRetry={() => void start()} /> : null}
            </div>
          </Panel>
        </div>
      </SplitLayout>

      {recentRuns.error || extractionRuns.length > 0 ? (
        <Panel title="Recent C++ extractions">
          <div className="space-y-3">
            {recentRuns.error ? (
              <ErrorNotice error={recentRuns.error} onRetry={() => void recentRuns.refetch()} />
            ) : null}
            {extractionRuns.length > 0 ? (
              <div className="space-y-2">
                {extractionRuns.map((r) => {
                  const flattenReady = canFlattenEngineRun(r);
                  const isActive = ["QUEUED", "RUNNING", "STOP_REQUESTED"].includes(r.status);
                  return (
                    <div key={r.run_id} className="flex flex-wrap items-center justify-between gap-2 text-sm">
                      <button
                        type="button"
                        className="underline"
                        onClick={() => {
                          setActiveRunId(r.run_id);
                          window.scrollTo({ top: 0, behavior: "smooth" });
                        }}
                      >
                        {r.command} · {r.run_id}
                      </button>
                      <div className="flex items-center gap-2">
                        <Badge tone={r.status === "SUCCEEDED" ? "good" : r.status === "RUNNING" ? "info" : "neutral"}>
                          {r.status}
                        </Badge>
                        {flattenReady ? (
                          <>
                            <Link
                              className="text-xs underline"
                              to={`/mesh-flattener?run=${encodeURIComponent(r.run_id)}`}
                            >
                              Flatten
                            </Link>
                            <Link className="text-xs underline" to={`/viewer?run=${encodeURIComponent(r.run_id)}`}>
                              Viewer
                            </Link>
                          </>
                        ) : isActive ? (
                          <span className="text-xs text-muted-foreground" title={flattenDisabledReason(r)}>
                            Waiting…
                          </span>
                        ) : null}
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : null}
          </div>
        </Panel>
      ) : null}
    </div>
  );
}
