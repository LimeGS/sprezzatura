import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, apiBlob, downloadBlob } from "../api/client";
import { newIdempotencyKey } from "../api/idempotency";
import type { Attempt, Logs, MeshFieldRange, MeshSource, Plan, Run, RunOutputFile, RunOutputs } from "../api/types";
import { RunMonitor } from "../components/RunMonitor";
import { Link } from "../router";
import {
  Badge,
  Button,
  Empty,
  ErrorNotice,
  Field,
  Input,
  KeyValue,
  Loading,
  PageHeader,
  Panel,
  Select,
  formatBytes,
  formatDate,
  stateTone,
  useProject,
} from "../ui";

function numbers(raw: string, label = "Values"): number[] {
  if (!raw.trim() || raw.split(",").some((part) => !part.trim()))
    throw new Error(`${label}: enter finite numbers; blank entries are not allowed.`);
  const values = raw
    .trim()
    .split(/[,\s]+/)
    .map(Number);
  if (values.some((value) => !Number.isFinite(value))) throw new Error(`${label}: all values must be finite numbers.`);
  return values;
}

function levelsFor(mode: string, list: string, start: string, end: string, step: string): number[] {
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

function windingsFor(start: string, end: string, step: string): number[] {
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

function spread(values: number[], count = 10): number[] {
  if (values.length <= count) return values;
  const picks = new Set<number>();
  for (let index = 0; index < count; index++)
    picks.add(values[Math.round((index * (values.length - 1)) / (count - 1))]);
  return [...picks];
}

const EXECUTION_DEFAULTS = {
  tile: "128",
  level_batch: "4",
  cache_bytes: "0",
  mesh_bytes: "536870912",
  reserve_bytes: "0",
};
const EXECUTION_LABELS: Record<keyof typeof EXECUTION_DEFAULTS, string> = {
  tile: "Tile size",
  level_batch: "Level batch",
  cache_bytes: "Field cache bytes",
  mesh_bytes: "Mesh memory bytes",
  reserve_bytes: "Disk reserve bytes",
};
type MeshRequest = { recipe_id: string; input_revisions: Record<string, string>; parameters: Record<string, unknown> };
type Admission = { plan: Plan; request: MeshRequest; fingerprint: string; key: string; name: string };

function expiresAt(plan: Plan): number {
  return Date.parse(/[Zz]|[+-]\d\d:\d\d$/.test(plan.expires_at) ? plan.expires_at : `${plan.expires_at}Z`);
}

export function MeshExtractorScreen() {
  const { project, role } = useProject();
  const canOperate = role === "operator" || role === "admin";
  const [search, setSearch] = useState("");
  const [sourceId, setSourceId] = useState("");
  const [mode, setMode] = useState("w");
  const [wStart, setWStart] = useState("0");
  const [wEnd, setWEnd] = useState("0");
  const [wStep, setWStep] = useState("1");
  const [wSearch, setWSearch] = useState("");
  const [showCustom, setShowCustom] = useState(true);
  const [chain, setChain] = useState(false);
  const [solver, setSolver] = useState("native");
  const [scope, setScope] = useState("sheet");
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
  const [support, setSupport] = useState("stored");
  const [saveGeometry, setSaveGeometry] = useState(true);
  const [ack, setAck] = useState(false);
  const [execution, setExecution] = useState(EXECUTION_DEFAULTS);
  const [streamUrl, setStreamUrl] = useState("");
  const [streamName, setStreamName] = useState("");
  const [registering, setRegistering] = useState(false);
  const [checking, setChecking] = useState(false);
  const [starting, setStarting] = useState(false);
  const [admission, setAdmission] = useState<Admission | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [streamError, setStreamError] = useState<unknown>(null);
  const [job, setJob] = useState<{ run: Run; levels: number[]; chained: boolean } | null>(null);
  const alive = useRef(true);
  const generation = useRef(0);
  const preflightController = useRef<AbortController | null>(null);
  const submitLock = useRef(false);
  const registerLock = useRef(false);

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
      generation.current += 1;
      preflightController.current?.abort();
    };
  }, []);

  const catalog = useQuery({
    queryKey: ["mesh-sources", project.id],
    queryFn: async ({ signal }) => {
      const sources: MeshSource[] = [];
      const seen = new Set<string>();
      let cursor: string | null = null;
      do {
        const page: { sources: MeshSource[]; next_cursor: string | null } = await api(
          "list_mesh_sources_v1_projects__project_id__mesh_sources_get",
          { path: { project_id: project.id }, query: { cursor }, signal },
        );
        sources.push(...page.sources);
        cursor = page.next_cursor;
        if (cursor && seen.has(cursor)) throw new Error("Source pagination repeated a cursor. Refresh the catalog.");
        if (cursor) seen.add(cursor);
      } while (cursor);
      return sources;
    },
    staleTime: 0,
    gcTime: 0,
  });
  const source = catalog.data?.find((item) => item.id === sourceId);
  // A bare .npy field asset with no geometry: what the user declares can be saved with it.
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
      ? // Exact field limits are empty surfaces; offer the interior levels only.
        {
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
    const span = detectedW.hi - detectedW.lo + 1;
    // Large stacks default to every 5th layer; every layer stays one step away.
    const stride = span > 200 ? 5 : 1;
    setWStart(String(detectedW.lo));
    setWEnd(String(detectedW.hi));
    setWStep(String(stride));
    const all = Array.from(
      { length: Math.floor((detectedW.hi - detectedW.lo) / stride) + 1 },
      (_, index) => detectedW.lo + index * stride,
    );
    const picks = new Set(all.length <= 128 ? all : spread(all));
    setOmittedW(new Set(all.filter((value) => !picks.has(value))));
  };
  useEffect(() => {
    if (!detectedW || detectedW.hi < detectedW.lo || appliedRange.current === detectedKey || wTouched) return;
    applyDetected();
  }, [detectedKey, wTouched]); // eslint-disable-line react-hooks/exhaustive-deps
  const detectedLevels = detectedW
    ? Array.from({ length: detectedW.hi - detectedW.lo + 1 }, (_, index) => detectedW.lo + index)
    : [];
  const stride = Number(wStep);
  const countFor = (step: number) => (detectedW ? Math.floor((detectedW.hi - detectedW.lo) / step) + 1 : 0);
  const applyStride = (step: number) => {
    if (!detectedW || detectedW.hi < detectedW.lo) return;
    appliedRange.current = detectedKey;
    setWTouched(true);
    setMode("w");
    setWStart(String(detectedW.lo));
    setWEnd(String(detectedW.hi));
    setWStep(String(step));
    setOmittedW(new Set());
  };
  const fingerprint = JSON.stringify({
    project: project.id,
    source,
    mode,
    wStart,
    wEnd,
    wStep,
    omittedW: [...omittedW].sort(),
    list,
    rangeStart,
    rangeEnd,
    rangeStep,
    frame,
    voxel,
    origin,
    spacing,
    sheetStep,
    support,
    ack,
    execution,
    chain,
    solver,
    scope,
  });
  const currentFingerprint = useRef(fingerprint);
  currentFingerprint.current = fingerprint;

  const invalidate = () => {
    generation.current += 1;
    preflightController.current?.abort();
    setAdmission(null);
    setChecking(false);
    setError(null);
  };
  const selectSource = (id: string) => {
    invalidate();
    setSourceId(id);
    setAck(false);
    setSupport("stored");
    setFrame("");
    setVoxel("");
    setOrigin("0,0,0");
    setSpacing("");
    setSheetStep("1");
    setOmittedW(new Set());
    setWTouched(false);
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
      if (!levels.every(Number.isFinite) || new Set(levels).size !== levels.length) {
        throw new Error("Request between 1 and 4096 finite, distinct levels.");
      }
    } else {
      levels = levelsFor(mode, list, rangeStart, rangeEnd, rangeStep);
    }
  } catch (reason) {
    levelError = (reason as Error).message;
  }
  const rawLevel = (value: number) => Number((value * sheetStepValue).toFixed(6));
  const visibleW = windingCandidates.filter((value) => String(value).includes(wSearch.trim())).slice(0, 200);
  let request: MeshRequest | null = null;
  let validation = "";
  try {
    if (!source?.available) throw new Error(source?.reason || "Select an available field source.");
    if (catalog.error || catalog.isFetching) throw new Error("Wait for the current source catalog.");
    if (levelError) throw new Error(levelError);
    if (source.diagnostic && !ack) throw new Error("Acknowledge this diagnostic source before preflight.");
    let geometry: Record<string, unknown> = source.geometry ?? {};
    if (!source.geometry) {
      // This source declares no geometry: the Geometry panel above must supply it.
      const originXYZ = numbers(origin, "Geometry · Origin XYZ"),
        spacingXYZ = numbers(spacing, "Geometry · Spacing XYZ");
      const voxelUm = Number(voxel),
        calibration = Number(sheetStep);
      if (
        !frame.trim() ||
        !voxel.trim() ||
        !Number.isFinite(voxelUm) ||
        voxelUm <= 0 ||
        originXYZ.length !== 3 ||
        spacingXYZ.length !== 3 ||
        spacingXYZ.some((value) => value <= 0) ||
        !sheetStep.trim() ||
        !Number.isFinite(calibration) ||
        calibration <= 0
      ) {
        throw new Error(
          "Geometry: declare a coordinate frame, positive micrometres per world unit, three positive spacing XYZ values and a positive sheet step, with finite origin XYZ.",
        );
      }
      if (
        !source.shape_zyx ||
        source.shape_zyx.length !== 3 ||
        source.shape_zyx.some((value) => !Number.isSafeInteger(value) || value <= 0)
      ) {
        throw new Error("Source dimensions are unavailable. Register a source with its actual ZYX shape.");
      }
      geometry = {
        frame: frame.trim(),
        voxel_um: voxelUm,
        origin_xyz: originXYZ,
        spacing_xyz: spacingXYZ,
        shape_zyx: source.shape_zyx,
        sheet_step: calibration,
      };
    }
    const budgets: Record<string, number> = {};
    for (const key of Object.keys(execution) as Array<keyof typeof execution>) {
      const value = Number(execution[key]);
      if (
        !execution[key].trim() ||
        !Number.isSafeInteger(value) ||
        value < (key === "tile" || key === "level_batch" ? 1 : 0)
      ) {
        throw new Error(
          `${EXECUTION_LABELS[key]} must be a ${key === "tile" || key === "level_batch" ? "positive" : "nonnegative"} integer.`,
        );
      }
      budgets[key] = value;
    }
    if (support === "observed" && source.kind !== "chunks")
      throw new Error("Observed-only support is unavailable for this source.");
    request = {
      recipe_id: "prepared.field.mesh",
      input_revisions: {},
      parameters: {
        source_id: source.id,
        levels,
        geometry,
        support_policy: support,
        execution: budgets,
        diagnostic_ack: ack,
        ...(chain ? { followups: { flatten: true, solver, scope: solver === "native" ? "sheet" : scope } } : {}),
      },
    };
  } catch (reason) {
    validation = (reason as Error).message;
  }

  const currentPlan = admission?.fingerprint === fingerprint ? admission : null;
  const ready = Boolean(
    currentPlan &&
    currentPlan.plan.state === "READY" &&
    currentPlan.plan.preflight.ok &&
    !currentPlan.plan.preflight.errors.length &&
    expiresAt(currentPlan.plan) > Date.now(),
  );
  useEffect(() => {
    if (!admission) return;
    const timeout = window.setTimeout(
      () => setAdmission(null),
      Math.max(0, Math.min(expiresAt(admission.plan) - Date.now(), 2_147_483_647)),
    );
    return () => window.clearTimeout(timeout);
  }, [admission]);

  const check = async () => {
    if (!canOperate || !request || checking || starting) return;
    invalidate();
    const token = generation.current;
    const controller = new AbortController();
    preflightController.current = controller;
    setChecking(true);
    try {
      const declared = request.parameters.geometry as Record<string, unknown> | undefined;
      if (saveGeometry && declarable && declared) {
        // Asked once: the field asset keeps this geometry and later extractions prefill it.
        const { shape_zyx: _shape, ...values } = declared;
        await api("declare_mesh_geometry_v1_projects__project_id__mesh_sources_geometry_put", {
          path: { project_id: project.id },
          body: { source_id: source?.id, geometry: values },
          signal: controller.signal,
        });
        void catalog.refetch();
      }
      const plan = await api<Plan>("create_plan_v1_projects__project_id__plans_post", {
        path: { project_id: project.id },
        body: request,
        signal: controller.signal,
      });
      if (alive.current && token === generation.current && currentFingerprint.current === fingerprint) {
        const key = newIdempotencyKey();
        const name = `Mesh extraction · ${source?.name ?? "field"}`.slice(0, 159) + ` · ${key}`;
        setAdmission({ plan, request, fingerprint, key, name });
      }
    } catch (reason) {
      if (alive.current && token === generation.current) setError(reason);
    } finally {
      if (alive.current && token === generation.current) setChecking(false);
    }
  };
  const start = async () => {
    if (!canOperate || !request || !ready || !currentPlan || submitLock.current || checking) return;
    submitLock.current = true;
    setStarting(true);
    setError(null);
    try {
      const run = await api<Run>("create_run_v1_projects__project_id__runs_post", {
        path: { project_id: project.id },
        headers: { "Idempotency-Key": currentPlan.key },
        body: { ...currentPlan.request, name: currentPlan.name, plan_id: currentPlan.plan.id },
      });
      if (alive.current) {
        setJob({
          run,
          levels: currentPlan.request.parameters.levels as number[],
          chained: Boolean(currentPlan.request.parameters.followups),
        });
        window.scrollTo({ top: 0, behavior: "smooth" });
        setAdmission(null);
      }
    } catch (reason) {
      if (alive.current) setError(reason);
    } finally {
      submitLock.current = false;
      if (alive.current) setStarting(false);
    }
  };
  const register = async () => {
    if (!canOperate || !streamUrl.trim() || registerLock.current) return;
    registerLock.current = true;
    setRegistering(true);
    setStreamError(null);
    invalidate();
    try {
      const result = await api<MeshSource>("register_mesh_stream_v1_projects__project_id__mesh_streams_post", {
        path: { project_id: project.id },
        body: { url: streamUrl.trim(), ...(streamName.trim() ? { name: streamName.trim() } : {}) },
      });
      if (!alive.current) return;
      const refreshed = await catalog.refetch();
      if (!alive.current) return;
      if (refreshed.error) throw refreshed.error;
      if (!refreshed.data?.some((item) => item.id === result.id))
        throw new Error("Registered source is not in the current catalog. Refresh sources.");
      setSearch("");
      selectSource(result.id);
    } catch (reason) {
      if (alive.current) setStreamError(reason);
    } finally {
      registerLock.current = false;
      if (alive.current) setRegistering(false);
    }
  };
  const visibleSources = (catalog.data ?? []).filter(
    (item) =>
      item.id === sourceId ||
      `${item.name} ${item.id} ${item.kind} ${item.reason ?? ""}`.toLowerCase().includes(search.toLowerCase()),
  );

  return (
    <div className="space-y-6">
      <PageHeader
        title="Mesh extractor"
        description="Extract meshes from a saved field without constructing another field. Choose winding levels W, converted to raw phi as W × sheet step."
        actions={
          <Button asChild>
            <Link to="/resources">Assets</Link>
          </Button>
        }
      />
      {job ? (
        <MeshJob
          key={job.run.id}
          projectId={project.id}
          submitted={job.run}
          levels={job.levels}
          chained={job.chained}
        />
      ) : null}
      <div className="grid gap-6 xl:grid-cols-2" onChange={invalidate}>
        <div className="min-w-0 space-y-6">
          <Panel
            title="Field source"
            actions={
              <Button
                disabled={catalog.isFetching}
                onClick={() => {
                  invalidate();
                  void catalog.refetch();
                }}
              >
                Refresh sources
              </Button>
            }
          >
            <div className="space-y-4">
              <Field label="Search sources">
                <Input value={search} onChange={(event) => setSearch(event.target.value)} />
              </Field>
              <Field
                label="Field source"
                hint="Registered revisions and stable saved checkpoints; every catalog page is searched."
              >
                <Select
                  aria-label="Field source"
                  value={sourceId}
                  onChange={(event) => selectSource(event.target.value)}
                >
                  <option value="">Select a field…</option>
                  {visibleSources.map((item) => (
                    <option key={item.id} value={item.id} disabled={!item.available}>
                      {item.name} · {item.kind}
                      {item.diagnostic ? " · diagnostic" : ""}
                      {item.available ? "" : ` · ${item.reason ?? "Unavailable"}`}
                    </option>
                  ))}
                </Select>
              </Field>
              {catalog.isPending ? <Loading label="Loading field sources" /> : null}
              {catalog.error ? (
                <ErrorNotice
                  error={catalog.error}
                  onRetry={() => {
                    invalidate();
                    void catalog.refetch();
                  }}
                />
              ) : null}
              {catalog.data?.length === 0 ? (
                <Empty title="No compatible fields registered">
                  Register a field through Assets or add a public Zarr v2 stream below.
                </Empty>
              ) : null}
              {source ? (
                <p className="break-all text-xs text-muted-foreground">
                  Pinned source: {source.id} · {source.kind} · shape ZYX:{" "}
                  {(source.shape_zyx ?? source.geometry?.shape_zyx)?.join(" × ") ?? "unavailable"}
                </p>
              ) : null}
              {source?.diagnostic ? (
                <div className="space-y-3 rounded-md border border-amber-400/30 p-3 text-sm text-amber-200">
                  <p>
                    Diagnostic source: stopped, nonconverged or unverified. Mesh extraction does not establish
                    convergence, physical sheet identity or publication readiness.
                  </p>
                  <label className="flex items-start gap-2">
                    <input
                      type="checkbox"
                      className="mt-1"
                      checked={ack}
                      onChange={(event) => setAck(event.target.checked)}
                    />
                    I acknowledge this source is diagnostic
                  </label>
                </div>
              ) : null}
              <details>
                <summary className="cursor-pointer text-sm font-medium">Register Zarr v2 stream</summary>
                <div className="mt-4 space-y-4">
                  <p className="text-xs text-muted-foreground">
                    Public Hugging Face dataset or supported versioned HTTPS URL. Registration pins bounded metadata
                    only, never copies the volume. No tokens or credentials in URLs.
                  </p>
                  <Field label="Public stream URL">
                    <Input type="url" value={streamUrl} onChange={(event) => setStreamUrl(event.target.value)} />
                  </Field>
                  <Field label="Stream name (optional)">
                    <Input value={streamName} onChange={(event) => setStreamName(event.target.value)} />
                  </Field>
                  <Button disabled={!canOperate || registering || !streamUrl.trim()} onClick={() => void register()}>
                    {registering ? "Registering…" : "Register stream"}
                  </Button>
                  {streamError ? <ErrorNotice error={streamError} /> : null}
                </div>
              </details>
            </div>
          </Panel>
          <Panel title="Geometry">
            {source?.geometry ? (
              <div className="space-y-4">
                <KeyValue
                  rows={[
                    ["Coordinate frame", source.geometry.frame],
                    ["Micrometres per world unit", source.geometry.voxel_um],
                    ["Origin XYZ", source.geometry.origin_xyz.join(", ")],
                    ["Spacing XYZ", source.geometry.spacing_xyz.join(", ")],
                    ["Shape ZYX", source.geometry.shape_zyx.join(", ")],
                    ["Sheet step", source.geometry.sheet_step],
                  ]}
                />
                <p className="text-xs text-muted-foreground">
                  Read-only producer geometry, in its original frame/world units. Spacing is not multiplied by voxel_um.
                  Calibration does not rescale raw phi levels.
                </p>
              </div>
            ) : source ? (
              <div className="grid gap-4 sm:grid-cols-2">
                <p className="text-sm text-amber-200 sm:col-span-2">
                  Geometry is unknown. Declare coordinates explicitly; source shape ZYX is{" "}
                  {source.shape_zyx?.join(", ") ?? "unavailable"}.
                </p>
                <Field label="Coordinate frame">
                  <Input value={frame} onChange={(event) => setFrame(event.target.value)} />
                </Field>
                <Field label="Micrometres per world unit">
                  <Input value={voxel} onChange={(event) => setVoxel(event.target.value)} />
                </Field>
                <Field label="Origin XYZ">
                  <Input value={origin} onChange={(event) => setOrigin(event.target.value)} />
                </Field>
                <Field label="Spacing XYZ">
                  <Input value={spacing} onChange={(event) => setSpacing(event.target.value)} />
                </Field>
                <Field label="Sheet step">
                  <Input value={sheetStep} onChange={(event) => setSheetStep(event.target.value)} />
                </Field>
                {declarable ? (
                  <label className="flex items-start gap-2 text-sm sm:col-span-2">
                    <input
                      type="checkbox"
                      className="mt-1"
                      checked={saveGeometry}
                      onChange={(event) => setSaveGeometry(event.target.checked)}
                    />
                    <span>
                      Save this geometry with the field
                      <span className="block text-xs text-muted-foreground">
                        Saved at preflight; next time it loads automatically and cannot be changed.
                      </span>
                    </span>
                  </label>
                ) : null}
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">Select a source to inspect its geometry.</p>
            )}
          </Panel>
          <details className="panel p-5">
            <summary className="cursor-pointer text-sm font-medium">Advanced settings</summary>
            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              {(Object.keys(execution) as Array<keyof typeof execution>).map((key) => (
                <Field key={key} label={EXECUTION_LABELS[key]}>
                  <Input
                    value={execution[key]}
                    onChange={(event) => setExecution((current) => ({ ...current, [key]: event.target.value }))}
                  />
                </Field>
              ))}
              <Field label="Support policy">
                <Select
                  aria-label="Support policy"
                  value={support}
                  onChange={(event) => setSupport(event.target.value)}
                >
                  <option value="stored">Stored field support</option>
                  <option value="observed" disabled={source?.kind !== "chunks"}>
                    Observed-only support{source?.kind !== "chunks" ? " · unavailable" : ""}
                  </option>
                </Select>
              </Field>
              <p className="text-xs text-muted-foreground sm:col-span-2">
                {source?.kind === "zarr"
                  ? "Zarr uses declared valid support and finite phi. An unavailable observed sentinel is not a mask. Encoded disk cache and decoded memory use separate bounded server budgets, frozen with the stream descriptor."
                  : "Stored field support preserves supported zero values; observed-only support uses the native checkpoint observation mask."}{" "}
                Field cache and mesh-memory budgets do not guarantee total process memory or an ETA.
              </p>
            </div>
          </details>
        </div>
        <div className="min-w-0 space-y-6">
          <Panel title="Which layers?">
            <div className="space-y-4">
              <p className="text-sm text-muted-foreground">
                One layer (W) is one sheet in the stack.{" "}
                {detectedW ? (
                  <>
                    This field contains <span className="font-semibold text-stone-200">{detectedLevels.length}</span>{" "}
                    layers (φ {Number(detectedW.lo * sheetStepValue).toFixed(3)} …{" "}
                    {Number(detectedW.hi * sheetStepValue).toFixed(3)} at sheet step {sheetStepValue}).
                  </>
                ) : fieldRange.isFetching ? (
                  "Reading the saved field range…"
                ) : (
                  "Select a field to see how many layers it contains."
                )}
              </p>
              {mode === "w" && detectedW ? (
                <div className="space-y-3">
                  <div role="group" aria-label="Layer sampling" className="flex flex-wrap items-center gap-2">
                    {[1, 5, 10].map((step) => (
                      <Button
                        key={step}
                        type="button"
                        size="sm"
                        aria-pressed={stride === step}
                        onClick={() => applyStride(step)}
                      >
                        {step === 1 ? "Every layer" : `Every ${step}th layer`} · {countFor(step)}
                      </Button>
                    ))}
                    <Button
                      type="button"
                      size="sm"
                      aria-pressed={![1, 5, 10].includes(stride)}
                      onClick={() => setShowCustom(true)}
                    >
                      Custom…
                    </Button>
                  </div>
                  <div
                    className="flex h-10 items-end gap-px rounded-md border border-stone-700 bg-stone-900/40 p-1"
                    aria-hidden="true"
                  >
                    {detectedLevels.map((value) => (
                      <span
                        key={value}
                        title={`W ${value}`}
                        className={`flex-1 rounded-sm ${windings.includes(value) ? "bg-blue-400" : "bg-white/10"}`}
                        style={{ height: windings.includes(value) ? "100%" : "35%" }}
                      />
                    ))}
                  </div>
                  <p className="text-xs text-muted-foreground">
                    Each bar is one of the {detectedLevels.length} layers found in the field; blue bars will be
                    extracted. Hover a bar to read its W.
                  </p>
                </div>
              ) : null}
              <p className="text-sm">
                <span className="font-semibold text-stone-100">{levels.length}</span>{" "}
                {levels.length === 1 ? "layer surface" : "layer surfaces"} selected
                {detectedW ? ` of ${detectedLevels.length}` : ""}
                {mode === "w" && Number.isSafeInteger(stride) && stride > 1 ? ` · every ${stride} layers` : ""}.
              </p>
              {mode === "w" && detectedW && windings.some((value) => value < detectedW.lo || value > detectedW.hi) ? (
                <p className="text-xs text-amber-200">
                  W{" "}
                  {windings
                    .filter((value) => value < detectedW.lo || value > detectedW.hi)
                    .slice(0, 10)
                    .join(", ")}{" "}
                  {windings.filter((value) => value < detectedW.lo || value > detectedW.hi).length > 10 ? "… " : ""}
                  is at or beyond the field's limits (W {detectedW.lo} … {detectedW.hi} inside them); those surfaces
                  will be empty.
                </p>
              ) : null}
              {mode === "w" && detectedW && windingCandidates.length > windings.length ? (
                <p className="text-xs text-amber-200">Only checked layers are extracted.</p>
              ) : null}
              <details open={showCustom} onToggle={(event) => setShowCustom(event.currentTarget.open)}>
                <summary className="cursor-pointer text-sm font-medium">Custom selection</summary>
                <div className="mt-4 space-y-4">
                  <Field label="Level entry">
                    <Select value={mode} onChange={(event) => setMode(event.target.value)}>
                      <option value="w">Winding levels (W)</option>
                      <option value="list">Exact raw phi list</option>
                      <option value="range">Exact raw phi range</option>
                    </Select>
                  </Field>
                  {mode === "w" ? (
                    <>
                      <div className="grid gap-3 sm:grid-cols-3">
                        <Field label="W start" hint="First layer of the detected range.">
                          <Input
                            aria-label="W start"
                            value={wStart}
                            onChange={(event) => {
                              setWTouched(true);
                              setOmittedW(new Set());
                              setWStart(event.target.value);
                            }}
                          />
                        </Field>
                        <Field label="W end" hint="Last layer; exact field limits are empty.">
                          <Input
                            aria-label="W end"
                            value={wEnd}
                            onChange={(event) => {
                              setWTouched(true);
                              setOmittedW(new Set());
                              setWEnd(event.target.value);
                            }}
                          />
                        </Field>
                        <Field label="W step" hint="1 = every layer; large stacks start at every 5th.">
                          <Input
                            aria-label="W step"
                            value={wStep}
                            onChange={(event) => {
                              setWTouched(true);
                              setOmittedW(new Set());
                              setWStep(event.target.value);
                            }}
                          />
                        </Field>
                      </div>
                      <Field
                        label="Search W"
                        hint={`Raw phi = W × sheet step (${Number.isFinite(sheetStepValue) && sheetStepValue > 0 ? sheetStepValue : "unavailable"}).`}
                      >
                        <Input
                          aria-label="Search W levels"
                          value={wSearch}
                          onChange={(event) => setWSearch(event.target.value)}
                        />
                      </Field>
                      {fieldRange.isFetching ? (
                        <p className="text-sm text-muted-foreground">Reading saved field range…</p>
                      ) : detected ? (
                        <div className="rounded-md border border-stone-700 p-3 text-sm">
                          <p>
                            Detected φ range <span className="font-mono">{Number(detected.phi_min.toFixed(3))}</span> …{" "}
                            <span className="font-mono">{Number(detected.phi_max.toFixed(3))}</span>
                            {detectedW && detectedW.hi >= detectedW.lo ? (
                              <>
                                {" "}
                                → W <span className="font-mono">{detectedW.lo}</span> …{" "}
                                <span className="font-mono">{detectedW.hi}</span> at this sheet step
                              </>
                            ) : null}
                            .
                          </p>
                          <Button type="button" className="mt-2" onClick={applyDetected}>
                            Use detected range
                          </Button>
                        </div>
                      ) : fieldRange.data && !fieldRange.data.available ? (
                        <p className="text-sm text-amber-200">{fieldRange.data.reason}</p>
                      ) : fieldRange.error ? (
                        <p className="text-sm text-amber-200">
                          Field range could not be read; choose W levels manually.
                        </p>
                      ) : null}
                      <div className="flex flex-wrap items-center gap-2">
                        <Button
                          type="button"
                          onClick={() => {
                            if (
                              windingCandidates.length > 64 &&
                              !window.confirm(
                                `Select all ${windingCandidates.length} W levels? Each integer is a separate layer surface.`,
                              )
                            )
                              return;
                            setWTouched(true);
                            setOmittedW(new Set());
                          }}
                        >
                          Select all {windingCandidates.length}
                        </Button>
                        <Button
                          type="button"
                          onClick={() => {
                            setWTouched(true);
                            setOmittedW(new Set(windingCandidates));
                          }}
                        >
                          Clear
                        </Button>
                        <p className="text-sm">
                          {windings.length} of {windingCandidates.length} layers selected
                        </p>
                      </div>
                      <div
                        role="group"
                        aria-label="Winding levels"
                        className="max-h-64 space-y-1 overflow-auto rounded-md border border-stone-700 p-2"
                      >
                        {visibleW.map((value) => (
                          <label key={value} className="flex items-center justify-between gap-3 text-sm">
                            <span className="flex items-center gap-2">
                              <input
                                type="checkbox"
                                checked={!omittedW.has(value)}
                                onChange={(event) => {
                                  setWTouched(true);
                                  setOmittedW((current) => {
                                    const next = new Set(current);
                                    if (event.target.checked) next.delete(value);
                                    else next.add(value);
                                    return next;
                                  });
                                }}
                              />
                              W = {value}
                            </span>
                            <span
                              className="font-mono text-xs text-muted-foreground"
                              title={String(value * sheetStepValue)}
                            >
                              raw phi {rawLevel(value)}
                            </span>
                          </label>
                        ))}
                        {!visibleW.length ? (
                          <p className="text-sm text-muted-foreground">No W levels match this search.</p>
                        ) : null}
                        {visibleW.length <
                        windingCandidates.filter((value) => String(value).includes(wSearch.trim())).length ? (
                          <p className="text-xs text-muted-foreground">
                            Showing the first 200 matches; refine the search.
                          </p>
                        ) : null}
                      </div>
                      <p className="text-xs text-muted-foreground">
                        The field range is read from the saved field (min/max only). Raw phi is shown rounded; the exact
                        W × sheet step product is submitted.
                      </p>
                    </>
                  ) : mode === "list" ? (
                    <Field label="Raw phi levels" hint="Comma or whitespace separated; 1–4096 finite, distinct values.">
                      <Input
                        aria-label="Raw phi levels"
                        value={list}
                        onChange={(event) => setList(event.target.value)}
                      />
                    </Field>
                  ) : (
                    <div className="grid gap-3 sm:grid-cols-3">
                      <Field label="Range start">
                        <Input value={rangeStart} onChange={(event) => setRangeStart(event.target.value)} />
                      </Field>
                      <Field label="Range end">
                        <Input value={rangeEnd} onChange={(event) => setRangeEnd(event.target.value)} />
                      </Field>
                      <Field label="Range step">
                        <Input value={rangeStep} onChange={(event) => setRangeStep(event.target.value)} />
                      </Field>
                    </div>
                  )}
                  {levelError ? (
                    <p role="status" className="text-sm text-amber-200">
                      {levelError}
                    </p>
                  ) : (
                    <p className="text-sm">
                      {levels.length} {levels.length === 1 ? "level" : "levels"} requested
                    </p>
                  )}
                </div>
              </details>
              <p className="text-xs text-muted-foreground">
                All components at original resolution. Missing or invalid cells remain holes; no smoothing,
                simplification or resampling.
              </p>
            </div>
          </Panel>
          <Panel title="Then">
            <div className="space-y-3">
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
                    Chained: when extraction finishes, Studio starts the Mesh flattener as a second, separate job
                    (TIFXYZ + CT render). Without this, flatten later from the{" "}
                    <Link to="/mesh-flattener" className="underline">
                      Mesh flattener
                    </Link>
                    .
                  </span>
                </span>
              </label>
              {chain ? (
                <div className="grid gap-3 sm:grid-cols-2">
                  <Field label="Flattening algorithm">
                    <Select
                      aria-label="Flattening algorithm"
                      value={solver}
                      onChange={(event) => setSolver(event.target.value)}
                    >
                      <option value="native">Default sheet route · SLIM (render-ct)</option>
                      <option value="slim">Experimental · SLIM matrix</option>
                      <option value="lscm">Experimental · LSCM matrix</option>
                    </Select>
                  </Field>
                  <Field label="Domain">
                    <Select
                      aria-label="Flattening domain"
                      value={solver === "native" ? "sheet" : scope}
                      disabled={solver === "native"}
                      onChange={(event) => setScope(event.target.value)}
                    >
                      <option value="sheet">Whole sheet</option>
                      <option value="patches">Patches</option>
                    </Select>
                  </Field>
                </div>
              ) : null}
              {chain ? (
                <p className="text-xs text-amber-200">
                  Flattening needs the original CT volume of the field run. If it is unavailable the meshes stay valid
                  and the second job is not created.
                </p>
              ) : null}
            </div>
          </Panel>
          <Panel title="Preflight and launch">
            <div className="space-y-4">
              {!canOperate ? (
                <p className="text-sm text-muted-foreground">
                  Read-only · requires operator or admin role to register, preflight or start.
                </p>
              ) : null}
              {validation ? (
                <p role="status" className="text-sm text-amber-200">
                  {validation}
                </p>
              ) : null}
              <div className="flex flex-wrap gap-3">
                <Button disabled={!canOperate || !request || checking || starting} onClick={() => void check()}>
                  {checking ? "Preflighting…" : "Preflight"}
                </Button>
                <Button
                  variant="primary"
                  disabled={!canOperate || !request || !ready || checking || starting}
                  onClick={() => void start()}
                >
                  {starting ? "Starting…" : "Start extraction"}
                </Button>
              </div>
              {error ? <ErrorNotice error={error} /> : null}
              {currentPlan ? (
                <div className="space-y-4">
                  <Badge tone={ready ? "good" : "warn"}>{currentPlan.plan.state}</Badge>
                  <KeyValue
                    rows={[
                      ["Source", source?.id],
                      ...(mode === "w" ? [["W levels", windings.join(", ")] as [string, string]] : []),
                      ["Raw phi levels", levels.join(", ")],
                      [
                        "Then",
                        chain
                          ? `Flatten · ${solver === "native" ? "Default sheet route" : `${solver.toUpperCase()} × ${scope}`} · TIFXYZ + CT`
                          : "Mesh only",
                      ],
                      ["Support", support],
                      [
                        "Runtime",
                        currentPlan.plan.preflight.runtime_requirements.runtime_profile ?? "server admission",
                      ],
                      ["Reservation", formatBytes(currentPlan.plan.reservation_estimate_bytes)],
                      ["Expires", formatDate(currentPlan.plan.expires_at)],
                    ]}
                  />
                  {currentPlan.plan.preflight.errors.map((issue, index) => (
                    <ErrorNotice key={index} error={new Error(issue.message)} />
                  ))}
                  {currentPlan.plan.preflight.warnings.map((issue, index) => (
                    <p key={index} className="text-sm text-amber-200">
                      {issue.message}
                    </p>
                  ))}
                </div>
              ) : (
                <p className="text-sm text-muted-foreground">
                  Start requires a current successful preflight for these exact settings. Source changes are revalidated
                  by the server.
                </p>
              )}
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}

function MeshJob({
  projectId,
  submitted,
  levels,
  chained,
}: {
  projectId: string;
  submitted: Run;
  levels: number[];
  chained: boolean;
}) {
  const [attemptId, setAttemptId] = useState("");
  const [downloadError, setDownloadError] = useState<unknown>(null);
  const path = { project_id: projectId, run_id: submitted.id };
  const run = useQuery({
    queryKey: ["run", projectId, submitted.id],
    queryFn: ({ signal }) =>
      api<Run & { attempts: Attempt[] }>("get_run_v1_projects__project_id__runs__run_id__get", { path, signal }),
    refetchInterval: 3_000,
    gcTime: 0,
  });
  const current = run.data ?? submitted;
  const outputs = useQuery({
    queryKey: ["run-outputs", projectId, submitted.id],
    queryFn: ({ signal }) =>
      api<RunOutputs>("run_outputs_v1_projects__project_id__runs__run_id__outputs_get", { path, signal }),
    refetchInterval: 5_000,
    gcTime: 0,
  });
  const logs = useQuery({
    queryKey: ["mesh-run-logs", projectId, submitted.id],
    queryFn: ({ signal }) =>
      api<Logs>("run_logs_v1_projects__project_id__runs__run_id__logs_get", {
        path,
        query: { stream: "both", tail: true, limit: 16_384 },
        signal,
      }),
    refetchInterval: 5_000,
    gcTime: 0,
  });
  const download = async (file: RunOutputFile) => {
    setDownloadError(null);
    try {
      const blob = await apiBlob("run_output_file_v1_projects__project_id__runs__run_id__outputs_file_get", {
        path,
        query: { path: file.path },
      });
      downloadBlob(blob, file.path.split("/").pop() ?? "mesh.obj");
    } catch (reason) {
      setDownloadError(reason);
    }
  };
  return (
    <section aria-label="Submitted extraction" className="space-y-6">
      <Panel
        title="Extraction job"
        actions={
          <div className="flex flex-wrap gap-2">
            <Button asChild>
              <Link to={`/mesh-flattener?run=${encodeURIComponent(submitted.id)}`}>Flatten these meshes</Link>
            </Button>
            <Button asChild>
              <Link to={`/runs/${submitted.id}`}>Run detail</Link>
            </Button>
          </div>
        }
      >
        <div className="space-y-3">
          <p>
            {current.name} <Badge tone={stateTone(current.state)}>{current.state}</Badge>
          </p>
          <p className="text-xs text-muted-foreground">
            Requested raw phi: {levels.join(", ")}. Extraction completion is not scientific validation. Stop/Resume and
            full history are available in Run detail where admitted.
          </p>
          {chained ? (
            <p className="text-xs text-muted-foreground">
              Chained: the flattening job starts on its own when this extraction finishes and appears in{" "}
              <Link to="/runs" className="underline">
                Runs
              </Link>
              .
            </p>
          ) : null}
          {run.error ? <ErrorNotice error={run.error} onRetry={() => void run.refetch()} /> : null}
          {current.latest_attempt?.reason ? <ErrorNotice error={new Error(current.latest_attempt.reason)} /> : null}
        </div>
      </Panel>
      <RunMonitor
        key={`${projectId}:${submitted.id}`}
        projectId={projectId}
        runId={submitted.id}
        attempts={run.data?.attempts ?? (current.latest_attempt ? [current.latest_attempt] : [])}
        attemptId={attemptId}
        onAttempt={setAttemptId}
      />
      <Panel title="Meshes">
        {outputs.isPending ? <Loading label="Loading mesh outputs" /> : null}
        {outputs.error ? <ErrorNotice error={outputs.error} onRetry={() => void outputs.refetch()} /> : null}
        {downloadError ? <ErrorNotice error={downloadError} /> : null}
        {outputs.data?.meshes.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr>
                  <th className="p-2">Mesh / level</th>
                  <th className="p-2">Size</th>
                  <th className="p-2">Actions</th>
                </tr>
              </thead>
              <tbody>
                {outputs.data.meshes.map((file) => {
                  const index = /(?:^|\/)level-(\d+)(?:\/|\.|$)/.exec(file.path)?.[1];
                  const level = index === undefined ? undefined : levels[Number(index)];
                  return (
                    <tr key={file.path} className="border-t border-border">
                      <td className="break-all p-2">
                        {file.path}
                        {level === undefined ? null : (
                          <span className="block text-xs text-muted-foreground">raw phi {level}</span>
                        )}
                      </td>
                      <td className="whitespace-nowrap p-2">{formatBytes(file.bytes)}</td>
                      <td className="p-2">
                        <div className="flex flex-wrap gap-2">
                          <Button size="sm" onClick={() => void download(file)}>
                            Download
                          </Button>
                          <Button size="sm" asChild>
                            <Link
                              to={`/viewer?run=${encodeURIComponent(submitted.id)}&view=mesh&mesh=${encodeURIComponent(file.path)}`}
                            >
                              Open in Mesh viewer
                            </Link>
                          </Button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : outputs.data ? (
          <Empty title="No completed mesh files yet">
            Only actual OBJ outputs are listed. Check the job state and logs; missing files are not counted as complete.
          </Empty>
        ) : null}
        {outputs.data?.truncated ? (
          <p className="mt-3 text-xs text-amber-200">
            Output listing is truncated. Run detail contains the complete job context.
          </p>
        ) : null}
      </Panel>
      <Panel title="Job logs">
        {logs.error ? <ErrorNotice error={logs.error} onRetry={() => void logs.refetch()} /> : null}
        {logs.isPending ? (
          <Loading label="Loading job logs" />
        ) : (
          <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-words text-xs">
            {logs.data?.data || "No log output yet."}
          </pre>
        )}
      </Panel>
    </section>
  );
}
