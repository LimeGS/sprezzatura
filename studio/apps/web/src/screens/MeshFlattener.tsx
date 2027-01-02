import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { listResources } from "../api/resources";
import { FlatteningControls, OptionalCtVolumeField } from "../components/NativeMeshControls";
import {
  filterAvailableResources,
  useEngineCapabilities,
  useIdempotentNativeSubmit,
} from "../components/nativeMeshHooks";
import { NativeRunMonitor } from "../components/NativeRunMonitor";
import { nativeStatusTone } from "../components/nativeMonitorHelpers";
import { isEngineUnavailableError } from "../errorRecovery";
import { Link, useSearchParam } from "../router";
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
  useProject,
} from "../ui";
import { canFlattenEngineRun, flattenDisabledReason, sortObjProducts, type EngineRun } from "./engineHelpers";
import type { NativeFlatteningMode } from "./meshExtractorHelpers";

export function MeshFlattenerScreen() {
  const { project, role } = useProject();
  const canOperate = role === "operator" || role === "admin";
  const linkedRun = useSearchParam("run");
  const linkedResource = useSearchParam("resource");
  const [sourceKind, setSourceKind] = useState<"engine" | "asset">("engine");
  const [runId, setRunId] = useState(linkedRun ?? "");
  const [product, setProduct] = useState("");
  const [meshRevisionId, setMeshRevisionId] = useState("");
  const appliedResourceParamRef = useRef<string | null>(null);
  const [linkedResourceNotice, setLinkedResourceNotice] = useState<string | null>(null);
  const [ctRevisionId, setCtRevisionId] = useState("");
  const [flattening, setFlattening] = useState<NativeFlatteningMode>("slim");
  const [pitchUm, setPitchUm] = useState("19.2");
  const [frame, setFrame] = useState("native/mesh");
  const [activeJobId, setActiveJobId] = useState("");
  const prevProjectId = useRef(project.id);
  const { starting, error, setError, resetRetryKey, run: submitNative } = useIdempotentNativeSubmit();

  useEffect(() => {
    if (prevProjectId.current === project.id) return;
    prevProjectId.current = project.id;
    appliedResourceParamRef.current = null;
    setLinkedResourceNotice(null);
    resetRetryKey();
    setSourceKind("engine");
    setRunId("");
    setProduct("");
    setMeshRevisionId("");
    setCtRevisionId("");
    setActiveJobId("");
    setError(null);
  }, [project.id]);

  useEffect(() => {
    if (linkedRun && prevProjectId.current === project.id) {
      setSourceKind("engine");
      setRunId(linkedRun);
      setProduct("");
    }
  }, [linkedRun, project.id]);

  const engineRuns = useQuery({
    queryKey: ["mesh-flattener-engine-runs", project.id],
    queryFn: () =>
      api<{ runs: EngineRun[]; next_cursor: string | null }>(
        "list_engine_runs_v1_projects__project_id__engine_runs_get",
        { path: { project_id: project.id }, query: { limit: 50 } },
      ),
    gcTime: 0,
  });

  const completedRuns = (engineRuns.data?.runs ?? []).filter((r) => ["SUCCEEDED", "PAUSED"].includes(r.status));
  const selectedRunDetail = useQuery({
    queryKey: ["engine", project.id, runId],
    enabled: sourceKind === "engine" && Boolean(runId),
    queryFn: () =>
      api<EngineRun>("get_engine_run_v1_projects__project_id__engine_runs__run_id__get", {
        path: { project_id: project.id, run_id: runId },
      }),
    refetchInterval: (q) =>
      ["QUEUED", "RUNNING", "STOP_REQUESTED"].includes(q.state.data?.status ?? "") ? 1500 : false,
    retry: false,
  });
  const selectedDetail = selectedRunDetail.data;
  const selectedIsIncomplete = Boolean(selectedDetail && !["SUCCEEDED", "PAUSED"].includes(selectedDetail.status));
  const selectedIsActive = Boolean(
    selectedDetail && ["QUEUED", "RUNNING", "STOP_REQUESTED"].includes(selectedDetail.status),
  );
  const selectedMissingFromCompleted = Boolean(runId && !completedRuns.some((r) => r.run_id === runId));

  useEffect(() => {
    if (
      selectedDetail &&
      ["SUCCEEDED", "PAUSED"].includes(selectedDetail.status) &&
      !completedRuns.some((r) => r.run_id === selectedDetail.run_id) &&
      !engineRuns.isPending &&
      !engineRuns.isFetching
    ) {
      void engineRuns.refetch();
    }
  }, [selectedDetail?.run_id, selectedDetail?.status, engineRuns.isPending, engineRuns.isFetching]);

  const objProducts = sortObjProducts(selectedRunDetail.data?.products);
  const effectiveProduct = objProducts.includes(product) ? product : (objProducts[0] ?? "");

  const resources = useQuery({
    queryKey: ["mesh-flattener-resources", project.id],
    queryFn: () => listResources(project.id),
  });
  const meshAssets = useMemo(() => filterAvailableResources(resources.data?.resources, "mesh"), [resources.data]);
  const ctAssets = useMemo(() => filterAvailableResources(resources.data?.resources, "ct"), [resources.data]);

  useEffect(() => {
    if (!linkedResource || linkedRun || prevProjectId.current !== project.id) {
      if (!linkedResource || linkedRun) {
        appliedResourceParamRef.current = null;
        setLinkedResourceNotice(null);
      }
      return;
    }
    const key = `${project.id}:${linkedResource}`;
    if (appliedResourceParamRef.current === key) return;
    if (resources.error) {
      appliedResourceParamRef.current = key;
      setLinkedResourceNotice(`Linked mesh asset ${linkedResource} could not be loaded.`);
      return;
    }
    if (!resources.data) return;
    appliedResourceParamRef.current = key;
    const match = meshAssets.find((item) => item.id === linkedResource || item.latest_revision_id === linkedResource);
    if (match?.latest_revision_id) {
      setSourceKind("asset");
      setMeshRevisionId(match.latest_revision_id);
      setError(null);
      setLinkedResourceNotice(null);
    } else {
      setLinkedResourceNotice(`Linked mesh asset ${linkedResource} is not available in this project.`);
    }
  }, [linkedResource, linkedRun, project.id, meshAssets, resources.data, resources.error]);

  const { query: capabilities, cudssOk, surfCudaOk } = useEngineCapabilities();

  const parsedPitch = Number(pitchUm);
  const engineUnavailable = isEngineUnavailableError(engineRuns.error);
  let validation = "";
  if (sourceKind === "engine") {
    if (engineUnavailable) {
      validation = "C++ worker unavailable. Retry loading runs or switch Source type to a registered .obj asset.";
    } else if (!runId) validation = "Select a completed C++ engine run.";
    else if (selectedRunDetail.isError) validation = "Retry loading the selected run details.";
    else if (selectedRunDetail.isPending) validation = "Checking .obj products on selected run…";
    else if (selectedIsIncomplete) validation = flattenDisabledReason(selectedDetail);
    else if (!objProducts.length) validation = "This engine run has no .obj mesh products to flatten.";
  } else if (!meshRevisionId) {
    validation = "Select a registered .obj mesh asset.";
  }
  if (!validation && (!Number.isFinite(parsedPitch) || parsedPitch <= 0)) {
    validation = "Pixel pitch must be a positive finite number.";
  }
  if (!validation && !frame.trim()) {
    validation = "Coordinate frame must not be blank.";
  }
  if (!validation && flattening === "cuda-slim" && !cudssOk && !surfCudaOk) {
    validation = "CUDA SLIM is not authorized on this C++ worker.";
  }

  const start = async () => {
    if (!canOperate || validation) return;
    const body = {
      ...(sourceKind === "engine"
        ? { run_id: runId, product: effectiveProduct || undefined }
        : { mesh_revision_id: meshRevisionId }),
      ...(ctRevisionId ? { ct_revision_id: ctRevisionId } : {}),
      flattening,
      pitch_um: parsedPitch,
      frame: frame.trim(),
    };
    await submitNative({
      fingerprint: [project.id, body],
      submit: (idempotencyKey) =>
        api<EngineRun>("flatten_mesh_v1_projects__project_id__mesh_flatten_post", {
          path: { project_id: project.id },
          headers: { "Idempotency-Key": idempotencyKey },
          body,
        }),
      onSuccess: (result) => {
        setActiveJobId(result.run_id);
        void engineRuns.refetch();
      },
    });
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Sprezzatura · C++"
        title="Mesh flattener"
        description="Flatten a native C++ engine mesh product or registered .obj asset directly with sprezzatura. Source meshes are never modified."
        actions={
          <Button asChild>
            <Link to="/mesh-extractor">Mesh extractor</Link>
          </Button>
        }
      />

      {activeJobId ? (
        <section aria-label="Submitted flattening" className="space-y-4">
          <NativeRunMonitor
            key={`${project.id}:${activeJobId}`}
            projectId={project.id}
            runId={activeJobId}
            title="Flattening job"
            actions={(run) => {
              const firstMesh = sortObjProducts(run?.products)[0];
              return (
                <div className="flex flex-wrap gap-2">
                  {canFlattenEngineRun(run) && firstMesh ? (
                    <Button asChild variant="subtle">
                      <Link to={`/viewer?run=${encodeURIComponent(activeJobId)}&mesh=${encodeURIComponent(firstMesh)}`}>
                        Open in Mesh viewer
                      </Link>
                    </Button>
                  ) : null}
                  <Button asChild>
                    <Link to={`/engine?run=${encodeURIComponent(activeJobId)}`}>Open in C++ engine</Link>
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
            title="Mesh to flatten"
            actions={
              <Button disabled={engineRuns.isFetching} onClick={() => void engineRuns.refetch()}>
                Refresh
              </Button>
            }
          >
            <div className="space-y-4">
              <Field label="Source type">
                <Select
                  aria-label="Source type"
                  value={sourceKind}
                  onChange={(e) => {
                    setSourceKind(e.target.value as "engine" | "asset");
                    setLinkedResourceNotice(null);
                    setError(null);
                  }}
                >
                  <option value="engine">Native C++ engine run</option>
                  <option value="asset">Registered .obj mesh asset</option>
                </Select>
              </Field>
              {linkedResourceNotice ? <InlineNotice tone="warning">{linkedResourceNotice}</InlineNotice> : null}

              {sourceKind === "engine" ? (
                <>
                  <Field label="C++ engine run" hint="Succeeded or paused native runs containing an .obj product.">
                    <Select
                      aria-label="C++ engine run"
                      value={runId}
                      onChange={(e) => {
                        setRunId(e.target.value);
                        setProduct("");
                        setError(null);
                      }}
                    >
                      <option value="">Select an engine run…</option>
                      {selectedMissingFromCompleted ? (
                        <option value={runId} disabled={selectedIsIncomplete}>
                          {selectedDetail
                            ? `${selectedDetail.command} · ${selectedDetail.run_id} · ${selectedDetail.status}`
                            : `${runId} · loading…`}
                        </option>
                      ) : null}
                      {completedRuns.map((r) => (
                        <option key={r.run_id} value={r.run_id}>
                          {r.command} · {r.run_id} · {r.status}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  {selectedIsIncomplete && selectedDetail ? (
                    <InlineNotice tone={selectedIsActive ? "status" : "warning"}>
                      Linked run {selectedDetail.run_id} is currently {selectedDetail.status}.{" "}
                      {flattenDisabledReason(selectedDetail)}
                      {selectedIsActive ? " This page will refresh automatically once it finishes." : ""}
                    </InlineNotice>
                  ) : null}
                  {engineRuns.isPending ? <Loading label="Loading C++ engine runs" /> : null}
                  {engineRuns.error ? (
                    <ErrorNotice
                      error={engineRuns.error}
                      guidance={
                        engineUnavailable
                          ? "Engine runs could not be loaded because the native worker is offline or not configured. Retry the connection or flatten a registered .obj asset instead."
                          : undefined
                      }
                      onRetry={() => void engineRuns.refetch()}
                      secondaryAction={
                        engineUnavailable
                          ? {
                              label: "Switch to registered .obj asset",
                              onClick: () => {
                                setSourceKind("asset");
                                setError(null);
                              },
                            }
                          : undefined
                      }
                    />
                  ) : null}
                  {engineRuns.data && !completedRuns.length ? (
                    <Empty title="No completed C++ engine runs yet">
                      Extract a mesh first in the{" "}
                      <Link to="/mesh-extractor" className="underline">
                        Mesh extractor
                      </Link>
                      .
                    </Empty>
                  ) : null}
                  {objProducts.length > 0 ? (
                    <Field label="OBJ product">
                      <Select
                        aria-label="OBJ product"
                        value={effectiveProduct}
                        onChange={(e) => setProduct(e.target.value)}
                      >
                        {objProducts.map((name) => (
                          <option key={name} value={name}>
                            {name}
                          </option>
                        ))}
                      </Select>
                    </Field>
                  ) : null}
                  {selectedRunDetail.error ? (
                    <ErrorNotice error={selectedRunDetail.error} onRetry={() => void selectedRunDetail.refetch()} />
                  ) : null}
                </>
              ) : (
                <Field label="Mesh asset (.obj)">
                  <Select
                    aria-label="Mesh asset"
                    value={meshRevisionId}
                    onChange={(e) => {
                      setMeshRevisionId(e.target.value);
                      setError(null);
                    }}
                  >
                    <option value="">Select a mesh asset…</option>
                    {meshAssets.map((r) => (
                      <option key={r.id} value={r.latest_revision_id!}>
                        {r.name} · v{r.latest_revision_no}
                      </option>
                    ))}
                  </Select>
                </Field>
              )}

              <OptionalCtVolumeField
                label="Optional CT volume"
                hint="Attach a CT asset to sample TIFXYZ texture layers."
                ariaLabel="Optional CT volume"
                emptyOptionLabel="None (UV + XYZ/normals/mask only)"
                value={ctRevisionId}
                onChange={setCtRevisionId}
                assets={ctAssets}
                error={resources.error}
                onRetry={() => void resources.refetch()}
              />
            </div>
          </Panel>

          <Panel title="Flattening">
            <div className="space-y-3">
              {capabilities.error ? (
                <ErrorNotice error={capabilities.error} onRetry={() => void capabilities.refetch()} />
              ) : null}
              <FlatteningControls
                flattening={flattening}
                onFlatteningChange={setFlattening}
                pitchUm={pitchUm}
                onPitchUmChange={setPitchUm}
                cudaAllowed={cudssOk || surfCudaOk}
              />
              <Field label="Coordinate frame">
                <Input aria-label="Coordinate frame" value={frame} onChange={(e) => setFrame(e.target.value)} />
              </Field>
              <p className="text-xs text-muted-foreground">
                Executed exclusively by the native C++ sprezzatura worker (no legacy Python winding-field CLI).
              </p>
            </div>
          </Panel>
        </div>

        <div className="min-w-0 space-y-6">
          <Panel title="Launch">
            <div className="space-y-4">
              {!canOperate ? (
                <p className="text-sm text-muted-foreground">
                  Read-only · requires operator or admin role to start flattening.
                </p>
              ) : null}
              {validation ? (
                <p role="status" className="text-sm text-amber-200">
                  {validation}
                </p>
              ) : null}
              <KeyValue
                rows={[
                  ["Flattening", `sprezzatura (${flattening})`],
                  ["Pitch (µm)", String(pitchUm)],
                  [
                    "Outputs",
                    ctRevisionId ? "uv.obj + XYZ/normals/mask + TIFXYZ CT render" : "uv.obj + XYZ/normals/mask",
                  ],
                ]}
              />
              <Button
                variant="primary"
                disabled={!canOperate || Boolean(validation) || starting}
                onClick={() => void start()}
              >
                {starting ? "Starting…" : "Start flattening"}
              </Button>
              {error ? <ErrorNotice error={error} onRetry={() => void start()} /> : null}
            </div>
          </Panel>

          {(engineRuns.data?.runs ?? []).length > 0 ? (
            <Panel title="Recent C++ runs">
              <div className="space-y-2">
                {(engineRuns.data?.runs ?? []).slice(0, 10).map((r) => (
                  <div key={r.run_id} className="flex flex-wrap items-center justify-between gap-2 text-sm">
                    <button
                      type="button"
                      className="underline"
                      onClick={() => {
                        setActiveJobId(r.run_id);
                        window.scrollTo({ top: 0, behavior: "smooth" });
                      }}
                    >
                      {r.command} · {r.run_id}
                    </button>
                    <Badge tone={nativeStatusTone(r.status)}>{r.status}</Badge>
                  </div>
                ))}
              </div>
            </Panel>
          ) : null}
        </div>
      </SplitLayout>
    </div>
  );
}
