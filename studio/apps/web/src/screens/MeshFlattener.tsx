import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { newIdempotencyKey } from "../api/idempotency";
import type { Attempt, Run, RunOutputs } from "../api/types";
import { RunMonitor } from "../components/RunMonitor";
import { Link, useSearchParam } from "../router";
import {
  Badge,
  Button,
  Empty,
  ErrorNotice,
  Field,
  KeyValue,
  Loading,
  PageHeader,
  Panel,
  Select,
  formatDate,
  stateTone,
  useProject,
} from "../ui";

const MESH_OPERATION = "wf.prepared_mesh";
const FINISHED = new Set(["COMPLETED", "PARTIAL"]);

export function MeshFlattenerScreen() {
  const { project, role } = useProject();
  const canOperate = role === "operator" || role === "admin";
  const linkedRun = useSearchParam("run");
  const [runId, setRunId] = useState(linkedRun ?? "");
  const [solver, setSolver] = useState("native");
  const [scope, setScope] = useState("sheet");
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [job, setJob] = useState<Run | null>(null);
  const submitLock = useRef(false);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  useEffect(() => {
    if (linkedRun) setRunId(linkedRun);
  }, [linkedRun]);

  const runs = useQuery({
    queryKey: ["mesh-flattener-runs", project.id],
    queryFn: async ({ signal }) => {
      const result: Run[] = [],
        cursors = new Set<string>();
      let cursor: string | null = null;
      do {
        const page: { runs: Run[]; next_cursor: string | null } = await api(
          "list_runs_v1_projects__project_id__runs_get",
          { path: { project_id: project.id }, query: { operation_id: MESH_OPERATION, limit: 100, cursor }, signal },
        );
        result.push(...page.runs);
        cursor = page.next_cursor;
        if (cursor && cursors.has(cursor)) throw new Error("Run pagination repeated a cursor.");
        if (cursor) cursors.add(cursor);
      } while (cursor);
      return result;
    },
    gcTime: 0,
  });
  const meshRuns = runs.data ?? [];
  const selected = meshRuns.find((run) => run.id === runId);
  const outputs = useQuery({
    queryKey: ["mesh-flattener-outputs", project.id, runId],
    enabled: Boolean(selected && FINISHED.has(selected.state)),
    queryFn: ({ signal }) =>
      api<RunOutputs>("run_outputs_v1_projects__project_id__runs__run_id__outputs_get", {
        path: { project_id: project.id, run_id: runId },
        signal,
      }),
    gcTime: 0,
  });

  let validation = "";
  if (!selected) validation = "Select a finished mesh extraction.";
  else if (!FINISHED.has(selected.state))
    validation = `This extraction is ${selected.state.toLowerCase()}; flatten it once it has finished.`;
  else if (outputs.data && !outputs.data.meshes.length) validation = "This extraction has no OBJ meshes to flatten.";

  const start = async () => {
    if (!canOperate || validation || !selected || submitLock.current) return;
    submitLock.current = true;
    setStarting(true);
    setError(null);
    try {
      const run = await api<Run>("flatten_mesh_v1_projects__project_id__mesh_flatten_post", {
        path: { project_id: project.id },
        headers: { "Idempotency-Key": newIdempotencyKey() },
        body: { run_id: selected.id, solver, scope: solver === "native" ? "sheet" : scope },
      });
      if (alive.current) {
        setJob(run);
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    } catch (reason) {
      if (alive.current) setError(reason);
    } finally {
      submitLock.current = false;
      if (alive.current) setStarting(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Mesh flattener"
        description="Flatten the meshes of a finished extraction and export them as flattened sheets (TIFXYZ) with the CT render. Runs as its own job; the source meshes are never modified."
        actions={
          <Button asChild>
            <Link to="/mesh-extractor">Mesh extractor</Link>
          </Button>
        }
      />
      {job ? <FlattenJob key={job.id} projectId={project.id} submitted={job} /> : null}
      <div className="grid gap-6 xl:grid-cols-2">
        <div className="min-w-0 space-y-6">
          <Panel
            title="Meshes to flatten"
            actions={
              <Button disabled={runs.isFetching} onClick={() => void runs.refetch()}>
                Refresh
              </Button>
            }
          >
            <div className="space-y-4">
              <Field label="Mesh extraction" hint="Finished Mesh extractor runs. Each level's OBJ is flattened.">
                <Select
                  aria-label="Mesh extraction"
                  value={runId}
                  onChange={(event) => {
                    setRunId(event.target.value);
                    setError(null);
                  }}
                >
                  <option value="">Select an extraction…</option>
                  {meshRuns.map((run) => (
                    <option key={run.id} value={run.id} disabled={!FINISHED.has(run.state)}>
                      {run.name} · {run.state.toLowerCase()} · {formatDate(run.created_at)}
                    </option>
                  ))}
                </Select>
              </Field>
              {runs.isPending ? <Loading label="Loading mesh extractions" /> : null}
              {runs.error ? <ErrorNotice error={runs.error} onRetry={() => void runs.refetch()} /> : null}
              {runs.data && !meshRuns.length ? (
                <Empty title="No mesh extractions yet">
                  Extract meshes first in the{" "}
                  <Link to="/mesh-extractor" className="underline">
                    Mesh extractor
                  </Link>
                  .
                </Empty>
              ) : null}
              {linkedRun && runs.data && !selected ? (
                <p className="text-sm text-amber-200">The linked run is not a mesh extraction of this project.</p>
              ) : null}
              {selected ? (
                <KeyValue
                  rows={[
                    [
                      "Run",
                      <Link key="run" to={`/runs/${selected.id}`} className="underline">
                        {selected.id}
                      </Link>,
                    ],
                    [
                      "State",
                      <Badge key="state" tone={stateTone(selected.state)}>
                        {selected.state}
                      </Badge>,
                    ],
                    [
                      "Meshes",
                      outputs.isPending
                        ? "…"
                        : outputs.data
                          ? `${outputs.data.meshes.length}${outputs.data.truncated ? "+" : ""} OBJ`
                          : "unavailable",
                    ],
                  ]}
                />
              ) : null}
              {outputs.error ? <ErrorNotice error={outputs.error} onRetry={() => void outputs.refetch()} /> : null}
            </div>
          </Panel>
          <Panel title="Flattening">
            <div className="space-y-3">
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
              <p className="text-xs text-muted-foreground">
                The default sheet route is the CLI default (the same route as render-ct): one SLIM map per connected
                piece, TIFXYZ in the CT voxel frame. The matrix lanes are experimental; Studio builds their config from
                the mesh publication frame. SLIM needs the pinned Flatboi runtime; LSCM runs internally.
              </p>
            </div>
          </Panel>
        </div>
        <div className="min-w-0 space-y-6">
          <Panel title="Outputs">
            <div className="space-y-3">
              <label className="flex items-start gap-2 text-sm">
                <input type="checkbox" className="mt-1" checked disabled aria-describedby="tifxyz-hint" />
                <span>
                  <span className="font-medium">Save as TIFXYZ</span>
                  <span id="tifxyz-hint" className="mt-0.5 block text-xs text-muted-foreground">
                    Always on: XYZ TIFFs and a validity mask for every flattened sheet.
                  </span>
                </span>
              </label>
              <label className="flex items-start gap-2 text-sm">
                <input type="checkbox" className="mt-1" checked disabled aria-describedby="ct-texture-hint" />
                <span>
                  <span className="font-medium">Render CT texture</span>
                  <span id="ct-texture-hint" className="mt-0.5 block text-xs text-muted-foreground">
                    Samples the original CT volume onto the flattened sheet. The pinned CLI always renders it;
                    flattening without it needs a newer CLI.
                  </span>
                </span>
              </label>
              <p className="text-xs text-amber-200">
                Flattening reads the original CT volume of the field run the meshes came from.
              </p>
            </div>
          </Panel>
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
                  [
                    "Flattening",
                    `${solver === "native" ? "Default sheet route" : `${solver.toUpperCase()} × ${scope}`}`,
                  ],
                  ["Outputs", "TIFXYZ + CT render"],
                ]}
              />
              <Button
                variant="primary"
                disabled={!canOperate || Boolean(validation) || starting}
                onClick={() => void start()}
              >
                {starting ? "Starting…" : "Start flattening"}
              </Button>
              {error ? <ErrorNotice error={error} /> : null}
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}

function FlattenJob({ projectId, submitted }: { projectId: string; submitted: Run }) {
  const [attemptId, setAttemptId] = useState("");
  const run = useQuery({
    queryKey: ["run", projectId, submitted.id],
    queryFn: ({ signal }) =>
      api<Run & { attempts: Attempt[] }>("get_run_v1_projects__project_id__runs__run_id__get", {
        path: { project_id: projectId, run_id: submitted.id },
        signal,
      }),
    refetchInterval: 3_000,
    gcTime: 0,
  });
  const current = run.data ?? submitted;
  return (
    <section aria-label="Submitted flattening" className="space-y-6">
      <Panel
        title="Flattening job"
        actions={
          <Button asChild>
            <Link to={`/runs/${submitted.id}`}>Run detail</Link>
          </Button>
        }
      >
        <div className="space-y-3">
          <p>
            {current.name} <Badge tone={stateTone(current.state)}>{current.state}</Badge>
          </p>
          {run.error ? <ErrorNotice error={run.error} onRetry={() => void run.refetch()} /> : null}
          {current.latest_attempt?.reason ? <ErrorNotice error={new Error(current.latest_attempt.reason)} /> : null}
          <Button size="sm" asChild>
            <Link to={`/viewer?run=${encodeURIComponent(submitted.id)}`}>Open in Mesh viewer</Link>
          </Button>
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
    </section>
  );
}
