import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, ChevronDown, Clock, Cpu, X } from "lucide-react";
import { api } from "../api/client";
import type { Attempt, RunMonitoring } from "../api/types";
import { Button, Empty, ErrorNotice, KeyValue, Loading, Panel, Select, formatBytes } from "../ui";
import { Collapsible, CollapsibleTrigger, CollapsibleContent } from "./ui/collapsible";
import { FieldProgress, FieldSweepHistory } from "./FieldProgress";
import { MeshProgress } from "./MeshProgress";
import { ResumeActivity } from "./ResumeActivity";
import { RuntimeProgress } from "./RuntimeProgress";

function duration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "Unavailable";
  const value = Math.max(0, Math.floor(seconds));
  if (value < 60) return `${value}s`;
  if (value < 3600) return `${Math.floor(value / 60)}m ${value % 60}s`;
  return `${Math.floor(value / 3600)}h ${Math.floor(value / 60) % 60}m`;
}

const metricLabel = (name: string) =>
  ({
    blocks_in_sweep: "Blocks in current sweep",
    blocks_per_sweep: "Blocks per sweep",
    completed_sweeps: "Completed sweeps",
    tiles_completed: "Completed tiles",
    tiles_total: "Total tiles",
    count: "Fibre count",
    relative_residual: "Relative residual",
    sweep: "Sweep",
    nonconverged_solves: "Nonconverged committed solves · across sweeps",
    failed_block: "Failed block · zero-based",
    failed_sweep: "Failed sweep",
    failed_iterations: "Failed solve · iterations",
    failed_relative_residual: "Failed solve · relative residual",
    local_solver_iterations: "Latest local solve · iterations",
    local_relative_residual: "Latest local solve · relative residual",
    local_residual_norm: "Latest local solve · residual norm",
    core_max_update: "Core max update",
    sweep_max_update: "Sweep max update",
  })[name] ?? name.replaceAll("_", " ");

function preparationLabel(stage: RunMonitoring["stages"][number] | undefined) {
  if (stage?.counters.preparation_cycles_completed != null)
    return "Confirmed preparation cycles · calibration + coarse maps";
  if (stage?.id === "field") return "Latest reported block count · current sweep";
  if (stage?.id === "fibres") return "Committed AFV source blocks";
  return "Latest reported tile count";
}

export function RunMonitor({
  projectId,
  runId,
  attempts,
  attemptId,
  onAttempt,
}: {
  projectId: string;
  runId: string;
  attempts: Attempt[];
  attemptId: string;
  onAttempt: (id: string) => void;
}) {
  const [stageChoice, setStageChoice] = useState("");
  const [clock, setClock] = useState(Date.now() / 1000);
  const [dismissedWarnings, setDismissedWarnings] = useState<string[]>([]);
  const client = useQueryClient();
  const query = useQuery({
    queryKey: ["run-monitoring", projectId, runId, attemptId],
    queryFn: async ({ signal }) => {
      const next = await api<RunMonitoring>("run_monitoring_v1_projects__project_id__runs__run_id__monitoring_get", {
        path: { project_id: projectId, run_id: runId },
        query: { attempt_id: attemptId || undefined },
        signal,
      });
      const previous = client.getQueryData<RunMonitoring>(["run-monitoring", projectId, runId, attemptId]);
      if (previous?.attempt_id === next.attempt_id && !!previous?.historical === !!next.historical) {
        for (const stage of next.stages ?? []) {
          const old = previous?.stages.find((s) => s.id === stage.id)?.field_monitor;
          if (stage.field_monitor && !stage.field_monitor.result && old?.result?.execution_finished) {
            stage.field_monitor = { ...stage.field_monitor, result: old.result, result_retained: true };
          }
          if (
            stage.field_monitor &&
            !stage.field_monitor.sweep_history &&
            old?.sweep_history &&
            (stage.field_monitor.sweeps == null || stage.field_monitor.sweeps === old.sweep_history.sweep_budget) &&
            (stage.field_monitor.blocks_per_sweep == null ||
              stage.field_monitor.blocks_per_sweep === old.sweep_history.blocks_per_sweep)
          ) {
            stage.field_monitor = {
              ...stage.field_monitor,
              sweep_history: old.sweep_history,
              history_retained_at: old.history_retained_at ?? previous.generated_at,
            };
          } else if (stage.field_monitor?.sweep_history && old?.sweep_history) {
            const history = stage.field_monitor.sweep_history,
              saved = old.sweep_history;
            if (
              history.checkpoint_sha256 === saved.checkpoint_sha256 &&
              history.sweep_budget === saved.sweep_budget &&
              history.blocks_per_sweep === saved.blocks_per_sweep &&
              history.completed_sweeps === saved.completed_sweeps
            ) {
              const rows = history.rows.map((row) => {
                const prior = saved.rows.find((p) => p.sweep === row.sweep && p.cores === row.cores);
                if (
                  !prior ||
                  !(
                    (row.max_core_update == null && prior.max_core_update != null) ||
                    (!row.verification && prior.verification)
                  )
                )
                  return row;
                stage.field_monitor!.history_retained_at = old.history_retained_at ?? previous.generated_at;
                return {
                  ...row,
                  max_core_update: row.max_core_update ?? prior.max_core_update,
                  verification: row.verification ?? prior.verification,
                };
              });
              stage.field_monitor = { ...stage.field_monitor, sweep_history: { ...history, rows } };
            }
          }
        }
      }
      return next;
    },
    refetchInterval: 3_000,
  });
  useEffect(() => {
    setStageChoice("");
  }, [runId, attemptId]);
  useEffect(() => {
    const timer = window.setInterval(() => setClock(Date.now() / 1000), 1000);
    return () => window.clearInterval(timer);
  }, []);
  const data = query.data;
  const stage =
    data?.stages?.find((s) => s.id === stageChoice) ??
    data?.stages?.find((s) => s.state === "running") ??
    data?.stages?.find((s) => s.state !== "complete") ??
    data?.stages?.at(-1);
  const delta = data ? Math.max(0, clock - data.generated_at) : 0;
  const resources = data?.resources ?? {};
  const sampleAge = typeof resources.sampled_at === "number" ? Math.max(0, clock - resources.sampled_at) : null;
  const resource = (key: string, bytes = false) =>
    typeof resources[key] === "number"
      ? bytes
        ? formatBytes(resources[key] as number)
        : `${(resources[key] as number).toFixed(1)}%`
      : "Unavailable";
  const progress = stage?.progress
    ? stage.progress.completed
    : (stage?.counters.preparation_cycles_completed ??
      stage?.counters.blocks_in_sweep ??
      stage?.counters.source_blocks_completed ??
      stage?.counters.next_tile ??
      stage?.counters.tiles_completed);
  const total = stage?.progress
    ? stage.progress.total
    : (stage?.counters.preparation_cycles_max ??
      stage?.counters.blocks_per_sweep ??
      stage?.counters.source_blocks_total ??
      stage?.counters.total_tiles ??
      stage?.counters.tiles_total);
  const workLabel = stage?.progress
    ? `${stage.progress.phase} · ${stage.progress.unit ?? "work units"}`
    : preparationLabel(stage);
  const preparation = stage?.counters.preparation_cycles_completed != null;
  const activeStage = data?.stages?.find((s) => s.state === "running");
  const selectedAttempt = attempts.find((a) => a.id === data?.attempt_id);
  const running =
    !data?.historical &&
    (!!activeStage || selectedAttempt?.state === "RUNNING" || selectedAttempt?.state === "CLAIMED");
  const phaseEta =
    running && stage?.state === "running" && delta <= 10
      ? (stage?.progress?.eta_seconds ?? stage?.mesh_monitor?.eta_seconds ?? null)
      : null;
  const resuming = running && data?.activity === "Waiting for resumed runtime";
  const progressAt = data?.last_progress_at ?? 0;
  const reportedAge =
    data && progressAt > 0 ? Math.max(0, (data.historical ? data.generated_at : clock) - progressAt) : null;
  const stepAge = activeStage?.seconds ?? (resuming ? data?.timing.attempt_seconds : null);
  const progressAge = reportedAge === null ? null : stepAge != null ? Math.min(reportedAge, stepAge) : reportedAge;
  const newStep = running && stepAge != null && stepAge < 300;
  const quiet = running && progressAge != null && progressAge > 300;
  const hasResources = ["cpu_percent", "rss_bytes", "disk_free_bytes", "gpu_memory_bytes"].some(
    (key) => typeof resources[key] === "number",
  );
  const latestNo = Math.max(0, ...attempts.map((a) => a.attempt_no));
  const fieldResult = data?.stages.find((s) => s.id === "field")?.field_monitor?.result;
  const boundary = stage?.checkpoint?.updated_at,
    started = data?.timing.started_at;
  const boundaryEnd = running && stage?.state === "running" ? clock : data?.timing.ended_at;
  const sinceSweepSeconds =
    boundary != null &&
    Number.isFinite(boundary) &&
    started != null &&
    boundary >= started &&
    boundary <= (data?.generated_at ?? 0) &&
    boundaryEnd != null &&
    boundaryEnd >= boundary &&
    !stage?.progress_inherited &&
    !stage?.field_monitor?.result_retained
      ? boundaryEnd - boundary
      : null;
  return (
    <Panel>
      <h2 className="sr-only">Run monitor</h2>
      {query.error ? (
        <div className="space-y-2">
          <ErrorNotice error={query.error} />
          <Button size="sm" onClick={() => void query.refetch()}>
            Refresh monitor
          </Button>
        </div>
      ) : null}
      {query.isPending ? <Loading label="Loading run monitoring" /> : null}
      {data?.stages ? (
        <div className="space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0">
              <p className="text-xs text-muted-foreground">
                {data.historical ? "Historical snapshot" : stageChoice ? "Selected historical stage" : "Current step"}
              </p>
              <h3 className="mt-1 text-xl font-semibold tracking-tight">
                {resuming
                  ? "Resume startup"
                  : stageChoice
                    ? stage?.label
                    : fieldResult?.execution_finished
                      ? "Completed · " + (fieldResult.global_converged ? "converged" : "not converged")
                      : data.activity}
              </h3>
            </div>
            <div className="space-y-1 text-right">
              {!resuming && data.timing.attempt_seconds != null ? (
                <p className="text-xs text-muted-foreground">
                  This attempt · {duration(data.timing.attempt_seconds + (running ? delta : 0))}
                </p>
              ) : null}
              {phaseEta != null ? (
                <p className="text-xs">
                  <span className="text-muted-foreground">Phase time remaining</span> · {duration(phaseEta)}
                </p>
              ) : null}
              <p className="text-xs text-muted-foreground">
                Page refreshed {duration(delta)} ago{query.isError ? " · connection error" : ""}
              </p>
            </div>
          </div>
          <section aria-label="Run overview" className="space-y-4 border-y border-border py-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <Clock aria-hidden="true" className="size-4 text-muted-foreground" />
                <span className="text-sm text-muted-foreground" title="Time since run creation, including pauses">
                  Run elapsed
                </span>
                <span className="text-lg font-semibold tabular-nums">
                  {duration(data.timing.elapsed_seconds + (running ? delta : 0))}
                </span>
              </div>
              <p className="text-xs text-muted-foreground">
                <span>
                  {data.inputs.lasagna === "imported"
                    ? "Lasagna reused from imported input"
                    : `Lasagna ${data.inputs.lasagna}`}
                </span>{" "}
                · <span>Fibres {data.inputs.fibres}</span>
              </p>
            </div>
            <ol aria-label="Run stages" className="flex flex-col gap-x-4 gap-y-4 md:flex-row md:flex-wrap">
              {data.stages.map((s, index) => (
                <li key={s.id} className="flex min-w-0 flex-1 items-center gap-4 md:min-w-44">
                  <button
                    type="button"
                    aria-pressed={s.id === stage?.id}
                    aria-current={s.state === "running" ? "step" : undefined}
                    onClick={() => setStageChoice(s.id)}
                    className="flex min-w-0 flex-1 items-center gap-3 rounded-md py-1 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    <span
                      className={`flex size-9 shrink-0 items-center justify-center rounded-full border text-sm font-medium ${s.state === "running" ? "border-blue-400 bg-blue-500 text-white" : s.state === "complete" ? "border-emerald-400/40 bg-emerald-400/10 text-emerald-200" : "border-stone-500 bg-stone-800/50 text-stone-300"}`}
                    >
                      {s.state === "complete" ? <Check aria-hidden="true" className="size-4" /> : index + 1}
                    </span>
                    <span className="min-w-0">
                      <span className="block text-sm font-semibold">{s.label}</span>
                      <span className="mt-1 block text-xs text-muted-foreground">
                        <span className="capitalize">{s.state}</span>
                        {s.seconds != null ? ` · ${duration(s.seconds + (s.state === "running" ? delta : 0))}` : ""}
                        {s.mode === "imported" ? " · Imported input" : s.mode === "reused" ? " · Reused" : ""}
                      </span>
                    </span>
                  </button>
                  {index < data.stages.length - 1 ? (
                    <span aria-hidden="true" className="hidden h-px w-6 shrink-0 bg-stone-600 lg:block" />
                  ) : null}
                </li>
              ))}
            </ol>
          </section>
          {quiet ? (
            <div
              role="status"
              className="flex items-center gap-3 rounded-lg border border-amber-500/70 bg-amber-500/10 px-4 py-3"
            >
              <Clock className="size-5 shrink-0 text-amber-400" />
              <div>
                <p className="font-semibold text-amber-200">No progress update for {duration(progressAge)}</p>
                <p className="mt-0.5 text-xs text-stone-300">
                  A recent heartbeat confirms contact. It does not confirm progress or establish a stall.
                </p>
              </div>
            </div>
          ) : null}
          {data.warnings
            .filter((warning) => !((quiet || newStep) && warning.startsWith("No progress metadata update")))
            .map((warning) => {
              const key = `${runId}:${data.attempt_id}:${warning}`;
              return dismissedWarnings.includes(key) ? null : (
                <div
                  key={key}
                  role="status"
                  className="flex items-start gap-3 rounded-lg border border-amber-400/30 bg-amber-400/5 p-3 text-sm text-amber-200"
                >
                  <span className="min-w-0 flex-1 break-words">{warning}</span>
                  {warning.startsWith("disk cache entry outside its root:") ? (
                    <Button
                      variant="ghost"
                      size="sm"
                      aria-label="Dismiss saved cache error"
                      title="Dismiss this warning for this attempt"
                      onClick={() => setDismissedWarnings((old) => [...old.slice(-19), key])}
                    >
                      <X aria-hidden="true" className="size-4" />
                    </Button>
                  ) : null}
                </div>
              );
            })}
          <section aria-label="Selected stage" className="min-w-0 space-y-2">
            {fieldResult?.execution_finished &&
            (query.isError ||
              query.failureCount > 0 ||
              data.stages.find((s) => s.id === "field")?.field_monitor?.result_retained) ? (
              <p className="text-xs text-amber-200">Last measured field result · current validation unavailable.</p>
            ) : null}
            {resuming ? (
              <ResumeActivity key={`${runId}:${data.attempt_id}`} monitoring={data} />
            ) : stage ? (
              <>
                {stage.mesh_monitor ? (
                  <MeshProgress mesh={stage.mesh_monitor} live={running && stage.state === "running"} />
                ) : stage.progress ? (
                  <RuntimeProgress stage={stage} />
                ) : stage.field_monitor ? (
                  <FieldProgress
                    key={`${runId}:${data.attempt_id}:${data.historical ? "history" : "live"}:${stage.field_monitor.phase}`}
                    field={stage.field_monitor}
                    observedAt={data.generated_at}
                    now={clock}
                    live={running && stage.state === "running"}
                    complete={stage.state === "complete"}
                    sweepMaxUpdate={stage.counters.sweep_max_update}
                    sinceSweepSeconds={sinceSweepSeconds}
                  />
                ) : progress != null && total != null && total > 0 && progress <= total ? (
                  <>
                    <div className="mb-2 flex flex-wrap justify-between gap-2 text-sm">
                      <span className="text-stone-300">{workLabel}</span>
                      <span className="font-medium tabular-nums">
                        {progress.toLocaleString()} /{" "}
                        {preparation && stage.counters.preparation_cycles_min !== total
                          ? `${stage.counters.preparation_cycles_min.toLocaleString()}–`
                          : ""}
                        {total.toLocaleString()}
                      </span>
                    </div>
                    <div
                      role="progressbar"
                      aria-label={
                        preparation
                          ? "Confirmed preparation cycles"
                          : stage.id === "field"
                            ? "Blocks in current sweep"
                            : stage.id === "fibres"
                              ? "Committed AFV blocks"
                              : "Completed tiles"
                      }
                      aria-valuemin={0}
                      aria-valuemax={total}
                      aria-valuenow={progress}
                      className="h-2.5 overflow-hidden rounded-full bg-white/10"
                    >
                      <div
                        className="h-full rounded-full bg-blue-400"
                        style={{ width: `${(100 * progress) / total}%` }}
                      />
                    </div>
                    <p className="text-xs text-muted-foreground">
                      {preparation && stage.counters.preparation_cycles_min !== total ? "Up to " : ""}
                      {(total - progress).toLocaleString()} remaining
                    </p>
                    {progress === total && stage.state !== "complete" ? (
                      <p className="pt-1 text-sm font-semibold">
                        Phase counter complete. Stage completion is not confirmed.
                      </p>
                    ) : null}
                  </>
                ) : (
                  <p className="text-sm text-muted-foreground">Progress has not been measured for this step yet.</p>
                )}
                {stage.field_monitor && stage.id === "field" ? (
                  <FieldSweepHistory field={stage.field_monitor} stale={query.isError || query.failureCount > 0} />
                ) : null}
                {stage.counters.nonconverged_solves > 0 ? (
                  <p className="text-sm text-amber-200">
                    Local tolerance not reached in {stage.counters.nonconverged_solves} committed solves. Execution
                    completion is separate.
                  </p>
                ) : null}
                {stage.progress_inherited && !stage.progress && stage.mode !== "reused" ? (
                  <p className="text-xs text-amber-200">
                    Saved checkpoint · retained work, not new work in this attempt.
                  </p>
                ) : null}
                <details className="text-xs text-muted-foreground">
                  <summary className="cursor-pointer py-1">Stage details</summary>
                  <div className="space-y-3 py-3">
                    <p>{stage.detail}</p>
                    <KeyValue
                      rows={[
                        ["Stage elapsed", duration(stage.seconds)],
                        ["Attempt elapsed", duration(data.timing.attempt_seconds)],
                        ["Queue time", duration(data.timing.queue_seconds)],
                        ...Object.entries(stage.counters).map(
                          ([key, value]) =>
                            [metricLabel(key), value.toLocaleString(undefined, { maximumSignificantDigits: 6 })] as [
                              string,
                              string,
                            ],
                        ),
                      ]}
                    />
                    <p>Stage counters are not overall completion or scientific convergence.</p>
                    {stage.checkpoint ? (
                      <div>
                        <p className="break-all font-mono">{stage.checkpoint.file}</p>
                        <p>{stage.checkpoint.note}</p>
                      </div>
                    ) : null}
                  </div>
                </details>
              </>
            ) : (
              <Empty title="Waiting for a current-step report" />
            )}
          </section>
          <details className="text-xs text-muted-foreground">
            <summary className="cursor-pointer py-1">Run history &amp; retained checkpoints</summary>
            <div className="mt-3 space-y-3">
              <Select
                aria-label="Monitor attempt"
                value={attemptId}
                onChange={(e) => onAttempt(e.target.value)}
                className="max-w-56"
              >
                <option value="">Latest attempt{latestNo ? ` · #${latestNo}` : ""}</option>
                {[...attempts]
                  .sort((a, b) => b.attempt_no - a.attempt_no)
                  .map((a) => (
                    <option key={a.id} value={a.id}>
                      Attempt #{a.attempt_no} · {a.state.toLowerCase()}
                    </option>
                  ))}
              </Select>
            </div>
          </details>
          <Collapsible className="rounded-lg border border-border">
            <CollapsibleTrigger className="flex w-full flex-wrap items-center gap-3 px-4 py-3 text-left text-sm [&[data-state=open]>svg:last-child]:rotate-180">
              <Cpu className="size-5" />
              <span className="font-semibold">Resources</span>
              <span className="border-l border-border pl-3 text-xs text-muted-foreground">
                {!hasResources
                  ? "Telemetry unavailable"
                  : sampleAge == null
                    ? "Sample time unavailable"
                    : `Sample ${duration(sampleAge)} ago${sampleAge > 30 ? " · stale" : ""}`}
              </span>
              <ChevronDown className="ml-auto size-4" />
            </CollapsibleTrigger>
            <CollapsibleContent>
              <section aria-label="Run resources" className="border-t border-border p-4">
                <div className="grid grid-cols-2 gap-4 text-sm md:grid-cols-3 xl:grid-cols-6">
                  {[
                    ["Process-group CPU", resource("cpu_percent")],
                    ["Process-group RAM", resource("rss_bytes", true)],
                    ["Process GPU memory", resource("gpu_memory_bytes", true)],
                    ["Host GPU max utilization", resource("host_gpu_max_utilization_percent")],
                    ["Output disk free · host", resource("disk_free_bytes", true)],
                    ["Process I/O written", resource("write_bytes", true)],
                  ].map(([name, value]) => (
                    <div key={name}>
                      <p className="text-xs text-muted-foreground">{name}</p>
                      <p className="mt-1 font-mono">{value}</p>
                    </div>
                  ))}
                </div>
                <p className="mt-3 text-xs text-muted-foreground">
                  CPU can exceed 100% across cores. Host GPU and disk measurements include other work. Unavailable
                  metrics do not mean zero usage.
                </p>
              </section>
            </CollapsibleContent>
          </Collapsible>
          {data.diagnostics.length ? (
            <details className="text-sm text-muted-foreground">
              <summary className="cursor-pointer">Monitoring limitations · {data.diagnostics.length}</summary>
              <ul className="mt-2 space-y-1">
                {data.diagnostics.map((text, i) => (
                  <li key={i}>{text}</li>
                ))}
              </ul>
            </details>
          ) : null}
        </div>
      ) : !query.isPending && !query.error ? (
        <Empty title="Stage telemetry unavailable">
          This runtime has not reported monitoring metadata. Logs and lifecycle actions remain available.
        </Empty>
      ) : null}
    </Panel>
  );
}
