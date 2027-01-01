import { useEffect, useRef, useState, type ReactNode } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { newIdempotencyKey } from "../api/idempotency";
import type { EngineAttemptReport, EngineEvent, EngineEvents } from "../api/schema";
import { AttemptHistory, EngineProducts } from "../screens/Engine";
import type { EngineOperation, EngineRun } from "../screens/engineHelpers";
import { Square } from "lucide-react";
import { Badge, Button, ErrorNotice, Loading, Panel, useConfirm, useProject } from "../ui";
import { ProgressBar } from "./ui/progress";
import { extractLatestNativeProgress, formatSpan, isNativeTerminal, nativeStatusTone } from "./nativeMonitorHelpers";

export function NativeRunMonitor({
  projectId,
  runId,
  title = "C++ engine run",
  actions,
}: {
  projectId: string;
  runId: string;
  title?: string;
  actions?: ReactNode;
}) {
  const path = { project_id: projectId, run_id: runId };
  const stopKey = useRef<{ attempt: string; key: string } | null>(null);
  const { role } = useProject();
  const confirm = useConfirm();
  const canOperate = role === "operator" || role === "admin";
  const [eventCursor, setEventCursor] = useState(0);
  const [seenEvents, setSeenEvents] = useState<EngineEvent[]>([]);

  const run = useQuery({
    queryKey: ["engine", projectId, runId],
    queryFn: () =>
      api<EngineRun>("get_engine_run_v1_projects__project_id__engine_runs__run_id__get", {
        path,
      }),
    refetchInterval: (q) =>
      ["QUEUED", "RUNNING", "STOP_REQUESTED"].includes(q.state.data?.status ?? "") ? 1200 : false,
    retry: false,
  });

  const runtime = useQuery({
    queryKey: ["engine-runtime"],
    queryFn: () =>
      api<{ operations: EngineOperation[]; native_operations?: EngineOperation[] }>("operations_v1_operations_get"),
    retry: false,
  });

  const data = run.data;
  const attemptId = data?.attempt_id ?? "";
  const active = Boolean(data && !isNativeTerminal(data.status) && data.status !== "PAUSED");

  const report = useQuery({
    queryKey: ["engine-report", projectId, runId, attemptId],
    enabled: Boolean(attemptId),
    queryFn: () =>
      api<EngineAttemptReport>(
        "engine_attempt_report_v1_projects__project_id__engine_runs__run_id__attempts__attempt_id__report_get",
        { path: { ...path, attempt_id: attemptId } },
      ),
    refetchInterval: (q) => (q.state.data?.terminal === false ? 2500 : false),
    retry: false,
  });

  useEffect(() => {
    setEventCursor(0);
    setSeenEvents([]);
  }, [projectId, runId, attemptId]);

  const events = useQuery({
    queryKey: ["engine-events-monitor", projectId, runId, attemptId, eventCursor],
    enabled: Boolean(attemptId),
    queryFn: () =>
      api<EngineEvents>(
        "engine_attempt_events_v1_projects__project_id__engine_runs__run_id__attempts__attempt_id__events_get",
        { path: { ...path, attempt_id: attemptId }, query: { cursor: eventCursor, limit: 100 } },
      ),
    refetchInterval: (q) => (q.state.data?.terminal === false ? 2500 : false),
    retry: false,
  });

  useEffect(() => {
    const batch = events.data?.events;
    if (batch?.length) {
      setSeenEvents((prev) => [...prev.slice(-200), ...batch]);
    }
    const next = events.data?.next_cursor;
    if (next != null && next > eventCursor) {
      setEventCursor(next);
    }
  }, [events.data, eventCursor]);

  const stop = useMutation({
    mutationFn: () => {
      if (!data) throw new Error("Run metadata is unavailable.");
      if (stopKey.current?.attempt !== data.attempt_id) {
        stopKey.current = { attempt: data.attempt_id, key: newIdempotencyKey() };
      }
      return api<EngineRun>("continue_engine_run_v1_projects__project_id__engine_runs__run_id__post", {
        path,
        headers: { "Idempotency-Key": stopKey.current.key },
        body: { action: "stop", expected_attempt_id: data.attempt_id },
      });
    },
    onSuccess: async () => {
      stopKey.current = null;
      await run.refetch();
    },
  });

  const operations = runtime.data?.native_operations ?? runtime.data?.operations ?? [];
  const selectedOp = operations.find((op) => op.invocation === data?.operation);
  const progress = extractLatestNativeProgress(events.data?.events?.length ? events.data.events : seenEvents);
  const warningsCount = report.data?.warnings.length ?? 0;
  const errorsCount = report.data?.errors.length ?? 0;
  const canStop =
    canOperate &&
    Boolean(selectedOp?.resume) &&
    Boolean(data && ["QUEUED", "RUNNING"].includes(data.status) && !data.command.endsWith("verify"));

  return (
    <Panel title={title} actions={actions}>
      {run.isPending ? <Loading label="Loading native run status" /> : null}
      {run.error ? <ErrorNotice error={run.error} onRetry={() => void run.refetch()} /> : null}
      {stop.error ? <ErrorNotice error={stop.error} onRetry={() => stop.mutate()} /> : null}
      {data ? (
        <div className="space-y-4">
          {report.error ? <ErrorNotice error={report.error} onRetry={() => void report.refetch()} /> : null}
          {events.error ? <ErrorNotice error={events.error} onRetry={() => void events.refetch()} /> : null}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-medium">{data.command}</span>
              <Badge tone={nativeStatusTone(data.status)}>
                <span role="status">{data.status}</span>
              </Badge>
              {report.data?.elapsed_s != null ? (
                <span className="text-xs text-muted-foreground tabular-nums">{formatSpan(report.data.elapsed_s)}</span>
              ) : null}
              {warningsCount > 0 ? <Badge tone="warn">{warningsCount} warnings</Badge> : null}
              {errorsCount > 0 ? <Badge tone="bad">{errorsCount} errors</Badge> : null}
            </div>
            {canStop ? (
              <Button
                size="sm"
                variant="subtle"
                disabled={stop.isPending}
                className="border border-red-500/70 bg-transparent text-red-400 hover:bg-red-500/10 dark:border-red-500/70 dark:bg-transparent dark:text-red-400 dark:hover:bg-red-500/10"
                onClick={async () => {
                  const ok = await confirm({
                    title: "Request stop for this job?",
                    description: `Send a stop signal to ${data.command} (${data.status.toLowerCase()})? Active work will halt at the next safe checkpoint.`,
                    confirmLabel: "Request stop",
                    tone: "danger",
                  });
                  if (ok) stop.mutate();
                }}
              >
                <Square className="size-3.5" aria-hidden="true" />
                Request stop
              </Button>
            ) : null}
          </div>

          <div className="space-y-1 break-all font-mono text-xs text-muted-foreground">
            <p>Engine SHA-256 · {data.binary_sha256}</p>
            {data.cuda_sha256 ? <p>CUDA field plugin SHA-256 · {data.cuda_sha256}</p> : null}
            {data.surface_cuda_sha256 ? <p>GPU surface plugin SHA-256 · {data.surface_cuda_sha256}</p> : null}
            {data.cudss_sha256 ? <p>cuDSS plugin SHA-256 · {data.cudss_sha256}</p> : null}
          </div>

          {progress ? (
            <div className="space-y-1">
              <div className="flex flex-wrap justify-between gap-2 text-sm">
                <span className="text-stone-300">Stage · {progress.stage}</span>
                <span className="font-medium tabular-nums">
                  {progress.done} / {progress.total}
                  {progress.percent != null ? ` · ${progress.percent}%` : ""}
                </span>
              </div>
              <ProgressBar
                aria-label={`Progress for ${progress.stage}`}
                aria-valuemin={0}
                aria-valuemax={progress.total}
                aria-valuenow={progress.done}
                value={progress.percent ?? 0}
              />
              {active && progress.etaSeconds != null ? (
                <p className="text-xs text-muted-foreground">About {formatSpan(progress.etaSeconds)} remaining</p>
              ) : null}
            </div>
          ) : null}

          {report.data?.stages.length ? (
            <div className="flex flex-wrap gap-2" aria-label="Reported stages">
              {report.data.stages.map((stage) => (
                <Badge key={stage} tone={data.status === "SUCCEEDED" ? "good" : "neutral"}>
                  {stage}
                </Badge>
              ))}
            </div>
          ) : null}

          {data.diagnostic ? (
            <p role="alert" className="text-sm text-amber-200">
              {data.diagnostic.field}: {data.diagnostic.hint} Attempt: {data.attempt_id}
            </p>
          ) : null}

          {data.result ? (
            <details className="text-xs">
              <summary className="cursor-pointer py-1">Verified result JSON</summary>
              <pre className="mt-2 max-h-64 overflow-auto rounded border p-3 font-mono text-xs">
                {JSON.stringify(data.result, null, 2)}
              </pre>
            </details>
          ) : null}

          <EngineProducts key={`prod:${data.attempt_id}`} project={projectId} run={data} />
          <AttemptHistory key={`hist:${data.attempt_id}`} project={projectId} run={data} initialView="report" />
        </div>
      ) : null}
    </Panel>
  );
}
