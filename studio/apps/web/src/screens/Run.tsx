import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, apiBlob, downloadBlob, openRunEvents, type StreamEvent } from "../api/client";
import type { Artifact, Attempt, Logs, Run, RunState, RunMonitoring } from "../api/types";
import {
  Badge,
  Button,
  Empty,
  ErrorNotice,
  InlineNotice,
  KeyValue,
  Loading,
  PageHeader,
  Panel,
  Select,
  StudioViewToggle,
  Input,
  formatBytes,
  formatDate,
  pretty,
  stateTone,
  useConfirm,
  useProject,
  useStudioView,
} from "../ui";
import { isNativeEngine, Link, navigate } from "../router";
import { Tabs } from "radix-ui";
import { RunMonitor } from "../components/RunMonitor";
import { RunsRail, isTerminalRunState } from "./Runs";
import { ParameterField, coerceParameters, type FormValue } from "./Plan";
import { LasagnaProgress } from "../components/LasagnaProgress";
import { FibreProgress } from "../components/FibreProgress";
import { FieldActivity } from "../components/FieldProgress";
import { Collapsible, CollapsibleTrigger, CollapsibleContent } from "../components/ui/collapsible";
import {
  ArrowLeft,
  Eye,
  Terminal,
  FileBox,
  Layers,
  TriangleAlert,
  RefreshCw,
  ChevronDown,
  Download,
  ExternalLink,
  Circle,
  Square,
  Search,
  Pause,
  Play,
} from "lucide-react";
import { displayState } from "./screenHelpers";

interface ActionRecord {
  id: string;
  action: string;
  state: string;
  result: Record<string, unknown> | null;
  created_by: string;
  created_at: string;
}

interface RunDetail extends Run {
  attempts: Attempt[];
  actions: ActionRecord[];
}

const STAGE_LABELS: Record<string, string> = {
  "wf.prepare": "prepare",
  "wf.fibres": "fibres",
  "wf.field": "field",
  "wf.mesh": "mesh",
  "wf.flatten": "flatten",
  "wf.assemble": "assemble",
  "wf.render": "render",
  "wf.status": "status",
  "wf.scroll_tiles": "scroll tiles",
  "wf.field_advice": "field advice (read-only)",
};
const ACTION_LABELS: Record<string, string> = {
  stop: "Stop run",
  resume: "Resume",
  cancel: "Cancel",
  force_kill: "Force kill",
  retry: "Retry",
  requeue: "Requeue",
  mark_terminated: "Mark terminated",
  export: "Export",
  clone: "Clone",
};

const DESTRUCTIVE = new Set(["force_kill", "mark_terminated", "cancel"]);
// Shown beside the title; the rest of the allowed actions go under "More actions".
const PRIMARY_ACTIONS = new Set(["stop", "resume", "retry"]);

export function RunScreen({ runId }: { runId: string }) {
  const { project, role } = useProject();
  const confirm = useConfirm();
  const view = useStudioView();
  const native = isNativeEngine();
  const client = useQueryClient();
  const [stream, setStream] = useState<Logs["stream"]>("both");
  const [attemptId, setAttemptId] = useState("");
  const [stageOperation, setStageOperation] = useState("");
  const [stageValues, setStageValues] = useState<Record<string, FormValue>>({});
  const [stageError, setStageError] = useState<string | null>(null);
  const [resumeValues, setResumeValues] = useState<Record<string, FormValue>>({});
  const [resumeError, setResumeError] = useState<string | null>(null);
  const [following, setFollowing] = useState(true);
  const [searchOutput, setSearchOutput] = useState("");
  const [streaming, setStreaming] = useState(true);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [terminal, setTerminal] = useState<string | null>(null);
  const [liveEvents, setLiveEvents] = useState<StreamEvent[]>([]);
  const [actionError, setActionError] = useState<unknown>(null);
  const [activityTab, setActivityTab] = useState("logs");
  const [additionalSweeps, setAdditionalSweeps] = useState("4");
  const logRef = useRef<HTMLPreElement>(null);
  const monitoring = useQuery<RunMonitoring>({
    queryKey: ["run-monitoring", project.id, runId, attemptId],
    enabled: false,
    queryFn: ({ signal }) =>
      api<RunMonitoring>("run_monitoring_v1_projects__project_id__runs__run_id__monitoring_get", {
        path: { project_id: project.id, run_id: runId },
        query: { attempt_id: attemptId || undefined },
        signal,
      }),
  });

  const run = useQuery({
    queryKey: ["run", project.id, runId],
    queryFn: () =>
      api<RunDetail>("get_run_v1_projects__project_id__runs__run_id__get", {
        path: { project_id: project.id, run_id: runId },
      }),
    refetchInterval: (query) => (isTerminalRunState(query.state.data?.state) ? false : 2_500),
  });
  const state = useQuery({
    queryKey: ["run-state", project.id, runId],
    queryFn: () =>
      api<RunState>("run_state_v1_projects__project_id__runs__run_id__state_get", {
        path: { project_id: project.id, run_id: runId },
      }),
    refetchInterval: (query) => (isTerminalRunState(query.state.data?.state ?? run.data?.state) ? false : 3_000),
  });
  const current = state.data ?? run.data;
  const runActive = !isTerminalRunState(current?.state);
  const events = useQuery({
    queryKey: ["run-events", project.id, runId],
    queryFn: () =>
      api<{ events: StreamEvent[]; run_id: string }>("run_events_v1_projects__project_id__runs__run_id__events_get", {
        path: { project_id: project.id, run_id: runId },
        query: { limit: 500 },
      }),
  });
  const logs = useQuery({
    queryKey: ["run-logs", project.id, runId, stream, attemptId],
    queryFn: () =>
      api<Logs>("run_logs_v1_projects__project_id__runs__run_id__logs_get", {
        path: { project_id: project.id, run_id: runId },
        query: { stream, limit: 1 << 16, tail: true, attempt_id: attemptId || undefined },
      }),
    refetchInterval: following && runActive ? 2_500 : false,
  });
  const artifacts = useQuery({
    queryKey: ["run-artifacts", project.id, runId],
    queryFn: () =>
      api<{ artifacts: Artifact[] }>("list_artifacts_v1_projects__project_id__artifacts_get", {
        path: { project_id: project.id },
        query: { run_id: runId, limit: 200 },
      }),
    refetchInterval: runActive ? 5_000 : false,
  });
  const preparation = monitoring.data?.stages.find((stage) => stage.id === "prepare");
  const fibreStage = monitoring.data?.stages.find((stage) => stage.id === "fibres");
  const fieldStage = monitoring.data?.stages.find((stage) => stage.id === "field");
  const runtimeStage = monitoring.data?.stages.find((stage) => stage.state === "running" && stage.progress);
  const showFibres =
    preparation?.state === "complete" &&
    fibreStage &&
    fibreStage.state !== "pending" &&
    (!fieldStage || fieldStage.state === "pending");
  // Shared input-reader messages lack stage identity; do not assign historical reads to fibres.
  const displayLogs = (logs.data?.data ?? "").replace(
    /^\[prepare\] Lasagna (grad_mag|nx|ny|cos):/gm,
    "[Lasagna input] $1:",
  );
  const fieldNumerics = run.data?.latest_attempt?.observation?.progress?.field;
  const noReceipt = current?.state === "EXITED_NO_RECEIPT";
  useEffect(() => {
    if (
      current?.execution_state === "FAILED" ||
      current?.state === "FAILED" ||
      current?.state === "EXITED_NO_RECEIPT"
    ) {
      setStream("stderr");
      setActivityTab("logs");
    }
  }, [runId, current?.execution_state, current?.state]);

  const mergeEvents = (incoming: StreamEvent[]) => {
    if (!incoming.length) return;
    setLiveEvents((previous) => {
      const map = new Map(previous.map((event) => [event.id, event]));
      for (const event of incoming) map.set(event.id, event);
      return [...map.values()].sort((a, b) => a.id - b.id);
    });
  };

  useEffect(() => {
    if (events.data?.events) mergeEvents(events.data.events);
  }, [events.data]);

  useEffect(() => {
    if (!streaming) return;
    setStreamError(null);
    const close = openRunEvents(project.id, runId, {
      onEvent: (event) => mergeEvents([event]),
      onTerminal: (finalState) => {
        setTerminal(finalState);
        void client.invalidateQueries({ queryKey: ["run", project.id, runId] });
        void client.invalidateQueries({ queryKey: ["run-state", project.id, runId] });
        void client.invalidateQueries({ queryKey: ["run-logs", project.id, runId] });
        void client.invalidateQueries({ queryKey: ["run-artifacts", project.id, runId] });
      },
      onError: (error) => setStreamError(error.message),
    });
    return close;
  }, [project.id, runId, streaming, client]);

  useEffect(() => {
    const element = logRef.current;
    if (!element || !following) return;
    element.scrollTop = element.scrollHeight;
  }, [logs.data?.data, stream, following, activityTab]);

  useEffect(() => {
    setAttemptId("");
    setSearchOutput("");
    setFollowing(true);
    setLiveEvents([]);
    setTerminal(null);
    setActivityTab("logs");
  }, [project.id, runId]);

  const act = useMutation({
    mutationFn: (request: string | { action: string; payload: Record<string, unknown> }) =>
      api("run_action_v1_projects__project_id__runs__run_id__actions_post", {
        path: { project_id: project.id, run_id: runId },
        body: {
          action: typeof request === "string" ? request : request.action,
          expected_revision: current?.revision ?? 0,
          payload: typeof request === "string" ? {} : request.payload,
        },
      }),
    onSuccess: () => {
      setActionError(null);
      void client.invalidateQueries({ queryKey: ["run", project.id, runId] });
      void client.invalidateQueries({ queryKey: ["run-state", project.id, runId] });
      void client.invalidateQueries({ queryKey: ["run-events", project.id, runId] });
      void client.invalidateQueries({ queryKey: ["run-monitoring", project.id, runId] });
    },
    onError: (error) => setActionError(error),
  });

  if (run.isPending) return <Loading label="Loading run" />;
  if (run.error) return <ErrorNotice error={run.error} onRetry={() => void run.refetch()} />;
  if (!run.data || !current) return <Empty title="Run not found" />;

  const detail = run.data;
  const canOperate = role === "operator" || role === "admin";
  const allEvents = [...(events.data?.events ?? []), ...liveEvents].sort((a, b) => a.id - b.id);
  const uniqueEvents = allEvents.filter((event, index, array) => index === 0 || array[index - 1].id !== event.id);
  const latestAttempt =
    detail.latest_attempt ??
    detail.attempts.reduce<Attempt | null>(
      (latest, attempt) => (!latest || attempt.attempt_no > latest.attempt_no ? attempt : latest),
      null,
    );
  const runReceipt = latestAttempt?.observation?.receipts?.run;
  const receiptError = runReceipt && typeof runReceipt === "object" && "error" in runReceipt ? runReceipt.error : null;
  const failureReason = latestAttempt?.reason || (typeof receiptError === "string" ? receiptError : null);
  const failed = current.state === "FAILED" || current.execution_state === "FAILED";
  const metadataOnly =
    !!artifacts.data?.artifacts.length &&
    artifacts.data.artifacts.every((a) => ["run_receipt", "identity_receipt"].includes(a.kind));
  const fieldResult =
    !monitoring.data?.historical &&
    monitoring.data?.attempt_id === latestAttempt?.id &&
    ["PAUSED", "COMPLETED"].includes(current.state)
      ? fieldStage?.field_monitor?.result
      : null;
  const finishedField = fieldResult?.execution_finished;
  const support = fieldResult?.continuation;
  const currentFieldEvidence =
    !!fieldResult &&
    !fieldStage?.field_monitor?.result_retained &&
    !monitoring.isError &&
    monitoring.failureCount === 0 &&
    Date.now() / 1000 - (monitoring.data?.generated_at ?? 0) <= 10;
  const extra = Number(additionalSweeps);
  const validExtra =
    /^\d+$/.test(additionalSweeps) &&
    Number.isSafeInteger(extra) &&
    extra > 0 &&
    extra + (fieldResult?.sweep_budget ?? 0) <= (support?.max_total ?? 1048576);

  const visibleActions = (current.allowed_actions ?? []).filter(
    (action) => action !== "stage" && !(finishedField && action === "resume"),
  );
  const primaryActions = visibleActions.filter((action) => PRIMARY_ACTIONS.has(action));
  const otherActions = visibleActions.filter((action) => !PRIMARY_ACTIONS.has(action));
  const renderAction = (action: string) => (
    <Button
      key={action}
      size="sm"
      variant={DESTRUCTIVE.has(action) ? "danger" : action === "resume" || action === "retry" ? "primary" : "subtle"}
      disabled={act.isPending}
      className={
        action === "stop"
          ? "border border-red-500/70 bg-transparent text-red-400 hover:bg-red-500/10 dark:border-red-500/70 dark:bg-transparent dark:text-red-400 dark:hover:bg-red-500/10"
          : undefined
      }
      onClick={async () => {
        if (DESTRUCTIVE.has(action)) {
          const label = ACTION_LABELS[action] ?? action;
          const detailsByAction: Record<string, { title: string; description: string; confirmLabel: string }> = {
            force_kill: {
              title: "Force kill this run?",
              description: `Immediately terminate "${detail.name}" without waiting for a clean checkpoint. In-flight progress may be lost.`,
              confirmLabel: "Force kill",
            },
            mark_terminated: {
              title: "Mark run as terminated?",
              description: `Mark "${detail.name}" as terminated in Studio. Use this only if the underlying process is no longer running.`,
              confirmLabel: "Mark terminated",
            },
            cancel: {
              title: "Cancel this run?",
              description: `Cancel "${detail.name}" and stop any queued or active execution. This cannot be undone.`,
              confirmLabel: "Cancel run",
            },
          };
          const copy = detailsByAction[action] ?? {
            title: `${label} this run?`,
            description: `Apply "${label}" to "${detail.name}"? This cannot be undone.`,
            confirmLabel: label,
          };
          const ok = await confirm({ ...copy, tone: "danger" });
          if (!ok) return;
        }
        act.mutate(action);
      }}
    >
      {action === "stop" ? <Square className="size-3.5" /> : null}
      {ACTION_LABELS[action] ?? action}
    </Button>
  );

  const showResumeOptions = Boolean(
    canOperate &&
    (current.allowed_actions ?? []).includes("resume") &&
    !finishedField &&
    Object.keys(detail.resume_parameters ?? {}).length,
  );
  const showStage = Boolean(
    canOperate && (current.allowed_actions ?? []).includes("stage") && (detail.stage_operations ?? []).length,
  );
  const showContinue = Boolean(finishedField && canOperate && (current.allowed_actions ?? []).includes("resume"));

  return (
    <div className={view === "simple" ? "gap-5 xl:grid xl:grid-cols-[16rem_minmax(0,1fr)]" : ""}>
      {view === "simple" ? (
        <div className="hidden pt-3 xl:block">
          <RunsRail currentId={runId} />
        </div>
      ) : null}
      <div className="flex min-h-[calc(100dvh-6.5rem)] min-w-0 flex-col gap-5 pt-3 lg:min-h-[calc(100dvh-5rem)]">
        <PageHeader
          title={
            <span className="flex flex-wrap items-center gap-4">
              <span>{detail.name}</span>
              <Badge
                tone={current.state === "RUNNING" ? "info" : stateTone(current.state)}
                title={`Recorded lifecycle: ${current.state}`}
              >
                {current.state === "RUNNING" ? <Circle className="mr-1 size-2 fill-current" /> : null}
                {finishedField
                  ? "Completed · " + (fieldResult.global_converged ? "converged" : "not converged")
                  : displayState(current.state)}
              </Badge>
            </span>
          }
          description={`Created by ${detail.created_by} · ${formatDate(detail.created_at)} · revision ${current.revision}`}
          actions={
            <div className="flex flex-wrap items-center gap-2 sm:-translate-y-2">
              {native ? <StudioViewToggle /> : null}
              <Button variant="ghost" asChild>
                <Link to="/runs">
                  <ArrowLeft />
                  All runs
                </Link>
              </Button>
              <Button variant="subtle" asChild>
                <Link to={`/viewer?run=${runId}`}>
                  <Eye />
                  Open viewer
                </Link>
              </Button>
              {canOperate ? primaryActions.map((action) => renderAction(action)) : null}
              {canOperate && otherActions.length ? (
                <details className="relative">
                  <summary className="flex h-8 cursor-pointer list-none items-center gap-1 rounded-md border border-border px-3 text-sm hover:bg-white/5">
                    More actions
                    <ChevronDown className="size-3.5" aria-hidden="true" />
                  </summary>
                  <div className="absolute right-0 z-20 mt-2 flex min-w-44 flex-col gap-2 rounded-md border border-border bg-popover p-2 shadow-lg">
                    {otherActions.map((action) => renderAction(action))}
                  </div>
                </details>
              ) : null}
            </div>
          }
        />

        {failed || noReceipt ? (
          <div
            role="alert"
            className="flex flex-wrap items-start gap-3 rounded-xl border border-rose-400/30 bg-rose-400/5 p-5"
          >
            <TriangleAlert className="mt-0.5 size-5 shrink-0 text-rose-300" aria-hidden="true" />
            <div className="min-w-0 flex-1">
              <h2 className="font-semibold text-rose-200">
                {noReceipt ? "Process exited without a receipt" : "Execution failed"}
              </h2>
              <p className="mt-1 break-words text-sm text-stone-300">
                {failureReason ||
                  (noReceipt
                    ? "The process ended without a recognized result receipt. Check stderr below; this does not confirm successful computation."
                    : "The worker reported a failure. Check the error log below for details before retrying.")}
              </p>
              {noReceipt ? (
                <p className="mt-2 text-sm text-stone-300">Exit code: {latestAttempt?.exit_code ?? "unknown"}</p>
              ) : null}
              {failureReason?.includes("insufficient disk space") ? (
                <p className="mt-2 text-sm text-stone-300">
                  Review the ROI and storage requirements before retrying. Retrying unchanged parameters will fail
                  again.
                </p>
              ) : null}
            </div>
            <Button
              size="sm"
              onClick={() => {
                setStream("stderr");
                setActivityTab("logs");
                window.requestAnimationFrame(() =>
                  logRef.current?.scrollIntoView({ block: "center", behavior: "smooth" }),
                );
              }}
            >
              Show error log
            </Button>
          </div>
        ) : null}

        {actionError ? <ErrorNotice error={actionError} /> : null}
        {act.data && typeof act.data === "object" && "result" in (act.data as Record<string, unknown>) ? (
          <InlineNotice as="p" tone="status" className="text-xs text-muted-foreground">
            Action accepted.
          </InlineNotice>
        ) : null}

        <RunMonitor
          projectId={project.id}
          runId={runId}
          attempts={detail.attempts}
          attemptId={attemptId}
          onAttempt={setAttemptId}
          active={runActive}
        />
        {showContinue && fieldResult ? (
          <Panel title="Continue from the saved field checkpoint">
            <form
              className="space-y-3"
              onSubmit={(event) => {
                event.preventDefault();
                if (!validExtra || !support?.available || !currentFieldEvidence || act.isPending) return;
                act.mutate({ action: "resume", payload: { additional_field_sweeps: extra } });
              }}
            >
              <label className="block max-w-64 text-sm">
                Additional sweeps
                <Input
                  type="number"
                  min={1}
                  max={(support?.max_total ?? 1048576) - fieldResult.sweep_budget}
                  step={1}
                  value={additionalSweeps}
                  onChange={(event) => setAdditionalSweeps(event.target.value)}
                  disabled={act.isPending || !support?.available || !currentFieldEvidence}
                  className="mt-2"
                />
              </label>
              {validExtra ? (
                <p className="text-sm tabular-nums">
                  {fieldResult.completed_sweeps} completed + {extra} additional = {fieldResult.sweep_budget + extra}{" "}
                  total
                </p>
              ) : (
                <InlineNotice as="p" tone="error" className="text-sm text-amber-200">
                  Enter a positive whole number within the sweep limit.
                </InlineNotice>
              )}
              <p className="text-sm text-muted-foreground">
                Reuse CT, fibres and the current field. Precision, GPU and tolerance stay unchanged. Stops at field;
                more sweeps do not guarantee convergence.
              </p>
              {!support?.available ? (
                <p className="text-sm text-amber-200">
                  {support?.reason ?? "This server has not enabled field continuation."}
                </p>
              ) : null}
              <div className="flex flex-wrap items-center gap-3">
                <Button
                  type="submit"
                  disabled={!validExtra || !support?.available || !currentFieldEvidence || act.isPending}
                >
                  Run additional sweeps
                </Button>
                {validExtra ? (
                  <span className="text-xs text-muted-foreground tabular-nums">
                    Will run {extra} additional sweeps ({fieldResult.sweep_budget + extra} total) with unchanged inputs,
                    precision, and tolerance.
                  </span>
                ) : null}
              </div>
            </form>
          </Panel>
        ) : null}

        <div className="space-y-4">
          <Panel
            title="Activity"
            icon={<Terminal className="size-5" />}
            className="self-stretch [&_[data-slot=card-header]]:border-b-0 [&_[data-slot=card-header]]:pb-0 [&>[data-slot=card-content]]:flex [&>[data-slot=card-content]]:flex-1 [&>[data-slot=card-content]]:flex-col [&>[data-slot=card-content]]:pt-3"
          >
            <details open={Boolean(displayLogs) || current.state !== "RUNNING"}>
              <summary className="cursor-pointer py-1 text-sm text-muted-foreground">Logs &amp; run history</summary>
              <Tabs.Root value={activityTab} onValueChange={setActivityTab} className="mt-3 flex flex-1 flex-col">
                <Tabs.List aria-label="Run activity" className="mb-4 flex flex-wrap gap-1 border-b border-border pb-3">
                  {[
                    ["logs", "Logs"],
                    ["events", `Events (${uniqueEvents.length})`],
                    ["attempts", `Attempts (${detail.attempts.length})`],
                    ["actions", `Actions (${detail.actions.length})`],
                    ["configuration", "Configuration"],
                  ].map(([value, label]) => (
                    <Tabs.Trigger
                      key={value}
                      value={value}
                      className="rounded-md px-3 py-1.5 text-sm text-stone-300 hover:bg-white/5 data-[state=active]:bg-stone-100 data-[state=active]:text-stone-950"
                    >
                      {label}
                    </Tabs.Trigger>
                  ))}
                </Tabs.List>
                <Tabs.Content value="events">
                  <Panel
                    title="Event stream"
                    actions={
                      <div className="flex items-center gap-2">
                        {streamError ? (
                          <InlineNotice as="span" tone="error" className="text-[11px] text-rose-300">
                            {streamError}
                          </InlineNotice>
                        ) : null}
                        <Button
                          size="sm"
                          variant={streaming ? "subtle" : "ghost"}
                          onClick={() => setStreaming((value) => !value)}
                        >
                          {streaming ? "Streaming" : "Reconnect"}
                        </Button>
                      </div>
                    }
                  >
                    {terminal ? (
                      <p className="mb-3 text-xs text-muted-foreground">Terminal event: {displayState(terminal)}</p>
                    ) : null}
                    {events.error ? <ErrorNotice error={events.error} /> : null}
                    {events.isPending && !uniqueEvents.length ? (
                      <Loading label="Loading events" />
                    ) : uniqueEvents.length ? (
                      <ol className="max-h-72 space-y-1 overflow-y-auto pr-1">
                        {uniqueEvents.map((event) => (
                          <li key={event.id} className="rounded-lg border border-border bg-black/20 p-3 text-sm">
                            <div className="flex flex-wrap items-baseline gap-2">
                              <span className="text-xs text-muted-foreground">#{event.id}</span>
                              <span className="font-medium text-stone-200">{event.type}</span>
                              <span className="ml-auto text-xs text-muted-foreground">
                                {formatDate(event.created_at)}
                              </span>
                            </div>
                            {Object.keys(event.payload ?? {}).length ? (
                              <details className="mt-2">
                                <summary className="cursor-pointer text-xs text-muted-foreground">
                                  Event details
                                </summary>
                                <pre className="mt-2 overflow-auto whitespace-pre-wrap break-all font-mono text-xs text-stone-300">
                                  {pretty(event.payload)}
                                </pre>
                              </details>
                            ) : null}
                          </li>
                        ))}
                      </ol>
                    ) : (
                      <Empty title="No events yet" />
                    )}
                  </Panel>
                </Tabs.Content>
                <Tabs.Content value="logs" className="flex-1 data-[state=active]:flex data-[state=active]:flex-col">
                  <div className="mb-3 flex flex-wrap items-center gap-2">
                    <div className="w-32 shrink-0">
                      <Select
                        aria-label="Log stream"
                        value={stream}
                        onChange={(event) => setStream(event.target.value as Logs["stream"])}
                        className="w-full text-xs"
                      >
                        <option value="both">All output</option>
                        <option value="stdout">stdout</option>
                        <option value="stderr">stderr</option>
                        <option value="lasagna">Lasagna inference</option>
                        <option value="lasagna_bounded">Lasagna bounded</option>
                        <option value="fibres">Fibre generator</option>
                        <option value="surfaces">Surface worker</option>
                      </Select>
                    </div>
                    <Button size="sm" variant="ghost" onClick={() => void logs.refetch()}>
                      <RefreshCw />
                      Refresh
                    </Button>
                    <label className="flex min-w-36 flex-1 items-center gap-2 rounded-md border border-input bg-ink-900 px-2.5 py-2 text-sm">
                      <Search className="size-4 shrink-0 text-muted-foreground" />
                      <input
                        aria-label="Search output"
                        placeholder="Search output…"
                        value={searchOutput}
                        onChange={(e) => setSearchOutput(e.target.value)}
                        className="min-w-0 w-full bg-transparent"
                      />
                    </label>
                    <Button size="sm" variant="subtle" onClick={() => setFollowing((value) => !value)}>
                      {following ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
                      {following ? "Pause output" : "Follow output"}
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      disabled={!logs.data?.data}
                      onClick={() =>
                        downloadBlob(
                          new Blob([logs.data?.data ?? ""], { type: "text/plain" }),
                          `${detail.name}-${attemptId || "latest"}-${stream}-tail.log`,
                        )
                      }
                    >
                      <Download />
                      Download tail
                    </Button>
                  </div>
                  {logs.error ? <ErrorNotice error={logs.error} /> : null}
                  {logs.isPending ? <Loading label="Loading logs" /> : null}
                  {monitoring.data?.activity !== "Waiting for resumed runtime" &&
                  monitoring.data?.stages.find((s) => s.id === "field" && s.state === "running")?.field_monitor ? (
                    <FieldActivity
                      key={`${runId}:${monitoring.data.attempt_id}:${fieldStage?.field_monitor?.phase}`}
                      field={monitoring.data.stages.find((s) => s.id === "field")!.field_monitor!}
                      observedAt={monitoring.data.generated_at}
                      historical={monitoring.data.historical}
                    />
                  ) : runtimeStage ||
                    monitoring.data?.activity === "Waiting for resumed runtime" ? null : showFibres ? (
                    <FibreProgress stage={fibreStage} />
                  ) : preparation?.state !== "complete" ? (
                    <LasagnaProgress
                      text={logs.data?.data ?? ""}
                      preparation={preparation}
                      running={
                        current.state === "RUNNING" && following && (!attemptId || attemptId === latestAttempt?.id)
                      }
                    />
                  ) : null}
                  {displayLogs !== (logs.data?.data ?? "") ? (
                    <p className="mb-2 text-xs text-muted-foreground">
                      Shared reader messages are labelled “Lasagna input”; their original [prepare] prefix does not
                      identify the calling stage. Download tail preserves raw logs.
                    </p>
                  ) : null}
                  <pre
                    ref={logRef}
                    role="log"
                    aria-label="Worker output"
                    tabIndex={0}
                    className="min-h-52 flex-1 basis-0 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-border bg-black/40 p-4 font-mono text-xs leading-6 text-stone-300"
                  >
                    {searchOutput
                      ? displayLogs
                          .split("\n")
                          .filter((line) => line.toLowerCase().includes(searchOutput.toLowerCase()))
                          .join("\n") || "No matches in the captured tail."
                      : displayLogs ||
                        (logs.isPending || logs.error
                          ? ""
                          : "This attempt has not emitted output in this stream. A live heartbeat does not confirm stage progress.")}
                  </pre>
                  <div className="mt-2 flex flex-wrap justify-between gap-1 text-xs text-muted-foreground">
                    <span>
                      Last log output:{" "}
                      {logs.data?.data && logs.data.updated_at
                        ? formatDate(new Date(logs.data.updated_at * 1000).toISOString())
                        : "not reported"}{" "}
                      · {!runActive ? "Run finished" : following ? "Following every 2.5s" : "Paused"}
                    </span>
                    <span
                      title={`Bounded tail · offset ${logs.data?.offset ?? 0} → ${logs.data?.next_offset ?? 0} bytes`}
                    >
                      {stream === "both" ? "Streams grouped by source, not chronological" : "Latest bounded tail"}
                    </span>
                  </div>
                </Tabs.Content>
                <Tabs.Content value="attempts">
                  <Panel title="Attempts">
                    {detail.attempts.length ? (
                      <div className="space-y-2">
                        {detail.attempts.map((attempt) => (
                          <details key={attempt.id} className="rounded-lg border border-border bg-black/20 px-4 py-3">
                            <summary className="flex cursor-pointer flex-wrap items-center gap-2 text-sm">
                              <span className="font-mono text-stone-300">#{attempt.attempt_no}</span>
                              <Badge tone={stateTone(attempt.state)} title={attempt.state}>
                                {displayState(attempt.state)}
                              </Badge>
                              <span className="text-muted-foreground">{attempt.action}</span>
                              <span className="text-text-subtle">exit {attempt.exit_code ?? "—"}</span>
                              <span className="ml-auto text-text-subtle">
                                {attempt.worker_id?.slice(0, 8) ?? "no worker"}
                              </span>
                            </summary>
                            <div className="mt-2 space-y-2 text-xs">
                              {attempt.reason ? <p className="text-rose-200/80">{attempt.reason}</p> : null}
                              {attempt.observation ? (
                                <div className="flex flex-wrap gap-1">
                                  {["execution_state", "publication_state", "numerical_state", "physical_review"].map(
                                    (key) =>
                                      attempt.observation?.[key] ? (
                                        <Badge key={key} tone={stateTone(String(attempt.observation[key]))}>
                                          {key.replace("_state", "")}: {String(attempt.observation[key])}
                                        </Badge>
                                      ) : null,
                                  )}
                                </div>
                              ) : null}
                              {attempt.compiled ? (
                                <pre className="max-h-48 overflow-auto rounded bg-black/40 p-2 font-mono text-[10px] text-teal-100/70">
                                  {attempt.compiled.argv.map((item) => JSON.stringify(item)).join(" ")}
                                </pre>
                              ) : null}
                              <details>
                                <summary className="cursor-pointer text-muted-foreground">Observation</summary>
                                <pre className="mt-1 max-h-48 overflow-auto rounded bg-black/40 p-2 font-mono text-[10px] text-muted-foreground">
                                  {pretty(attempt.observation)}
                                </pre>
                              </details>
                            </div>
                          </details>
                        ))}
                      </div>
                    ) : (
                      <Empty title="No attempts yet">A worker claim creates the first attempt.</Empty>
                    )}
                  </Panel>
                </Tabs.Content>
                <Tabs.Content value="configuration">
                  <KeyValue
                    rows={[
                      [
                        "Plan",
                        detail.plan_id ? (
                          <span className="font-mono text-xs">{detail.plan_id.slice(0, 12)}…</span>
                        ) : (
                          "—"
                        ),
                      ],
                      ["Recipe revision", detail.recipe_revision_id.slice(0, 12)],
                      ["Requested goal", detail.requested_goal],
                      ["Stop requested", detail.stop_requested ? "yes" : "no"],
                      ["Updated", formatDate(detail.updated_at)],
                    ]}
                  />
                  <Collapsible className="mt-4 rounded-lg border border-border">
                    <CollapsibleTrigger className="flex w-full items-center justify-between px-3 py-3 text-sm [&[data-state=open]>svg]:rotate-180">
                      View raw request
                      <ChevronDown className="size-4" />
                    </CollapsibleTrigger>
                    <CollapsibleContent>
                      <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-all border-t border-border bg-black/20 p-3 font-mono text-xs text-stone-300">
                        {pretty(detail.frozen_request)}
                      </pre>
                    </CollapsibleContent>
                  </Collapsible>
                </Tabs.Content>
                <Tabs.Content value="actions">
                  {detail.actions.length ? (
                    <ul className="space-y-2 text-xs">
                      {detail.actions.map((action) => (
                        <li
                          key={action.id}
                          className="flex flex-wrap items-center gap-2 rounded-lg border border-border p-3"
                        >
                          <Badge tone="neutral">{action.action}</Badge>
                          <span>{action.state}</span>
                          <span className="text-muted-foreground">{action.created_by}</span>
                          <span className="ml-auto text-muted-foreground">{formatDate(action.created_at)}</span>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="text-sm text-muted-foreground">No operator actions.</p>
                  )}
                </Tabs.Content>
              </Tabs.Root>
            </details>
          </Panel>

          <Panel title="Results & validation" icon={<Layers className="size-5" />}>
            <details open={current.state !== "RUNNING"}>
              <summary className="cursor-pointer py-1 text-sm text-muted-foreground">
                Artifacts &amp; validation details · {artifacts.data?.artifacts.length ?? 0} files
              </summary>
              <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold">
                <FileBox className="size-4" />
                Artifacts · {artifacts.data?.artifacts.length ?? 0}
              </h3>
              {artifacts.error ? <ErrorNotice error={artifacts.error} /> : null}
              {artifacts.isPending ? (
                <Loading label="Loading artifacts" />
              ) : artifacts.data?.artifacts.length ? (
                <ul className="space-y-2">
                  {artifacts.data.artifacts.map((artifact) => (
                    <li key={artifact.id} className="rounded-lg border border-border bg-black/20 p-4">
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge tone="info">{artifact.kind}</Badge>
                        <span className="break-all text-sm text-stone-200">{artifact.relative_path}</span>
                        <Badge
                          tone={artifact.verified ? "neutral" : "warn"}
                          title="Artifact integrity only; not numerical or scientific validation"
                        >
                          {artifact.verified ? "integrity verified" : "unverified"}
                        </Badge>
                        <span className="ml-auto text-xs text-muted-foreground">{formatBytes(artifact.bytes)}</span>
                      </div>
                      <div className="mt-2 flex flex-wrap gap-2">
                        {artifact.kind.includes("zarr") ? (
                          <Button
                            size="sm"
                            variant="subtle"
                            onClick={() => navigate(`/explorer?artifact=${artifact.id}`)}
                          >
                            <ExternalLink />
                            Tile preview
                          </Button>
                        ) : null}
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => {
                            void apiBlob(
                              "download_artifact_v1_projects__project_id__artifacts__artifact_id__download_get",
                              {
                                path: { project_id: project.id, artifact_id: artifact.id },
                              },
                            ).then((blob) => downloadBlob(blob, artifact.relative_path.split("/").pop() ?? "artifact"));
                          }}
                        >
                          <Download />
                          Download
                        </Button>
                        {artifact.raw_preserved ? (
                          <span className="self-center text-[10px] text-amber-200/60">raw receipt preserved</span>
                        ) : null}
                      </div>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-sm text-muted-foreground">No published artifacts yet.</p>
              )}
              <dl className="mt-4 space-y-3 border-y border-border py-4 text-sm">
                {[
                  [
                    "Execution",
                    <Badge
                      tone={current.execution_state === "RUNNING" ? "info" : stateTone(current.execution_state)}
                      title={current.execution_state}
                    >
                      {current.execution_state === "RUNNING" ? <Circle className="mr-1 size-2 fill-current" /> : null}
                      {displayState(current.execution_state)}
                    </Badge>,
                  ],
                  [
                    "Numerical measurement",
                    <Badge
                      tone={current.numerical_state === "MEASURED" ? "good" : "neutral"}
                      title={current.numerical_state}
                    >
                      {displayState(current.numerical_state)}
                    </Badge>,
                  ],
                  ...(
                    [
                      ["Local solves", fieldNumerics?.local_solves_converged],
                      ["Global equations", fieldNumerics?.global_converged],
                    ] as const
                  ).map(([label, converged]) => [
                    label,
                    <Badge tone={converged === true ? "good" : converged === false ? "warn" : "neutral"}>
                      {converged === true ? "Converged" : converged === false ? "Not converged" : "Unmeasured"}
                    </Badge>,
                  ]),
                  [
                    "Artifact publication",
                    <Badge
                      tone={current.publication_state === "PUBLISHED" && !metadataOnly ? "good" : "neutral"}
                      title={current.publication_state}
                    >
                      {metadataOnly ? "Metadata only · no field result" : displayState(current.publication_state)}
                    </Badge>,
                  ],
                  [
                    "Physical review",
                    <Badge tone="neutral" title={current.physical_review}>
                      {displayState(current.physical_review)}
                    </Badge>,
                  ],
                ].map(([label, value]) => (
                  <div key={String(label)} className="flex flex-wrap items-center justify-between gap-2">
                    <dt className="text-stone-300">{label}</dt>
                    <dd>{value}</dd>
                  </div>
                ))}
              </dl>
              <p className="mt-3 text-xs text-muted-foreground">Numerical measurement requires a verified receipt.</p>
            </details>
          </Panel>
          {showResumeOptions || showStage ? (
            <Collapsible className="rounded-xl border border-border">
              <CollapsibleTrigger className="flex min-h-12 w-full flex-wrap items-center gap-x-3 gap-y-1 px-5 py-3 text-left [&[data-state=open]>svg]:rotate-180">
                <span className="font-semibold">Continue or change this run</span>
                <span className="text-sm text-muted-foreground">
                  {[showResumeOptions ? "resume with changed options" : null, showStage ? "CLI stages" : null]
                    .filter(Boolean)
                    .join(" · ")}
                </span>
                <ChevronDown className="ml-auto size-4" aria-hidden="true" />
              </CollapsibleTrigger>
              <CollapsibleContent className="space-y-4 border-t border-border p-4">
                {showResumeOptions ? (
                  <Panel title="Resume with changed options">
                    <form
                      className="flex flex-wrap items-end gap-3"
                      onSubmit={(event) => {
                        event.preventDefault();
                        let parameters: Record<string, unknown>;
                        try {
                          parameters = coerceParameters(Object.entries(detail.resume_parameters ?? {}), resumeValues);
                        } catch (error) {
                          setResumeError(error instanceof Error ? error.message : String(error));
                          return;
                        }
                        setResumeError(null);
                        act.mutate({ action: "resume", payload: { parameters } });
                      }}
                    >
                      <div className="grid basis-full gap-4 sm:grid-cols-2">
                        {Object.entries(detail.resume_parameters ?? {}).map(([name, schema]) => (
                          <ParameterField
                            key={name}
                            name={name}
                            schema={schema}
                            required={false}
                            value={resumeValues[name]}
                            onChange={(value) => setResumeValues((current) => ({ ...current, [name]: value }))}
                          />
                        ))}
                      </div>
                      {resumeError ? (
                        <InlineNotice as="p" tone="error" className="basis-full text-sm text-rose-300">
                          {resumeError}
                        </InlineNotice>
                      ) : null}
                      <Button type="submit" size="sm" disabled={act.isPending}>
                        Resume with these options
                      </Button>
                      <p className="basis-full text-sm text-muted-foreground">
                        Leave any field blank to keep the current run settings.
                      </p>
                      <details className="basis-full text-xs text-muted-foreground">
                        <summary className="cursor-pointer select-none font-medium hover:text-stone-200">
                          Automation reference
                        </summary>
                        <p className="mt-1.5">
                          API and MCP: <code>run_action</code> with <code>resume</code> and{" "}
                          <code>payload.parameters</code>.
                        </p>
                      </details>
                    </form>
                  </Panel>
                ) : null}
                {showStage ? (
                  <Panel title="Run a CLI stage on this run">
                    <form
                      className="flex flex-wrap items-end gap-3"
                      onSubmit={(event) => {
                        event.preventDefault();
                        const operation = stageOperation || detail.stage_operations![0];
                        let parameters: Record<string, unknown>;
                        try {
                          parameters = coerceParameters(
                            Object.entries(detail.stage_parameters?.[operation] ?? {}),
                            stageValues,
                          );
                        } catch (error) {
                          setStageError(error instanceof Error ? error.message : String(error));
                          return;
                        }
                        setStageError(null);
                        act.mutate({ action: "stage", payload: { operation_id: operation, parameters } });
                      }}
                    >
                      <label className="block text-sm">
                        Command
                        <select
                          aria-label="Stage command"
                          className="mt-2 block h-9 rounded-md border border-border bg-background px-2 text-sm"
                          value={stageOperation || detail.stage_operations![0]}
                          onChange={(event) => {
                            setStageOperation(event.target.value);
                            setStageValues({});
                            setStageError(null);
                          }}
                          disabled={act.isPending}
                        >
                          {detail.stage_operations!.map((operation) => (
                            <option key={operation} value={operation}>
                              {STAGE_LABELS[operation] ?? operation}
                            </option>
                          ))}
                        </select>
                      </label>
                      {Object.entries(detail.stage_parameters?.[stageOperation || detail.stage_operations![0]] ?? {})
                        .length ? (
                        <div className="grid basis-full gap-4 sm:grid-cols-2">
                          {Object.entries(
                            detail.stage_parameters?.[stageOperation || detail.stage_operations![0]] ?? {},
                          ).map(([name, schema]) => (
                            <ParameterField
                              key={name}
                              name={name}
                              schema={schema}
                              required={false}
                              value={stageValues[name]}
                              onChange={(value) => setStageValues((current) => ({ ...current, [name]: value }))}
                            />
                          ))}
                        </div>
                      ) : null}
                      {stageError ? (
                        <InlineNotice as="p" tone="error" className="basis-full text-sm text-rose-300">
                          {stageError}
                        </InlineNotice>
                      ) : null}
                      <div className="flex flex-wrap items-center gap-3">
                        <Button type="submit" size="sm" disabled={act.isPending}>
                          Run stage
                        </Button>
                        <span className="text-xs text-muted-foreground">
                          Runs{" "}
                          {STAGE_LABELS[stageOperation || detail.stage_operations![0]] ??
                            (stageOperation || detail.stage_operations![0])}{" "}
                          on this run&apos;s output directory as a new attempt.
                        </span>
                      </div>
                      <p className="basis-full text-sm text-muted-foreground">
                        Runs the selected command on this run&apos;s output directory as a new attempt.
                      </p>
                      <details className="basis-full text-xs text-muted-foreground">
                        <summary className="cursor-pointer select-none font-medium hover:text-stone-200">
                          Automation reference
                        </summary>
                        <p className="mt-1.5">
                          API and MCP: <code>run_action</code> with <code>stage</code>.
                        </p>
                      </details>
                    </form>
                  </Panel>
                ) : null}
              </CollapsibleContent>
            </Collapsible>
          ) : null}
        </div>
      </div>
    </div>
  );
}
