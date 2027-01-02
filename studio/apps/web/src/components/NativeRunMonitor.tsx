import { useEffect, useRef, useState, type ReactNode } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { newIdempotencyKey } from "../api/idempotency";
import type { EngineAttemptReport, EngineEvent, EngineEvents } from "../api/schema";
import { AttemptHistory, EngineProducts } from "../screens/Engine";
import {
  buildEngineActionOptions,
  buildEngineContinueBody,
  canVerifyChunkForOperation,
  type EngineOperation,
  type EngineRun,
} from "../screens/engineHelpers";
import { Square } from "lucide-react";
import {
  Badge,
  Disclosure,
  ErrorNotice,
  Field,
  InlineNotice,
  Input,
  Loading,
  Panel,
  RuntimeVerificationDisclosure,
  Select,
  useConfirm,
  useProject,
} from "../ui";
import { formatDuration } from "../lib/formatDuration";
import { LifecycleActionBar, type LifecycleAction } from "./LifecycleActionBar";
import { ProgressBar } from "./ui/progress";
import { extractLatestNativeProgress, isNativeActiveStatus, nativeStatusTone } from "./nativeMonitorHelpers";

type NativeLifecycleAction = "stop" | "resume" | "verify";

const CONTINUE_STAGES = ["prepare", "field", "mesh", "flatten", "render"] as const;

export function NativeRunMonitor({
  projectId,
  runId,
  title = "Engine run",
  actions,
  showContinueOptions = true,
}: {
  projectId: string;
  runId: string;
  title?: string;
  actions?: ReactNode | ((run: EngineRun | undefined) => ReactNode);
  showContinueOptions?: boolean;
}) {
  const path = { project_id: projectId, run_id: runId };
  const actionKeys = useRef<Partial<Record<NativeLifecycleAction, { fingerprint: string; key: string }>>>({});
  const { role } = useProject();
  const confirm = useConfirm();
  const canOperate = role === "operator" || role === "admin";
  const [eventCursor, setEventCursor] = useState(0);
  const [seenEvents, setSeenEvents] = useState<EngineEvent[]>([]);
  const [until, setUntil] = useState("");
  const [budget, setBudget] = useState("");
  const [keep, setKeep] = useState("");
  const [chunk, setChunk] = useState("");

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
  const active = Boolean(data && isNativeActiveStatus(data.status));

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

  const operations = runtime.data?.native_operations ?? runtime.data?.operations ?? [];
  const selectedOp = operations.find((op) => op.invocation === data?.operation);
  const canChunk = canVerifyChunkForOperation(data?.operation);

  const continueRun = useMutation({
    mutationFn: (action: NativeLifecycleAction) => {
      if (!data) throw new Error("Run metadata is unavailable.");
      const options = buildEngineActionOptions(selectedOp, { budget, keep, until, isRunView: true });
      const body = buildEngineContinueBody(action, {
        expectedAttemptId: data.attempt_id,
        canChunk,
        chunk,
        options,
      });
      const fingerprint = JSON.stringify([data.attempt_id, action, body]);
      const existing = actionKeys.current[action];
      const key = existing?.fingerprint === fingerprint ? existing.key : newIdempotencyKey();
      actionKeys.current[action] = { fingerprint, key };
      return api<EngineRun>("continue_engine_run_v1_projects__project_id__engine_runs__run_id__post", {
        path,
        headers: { "Idempotency-Key": key },
        body,
      });
    },
    onSuccess: async (_result, action) => {
      delete actionKeys.current[action];
      setBudget("");
      setKeep("");
      setUntil("");
      setChunk("");
      await run.refetch();
    },
  });

  const { reset: resetContinueRun } = continueRun;
  useEffect(() => {
    setUntil("");
    setBudget("");
    setKeep("");
    setChunk("");
    actionKeys.current = {};
    resetContinueRun();
  }, [projectId, runId, resetContinueRun]);

  const progress = extractLatestNativeProgress(events.data?.events?.length ? events.data.events : seenEvents);
  const warningsCount = report.data?.warnings.length ?? 0;
  const errorsCount = report.data?.errors.length ?? 0;
  const stopRequested = Boolean(
    data &&
    (data.status === "STOP_REQUESTED" ||
      (data.stop_requested && ["QUEUED", "RUNNING"].includes(data.status)) ||
      (continueRun.data?.status === "STOP_REQUESTED" &&
        continueRun.data.attempt_id === data.attempt_id &&
        ["QUEUED", "RUNNING"].includes(data.status))),
  );
  const canStop =
    canOperate &&
    Boolean(selectedOp?.resume) &&
    !stopRequested &&
    Boolean(data && ["QUEUED", "RUNNING"].includes(data.status) && !data.command.endsWith("verify"));
  const canResume = canOperate && !active && Boolean(data?.manifest_sha256 && selectedOp?.resume);
  const canVerify = canResume && Boolean(selectedOp?.verify);
  const hasContinueOptions = Boolean(
    selectedOp?.resume_stages || selectedOp?.budget || selectedOp?.keep_sweeps || (canVerify && canChunk),
  );

  const lifecycleActions: LifecycleAction[] = [];
  if (canStop) {
    lifecycleActions.push({
      id: "stop",
      label: "Request stop",
      variant: "subtle",
      icon: <Square className="size-3.5" aria-hidden="true" />,
      className:
        "border border-red-500/70 bg-transparent text-red-400 hover:bg-red-500/10 dark:border-red-500/70 dark:bg-transparent dark:text-red-400 dark:hover:bg-red-500/10",
      disabled: continueRun.isPending,
      onSelect: () => {
        void (async () => {
          const ok = await confirm({
            title: "Request stop for this job?",
            description: `Send a stop signal to ${data?.command ?? "this job"} (${data?.status.toLowerCase() ?? "active"})? Active work will halt at the next safe checkpoint.`,
            confirmLabel: "Request stop",
            tone: "danger",
          });
          if (ok) continueRun.mutate("stop");
        })();
      },
    });
  }
  if (canResume) {
    lifecycleActions.push({
      id: "resume",
      label: "Resume",
      variant: "primary",
      disabled: continueRun.isPending,
      onSelect: () => continueRun.mutate("resume"),
    });
  }
  if (canVerify) {
    lifecycleActions.push({
      id: "verify",
      label: "Verify",
      variant: "subtle",
      disabled: continueRun.isPending,
      onSelect: () => continueRun.mutate("verify"),
    });
  }

  const resolvedActions = typeof actions === "function" ? actions(data) : actions;

  return (
    <Panel title={title} actions={resolvedActions}>
      {run.isPending ? <Loading label="Loading run status" /> : null}
      {run.error ? <ErrorNotice error={run.error} onRetry={() => void run.refetch()} /> : null}
      {continueRun.error ? (
        <ErrorNotice
          error={continueRun.error}
          onRetry={() => {
            if (continueRun.variables) continueRun.mutate(continueRun.variables);
          }}
        />
      ) : null}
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
                <span className="text-xs text-muted-foreground tabular-nums">
                  {formatDuration(report.data.elapsed_s)}
                </span>
              ) : null}
              {warningsCount > 0 ? <Badge tone="warn">{warningsCount} warnings</Badge> : null}
              {errorsCount > 0 ? <Badge tone="bad">{errorsCount} errors</Badge> : null}
            </div>
            {lifecycleActions.length > 0 ? <LifecycleActionBar primaryActions={lifecycleActions} /> : null}
          </div>

          {stopRequested ? (
            <p role="status" className="text-sm text-amber-200">
              Stop requested. Waiting for the worker.
            </p>
          ) : null}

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
                <p className="text-xs text-muted-foreground">About {formatDuration(progress.etaSeconds)} remaining</p>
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
          ) : ["FAILED", "REJECTED", "RECONCILIATION_REQUIRED"].includes(data.status) ? (
            <InlineNotice as="p" tone="error" className="text-sm text-amber-200">
              Check the input revisions and recipe. The worker log contains the diagnostic.
            </InlineNotice>
          ) : null}

          {showContinueOptions && (canResume || canVerify) && hasContinueOptions ? (
            <Disclosure summary="Resume and verify options" variant="bordered" contentClassName="space-y-3">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                {selectedOp?.resume_stages ? (
                  <Field label="Stop after stage">
                    <Select aria-label="Stop after stage" value={until} onChange={(e) => setUntil(e.target.value)}>
                      <option value="">Full workflow</option>
                      {CONTINUE_STAGES.map((stage) => (
                        <option key={stage} value={stage}>
                          {stage}
                        </option>
                      ))}
                    </Select>
                  </Field>
                ) : null}
                {selectedOp?.budget ? (
                  <Field label="Absolute iteration or sweep budget (optional)">
                    <Input
                      type="number"
                      min={0}
                      max={1000000}
                      value={budget}
                      onChange={(e) => setBudget(e.target.value)}
                    />
                  </Field>
                ) : null}
                {selectedOp?.keep_sweeps ? (
                  <Field label="Latest sweep fields to keep (blank keeps all)">
                    <Input
                      type="number"
                      min={1}
                      placeholder="All"
                      value={keep}
                      onChange={(e) => setKeep(e.target.value)}
                    />
                  </Field>
                ) : null}
                {canVerify && canChunk ? (
                  <Field label="Verification chunk (optional)">
                    <Input
                      type="number"
                      min={1}
                      max={65536}
                      placeholder="Default"
                      value={chunk}
                      onChange={(e) => setChunk(e.target.value)}
                    />
                  </Field>
                ) : null}
              </div>
              <p className="text-xs text-muted-foreground">
                Entered options apply when you click Resume or Verify above.
              </p>
            </Disclosure>
          ) : null}

          <RuntimeVerificationDisclosure
            entries={[
              { label: "Engine SHA-256", value: data.binary_sha256 },
              { label: "CUDA field plugin SHA-256", value: data.cuda_sha256 },
              { label: "GPU surface plugin SHA-256", value: data.surface_cuda_sha256 },
              { label: "cuDSS plugin SHA-256", value: data.cudss_sha256 },
            ]}
          />

          {data.result ? (
            <Disclosure summary="Verified result JSON" variant="subtle" className="text-xs">
              <pre className="max-h-64 overflow-auto rounded border p-3 font-mono text-xs">
                {JSON.stringify(data.result, null, 2)}
              </pre>
            </Disclosure>
          ) : null}

          <EngineProducts key={`prod:${data.attempt_id}`} project={projectId} run={data} />
          <AttemptHistory key={`hist:${data.attempt_id}`} project={projectId} run={data} initialView="report" />
        </div>
      ) : null}
    </Panel>
  );
}
