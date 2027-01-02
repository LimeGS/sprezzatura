import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { ArrowDown, CheckCircle2, Download, FileText, Pause, Play, Sparkles } from "lucide-react";
import { api, apiJson, apiUrl, downloadBlob, downloadBoundFile, isAbortError } from "../api/client";
import type {
  EngineAttemptReport,
  EngineAttempts,
  EngineEvent,
  EngineEvents,
  EngineLogs,
  EngineProducts as ProductPage,
} from "../api/schema";
import { newIdempotencyKey } from "../api/idempotency";
import { listResources } from "../api/resources";
import { ActivityInspector } from "../components/ActivityInspector";
import { NativeRunMonitor } from "../components/NativeRunMonitor";
import {
  extractLatestNativeProgress,
  isNativeActiveStatus,
  nativeStatusTone,
} from "../components/nativeMonitorHelpers";
import { formatDuration } from "../lib/formatDuration";
import { isNativeEngine, navigate, useSearchParam, Link } from "../router";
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
  RuntimeVerificationDisclosure,
  Select,
  StudioViewToggle,
  Textarea,
  stateTone,
  useProject,
  useStudioView,
} from "../ui";

import { ModelView } from "./Viewer";
import type { MeshModel } from "../mesh/geometry";
import {
  allowZeroInputsForOperation,
  appendTailEntries,
  assertProductMatchesReceipt,
  autoBindInputFilename,
  buildEngineActionOptions,
  buildEngineStartPayload,
  buildInlineRecipe,
  buildNativeMeshModel,
  buildSimpleModeRecipe,
  computeEngineLaunchBlockers,
  describeActiveLogFilters,
  fetchAllAttemptLogs,
  filterCompletedWfrowsRuns,
  formatEngineEvent,
  formatStructuredLogLine,
  GPU_SAMPLE_RECIPE as gpuSample,
  initialFormStateForOperation,
  LIVE_TAIL_MAX_ITEMS,
  LOG_EXPORT_MAX_LINES,
  LOG_EXPORT_MAX_PAGES,
  LOG_EXPORT_PAGE_LIMIT,
  PRODUCT_ENDPOINT as productEndpoint,
  requiresInputForEngineForm,
  SAMPLE_RECIPE as sample,
  SIMPLE_WORKFLOW_PRESETS,
  sortObjProducts,
  workflowLabelForOperation,
  type ComputeMode,
  type EngineOperation as Operation,
  type EngineRun,
  type LogExportProgress,
} from "./engineHelpers";

const PRESET_ICONS = {
  "full-ct": Sparkles,
  "extract-sheet": FileText,
  "system-check": CheckCircle2,
} as const;

export function EngineProducts({ project, run }: { project: string; run: EngineRun }) {
  const [error, setError] = useState<unknown>(null);
  const [lastDownload, setLastDownload] = useState<{ name: string; sha256: string; bytes: number } | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [cursor, setCursor] = useState<string | null>(null);
  const objNames = useMemo(() => sortObjProducts(run.products), [run.products]);
  const [chosenMesh, setChosenMesh] = useState<string>("");
  const activeMesh = objNames.includes(chosenMesh) ? chosenMesh : (objNames[0] ?? "");
  const products = useQuery({
    queryKey: ["engine-products", project, run.run_id, run.attempt_id, cursor],
    enabled: !!run.products && Object.keys(run.products).length > 0,
    queryFn: () =>
      api<ProductPage>("list_engine_products_v1_projects__project_id__engine_runs__run_id__products_get", {
        path: { project_id: project, run_id: run.run_id },
        query: { cursor, limit: 100 },
      }),
    retry: false,
  });
  const binding = activeMesh ? run.products?.[activeMesh] : undefined;
  const fallbackModel = useMemo(() => buildNativeMeshModel(activeMesh, binding), [binding, activeMesh]);
  const catalog = useQuery({
    queryKey: ["engine-mesh-models", project, run.run_id, run.attempt_id, activeMesh],
    enabled: expanded && objNames.length > 0 && Boolean(activeMesh),
    queryFn: () =>
      api<{ models: MeshModel[] }>("list_mesh_models_v1_projects__project_id__runs__run_id__mesh_models_get", {
        path: { project_id: project, run_id: run.run_id },
        query: { mesh: activeMesh, limit: 10 },
      }),
    retry: false,
  });
  const catalogModel = catalog.data?.models.find(
    (m) => m.id === activeMesh || m.name === activeMesh || m.path === activeMesh,
  );
  const model = catalogModel ?? fallbackModel;
  const url = (name: string) => apiUrl(productEndpoint, { path: { project_id: project, run_id: run.run_id, name } });
  const download = async (name: string, sha256: string, bytes: number) => {
    setLastDownload({ name, sha256, bytes });
    try {
      setError(null);
      assertProductMatchesReceipt(name, sha256, run, products.data?.attempt_id);
      await downloadBoundFile(url(name), name, sha256, true, bytes);
    } catch (reason) {
      setError(reason);
    }
  };
  if (!run.products || !Object.keys(run.products).length) return null;
  return (
    <section className="space-y-3">
      <h3 className="text-base font-medium text-stone-200">Products</h3>
      {run.partial && (
        <p className="text-sm text-amber-200">Partial results from committed stages. The workflow is paused.</p>
      )}
      {error ? (
        <ErrorNotice
          error={error}
          onRetry={
            lastDownload ? () => void download(lastDownload.name, lastDownload.sha256, lastDownload.bytes) : undefined
          }
        />
      ) : null}
      {products.error && <ErrorNotice error={products.error} onRetry={() => void products.refetch()} />}
      <div className="flex flex-wrap gap-2">
        {products.data?.items.map(({ name, sha256, bytes }) => (
          <Button
            key={name}
            size="sm"
            title={sha256}
            variant="subtle"
            onClick={() => void download(name, sha256, bytes)}
          >
            {name}
          </Button>
        ))}
      </div>
      {cursor && (
        <Button size="sm" onClick={() => setCursor(null)}>
          First products
        </Button>
      )}
      {products.data?.next_cursor && (
        <Button size="sm" onClick={() => setCursor(products.data.next_cursor)}>
          Next products
        </Button>
      )}
      {model && (
        <Disclosure
          open={expanded}
          onOpenChange={setExpanded}
          summary={`Mesh viewer (${activeMesh})`}
          variant="bordered"
        >
          <div className="mb-3 flex flex-wrap items-end justify-between gap-3">
            {objNames.length > 1 ? (
              <div className="min-w-48 max-w-xs flex-1">
                <Field label="Mesh product">
                  <Select aria-label="Mesh product" value={activeMesh} onChange={(e) => setChosenMesh(e.target.value)}>
                    {objNames.map((name) => (
                      <option key={name} value={name}>
                        {name}
                      </option>
                    ))}
                  </Select>
                </Field>
              </div>
            ) : null}
            <Button asChild size="sm" variant="subtle">
              <Link to={`/viewer?run=${encodeURIComponent(run.run_id)}&mesh=${encodeURIComponent(activeMesh)}`}>
                Open in Mesh viewer
              </Link>
            </Button>
          </div>
          {expanded &&
            (catalog.isPending ? (
              <Loading label="Loading mesh metadata" />
            ) : (
              <ModelView
                key={`${activeMesh}:${binding}:${catalogModel ? "catalog" : "fallback"}`}
                projectId={project}
                runId={run.run_id}
                model={model}
                initiallyFlat={false}
                nativeUrl={catalogModel ? undefined : url(activeMesh)}
              />
            ))}
        </Disclosure>
      )}
    </section>
  );
}

const ATTEMPT_PAGE_LIMIT = 50;

export function AttemptHistory({
  project,
  run,
  initialView = "events",
}: {
  project: string;
  run: EngineRun;
  initialView?: "events" | "logs" | "report";
}) {
  const [cursor, setCursor] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(run.attempt_id);
  const [view, setView] = useState<"events" | "logs" | "report">(initialView);
  const [offset, setOffset] = useState(0);
  const [offsetHistory, setOffsetHistory] = useState<number[]>([]);
  const [autoFollow, setAutoFollow] = useState(true);
  const [isManualPage, setIsManualPage] = useState(false);
  const [isPinnedToBottom, setIsPinnedToBottom] = useState(true);
  const [eventTail, setEventTail] = useState<EngineEvent[]>([]);
  const [logTail, setLogTail] = useState<EngineEvent[]>([]);
  const [eventTailCursor, setEventTailCursor] = useState(0);
  const [logTailCursor, setLogTailCursor] = useState(0);
  const [lastEventPage, setLastEventPage] = useState<EngineEvents | null>(null);
  const [lastLogPage, setLastLogPage] = useState<EngineLogs | null>(null);
  const [logLevel, setLogLevel] = useState("");
  const [logStage, setLogStage] = useState("");
  const [logComponent, setLogComponent] = useState("");
  const [includeHeartbeats, setIncludeHeartbeats] = useState(false);
  const [exportProgress, setExportProgress] = useState<LogExportProgress | null>(null);
  const [exportTruncated, setExportTruncated] = useState(false);
  const [exportError, setExportError] = useState<unknown>(null);

  const eventListRef = useRef<HTMLOListElement | null>(null);
  const logListRef = useRef<HTMLOListElement | null>(null);
  const lastIngestedEventsRef = useRef<EngineEvents | undefined>(undefined);
  const lastIngestedLogsRef = useRef<EngineLogs | undefined>(undefined);
  const exportAbortRef = useRef<AbortController | null>(null);
  const attemptIdentityRef = useRef(`${project}:${run.run_id}`);
  const path = { project_id: project, run_id: run.run_id };
  const trimmedLogStage = logStage.trim();
  const trimmedLogComponent = logComponent.trim();

  const cancelLogExport = () => {
    exportAbortRef.current?.abort();
    exportAbortRef.current = null;
    setExportProgress(null);
  };

  useEffect(() => {
    return () => {
      exportAbortRef.current?.abort();
      exportAbortRef.current = null;
    };
  }, []);

  const resetPagination = (options?: { cancelExport?: boolean }) => {
    setOffset(0);
    setOffsetHistory([]);
    setIsManualPage(false);
    setIsPinnedToBottom(true);
    setEventTail([]);
    setLogTail([]);
    setEventTailCursor(0);
    setLogTailCursor(0);
    setLastEventPage(null);
    setLastLogPage(null);
    lastIngestedEventsRef.current = undefined;
    lastIngestedLogsRef.current = undefined;
    if (options?.cancelExport) {
      cancelLogExport();
      setExportTruncated(false);
      setExportError(null);
    }
  };

  useEffect(() => {
    const nextIdentity = `${project}:${run.run_id}`;
    if (attemptIdentityRef.current === nextIdentity) return;
    attemptIdentityRef.current = nextIdentity;
    setAttempt(run.attempt_id);
    setCursor(null);
    setLogLevel("");
    setLogStage("");
    setLogComponent("");
    setIncludeHeartbeats(false);
    resetPagination({ cancelExport: true });
  }, [project, run.run_id, run.attempt_id]);

  const clearLogFilters = () => {
    setLogLevel("");
    setLogStage("");
    setLogComponent("");
    setIncludeHeartbeats(false);
    resetPagination({ cancelExport: true });
  };

  const goNext = (nextCursor: number) => {
    setAutoFollow(false);
    setIsManualPage(true);
    setIsPinnedToBottom(true);
    setOffsetHistory((prev) => [...prev.slice(-99), offset]);
    setOffset(nextCursor);
  };

  const goPrevious = () => {
    setAutoFollow(false);
    setIsManualPage(true);
    setIsPinnedToBottom(true);
    setOffsetHistory((prev) => {
      if (!prev.length) return prev;
      const previousOffset = prev[prev.length - 1];
      setOffset(previousOffset);
      return prev.slice(0, -1);
    });
  };

  const scrollActiveListToBottom = () => {
    const el = view === "events" ? eventListRef.current : view === "logs" ? logListRef.current : null;
    if (el) el.scrollTop = el.scrollHeight;
  };

  const resumeLiveTail = () => {
    const tailCursor = view === "events" ? eventTailCursor : view === "logs" ? logTailCursor : offset;
    const resumeCursor = Math.max(tailCursor, offset);
    if (isManualPage && offset > tailCursor) {
      if (view === "events") {
        if (events.data?.events?.length) {
          setEventTail((prev) => appendTailEntries(prev, events.data.events, LIVE_TAIL_MAX_ITEMS));
        }
        setEventTailCursor(resumeCursor);
      } else if (view === "logs") {
        if (logs.data?.logs?.length) {
          setLogTail((prev) => appendTailEntries(prev, logs.data.logs, LIVE_TAIL_MAX_ITEMS));
        }
        setLogTailCursor(resumeCursor);
      }
    }
    setAutoFollow(true);
    setIsManualPage(false);
    setIsPinnedToBottom(true);
    if (isManualPage && resumeCursor !== offset) {
      setOffset(resumeCursor);
    }
    scrollActiveListToBottom();
  };

  const toggleAutoFollow = () => {
    if (autoFollow) {
      setAutoFollow(false);
    } else {
      resumeLiveTail();
    }
  };

  const handleTailScroll = (el: HTMLOListElement) => {
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const atBottom = distanceFromBottom <= 24;
    setIsPinnedToBottom((prev) => (prev === atBottom ? prev : atBottom));
  };

  const history = useQuery({
    queryKey: ["engine-attempts", project, run.run_id, run.attempt_id, cursor],
    queryFn: () =>
      api<EngineAttempts>("list_engine_attempts_v1_projects__project_id__engine_runs__run_id__attempts_get", {
        path,
        query: { cursor },
      }),
    retry: false,
  });
  const events = useQuery({
    queryKey: ["engine-events", project, run.run_id, attempt, offset],
    enabled: view === "events",
    queryFn: () =>
      api<EngineEvents>(
        "engine_attempt_events_v1_projects__project_id__engine_runs__run_id__attempts__attempt_id__events_get",
        { path: { ...path, attempt_id: attempt }, query: { cursor: offset, limit: ATTEMPT_PAGE_LIMIT } },
      ),
    refetchInterval: (q) => (autoFollow && q.state.data?.terminal === false ? 2500 : false),
    retry: false,
  });
  const logs = useQuery({
    queryKey: [
      "engine-logs",
      project,
      run.run_id,
      attempt,
      offset,
      logLevel,
      trimmedLogStage,
      trimmedLogComponent,
      includeHeartbeats,
    ],
    enabled: view === "logs",
    queryFn: () =>
      api<EngineLogs>(
        "engine_attempt_logs_v1_projects__project_id__engine_runs__run_id__attempts__attempt_id__logs_get",
        {
          path: { ...path, attempt_id: attempt },
          query: {
            cursor: offset,
            limit: ATTEMPT_PAGE_LIMIT,
            ...(logLevel ? { level: logLevel } : {}),
            ...(trimmedLogStage ? { stage: trimmedLogStage } : {}),
            ...(trimmedLogComponent ? { component: trimmedLogComponent } : {}),
            heartbeats: includeHeartbeats,
          },
        },
      ),
    refetchInterval: (q) => (autoFollow && q.state.data?.terminal === false ? 2500 : false),
    retry: false,
  });
  const report = useQuery({
    queryKey: ["engine-report", project, run.run_id, attempt],
    enabled: view === "report",
    queryFn: () =>
      api<EngineAttemptReport>(
        "engine_attempt_report_v1_projects__project_id__engine_runs__run_id__attempts__attempt_id__report_get",
        { path: { ...path, attempt_id: attempt } },
      ),
    refetchInterval: (q) => (autoFollow && q.state.data?.terminal === false ? 2500 : false),
    retry: false,
  });

  useEffect(() => {
    const data = events.data;
    if (!data || view !== "events") return;
    setLastEventPage(data);
    if (isManualPage) return;
    if (lastIngestedEventsRef.current !== data) {
      lastIngestedEventsRef.current = data;
      if (data.events.length) {
        setEventTail((prev) => appendTailEntries(prev, data.events, LIVE_TAIL_MAX_ITEMS));
      }
    }
    const next = data.next_cursor;
    if (autoFollow && next != null && next > offset) {
      setEventTailCursor(next);
      setOffsetHistory((prev) => (prev[prev.length - 1] === offset ? prev : [...prev.slice(-99), offset]));
      setOffset(next);
    } else if (offset > eventTailCursor) {
      setEventTailCursor(offset);
    }
  }, [events.data, view, autoFollow, isManualPage, offset, eventTailCursor]);

  useEffect(() => {
    const data = logs.data;
    if (!data || view !== "logs") return;
    setLastLogPage(data);
    if (isManualPage) return;
    if (lastIngestedLogsRef.current !== data) {
      lastIngestedLogsRef.current = data;
      if (data.logs.length) {
        setLogTail((prev) => appendTailEntries(prev, data.logs, LIVE_TAIL_MAX_ITEMS));
      }
    }
    const next = data.next_cursor;
    if (autoFollow && next != null && next > offset) {
      setLogTailCursor(next);
      setOffsetHistory((prev) => (prev[prev.length - 1] === offset ? prev : [...prev.slice(-99), offset]));
      setOffset(next);
    } else if (offset > logTailCursor) {
      setLogTailCursor(offset);
    }
  }, [logs.data, view, autoFollow, isManualPage, offset, logTailCursor]);

  const page = isManualPage ? events.data : (events.data ?? lastEventPage ?? undefined);
  const logPage = isManualPage ? logs.data : (logs.data ?? lastLogPage ?? undefined);
  const rep = report.data;

  const displayedEvents = isManualPage
    ? (events.data?.events ?? [])
    : eventTail.length > 0
      ? eventTail
      : (page?.events ?? []);

  const displayedLogs = isManualPage ? (logs.data?.logs ?? []) : logTail.length > 0 ? logTail : (logPage?.logs ?? []);

  useEffect(() => {
    if (!autoFollow || isManualPage || !isPinnedToBottom) return;
    const el = view === "events" ? eventListRef.current : view === "logs" ? logListRef.current : null;
    if (el) el.scrollTop = el.scrollHeight;
  }, [view, autoFollow, isManualPage, isPinnedToBottom, displayedEvents, displayedLogs]);

  const activeLogFilters = describeActiveLogFilters({
    level: logLevel,
    stage: logStage,
    component: logComponent,
    heartbeats: includeHeartbeats,
  });
  const hasActiveLogFilters = activeLogFilters.length > 0;

  const downloadAllLogs = async () => {
    if (exportProgress) return;
    cancelLogExport();
    const controller = new AbortController();
    exportAbortRef.current = controller;
    setExportError(null);
    setExportTruncated(false);
    setExportProgress({ pagesFetched: 0, linesFetched: 0 });
    try {
      const result = await fetchAllAttemptLogs({
        signal: controller.signal,
        pageLimit: LOG_EXPORT_PAGE_LIMIT,
        maxPages: LOG_EXPORT_MAX_PAGES,
        maxLines: LOG_EXPORT_MAX_LINES,
        onProgress: (progress) => {
          if (exportAbortRef.current === controller) {
            setExportProgress(progress);
          }
        },
        fetchPage: (pageCursor, limit, signal) =>
          api<EngineLogs>(
            "engine_attempt_logs_v1_projects__project_id__engine_runs__run_id__attempts__attempt_id__logs_get",
            {
              path: { ...path, attempt_id: attempt },
              query: {
                cursor: pageCursor,
                limit,
                ...(logLevel ? { level: logLevel } : {}),
                ...(trimmedLogStage ? { stage: trimmedLogStage } : {}),
                ...(trimmedLogComponent ? { component: trimmedLogComponent } : {}),
                heartbeats: includeHeartbeats,
              },
              signal,
            },
          ),
      });
      if (exportAbortRef.current !== controller || controller.signal.aborted) return;
      setExportTruncated(result.truncated);
      downloadBlob(new Blob([result.lines.join("\n")], { type: "text/plain" }), `${run.run_id}-${attempt}-logs.log`);
    } catch (reason) {
      if (!isAbortError(reason) && exportAbortRef.current === controller) {
        setExportError(reason);
      }
    } finally {
      if (exportAbortRef.current === controller) {
        exportAbortRef.current = null;
        setExportProgress(null);
      }
    }
  };

  const hasPrevious = offsetHistory.length > 0;
  const hasNextEvents = Boolean(
    page &&
    page.next_cursor !== null &&
    page.next_cursor > offset &&
    (page.terminal || page.events.length >= ATTEMPT_PAGE_LIMIT),
  );
  const hasNextLogs = Boolean(
    logPage &&
    logPage.next_cursor !== null &&
    logPage.next_cursor > offset &&
    (logPage.terminal || logPage.logs.length >= ATTEMPT_PAGE_LIMIT),
  );

  const followToggle = (
    <Button size="sm" variant={autoFollow ? "primary" : "subtle"} aria-pressed={autoFollow} onClick={toggleAutoFollow}>
      {autoFollow ? (
        <Pause className="size-3.5" aria-hidden="true" />
      ) : (
        <Play className="size-3.5" aria-hidden="true" />
      )}
      {autoFollow ? "Pause output" : "Follow output"}
    </Button>
  );

  const jumpToLatestButton = !isPinnedToBottom ? (
    <button
      type="button"
      onClick={resumeLiveTail}
      className="absolute right-3 bottom-3 z-10 inline-flex items-center gap-1.5 rounded-full border border-border bg-card/95 px-3 py-1.5 text-xs font-medium text-stone-200 shadow-lg backdrop-blur-sm transition-colors hover:bg-stone-800 hover:text-white"
    >
      <ArrowDown className="size-3.5 text-stone-400" aria-hidden="true" />
      Jump to latest
    </button>
  ) : null;

  const attemptBar = (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-medium text-stone-200">Attempt history &amp; logs</h3>
        <div className="flex flex-wrap items-center gap-2">
          {cursor ? (
            <Button size="sm" variant="subtle" onClick={() => setCursor(null)}>
              Newest attempts
            </Button>
          ) : null}
          {history.data?.next_cursor ? (
            <Button size="sm" variant="subtle" onClick={() => setCursor(history.data.next_cursor)}>
              Older attempts
            </Button>
          ) : null}
        </div>
      </div>
      {history.error ? <ErrorNotice error={history.error} onRetry={() => void history.refetch()} /> : null}
      {history.data?.attempts?.length ? (
        <div className="flex flex-wrap gap-2" role="group" aria-label="Attempts">
          {history.data.attempts.map((item) => {
            const activeAttempt = attempt === item.attempt_id;
            return (
              <Button
                key={item.attempt_id}
                size="sm"
                variant={activeAttempt ? "primary" : "subtle"}
                aria-pressed={activeAttempt}
                onClick={() => {
                  setAttempt(item.attempt_id);
                  resetPagination({ cancelExport: true });
                }}
              >
                {item.command} · {item.submitted_at} · {item.attempt_id}
              </Button>
            );
          })}
        </div>
      ) : null}
    </div>
  );

  const reportStages = rep?.stages ?? [];
  const reportWarnings = rep?.warnings ?? [];
  const reportErrors = rep?.errors ?? [];
  const reportCounts = Object.entries(rep?.counts_by_level ?? {});

  return (
    <ActivityInspector
      ariaLabel="Attempt activity"
      value={view}
      onValueChange={(next) => {
        if (next === "events" || next === "logs" || next === "report") {
          setView(next);
          resetPagination({ cancelExport: true });
        }
      }}
      headerExtra={<span className="break-all font-mono text-xs text-muted-foreground">{attempt}</span>}
      subHeader={attemptBar}
      tabs={[
        {
          value: "events",
          label: "Events",
          content: (
            <div className="space-y-3">
              {events.error ? <ErrorNotice error={events.error} onRetry={() => void events.refetch()} /> : null}
              {events.isPending && !page ? <Loading label="Loading events" /> : null}
              {page ? (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                      <Badge tone={nativeStatusTone(page.status)}>{page.status}</Badge>
                      {displayedEvents.length > 0 ? (
                        <span className="font-mono tabular-nums">
                          {!isManualPage && autoFollow && page.terminal === false
                            ? `Streaming tail · ${displayedEvents.length} events`
                            : `${displayedEvents.length} events`}
                        </span>
                      ) : null}
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      {followToggle}
                      <Button size="sm" variant="subtle" disabled={!hasPrevious} onClick={goPrevious}>
                        Previous
                      </Button>
                      <Button
                        size="sm"
                        variant="subtle"
                        disabled={!hasNextEvents}
                        onClick={() => {
                          if (page.next_cursor !== null) goNext(page.next_cursor);
                        }}
                      >
                        Next events
                      </Button>
                    </div>
                  </div>
                  {page.diagnostic ? (
                    <p role="alert" className="text-sm text-amber-200">
                      {page.diagnostic.field}: {page.diagnostic.hint}
                    </p>
                  ) : null}
                  {displayedEvents.length > 0 ? (
                    <div className="relative">
                      <ol
                        ref={eventListRef}
                        onScroll={(e) => handleTailScroll(e.currentTarget)}
                        className="max-h-[480px] divide-y divide-border/50 overflow-y-auto rounded-md border border-border/60 bg-black/20 font-mono text-xs"
                      >
                        {displayedEvents.map((item, index) => {
                          const formatted = formatEngineEvent(item);
                          const levelTone =
                            formatted.level === "ERROR" || formatted.level === "CRITICAL"
                              ? "bad"
                              : formatted.level === "WARN"
                                ? "warn"
                                : "neutral";
                          return (
                            <li key={item.seq ?? index} className="flex flex-wrap items-center gap-2 px-3 py-1.5">
                              {formatted.timestamp ? (
                                <span className="shrink-0 text-muted-foreground tabular-nums">
                                  {formatted.timestamp}
                                </span>
                              ) : null}
                              {formatted.stage ? <Badge tone="neutral">{formatted.stage}</Badge> : null}
                              {formatted.level ? <Badge tone={levelTone}>{formatted.level}</Badge> : null}
                              <span className="min-w-0 break-words text-stone-200">{formatted.message}</span>
                            </li>
                          );
                        })}
                      </ol>
                      {jumpToLatestButton}
                    </div>
                  ) : (
                    <Empty title={page.terminal ? "No events recorded" : "No events yet"}>
                      {page.terminal
                        ? "This attempt did not emit any events."
                        : "Events will appear here as this attempt progresses."}
                    </Empty>
                  )}
                </>
              ) : null}
            </div>
          ),
        },
        {
          value: "logs",
          label: "Structured logs",
          content: (
            <div className="space-y-3">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-4 sm:items-end">
                <Field label="Level">
                  <Select
                    aria-label="Log level"
                    value={logLevel}
                    onChange={(e) => {
                      setLogLevel(e.target.value);
                      resetPagination({ cancelExport: true });
                    }}
                  >
                    <option value="">All</option>
                    {["DEBUG", "INFO", "WARN", "ERROR", "CRITICAL"].map((lvl) => (
                      <option key={lvl} value={lvl}>
                        {lvl}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Stage">
                  <Input
                    aria-label="Log stage"
                    className="font-mono text-xs"
                    value={logStage}
                    onChange={(e) => {
                      setLogStage(e.target.value);
                      resetPagination({ cancelExport: true });
                    }}
                  />
                </Field>
                <Field label="Component">
                  <Input
                    aria-label="Log component"
                    className="font-mono text-xs"
                    value={logComponent}
                    onChange={(e) => {
                      setLogComponent(e.target.value);
                      resetPagination({ cancelExport: true });
                    }}
                  />
                </Field>
                <label className="flex h-10 items-center gap-2 text-xs text-stone-300">
                  <input
                    type="checkbox"
                    checked={includeHeartbeats}
                    onChange={(e) => {
                      setIncludeHeartbeats(e.target.checked);
                      resetPagination({ cancelExport: true });
                    }}
                  />
                  Heartbeats
                </label>
              </div>
              {logs.error ? <ErrorNotice error={logs.error} onRetry={() => void logs.refetch()} /> : null}
              {exportError ? <ErrorNotice error={exportError} onRetry={() => void downloadAllLogs()} /> : null}
              {exportTruncated ? (
                <InlineNotice tone="warning">
                  Export reached the client limit ({LOG_EXPORT_MAX_LINES.toLocaleString()} lines /{" "}
                  {LOG_EXPORT_MAX_PAGES} pages). Narrow the filters to export a specific subset.
                </InlineNotice>
              ) : null}
              {logs.isPending && !logPage ? <Loading label="Loading structured logs" /> : null}
              {logPage ? (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                      <Badge tone={nativeStatusTone(logPage.status)}>{logPage.status}</Badge>
                      {displayedLogs.length > 0 ? (
                        <span className="font-mono tabular-nums">
                          {!isManualPage && autoFollow && logPage.terminal === false
                            ? `Streaming tail · ${displayedLogs.length} lines`
                            : `${displayedLogs.length} lines`}
                        </span>
                      ) : null}
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      {followToggle}
                      <Button size="sm" variant="subtle" disabled={!hasPrevious} onClick={goPrevious}>
                        Previous
                      </Button>
                      <Button
                        size="sm"
                        variant="subtle"
                        disabled={!hasNextLogs}
                        onClick={() => {
                          if (logPage.next_cursor !== null) goNext(logPage.next_cursor);
                        }}
                      >
                        Next logs
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        disabled={!displayedLogs.length || Boolean(exportProgress)}
                        onClick={() => void downloadAllLogs()}
                      >
                        <Download className="size-3.5" aria-hidden="true" />
                        {exportProgress ? `Exporting… (${exportProgress.linesFetched} lines)` : "Download logs"}
                      </Button>
                    </div>
                  </div>
                  {displayedLogs.length > 0 ? (
                    <div className="relative">
                      <ol
                        ref={logListRef}
                        onScroll={(e) => handleTailScroll(e.currentTarget)}
                        className="max-h-[480px] space-y-0.5 overflow-y-auto rounded-md border border-border/60 bg-black/20 p-2 font-mono text-xs tabular-nums"
                      >
                        {displayedLogs.map((item, index) => (
                          <li
                            key={item.seq ?? index}
                            className="flex items-start gap-3 rounded px-2 py-0.5 hover:bg-white/[0.04]"
                          >
                            {item.seq != null ? (
                              <span className="w-8 shrink-0 select-none text-right text-stone-500">{item.seq}</span>
                            ) : null}
                            <span className="min-w-0 break-words text-stone-200">{formatStructuredLogLine(item)}</span>
                          </li>
                        ))}
                      </ol>
                      {jumpToLatestButton}
                    </div>
                  ) : hasActiveLogFilters ? (
                    <Empty
                      title="No matching structured logs"
                      action={
                        <Button size="sm" variant="subtle" onClick={clearLogFilters}>
                          Clear filters
                        </Button>
                      }
                    >
                      No log lines matched the active filters ({activeLogFilters.join(", ")}).
                    </Empty>
                  ) : (
                    <Empty title={logPage.terminal ? "No structured logs recorded" : "No structured logs yet"}>
                      {logPage.terminal
                        ? "This attempt did not emit any structured logs."
                        : "Structured log lines will appear here as this attempt runs."}
                    </Empty>
                  )}
                </>
              ) : null}
            </div>
          ),
        },
        {
          value: "report",
          label: "Report",
          content: (
            <div className="space-y-3">
              {report.error ? <ErrorNotice error={report.error} onRetry={() => void report.refetch()} /> : null}
              {report.isPending && !rep ? <Loading label="Loading report" /> : null}
              {rep ? (
                <div className="space-y-3">
                  <KeyValue
                    rows={[
                      ["Status", rep.status ? <Badge tone={nativeStatusTone(rep.status)}>{rep.status}</Badge> : "—"],
                      ["Elapsed", rep.elapsed_s != null ? formatDuration(rep.elapsed_s) : "—"],
                      ["Exit code", rep.exit_code != null ? String(rep.exit_code) : "—"],
                      ["Events", rep.event_count != null ? String(rep.event_count) : "—"],
                    ]}
                  />
                  {reportStages.length > 0 ? (
                    <div className="flex flex-wrap items-center gap-1.5" aria-label="Report stages">
                      {reportStages.map((stage) => (
                        <Badge key={stage} tone={rep.status === "SUCCEEDED" ? "good" : "neutral"}>
                          {stage}
                        </Badge>
                      ))}
                    </div>
                  ) : null}
                  {reportCounts.length > 0 ? (
                    <div className="flex flex-wrap items-center gap-1.5" aria-label="Counts by level">
                      {reportCounts.map(([level, count]) => (
                        <Badge
                          key={level}
                          tone={
                            level === "ERROR" || level === "CRITICAL" ? "bad" : level === "WARN" ? "warn" : "neutral"
                          }
                        >
                          {level}: {count}
                        </Badge>
                      ))}
                    </div>
                  ) : null}
                  {reportWarnings.length > 0 ? (
                    <div className="rounded-md border border-amber-400/30 bg-amber-400/5 p-3 text-xs">
                      <p className="font-medium text-amber-200">Warnings ({reportWarnings.length})</p>
                      <ul className="mt-1 list-disc space-y-0.5 pl-4 text-stone-300">
                        {reportWarnings.map((warning, index) => (
                          <li key={index}>{warning}</li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                  {reportErrors.length > 0 ? (
                    <div role="alert" className="rounded-md border border-rose-400/30 bg-rose-400/5 p-3 text-xs">
                      <p className="font-medium text-rose-200">Errors ({reportErrors.length})</p>
                      <ul className="mt-1 list-disc space-y-0.5 pl-4 text-stone-300">
                        {reportErrors.map((err, index) => (
                          <li key={index}>{err}</li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                  <Disclosure
                    summary="Raw report JSON"
                    variant="bordered"
                    triggerClassName="min-h-9 px-3 py-2 text-xs font-medium text-muted-foreground hover:text-stone-200"
                    contentClassName="p-3"
                  >
                    <pre className="max-h-64 overflow-auto font-mono text-xs text-stone-300">
                      {JSON.stringify(rep, null, 2)}
                    </pre>
                  </Disclosure>
                </div>
              ) : !report.isPending && !report.error ? (
                <Empty title="No report available">Attempt report data is not available yet.</Empty>
              ) : null}
            </div>
          ),
        },
      ]}
    />
  );
}

export function EngineHistory({ project }: { project: string }) {
  const [cursor, setCursor] = useState<string | null>(null);
  const history = useQuery({
    queryKey: ["engine-history", project, cursor],
    queryFn: () =>
      api<{ runs: EngineRun[]; next_cursor: string | null }>(
        "list_engine_runs_v1_projects__project_id__engine_runs_get",
        { path: { project_id: project }, query: { cursor } },
      ),
    refetchInterval: (q) => (q.state.data?.runs.some((r) => isNativeActiveStatus(r.status)) ? 2500 : false),
    retry: false,
  });
  if (history.error) return <ErrorNotice error={history.error} onRetry={() => void history.refetch()} />;
  if (!history.data) return null;
  if (!history.data.runs.length) {
    return (
      <Panel title="Project runs">
        <Empty title="No native runs yet">
          Queue a workflow above to inspect live progress and verified outputs here.
        </Empty>
      </Panel>
    );
  }
  return (
    <Panel title="Project runs">
      <div className="divide-y divide-border/60">
        {history.data.runs.map((r) => (
          <div key={r.run_id} className="flex flex-wrap items-center justify-between gap-3 py-2.5 first:pt-0 last:pb-0">
            <Link
              className="min-w-0 truncate text-sm font-medium underline underline-offset-4"
              to={"/engine?run=" + r.run_id}
            >
              {r.command} · {r.run_id}
            </Link>
            <Badge tone={nativeStatusTone(r.status)}>{r.status}</Badge>
          </div>
        ))}
      </div>
      {(cursor || history.data.next_cursor) && (
        <div className="mt-4 flex flex-wrap gap-2">
          {cursor && (
            <Button size="sm" onClick={() => setCursor(null)}>
              First page
            </Button>
          )}
          {history.data.next_cursor && (
            <Button size="sm" onClick={() => setCursor(history.data.next_cursor)}>
              Next page
            </Button>
          )}
        </div>
      )}
    </Panel>
  );
}

function SimpleStatusColumn({ project }: { project: string }) {
  const history = useQuery({
    queryKey: ["engine-history", project, null],
    queryFn: () =>
      api<{ runs: EngineRun[]; next_cursor: string | null }>(
        "list_engine_runs_v1_projects__project_id__engine_runs_get",
        { path: { project_id: project }, query: { cursor: null } },
      ),
    refetchInterval: (q) => (q.state.data?.runs.some((r) => isNativeActiveStatus(r.status)) ? 2500 : false),
    retry: false,
  });
  const runs = history.data?.runs ?? [];
  const latest = runs[0];

  const latestEvents = useQuery({
    queryKey: ["engine-events-monitor", project, latest?.run_id ?? "", latest?.attempt_id ?? "", 0],
    enabled: Boolean(latest?.attempt_id),
    queryFn: () =>
      api<EngineEvents>(
        "engine_attempt_events_v1_projects__project_id__engine_runs__run_id__attempts__attempt_id__events_get",
        {
          path: { project_id: project, run_id: latest!.run_id, attempt_id: latest!.attempt_id },
          query: { cursor: 0, limit: 100 },
        },
      ),
    refetchInterval: (q) => (q.state.data?.terminal === false ? 2500 : false),
    retry: false,
  });

  const latestReport = useQuery({
    queryKey: ["engine-report", project, latest?.run_id ?? "", latest?.attempt_id ?? ""],
    enabled: Boolean(latest?.attempt_id),
    queryFn: () =>
      api<EngineAttemptReport>(
        "engine_attempt_report_v1_projects__project_id__engine_runs__run_id__attempts__attempt_id__report_get",
        { path: { project_id: project, run_id: latest!.run_id, attempt_id: latest!.attempt_id } },
      ),
    refetchInterval: (q) => (q.state.data?.terminal === false ? 2500 : false),
    retry: false,
  });

  const progress = extractLatestNativeProgress(latestEvents.data?.events);
  const stages = latestReport.data?.stages ?? [];

  return (
    <aside className="space-y-5 lg:col-span-4">
      <Panel
        title="Latest run"
        actions={
          latest ? (
            <Badge tone={nativeStatusTone(latest.status)}>
              <span className="inline-flex items-center gap-1.5">
                {isNativeActiveStatus(latest.status) ? (
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-sky-400" />
                ) : null}
                {latest.operation} · {latest.status}
              </span>
            </Badge>
          ) : undefined
        }
      >
        {history.error ? (
          <ErrorNotice error={history.error} onRetry={() => void history.refetch()} />
        ) : latest ? (
          <div className="space-y-4">
            {progress ? (
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-medium text-stone-200">Stage · {progress.stage}</span>
                  <span className="font-mono text-muted-foreground tabular-nums">
                    {progress.done} / {progress.total}
                    {progress.percent != null ? ` · ${progress.percent}%` : ""}
                  </span>
                </div>
                <div
                  role="progressbar"
                  aria-label={`Progress for ${progress.stage}`}
                  aria-valuemin={0}
                  aria-valuemax={progress.total}
                  aria-valuenow={progress.done}
                  className="h-2 overflow-hidden rounded-full bg-white/10"
                >
                  <div className="h-full rounded-full bg-blue-500" style={{ width: `${progress.percent ?? 0}%` }} />
                </div>
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">
                {workflowLabelForOperation(latest.operation, latest.command)} ·{" "}
                <span className="font-mono text-xs">{latest.run_id}</span>
              </p>
            )}
            {stages.length > 0 && (
              <div className="flex flex-wrap gap-2" aria-label="Reported stages">
                {stages.map((stage) => (
                  <Badge
                    key={stage}
                    tone={progress?.stage === stage ? "info" : latest.status === "SUCCEEDED" ? "good" : "neutral"}
                  >
                    {stage}
                  </Badge>
                ))}
              </div>
            )}
            <Link
              className="inline-block text-xs font-medium text-stone-300 underline underline-offset-4 hover:text-white"
              to={"/engine?run=" + latest.run_id}
            >
              Open run monitor
            </Link>
          </div>
        ) : (
          <Empty title="No native runs yet">Launch a workflow to monitor progress here.</Empty>
        )}
      </Panel>

      <Panel title="Recent runs">
        {runs.length > 0 ? (
          <div className="divide-y divide-border/60">
            {runs.slice(0, 5).map((r) => (
              <Link
                key={r.run_id}
                to={"/engine?run=" + r.run_id}
                className="group flex items-center justify-between gap-3 py-3 first:pt-0 last:pb-0"
              >
                <div className="min-w-0">
                  <div className="truncate text-sm font-medium text-stone-200 group-hover:text-white">
                    {workflowLabelForOperation(r.operation, r.command)}
                  </div>
                  <div className="truncate font-mono text-xs text-muted-foreground">{r.run_id}</div>
                </div>
                <Badge tone={nativeStatusTone(r.status)}>{r.status}</Badge>
              </Link>
            ))}
          </div>
        ) : (
          <p className="text-sm text-muted-foreground">Completed and active project runs will appear here.</p>
        )}
      </Panel>
    </aside>
  );
}

export function EngineScreen({ initialOperation = "run" }: { initialOperation?: string } = {}) {
  const { project, role } = useProject();
  const native = isNativeEngine();
  const view = useStudioView();
  const path = { project_id: project.id };
  const runId = useSearchParam("run");
  const initialForm = useMemo(() => initialFormStateForOperation(initialOperation, []), [initialOperation]);
  const [operation, setOperation] = useState(initialOperation);
  const retry = useRef<{ fingerprint: string; key: string } | null>(null);
  const [until, setUntil] = useState("");
  const [recipe, setRecipe] = useState(initialForm.recipe);
  const [source, setSource] = useState(initialForm.source);
  const [budget, setBudget] = useState("");
  const [keep, setKeep] = useState("");
  const [computeMode, setComputeMode] = useState<ComputeMode>("auto");
  const [inputs, setInputs] = useState(initialForm.inputs);
  const runtime = useQuery({
    queryKey: ["engine-runtime"],
    queryFn: () =>
      api<{
        operations: Operation[];
        native_operations?: Operation[];
        runtime_identity?: {
          cuda_sha256?: string;
          surface_cuda_sha256?: string;
          cudss_sha256?: string;
        };
      }>("operations_v1_operations_get"),
    retry: false,
  });
  const resources = useQuery({
    queryKey: ["engine-inputs", project.id],
    queryFn: () => listResources(project.id),
    enabled: !runId,
  });
  const priorRuns = useQuery({
    queryKey: ["engine-wfrows-runs", project.id],
    enabled: !runId && operation === "wfrows",
    queryFn: () =>
      api<{ runs: EngineRun[]; next_cursor: string | null }>(
        "list_engine_runs_v1_projects__project_id__engine_runs_get",
        { path: { project_id: project.id }, query: { limit: 100 } },
      ),
    retry: false,
  });
  const capabilities = useQuery({
    queryKey: ["engine-capabilities"],
    enabled: !runId,
    queryFn: () =>
      api<{
        engine?: {
          cuda_probe_matches?: boolean;
          surface_cuda_authorized?: boolean;
          surface_cuda_probe_matches?: boolean;
          cudss_authorized?: boolean;
          cuda_slim_authorized?: boolean;
          worker_status: string;
          inference_authorized?: boolean;
          inference_cuda_authorized?: boolean;
          online_fetch_authorized?: boolean;
        };
      }>("capabilities_v1_capabilities_get"),
    retry: false,
  });

  const operations = runtime.data?.native_operations ?? runtime.data?.operations ?? [];
  const selected = operations.find((op) => op.invocation === operation);
  const unavailable = selected?.requires_provider && !capabilities.data?.engine?.inference_authorized;
  const allowZeroInputs = allowZeroInputsForOperation(operation);
  const wfrowsSessions = filterCompletedWfrowsRuns(priorRuns.data?.runs);
  const availableResources = (resources.data?.resources ?? []).filter(
    (r) => r.status === "AVAILABLE" && r.latest_revision_id,
  );
  const workerStatus = capabilities.data?.engine?.worker_status;
  const noAvailableRevisions = !resources.isPending && !resources.error && availableResources.length === 0;
  const cudaAvailable = Boolean(
    capabilities.data?.engine?.cuda_probe_matches && capabilities.data.engine.worker_status === "ONLINE",
  );
  const activePreset = SIMPLE_WORKFLOW_PRESETS.find((preset) => preset.operation === operation) ?? null;
  const primaryInput = inputs[0] ?? {
    name: activePreset?.defaultFilename || "ct.npy",
    id: "",
  };
  const simpleRecipeObject = useMemo(
    () =>
      buildSimpleModeRecipe({
        operation,
        inputName: primaryInput.name || activePreset?.defaultFilename || "ct.npy",
        computeMode,
        cudaAvailable,
      }),
    [operation, primaryInput.name, activePreset?.defaultFilename, computeMode, cudaAvailable],
  );
  const simpleRecipeJson =
    Object.keys(simpleRecipeObject).length === 0 ? "{}" : JSON.stringify(simpleRecipeObject, null, 2);
  const inputRequired = requiresInputForEngineForm({
    view,
    operation,
    inputFields: selected?.input_fields,
  });
  const noAvailableInputsForOp =
    noAvailableRevisions && !(view === "expert" && operation === "wfrows" && wfrowsSessions.length > 0);
  const hasMissingInputSelection =
    view === "simple"
      ? inputRequired && !primaryInput.id.trim()
      : inputRequired
        ? inputs.length === 0 || inputs.some((item) => !item.id.trim() || !item.name.trim())
        : inputs.some((item) => !item.id.trim() || !item.name.trim());
  const preflight = computeEngineLaunchBlockers({
    role,
    workerStatus,
    capabilitiesPending: capabilities.isPending,
    capabilitiesError: Boolean(capabilities.error),
    resourcesPending: resources.isPending,
    resourcesError: Boolean(resources.error),
    providerUnavailable: Boolean(unavailable),
    requiresInput: inputRequired,
    noAvailableRevisions: noAvailableInputsForOp,
    hasMissingInputSelection,
  });
  const showSimpleStages = Boolean(selected?.stages || operation === "run");
  const showSimpleComputeMode = operation === "run";
  const showSimpleOptionsGrid = showSimpleStages || showSimpleComputeMode || Boolean(selected?.budget);
  const preflightNotice = preflight.message ? (
    <InlineNotice
      tone="warning"
      className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-500/30 bg-amber-950/30 px-3.5 py-2.5 text-xs text-amber-200/90"
      actions={
        preflight.showImportLink ? (
          <Link
            to="/resources"
            className="shrink-0 font-medium text-amber-300 underline underline-offset-2 hover:text-amber-200"
          >
            Import assets
          </Link>
        ) : undefined
      }
    >
      <span>{preflight.message}</span>
    </InlineNotice>
  ) : null;

  const submit = useMutation({
    mutationFn: async () => {
      const options = buildEngineActionOptions(selected, { budget, keep, until, isRunView: false });
      const activeRecipe = view === "simple" ? simpleRecipeJson : recipe;
      const fingerprint = JSON.stringify([project.id, operation, activeRecipe, inputs, source, options]);
      if (retry.current?.fingerprint !== fingerprint) retry.current = { fingerprint, key: newIdempotencyKey() };
      const headers = { "Idempotency-Key": retry.current.key };
      return apiJson<EngineRun>(
        "start_engine_run_v1_projects__project_id__engine_runs_post",
        { path, headers },
        buildEngineStartPayload(operation, inputs, options, activeRecipe, source),
      );
    },
    onSuccess: (result) => {
      retry.current = null;
      setBudget("");
      setKeep("");
      setUntil("");
      navigate("/engine?run=" + result.run_id);
    },
  });
  const submitDisabled = submit.isPending || !selected || preflight.blocked;

  const selectOperation = (nextOp: string) => {
    setUntil("");
    setOperation(nextOp);
    setKeep("");
    const nextState = initialFormStateForOperation(nextOp, operations);
    setRecipe(nextState.recipe);
    setSource(nextState.source);
    setInputs(nextState.inputs);
    setBudget("");
  };

  const selectSimplePreset = (presetOperation: string) => {
    const preset = SIMPLE_WORKFLOW_PRESETS.find((item) => item.operation === presetOperation);
    const nextOpMeta = operations.find((op) => op.invocation === presetOperation);
    setOperation(presetOperation);
    setUntil("");
    setKeep("");
    setBudget("");
    setSource("");
    if (!preset?.requiresInput) {
      setInputs([]);
      setRecipe("{}");
      return;
    }
    const existingId = inputs[0]?.id ?? "";
    const existingResource = availableResources.find((r) => r.latest_revision_id === existingId);
    const boundName = autoBindInputFilename(existingResource?.name, presetOperation, nextOpMeta?.input_fields);
    setInputs([{ name: boundName, id: existingId }]);
    const nextRecipe = buildSimpleModeRecipe({
      operation: presetOperation,
      inputName: boundName,
      computeMode,
      cudaAvailable,
    });
    setRecipe(Object.keys(nextRecipe).length === 0 ? "{}" : JSON.stringify(nextRecipe, null, 2));
  };

  const prevViewRef = useRef(view);
  useEffect(() => {
    const previous = prevViewRef.current;
    if (previous === view) return;
    prevViewRef.current = view;
    if (previous === "simple" && view === "expert") {
      if (operation === "run") {
        setRecipe(simpleRecipeJson);
      }
      return;
    }
    if (previous === "expert" && view === "simple") {
      if (!SIMPLE_WORKFLOW_PRESETS.some((p) => p.operation === operation)) {
        selectSimplePreset("run");
      }
    }
  });

  const selectSimpleRevision = (revisionId: string) => {
    const resource = availableResources.find((r) => r.latest_revision_id === revisionId);
    const boundName = autoBindInputFilename(resource?.name, operation, selected?.input_fields);
    setInputs([{ name: boundName, id: revisionId }]);
    const nextRecipe = buildSimpleModeRecipe({
      operation,
      inputName: boundName,
      computeMode,
      cudaAvailable,
    });
    setRecipe(Object.keys(nextRecipe).length === 0 ? "{}" : JSON.stringify(nextRecipe, null, 2));
  };

  const stages = (
    <Field label="Stop after stage">
      <Select aria-label="Stop after stage" value={until} onChange={(e) => setUntil(e.target.value)}>
        <option value="">Full workflow</option>
        {["prepare", "field", "mesh", "flatten", "render"].map((stage) => (
          <option key={stage} value={stage}>
            {stage}
          </option>
        ))}
      </Select>
    </Field>
  );
  const iterations = (
    <Field label="Absolute iteration or sweep budget (optional)">
      <Input type="number" min={0} max={1000000} value={budget} onChange={(e) => setBudget(e.target.value)} />
    </Field>
  );
  const retention = selected?.keep_sweeps && (
    <Field label="Latest sweep fields to keep (blank keeps all)">
      <Input type="number" min={1} value={keep} onChange={(e) => setKeep(e.target.value)} />
    </Field>
  );

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Engine"
        title={runId ? "Engine run" : "Run a workflow"}
        description={
          runId
            ? "Monitor live stage progress, inspect verified outputs, or resume paused checkpoints."
            : view === "simple"
              ? "Choose a workflow and project scan to launch an Engine run."
              : "The Engine worker reads a private copy of each selected project asset revision. Use local filenames in the recipe."
        }
        actions={
          !runId && (native || workerStatus) ? (
            <>
              {native ? <StudioViewToggle /> : null}
              {workerStatus ? (
                <Badge tone={stateTone(workerStatus)} title="Native worker readiness">
                  Worker · {workerStatus}
                </Badge>
              ) : null}
            </>
          ) : undefined
        }
      />
      {resources.error && <ErrorNotice error={resources.error} onRetry={() => void resources.refetch()} />}
      {capabilities.error && <ErrorNotice error={capabilities.error} onRetry={() => void capabilities.refetch()} />}
      {runtime.error && <ErrorNotice error={runtime.error} onRetry={() => void runtime.refetch()} />}
      {submit.error && <ErrorNotice error={submit.error} onRetry={() => submit.mutate()} />}
      {runId ? (
        <section className="space-y-5">
          <NativeRunMonitor
            key={`${project.id}:${runId}`}
            projectId={project.id}
            runId={runId}
            title="Engine run"
            actions={
              <Link className="text-sm font-medium underline underline-offset-4" to="/engine">
                New engine run
              </Link>
            }
          />
        </section>
      ) : view === "simple" ? (
        <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
          <form
            className="space-y-5 lg:col-span-8"
            onSubmit={(e) => {
              e.preventDefault();
              if (submitDisabled) return;
              submit.mutate();
            }}
          >
            <Panel title="1. Workflow">
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                {SIMPLE_WORKFLOW_PRESETS.map((preset) => {
                  const Icon = PRESET_ICONS[preset.id as keyof typeof PRESET_ICONS];
                  const active = operation === preset.operation;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => selectSimplePreset(preset.operation)}
                      className={`rounded-lg border p-4 text-left transition-colors ${
                        active
                          ? "border-white bg-white/[0.04] text-white"
                          : "border-input bg-black/20 text-stone-200 hover:border-white/60"
                      }`}
                    >
                      <div
                        className={`mb-3 flex h-8 w-8 items-center justify-center rounded-md border ${
                          active
                            ? "border-white/25 bg-white/10 text-white"
                            : "border-border bg-black/30 text-muted-foreground"
                        }`}
                      >
                        <Icon className="size-4" aria-hidden="true" />
                      </div>
                      <div className="text-sm font-medium">{preset.title}</div>
                      <p className="mt-1 text-xs leading-relaxed text-muted-foreground">{preset.description}</p>
                    </button>
                  );
                })}
              </div>
              {runtime.isLoading ? (
                <p role="status" className="mt-3 text-xs text-muted-foreground">
                  Loading operations…
                </p>
              ) : !activePreset && selected ? (
                <p role="status" className="mt-3 text-xs text-muted-foreground">
                  Active operation: <code className="font-mono">{selected.invocation}</code> — {selected.summary}
                </p>
              ) : null}
            </Panel>

            <Panel
              title="2. Project inputs"
              actions={
                <Link
                  className="text-xs font-medium text-muted-foreground underline underline-offset-4 hover:text-white"
                  to="/resources"
                >
                  Import an asset
                </Link>
              }
            >
              {activePreset?.requiresInput === false || selected?.input_fields?.length === 0 ? (
                <p className="text-sm text-muted-foreground">No project input revisions required for this workflow.</p>
              ) : noAvailableRevisions ? (
                <Empty
                  title="No available project assets yet"
                  action={
                    <Button asChild variant="primary" size="sm">
                      <Link to="/resources">Import assets</Link>
                    </Button>
                  }
                >
                  Import a CT volume, fibre file, or winding field before queuing a native run.
                </Empty>
              ) : (
                <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
                  <div className="min-w-0 flex-1">
                    <Field label={activePreset?.inputLabel ?? "Project revision"}>
                      <Select
                        required={!allowZeroInputs}
                        aria-label={activePreset?.inputLabel ?? "Project revision"}
                        value={primaryInput.id}
                        onChange={(e) => selectSimpleRevision(e.target.value)}
                      >
                        <option value="">Select a revision</option>
                        {availableResources.map((r) => (
                          <option key={r.id} value={r.latest_revision_id!}>
                            {r.name} · v{r.latest_revision_no}
                          </option>
                        ))}
                      </Select>
                    </Field>
                  </div>
                  <div className="inline-flex h-10 shrink-0 items-center gap-1.5 rounded-md border border-border bg-black/20 px-3 text-xs text-muted-foreground">
                    <span className="h-1.5 w-1.5 rounded-full bg-stone-400" />
                    <span>
                      Bound as <code className="font-mono text-stone-200">{primaryInput.name || "ct.npy"}</code>
                    </span>
                  </div>
                </div>
              )}
            </Panel>

            <Panel title="3. Options">
              <div className="space-y-4">
                {showSimpleOptionsGrid ? (
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    {showSimpleStages && stages}
                    {showSimpleComputeMode && (
                      <Field label="Compute mode">
                        <Select
                          aria-label="Compute mode"
                          value={computeMode}
                          onChange={(e) => {
                            const nextMode = e.target.value as ComputeMode;
                            setComputeMode(nextMode);
                            const nextRecipe = buildSimpleModeRecipe({
                              operation,
                              inputName: primaryInput.name || activePreset?.defaultFilename || "ct.npy",
                              computeMode: nextMode,
                              cudaAvailable,
                            });
                            setRecipe(
                              Object.keys(nextRecipe).length === 0 ? "{}" : JSON.stringify(nextRecipe, null, 2),
                            );
                          }}
                        >
                          <option value="auto">Auto GPU / CPU</option>
                          <option value="gpu">GPU only (CUDA)</option>
                          <option value="cpu">CPU only</option>
                        </Select>
                      </Field>
                    )}
                    {selected?.budget && iterations}
                  </div>
                ) : null}

                <Disclosure
                  summary="Inspect generated JSON"
                  variant="subtle"
                  className={showSimpleOptionsGrid ? "border-t border-border/70 pt-3" : undefined}
                  triggerClassName="font-medium"
                >
                  <pre className="max-h-64 overflow-auto rounded-md border border-border bg-black/30 p-3 font-mono text-xs text-stone-300">
                    {simpleRecipeJson}
                  </pre>
                </Disclosure>

                {preflightNotice}

                <div className="flex justify-end">
                  <Button type="submit" variant="primary" disabled={submitDisabled}>
                    Queue native run
                  </Button>
                </div>
              </div>
            </Panel>
          </form>

          <SimpleStatusColumn project={project.id} />
        </div>
      ) : (
        <form
          className="space-y-5"
          onSubmit={(e) => {
            e.preventDefault();
            if (submitDisabled) return;
            submit.mutate();
          }}
        >
          <Panel title="Operation">
            <div className="space-y-3">
              <Field label="Operation">
                <Select aria-label="Operation" value={operation} onChange={(e) => selectOperation(e.target.value)}>
                  {operations.map((op) => (
                    <option key={op.invocation} value={op.invocation}>
                      {op.invocation}
                    </option>
                  ))}
                </Select>
              </Field>
              <p role="status" className="text-sm text-muted-foreground">
                {runtime.isLoading ? "Loading operations…" : selected?.summary}
              </p>
              {selected?.input_fields && (
                <p className="text-xs text-muted-foreground">
                  {selected.input_fields.length
                    ? `Input fields: ${selected.input_fields.join(", ")}`
                    : "No input revisions required."}
                </p>
              )}
              {selected?.requires_provider && (
                <p className="text-sm text-stone-300">
                  {unavailable
                    ? "This queue has no matching authorized provider and checkpoint."
                    : `Bind a checkpoint and put the native recipe in config. ${capabilities.data?.engine?.inference_cuda_authorized ? "CPU and CUDA requests are authorized." : "CPU only."}`}
                </p>
              )}
              {operation === "fetch-zarr" && (
                <p className="text-sm text-stone-300">
                  Put the pinned manifest in config. Bind a complete cache directory
                  {capabilities.data?.engine?.online_fetch_authorized
                    ? " or set online to true and remove the cache input."
                    : ". Online fetch is disabled."}
                </p>
              )}
              {["extract-sheet", "reconstruct", "benchmark"].includes(operation) && capabilities.data?.engine && (
                <div className="space-y-2">
                  <p className="text-sm text-muted-foreground">
                    GPU surface plugin:{" "}
                    {capabilities.data.engine.surface_cuda_authorized &&
                    capabilities.data.engine.surface_cuda_probe_matches
                      ? "authorized"
                      : "disabled"}
                    {" · "}cuDSS: {capabilities.data.engine.cudss_authorized ? "authorized" : "disabled"}
                    {operation === "extract-sheet" &&
                      ` · Remote Zarr: ${capabilities.data.engine.online_fetch_authorized ? "authorized" : "cache-only"}`}
                  </p>
                  <RuntimeVerificationDisclosure
                    entries={[
                      {
                        label: "GPU surface plugin SHA-256",
                        value:
                          capabilities.data.engine.surface_cuda_authorized &&
                          capabilities.data.engine.surface_cuda_probe_matches
                            ? runtime.data?.runtime_identity?.surface_cuda_sha256
                            : null,
                      },
                      {
                        label: "cuDSS plugin SHA-256",
                        value: capabilities.data.engine.cudss_authorized
                          ? runtime.data?.runtime_identity?.cudss_sha256
                          : null,
                      },
                    ]}
                  />
                </div>
              )}
            </div>
          </Panel>

          <Panel
            title="Project inputs"
            actions={
              <Link className="text-sm underline underline-offset-4" to="/resources">
                Import an asset
              </Link>
            }
          >
            <div className="space-y-3">
              {noAvailableRevisions && !allowZeroInputs && selected?.input_fields?.length !== 0 ? (
                <Empty
                  title="No available project assets yet"
                  action={
                    <Button asChild variant="primary" size="sm">
                      <Link to="/resources">Import assets</Link>
                    </Button>
                  }
                >
                  Import a project asset first, then bind its latest revision below.
                </Empty>
              ) : null}
              {inputs.map((input, index) => (
                <div key={index} className="flex flex-col items-stretch gap-2 sm:flex-row sm:items-center">
                  <Input
                    required
                    aria-label={"Filename " + (index + 1)}
                    value={input.name}
                    onChange={(e) =>
                      setInputs(inputs.map((item, i) => (i === index ? { ...item, name: e.target.value } : item)))
                    }
                  />
                  <Select
                    required
                    aria-label={"Revision " + (index + 1)}
                    value={input.id}
                    onChange={(e) => {
                      const nextId = e.target.value;
                      const resource = availableResources.find((r) => r.latest_revision_id === nextId);
                      setInputs(
                        inputs.map((item, i) =>
                          i === index
                            ? {
                                id: nextId,
                                name:
                                  item.name || autoBindInputFilename(resource?.name, operation, selected?.input_fields),
                              }
                            : item,
                        ),
                      );
                    }}
                  >
                    <option value="">Select a revision</option>
                    {availableResources.map((r) => (
                      <option key={r.id} value={r.latest_revision_id!}>
                        {r.name} · v{r.latest_revision_no}
                      </option>
                    ))}
                    {operation === "wfrows" && wfrowsSessions.length > 0 && (
                      <optgroup label="Completed WFROWS sessions">
                        {wfrowsSessions.map((r) => (
                          <option key={r.run_id} value={`wfrows:${r.run_id}`}>
                            wfrows:{r.run_id}
                          </option>
                        ))}
                      </optgroup>
                    )}
                  </Select>
                  {(inputs.length > 1 || allowZeroInputs || selected?.input_fields?.length === 0) && (
                    <Button
                      type="button"
                      size="sm"
                      variant="subtle"
                      onClick={() => setInputs(inputs.filter((_, i) => i !== index))}
                    >
                      Remove
                    </Button>
                  )}
                </div>
              ))}
              <Button
                type="button"
                size="sm"
                variant="subtle"
                disabled={selected?.input_fields?.length === 0}
                onClick={() => setInputs([...inputs, { name: "", id: "" }])}
              >
                Add input
              </Button>
            </div>
          </Panel>

          <Panel title="Recipe & options">
            <div className="space-y-4">
              <Field
                label="Recipe JSON"
                hint="Enter a JSON recipe (up to 1 MiB), or reference a saved project JSON asset."
              >
                <Textarea monospace required rows={12} value={recipe} onChange={(e) => setRecipe(e.target.value)} />
              </Field>
              <Disclosure
                summary="Reference a saved JSON asset"
                variant="subtle"
                className="text-xs text-muted-foreground"
                triggerClassName="font-medium"
              >
                <p className="leading-relaxed">
                  To load a verified project JSON file (up to 1 MiB) as the recipe or source, enter{" "}
                  <code className="font-mono text-stone-300">
                    {`{"schema":"sprezzatura-revision-v1","revision_id":"…"}`}
                  </code>
                  .
                </p>
              </Disclosure>
              <div className="flex flex-wrap gap-2">
                {operation === "run" && (
                  <Button
                    type="button"
                    size="sm"
                    variant="subtle"
                    onClick={() => setRecipe(JSON.stringify(sample, null, 2))}
                  >
                    Load synthetic CT example
                  </Button>
                )}
                {operation === "run" && cudaAvailable && (
                  <Button
                    type="button"
                    size="sm"
                    variant="subtle"
                    onClick={() => setRecipe(JSON.stringify(gpuSample, null, 2))}
                  >
                    Load CUDA field example
                  </Button>
                )}
              </div>
              {selected?.inline_options && (
                <Disclosure summary="Inline CT options" variant="bordered" contentClassName="space-y-3">
                  <p className="text-xs text-muted-foreground">
                    Use the input filenames above. The worker reads the grid shape from the CT.
                  </p>
                  <div>
                    <Button
                      type="button"
                      size="sm"
                      variant="subtle"
                      onClick={() => setRecipe(JSON.stringify(buildInlineRecipe(inputs[0]?.name), null, 2))}
                    >
                      Load inline CT example
                    </Button>
                  </div>
                  <KeyValue
                    rows={Object.entries(selected.inline_options).map(([name, type]) => [
                      name,
                      <span className="font-mono text-xs text-muted-foreground">{type}</span>,
                    ])}
                  />
                </Disclosure>
              )}
              {operation === "scroll run" && (
                <Field label="source.json">
                  <Textarea monospace required rows={8} value={source} onChange={(e) => setSource(e.target.value)} />
                </Field>
              )}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                {selected?.stages && stages}
                {selected?.budget && iterations}
                {retention}
              </div>
              {preflightNotice}
              <Button type="submit" variant="primary" disabled={submitDisabled}>
                Queue native run
              </Button>
            </div>
          </Panel>
        </form>
      )}
      {!runId && view === "expert" && <EngineHistory key={project.id} project={project.id} />}
      {!runId && (
        <p className="text-sm text-muted-foreground">
          Looking for previous runs?{" "}
          <Link to="/runs" className="text-stone-200 underline hover:text-white">
            View all native runs
          </Link>
          .
        </p>
      )}
    </div>
  );
}
