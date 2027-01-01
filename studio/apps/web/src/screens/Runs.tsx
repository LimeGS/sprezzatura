import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type { Run } from "../api/types";
import {
  Badge,
  Button,
  Card,
  Empty,
  ErrorNotice,
  Input,
  Loading,
  PageHeader,
  Select,
  Stat,
  formatDate,
  stateTone,
  useProject,
  useStudioView,
} from "../ui";
import { isNativeEngine, Link } from "../router";
import { Table, TableHeader, TableHead, TableBody, TableRow, TableCell } from "../components/ui/table";
import { Layers, Play, TriangleAlert, Plus, RefreshCw, Search, Check } from "lucide-react";
import { displayState, isTerminalRunState, runsRefetchInterval, TERMINAL_RUN_STATES } from "./screenHelpers";

const STATES = [
  "",
  "QUEUED",
  "DISPATCHED",
  "RUNNING",
  "STOP_REQUESTED",
  "COMPLETED",
  "FAILED",
  "EXITED_NO_RECEIPT",
  "RECONCILIATION_REQUIRED",
  "CANCELLED",
];

export const TERMINAL = TERMINAL_RUN_STATES;
const ATTENTION = ["FAILED", "EXITED_NO_RECEIPT", "RECONCILIATION_REQUIRED"];

export { isTerminalRunState };

function useRecentRuns() {
  const { project } = useProject();
  return useQuery({
    queryKey: ["runs", project.id, "", ""],
    queryFn: () =>
      api<{ runs: Run[]; total: number; next_cursor: string | null }>("list_runs_v1_projects__project_id__runs_get", {
        path: { project_id: project.id },
        query: { limit: 100 },
      }),
    refetchInterval: (query) => runsRefetchInterval(query.state.data?.runs),
  });
}

/** Runs in flight, for the builder's side column. */
export function ActiveRuns() {
  const runs = useRecentRuns();
  const active = (runs.data?.runs ?? []).filter((run) => !isTerminalRunState(run.state));
  return (
    <section aria-label="Running now" className="rounded-xl border border-border bg-card/60 p-4">
      <p className="mb-2 text-sm font-semibold">Running now</p>
      {runs.isPending ? <p className="text-xs text-muted-foreground">Loading…</p> : null}
      {!runs.isPending && !active.length ? <p className="text-xs text-muted-foreground">No runs in flight.</p> : null}
      <ul className="space-y-1">
        {active.slice(0, 5).map((run) => (
          <li key={run.id}>
            <Link to={`/runs/${run.id}`} className="block rounded px-2 py-1 text-sm text-stone-200 hover:bg-white/5">
              {run.name}
              <span className="block text-xs text-muted-foreground">{displayState(run.state)}</span>
            </Link>
          </li>
        ))}
      </ul>
      <Link to="/runs" className="mt-2 block text-xs text-muted-foreground underline">
        All runs
      </Link>
    </section>
  );
}

function mergeRunsById(primary: Run[], extra: Run[]): Run[] {
  if (!extra.length) return primary;
  const seen = new Set(primary.map((run) => run.id));
  const merged = [...primary];
  for (const run of extra) {
    if (!seen.has(run.id)) {
      seen.add(run.id);
      merged.push(run);
    }
  }
  return merged;
}

/** Compact run list beside a run's monitor: in flight and failed first, then recent. */
export function RunsRail({ currentId }: { currentId: string }) {
  const { project } = useProject();
  const native = isNativeEngine();
  const runs = useRecentRuns();
  const [extraRuns, setExtraRuns] = useState<Run[]>([]);
  const [extraNextCursor, setExtraNextCursor] = useState<string | null | undefined>(undefined);
  const [loadingMore, setLoadingMore] = useState(false);
  const [loadMoreError, setLoadMoreError] = useState<unknown>(null);
  const loadToken = useRef(0);

  useEffect(() => {
    loadToken.current += 1;
    setExtraRuns([]);
    setExtraNextCursor(undefined);
    setLoadingMore(false);
    setLoadMoreError(null);
  }, [project.id]);

  const rows = useMemo(() => mergeRunsById(runs.data?.runs ?? [], extraRuns), [runs.data?.runs, extraRuns]);
  const nextCursor = extraNextCursor !== undefined ? extraNextCursor : (runs.data?.next_cursor ?? null);

  const loadMore = async () => {
    if (!nextCursor || loadingMore) return;
    const token = loadToken.current;
    setLoadingMore(true);
    setLoadMoreError(null);
    try {
      const page = await api<{ runs: Run[]; total: number; next_cursor: string | null }>(
        "list_runs_v1_projects__project_id__runs_get",
        {
          path: { project_id: project.id },
          query: { limit: 100, cursor: nextCursor },
        },
      );
      if (loadToken.current !== token) return;
      setExtraRuns((prev) => mergeRunsById(prev, page.runs));
      setExtraNextCursor(page.next_cursor);
    } catch (reason) {
      if (loadToken.current === token) setLoadMoreError(reason);
    } finally {
      if (loadToken.current === token) setLoadingMore(false);
    }
  };

  const recentLimit = 8 + extraRuns.length;
  const groups: Array<[string, Run[]]> = [
    ["In flight", rows.filter((run) => !isTerminalRunState(run.state))],
    ["Needs attention", rows.filter((run) => ATTENTION.includes(run.state))],
    [
      "Recent",
      rows.filter((run) => isTerminalRunState(run.state) && !ATTENTION.includes(run.state)).slice(0, recentLimit),
    ],
  ];
  return (
    <nav aria-label="Run list" className="space-y-4 rounded-xl border border-border bg-card/60 p-4">
      <div className="flex items-center gap-2">
        <p className="flex-1 text-sm font-semibold">Runs</p>
        <Link to={native ? "/engine" : "/simple"} className="text-xs underline">
          {native ? "New C++ run" : "Build field"}
        </Link>
      </div>
      {runs.error ? <ErrorNotice error={runs.error} onRetry={() => void runs.refetch()} /> : null}
      {loadMoreError ? <ErrorNotice error={loadMoreError} onRetry={() => void loadMore()} /> : null}
      {groups.map(([label, items]) =>
        items.length ? (
          <div key={label}>
            <p className="mb-1 text-[11px] font-medium tracking-wide text-muted-foreground uppercase">
              {label} · {items.length}
            </p>
            <ul className="space-y-1">
              {items.map((run) => (
                <li key={run.id}>
                  <Link
                    to={`/runs/${run.id}`}
                    aria-current={run.id === currentId ? "page" : undefined}
                    className={`block rounded-md border px-3 py-2 text-sm ${
                      run.id === currentId ? "border-stone-300 bg-secondary" : "border-transparent hover:bg-white/5"
                    }`}
                  >
                    <span className="block truncate text-stone-100">{run.name}</span>
                    <span className="block text-xs text-muted-foreground">{displayState(run.state)}</span>
                  </Link>
                </li>
              ))}
            </ul>
          </div>
        ) : null,
      )}
      {nextCursor ? (
        <Button size="sm" variant="subtle" className="w-full" disabled={loadingMore} onClick={() => void loadMore()}>
          {loadingMore ? "Loading more…" : "Load more"}
        </Button>
      ) : null}
      <Link to="/runs" className="block text-xs text-muted-foreground underline">
        Full table with filters
      </Link>
    </nav>
  );
}

export function RunsScreen({ embedded = false }: { embedded?: boolean }) {
  const { project } = useProject();
  const view = useStudioView();
  const native = isNativeEngine();
  const [state, setState] = useState("");
  const [search, setSearch] = useState("");
  const [extraRuns, setExtraRuns] = useState<Run[]>([]);
  const [extraNextCursor, setExtraNextCursor] = useState<string | null | undefined>(undefined);
  const [loadingMore, setLoadingMore] = useState(false);
  const [loadMoreError, setLoadMoreError] = useState<unknown>(null);
  const loadToken = useRef(0);

  useEffect(() => {
    loadToken.current += 1;
    setExtraRuns([]);
    setExtraNextCursor(undefined);
    setLoadingMore(false);
    setLoadMoreError(null);
  }, [project.id, state, search]);

  const runs = useQuery({
    queryKey: ["runs", project.id, state, search],
    queryFn: () =>
      api<{ runs: Run[]; total: number; next_cursor: string | null }>("list_runs_v1_projects__project_id__runs_get", {
        path: { project_id: project.id },
        query: { state: state || undefined, q: search || undefined, limit: 100 },
      }),
    refetchInterval: (query) => runsRefetchInterval(query.state.data?.runs),
  });

  const rows = useMemo(() => mergeRunsById(runs.data?.runs ?? [], extraRuns), [runs.data?.runs, extraRuns]);
  const nextCursor = extraNextCursor !== undefined ? extraNextCursor : (runs.data?.next_cursor ?? null);
  const active = rows.filter((run) => !isTerminalRunState(run.state)).length;
  const autoRefreshActive = runsRefetchInterval(runs.data?.runs) !== false;
  const needsAttention = rows.filter((run) => ATTENTION.includes(run.state)).length;

  const loadMore = async () => {
    if (!nextCursor || loadingMore) return;
    const token = loadToken.current;
    setLoadingMore(true);
    setLoadMoreError(null);
    try {
      const page = await api<{ runs: Run[]; total: number; next_cursor: string | null }>(
        "list_runs_v1_projects__project_id__runs_get",
        {
          path: { project_id: project.id },
          query: { state: state || undefined, q: search || undefined, limit: 100, cursor: nextCursor },
        },
      );
      if (loadToken.current !== token) return;
      setExtraRuns((prev) => mergeRunsById(prev, page.runs));
      setExtraNextCursor(page.next_cursor);
    } catch (reason) {
      if (loadToken.current === token) setLoadMoreError(reason);
    } finally {
      if (loadToken.current === token) setLoadingMore(false);
    }
  };

  return (
    <div className={embedded ? "space-y-6" : "space-y-6 pt-3"}>
      {embedded ? (
        <h2 className="text-lg font-semibold tracking-tight">Runs</h2>
      ) : (
        <PageHeader
          title="Runs"
          description={
            <>
              Track execution, measurements, publication, and physical review.
              <br />
              Missing receipts never count as completed runs.
            </>
          }
          actions={
            <Button variant="primary" asChild>
              <Link to={native ? "/engine" : view === "simple" ? "/simple" : "/plan"}>
                <Plus />
                {native ? "New C++ run" : view === "simple" ? "Build field" : "New plan"}
              </Link>
            </Button>
          }
        />
      )}

      <div className="grid gap-3 sm:grid-cols-3">
        <Stat label="Total runs" value={runs.data?.total ?? "—"} detail="Newest first" icon={<Layers />} />
        <Stat
          label="In flight"
          value={active}
          detail={nextCursor ? "In loaded results only" : "Queued, dispatched, or running"}
          icon={<Play />}
        />
        <Stat
          label="Needs attention"
          value={needsAttention}
          detail={nextCursor ? "In loaded results only" : "Failed, missing receipt, or reconciliation"}
          icon={<TriangleAlert />}
        />
      </div>

      <div className="flex flex-wrap items-center gap-4 py-1">
        <div className="w-full sm:w-56">
          <Select aria-label="Run state" value={state} onChange={(event) => setState(event.target.value)}>
            {STATES.map((item) => (
              <option key={item} value={item}>
                {item ? displayState(item) : "All states"}
              </option>
            ))}
          </Select>
        </div>
        <div className="relative w-full sm:w-96">
          <Search className="absolute top-3 left-3 size-4 text-muted-foreground" aria-hidden="true" />
          <Input
            aria-label="Search runs"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Filter by run name"
            className="pl-10"
          />
        </div>
        <Button
          onClick={() => {
            loadToken.current += 1;
            setExtraRuns([]);
            setExtraNextCursor(undefined);
            setLoadMoreError(null);
            void runs.refetch();
          }}
        >
          <RefreshCw />
          Refresh
        </Button>
        <span className="ml-auto text-xs text-muted-foreground">
          {autoRefreshActive ? "Auto-refresh · 4s" : "Auto-refresh · paused"}
        </span>
      </div>

      {runs.isPending ? <Loading label="Loading runs" /> : null}
      {runs.error ? <ErrorNotice error={runs.error} onRetry={() => void runs.refetch()} /> : null}

      {!runs.isPending && !rows.length ? (
        <Empty title="No runs match this filter">
          {embedded ? (
            "Start one above."
          ) : (
            <>
              Start from a{" "}
              <Link to={native ? "/engine" : "/plan"} className="text-amber-200 underline">
                {native ? "C++ engine run" : "plan"}
              </Link>
              .
            </>
          )}
        </Empty>
      ) : null}

      {rows.length ? (
        <Card className="gap-0 overflow-x-auto py-0">
          <Table aria-label="Runs">
            <TableHeader>
              <TableRow className="bg-white/[0.02]">
                {["Run", "State", "Execution", "Numerical", "Publication", "Attempts", "Updated"].map((label) => (
                  <TableHead key={label} className="px-6 py-4 text-sm font-medium text-stone-300">
                    {label}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((run) => (
                <TableRow key={run.id}>
                  <TableCell className="min-w-56 px-6 py-4 whitespace-normal">
                    <Link to={`/runs/${run.id}`} className="font-medium text-stone-100 hover:text-amber-100">
                      {run.name}
                    </Link>
                    <div className="font-mono text-[10px] text-text-subtle">
                      {run.id.slice(0, 8)} · {run.operation_id}
                    </div>
                  </TableCell>
                  <TableCell className="px-6 py-4">
                    <Badge tone={stateTone(run.state)} title={run.state}>
                      {run.state === "COMPLETED" ? <Check className="size-3.5" /> : null}
                      {displayState(run.state)}
                    </Badge>
                  </TableCell>
                  <TableCell className="px-6 py-4">
                    <Badge tone="neutral" title={run.execution_state}>
                      {displayState(run.execution_state)}
                    </Badge>
                  </TableCell>
                  <TableCell className="px-6 py-4">
                    <Badge
                      tone={
                        run.numerical_state === "MEASURED"
                          ? "good"
                          : run.numerical_state === "UNMEASURED"
                            ? "warn"
                            : "neutral"
                      }
                      title={run.numerical_state}
                    >
                      {displayState(run.numerical_state)}
                    </Badge>
                  </TableCell>
                  <TableCell className="px-6 py-4">
                    {run.publication_state === "PUBLISHED" ? (
                      <span className="inline-flex items-center gap-2 text-teal-200">
                        <span className="size-1.5 rounded-full bg-teal-200" />
                        Published
                      </span>
                    ) : (
                      <Badge tone={stateTone(run.publication_state)}>{displayState(run.publication_state)}</Badge>
                    )}
                  </TableCell>
                  <TableCell className="px-6 py-4 text-sm text-stone-300">{run.attempt_count}</TableCell>
                  <TableCell className="px-6 py-4 text-xs text-stone-400">{formatDate(run.updated_at)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border px-5 py-4">
            <p className="text-xs text-muted-foreground">
              Showing {rows.length} of {runs.data?.total ?? rows.length} runs
            </p>
            {nextCursor ? (
              <Button size="sm" variant="subtle" disabled={loadingMore} onClick={() => void loadMore()}>
                {loadingMore ? "Loading more…" : "Load more"}
              </Button>
            ) : null}
          </div>
          {loadMoreError ? (
            <div className="border-t border-border px-5 py-3">
              <ErrorNotice error={loadMoreError} onRetry={() => void loadMore()} />
            </div>
          ) : null}
        </Card>
      ) : null}
    </div>
  );
}
