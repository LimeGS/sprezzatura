import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ArrowDown, Search } from "lucide-react";
import { api } from "../api/client";
import { Link, navigate } from "../router";
import {
  Button,
  Empty,
  ErrorNotice,
  formatDate,
  Input,
  Loading,
  PageHeader,
  Select,
  useProject,
  type Tone,
} from "../ui";
import { isNativeActiveStatus, nativeStatusTone } from "../components/nativeMonitorHelpers";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "../components/ui/table";
import { displayState } from "./screenHelpers";
import type { EngineRun } from "./engineHelpers";

export interface EngineRunSummary {
  run_id: string;
  attempt_id?: string;
  operation?: string;
  command?: string;
  status: string;
  submitted_at?: string;
}

export const NATIVE_STATUS_OPTIONS = [
  { value: "", label: "All states" },
  { value: "QUEUED", label: "Queued" },
  { value: "RUNNING", label: "Running" },
  { value: "STOP_REQUESTED", label: "Stop requested" },
  { value: "SUCCEEDED", label: "Completed" },
  { value: "PAUSED", label: "Paused" },
  { value: "STOPPED", label: "Stopped" },
  { value: "FAILED", label: "Failed" },
  { value: "AUDIT_FAILED", label: "Audit failed" },
  { value: "REJECTED", label: "Rejected" },
  { value: "RECONCILIATION_REQUIRED", label: "Reconciliation required" },
  { value: "INVALID_RECEIPT", label: "Invalid receipt" },
] as const;

const DOT_TONES: Record<Tone, string> = {
  good: "bg-emerald-400",
  warn: "bg-amber-400",
  bad: "bg-rose-500",
  info: "bg-sky-400",
  neutral: "bg-stone-400",
};

export function formatSubmittedAt(value: string | null | undefined, now: Date = new Date()): string {
  if (!value) return "—";
  const hasZone = /([zZ]|[+-]\d{2}:?\d{2})$/.test(value);
  const date = new Date(hasZone ? value : `${value}Z`);
  if (Number.isNaN(date.getTime())) return value;
  const clock = date.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", hour12: false });
  const diffMs = now.getTime() - date.getTime();
  if (diffMs >= 0 && diffMs < 60_000) {
    return `Just now · ${clock}`;
  }
  if (diffMs >= 0 && diffMs < 3_600_000) {
    return `${Math.floor(diffMs / 60_000)} min ago · ${clock}`;
  }
  if (diffMs >= 0 && diffMs < 86_400_000 && date.toDateString() === now.toDateString()) {
    return `${Math.floor(diffMs / 3_600_000)} hr ago · ${clock}`;
  }
  const yesterday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
  if (diffMs >= 0 && diffMs < 172_800_000 && date.toDateString() === yesterday.toDateString()) {
    return `Yesterday · ${clock}`;
  }
  return formatDate(value);
}

export function filterNativeRuns(
  runs: ReadonlyArray<EngineRunSummary | EngineRun>,
  status: string,
  search: string,
): Array<EngineRunSummary | EngineRun> {
  const query = search.trim().toLowerCase();
  const normalizedStatus = status.trim().toUpperCase();
  return runs.filter((run) => {
    if (normalizedStatus && run.status.toUpperCase() !== normalizedStatus) {
      return false;
    }
    if (!query) return true;
    const command = (run.command ?? "").toLowerCase();
    const operation = (run.operation ?? "").toLowerCase();
    const runId = run.run_id.toLowerCase();
    return command.includes(query) || operation.includes(query) || runId.includes(query);
  });
}

export function NativeRunsScreen() {
  const { project } = useProject();
  const [cursor, setCursor] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [statusFilter, setStatusFilter] = useState("");
  const [search, setSearch] = useState("");
  const trimmedSearch = search.trim();
  const [debouncedSearch, setDebouncedSearch] = useState(trimmedSearch);

  useEffect(() => {
    if (!trimmedSearch) {
      setDebouncedSearch("");
      return;
    }
    const timer = window.setTimeout(() => setDebouncedSearch(trimmedSearch), 200);
    return () => window.clearTimeout(timer);
  }, [trimmedSearch]);

  const history = useQuery({
    queryKey: ["engine-runs", project.id, cursor, statusFilter, debouncedSearch],
    queryFn: ({ signal }) =>
      api<{ runs: EngineRunSummary[]; next_cursor: string | null }>(
        "list_engine_runs_v1_projects__project_id__engine_runs_get",
        {
          path: { project_id: project.id },
          query: {
            cursor,
            limit: 100,
            status: statusFilter || undefined,
            q: debouncedSearch || undefined,
          },
          signal,
        },
      ),
    refetchInterval: (q) => (q.state.data?.runs.some((r) => isNativeActiveStatus(r.status)) ? 2500 : false),
    retry: false,
  });

  const rows = history.data?.runs ?? [];
  const nextCursor = history.data?.next_cursor ?? null;
  const hasFilters = Boolean(statusFilter || trimmedSearch);

  const handleStatusChange = (nextStatus: string) => {
    setStatusFilter(nextStatus);
    setCursor(null);
    setPage(1);
  };

  const handleSearchChange = (nextSearch: string) => {
    setSearch(nextSearch);
    setCursor(null);
    setPage(1);
  };

  const clearFilters = () => {
    setStatusFilter("");
    setSearch("");
    setCursor(null);
    setPage(1);
  };

  const filterCountLabel = (() => {
    if (!hasFilters || history.isPending || history.error) return null;
    const noun = rows.length === 1 ? "run" : "runs";
    if (!cursor && !nextCursor) return `${rows.length} matching ${noun}`;
    if (!cursor && nextCursor) return `${rows.length}+ matching ${noun}`;
    return `${rows.length} matching ${noun} on page ${page}`;
  })();

  return (
    <div className="mx-auto max-w-5xl space-y-6 pt-3">
      <PageHeader
        eyebrow="Sprezzatura · C++"
        title="Runs"
        description="Monitor native C++ engine executions and inspect committed products."
        actions={
          <Button variant="primary" asChild>
            <Link to="/engine">New C++ run</Link>
          </Button>
        }
      />

      <section aria-label="Filter runs" className="flex flex-wrap items-center gap-3">
        <div className="w-full sm:w-48">
          <Select
            aria-label="Filter by status"
            value={statusFilter}
            onChange={(event) => handleStatusChange(event.target.value)}
          >
            {NATIVE_STATUS_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </Select>
        </div>
        <div className="relative w-full sm:max-w-sm sm:flex-1">
          <Search
            className="pointer-events-none absolute top-3 left-3 size-4 text-muted-foreground"
            aria-hidden="true"
          />
          <Input
            aria-label="Filter by operation or run ID"
            type="search"
            value={search}
            onChange={(event) => handleSearchChange(event.target.value)}
            placeholder="Filter by operation or run ID"
            className="pl-9"
          />
        </div>
        {hasFilters ? (
          <Button variant="ghost" size="sm" onClick={clearFilters}>
            Clear filters
          </Button>
        ) : null}
        {filterCountLabel ? (
          <p className="ml-auto text-xs text-muted-foreground" aria-live="polite">
            {filterCountLabel}
          </p>
        ) : null}
      </section>

      {history.isPending ? <Loading label="Loading runs" /> : null}
      {history.error ? <ErrorNotice error={history.error} onRetry={() => void history.refetch()} /> : null}

      {!history.isPending && !history.error && !rows.length ? (
        <Empty
          title={hasFilters ? "No runs match this filter" : "No native runs yet"}
          action={
            hasFilters ? (
              <div className="flex flex-wrap items-center justify-center gap-2">
                <Button size="sm" onClick={clearFilters}>
                  Clear filters
                </Button>
                {nextCursor ? (
                  <Button
                    size="sm"
                    onClick={() => {
                      setCursor(nextCursor);
                      setPage((current) => current + 1);
                    }}
                  >
                    Scan older runs
                  </Button>
                ) : null}
              </div>
            ) : undefined
          }
        >
          {hasFilters ? (
            nextCursor ? (
              "No matching runs were found in this batch. Continue scanning older history or clear your filters."
            ) : (
              "Adjust the status or search filter to see other runs."
            )
          ) : (
            <>
              Start one from the{" "}
              <Link to="/engine" className="text-stone-200 underline hover:text-white">
                C++ engine
              </Link>
              .
            </>
          )}
        </Empty>
      ) : null}

      {rows.length ? (
        <section className="overflow-hidden rounded-lg border border-border bg-card">
          <div className="overflow-x-auto">
            <Table aria-label="Native engine runs">
              <TableHeader>
                <TableRow className="border-b border-border bg-white/[0.02]">
                  <TableHead className="px-4 py-3 text-xs font-medium text-muted-foreground">Operation</TableHead>
                  <TableHead className="px-4 py-3 text-xs font-medium text-muted-foreground">Run ID</TableHead>
                  <TableHead className="px-4 py-3 text-xs font-medium text-muted-foreground">Status</TableHead>
                  <TableHead className="px-4 py-3 text-xs font-medium text-muted-foreground">
                    <span className="inline-flex items-center gap-1.5 text-stone-300">
                      <span>Submitted</span>
                      <ArrowDown className="size-3.5 text-muted-foreground" aria-label="Sorted newest first" />
                    </span>
                  </TableHead>
                  <TableHead className="px-4 py-3 text-right text-xs font-medium text-muted-foreground">
                    Attempt
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className="divide-y divide-border text-sm">
                {rows.map((run) => {
                  const target = `/engine?run=${encodeURIComponent(run.run_id)}`;
                  const tone = nativeStatusTone(run.status);
                  const operationLabel = run.command ?? run.operation ?? "—";
                  return (
                    <TableRow
                      key={run.run_id}
                      onClick={() => navigate(target)}
                      className="cursor-pointer transition-colors hover:bg-white/[0.04]"
                    >
                      <TableCell className="px-4 py-3.5 font-medium text-stone-100">
                        <Link to={target} onClick={(event) => event.stopPropagation()} className="hover:underline">
                          {operationLabel}
                        </Link>
                      </TableCell>
                      <TableCell className="px-4 py-3.5 font-mono text-xs text-stone-300">{run.run_id}</TableCell>
                      <TableCell className="px-4 py-3.5">
                        <span className="inline-flex items-center gap-2 text-xs text-stone-200" title={run.status}>
                          <span className={`size-2 rounded-full ${DOT_TONES[tone]}`} aria-hidden="true" />
                          {displayState(run.status)}
                        </span>
                      </TableCell>
                      <TableCell
                        className="px-4 py-3.5 text-xs whitespace-nowrap text-muted-foreground"
                        title={run.submitted_at ? formatDate(run.submitted_at) : undefined}
                      >
                        {formatSubmittedAt(run.submitted_at)}
                      </TableCell>
                      <TableCell className="px-4 py-3.5 text-right font-mono text-xs text-muted-foreground">
                        {run.attempt_id ?? "—"}
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </div>
          {cursor || nextCursor ? (
            <div className="flex items-center justify-between gap-2 border-t border-border px-4 py-3">
              <span className="text-xs text-muted-foreground">Page {page}</span>
              <div className="flex items-center gap-2">
                {cursor ? (
                  <Button
                    size="sm"
                    onClick={() => {
                      setCursor(null);
                      setPage(1);
                    }}
                  >
                    First page
                  </Button>
                ) : null}
                {nextCursor ? (
                  <Button
                    size="sm"
                    onClick={() => {
                      setCursor(nextCursor);
                      setPage((current) => current + 1);
                    }}
                  >
                    Next page
                  </Button>
                ) : null}
              </div>
            </div>
          ) : null}
        </section>
      ) : null}
    </div>
  );
}
