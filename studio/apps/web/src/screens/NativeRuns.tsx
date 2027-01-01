import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { api } from "../api/client";
import { Link, navigate } from "../router";
import {
  Button,
  Empty,
  ErrorNotice,
  Input,
  Loading,
  PageHeader,
  Select,
  stateTone,
  useProject,
  type Tone,
} from "../ui";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "../components/ui/table";
import { displayState } from "./screenHelpers";
import type { EngineRun } from "./engineHelpers";

export interface EngineRunSummary {
  run_id: string;
  attempt_id?: string;
  operation?: string;
  command?: string;
  status: string;
}

const NATIVE_STATUS_OPTIONS = [
  { value: "", label: "All states" },
  { value: "QUEUED", label: "Queued" },
  { value: "RUNNING", label: "Running" },
  { value: "COMPLETED", label: "Completed" },
  { value: "FAILED", label: "Failed" },
  { value: "PAUSED", label: "Paused" },
  { value: "STOPPED", label: "Stopped" },
  { value: "INVALID_RECEIPT", label: "Invalid receipt" },
] as const;

const DOT_TONES: Record<Tone, string> = {
  good: "bg-emerald-500",
  warn: "bg-amber-400",
  bad: "bg-rose-500",
  info: "bg-sky-400",
  neutral: "bg-stone-400",
};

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
    const operation = (run.command ?? run.operation ?? "").toLowerCase();
    const runId = run.run_id.toLowerCase();
    return operation.includes(query) || runId.includes(query);
  });
}

export function NativeRunsScreen() {
  const { project } = useProject();
  const [cursor, setCursor] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState("");
  const [search, setSearch] = useState("");

  const history = useQuery({
    queryKey: ["engine-runs", project.id, cursor],
    queryFn: () =>
      api<{ runs: EngineRunSummary[]; next_cursor: string | null }>(
        "list_engine_runs_v1_projects__project_id__engine_runs_get",
        { path: { project_id: project.id }, query: { cursor, limit: 100 } },
      ),
    refetchInterval: (q) => (q.state.data?.runs.some((r) => ["QUEUED", "RUNNING"].includes(r.status)) ? 2500 : false),
    retry: false,
  });

  const allRuns = history.data?.runs ?? [];
  const rows = filterNativeRuns(allRuns, statusFilter, search);
  const hasFilters = Boolean(statusFilter || search.trim());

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

      <section aria-label="Filter runs" className="flex flex-col items-stretch gap-3 sm:flex-row sm:items-center">
        <div className="sm:w-44">
          <Select
            aria-label="Filter by status"
            value={statusFilter}
            onChange={(event) => setStatusFilter(event.target.value)}
          >
            {NATIVE_STATUS_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </Select>
        </div>
        <div className="relative max-w-md flex-1">
          <Search
            className="pointer-events-none absolute top-3 left-3 size-4 text-muted-foreground"
            aria-hidden="true"
          />
          <Input
            aria-label="Filter by operation or run ID"
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Filter by operation or run ID"
            className="pl-9"
          />
        </div>
      </section>

      {history.isPending ? <Loading label="Loading runs" /> : null}
      {history.error ? <ErrorNotice error={history.error} onRetry={() => void history.refetch()} /> : null}

      {!history.isPending && !history.error && !rows.length ? (
        <Empty title={hasFilters ? "No runs match this filter" : "No native runs yet"}>
          {hasFilters ? (
            "Adjust the status or search filter to see other runs."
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
                  <TableHead className="px-4 py-3 text-right text-xs font-medium text-muted-foreground">
                    Attempt
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className="divide-y divide-border text-sm">
                {rows.map((run) => {
                  const target = `/engine?run=${encodeURIComponent(run.run_id)}`;
                  const tone = stateTone(run.status);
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
                          <span className={`size-1.5 rounded-full ${DOT_TONES[tone]}`} aria-hidden="true" />
                          {displayState(run.status)}
                        </span>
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
          {cursor || history.data?.next_cursor ? (
            <div className="flex items-center justify-end gap-2 border-t border-border px-4 py-3">
              {cursor ? (
                <Button size="sm" onClick={() => setCursor(null)}>
                  First page
                </Button>
              ) : null}
              {history.data?.next_cursor ? (
                <Button size="sm" onClick={() => setCursor(history.data.next_cursor)}>
                  Next page
                </Button>
              ) : null}
            </div>
          ) : null}
        </section>
      ) : null}
    </div>
  );
}
