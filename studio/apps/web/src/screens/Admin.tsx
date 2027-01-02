import { useMemo, useState } from "react";
import { Tabs } from "radix-ui";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type {
  Archive,
  Artifact,
  AuditEvent,
  Bookmark,
  ModelTool,
  Pin,
  Reservation,
  Resource,
  RestoreJob,
  RetentionApply,
  RetentionPreview,
  Run,
  RuntimeProfile,
  StorageRoot,
  StorageUsage,
  Worker,
} from "../api/types";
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
  Select,
  Stat,
  formatBytes,
  formatDate,
  pretty,
  stateTone,
  useConfirm,
  useProject,
} from "../ui";
import { Link, replaceRoute, useSearchParam } from "../router";
import { ArchiveRestore, HardDrive, RefreshCw, Server, ShieldCheck } from "lucide-react";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "../components/ui/table";
import {
  adminQueryFlags,
  bookmarkHref,
  buildBookmarkOptions,
  deriveHostPlatform,
  filterBookmarkOptions,
  resolveAdminTab,
  restoresRefetchInterval,
  visibleAdminTabs,
  type BookmarkTargetType,
  type CapabilitiesLike,
} from "./adminHelpers";

export function AdminScreen() {
  const { project, role } = useProject();
  const confirm = useConfirm();
  const client = useQueryClient();
  const isAdmin = role === "admin";
  const canOperate = isAdmin || role === "operator";
  const tabParam = useSearchParam("tab");
  const tabs = visibleAdminTabs(isAdmin);
  const activeTab = resolveAdminTab(tabParam, isAdmin);

  const handleTabChange = (nextTab: string) => {
    const params = new URLSearchParams(window.location.search);
    params.set("tab", nextTab);
    replaceRoute(`${window.location.pathname}?${params.toString()}`);
  };

  const queryFlags = adminQueryFlags(activeTab, isAdmin);

  const capabilities = useQuery({
    queryKey: ["capabilities"],
    queryFn: () => api<CapabilitiesLike>("capabilities_v1_capabilities_get"),
    enabled: queryFlags.capabilities,
  });
  const derivedPlatform = deriveHostPlatform(capabilities.data);

  const runtimes = useQuery({
    queryKey: ["runtimes"],
    queryFn: () => api<{ runtimes: RuntimeProfile[] }>("list_runtimes_v1_admin_runtimes_get"),
    enabled: queryFlags.runtimes,
  });
  const workers = useQuery({
    queryKey: ["workers"],
    queryFn: () => api<{ workers: Worker[] }>("list_workers_v1_admin_workers_get"),
    enabled: queryFlags.workers,
  });
  const roots = useQuery({
    queryKey: ["storage-roots", project.id],
    queryFn: () =>
      api<{ roots: StorageRoot[]; usage: StorageUsage }>("roots_v1_projects__project_id__storage_roots_get", {
        path: { project_id: project.id },
      }),
    enabled: queryFlags.roots,
  });
  const pins = useQuery({
    queryKey: ["pins", project.id],
    queryFn: () =>
      api<{ pins: Pin[] }>("pins_v1_projects__project_id__storage_pins_get", { path: { project_id: project.id } }),
    enabled: queryFlags.pins,
  });
  const reservations = useQuery({
    queryKey: ["reservations", project.id],
    queryFn: () =>
      api<{ reservations: Reservation[] }>("reservations_v1_projects__project_id__storage_reservations_get", {
        path: { project_id: project.id },
      }),
    enabled: queryFlags.reservations,
  });
  const archives = useQuery({
    queryKey: ["archives", project.id],
    queryFn: () =>
      api<{ archives: Archive[] }>("list_archives_v1_projects__project_id__archives_get", {
        path: { project_id: project.id },
      }),
    enabled: queryFlags.archives,
  });
  const restores = useQuery({
    queryKey: ["restores", project.id],
    queryFn: () =>
      api<{ restores: RestoreJob[] }>("list_restores_v1_projects__project_id__restores_get", {
        path: { project_id: project.id },
      }),
    enabled: queryFlags.restores,
    refetchInterval: (query) => restoresRefetchInterval(activeTab, query.state.data?.restores),
  });
  const bookmarks = useQuery({
    queryKey: ["bookmarks", project.id],
    queryFn: () =>
      api<{ bookmarks: Bookmark[] }>("list_bookmarks_v1_projects__project_id__bookmarks_get", {
        path: { project_id: project.id },
      }),
    enabled: queryFlags.bookmarks,
  });
  const modelTools = useQuery({
    queryKey: ["model-tools"],
    queryFn: () => api<{ model_tools: ModelTool[] }>("list_model_tools_v1_admin_model_tools_get"),
    enabled: queryFlags.modelTools,
  });
  const audit = useQuery({
    queryKey: ["audit", project.id],
    queryFn: () =>
      api<{ events: AuditEvent[] }>("audit_events_v1_admin_audit_get", {
        query: { project_id: project.id, limit: 200 },
      }),
    enabled: queryFlags.audit,
  });

  const [runtimeName, setRuntimeName] = useState("cpu-local");
  const [runtimePython, setRuntimePython] = useState("");
  const [runtimeCli, setRuntimeCli] = useState("");
  const [runtimePlatformOverride, setRuntimePlatformOverride] = useState<string | null>(null);
  const runtimePlatform = runtimePlatformOverride ?? derivedPlatform;
  const [runtimeKind, setRuntimeKind] = useState("cpu");
  const [runtimeCuda, setRuntimeCuda] = useState(false);

  const [archivePath, setArchivePath] = useState("");
  const [archiveSha, setArchiveSha] = useState("");

  const [bookmarkName, setBookmarkName] = useState("");
  const [bookmarkType, setBookmarkType] = useState<BookmarkTargetType>("resource");
  const [bookmarkTarget, setBookmarkTarget] = useState("");
  const [bookmarkSearch, setBookmarkSearch] = useState("");
  const [manualBookmarkId, setManualBookmarkId] = useState(false);

  const pickerEnabled = canOperate && activeTab === "bookmarks";
  const pickerResources = useQuery({
    queryKey: ["admin-bookmark-resources", project.id],
    queryFn: () =>
      api<{ resources: Resource[] }>("list_resources_v1_projects__project_id__resources_get", {
        path: { project_id: project.id },
        query: { limit: 200 },
      }),
    enabled: pickerEnabled && bookmarkType === "resource",
  });
  const pickerRuns = useQuery({
    queryKey: ["admin-bookmark-runs", project.id],
    queryFn: () =>
      api<{ runs: Run[] }>("list_runs_v1_projects__project_id__runs_get", {
        path: { project_id: project.id },
        query: { limit: 200 },
      }),
    enabled: pickerEnabled && bookmarkType === "run",
  });
  const pickerArtifacts = useQuery({
    queryKey: ["admin-bookmark-artifacts", project.id],
    queryFn: () =>
      api<{ artifacts: Artifact[] }>("list_artifacts_v1_projects__project_id__artifacts_get", {
        path: { project_id: project.id },
        query: { limit: 200 },
      }),
    enabled: pickerEnabled && bookmarkType === "artifact",
  });

  const bookmarkOptions = useMemo(
    () =>
      buildBookmarkOptions(bookmarkType, {
        resources: pickerResources.data?.resources,
        runs: pickerRuns.data?.runs,
        artifacts: pickerArtifacts.data?.artifacts,
      }),
    [bookmarkType, pickerResources.data?.resources, pickerRuns.data?.runs, pickerArtifacts.data?.artifacts],
  );
  const filteredBookmarkOptions = useMemo(
    () => filterBookmarkOptions(bookmarkOptions, bookmarkSearch),
    [bookmarkOptions, bookmarkSearch],
  );
  const activePickerQuery =
    bookmarkType === "resource" ? pickerResources : bookmarkType === "run" ? pickerRuns : pickerArtifacts;
  const effectiveBookmarkTarget = manualBookmarkId
    ? bookmarkTarget
    : filteredBookmarkOptions.some((option) => option.id === bookmarkTarget)
      ? bookmarkTarget
      : "";

  const [toolName, setToolName] = useState("");
  const [toolKind, setToolKind] = useState("model");
  const [toolVersion, setToolVersion] = useState("");
  const [toolPath, setToolPath] = useState("");
  const [toolSha, setToolSha] = useState("");

  const [preview, setPreview] = useState<RetentionPreview | null>(null);
  const [applyResult, setApplyResult] = useState<RetentionApply | null>(null);
  const [includeCache, setIncludeCache] = useState(false);
  const isStudioAdmin = isAdmin && runtimes.isSuccess;
  const clearGlobalCache = isStudioAdmin && includeCache;

  const invalidate = (keys: string[]) => {
    for (const key of keys) void client.invalidateQueries({ queryKey: [key] });
  };

  const createRuntime = useMutation({
    mutationFn: () =>
      api<RuntimeProfile>("create_runtime_v1_admin_runtimes_post", {
        body: {
          name: runtimeName.trim(),
          kind: runtimeKind,
          platform: runtimePlatform.trim(),
          python_executable: runtimePython.trim() || null,
          cli_executable: runtimeCli.trim() || null,
          cuda: runtimeCuda,
          capabilities: {},
        },
      }),
    onSuccess: () => invalidate(["runtimes", "capabilities"]),
  });

  const releaseReservation = useMutation({
    mutationFn: (id: string) =>
      api("release_reservation_v1_projects__project_id__storage_reservations__reservation_id__delete", {
        path: { project_id: project.id, reservation_id: id },
      }),
    onSuccess: () => invalidate(["reservations", "storage-roots"]),
  });

  const deletePin = useMutation({
    mutationFn: (id: string) =>
      api("delete_pin_v1_projects__project_id__storage_pins__pin_id__delete", {
        path: { project_id: project.id, pin_id: id },
      }),
    onSuccess: () => invalidate(["pins", "storage-roots"]),
  });

  const retentionPreview = useMutation({
    mutationFn: () =>
      api<RetentionPreview>("retention_preview_v1_projects__project_id__storage_retention_preview_post", {
        path: { project_id: project.id },
        body: { dry_run: true, include_cache: clearGlobalCache },
      }),
    onSuccess: (result) => {
      setPreview(result);
      setApplyResult(null);
    },
  });

  const retentionApply = useMutation({
    mutationFn: () =>
      api<RetentionApply>("retention_apply_v1_projects__project_id__storage_retention_apply_post", {
        path: { project_id: project.id },
        body: { dry_run: false, include_cache: clearGlobalCache },
      }),
    onSuccess: (result) => {
      setApplyResult(result);
      setPreview(result.preview);
      invalidate(["storage-roots", "archives", "pins", "reservations", "runs", "artifacts"]);
    },
  });

  const createArchive = useMutation({
    mutationFn: () =>
      api<Archive>("create_archive_v1_projects__project_id__archives_post", {
        path: { project_id: project.id },
        body: { path: archivePath.trim(), sha256: archiveSha.trim() || null },
      }),
    onSuccess: () => {
      setArchivePath("");
      setArchiveSha("");
      invalidate(["archives"]);
    },
  });

  const createRestore = useMutation({
    mutationFn: (archiveId: string) =>
      api<RestoreJob>("create_restore_v1_projects__project_id__archives__archive_id__restore_post", {
        path: { project_id: project.id, archive_id: archiveId },
        body: {},
      }),
    onSuccess: () => {
      invalidate(["restores", "archives"]);
    },
  });

  const createBookmark = useMutation({
    mutationFn: () =>
      api("create_bookmark_v1_projects__project_id__bookmarks_post", {
        path: { project_id: project.id },
        body: {
          name: bookmarkName.trim(),
          target_type: bookmarkType,
          target_id: effectiveBookmarkTarget.trim(),
          view: {},
        },
      }),
    onSuccess: () => {
      setBookmarkName("");
      setBookmarkTarget("");
      setBookmarkSearch("");
      invalidate(["bookmarks"]);
    },
  });

  const deleteBookmark = useMutation({
    mutationFn: (id: string) =>
      api("delete_bookmark_v1_projects__project_id__bookmarks__bookmark_id__delete", {
        path: { project_id: project.id, bookmark_id: id },
      }),
    onSuccess: () => invalidate(["bookmarks"]),
  });

  const createTool = useMutation({
    mutationFn: () =>
      api("create_model_tool_v1_admin_model_tools_post", {
        body: {
          name: toolName.trim(),
          kind: toolKind,
          version: toolVersion.trim(),
          path: toolPath.trim() || null,
          sha256: toolSha.trim() || null,
          trust: "PINNED",
          capabilities: {},
        },
      }),
    onSuccess: () => {
      setToolName("");
      setToolVersion("");
      setToolPath("");
      setToolSha("");
      invalidate(["model-tools"]);
    },
  });

  const rootsPayload = roots.data;
  const usage = rootsPayload?.usage;

  return (
    <div className="min-w-0 space-y-8">
      <PageHeader
        eyebrow="Admin & library"
        title="Runtimes, storage and proof"
        description="Studio never guesses capability. A runtime becomes usable only when its executable resolves here; storage policy, restores, audit and model pins stay inspectable."
      />

      {!isAdmin ? (
        <p className="rounded-lg border border-border bg-secondary/40 p-4 text-sm leading-6 text-muted-foreground">
          You are {role} on this project. Runtime, worker, model-tool and audit management require the admin role.
        </p>
      ) : null}

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {isAdmin ? (
          <>
            <Stat
              label="Runtimes"
              value={runtimes.data?.runtimes.length ?? "—"}
              detail="executable-resolved profiles"
            />
            <Stat
              label="Workers"
              value={workers.data?.workers.length ?? "—"}
              detail={`${workers.data?.workers.filter((item) => item.status === "ONLINE").length ?? 0} online`}
            />
            <Stat
              label="Workspace"
              value={formatBytes(usage?.workspace_bytes)}
              detail={`${usage?.run_count ?? 0} runs`}
            />
            <Stat
              label="Reserved"
              value={formatBytes(usage?.reserved_bytes)}
              detail={`${usage?.pin_count ?? 0} pinned revisions`}
            />
          </>
        ) : (
          <>
            <Stat
              label="Workspace"
              value={formatBytes(usage?.workspace_bytes)}
              detail={`${usage?.run_count ?? 0} runs`}
            />
            <Stat
              label="Reserved"
              value={formatBytes(usage?.reserved_bytes)}
              detail={`${usage?.pin_count ?? 0} pinned revisions`}
            />
            <Stat label="Pins" value={pins.data?.pins.length ?? usage?.pin_count ?? 0} detail="protected revisions" />
            <Stat label="Bookmarks" value={bookmarks.data?.bookmarks.length ?? 0} detail="saved shortcuts" />
          </>
        )}
      </div>

      <Tabs.Root value={activeTab} onValueChange={handleTabChange} className="min-w-0 space-y-6">
        <Tabs.List
          aria-label="Admin sections"
          className="flex flex-wrap items-center gap-2 border-b border-border pb-3"
        >
          {tabs.map((tab) => (
            <Tabs.Trigger
              key={tab.id}
              value={tab.id}
              className="rounded-full px-3.5 py-1.5 text-sm font-medium text-stone-400 transition-colors hover:bg-white/5 hover:text-stone-100 data-[state=active]:bg-stone-100 data-[state=active]:text-stone-950"
            >
              {tab.label}
            </Tabs.Trigger>
          ))}
        </Tabs.List>

        {isAdmin ? (
          <Tabs.Content value="runtimes" className="min-w-0 space-y-6">
            <div className="grid gap-6 xl:grid-cols-2 [&>*]:min-w-0">
              <Panel
                title={
                  <span className="flex items-center gap-2">
                    <Server className="size-5 text-muted-foreground" aria-hidden="true" />
                    Runtime profiles
                  </span>
                }
              >
                {runtimes.isPending ? <Loading /> : null}
                {runtimes.error ? <ErrorNotice error={runtimes.error} /> : null}
                <div className="space-y-2">
                  {(runtimes.data?.runtimes ?? []).map((runtime) => (
                    <div key={runtime.id} className="rounded-lg border border-border bg-background/40 p-4">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm text-stone-100">{runtime.name}</span>
                        <Badge tone={stateTone(runtime.status)}>{runtime.status}</Badge>
                        <Badge tone="neutral">{runtime.kind}</Badge>
                        {runtime.cuda ? <Badge tone="warn">cuda</Badge> : null}
                      </div>
                      <p className="mt-2 break-all font-mono text-xs leading-5 text-muted-foreground">
                        python {runtime.python_executable ?? "—"} · cli {runtime.cli_executable ?? "—"}
                      </p>
                    </div>
                  ))}
                  {!runtimes.data?.runtimes.length && !runtimes.isPending ? (
                    <p className="text-sm leading-6 text-muted-foreground">
                      No runtime registered. Set <code className="text-stone-300">WINDING_FIELD_CLI_BIN</code> or
                      register one below.
                    </p>
                  ) : null}
                </div>
                <form
                  className="mt-6 space-y-5 border-t border-border pt-5"
                  onSubmit={(event) => {
                    event.preventDefault();
                    createRuntime.mutate();
                  }}
                >
                  <div className="grid gap-3 sm:grid-cols-3">
                    <Field label="Name">
                      <Input value={runtimeName} onChange={(event) => setRuntimeName(event.target.value)} required />
                    </Field>
                    <Field label="Kind">
                      <Select value={runtimeKind} onChange={(event) => setRuntimeKind(event.target.value)}>
                        {["cpu", "cuda", "build", "linux"].map((kind) => (
                          <option key={kind} value={kind}>
                            {kind}
                          </option>
                        ))}
                      </Select>
                    </Field>
                    <Field label="Platform">
                      <Input
                        value={runtimePlatform}
                        onChange={(event) => setRuntimePlatformOverride(event.target.value)}
                      />
                    </Field>
                  </div>
                  <Field label="Python executable" hint="used by module operations (python -m …)">
                    <Input
                      value={runtimePython}
                      onChange={(event) => setRuntimePython(event.target.value)}
                      placeholder="/path/to/venv/bin/python"
                    />
                  </Field>
                  <Field label="CLI executable" hint="used by root commands (winding-field console script)">
                    <Input
                      value={runtimeCli}
                      onChange={(event) => setRuntimeCli(event.target.value)}
                      placeholder="/path/to/venv/bin/winding-field"
                    />
                  </Field>
                  <label className="flex items-center gap-3 text-sm leading-6 text-muted-foreground">
                    <input
                      type="checkbox"
                      checked={runtimeCuda}
                      onChange={(event) => setRuntimeCuda(event.target.checked)}
                      className="size-4 shrink-0 accent-stone-100"
                    />
                    claim CUDA (still unqualified until measured)
                  </label>
                  <Button type="submit" variant="primary" disabled={!runtimeName.trim() || createRuntime.isPending}>
                    Register runtime
                  </Button>
                  {createRuntime.error ? <ErrorNotice error={createRuntime.error} /> : null}
                </form>
              </Panel>

              <Panel
                title="Workers"
                actions={
                  <Button size="sm" variant="ghost" onClick={() => void workers.refetch()}>
                    <RefreshCw aria-hidden="true" />
                    Refresh
                  </Button>
                }
              >
                {workers.isPending ? <Loading /> : null}
                {workers.error ? <ErrorNotice error={workers.error} /> : null}
                {workers.data?.workers.length ? (
                  <div className="space-y-2">
                    {workers.data.workers.map((worker) => (
                      <div key={worker.id} className="rounded-lg border border-border bg-background/40 p-4">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-sm text-stone-100">{worker.name}</span>
                          <Badge tone={stateTone(worker.status)}>{worker.status}</Badge>
                          <span className="ml-auto break-all font-mono text-xs text-muted-foreground">
                            {worker.id === "native" ? "Native queue" : (worker.hostname ?? "unknown host")}
                          </span>
                        </div>
                        <p className="mt-2 text-sm leading-6 text-muted-foreground">
                          {worker.id === "native" ? (
                            "Status follows the worker’s exclusive queue lock."
                          ) : (
                            <>
                              heartbeat {formatDate(worker.last_heartbeat)} · started {formatDate(worker.started_at)}
                            </>
                          )}
                        </p>
                      </div>
                    ))}
                  </div>
                ) : !workers.isPending ? (
                  <Empty title="No workers registered">Start the worker agent with the shared worker token.</Empty>
                ) : null}
              </Panel>
            </div>

            <details className="panel p-5">
              <summary className="cursor-pointer text-sm font-medium text-stone-200">
                Runtime resolution reference
              </summary>
              <div className="mt-3">
                <KeyValue
                  rows={[
                    ["CLI binary", <code className="text-stone-300">WINDING_FIELD_CLI_BIN</code>],
                    ["Python", <code className="text-stone-300">WINDING_FIELD_CLI_PYTHON</code>],
                    ["Cuda claim", <code className="text-stone-300">STUDIO_CUDA_AVAILABLE=1</code>],
                    ["Precedence", "environment → registered profile → frozen contract candidates"],
                    ["Qualification", "resolution makes a plan READY; numerical qualification is separate evidence"],
                  ]}
                />
              </div>
            </details>
          </Tabs.Content>
        ) : null}

        <Tabs.Content value="storage" className="min-w-0 space-y-6">
          <div className="grid gap-6 xl:grid-cols-2 [&>*]:min-w-0">
            <Panel
              title={
                <span className="flex items-center gap-2">
                  <HardDrive className="size-5 text-muted-foreground" aria-hidden="true" />
                  Storage
                </span>
              }
            >
              {roots.isPending ? <Loading /> : null}
              {roots.error ? <ErrorNotice error={roots.error} /> : null}
              {rootsPayload ? (
                <div className="space-y-2">
                  {rootsPayload.roots.map((root) => (
                    <div key={root.id} className="rounded-lg border border-border bg-background/40 p-4">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm text-stone-100">{root.name}</span>
                        <Badge tone={root.managed ? "good" : "warn"}>{root.managed ? "managed" : "registered"}</Badge>
                        <Badge tone="neutral">{root.kind}</Badge>
                        {root.read_only ? <Badge tone="warn">read-only</Badge> : null}
                        <span className="ml-auto text-sm text-muted-foreground">
                          {formatBytes(root.free_bytes)} free
                        </span>
                      </div>
                      {root.path ? (
                        <p className="mt-2 break-all font-mono text-xs leading-5 text-muted-foreground">{root.path}</p>
                      ) : null}
                    </div>
                  ))}
                </div>
              ) : null}
              {usage ? (
                <div className="mt-5 grid gap-3 text-sm text-muted-foreground sm:grid-cols-2">
                  <span>Workspace: {formatBytes(usage.workspace_bytes)}</span>
                  <span>Published: {formatBytes(usage.published_bytes)}</span>
                  <span>Reserved: {formatBytes(usage.reserved_bytes)}</span>
                  <span>Pins: {usage.pin_count}</span>
                </div>
              ) : null}
            </Panel>

            <Panel title="Retention">
              <p className="mb-4 text-sm leading-6 text-muted-foreground">
                Preview reclaimable storage before applying cleanup. Protected runs stay in place.
              </p>
              {isStudioAdmin ? (
                <label className="mb-3 flex items-center gap-2 text-sm text-muted-foreground">
                  <input
                    type="checkbox"
                    checked={includeCache}
                    onChange={(event) => {
                      setIncludeCache(event.target.checked);
                      setPreview(null);
                      setApplyResult(null);
                    }}
                    className="rounded border-border"
                  />
                  Include global rebuildable cache (Studio admins only)
                </label>
              ) : null}
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  size="sm"
                  variant="subtle"
                  onClick={() => retentionPreview.mutate()}
                  disabled={retentionPreview.isPending}
                >
                  {retentionPreview.isPending ? "Scanning…" : "Preview cleanup"}
                </Button>
                {isAdmin && preview ? (
                  <Button
                    size="sm"
                    variant="danger"
                    disabled={retentionApply.isPending || !preview.candidates.length}
                    onClick={async () => {
                      const candidateCount = preview.candidates.length;
                      const visibleCandidates = preview.candidates.slice(0, 5);
                      const remainingCount = candidateCount - visibleCandidates.length;
                      const ok = await confirm({
                        title: "Apply retention cleanup?",
                        description: `Delete ${candidateCount} candidate path${candidateCount === 1 ? "" : "s"} and free ${formatBytes(preview.candidate_bytes)} of storage? This cannot be undone.${preview.protected.length ? ` ${preview.protected.length} protected run${preview.protected.length === 1 ? "" : "s"} stay in place.` : ""}`,
                        details: (
                          <div className="divide-y divide-border/60 rounded-md border border-border/80 bg-background/60">
                            {visibleCandidates.map((candidate, index) => (
                              <div
                                key={candidate.path ?? `${candidate.kind}:${candidate.run_id ?? index}`}
                                className="flex items-center justify-between gap-3 px-3.5 py-2.5 text-xs"
                              >
                                <div className="flex min-w-0 items-center gap-2">
                                  <span className="truncate font-mono text-stone-200">
                                    {candidate.path ?? `${candidate.kind}:${candidate.run_id ?? index}`}
                                  </span>
                                  <span className="inline-flex shrink-0 items-center rounded border border-amber-500/20 bg-amber-500/10 px-1.5 py-0.5 text-[10px] font-medium text-amber-400">
                                    {candidate.reason || candidate.kind}
                                  </span>
                                </div>
                                <span className="shrink-0 font-mono text-stone-300 tabular-nums">
                                  {formatBytes(candidate.bytes)}
                                </span>
                              </div>
                            ))}
                            {remainingCount > 0 ? (
                              <div className="px-3.5 py-2 text-xs text-muted-foreground">
                                +{remainingCount} more candidate path{remainingCount === 1 ? "" : "s"}
                              </div>
                            ) : null}
                          </div>
                        ),
                        confirmLabel: "Apply cleanup",
                        tone: "danger",
                      });
                      if (ok) {
                        retentionApply.mutate();
                      }
                    }}
                  >
                    Apply cleanup
                  </Button>
                ) : null}
                {preview ? (
                  <span className="text-sm text-muted-foreground">
                    {formatBytes(preview.candidate_bytes)} reclaimable
                  </span>
                ) : null}
              </div>
              {retentionPreview.error ? <ErrorNotice error={retentionPreview.error} /> : null}
              {retentionApply.error ? <ErrorNotice error={retentionApply.error} /> : null}
              {applyResult ? (
                <InlineNotice as="p" tone="status" className="mt-4 text-sm text-teal-200/80">
                  Removed {applyResult.removed} path(s), freed {formatBytes(applyResult.freed_bytes)}.
                </InlineNotice>
              ) : null}
              {preview ? (
                <div className="mt-4 space-y-3 text-sm">
                  {preview.candidates.length ? (
                    preview.candidates.map((candidate, index) => (
                      <div
                        key={candidate.path ?? `${candidate.kind}:${candidate.run_id ?? index}`}
                        className="flex flex-wrap items-center gap-3 rounded-lg border border-border p-3"
                      >
                        <Badge tone="warn">{candidate.kind}</Badge>
                        <span className="text-stone-400">{candidate.reason}</span>
                        <span className="ml-auto text-muted-foreground">{formatBytes(candidate.bytes)}</span>
                      </div>
                    ))
                  ) : (
                    <p className="text-muted-foreground">Nothing is outside the grace window.</p>
                  )}
                  {preview.protected.length ? (
                    <p className="pt-1 text-sm text-muted-foreground">
                      {preview.protected.length} protected run(s) stay in place.
                    </p>
                  ) : null}
                </div>
              ) : null}
            </Panel>
          </div>

          <div className="grid gap-6 xl:grid-cols-2 [&>*]:min-w-0">
            <Panel title={`Pins · ${pins.data?.pins.length ?? 0}`}>
              {pins.isPending ? <Loading /> : null}
              {pins.error ? <ErrorNotice error={pins.error} /> : null}
              {pins.data?.pins.length ? (
                <ul className="space-y-1">
                  {pins.data.pins.map((pin) => (
                    <li
                      key={pin.id}
                      className="flex flex-wrap items-center gap-3 rounded-lg border border-border p-3 text-sm"
                    >
                      <span className="font-mono text-stone-300">{pin.revision_id.slice(0, 12)}…</span>
                      <span className="text-muted-foreground">{pin.reason ?? "no reason"}</span>
                      <span className="text-muted-foreground">{pin.created_by}</span>
                      {canOperate ? (
                        <Button
                          size="sm"
                          variant="ghost"
                          className="ml-auto"
                          onClick={async () => {
                            const ok = await confirm({
                              title: "Unpin revision?",
                              description: `Unpin revision ${pin.revision_id.slice(0, 12)}…${pin.reason ? ` (${pin.reason})` : ""}? Retention cleanup will be able to reclaim its storage once unpinned.`,
                              confirmLabel: "Unpin",
                              tone: "danger",
                            });
                            if (ok) deletePin.mutate(pin.id);
                          }}
                        >
                          Unpin
                        </Button>
                      ) : null}
                    </li>
                  ))}
                </ul>
              ) : !pins.isPending ? (
                <Empty title="No pinned revisions" />
              ) : null}
              {deletePin.error ? <ErrorNotice error={deletePin.error} /> : null}
            </Panel>

            <Panel title={`Reservations · ${reservations.data?.reservations.length ?? 0}`}>
              {reservations.isPending ? <Loading /> : null}
              {reservations.error ? <ErrorNotice error={reservations.error} /> : null}
              {reservations.data?.reservations.length ? (
                <ul className="space-y-1">
                  {reservations.data.reservations.map((reservation) => (
                    <li
                      key={reservation.id}
                      className="flex flex-wrap items-center gap-3 rounded-lg border border-border p-3 text-sm"
                    >
                      <Badge tone={stateTone(reservation.state)}>{reservation.state}</Badge>
                      <span className="text-stone-400">{formatBytes(reservation.bytes)}</span>
                      <span className="font-mono text-xs text-muted-foreground">
                        {reservation.run_id?.slice(0, 8) ?? "project"}
                      </span>
                      <span className="text-muted-foreground">expires {formatDate(reservation.expires_at)}</span>
                      {canOperate && reservation.state === "HELD" ? (
                        <Button
                          size="sm"
                          variant="ghost"
                          className="ml-auto"
                          onClick={async () => {
                            const ok = await confirm({
                              title: "Release storage reservation?",
                              description: `Release the ${formatBytes(reservation.bytes)} reservation for ${reservation.run_id ? `run ${reservation.run_id.slice(0, 8)}` : "this project"}? Held storage quota will become available to other runs.`,
                              confirmLabel: "Release",
                              tone: "danger",
                            });
                            if (ok) releaseReservation.mutate(reservation.id);
                          }}
                        >
                          Release
                        </Button>
                      ) : null}
                    </li>
                  ))}
                </ul>
              ) : !reservations.isPending ? (
                <Empty title="No storage reservations" />
              ) : null}
              {releaseReservation.error ? <ErrorNotice error={releaseReservation.error} /> : null}
            </Panel>
          </div>

          <Panel
            title={
              <span className="flex items-center gap-2">
                <ArchiveRestore className="size-5 text-muted-foreground" aria-hidden="true" />
                Archives · {archives.data?.archives.length ?? 0}
              </span>
            }
          >
            {archives.isPending ? <Loading /> : null}
            {archives.error ? <ErrorNotice error={archives.error} /> : null}
            {archives.data?.archives.length ? (
              <div className="overflow-x-auto">
                <Table aria-label="Archives">
                  <TableHeader>
                    <TableRow>
                      <TableHead>Archive</TableHead>
                      <TableHead>SHA-256</TableHead>
                      <TableHead>Bytes</TableHead>
                      <TableHead>Created</TableHead>
                      <TableHead>Restore</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {archives.data.archives.map((archive) => (
                      <TableRow key={archive.id}>
                        <TableCell className="max-w-72 whitespace-normal break-all font-mono text-sm text-stone-300">
                          {archive.path ?? archive.id}
                        </TableCell>
                        <TableCell
                          className="max-w-40 truncate font-mono text-xs text-muted-foreground"
                          title={archive.sha256 ?? undefined}
                        >
                          {archive.sha256}
                        </TableCell>
                        <TableCell className="text-muted-foreground">{formatBytes(archive.bytes)}</TableCell>
                        <TableCell className="text-muted-foreground">{formatDate(archive.created_at)}</TableCell>
                        <TableCell>
                          {isAdmin ? (
                            <div className="flex flex-wrap items-center gap-1">
                              <Button
                                size="sm"
                                variant="subtle"
                                disabled={createRestore.isPending}
                                onClick={() => createRestore.mutate(archive.id)}
                              >
                                Rehearse restore
                              </Button>
                            </div>
                          ) : (
                            "—"
                          )}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            ) : !archives.isPending ? (
              <Empty title="No archives">Archiving is explicit; a run is never silently compacted.</Empty>
            ) : null}
            {isAdmin ? (
              <form
                className="mt-6 grid items-end gap-4 border-t border-border pt-5 sm:grid-cols-2 xl:grid-cols-[1fr_1fr_auto]"
                onSubmit={(event) => {
                  event.preventDefault();
                  createArchive.mutate();
                }}
              >
                <Field label="Archive path" hint="regular file inside a managed root">
                  <Input value={archivePath} onChange={(event) => setArchivePath(event.target.value)} required />
                </Field>
                <Field label="SHA-256" hint="optional">
                  <Input value={archiveSha} onChange={(event) => setArchiveSha(event.target.value)} />
                </Field>
                <Button type="submit" variant="subtle" disabled={!archivePath.trim() || createArchive.isPending}>
                  Register archive
                </Button>
              </form>
            ) : null}
            {createArchive.error ? <ErrorNotice error={createArchive.error} /> : null}
            {createRestore.error ? <ErrorNotice error={createRestore.error} /> : null}

            <div className="mt-4 border-t border-white/[0.06] pt-3">
              <p className="mb-3 text-sm font-medium text-stone-200">Restore jobs</p>
              {restores.data?.restores.length ? (
                <ul className="space-y-1">
                  {restores.data.restores.map((job) => (
                    <li
                      key={job.id}
                      className="flex flex-wrap items-center gap-3 rounded-lg border border-border p-3 text-sm"
                    >
                      <Badge tone={stateTone(job.state)}>{job.state}</Badge>
                      <span className="font-mono text-muted-foreground">{job.archive_id.slice(0, 8)}…</span>
                      <span className="break-all text-muted-foreground">
                        {String(job.result?.target ?? "Managed scratch storage")}
                      </span>
                      <span className="ml-auto text-muted-foreground">{formatDate(job.updated_at)}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-sm text-muted-foreground">No restore jobs.</p>
              )}
              {restores.error ? <ErrorNotice error={restores.error} /> : null}
            </div>
          </Panel>
        </Tabs.Content>

        <Tabs.Content value="bookmarks" className="min-w-0">
          <div className={`grid gap-6 items-start [&>*]:min-w-0 ${canOperate ? "lg:grid-cols-12" : ""}`}>
            <Panel
              title={`Saved bookmarks · ${bookmarks.data?.bookmarks.length ?? 0}`}
              className={canOperate ? "lg:col-span-7" : ""}
            >
              {bookmarks.isPending ? <Loading /> : null}
              {bookmarks.error ? <ErrorNotice error={bookmarks.error} /> : null}
              {bookmarks.data?.bookmarks.length ? (
                <ul className="divide-y divide-border/70">
                  {bookmarks.data.bookmarks.map((bookmark) => (
                    <li
                      key={bookmark.id}
                      className="flex flex-wrap items-center justify-between gap-4 py-3.5 first:pt-0 last:pb-0 text-sm"
                    >
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2.5">
                          <Badge tone="neutral">{bookmark.target_type}</Badge>
                          <Link
                            to={bookmarkHref(bookmark)}
                            className="break-all font-medium text-stone-100 hover:underline"
                          >
                            {bookmark.name}
                          </Link>
                        </div>
                        <p className="mt-1 text-xs text-muted-foreground">by {bookmark.created_by}</p>
                      </div>
                      {canOperate ? (
                        <Button
                          size="sm"
                          variant="ghost"
                          className="shrink-0"
                          onClick={async () => {
                            const ok = await confirm({
                              title: "Delete bookmark?",
                              description: `Remove bookmark "${bookmark.name}" (${bookmark.target_type})? The underlying target will not be deleted.`,
                              confirmLabel: "Delete",
                              tone: "danger",
                            });
                            if (ok) deleteBookmark.mutate(bookmark.id);
                          }}
                        >
                          Delete
                        </Button>
                      ) : null}
                    </li>
                  ))}
                </ul>
              ) : !bookmarks.isPending ? (
                <Empty title="No bookmarks" />
              ) : null}
              {deleteBookmark.error ? <ErrorNotice error={deleteBookmark.error} /> : null}
            </Panel>

            {canOperate ? (
              <Panel title="Add bookmark" className="lg:col-span-5">
                <form
                  className="space-y-4"
                  onSubmit={(event) => {
                    event.preventDefault();
                    createBookmark.mutate();
                  }}
                >
                  <Field label="Name">
                    <Input
                      value={bookmarkName}
                      onChange={(event) => setBookmarkName(event.target.value)}
                      placeholder="e.g. Scroll 1 mesh v3"
                      required
                    />
                  </Field>
                  <Field label="Target type">
                    <Select
                      value={bookmarkType}
                      onChange={(event) => {
                        setBookmarkType(event.target.value as BookmarkTargetType);
                        setBookmarkTarget("");
                        setBookmarkSearch("");
                      }}
                    >
                      {(["resource", "run", "artifact"] as const).map((kind) => (
                        <option key={kind} value={kind}>
                          {kind}
                        </option>
                      ))}
                    </Select>
                  </Field>

                  <div className="space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-medium text-stone-200">
                        {manualBookmarkId ? "Target id" : "Target item"}
                      </span>
                      <button
                        type="button"
                        className="text-xs text-muted-foreground underline-offset-4 hover:text-stone-200 hover:underline"
                        onClick={() => {
                          setManualBookmarkId((prev) => !prev);
                          setBookmarkTarget("");
                        }}
                      >
                        {manualBookmarkId ? "Pick from list" : "Enter ID manually"}
                      </button>
                    </div>
                    {manualBookmarkId ? (
                      <Input
                        aria-label="Target id"
                        value={bookmarkTarget}
                        onChange={(event) => setBookmarkTarget(event.target.value)}
                        placeholder={`Paste ${bookmarkType} ID`}
                        required
                      />
                    ) : (
                      <div className="space-y-2">
                        <Input
                          type="search"
                          aria-label={`Search ${bookmarkType}s`}
                          value={bookmarkSearch}
                          onChange={(event) => setBookmarkSearch(event.target.value)}
                          placeholder={`Search ${bookmarkType}s by name…`}
                        />
                        {activePickerQuery.isPending ? <Loading label={`Loading ${bookmarkType}s`} /> : null}
                        {activePickerQuery.error ? <ErrorNotice error={activePickerQuery.error} /> : null}
                        <Select
                          aria-label="Target item"
                          value={effectiveBookmarkTarget}
                          onChange={(event) => setBookmarkTarget(event.target.value)}
                          required
                        >
                          <option value="">
                            {filteredBookmarkOptions.length
                              ? `Select a ${bookmarkType}…`
                              : bookmarkOptions.length
                                ? `No matching ${bookmarkType}s`
                                : `No ${bookmarkType}s available`}
                          </option>
                          {filteredBookmarkOptions.map((option) => (
                            <option key={option.id} value={option.id}>
                              {option.label}
                            </option>
                          ))}
                        </Select>
                      </div>
                    )}
                  </div>

                  <Button
                    type="submit"
                    variant="primary"
                    className="w-full"
                    disabled={!bookmarkName.trim() || !effectiveBookmarkTarget.trim() || createBookmark.isPending}
                  >
                    Add bookmark
                  </Button>
                  {createBookmark.error ? <ErrorNotice error={createBookmark.error} /> : null}
                </form>
              </Panel>
            ) : null}
          </div>
        </Tabs.Content>

        {isAdmin ? (
          <Tabs.Content value="registry" className="min-w-0">
            <Panel title="Model & tool registry">
              {modelTools.isPending ? <Loading /> : null}
              {modelTools.error ? <ErrorNotice error={modelTools.error} /> : null}
              {modelTools.data?.model_tools.length ? (
                <ul className="space-y-1">
                  {modelTools.data.model_tools.map((tool) => (
                    <li key={tool.id} className="rounded-lg border border-border p-4 text-sm">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-stone-200">{tool.name}</span>
                        <Badge tone="neutral">{tool.kind}</Badge>
                        <Badge tone={tool.trust === "PINNED" ? "good" : "warn"}>{tool.trust}</Badge>
                        <span className="ml-auto font-mono text-xs text-muted-foreground">{tool.version}</span>
                      </div>
                      {tool.path ? (
                        <p className="mt-2 break-all font-mono text-xs text-muted-foreground">{tool.path}</p>
                      ) : null}
                    </li>
                  ))}
                </ul>
              ) : !modelTools.isPending ? (
                <Empty title="No model or tool pins" />
              ) : null}
              <form
                className="mt-6 space-y-5 border-t border-border pt-5"
                onSubmit={(event) => {
                  event.preventDefault();
                  createTool.mutate();
                }}
              >
                <div className="grid gap-2 sm:grid-cols-3">
                  <Field label="Name">
                    <Input value={toolName} onChange={(event) => setToolName(event.target.value)} required />
                  </Field>
                  <Field label="Kind">
                    <Select value={toolKind} onChange={(event) => setToolKind(event.target.value)}>
                      {["model", "tool", "compiler", "runtime"].map((kind) => (
                        <option key={kind} value={kind}>
                          {kind}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  <Field label="Version">
                    <Input value={toolVersion} onChange={(event) => setToolVersion(event.target.value)} required />
                  </Field>
                </div>
                <Field label="Path" hint="optional; hashed if supplied">
                  <Input value={toolPath} onChange={(event) => setToolPath(event.target.value)} />
                </Field>
                <Field label="SHA-256" hint="optional">
                  <Input value={toolSha} onChange={(event) => setToolSha(event.target.value)} />
                </Field>
                <Button
                  type="submit"
                  variant="subtle"
                  disabled={!toolName.trim() || !toolVersion.trim() || createTool.isPending}
                >
                  Register pin
                </Button>
              </form>
              {createTool.error ? <ErrorNotice error={createTool.error} /> : null}
            </Panel>
          </Tabs.Content>
        ) : null}

        {isAdmin ? (
          <Tabs.Content value="audit" className="min-w-0">
            <Panel
              title={
                <span className="flex items-center gap-2">
                  <ShieldCheck className="size-5 text-muted-foreground" aria-hidden="true" />
                  Audit · {audit.data?.events.length ?? 0}
                </span>
              }
              actions={
                <Button size="sm" variant="ghost" onClick={() => void audit.refetch()}>
                  <RefreshCw aria-hidden="true" />
                  Refresh
                </Button>
              }
            >
              {audit.isPending ? <Loading /> : null}
              {audit.error ? <ErrorNotice error={audit.error} /> : null}
              {audit.data ? (
                <Table aria-label="Audit events" stickyHeader containerClassName="max-h-96 overflow-auto">
                  <TableHeader className="sticky top-0 z-10 bg-card">
                    <TableRow>
                      <TableHead>#</TableHead>
                      <TableHead>Action</TableHead>
                      <TableHead>Object</TableHead>
                      <TableHead>Actor</TableHead>
                      <TableHead>Detail</TableHead>
                      <TableHead>When</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {audit.data.events.length === 0 ? (
                      <TableRow>
                        <TableCell colSpan={6}>
                          <Empty title="No audit events" />
                        </TableCell>
                      </TableRow>
                    ) : null}
                    {audit.data.events.map((event) => (
                      <TableRow key={event.id} className="align-top">
                        <TableCell className="font-mono text-xs text-muted-foreground">{event.id}</TableCell>
                        <TableCell className="text-stone-200">{event.action}</TableCell>
                        <TableCell className="font-mono text-xs text-muted-foreground">
                          {event.object_type}
                          {event.object_id ? ` · ${event.object_id.slice(0, 8)}` : ""}
                        </TableCell>
                        <TableCell className="text-muted-foreground">{event.actor}</TableCell>
                        <TableCell className="max-w-72">
                          <Disclosure summary="detail" variant="subtle" triggerClassName="text-sm text-stone-300">
                            <pre className="overflow-auto font-mono text-xs text-muted-foreground">
                              {pretty(event.detail)}
                            </pre>
                          </Disclosure>
                        </TableCell>
                        <TableCell className="text-muted-foreground">{formatDate(event.created_at)}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              ) : null}
            </Panel>
          </Tabs.Content>
        ) : null}
      </Tabs.Root>
    </div>
  );
}
