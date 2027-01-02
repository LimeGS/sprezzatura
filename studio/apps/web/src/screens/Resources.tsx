import { useEffect, useRef, useState, type InputHTMLAttributes } from "react";
import { Tabs } from "radix-ui";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, isAbortError } from "../api/client";
import { resumeUpload, type UploadProgress } from "../api/uploads";
import { UploadStatusCard, type DuplicateConfirmState } from "../components/UploadStatusCard";
import { listResources } from "../api/resources";
import { ASSET_KIND_LABELS, IMPORT_MODE_LABELS, assetKindLabel } from "../copy";
import { isNativeEngine, Link, replaceRoute, useSearchParam } from "../router";
import { PUBLIC_SCANS, publicScanKey } from "../publicScans";
import {
  componentKind,
  didActiveImportFinish,
  hasActiveImports,
  importsRefetchInterval,
  isTerminalImportState,
  resourcesRefetchInterval,
} from "./screenHelpers";
import {
  ALL_ASSETS_TAB,
  ASSET_TABS,
  countResourcesByTab,
  isMetadataDirty,
  matchesResourceQuery,
  normalizeTagsInput,
  resourceHandoffActions,
} from "./resourceHelpers";
import type { ImportJob, Resource, ResourceDetail } from "../api/types";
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
  SplitLayout,
  Stat,
  StudioViewToggle,
  formatBytes,
  formatDate,
  pretty,
  stateTone,
  useConfirm,
  useFieldControl,
  useProject,
  useStudioView,
} from "../ui";
import { Table, TableHeader, TableHead, TableBody, TableRow, TableCell } from "../components/ui/table";
import {
  Box,
  Check,
  Layers,
  Waves,
  Network,
  Image,
  File,
  Database,
  Upload,
  Clock,
  RefreshCw,
  Search,
  Loader2,
  X,
} from "lucide-react";

function FieldFileInput(props: InputHTMLAttributes<HTMLInputElement>) {
  const fieldProps = useFieldControl(props);
  return <input type="file" {...props} {...fieldProps} />;
}

function fileCacheKey(file: File): string {
  return `${file.name}:${file.size}:${file.lastModified}`;
}

const COMPONENT_ICONS = {
  fibres_afv: Network,
  lasagna: Layers,
  field_array: Waves,
  mesh: Box,
  tifxyz_tiff: File,
  render: Image,
  ct: Database,
  other: Box,
};

const KINDS = [
  "",
  "ct",
  "image_volume",
  "fibres_afv",
  "afv_descriptor",
  "field_array",
  "field_blocks_checkpoint",
  "run_bundle",
  "tifxyz_tiff",
  "mesh",
  "receipt",
  "directory_bundle",
];
const KIND_LABELS = ASSET_KIND_LABELS;

export function ResourcesScreen() {
  const { project, role } = useProject();
  const confirm = useConfirm();
  const simple = useStudioView() === "simple";
  const native = isNativeEngine();
  const client = useQueryClient();
  const canOperate = role === "operator" || role === "admin";
  const capabilities = useQuery({
    queryKey: ["capabilities"],
    queryFn: () => api<{ engine?: { queue: string } }>("capabilities_v1_capabilities_get"),
  });

  const resourceParam = useSearchParam("resource");
  const [selected, setSelected] = useState<string | null>(() => resourceParam);
  const [detailError, setDetailError] = useState<unknown>(null);
  const [verifyResult, setVerifyResult] = useState<Record<string, unknown> | null>(null);
  const [savedResourceId, setSavedResourceId] = useState<string | null>(null);
  const detailRef = useRef<HTMLDivElement>(null);
  const rowButtonRefs = useRef<Map<string, HTMLButtonElement | null>>(new Map());
  const [name, setName] = useState("");
  const [kind, setKind] = useState("");
  const [tags, setTags] = useState("");
  const [mode, setMode] = useState<"upload" | "register" | "copy" | "remote" | "lasagna_stream" | "prepared_assets">(
    "upload",
  );
  const [preparedFibres, setPreparedFibres] = useState("");
  const [preparedLasagna, setPreparedLasagna] = useState("");
  const [preparedRoi, setPreparedRoi] = useState("");
  const [preparedSpacing, setPreparedSpacing] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [sourcePath, setSourcePath] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [metadataOnly, setMetadataOnly] = useState(false);
  const [streamCt, setStreamCt] = useState("");
  const [confirmBinding, setConfirmBinding] = useState(false);
  const [bindLocalCt, setBindLocalCt] = useState(false);
  const [folderPath, setFolderPath] = useState<string | null>(null);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(null);
  const [uploadError, setUploadError] = useState<unknown>(null);
  const [duplicateConfirm, setDuplicateConfirm] = useState<DuplicateConfirmState | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const shaCacheRef = useRef<Map<string, string>>(new Map());
  const [message, setMessage] = useState<string | null>(null);
  const [kindFilter, setKindFilter] = useState("");
  const [search, setSearch] = useState("");
  const [cursor, setCursor] = useState<string | null>(null);
  const [importOpenOverride, setImportOpenOverride] = useState<boolean | null>(null);
  const importSectionRef = useRef<HTMLDivElement>(null);
  const importNameInputRef = useRef<HTMLInputElement>(null);
  const focusImportForm = () => {
    setImportOpenOverride(true);
    requestAnimationFrame(() => {
      importSectionRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      importNameInputRef.current?.focus();
    });
  };
  const needsCtBinding =
    mode === "lasagna_stream" || mode === "prepared_assets" || (mode === "register" && bindLocalCt);
  const folderToAuthorize = folderPath ?? sourcePath.trim().slice(0, sourcePath.trim().lastIndexOf("/"));

  const importRoots = useQuery({
    queryKey: ["import-roots", project.id],
    enabled: canOperate && mode === "register",
    queryFn: () =>
      api<{ authorization_root: string | null; roots: Array<{ id: string; path: string; read_only: boolean }> }>(
        "import_roots_v1_projects__project_id__import_roots_get",
        { path: { project_id: project.id } },
      ),
  });
  const authorizeFolder = useMutation({
    mutationFn: () =>
      api("authorize_import_root_v1_projects__project_id__import_roots_post", {
        path: { project_id: project.id },
        body: { path: folderToAuthorize.trim() },
      }),
    onSuccess: () => {
      setMessage("Folder authorized for read-only imports.");
      void client.invalidateQueries({ queryKey: ["import-roots", project.id] });
    },
  });

  const imports = useQuery({
    queryKey: ["imports", project.id],
    queryFn: () =>
      api<{ imports: ImportJob[] }>("list_imports_v1_projects__project_id__imports_get", {
        path: { project_id: project.id },
      }),
    refetchInterval: (query) => importsRefetchInterval(query.state.data?.imports),
  });
  const activeImports = hasActiveImports(imports.data?.imports);
  const prevActiveImportsRef = useRef<{ projectId: string; ids: Set<string> }>({
    projectId: project.id,
    ids: new Set(),
  });
  useEffect(() => {
    if (!imports.data) return;
    if (prevActiveImportsRef.current.projectId !== project.id) {
      const { nextActiveIds } = didActiveImportFinish(new Set(), imports.data.imports);
      prevActiveImportsRef.current = { projectId: project.id, ids: nextActiveIds };
      return;
    }
    const { finished, nextActiveIds } = didActiveImportFinish(prevActiveImportsRef.current.ids, imports.data.imports);
    prevActiveImportsRef.current = { projectId: project.id, ids: nextActiveIds };
    if (finished) {
      void client.invalidateQueries({ queryKey: ["resources", project.id] });
    }
  }, [client, imports.data, project.id]);
  const resources = useQuery({
    queryKey: ["resources", project.id, cursor, search.trim()],
    queryFn: () =>
      api<{ resources: Resource[]; next_cursor: string | null }>(
        "list_resources_v1_projects__project_id__resources_get",
        { path: { project_id: project.id }, query: { limit: 200, cursor, q: search.trim() } },
      ),
    refetchInterval: resourcesRefetchInterval(activeImports),
  });
  const bindings = useQuery({
    queryKey: ["resources", project.id, "bindings"],
    queryFn: () => listResources(project.id),
    enabled: needsCtBinding,
  });
  const detail = useQuery({
    queryKey: ["resource", project.id, selected],
    queryFn: () =>
      api<ResourceDetail>("get_resource_v1_projects__project_id__resources__resource_id__get", {
        path: { project_id: project.id, resource_id: selected ?? "" },
      }),
    enabled: Boolean(selected),
  });
  const registered = resources.data?.resources ?? [];
  const targetedResource = resourceParam
    ? (registered.find((item) => item.id === resourceParam) ??
      (detail.data?.id === resourceParam ? detail.data : undefined))
    : undefined;
  useEffect(() => {
    if (!resourceParam) return;
    setSelected(resourceParam);
    setVerifyResult(null);
    setDetailError(null);
    setSavedResourceId(null);
  }, [resourceParam]);
  useEffect(() => {
    if (!targetedResource) return;
    if (kindFilter && kindFilter !== ALL_ASSETS_TAB && kindFilter !== componentKind(targetedResource)) {
      setKindFilter(componentKind(targetedResource));
    }
  }, [targetedResource?.id, targetedResource?.kind, targetedResource?.component_kind, kindFilter]);
  const query = search.trim().toLowerCase();
  const activeKind = kindFilter || ALL_ASSETS_TAB;
  const matchedResources = registered.filter((resource) => matchesResourceQuery(resource, query));
  const tabCounts = countResourcesByTab(matchedResources);
  const visible =
    activeKind === ALL_ASSETS_TAB
      ? matchedResources
      : matchedResources.filter((resource) => componentKind(resource) === activeKind);

  const invalidate = () => {
    void client.invalidateQueries({ queryKey: ["resources", project.id] });
    void client.invalidateQueries({ queryKey: ["imports", project.id] });
    void client.invalidateQueries({ queryKey: ["resource", project.id] });
  };

  const createImport = useMutation({
    mutationFn: async (options?: { allowDuplicate?: boolean }): Promise<ImportJob | null> => {
      const tagList = tags
        .split(",")
        .map((tag) => tag.trim())
        .filter(Boolean);
      if (mode === "prepared_assets") {
        const roi = preparedRoi.split(",").map((value) => Number(value.trim()));
        if (
          roi.length !== 6 ||
          roi.some((value) => !Number.isSafeInteger(value) || value < 0) ||
          !Number.isFinite(Number(preparedSpacing)) ||
          Number(preparedSpacing) <= 0 ||
          !preparedFibres ||
          !preparedLasagna
        ) {
          throw new Error("Select both assets, a six-value ROI and a positive field spacing.");
        }
        const scan = PUBLIC_SCANS.find((item) => publicScanKey(item) === streamCt);
        return api<ImportJob>("create_import_v1_projects__project_id__imports_post", {
          path: { project_id: project.id },
          body: {
            name: name.trim() || "Prepared AFV + Lasagna",
            mode,
            tags: tagList,
            preparation_parameters: {
              roi,
              field_spacing_um: Number(preparedSpacing),
              ct_mode: "stream",
              ...(scan ? { scroll: scan.scroll, scan: scan.scan, voxel_um: scan.voxel_um, level: 0 } : {}),
            },
            preparation_inputs: {
              fibres: preparedFibres,
              lasagna_input: preparedLasagna,
              ...(streamCt.startsWith("r:") ? { source: streamCt.slice(2) } : {}),
            },
          },
        });
      }
      let upload: { id: string; key: string } | undefined;
      let signal: AbortSignal | undefined;
      if (mode === "upload") {
        if (!file) throw new Error("choose a file to upload");
        const controller = new AbortController();
        abortControllerRef.current = controller;
        signal = controller.signal;
        setUploadError(null);
        setDuplicateConfirm(null);
        const cacheKey = fileCacheKey(file);
        const cachedSha = shaCacheRef.current.get(cacheKey);
        const result = await resumeUpload(project.id, file, {
          signal,
          expectedSha256: cachedSha,
          onDigestComputed: (sha) => shaCacheRef.current.set(cacheKey, sha),
          onProgress: setUploadProgress,
          allowDuplicate: options?.allowDuplicate ?? false,
        });
        if (result.status === "duplicate_consumed") {
          setDuplicateConfirm({ filename: file.name, previousUploadId: result.previousUploadId });
          setUploadProgress(null);
          return null;
        }
        upload = result;
        setUploadProgress({
          phase: "registering",
          loadedBytes: file.size,
          totalBytes: file.size,
          percent: 100,
          sha256Verified: true,
        });
      }
      const job = await api<ImportJob>("create_import_v1_projects__project_id__imports_post", {
        path: { project_id: project.id },
        signal,
        body: {
          name:
            name.trim() ||
            (mode === "upload"
              ? file?.name
              : mode === "register" || mode === "copy"
                ? sourcePath.trim().replace(/\/+$/, "").split("/").pop()
                : sourceUrl.split("/").pop()) ||
            "resource",
          kind_hint: kind || null,
          tags: tagList,
          mode,
          source_path: mode === "register" || mode === "copy" ? sourcePath.trim() || null : null,
          source_url: mode === "remote" || mode === "lasagna_stream" ? sourceUrl.trim() || null : null,
          acknowledge_metadata_only: mode === "remote" && metadataOnly,
          stream_ct_revision_id: needsCtBinding && streamCt.startsWith("r:") ? streamCt.slice(2) : null,
          stream_scroll: needsCtBinding && streamCt.startsWith("p:") ? streamCt.split(":")[1] : null,
          stream_scan: needsCtBinding && streamCt.startsWith("p:") ? streamCt.split(":")[2] : null,
          confirm_ct_binding: needsCtBinding && confirmBinding,
          upload_id: upload?.id ?? null,
        },
      });
      if (upload) sessionStorage.removeItem(upload.key);
      return job;
    },
    onSuccess: (job) => {
      abortControllerRef.current = null;
      if (!job) return;
      const targetProjectId = job.project_id ?? project.id;
      if (!isTerminalImportState(job.state) && targetProjectId === project.id) {
        if (prevActiveImportsRef.current.projectId === project.id) {
          prevActiveImportsRef.current.ids.add(job.id);
        } else {
          prevActiveImportsRef.current = { projectId: project.id, ids: new Set([job.id]) };
        }
      }
      setMessage(`Import ${job.id.slice(0, 8)} accepted (${job.state}).`);
      setName("");
      setFile(null);
      setSourcePath("");
      setSourceUrl("");
      setConfirmBinding(false);
      setUploadProgress(null);
      setUploadError(null);
      setDuplicateConfirm(null);
      invalidate();
    },
    onError: (error) => {
      abortControllerRef.current = null;
      if (isAbortError(error)) {
        setUploadProgress(null);
        setUploadError(null);
        setDuplicateConfirm(null);
        createImport.reset();
        return;
      }
      setUploadError(error);
    },
  });

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  const clearUploadState = () => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setUploadProgress(null);
    setUploadError(null);
    setDuplicateConfirm(null);
    createImport.reset();
  };

  const handleRetryUpload = () => {
    setMessage(null);
    setUploadError(null);
    setDuplicateConfirm(null);
    createImport.mutate({ allowDuplicate: false });
  };

  const verify = useMutation({
    mutationFn: (revisionId: string) =>
      api<Record<string, unknown>>("verify_revision_v1_projects__project_id__revisions__revision_id__verify_post", {
        path: { project_id: project.id, revision_id: revisionId },
      }),
    onSuccess: (result) => {
      setVerifyResult(result);
      invalidate();
    },
  });

  const archive = useMutation({
    mutationFn: (resourceId: string) =>
      api("archive_resource_v1_projects__project_id__resources__resource_id__delete", {
        path: { project_id: project.id, resource_id: resourceId },
      }),
    onSuccess: () => {
      setSelected(null);
      setSavedResourceId(null);
      if (resourceParam) replaceRoute("/resources");
      invalidate();
    },
  });

  const rename = useMutation({
    mutationFn: (payload: { id: string; name: string; tags: string[] }) =>
      api("patch_resource_v1_projects__project_id__resources__resource_id__patch", {
        path: { project_id: project.id, resource_id: payload.id },
        body: { name: payload.name, tags: payload.tags },
      }),
    onMutate: () => {
      setSavedResourceId(null);
    },
    onSuccess: (_data, payload) => {
      setSavedResourceId(payload.id);
      invalidate();
    },
  });

  const ingestBody = canOperate ? (
    <form
      className="space-y-3"
      onSubmit={(event) => {
        event.preventDefault();
        setMessage(null);
        setUploadError(null);
        setDuplicateConfirm(null);
        createImport.mutate({ allowDuplicate: false });
      }}
    >
      <div className="grid gap-3 sm:grid-cols-2">
        <Field label="Source">
          <Select
            value={mode}
            onChange={(event) => {
              clearUploadState();
              setMode(event.target.value as typeof mode);
              setConfirmBinding(false);
              setBindLocalCt(false);
              setStreamCt("");
            }}
          >
            <option value="upload">{IMPORT_MODE_LABELS.upload}</option>
            <option value="register">{IMPORT_MODE_LABELS.register}</option>
            <option value="copy">{IMPORT_MODE_LABELS.copy}</option>
            <option value="remote">{IMPORT_MODE_LABELS.remote}</option>
            <option value="lasagna_stream">{IMPORT_MODE_LABELS.lasagna_stream}</option>
            {capabilities.data && capabilities.data.engine?.queue !== "native" ? (
              <option value="prepared_assets">{IMPORT_MODE_LABELS.prepared_assets}</option>
            ) : null}
          </Select>
        </Field>
        <Field label="Name" hint="defaults to filename">
          <Input
            ref={importNameInputRef}
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder="Volume 04"
          />
        </Field>
      </div>

      {mode === "prepared_assets" ? (
        <div className="space-y-3">
          <p className="text-sm text-muted-foreground">
            Optional advance preparation. You can also select AFV + Lasagna directly in Start; preparation runs
            automatically. This reusable result binds the pair, ROI and field spacing.
          </p>
          <Field label="AFV asset">
            <Select
              aria-label="AFV asset"
              value={preparedFibres}
              onChange={(event) => setPreparedFibres(event.target.value)}
            >
              <option value="">Select AFV</option>
              {(bindings.data?.resources ?? registered)
                .filter((item) => item.kind === "fibres_afv" && item.status === "AVAILABLE")
                .map((item) => (
                  <option key={item.id} value={item.latest_revision_id ?? ""}>
                    {item.name}
                  </option>
                ))}
            </Select>
          </Field>
          <Field label="Lasagna asset">
            <Select
              aria-label="Lasagna asset"
              value={preparedLasagna}
              onChange={(event) => setPreparedLasagna(event.target.value)}
            >
              <option value="">Select Lasagna</option>
              {(bindings.data?.resources ?? registered)
                .filter((item) => componentKind(item) === "lasagna" && item.status === "AVAILABLE")
                .map((item) => (
                  <option key={item.id} value={item.latest_revision_id ?? ""}>
                    {item.name}
                  </option>
                ))}
            </Select>
          </Field>
          <Field label="Preparation ROI" hint="Z start, Z end, Y start, Y end, X start, X end">
            <Input
              aria-label="Preparation ROI"
              value={preparedRoi}
              onChange={(event) => setPreparedRoi(event.target.value)}
            />
          </Field>
          <Field label="Prepared field spacing (µm)">
            <Input
              aria-label="Prepared field spacing (µm)"
              value={preparedSpacing}
              onChange={(event) => setPreparedSpacing(event.target.value)}
            />
          </Field>
        </div>
      ) : null}
      {mode === "upload" ? (
        <Field label="File" hint="Large files upload in resumable parts and are verified automatically.">
          <FieldFileInput
            disabled={createImport.isPending}
            onChange={(event) => {
              clearUploadState();
              setFile(event.target.files?.[0] ?? null);
            }}
            className="block w-full cursor-pointer rounded-md border border-input bg-ink-900 px-3 py-2 text-xs text-stone-400 focus-visible:border-ring file:mr-3 file:rounded file:border-0 file:bg-white/10 file:px-2 file:py-1 file:text-xs file:text-stone-200 disabled:cursor-not-allowed disabled:opacity-60"
          />
        </Field>
      ) : null}
      {mode === "register" || mode === "copy" ? (
        <Field
          label={mode === "register" ? "Server path" : "Source path"}
          hint="absolute file or directory path on the Studio server, inside an authorized import root"
        >
          <Input
            aria-label={mode === "register" ? "Server path" : "Source path"}
            value={sourcePath}
            onChange={(event) => {
              setSourcePath(event.target.value);
              setConfirmBinding(false);
              setFolderPath(null);
            }}
            placeholder="/data/incoming/field.npy"
          />
        </Field>
      ) : null}
      {mode === "register" && importRoots.data?.authorization_root !== null ? (
        <div className="space-y-3 rounded-md border border-border p-3">
          <p className="text-sm font-medium">Read-only folder access</p>
          <p className="text-xs text-muted-foreground">
            Authorize a dataset folder inside {importRoots.data?.authorization_root ?? "the configured dataset root"}.
            This does not change Linux permissions or give access to the entire disk.
          </p>
          <Field label="Folder to authorize">
            <Input
              aria-label="Folder to authorize"
              value={folderToAuthorize}
              onChange={(event) => setFolderPath(event.target.value)}
              placeholder={`${importRoots.data?.authorization_root ?? "/data"}/my-dataset`}
            />
          </Field>
          <Button
            type="button"
            disabled={!folderToAuthorize.trim().startsWith("/") || authorizeFolder.isPending}
            onClick={() => authorizeFolder.mutate()}
          >
            {authorizeFolder.isPending ? "Authorizing…" : "Authorize folder"}
          </Button>
          {authorizeFolder.error ? <ErrorNotice error={authorizeFolder.error} /> : null}
          {importRoots.error ? (
            <p className="text-xs text-muted-foreground">
              Could not load authorized folders. You can retry authorizing the required folder.
            </p>
          ) : null}
          {importRoots.data?.roots.map((root) => (
            <p key={root.id} className="break-all text-xs text-muted-foreground">
              Read-only: {root.path}
            </p>
          ))}
        </div>
      ) : null}
      {mode === "register" ? (
        <p className="text-xs leading-5 text-muted-foreground">
          Files stay at their original server location: nothing is copied or moved. Import a Lasagna manifest, AFV
          fibres, a winding-field array or a run directory. Keep the source and its dependencies available and
          unchanged; changed or missing files block use. Archiving the asset does not delete the originals.
        </p>
      ) : null}
      {mode === "register" ? (
        <label className="flex items-start gap-2 text-sm">
          <input
            type="checkbox"
            checked={bindLocalCt}
            onChange={(event) => {
              setBindLocalCt(event.target.checked);
              setConfirmBinding(false);
            }}
          />
          Bind local Lasagna to a CT
        </label>
      ) : null}
      {mode === "remote" || mode === "lasagna_stream" ? (
        <fieldset className="space-y-3">
          <legend className="text-sm font-medium text-stone-200">
            {mode === "lasagna_stream" ? "Lasagna stream source" : "Remote source"}
          </legend>
          <Field
            label="Source URL"
            hint={
              mode === "lasagna_stream"
                ? "public Lasagna Fields .lasagna.json manifest"
                : "remote imports are disabled unless an admin allowlists the host"
            }
          >
            <Input
              value={sourceUrl}
              onChange={(event) => {
                setSourceUrl(event.target.value);
                setMetadataOnly(false);
                setConfirmBinding(false);
              }}
              placeholder="https://example.org/volume.zarr"
            />
          </Field>
          {mode === "remote" ? (
            <label className="flex items-start gap-2 text-sm">
              <input
                type="checkbox"
                checked={metadataOnly}
                onChange={(event) => setMetadataOnly(event.target.checked)}
              />
              Register metadata only. Studio will not download or verify the remote bytes.
            </label>
          ) : null}
        </fieldset>
      ) : null}
      {needsCtBinding ? (
        <>
          <Field label="Source CT" hint="exact acquisition and native grid">
            <Select
              value={streamCt}
              onChange={(event) => {
                setStreamCt(event.target.value);
                setConfirmBinding(false);
              }}
            >
              <option value="">select the CT used by this Lasagna…</option>
              {(bindings.data?.resources ?? registered)
                .filter((resource) => resource.kind === "ct" && resource.status === "AVAILABLE")
                .map((resource) => (
                  <option key={resource.id} value={`r:${resource.latest_revision_id}`}>
                    {resource.name}
                  </option>
                ))}
              {PUBLIC_SCANS.map((scan) => (
                <option key={publicScanKey(scan)} value={publicScanKey(scan)}>
                  {scan.scroll} · {scan.volume}
                </option>
              ))}
            </Select>
          </Field>
          <label className="flex items-start gap-2 text-xs text-stone-400">
            <input
              type="checkbox"
              checked={confirmBinding}
              onChange={(event) => setConfirmBinding(event.target.checked)}
            />
            I confirm this Lasagna volume aligns with the selected CT scan&apos;s native grid.
          </label>
          <p className="text-xs text-muted-foreground">
            {mode === "lasagna_stream"
              ? "Only volume metadata is imported now. Scan data streams on demand using a shared local cache without downloading the full archive."
              : "Studio keeps the original files in place, saves a separate CT-linked manifest, and checks that all linked files remain available. Wait until your download finishes before importing."}
          </p>
        </>
      ) : null}

      <div className="grid gap-3 sm:grid-cols-2">
        <Field label="Asset type (optional)">
          <Select value={kind} onChange={(event) => setKind(event.target.value)}>
            {KINDS.map((item) => (
              <option key={item} value={item}>
                {assetKindLabel(item)}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Tags (optional)" hint="comma separated">
          <Input value={tags} onChange={(event) => setTags(event.target.value)} placeholder="calibration, ct" />
        </Field>
      </div>

      {mode === "upload" ? (
        <UploadStatusCard
          progress={uploadProgress}
          active={createImport.isPending}
          error={uploadError}
          duplicateConfirm={duplicateConfirm}
          onCancel={clearUploadState}
          onRetry={handleRetryUpload}
          onConfirmDuplicate={() => {
            setMessage(null);
            setDuplicateConfirm(null);
            createImport.mutate({ allowDuplicate: true });
          }}
          onCancelDuplicate={clearUploadState}
        />
      ) : null}

      <div className="flex flex-wrap items-center gap-3">
        <Button
          type="submit"
          variant="primary"
          disabled={
            createImport.isPending ||
            Boolean(duplicateConfirm) ||
            (mode === "remote" && (!metadataOnly || !sourceUrl.trim())) ||
            (mode === "register" && !sourcePath.trim().startsWith("/")) ||
            (mode === "lasagna_stream" && !sourceUrl.trim()) ||
            (needsCtBinding && (!streamCt || !confirmBinding))
          }
        >
          {createImport.isPending && mode === "upload" ? (
            <>
              <Loader2 className="size-4 animate-spin" aria-hidden="true" />
              Uploading…
            </>
          ) : createImport.isPending ? (
            "Working…"
          ) : mode === "upload" ? (
            "Upload and import"
          ) : (
            "Register import"
          )}
        </Button>
        <InlineNotice as="span" tone="status" className="sr-only">
          {uploadProgress?.detail ?? ""}
        </InlineNotice>
        <InlineNotice as="span" tone="status" className={message ? "text-xs text-teal-200/80" : "sr-only"}>
          {message ?? ""}
        </InlineNotice>
      </div>
      {uploadError ? <ErrorNotice error={uploadError} onRetry={() => createImport.mutate()} /> : null}
    </form>
  ) : (
    <Empty title="Read-only role">Only operators and admins can import assets.</Empty>
  );
  const ingest = <Panel title="Import assets">{ingestBody}</Panel>;

  const selectedRow = selected ? registered.find((item) => item.id === selected) : undefined;
  const detailTarget = detail.data ?? selectedRow;
  const handoffActions = detailTarget
    ? resourceHandoffActions(detailTarget, { nativeEngine: isNativeEngine() })
    : [];
  const detailDrawer = selected ? (
    <div
      ref={detailRef}
      id="resource-detail"
      role="region"
      aria-label="Asset detail"
      tabIndex={-1}
      onKeyDown={(event) => {
        if (event.key !== "Escape") return;
        const closedId = selected;
        setSelected(null);
        setSavedResourceId(null);
        if (resourceParam) replaceRoute("/resources");
        requestAnimationFrame(() => {
          rowButtonRefs.current.get(closedId)?.focus?.();
        });
      }}
      className="min-w-0 rounded-lg border border-border bg-black/20 p-4 outline-none focus-visible:ring-2 focus-visible:ring-amber-300/60"
    >
      <div className="space-y-3 border-b border-border pb-4">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <p className="text-[11px] font-medium tracking-wider text-muted-foreground uppercase">Asset detail</p>
            <h3 className="mt-0.5 truncate text-sm font-semibold text-stone-100">
              {detailTarget?.name ?? "Asset detail"}
            </h3>
          </div>
          <Button
            size="sm"
            variant="subtle"
            onClick={() => {
              setSelected(null);
              setSavedResourceId(null);
              if (resourceParam) replaceRoute("/resources");
            }}
          >
            Close
          </Button>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {handoffActions.map((action) => (
            <Button key={action.label} asChild size="sm" variant={action.primary ? "primary" : "subtle"}>
              <Link to={action.to}>{action.label}</Link>
            </Button>
          ))}
          {canOperate && detail.data?.latest_revision ? (
            <Button
              size="sm"
              variant="subtle"
              onClick={() => verify.mutate(detail.data!.latest_revision!.id)}
              disabled={verify.isPending}
            >
              Verify revision
            </Button>
          ) : null}
          {canOperate && detail.data && detail.data.kind !== "run_bundle" ? (
            <Button
              size="sm"
              variant="danger"
              disabled={archive.isPending}
              onClick={async () => {
                const ok = await confirm({
                  title: "Archive resource?",
                  description: `Archive "${detail.data?.name ?? "this resource"}"? The payload remains on disk, but the resource will no longer be available for new runs.`,
                  confirmLabel: "Archive",
                  tone: "danger",
                });
                if (ok) {
                  archive.mutate(selected);
                }
              }}
            >
              Archive
            </Button>
          ) : null}
        </div>
      </div>
      <div className="mt-4 space-y-3">
        {detail.isPending ? <Loading /> : null}
        {detail.error ? <ErrorNotice error={detail.error} onRetry={() => void detail.refetch()} /> : null}
        {detailError ? <ErrorNotice error={detailError} /> : null}
        {verify.error ? <ErrorNotice error={verify.error} /> : null}
        {archive.error ? <ErrorNotice error={archive.error} /> : null}
        {rename.error ? <ErrorNotice error={rename.error} /> : null}
        {detail.data ? (
          <ResourceBody
            key={detail.data.id}
            detail={detail.data}
            role={role}
            onRename={(payload) => rename.mutate(payload)}
            renaming={rename.isPending}
            saved={savedResourceId === detail.data.id}
            onDirtyChange={() => {
              if (savedResourceId === detail.data?.id) setSavedResourceId(null);
            }}
          />
        ) : null}
        {verifyResult ? (
          <pre className="mt-3 max-h-64 overflow-auto rounded bg-black/30 p-3 font-mono text-[11px] text-teal-100/80">
            {pretty(verifyResult)}
          </pre>
        ) : null}
      </div>
    </div>
  ) : null;

  const resourceList = (
    <Tabs.Root
      className="min-w-0"
      value={activeKind}
      onValueChange={(value) => {
        setKindFilter(value);
        setSelected(null);
        setDetailError(null);
        setVerifyResult(null);
        setSavedResourceId(null);
        if (resourceParam) replaceRoute("/resources");
      }}
    >
      <Panel
        title={
          <span className="flex items-center gap-3">
            Registered assets
            <span className="rounded-md bg-secondary px-2.5 py-1 text-sm font-medium">{matchedResources.length}</span>
          </span>
        }
        actions={
          <Button size="sm" onClick={() => void resources.refetch()}>
            <RefreshCw />
            Refresh
          </Button>
        }
      >
        <Tabs.List aria-label="Asset kinds" className="mb-4 flex flex-wrap gap-1 border-b border-border pb-3">
          {ASSET_TABS.filter(
            ([value], index) =>
              index < 6 || value === activeKind || registered.some((item) => componentKind(item) === value),
          ).map(([value, label]) => (
            <Tabs.Trigger
              key={value}
              value={value}
              className="inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm text-stone-300 hover:bg-white/5 data-[state=active]:bg-stone-100 data-[state=active]:text-stone-950"
            >
              <span>{label}</span>
              <span
                className={activeKind === value ? "text-xs font-semibold text-stone-600" : "text-xs text-stone-500"}
              >
                {tabCounts[value] ?? 0}
              </span>
            </Tabs.Trigger>
          ))}
        </Tabs.List>
        <Tabs.Content value={activeKind}>
          <div className="mb-4 flex flex-wrap items-end gap-3">
            <div className="w-full sm:w-[28rem]">
              <Field label="Search assets">
                <span className="relative block">
                  <Search className="absolute top-3 left-3 size-4 text-muted-foreground" aria-hidden="true" />
                  <Input
                    className={search ? "pr-9 pl-10" : "pl-10"}
                    aria-label="Search assets"
                    type="search"
                    value={search}
                    onChange={(event) => {
                      setCursor(null);
                      setSearch(event.target.value);
                    }}
                    placeholder="Name, kind or tag"
                  />
                  {search ? (
                    <button
                      type="button"
                      aria-label="Clear search input"
                      onClick={() => {
                        setCursor(null);
                        setSearch("");
                      }}
                      className="absolute top-2.5 right-2.5 rounded p-0.5 text-muted-foreground hover:text-stone-200"
                    >
                      <X className="size-4" aria-hidden="true" />
                    </button>
                  ) : null}
                </span>
              </Field>
            </div>
          </div>
          {resources.isPending ? <Loading /> : null}
          {resources.error ? <ErrorNotice error={resources.error} onRetry={() => void resources.refetch()} /> : null}
          <SplitLayout ratio="preview-left" singleColumn={!selected || !simple} className="items-start">
            <div className="min-w-0 space-y-3">
              {visible.length ? (
                <Table
                  aria-label="Assets"
                  stickyHeader={!simple}
                  containerClassName={simple ? undefined : "max-h-[28rem] overflow-auto"}
                >
                  <TableHeader className={simple ? undefined : "sticky top-0 z-10 bg-card"}>
                    <TableRow>
                      <TableHead className="py-3 text-stone-300">Name</TableHead>
                      <TableHead className="py-3 text-stone-300">{simple ? "Component" : "Kind"}</TableHead>
                      <TableHead className="py-3 text-stone-300">Source</TableHead>
                      <TableHead className="py-3 text-stone-300">Status</TableHead>
                      <TableHead className="py-3 text-stone-300">Revision</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {visible.map((resource) => {
                      const Icon = COMPONENT_ICONS[componentKind(resource) as keyof typeof COMPONENT_ICONS] ?? Box;
                      return (
                        <TableRow
                          key={resource.id}
                          onClick={() => {
                            setSelected(resource.id);
                            setVerifyResult(null);
                            setDetailError(null);
                            setSavedResourceId(null);
                            replaceRoute(`/resources?resource=${encodeURIComponent(resource.id)}`);
                            const isNarrow =
                              typeof window !== "undefined" &&
                              typeof window.matchMedia === "function" &&
                              window.matchMedia("(max-width: 1023px)").matches;
                            if (isNarrow || !simple) {
                              requestAnimationFrame(() => {
                                detailRef.current?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
                                detailRef.current?.focus?.({ preventScroll: true });
                              });
                            }
                          }}
                          className={`cursor-pointer ${selected === resource.id ? "bg-secondary" : ""}`}
                        >
                          <TableCell className="py-3 pr-4 whitespace-normal">
                            <div className="flex items-center gap-5">
                              <Icon className="size-6 shrink-0 text-stone-300" strokeWidth={1.5} aria-hidden="true" />
                              <div>
                                <button
                                  ref={(el) => {
                                    if (el) rowButtonRefs.current.set(resource.id, el);
                                    else rowButtonRefs.current.delete(resource.id);
                                  }}
                                  type="button"
                                  aria-expanded={selected === resource.id}
                                  aria-controls={selected === resource.id ? "resource-detail" : undefined}
                                  className="rounded text-left text-stone-200 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-amber-300"
                                >
                                  {resource.name}
                                </button>
                                <div className="mt-1 font-mono text-[11px] text-muted-foreground">
                                  {resource.id.slice(0, 8)}
                                </div>
                              </div>
                            </div>
                          </TableCell>
                          <TableCell className="py-3 pr-4 text-sm text-stone-300">
                            {simple ? (KIND_LABELS[componentKind(resource)] ?? "Other") : resource.kind}
                          </TableCell>
                          <TableCell className="max-w-xs py-3 pr-4 whitespace-normal text-sm text-stone-300">
                            <span>
                              {
                                { local: "Local", remote: "Remote", mixed: "Local + remote", unknown: "Unknown" }[
                                  resource.source?.kind ?? "unknown"
                                ]
                              }
                            </span>
                            {resource.source?.uri ? (
                              <code
                                className="mt-1 block break-all text-xs text-muted-foreground"
                                title={resource.source.uri}
                              >
                                {resource.source.uri}
                              </code>
                            ) : null}
                          </TableCell>
                          <TableCell className="py-3 pr-4">
                            <Badge tone={stateTone(resource.status)} title={resource.status}>
                              {simple && resource.status === "AVAILABLE" ? (
                                <>
                                  <span className="size-1.5 rounded-full bg-teal-200" />
                                  Available
                                </>
                              ) : (
                                resource.status
                              )}
                            </Badge>
                          </TableCell>
                          <TableCell className="py-3 text-sm text-stone-300">
                            {resource.latest_revision_no ?? "—"}
                          </TableCell>
                        </TableRow>
                      );
                    })}
                  </TableBody>
                </Table>
              ) : registered.length || query ? (
                <Empty
                  title="No matching assets"
                  action={
                    activeKind !== ALL_ASSETS_TAB && matchedResources.length > 0 ? (
                      <>
                        <Button size="sm" variant="primary" onClick={() => setKindFilter(ALL_ASSETS_TAB)}>
                          Show all matches
                        </Button>
                        {query ? (
                          <Button
                            size="sm"
                            variant="subtle"
                            onClick={() => {
                              setCursor(null);
                              setSearch("");
                            }}
                          >
                            Clear search
                          </Button>
                        ) : null}
                      </>
                    ) : query ? (
                      <Button
                        size="sm"
                        variant="subtle"
                        onClick={() => {
                          setCursor(null);
                          setSearch("");
                        }}
                      >
                        Clear search
                      </Button>
                    ) : undefined
                  }
                >
                  {activeKind !== ALL_ASSETS_TAB && matchedResources.length > 0
                    ? `${matchedResources.length} matching ${matchedResources.length === 1 ? "asset is" : "assets are"} available in other tabs.`
                    : "Try another asset type or search term."}
                </Empty>
              ) : !resources.isPending && !resources.error ? (
                <Empty
                  title="No assets yet"
                  action={
                    canOperate ? (
                      <Button variant="primary" size="sm" onClick={focusImportForm}>
                        <Upload className="size-4" aria-hidden="true" />
                        Import first asset
                      </Button>
                    ) : undefined
                  }
                >
                  Upload a file or link a remote scan volume below to start.
                </Empty>
              ) : null}
              {cursor || resources.data?.next_cursor ? (
                <div className="flex flex-wrap gap-2">
                  {cursor && <Button onClick={() => setCursor(null)}>First page</Button>}
                  {resources.data?.next_cursor && (
                    <Button onClick={() => setCursor(resources.data!.next_cursor)}>Next page</Button>
                  )}
                </div>
              ) : null}
            </div>
            {detailDrawer}
          </SplitLayout>
        </Tabs.Content>
      </Panel>
    </Tabs.Root>
  );
  const importHistoryBody = (
    <>
      {imports.isPending ? <Loading /> : null}
      {imports.error ? <ErrorNotice error={imports.error} /> : null}
      {imports.data?.imports.length ? (
        <div className="overflow-x-auto">
          <Table aria-label="Import history">
            <TableHeader>
              <TableRow>
                {["Name", "Mode", "State", "Source", "Updated", "Error"].map((label) => (
                  <TableHead key={label} className="py-3 text-sm text-stone-300">
                    {label}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {imports.data.imports.map((job) => (
                <TableRow key={job.id}>
                  <TableCell className="py-3 pr-4 text-stone-200">{job.name}</TableCell>
                  <TableCell className="py-3 pr-4 text-sm text-stone-400">{job.mode}</TableCell>
                  <TableCell className="py-3 pr-4">
                    <Badge tone={stateTone(job.state)}>{job.state}</Badge>
                    {job.producer_run_id ? (
                      <Link to={`/runs/${job.producer_run_id}`} className="ml-2 text-xs underline">
                        Preparation run
                      </Link>
                    ) : null}
                    {job.progress ? (
                      <div className="mt-2 min-w-48 text-xs text-muted-foreground">
                        <p>{job.progress.phase}</p>
                        <p>
                          {job.progress.completed.toLocaleString("en-US")} /{" "}
                          {job.progress.total?.toLocaleString("en-US") ?? "unknown"} {job.progress.unit ?? "work units"}
                        </p>
                        <progress
                          aria-label={`${job.progress.phase} progress`}
                          className="mt-1 h-2 w-full accent-blue-400"
                          max={job.progress.total && job.progress.total > 0 ? job.progress.total : 1}
                          value={job.progress.total && job.progress.total > 0 ? job.progress.completed : undefined}
                        />
                      </div>
                    ) : null}
                  </TableCell>
                  <TableCell className="max-w-72 truncate py-3 pr-4 font-mono text-xs text-stone-400">
                    {job.source ?? "—"}
                  </TableCell>
                  <TableCell className="py-3 pr-4 text-xs text-muted-foreground">
                    {formatDate(job.updated_at ?? job.created_at)}
                  </TableCell>
                  <TableCell className="py-3 text-xs text-rose-200/80">{job.error ?? "—"}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      ) : !imports.isPending ? (
        <Empty title="No imports yet" />
      ) : null}
    </>
  );
  const importHistory = (
    <Panel
      title={`Import jobs · ${imports.data?.imports.length ?? 0}`}
      actions={
        <Button size="sm" variant="ghost" onClick={() => void imports.refetch()}>
          Refresh
        </Button>
      }
    >
      {importHistoryBody}
    </Panel>
  );
  const importOpen = importOpenOverride ?? Boolean(resources.data && registered.length === 0);

  return (
    <div className="space-y-6 pt-3">
      <PageHeader
        eyebrow={simple ? undefined : "Assets · import"}
        title="Assets"
        description={
          simple ? (
            <>
              Reusable inputs and outputs for your workflows.
              <br />
              AFV files, Lasagna, winding fields, meshes, flattened sheets, and renders.
            </>
          ) : (
            "Uploads are chunked and verified. Registered server paths stay read-only inside an authorized import root. Corrupt bundles are quarantined, never published."
          )
        }
        actions={native ? <StudioViewToggle /> : undefined}
      />

      {!simple ? (
        <div className="grid gap-3 sm:grid-cols-3">
          <Stat
            label="Assets"
            value={resources.data?.resources.length ?? "—"}
            detail="latest revisions are immutable"
          />
          <Stat
            label="Imports in flight"
            value={imports.data?.imports.filter((job) => !isTerminalImportState(job.state)).length ?? "—"}
          />
          <Stat label="Role" value={role} detail="viewer can inspect; operator can import" />
        </div>
      ) : null}

      {simple ? (
        resourceList
      ) : (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
          {ingest}
          {resourceList}
        </div>
      )}

      {simple ? (
        <>
          <div ref={importSectionRef}>
            <Disclosure
              variant="card"
              open={importOpen}
              onOpenChange={setImportOpenOverride}
              forceMount
              summary={
                <span className="flex items-center gap-5 text-base font-semibold">
                  <Upload className="size-6" aria-hidden="true" />
                  Import assets
                </span>
              }
              triggerClassName="px-6 py-5"
              contentClassName="p-6"
            >
              {ingestBody}
            </Disclosure>
          </div>
          <Disclosure
            variant="card"
            summary={
              <span className="flex items-center gap-5 text-base font-semibold">
                <Clock className="size-6" aria-hidden="true" />
                Import history
              </span>
            }
            triggerClassName="px-6 py-5"
            contentClassName="space-y-3 p-6"
          >
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-xs font-medium text-muted-foreground">
                Import jobs · {imports.data?.imports.length ?? 0}
              </h3>
              <Button size="sm" variant="ghost" onClick={() => void imports.refetch()}>
                Refresh
              </Button>
            </div>
            {importHistoryBody}
          </Disclosure>
        </>
      ) : (
        importHistory
      )}
    </div>
  );
}

function ResourceBody({
  detail,
  role,
  onRename,
  renaming,
  saved,
  onDirtyChange,
}: {
  detail: ResourceDetail;
  role: string;
  onRename: (payload: { id: string; name: string; tags: string[] }) => void;
  renaming: boolean;
  saved: boolean;
  onDirtyChange: () => void;
}) {
  const revision = detail.latest_revision;
  const [editName, setEditName] = useState(detail.name);
  const [editTags, setEditTags] = useState(detail.tags.join(", "));
  const detailTagsKey = detail.tags.join(", ");
  useEffect(() => {
    setEditName(detail.name);
    setEditTags(detailTagsKey);
  }, [detail.id, detail.name, detailTagsKey]);
  const dirty = isMetadataDirty(detail, editName, editTags);
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <Badge tone={stateTone(detail.status)}>{detail.status}</Badge>
        <Badge tone="info">{detail.kind}</Badge>
        {detail.verification_scope ? <Badge tone="neutral">{detail.verification_scope}</Badge> : null}
        {detail.tags.map((tag) => (
          <Badge key={tag} tone="neutral">
            {tag}
          </Badge>
        ))}
      </div>

      {!revision ? (
        <Empty title="No revision">The resource has no content revision.</Empty>
      ) : (
        <>
          <KeyValue
            rows={[
              ["Resource id", <span className="font-mono text-xs">{detail.id}</span>],
              ["Revision", `${revision.revision_no} · ${revision.id.slice(0, 8)}`],
              ["SHA-256", <span className="break-all font-mono text-[11px]">{revision.content_sha256}</span>],
              ["Bytes", formatBytes(revision.bytes)],
              ["Media type", revision.media_type ?? "—"],
              ["Schema", revision.schema ?? "—"],
              ["Created", `${formatDate(revision.created_at)} · ${revision.created_by}`],
              ["Raw receipt", revision.raw_receipt_preserved ? "preserved" : "not applicable"],
            ]}
          />

          {revision.geometry ? (
            <div>
              <h4 className="mb-3 text-sm font-semibold">Geometry · ZYX arrays / XYZ positions (µm)</h4>
              <KeyValue
                rows={[
                  ["Shape ZYX", revision.geometry.shape_zyx.join(" × ")],
                  ["Spacing XYZ µm", revision.geometry.spacing_xyz_um.join(" × ")],
                  ["Origin XYZ µm", revision.geometry.origin_xyz_um.join(" × ")],
                  ["CT pyramid level", String(revision.geometry.ct_pyramid_level)],
                  ["ROI ZYX half-open", revision.geometry.roi_zyx_half_open.join(", ")],
                  ["Dtype", revision.geometry.dtype ?? "—"],
                ]}
              />
            </div>
          ) : null}

          <div>
            <h4 className="mb-3 text-sm font-semibold">Locations</h4>
            <div className="space-y-1">
              {revision.locations.map((location) => (
                <div
                  key={`${location.scheme}:${location.path}`}
                  className="rounded border border-white/[0.06] bg-black/20 px-3 py-2 text-xs"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge tone={location.is_managed ? "good" : "warn"}>{location.scheme}</Badge>
                    <span className="text-muted-foreground">{location.read_only ? "read-only" : "writable"}</span>
                    <span className="text-text-subtle">{formatBytes(location.size)}</span>
                  </div>
                  <p className="mt-1 break-all font-mono text-[11px] text-stone-400">
                    {role === "admin" ? location.path : location.path.replace(/^.*\//, "…/")}
                  </p>
                </div>
              ))}
            </div>
          </div>

          <div>
            <h4 className="mb-3 text-sm font-semibold">Verifications</h4>
            {revision.verifications.length ? (
              <ul className="space-y-1 text-xs">
                {revision.verifications.map((verification) => (
                  <li key={verification.id} className="flex flex-wrap items-center gap-2">
                    <Badge tone={stateTone(verification.status)}>{verification.status}</Badge>
                    <span className="text-stone-400">{verification.method}</span>
                    <span className="text-text-subtle">{formatDate(verification.created_at)}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-xs text-muted-foreground">No verification receipt recorded.</p>
            )}
          </div>

          {role === "admin" || role === "operator" ? (
            <form
              className="space-y-3"
              onSubmit={(event) => {
                event.preventDefault();
                if (!dirty || !editName.trim()) return;
                onRename({
                  id: detail.id,
                  name: editName.trim(),
                  tags: normalizeTagsInput(editTags),
                });
              }}
            >
              <Field label="Display name">
                <Input
                  value={editName}
                  onChange={(event) => {
                    setEditName(event.target.value);
                    onDirtyChange();
                  }}
                />
              </Field>
              <Field label="Tags">
                <Input
                  value={editTags}
                  onChange={(event) => {
                    setEditTags(event.target.value);
                    onDirtyChange();
                  }}
                  placeholder="Comma-separated tags"
                />
              </Field>
              <div className="flex flex-wrap items-center gap-3 pt-1">
                <Button type="submit" variant="subtle" disabled={renaming || !editName.trim() || !dirty}>
                  Save metadata
                </Button>
                {saved ? (
                  <InlineNotice
                    as="span"
                    tone="status"
                    className="inline-flex items-center gap-1.5 text-xs text-teal-400"
                  >
                    <Check className="size-3.5" aria-hidden="true" />
                    Metadata saved
                  </InlineNotice>
                ) : null}
              </div>
            </form>
          ) : null}

          <Disclosure summary="Scientific metadata (raw)" variant="subtle">
            <pre className="max-h-64 overflow-auto rounded bg-black/30 p-3 font-mono text-[11px] text-stone-400">
              {pretty(revision.scientific_metadata)}
            </pre>
          </Disclosure>
        </>
      )}
    </div>
  );
}
