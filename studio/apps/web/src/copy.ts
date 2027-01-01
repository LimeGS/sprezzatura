export const NAV_LABELS = {
  engine: "Engine",
  workflowBuilder: "Workflow builder",
  assets: "Assets",
  runs: "Runs",
  runDetail: "Run detail",
  catalog: "Catalog",
  plan: "Plan a run",
  meshExtractor: "Mesh extractor",
  meshFlattener: "Mesh flattener",
  meshViewer: "Mesh viewer",
  explorer: "Explorer",
  experiments: "Experiments",
  admin: "Admin & library",
} as const;

export const ASSET_KIND_LABELS: Record<string, string> = {
  ct: "CT",
  image_volume: "Image volumes",
  fibres_afv: "AFV files",
  afv_descriptor: "AFV descriptors",
  field_array: "Winding Fields",
  field_blocks_checkpoint: "Field checkpoints",
  mesh: "Meshes",
  render: "Renders",
  image_tiff: "TIFF images",
  tifxyz_tiff: "Flattened sheets",
  lasagna: "Lasagna",
  other: "Other",
  receipt: "Receipts (including Lasagna)",
  bundle_manifest: "Bundle manifests (including Lasagna)",
  directory_bundle: "Directory bundles (including Lasagna)",
  run_bundle: "Run bundles",
};

export const IMPORT_MODE_LABELS = {
  upload: "Upload file",
  register: "Link server path (no copy)",
  copy: "Copy from server path",
  remote: "Link remote URL",
  lasagna_stream: "Link remote Lasagna volume",
  prepared_assets: "Prepare AFV + Lasagna asset set",
} as const;

export const DISCLOSURE_LABELS = {
  technicalDetails: "Technical details",
  runtimeVerification: "Runtime verification",
  automationReference: "Automation reference",
  copyDetails: "Copy details",
  copyHashes: "Copy hashes",
  copied: "Copied",
} as const;

export const ERROR_CODE_SUMMARIES: Record<string, { title: string; guidance?: string }> = {
  ENGINE_UNAVAILABLE: {
    title: "Engine worker is unavailable",
    guidance: "The engine worker is offline or not configured. Retry the connection or use an available alternative.",
  },
  IMPORT_FAILED: {
    title: "Could not import this asset",
    guidance: "Check the file format and try again.",
  },
  INVALID_FORMAT: {
    title: "Unsupported file format",
    guidance: "Check that the selected file matches a supported Studio asset format and try again.",
  },
  PREVIEW_REQUIRES_COPY: {
    title: "Preview requires a managed copy",
    guidance: "Copy this asset into managed storage to render slice previews.",
  },
  PAYLOAD_TOO_LARGE: {
    title: "Request is too large",
    guidance: "Reduce the payload size or reference a saved project asset instead.",
  },
  RATE_LIMITED: {
    title: "Too many requests",
    guidance: "Wait a moment before trying again.",
  },
};

export function assetKindLabel(kind: string): string {
  if (!kind) return "Detect automatically";
  return ASSET_KIND_LABELS[kind] ?? kind;
}
