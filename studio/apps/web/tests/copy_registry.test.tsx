import test from "node:test";
import assert from "node:assert/strict";
import { renderToStaticMarkup } from "react-dom/server";
import { ApiError } from "../src/api/client";
import type { Project } from "../src/api/types";
import { assetKindLabel, ASSET_KIND_LABELS, DISCLOSURE_LABELS, IMPORT_MODE_LABELS, NAV_LABELS } from "../src/copy";
import { NativeRunMonitor } from "../src/components/NativeRunMonitor";
import { CatalogScreen } from "../src/screens/Catalog";
import { ExplorerScreen } from "../src/screens/Explorer";
import { ResourcesScreen } from "../src/screens/Resources";
import { RunScreen } from "../src/screens/Run";
import { ErrorNotice, ProjectProvider, setStudioView } from "../src/ui";
import { installBrowserEnv, makeQueryClient, renderWithQuery } from "./test_env";

const PROJECT: Project = {
  id: "proj-copy",
  slug: "proj-copy",
  name: "Copy Test Project",
  description: null,
  created_by: "dev",
  created_at: "2026-01-01T00:00:00Z",
  role: "admin",
};

test("shared plain-language copy registry provides unified labels and kind mapping", () => {
  assert.equal(NAV_LABELS.engine, "Engine");
  assert.equal(NAV_LABELS.workflowBuilder, "Workflow builder");
  assert.equal(NAV_LABELS.assets, "Assets");
  assert.equal(assetKindLabel(""), "Detect automatically");
  assert.equal(assetKindLabel("fibres_afv"), "AFV files");
  assert.equal(assetKindLabel("field_array"), "Winding Fields");
  assert.equal(ASSET_KIND_LABELS.tifxyz_tiff, "Flattened sheets");
  assert.equal(IMPORT_MODE_LABELS.upload, "Upload file");
  assert.equal(IMPORT_MODE_LABELS.lasagna_stream, "Link remote Lasagna volume");
  assert.equal(DISCLOSURE_LABELS.technicalDetails, "Technical details");
  assert.equal(DISCLOSURE_LABELS.runtimeVerification, "Runtime verification");
  assert.equal(DISCLOSURE_LABELS.automationReference, "Automation reference");
});

test("ErrorNotice hides raw apiError.code and JSON details inside collapsed Technical details with Copy details", () => {
  const err = new ApiError(400, "IMPORT_FAILED", "Corrupt header", { offset: 42, expected: "AFV" });
  const html = renderToStaticMarkup(<ErrorNotice error={err} onRetry={() => {}} />);

  assert.ok(html.includes("Could not import this asset"));
  assert.ok(html.includes("Check the file format and try again."));
  assert.ok(html.includes("Retry"));
  assert.ok(html.includes("<details"));
  assert.ok(!html.includes("<details open"));
  assert.ok(html.includes("Technical details"));
  assert.ok(html.includes("Copy details"));

  const detailsStart = html.indexOf("<details");
  const visibleSummary = html.slice(0, detailsStart);
  const foldedBody = html.slice(detailsStart);

  assert.ok(!visibleSummary.includes("IMPORT_FAILED"));
  assert.ok(!visibleSummary.includes("offset"));
  assert.ok(foldedBody.includes("Code: IMPORT_FAILED"));
  assert.ok(foldedBody.includes("&quot;offset&quot;: 42"));
});

test("ResourcesScreen renders human-readable asset kinds, plain-language import sources, and unified Assets empty state", () => {
  const env = installBrowserEnv("http://localhost:5173/resources");
  try {
    setStudioView("simple");
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    qc.setQueryData(["resources", PROJECT.id, null, ""], { resources: [], next_cursor: null });
    qc.setQueryData(["imports", PROJECT.id], { imports: [] });
    qc.setQueryData(["capabilities"], { engine: { queue: "native" } });

    const html = renderWithQuery(
      <ProjectProvider>
        <ResourcesScreen />
      </ProjectProvider>,
      qc,
    );

    assert.ok(html.includes("No assets yet"));
    assert.ok(html.includes("Upload a file or link a remote scan volume below to start."));
    assert.ok(!html.includes("No resources yet"));
    assert.ok(html.includes("Upload file"));
    assert.ok(html.includes("Link remote Lasagna volume"));
    assert.ok(!html.includes("Upload bytes"));
    assert.ok(!html.includes("vc_reader"));
    assert.ok(html.includes("Asset type (optional)"));
    assert.ok(html.includes(">AFV files</option>"));
    assert.ok(html.includes(">Winding Fields</option>"));
    assert.ok(!html.includes(">fibres_afv</option>"));
    assert.ok(!html.includes(">field_array</option>"));
  } finally {
    env.restore();
  }
});

test("NativeRunMonitor places progress bar directly under status header and folds SHA-256 digests", () => {
  const env = installBrowserEnv("http://localhost:5173/engine?run=run-99");
  try {
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    const fullHash = "a".repeat(64);
    qc.setQueryData(["engine", PROJECT.id, "run-99"], {
      run_id: "run-99",
      attempt_id: "att-99",
      operation: "run",
      command: "sprezzatura run",
      status: "RUNNING",
      binary_sha256: fullHash,
      cuda_sha256: "b".repeat(64),
    });
    qc.setQueryData(["engine-events-monitor", PROJECT.id, "run-99", "att-99", 0], {
      attempt_id: "att-99",
      status: "RUNNING",
      terminal: false,
      events: [{ event: "progress", stage: "field", done: 40, total: 100, elapsed_s: 12 }],
      next_cursor: 1,
      diagnostic: null,
    });
    qc.setQueryData(["engine-report", PROJECT.id, "run-99", "att-99"], {
      attempt_id: "att-99",
      status: "RUNNING",
      terminal: false,
      event_count: 1,
      stages: ["prepare", "field"],
      counts_by_level: {},
      warnings: [],
      errors: [],
      elapsed_s: 12,
      exit_code: null,
      diagnostic: null,
    });

    const html = renderWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId={PROJECT.id} runId="run-99" />
      </ProjectProvider>,
      qc,
    );

    const progressIdx = html.indexOf("Stage · field");
    const verificationIdx = html.indexOf("Runtime verification");
    const hashIdx = html.indexOf(fullHash);
    assert.ok(progressIdx > 0);
    assert.ok(verificationIdx > progressIdx);
    assert.ok(hashIdx > verificationIdx);
    assert.ok(html.includes("Copy hashes"));
  } finally {
    env.restore();
  }
});

test("ExplorerScreen uses Assets and Asset revision labels", () => {
  const env = installBrowserEnv("http://localhost:5173/explorer");
  try {
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    qc.setQueryData(["artifacts", PROJECT.id], { artifacts: [] });
    qc.setQueryData(["resources", PROJECT.id], { resources: [] });

    const html = renderWithQuery(
      <ProjectProvider>
        <ExplorerScreen />
      </ProjectProvider>,
      qc,
    );

    assert.ok(html.includes("Asset revision"));
    assert.ok(html.includes("select an asset…"));
    assert.ok(!html.includes("Resource revision"));
    assert.ok(!html.includes("select a resource…"));
  } finally {
    env.restore();
  }
});

test("CatalogScreen renders plain-language copy without Gate 0 jargon or synthetic clock date", () => {
  const env = installBrowserEnv("http://localhost:5173/");
  try {
    const qc = makeQueryClient();
    qc.setQueryData(["capabilities"], {
      contract_digest: "abcdef1234567890",
      cli: { commit: "1234567890", dirty: false },
      core: { pinned_revision: "fedcba098765", matches_pinned_revision: true },
      accelerators: { cpu: { available: true }, cuda: { available: false }, mps: { available: false } },
    });
    qc.setQueryData(["operations"], {
      contract_digest: "abcdef1234567890",
      operations: [
        {
          operation_id: "field_solve",
          cli_path: ["field", "solve"],
          classification: "user",
          description: "Solve a winding field",
          parameters: {},
        },
      ],
    });
    qc.setQueryData(["recipes"], { recipes: [] });

    const html = renderWithQuery(<CatalogScreen />, qc);

    assert.ok(html.includes("Workflow catalog"));
    assert.ok(html.includes("Workflow recipes and operations"));
    assert.ok(html.includes("Supported operations"));
    assert.ok(!html.includes("Gate 0"));
    assert.ok(!html.includes("frozen contract"));
    assert.ok(!html.includes("argparse"));
    assert.ok(!html.includes("contract tests"));
    assert.ok(!html.includes("Imported "));
  } finally {
    env.restore();
  }
});

test("RunScreen folds API and MCP run_action signatures into collapsed Automation reference disclosures", () => {
  const env = installBrowserEnv("http://localhost:5173/runs/run-1");
  try {
    setStudioView("expert");
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    qc.setQueryData(["run", PROJECT.id, "run-1"], {
      id: "run-1",
      project_id: PROJECT.id,
      plan_id: "plan-1",
      name: "Run 1",
      recipe_id: "field_demo",
      recipe_revision_id: "rev-123456789012",
      operation_id: "field_solve",
      requested_goal: "field",
      state: "FAILED",
      execution_state: "FAILED",
      numerical_state: "UNMEASURED",
      publication_state: "UNPUBLISHED",
      physical_review: "UNREVIEWED",
      stop_requested: false,
      revision: 1,
      attempt_count: 0,
      created_by: "dev",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      frozen_request: {},
      latest_attempt: null,
      attempts: [],
      actions: [],
      allowed_actions: ["retry", "resume", "stage"],
      resume_parameters: { sweeps: { type: "integer", description: "Sweeps" } },
      stage_operations: ["wf.field"],
      stage_parameters: { "wf.field": {} },
    });

    const html = renderWithQuery(
      <ProjectProvider>
        <RunScreen runId="run-1" />
      </ProjectProvider>,
      qc,
    );

    assert.ok(html.includes("Continue or change this run"));
    assert.ok(html.includes("Automation reference"));
    assert.ok(html.includes("Leave any field blank to keep the current run settings."));
    const firstDisclosureIdx = html.indexOf("Automation reference");
    const firstRunActionIdx = html.indexOf("run_action");
    assert.ok(firstDisclosureIdx > 0 && firstRunActionIdx > firstDisclosureIdx);
    const closedAutomationMatches = html.match(/data-state="closed"[^>]*><p>API and MCP: <code>run_action<\/code>/g);
    assert.equal(closedAutomationMatches?.length, 2);
    assert.equal(html.match(/run_action/g)?.length, 2);
  } finally {
    env.restore();
  }
});
