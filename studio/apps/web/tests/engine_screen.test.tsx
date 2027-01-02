import test from "node:test";
import assert from "node:assert/strict";
import { act } from "react";
import {
  allowZeroInputsForOperation,
  appendTailEntries,
  assertProductMatchesReceipt,
  autoBindInputFilename,
  buildEngineActionOptions,
  buildEngineContinueBody,
  buildEngineStartPayload,
  buildInlineRecipe,
  buildNativeMeshModel,
  buildSimpleModeRecipe,
  canVerifyChunkForOperation,
  computeEngineLaunchBlockers,
  describeActiveLogFilters,
  documentText,
  fetchAllAttemptLogs,
  filterCompletedWfrowsRuns,
  formatEngineEvent,
  formatStructuredLogLine,
  GPU_SAMPLE_RECIPE,
  initialFormStateForOperation,
  LIVE_TAIL_MAX_ITEMS,
  requiresInputForEngineForm,
  SAMPLE_RECIPE,
  SIMPLE_WORKFLOW_PRESETS,
  sortObjProducts,
  starterRecipeForOperation,
  starterSourceForOperation,
  workflowLabelForOperation,
  type EngineOperation,
  type EngineRun,
} from "../src/screens/engineHelpers";
import { AttemptHistory, EngineHistory, EngineProducts, EngineScreen } from "../src/screens/Engine";
import {
  filterNativeRuns,
  formatSubmittedAt,
  NATIVE_STATUS_OPTIONS,
  NativeRunsScreen,
  type EngineRunSummary,
} from "../src/screens/NativeRuns";
import { ProjectProvider, setStudioView } from "../src/ui";
import { ApiError } from "../src/api/client";
import type { Project, Resource } from "../src/api/types";
import { installBrowserEnv, makeQueryClient, mountWithQuery, renderWithQuery, stubFetch } from "./test_env";

const PROJECT: Project = {
  id: "proj-1",
  slug: "proj-1",
  name: "Test Project",
  description: null,
  created_by: "dev",
  created_at: "2026-01-01T00:00:00Z",
  role: "admin",
};

const OPERATIONS: EngineOperation[] = [
  {
    invocation: "run",
    summary: "Run full native pipeline",
    budget: "iterations",
    stages: true,
    resume: true,
    resume_stages: true,
    keep_sweeps: true,
    verify: true,
    inline_options: { source: "filename", "voxel-um": "number" },
  },
  {
    invocation: "scroll run",
    summary: "Run tiled scroll pipeline",
    budget: "sweeps",
    stages: true,
    resume: true,
    resume_stages: false,
    keep_sweeps: false,
    verify: false,
    input_fields: ["ct.npy", "fibres.afv"],
  },
  {
    invocation: "demo",
    summary: "Offline demo",
    budget: null,
    stages: false,
    resume: false,
    resume_stages: false,
    keep_sweeps: false,
    verify: false,
    input_fields: [],
  },
  {
    invocation: "infer",
    summary: "Run provider inference",
    budget: null,
    stages: false,
    resume: false,
    resume_stages: false,
    keep_sweeps: false,
    verify: false,
    requires_provider: true,
  },
];

/* --------------------------------------------------------- engineHelpers.ts */

test("engineHelpers validates JSON documents, sorts mesh products, and builds native MeshModels", () => {
  assert.equal(documentText('{"a":1}'), '{"a":1}');
  assert.throws(() => documentText("[1,2]"), /Expected a JSON object/);
  assert.throws(() => documentText("null"), /Expected a JSON object/);
  assert.throws(() => documentText("42"), /Expected a JSON object/);
  assert.throws(() => documentText("{bad"));

  assert.deepEqual(
    sortObjProducts({
      "z.obj": "h1",
      "alpha~mesh.obj": "h2",
      "data~mesh.obj": "h3",
      "mesh.obj": "h4",
      "notes.txt": "h5",
      "a.obj": "h6",
    }),
    ["mesh.obj", "data~mesh.obj", "alpha~mesh.obj", "a.obj", "z.obj"],
  );
  assert.deepEqual(sortObjProducts(undefined), []);

  assert.equal(buildNativeMeshModel("", "sha"), undefined);
  assert.equal(buildNativeMeshModel("mesh.obj", undefined), undefined);
  const model = buildNativeMeshModel("mesh.obj", "sha-123");
  assert.equal(model?.id, "native");
  assert.equal(model?.binding, "sha-123");
  assert.equal(model?.modes["3d"].available, true);
  assert.equal(model?.modes.flat.available, false);

  const inline = buildInlineRecipe("ct.npy");
  assert.equal(inline.schema, "sprezzatura-inline-v1");
  assert.equal(inline.source, "ct.npy");
  assert.equal(SAMPLE_RECIPE.schema, "sprezzatura-native-v1");
  assert.equal(GPU_SAMPLE_RECIPE.solver.device, "cuda:0");
});

test("engineHelpers validates receipts, capabilities predicates, form state, and request payloads", () => {
  const run: EngineRun = {
    run_id: "r1",
    attempt_id: "a1",
    publication_attempt_id: "a0",
    operation: "run",
    command: "sprezzatura run",
    status: "SUCCEEDED",
    products: { "mesh.obj": "sha-ok" },
    binary_sha256: "bin1",
  };
  assert.doesNotThrow(() => assertProductMatchesReceipt("mesh.obj", "sha-ok", run, "a0"));
  assert.doesNotThrow(() =>
    assertProductMatchesReceipt("mesh.obj", "sha-ok", { ...run, publication_attempt_id: undefined }, "a1"),
  );
  assert.throws(() => assertProductMatchesReceipt("mesh.obj", "sha-bad", run, "a0"), /completion receipt/);
  assert.throws(() => assertProductMatchesReceipt("mesh.obj", "sha-ok", run, "wrong-att"), /completion receipt/);

  assert.equal(canVerifyChunkForOperation("run"), true);
  assert.equal(canVerifyChunkForOperation("scroll tiles"), true);
  assert.equal(canVerifyChunkForOperation("demo"), false);
  assert.equal(canVerifyChunkForOperation(undefined), false);

  assert.equal(allowZeroInputsForOperation("fetch-zarr"), true);
  assert.equal(allowZeroInputsForOperation("run"), false);

  assert.deepEqual(initialFormStateForOperation("demo", OPERATIONS), { recipe: "{}", source: "", inputs: [] });
  const scrollInit = initialFormStateForOperation("scroll run", OPERATIONS);
  assert.equal(JSON.parse(scrollInit.recipe).schema, "sprezzatura-scroll-v1");
  assert.equal(JSON.parse(scrollInit.source).volume, "ct.npy");
  assert.deepEqual(scrollInit.inputs, [{ name: "ct.npy", id: "" }]);

  const runInit = initialFormStateForOperation("run", OPERATIONS);
  assert.equal(JSON.parse(runInit.recipe).schema, "sprezzatura-native-v1");
  assert.equal(JSON.parse(runInit.recipe).ct, "ct.npy");
  assert.deepEqual(runInit.inputs, [{ name: "ct.npy", id: "" }]);

  const benchInit = initialFormStateForOperation("benchmark", OPERATIONS);
  assert.equal(JSON.parse(benchInit.recipe).schema, "sprezzatura-benchmark-v1");
  assert.deepEqual(benchInit.inputs, []);

  // Starter templates & Simple mode helpers
  assert.equal(SIMPLE_WORKFLOW_PRESETS.length, 3);
  assert.equal(workflowLabelForOperation("run"), "Full CT workflow");
  assert.equal(workflowLabelForOperation("extract-sheet"), "Extract sheet");
  assert.equal(workflowLabelForOperation("doctor"), "System check");
  assert.equal(workflowLabelForOperation("sheets"), "Extract sheet");
  assert.equal(workflowLabelForOperation("custom-op", "sprezzatura custom-op"), "sprezzatura custom-op");
  assert.equal(workflowLabelForOperation(undefined), "Native run");

  assert.equal(autoBindInputFilename("scroll1_chunk04.npy", "run"), "ct.npy");
  assert.equal(autoBindInputFilename("path/to/field_01.zarr", "extract-sheet"), "field_01.zarr");
  assert.equal(autoBindInputFilename("recipe.json", "extract-sheet"), "field.npy");
  assert.equal(autoBindInputFilename("anything.npy", "scroll run", ["fibres.afv"]), "fibres.afv");
  assert.equal(autoBindInputFilename(undefined, "extract-sheet"), "field.npy");

  assert.equal(starterRecipeForOperation("extract-sheet", "w.npy").source, "w.npy");
  assert.equal(starterRecipeForOperation("sheets", "w.npy").field, "w.npy");
  assert.equal(starterRecipeForOperation("fetch-zarr").online, false);
  assert.equal(starterRecipeForOperation("wfrows", "c.npy").source, "c.npy");
  assert.deepEqual(starterRecipeForOperation("unknown-op", "x.bin", ["input_a"]), { input_a: "x.bin" });
  assert.deepEqual(starterRecipeForOperation("unknown-op"), {});
  assert.equal(starterSourceForOperation("run"), "");

  const autoCpu = buildSimpleModeRecipe({
    operation: "run",
    inputName: "ct.npy",
    computeMode: "auto",
    cudaAvailable: false,
  });
  assert.equal((autoCpu.solver as { mode?: string }).mode, "session");
  const autoGpu = buildSimpleModeRecipe({
    operation: "run",
    inputName: "ct.npy",
    computeMode: "auto",
    cudaAvailable: true,
  });
  assert.equal((autoGpu.solver as { device?: string }).device, "cuda:0");
  const forcedGpu = buildSimpleModeRecipe({
    operation: "run",
    inputName: "ct.npy",
    computeMode: "gpu",
    cudaAvailable: false,
  });
  assert.equal((forcedGpu.solver as { device?: string }).device, "cuda:0");
  const extractSimple = buildSimpleModeRecipe({ operation: "extract-sheet", inputName: "f.npy", computeMode: "cpu" });
  assert.equal(extractSimple.source, "f.npy");

  assert.deepEqual(
    formatEngineEvent({
      event: "progress",
      ts: "12:00:01",
      stage: "field",
      level: "INFO",
      done: 50,
      total: 200,
      residual: 1e-5,
      exit_code: 0,
    }),
    {
      timestamp: "12:00:01",
      stage: "field",
      level: "INFO",
      message: "progress · 50/200 · residual 1.00e-5 · exit 0",
    },
  );
  assert.deepEqual(formatEngineEvent({ event: "log", elapsed_s: 3.5, component: "worker", message: "started" }), {
    timestamp: "3.5s",
    stage: "worker",
    level: null,
    message: "started",
  });
  assert.equal(formatEngineEvent({ event: "" }).message, "event");

  assert.deepEqual(
    buildEngineActionOptions(OPERATIONS[0], { budget: "500", keep: "2", until: "mesh", isRunView: false }),
    { iterations: 500, keep_sweeps: 2, until: "mesh" },
  );
  assert.deepEqual(
    buildEngineActionOptions(OPERATIONS[1], { budget: "", keep: "2", until: "mesh", isRunView: true }),
    {},
  );

  assert.deepEqual(
    buildEngineContinueBody("stop", { expectedAttemptId: "a1", canChunk: true, chunk: "8", options: {} }),
    { action: "stop", expected_attempt_id: "a1" },
  );
  assert.deepEqual(
    buildEngineContinueBody("verify", { expectedAttemptId: "a1", canChunk: true, chunk: "16", options: {} }),
    { action: "verify", chunk: 16 },
  );
  assert.deepEqual(
    buildEngineContinueBody("verify", { expectedAttemptId: "a1", canChunk: false, chunk: "16", options: {} }),
    { action: "verify" },
  );
  assert.deepEqual(
    buildEngineContinueBody("resume", {
      expectedAttemptId: "a1",
      canChunk: true,
      chunk: "",
      options: { iterations: 200 },
    }),
    { action: "resume", iterations: 200 },
  );

  const startPayload = buildEngineStartPayload(
    "run",
    [{ name: "ct.npy", id: "rev-1" }],
    { iterations: 100 },
    '{"schema":"sprezzatura-native-v1"}',
    "",
  );
  assert.deepEqual(JSON.parse(startPayload), {
    operation: "run",
    inputs: { "ct.npy": "rev-1" },
    iterations: 100,
    recipe: { schema: "sprezzatura-native-v1" },
  });

  const scrollPayload = buildEngineStartPayload(
    "scroll run",
    [{ name: "ct.npy", id: "rev-1" }],
    {},
    '{"a":1}',
    '{"volume":"s1"}',
  );
  assert.deepEqual(JSON.parse(scrollPayload), {
    operation: "scroll run",
    inputs: { "ct.npy": "rev-1" },
    recipe: { a: 1 },
    source: { volume: "s1" },
  });

  assert.throws(
    () =>
      buildEngineStartPayload(
        "run",
        [
          { name: "ct.npy", id: "r1" },
          { name: "ct.npy", id: "r2" },
        ],
        {},
        "{}",
        "",
      ),
    /distinct filename/,
  );

  const filtered = filterCompletedWfrowsRuns([
    { ...run, run_id: "w1", operation: "wfrows", status: "SUCCEEDED" },
    { ...run, run_id: "w2", operation: "wfrows", status: "FAILED" },
    { ...run, run_id: "r2", operation: "run", status: "SUCCEEDED" },
  ]);
  assert.deepEqual(
    filtered.map((r) => r.run_id),
    ["w1"],
  );
  assert.deepEqual(filterCompletedWfrowsRuns(undefined), []);
});

/* ----------------------------------------------------- Engine.tsx SSR tests */

test("EngineProducts, AttemptHistory, and EngineHistory render populated, paginated, and error states", async () => {
  const env = installBrowserEnv("http://localhost:5173/engine?run=r1");
  try {
    const baseRun: EngineRun = {
      run_id: "r1",
      attempt_id: "a2",
      operation: "run",
      command: "sprezzatura run",
      status: "SUCCEEDED",
      partial: true,
      binary_sha256: "bin-sha",
      products: { "mesh.obj": "sha-m1", "other.obj": "sha-m2", "summary.json": "sha-s1" },
    };

    // Empty products returns empty markup.
    assert.equal(renderWithQuery(<EngineProducts project="proj-1" run={{ ...baseRun, products: {} }} />), "");

    const qc = makeQueryClient();
    qc.setQueryData(["engine-products", "proj-1", "r1", "a2", null], {
      attempt_id: "a2",
      items: [
        { name: "mesh.obj", sha256: "sha-m1", bytes: 100 },
        { name: "other.obj", sha256: "sha-m2", bytes: 200 },
      ],
      next_cursor: "next-p",
    });
    const prodHtml = renderWithQuery(<EngineProducts project="proj-1" run={baseRun} />, qc);
    assert.ok(prodHtml.includes("Partial results from committed stages"));
    assert.ok(prodHtml.includes("Next products"));
    assert.ok(prodHtml.includes("Mesh viewer (mesh.obj)"));
    assert.ok(prodHtml.includes("Mesh product"));

    // AttemptHistory with attempts & events + diagnostic + pagination
    qc.setQueryData(["engine-attempts", "proj-1", "r1", "a2", null], {
      attempts: [{ attempt_id: "a2", command: "sprezzatura run", submitted_at: "2026-01-01T00:00:00Z" }],
      next_cursor: "older-a",
    });
    qc.setQueryData(["engine-events", "proj-1", "r1", "a2", 0], {
      status: "FAILED",
      terminal: true,
      diagnostic: { field: "recipe.ct", hint: "missing file" },
      events: [
        { seq: 1, event: "progress", ts: "12:00:01", stage: "field", level: "INFO", done: 10, total: 20 },
        { seq: 2, event: "error", elapsed_s: 4.2, stage: "mesh", level: "ERROR", message: "solver failed" },
        { seq: 3, event: "warn", stage: "prepare", level: "WARN", message: "low contrast" },
      ],
      next_cursor: 2,
    });
    const attHtml = renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} />, qc);
    assert.ok(attHtml.includes("Attempt history"));
    assert.ok(attHtml.includes("Older attempts"));
    assert.ok(attHtml.includes("recipe.ct: missing file"));
    assert.ok(attHtml.includes("Next events"));
    assert.ok(attHtml.includes("12:00:01"));
    assert.ok(attHtml.includes("solver failed"));
    assert.ok(!attHtml.includes('{"seq":1'));

    // AttemptHistory in structured logs & report views + error states
    qc.setQueryData(["engine-logs", "proj-1", "r1", "a2", 0, "", "", "", false], {
      status: "RUNNING",
      terminal: false,
      logs: [{ seq: 1, ts: "12:00:00", level: "INFO", component: "solver", message: "converged" }, { seq: 2 }],
      next_cursor: 5,
    });
    const logsHtml = renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="logs" />, qc);
    assert.ok(logsHtml.includes("Log level"));
    assert.ok(logsHtml.includes("[12:00:00] [INFO] [solver] converged"));
    assert.ok(logsHtml.includes("Next logs"));

    qc.setQueryData(["engine-report", "proj-1", "r1", "a2"], {
      terminal: true,
      summary: { elapsed_s: 12.5 },
    });
    const reportHtml = renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="report" />, qc);
    assert.ok(reportHtml.includes("elapsed_s"));

    const errAttQc = makeQueryClient();
    await errAttQc
      .fetchQuery({
        queryKey: ["engine-attempts", "proj-1", "r1", "a2", null],
        queryFn: () => Promise.reject(new Error("att err")),
      })
      .catch(() => {});
    await errAttQc
      .fetchQuery({
        queryKey: ["engine-events", "proj-1", "r1", "a2", 0],
        queryFn: () => Promise.reject(new Error("evt err")),
      })
      .catch(() => {});
    await errAttQc
      .fetchQuery({
        queryKey: ["engine-logs", "proj-1", "r1", "a2", 0, "", "", "", false],
        queryFn: () => Promise.reject(new Error("log err")),
      })
      .catch(() => {});
    await errAttQc
      .fetchQuery({
        queryKey: ["engine-report", "proj-1", "r1", "a2"],
        queryFn: () => Promise.reject(new Error("rep err")),
      })
      .catch(() => {});
    await errAttQc
      .fetchQuery({
        queryKey: ["engine-products", "proj-1", "r1", "a2", null],
        queryFn: () => Promise.reject(new Error("prod err")),
      })
      .catch(() => {});
    assert.ok(renderWithQuery(<EngineProducts project="proj-1" run={baseRun} />, errAttQc).includes("prod err"));
    assert.ok(
      renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="events" />, errAttQc).includes(
        "evt err",
      ),
    );
    assert.ok(
      renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="logs" />, errAttQc).includes(
        "log err",
      ),
    );
    assert.ok(
      renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="report" />, errAttQc).includes(
        "rep err",
      ),
    );

    // EngineHistory: empty renders empty state, populated renders links + pagination, error renders notice
    const emptyHistQc = makeQueryClient();
    emptyHistQc.setQueryData(["engine-history", "proj-1", null], { runs: [], next_cursor: null });
    const emptyHistHtml = renderWithQuery(<EngineHistory project="proj-1" />, emptyHistQc);
    assert.ok(emptyHistHtml.includes("Project runs"));
    assert.ok(emptyHistHtml.includes("No native runs yet"));

    qc.setQueryData(["engine-history", "proj-1", null], {
      runs: [baseRun],
      next_cursor: "p2",
    });
    const histHtml = renderWithQuery(<EngineHistory project="proj-1" />, qc);
    assert.ok(histHtml.includes("Project runs"));
    assert.ok(histHtml.includes("/engine?run=r1"));
    assert.ok(histHtml.includes("Next page"));

    const errHistQc = makeQueryClient();
    await errHistQc
      .fetchQuery({
        queryKey: ["engine-history", "proj-1", null],
        queryFn: () => Promise.reject(new Error("hist err")),
      })
      .catch(() => {});
    assert.ok(renderWithQuery(<EngineHistory project="proj-1" />, errHistQc).includes("hist err"));
  } finally {
    env.restore();
  }
});

test("EngineScreen renders form view (capabilities, inline options, CUDA sample) and run detail states", async () => {
  const env = installBrowserEnv("http://localhost:5173/engine");
  try {
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    qc.setQueryData(["engine-runtime"], {
      operations: OPERATIONS,
      native_operations: OPERATIONS,
      runtime_identity: { cuda_sha256: "cuda1", surface_cuda_sha256: "surf1", cudss_sha256: "cudss1" },
    });
    qc.setQueryData<{ resources: Resource[] }>(["engine-inputs", "proj-1"], {
      resources: [
        {
          id: "res-1",
          project_id: "proj-1",
          name: "scroll-ct.npy",
          kind: "ct",
          status: "AVAILABLE",
          tags: [],
          created_by: "dev",
          created_at: "2026-01-01",
          updated_at: "2026-01-01",
          latest_revision_id: "rev-1",
          latest_revision_no: 3,
          verification_scope: null,
        },
      ],
    });
    qc.setQueryData(["engine-capabilities"], {
      engine: {
        cuda_probe_matches: true,
        surface_cuda_authorized: true,
        surface_cuda_probe_matches: true,
        cudss_authorized: true,
        worker_status: "ONLINE",
        inference_authorized: true,
        inference_cuda_authorized: true,
        online_fetch_authorized: true,
      },
    });
    qc.setQueryData(["engine-history", "proj-1", null], {
      runs: [
        {
          run_id: "r-live",
          attempt_id: "a-live",
          operation: "run",
          command: "sprezzatura run",
          status: "RUNNING",
          binary_sha256: "bin1",
        },
        {
          run_id: "r-prev",
          attempt_id: "a-prev",
          operation: "extract-sheet",
          command: "sprezzatura extract-sheet",
          status: "PAUSED",
          binary_sha256: "bin1",
        },
      ],
      next_cursor: null,
    });
    qc.setQueryData(["engine-events-monitor", "proj-1", "r-live", "a-live", 0], {
      attempt_id: "a-live",
      status: "RUNNING",
      terminal: false,
      events: [{ event: "progress", stage: "field", done: 136, total: 200, elapsed_s: 20 }],
      next_cursor: 1,
      diagnostic: null,
    });
    qc.setQueryData(["engine-report", "proj-1", "r-live", "a-live"], {
      attempt_id: "a-live",
      status: "RUNNING",
      terminal: false,
      event_count: 1,
      stages: ["prepare", "field", "mesh"],
      counts_by_level: {},
      warnings: [],
      errors: [],
      elapsed_s: 20,
      exit_code: null,
      diagnostic: null,
    });

    // Simple mode (default): guided launcher with workflow cards, auto-bound filename, options, and status column
    setStudioView("simple");
    const simpleHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(simpleHtml.includes("Run a workflow"));
    assert.ok(simpleHtml.includes("Import an asset"));
    assert.ok(simpleHtml.includes("1. Workflow"));
    assert.ok(simpleHtml.includes("Full CT workflow"));
    assert.ok(simpleHtml.includes("Extract sheet"));
    assert.ok(simpleHtml.includes("System check"));
    assert.ok(simpleHtml.includes("2. Project inputs"));
    assert.ok(simpleHtml.includes("scroll-ct.npy · v3"));
    assert.ok(simpleHtml.includes("Bound as"));
    assert.ok(simpleHtml.includes("ct.npy"));
    assert.ok(simpleHtml.includes("3. Options"));
    assert.ok(simpleHtml.includes("Stop after stage"));
    assert.ok(simpleHtml.includes("Compute mode"));
    assert.ok(simpleHtml.includes("Inspect generated JSON"));
    assert.ok(simpleHtml.includes("Latest run"));
    assert.ok(simpleHtml.includes("Stage · field"));
    assert.ok(simpleHtml.includes("136 / 200 · 68%"));
    assert.ok(simpleHtml.includes("Recent runs"));
    assert.ok(!simpleHtml.includes("<textarea"));

    // Simple mode for System check (zero-input preset) & empty history state
    const simpleDemoQc = makeQueryClient();
    simpleDemoQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    simpleDemoQc.setQueryData(["engine-runtime"], { operations: OPERATIONS, native_operations: OPERATIONS });
    simpleDemoQc.setQueryData(["engine-inputs", "proj-1"], { resources: [] });
    simpleDemoQc.setQueryData(["engine-history", "proj-1", null], { runs: [], next_cursor: null });
    const simpleDemoHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen initialOperation="demo" />
      </ProjectProvider>,
      simpleDemoQc,
    );
    assert.ok(simpleDemoHtml.includes("No project input revisions required"));
    assert.ok(simpleDemoHtml.includes("No native runs yet"));

    // Expert mode: full JSON editor prefilled with starter template, sample buttons, inline options
    setStudioView("expert");
    const formHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(formHtml.includes("Run a workflow"));
    assert.ok(formHtml.includes("Import an asset"));
    assert.ok(formHtml.includes("scroll-ct.npy · v3"));
    assert.ok(formHtml.includes("Recipe JSON"));
    assert.ok(formHtml.includes("sprezzatura-native-v1"));
    assert.ok(formHtml.includes("Load synthetic CT example"));
    assert.ok(formHtml.includes("Inline CT options"));
    assert.ok(formHtml.includes("Load CUDA field example"));
    assert.ok(formHtml.includes("Stop after stage"));
    assert.ok(formHtml.includes("Latest sweep fields to keep"));
    assert.ok(formHtml.includes("Queue native run"));

    // Additional operation-specific UI sections: scroll run, fetch-zarr, extract-sheet, wfrows, provider op
    const extraOps: EngineOperation[] = [
      ...OPERATIONS,
      {
        invocation: "fetch-zarr",
        summary: "Fetch remote zarr",
        budget: null,
        stages: false,
        resume: false,
        resume_stages: false,
        keep_sweeps: false,
        verify: false,
      },
      {
        invocation: "extract-sheet",
        summary: "Extract surface sheet",
        budget: null,
        stages: false,
        resume: false,
        resume_stages: false,
        keep_sweeps: false,
        verify: false,
      },
      {
        invocation: "wfrows",
        summary: "Run WFROWS session",
        budget: null,
        stages: false,
        resume: false,
        resume_stages: false,
        keep_sweeps: false,
        verify: false,
      },
    ];
    qc.setQueryData(["engine-runtime"], {
      operations: extraOps,
      native_operations: extraOps,
      runtime_identity: { cuda_sha256: "cuda1", surface_cuda_sha256: "surf1", cudss_sha256: "cudss1" },
    });
    qc.setQueryData(["engine-wfrows-runs", "proj-1"], {
      runs: [
        {
          run_id: "wf-1",
          attempt_id: "a1",
          operation: "wfrows",
          command: "sprezzatura wfrows",
          status: "SUCCEEDED",
          binary_sha256: "b1",
        },
      ],
      next_cursor: null,
    });

    const scrollHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen initialOperation="scroll run" />
      </ProjectProvider>,
      qc,
    );
    assert.ok(scrollHtml.includes("source.json"));
    assert.ok(scrollHtml.includes("Input fields: ct.npy, fibres.afv"));

    const fetchZarrHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen initialOperation="fetch-zarr" />
      </ProjectProvider>,
      qc,
    );
    assert.ok(fetchZarrHtml.includes("or set online to true"));

    const extractHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen initialOperation="extract-sheet" />
      </ProjectProvider>,
      qc,
    );
    assert.ok(extractHtml.includes("GPU surface plugin: authorized"));
    assert.ok(extractHtml.includes("cuDSS: authorized"));
    assert.ok(extractHtml.includes("Remote Zarr: authorized"));
    assert.ok(extractHtml.includes("Runtime verification"));
    assert.ok(extractHtml.includes("GPU surface plugin SHA-256 · surf1"));
    assert.ok(extractHtml.includes("cuDSS plugin SHA-256 · cudss1"));
    assert.ok(!extractHtml.includes("authorized (surf1)"));

    const wfrowsHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen initialOperation="wfrows" />
      </ProjectProvider>,
      qc,
    );
    assert.ok(wfrowsHtml.includes("Completed WFROWS sessions"));
    assert.ok(wfrowsHtml.includes("wfrows:wf-1"));

    const inferOkHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen initialOperation="infer" />
      </ProjectProvider>,
      qc,
    );
    assert.ok(inferOkHtml.includes("CPU and CUDA requests are authorized"));

    const demoHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen initialOperation="demo" />
      </ProjectProvider>,
      qc,
    );
    assert.ok(demoHtml.includes("No input revisions required"));

    // Disabled capabilities branches
    qc.setQueryData(["engine-capabilities"], {
      engine: {
        cuda_probe_matches: false,
        surface_cuda_authorized: false,
        surface_cuda_probe_matches: false,
        cudss_authorized: false,
        worker_status: "OFFLINE",
        inference_authorized: false,
        inference_cuda_authorized: false,
        online_fetch_authorized: false,
      },
    });
    assert.ok(
      renderWithQuery(
        <ProjectProvider>
          <EngineScreen initialOperation="infer" />
        </ProjectProvider>,
        qc,
      ).includes("no matching authorized provider"),
    );
    const extractDisabled = renderWithQuery(
      <ProjectProvider>
        <EngineScreen initialOperation="extract-sheet" />
      </ProjectProvider>,
      qc,
    );
    assert.ok(extractDisabled.includes("GPU surface plugin: disabled"));
    assert.ok(extractDisabled.includes("Remote Zarr: cache-only"));
    assert.ok(
      renderWithQuery(
        <ProjectProvider>
          <EngineScreen initialOperation="fetch-zarr" />
        </ProjectProvider>,
        qc,
      ).includes("Online fetch is disabled"),
    );

    // Loading operations state & error banners (runtime, resources, run)
    const loadingQc = makeQueryClient();
    loadingQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    assert.ok(
      renderWithQuery(
        <ProjectProvider>
          <EngineScreen />
        </ProjectProvider>,
        loadingQc,
      ).includes("Loading operations"),
    );

    const errFormQc = makeQueryClient();
    errFormQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    await errFormQc
      .fetchQuery({ queryKey: ["engine-runtime"], queryFn: () => Promise.reject(new Error("runtime err")) })
      .catch(() => {});
    await errFormQc
      .fetchQuery({ queryKey: ["engine-inputs", "proj-1"], queryFn: () => Promise.reject(new Error("inputs err")) })
      .catch(() => {});
    const errFormHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      errFormQc,
    );
    assert.ok(errFormHtml.includes("runtime err"));
    assert.ok(errFormHtml.includes("inputs err"));

    env.setUrl("http://localhost:5173/engine?run=run-missing");
    const errRunQc = makeQueryClient();
    errRunQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    await errRunQc
      .fetchQuery({
        queryKey: ["engine", "proj-1", "run-missing"],
        queryFn: () => Promise.reject(new Error("run err")),
      })
      .catch(() => {});
    const errRunHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      errRunQc,
    );
    assert.ok(errRunHtml.includes("run err"));
    assert.equal(errRunHtml.match(/role="alert"/g)?.length, 1);
    assert.equal(errRunHtml.match(/>Retry</g)?.length, 1);

    // Run detail view: RUNNING shows Request stop and hides Resume, Verify, and continuation options
    env.setUrl("http://localhost:5173/engine?run=run-42");
    qc.setQueryData<EngineRun>(["engine", "proj-1", "run-42"], {
      run_id: "run-42",
      attempt_id: "att-1",
      operation: "run",
      command: "sprezzatura run",
      status: "RUNNING",
      result: { converged: true },
      manifest_sha256: "man-sha",
      products: { "mesh.obj": "sha-1" },
      binary_sha256: "bin-sha",
      cuda_sha256: "cuda-sha",
      surface_cuda_sha256: "surf-sha",
      cudss_sha256: "cudss-sha",
    });
    const runningHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(runningHtml.includes("Engine run"));
    assert.ok(runningHtml.includes("Runtime verification"));
    assert.ok(runningHtml.includes("Copy hashes"));
    assert.ok(runningHtml.includes("Engine SHA-256 · bin-sha"));
    assert.ok(runningHtml.includes("CUDA field plugin SHA-256 · cuda-sha"));
    assert.ok(runningHtml.includes("GPU surface plugin SHA-256 · surf-sha"));
    assert.ok(runningHtml.includes("cuDSS plugin SHA-256 · cudss-sha"));
    assert.ok(runningHtml.includes("Verified result JSON"));
    assert.ok(runningHtml.includes("Request stop"));
    assert.ok(!runningHtml.includes("Continue or verify run"));
    assert.ok(!runningHtml.includes("Resume and verify options"));
    assert.ok(!runningHtml.includes(">Resume<"));
    assert.ok(!runningHtml.includes(">Verify<"));

    // PAUSED resumable run renders exactly one Resume, one Verify, and one collapsible options disclosure
    qc.setQueryData<EngineRun>(["engine", "proj-1", "run-42"], {
      run_id: "run-42",
      attempt_id: "att-1",
      operation: "run",
      command: "sprezzatura run",
      status: "PAUSED",
      manifest_sha256: "man-sha",
      products: { "mesh.obj": "sha-1" },
      binary_sha256: "bin-sha",
    });
    const pausedHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(!pausedHtml.includes("Request stop"));
    assert.ok(!pausedHtml.includes("Continue or verify run"));
    assert.equal(pausedHtml.match(/>Resume</g)?.length, 1);
    assert.equal(pausedHtml.match(/>Verify</g)?.length, 1);
    assert.equal(pausedHtml.match(/Resume and verify options/g)?.length, 1);
    assert.ok(pausedHtml.includes("Stop after stage"));
    assert.ok(pausedHtml.includes("Absolute iteration or sweep budget (optional)"));
    assert.ok(pausedHtml.includes("Latest sweep fields to keep (blank keeps all)"));
    assert.ok(pausedHtml.includes("Verification chunk (optional)"));

    // Viewer role hides all lifecycle buttons and continuation option inputs on /engine?run=<id>
    const viewerQc = makeQueryClient();
    viewerQc.setQueryData(["projects", "dev"], { projects: [{ ...PROJECT, role: "viewer" }] });
    viewerQc.setQueryData(["engine-runtime"], { operations: OPERATIONS, native_operations: OPERATIONS });
    viewerQc.setQueryData<EngineRun>(["engine", "proj-1", "run-42"], {
      run_id: "run-42",
      attempt_id: "att-1",
      operation: "run",
      command: "sprezzatura run",
      status: "PAUSED",
      manifest_sha256: "man-sha",
      binary_sha256: "bin-sha",
    });
    const viewerPausedHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      viewerQc,
    );
    assert.ok(!viewerPausedHtml.includes(">Resume<"));
    assert.ok(!viewerPausedHtml.includes(">Verify<"));
    assert.ok(!viewerPausedHtml.includes("Request stop"));
    assert.ok(!viewerPausedHtml.includes("Resume and verify options"));

    // FAILED run with diagnostic
    qc.setQueryData<EngineRun>(["engine", "proj-1", "run-42"], {
      run_id: "run-42",
      attempt_id: "att-2",
      operation: "run",
      command: "sprezzatura run",
      status: "FAILED",
      diagnostic: { category: "input", field: "ct", hint: "shape mismatch" },
      binary_sha256: "bin-sha",
    });
    const failedDiagHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(failedDiagHtml.includes("ct: shape mismatch"));

    // FAILED run without diagnostic
    qc.setQueryData<EngineRun>(["engine", "proj-1", "run-42"], {
      run_id: "run-42",
      attempt_id: "att-3",
      operation: "run",
      command: "sprezzatura run",
      status: "FAILED",
      binary_sha256: "bin-sha",
    });
    const failedGenericHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(failedGenericHtml.includes("Check the input revisions and recipe"));
  } finally {
    env.restore();
  }
});

test("NativeRunsScreen and filterNativeRuns render loading, populated, paginated, empty, and error states", () => {
  const sampleRuns: EngineRunSummary[] = [
    {
      run_id: "eng_01j9k2m4",
      attempt_id: "att-1",
      operation: "run",
      command: "run",
      status: "RUNNING",
      submitted_at: "2026-11-09T14:20:00Z",
    },
    {
      run_id: "eng_01j9k1p8",
      attempt_id: "att-2",
      operation: "extract-sheet",
      command: "extract-sheet",
      status: "SUCCEEDED",
      submitted_at: "2026-11-09T14:05:00Z",
    },
    {
      run_id: "eng_01j9j4c9",
      status: "INVALID_RECEIPT",
      submitted_at: "2026-11-08T17:48:00Z",
    },
  ];

  // All 11 native statuses + "All states" appear in the filter dropdown, with Completed -> SUCCEEDED.
  assert.equal(NATIVE_STATUS_OPTIONS.length, 12);
  assert.deepEqual(
    NATIVE_STATUS_OPTIONS.find((opt) => opt.label === "Completed"),
    { value: "SUCCEEDED", label: "Completed" },
  );
  for (const requiredStatus of [
    "QUEUED",
    "RUNNING",
    "STOP_REQUESTED",
    "SUCCEEDED",
    "PAUSED",
    "STOPPED",
    "FAILED",
    "AUDIT_FAILED",
    "REJECTED",
    "RECONCILIATION_REQUIRED",
    "INVALID_RECEIPT",
  ]) {
    assert.ok(
      NATIVE_STATUS_OPTIONS.some((opt) => opt.value === requiredStatus),
      `missing status option ${requiredStatus}`,
    );
  }

  assert.equal(filterNativeRuns(sampleRuns, "", "").length, 3);
  assert.deepEqual(
    filterNativeRuns(sampleRuns, "SUCCEEDED", "").map((r) => r.run_id),
    ["eng_01j9k1p8"],
  );
  assert.deepEqual(
    filterNativeRuns(sampleRuns, "", "extract").map((r) => r.run_id),
    ["eng_01j9k1p8"],
  );
  assert.deepEqual(
    filterNativeRuns(sampleRuns, "", "j9k2m4").map((r) => r.run_id),
    ["eng_01j9k2m4"],
  );
  assert.deepEqual(filterNativeRuns(sampleRuns, "FAILED", ""), []);

  const refNow = new Date("2026-11-09T14:22:00Z");
  assert.ok(formatSubmittedAt("2026-11-09T14:20:00Z", refNow).startsWith("2 min ago · "));
  assert.ok(formatSubmittedAt("2026-11-09T13:15:00Z", refNow).startsWith("1 hr ago · "));
  assert.equal(formatSubmittedAt(undefined, refNow), "—");

  const env = installBrowserEnv("http://localhost:5173/runs");
  try {
    // Loading state
    const loadingQc = makeQueryClient();
    loadingQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    const loadingHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunsScreen />
      </ProjectProvider>,
      loadingQc,
    );
    assert.ok(loadingHtml.includes("Loading runs"));
    assert.ok(loadingHtml.includes("New C++ run"));
    assert.ok(loadingHtml.includes('href="/engine"'));

    // Empty state
    const emptyQc = makeQueryClient();
    emptyQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    emptyQc.setQueryData(["engine-runs", "proj-1", null, "", ""], { runs: [], next_cursor: null });
    const emptyHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunsScreen />
      </ProjectProvider>,
      emptyQc,
    );
    assert.ok(emptyHtml.includes("No native runs yet"));

    // Populated + paginated state
    const popQc = makeQueryClient();
    popQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    popQc.setQueryData(["engine-runs", "proj-1", null, "", ""], { runs: sampleRuns, next_cursor: "cursor-2" });
    const popHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunsScreen />
      </ProjectProvider>,
      popQc,
    );
    assert.ok(popHtml.includes("Sprezzatura · C++"));
    assert.ok(popHtml.includes("Submitted"));
    assert.ok(popHtml.includes("eng_01j9k2m4"));
    assert.ok(popHtml.includes('href="/engine?run=eng_01j9k2m4"'));
    assert.ok(popHtml.includes("extract-sheet"));
    assert.ok(popHtml.includes("Succeeded"));
    assert.ok(popHtml.includes("Invalid receipt"));
    assert.ok(popHtml.includes("bg-sky-400"));
    assert.ok(popHtml.includes("bg-emerald-400"));
    assert.ok(popHtml.includes("bg-rose-500"));
    assert.ok(popHtml.includes("Page 1"));
    assert.ok(popHtml.includes("Next page"));

    // Error state
    const errQc = makeQueryClient();
    errQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    errQc.setQueryDefaults(["engine-runs", "proj-1", null, "", ""], {
      queryFn: () => Promise.reject(new Error("boom")),
    });
    errQc
      .getQueryCache()
      .build(errQc, { queryKey: ["engine-runs", "proj-1", null, "", ""] })
      .setState({
        status: "error",
        error: new Error("runs fetch failed"),
        fetchStatus: "idle",
      });
    const errHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunsScreen />
      </ProjectProvider>,
      errQc,
    );
    assert.ok(errHtml.includes("runs fetch failed"));
  } finally {
    env.restore();
  }
});

test("AttemptHistory renders flat tabs, active attempt highlight, structured report summary, bidirectional pagination, auto-follow, and log download", async () => {
  const env = installBrowserEnv("http://localhost:5173/engine?run=r1");
  const baseRun = {
    run_id: "r1",
    attempt_id: "a2",
    operation: "run",
    command: "run",
    status: "RUNNING",
    binary_sha256: "b".repeat(64),
    products: {},
    submitted_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:05:00Z",
  };
  const qc = makeQueryClient();
  qc.setQueryData(["engine-attempts", "proj-1", "r1", "a2", null], {
    attempts: [
      { attempt_id: "a2", command: "run", submitted_at: "2026-01-01T00:00:00Z" },
      { attempt_id: "a1", command: "run", submitted_at: "2025-12-31T23:00:00Z" },
    ],
    next_cursor: null,
  });
  qc.setQueryData(["engine-events", "proj-1", "r1", "a2", 0], {
    status: "RUNNING",
    terminal: false,
    events: [{ seq: 1, event: "progress", ts: "12:00:01", stage: "field", level: "INFO", done: 2, total: 4 }],
    next_cursor: 10,
  });
  qc.setQueryData(["engine-logs", "proj-1", "r1", "a2", 0, "", "", "", false], {
    status: "RUNNING",
    terminal: false,
    logs: [{ seq: 1, ts: "12:00:00", level: "INFO", component: "solver", message: "step ok" }],
    next_cursor: 10,
  });
  qc.setQueryData(["engine-report", "proj-1", "r1", "a2"], {
    terminal: true,
    elapsed_s: 42.5,
    stages: ["prepare", "field"],
    counts_by_level: { INFO: 12, WARN: 1 },
    warnings: ["high residual on block 3"],
    errors: ["block 4 diverged"],
  });

  try {
    // Active attempt uses aria-pressed="true", flat tabs use role="tablist" with no outer <details>
    const eventsHtml = renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="events" />, qc);
    assert.ok(eventsHtml.includes('role="tablist"'));
    assert.ok(eventsHtml.includes('aria-selected="true"'));
    assert.ok(eventsHtml.includes('aria-pressed="true"'));
    assert.ok(eventsHtml.includes("Previous"));
    assert.ok(eventsHtml.includes("Next events"));
    assert.ok(eventsHtml.includes("Pause output"));
    assert.ok(eventsHtml.includes("Streaming tail · 1 events"));
    assert.ok(!eventsHtml.startsWith("<details"));

    // Logs view exposes Download logs, Pause output, Previous, and Next logs
    const logsHtml = renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="logs" />, qc);
    assert.ok(logsHtml.includes("Download logs"));
    assert.ok(logsHtml.includes("Pause output"));
    assert.ok(logsHtml.includes("Streaming tail · 1 lines"));
    assert.ok(logsHtml.includes("Previous"));
    assert.ok(logsHtml.includes("Next logs"));

    // Structured report summary renders stages, level counts, warnings, errors, and expandable raw JSON
    const reportHtml = renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="report" />, qc);
    assert.ok(reportHtml.includes("Elapsed"));
    assert.ok(reportHtml.includes("prepare"));
    assert.ok(reportHtml.includes("field"));
    assert.ok(reportHtml.includes("INFO: 12"));
    assert.ok(reportHtml.includes("high residual on block 3"));
    assert.ok(reportHtml.includes("block 4 diverged"));
    assert.ok(reportHtml.includes("Raw report JSON"));

    // Pending loading states across all three tabs
    const pendingQc = makeQueryClient();
    assert.ok(
      renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="events" />, pendingQc).includes(
        "Loading events",
      ),
    );
    assert.ok(
      renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="logs" />, pendingQc).includes(
        "Loading structured logs",
      ),
    );
    assert.ok(
      renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="report" />, pendingQc).includes(
        "Loading report",
      ),
    );

    // Empty states for Events and Structured logs (running & terminal)
    const emptyQc = makeQueryClient();
    emptyQc.setQueryData(["engine-events", "proj-1", "r1", "a2", 0], {
      status: "RUNNING",
      terminal: false,
      events: [],
      next_cursor: null,
    });
    emptyQc.setQueryData(["engine-logs", "proj-1", "r1", "a2", 0, "", "", "", false], {
      status: "SUCCEEDED",
      terminal: true,
      logs: [],
      next_cursor: null,
    });
    assert.ok(
      renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="events" />, emptyQc).includes(
        "No events yet",
      ),
    );
    assert.ok(
      renderWithQuery(<AttemptHistory project="proj-1" run={baseRun} initialView="logs" />, emptyQc).includes(
        "No structured logs recorded",
      ),
    );
  } finally {
    env.restore();
  }
});

test("engineHelpers tail buffer, active filter summary, and paginated log export", async () => {
  // appendTailEntries deduplicates by seq and caps at maxItems
  const initial = [
    { seq: 1, event: "log", message: "one" },
    { seq: 2, event: "log", message: "two" },
  ];
  assert.equal(appendTailEntries(initial, []), initial);
  const merged = appendTailEntries(initial, [
    { seq: 2, event: "log", message: "dup" },
    { seq: 3, event: "log", message: "three" },
  ]);
  assert.deepEqual(
    merged.map((e) => e.seq),
    [1, 2, 3],
  );

  // Bounded at LIVE_TAIL_MAX_ITEMS (500)
  const batch600 = Array.from({ length: 600 }, (_, i) => ({ seq: i + 1, event: "log", message: `line ${i + 1}` }));
  const capped = appendTailEntries([], batch600);
  assert.equal(capped.length, LIVE_TAIL_MAX_ITEMS);
  assert.equal(capped[0].seq, 101);
  assert.equal(capped[capped.length - 1].seq, 600);

  // describeActiveLogFilters
  assert.deepEqual(describeActiveLogFilters({ level: "", stage: "  ", component: "", heartbeats: false }), []);
  assert.deepEqual(
    describeActiveLogFilters({ level: "ERROR", stage: " field ", component: "solver", heartbeats: true }),
    ["level=ERROR", "stage=field", "component=solver", "heartbeats=on"],
  );

  // formatStructuredLogLine
  assert.equal(
    formatStructuredLogLine({ event: "log", ts: "12:00:00", level: "WARN", component: "cg", message: "slow" }),
    "[12:00:00] [WARN] [cg] slow",
  );

  // fetchAllAttemptLogs paginates with limit=100 until next_cursor is null
  const requestedCursors: Array<{ cursor: number; limit: number }> = [];
  const progressEvents: Array<{ pagesFetched: number; linesFetched: number }> = [];
  const result = await fetchAllAttemptLogs({
    onProgress: (p) => progressEvents.push(p),
    fetchPage: async (cursor, limit) => {
      requestedCursors.push({ cursor, limit });
      if (cursor === 0) {
        return {
          attempt_id: "a1",
          status: "SUCCEEDED",
          terminal: true,
          logs: [
            { seq: 1, event: "log", message: "first" },
            { seq: 2, event: "log", message: "second" },
          ],
          next_cursor: 2,
          diagnostic: null,
        };
      }
      return {
        attempt_id: "a1",
        status: "SUCCEEDED",
        terminal: true,
        logs: [{ seq: 3, event: "log", message: "third" }],
        next_cursor: null,
        diagnostic: null,
      };
    },
  });
  assert.deepEqual(requestedCursors, [
    { cursor: 0, limit: 100 },
    { cursor: 2, limit: 100 },
  ]);
  assert.deepEqual(progressEvents, [
    { pagesFetched: 1, linesFetched: 2 },
    { pagesFetched: 2, linesFetched: 3 },
  ]);
  assert.deepEqual(result, {
    lines: ["first", "second", "third"],
    pagesFetched: 2,
    truncated: false,
  });

  // Enforces maxPages cap and marks truncated
  const cappedPages = await fetchAllAttemptLogs({
    maxPages: 2,
    fetchPage: async (cursor) => ({
      attempt_id: "a1",
      status: "RUNNING",
      terminal: false,
      logs: [{ seq: cursor + 1, event: "log", message: `m${cursor + 1}` }],
      next_cursor: cursor + 1,
      diagnostic: null,
    }),
  });
  assert.equal(cappedPages.truncated, true);
  assert.equal(cappedPages.pagesFetched, 2);
  assert.deepEqual(cappedPages.lines, ["m1", "m2"]);

  // Enforces maxLines cap and marks truncated
  const cappedLines = await fetchAllAttemptLogs({
    maxLines: 3,
    fetchPage: async () => ({
      attempt_id: "a1",
      status: "SUCCEEDED",
      terminal: true,
      logs: [
        { seq: 1, event: "log", message: "a" },
        { seq: 2, event: "log", message: "b" },
        { seq: 3, event: "log", message: "c" },
        { seq: 4, event: "log", message: "d" },
      ],
      next_cursor: null,
      diagnostic: null,
    }),
  });
  assert.equal(cappedLines.truncated, true);
  assert.deepEqual(cappedLines.lines, ["a", "b", "c"]);

  // Supports AbortSignal cancellation mid-export
  const controller = new AbortController();
  await assert.rejects(
    () =>
      fetchAllAttemptLogs({
        signal: controller.signal,
        fetchPage: async (cursor) => {
          if (cursor === 0) {
            controller.abort();
            return {
              attempt_id: "a1",
              status: "RUNNING",
              terminal: false,
              logs: [{ seq: 1, event: "log", message: "first" }],
              next_cursor: 1,
              diagnostic: null,
            };
          }
          throw new Error("should not fetch page 2 after abort");
        },
      }),
    (err: unknown) => err instanceof Error && err.name === "AbortError",
  );
});

test("appendTailEntries deduplicates entries with null seq using content fallback", () => {
  const first = appendTailEntries(
    [],
    [
      { seq: null, ts: "2026-01-01T00:00:01Z", event: "log", stage: "field", message: "hello" },
      { seq: null, ts: "2026-01-01T00:00:02Z", event: "log", stage: "field", message: "world" },
    ],
  );
  const second = appendTailEntries(first, [
    { seq: null, ts: "2026-01-01T00:00:01Z", event: "log", stage: "field", message: "hello" },
    { seq: null, ts: "2026-01-01T00:00:03Z", event: "log", stage: "mesh", message: "done" },
  ]);
  assert.equal(second.length, 3);
  assert.deepEqual(
    second.map((e) => e.message),
    ["hello", "world", "done"],
  );
});

test("AttemptHistory advances terminal trailing burst and disables Next events at active EOF", async () => {
  const env = installBrowserEnv("http://localhost:5173/engine?run=run-tail");
  const run: EngineRun = {
    run_id: "run-tail",
    attempt_id: "att-1",
    operation: "run",
    command: "sprezzatura run",
    status: "SUCCEEDED",
    binary_sha256: "b".repeat(64),
    products: {},
  };
  let mode: "terminal-burst" | "active-eof" = "terminal-burst";
  const fetchStub = stubFetch((rawUrl) => {
    const url = new URL(String(rawUrl), "http://localhost:5173");
    if (url.pathname.endsWith("/attempts")) {
      return new Response(JSON.stringify({ attempts: [], next_cursor: null }), { status: 200 });
    }
    if (url.pathname.endsWith("/events")) {
      const cursor = url.searchParams.get("cursor") ?? "0";
      if (mode === "terminal-burst") {
        if (cursor === "0") {
          return new Response(
            JSON.stringify({
              attempt_id: "att-1",
              status: "SUCCEEDED",
              terminal: true,
              events: [{ seq: 1, event: "log", message: "first event" }],
              next_cursor: 10,
              diagnostic: null,
            }),
            { status: 200 },
          );
        }
        return new Response(
          JSON.stringify({
            attempt_id: "att-1",
            status: "SUCCEEDED",
            terminal: true,
            events: [{ seq: 2, event: "log", message: "trailing burst event" }],
            next_cursor: null,
            diagnostic: null,
          }),
          { status: 200 },
        );
      }
      return new Response(
        JSON.stringify({
          attempt_id: "att-1",
          status: "RUNNING",
          terminal: false,
          events: [{ seq: 1, event: "log", message: "only event" }],
          next_cursor: 42,
          diagnostic: null,
        }),
        { status: 200 },
      );
    }
    return new Response("{}", { status: 200 });
  });

  try {
    const qc1 = makeQueryClient();
    const mounted1 = await mountWithQuery(<AttemptHistory project="proj-1" run={run} />, qc1);
    try {
      await act(async () => {
        await new Promise((r) => setTimeout(r, 30));
      });
      const text = mounted1.container.textContent ?? "";
      assert.ok(text.includes("first event"), "expected initial event");
      assert.ok(text.includes("trailing burst event"), "expected AttemptHistory to follow terminal next_cursor");
    } finally {
      await mounted1.unmount();
    }

    mode = "active-eof";
    const qc2 = makeQueryClient();
    const mounted2 = await mountWithQuery(<AttemptHistory project="proj-1" run={{ ...run, status: "RUNNING" }} />, qc2);
    try {
      await act(async () => {
        await new Promise((r) => setTimeout(r, 30));
      });
      const buttons: Array<{
        tagName?: string;
        textContent?: string;
        disabled?: boolean;
        childNodes?: unknown[];
        getAttribute?: (name: string) => string | null;
      }> = [];
      const walk = (node: (typeof buttons)[number] | undefined) => {
        if (!node) return;
        if (node.tagName === "BUTTON") buttons.push(node);
        for (const child of node.childNodes ?? []) walk(child as (typeof buttons)[number]);
      };
      walk(mounted2.container as unknown as (typeof buttons)[number]);
      const nextBtn = buttons.find((b) => (b.textContent ?? "").trim() === "Next events");
      assert.ok(nextBtn, "expected Next events button");
      assert.equal(Boolean(nextBtn.disabled || nextBtn.getAttribute?.("disabled") !== null), true);
    } finally {
      await mounted2.unmount();
    }
  } finally {
    fetchStub.restore();
    env.restore();
  }
});

test("computeEngineLaunchBlockers and requiresInputForEngineForm enforce role, worker, provider, and input rules", () => {
  assert.equal(requiresInputForEngineForm({ view: "simple", operation: "run" }), true);
  assert.equal(requiresInputForEngineForm({ view: "simple", operation: "extract-sheet" }), true);
  assert.equal(requiresInputForEngineForm({ view: "simple", operation: "demo", inputFields: [] }), false);
  assert.equal(requiresInputForEngineForm({ view: "expert", operation: "extract-sheet" }), false);
  assert.equal(requiresInputForEngineForm({ view: "expert", operation: "run" }), true);

  const offlineEmpty = computeEngineLaunchBlockers({
    role: "operator",
    workerStatus: "UNKNOWN",
    requiresInput: true,
    noAvailableRevisions: true,
    hasMissingInputSelection: true,
  });
  assert.equal(offlineEmpty.blocked, true);
  assert.equal(offlineEmpty.showImportLink, true);
  assert.equal(
    offlineEmpty.message,
    "Run cannot be queued yet: Engine worker is offline and no project assets are available.",
  );

  const viewerBlocked = computeEngineLaunchBlockers({
    role: "viewer",
    workerStatus: "ONLINE",
    requiresInput: false,
    noAvailableRevisions: true,
    hasMissingInputSelection: false,
  });
  assert.equal(viewerBlocked.blocked, true);
  assert.equal(viewerBlocked.showImportLink, false);
  assert.ok(viewerBlocked.message?.includes("read-only"));

  const demoOnlineEmpty = computeEngineLaunchBlockers({
    role: "operator",
    workerStatus: "ONLINE",
    requiresInput: false,
    noAvailableRevisions: true,
    hasMissingInputSelection: false,
  });
  assert.equal(demoOnlineEmpty.blocked, false);
  assert.equal(demoOnlineEmpty.message, null);

  const missingSelection = computeEngineLaunchBlockers({
    role: "admin",
    workerStatus: "ONLINE",
    requiresInput: true,
    noAvailableRevisions: false,
    hasMissingInputSelection: true,
  });
  assert.equal(missingSelection.blocked, true);
  assert.equal(missingSelection.showImportLink, false);
  assert.ok(missingSelection.message?.includes("select a project input revision"));

  const providerBlocked = computeEngineLaunchBlockers({
    role: "operator",
    workerStatus: "ONLINE",
    providerUnavailable: true,
    requiresInput: false,
    noAvailableRevisions: false,
    hasMissingInputSelection: false,
  });
  assert.equal(providerBlocked.blocked, true);
  assert.ok(providerBlocked.message?.includes("no authorized inference provider"));
});

test("EngineScreen renders mode toggle, hides Compute mode for non-run presets, enforces preflight and viewer guardrails, and exposes Retry in SimpleStatusColumn", () => {
  const env = installBrowserEnv("http://localhost:5173/engine");
  try {
    setStudioView("simple");
    const ops: EngineOperation[] = [
      ...OPERATIONS,
      {
        invocation: "extract-sheet",
        summary: "Extract surface sheet",
        budget: null,
        stages: false,
        resume: false,
        resume_stages: false,
        keep_sweeps: false,
        verify: false,
      },
    ];

    // 1. Offline/UNKNOWN worker + zero assets + 503 history error in Simple mode
    const offlineQc = makeQueryClient();
    offlineQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    offlineQc.setQueryData(["engine-runtime"], { operations: ops, native_operations: ops });
    offlineQc.setQueryData(["engine-inputs", "proj-1"], { resources: [] });
    offlineQc.setQueryData(["engine-capabilities"], { engine: { worker_status: "UNKNOWN" } });
    offlineQc
      .getQueryCache()
      .build(offlineQc, { queryKey: ["engine-history", "proj-1", null] })
      .setState({
        status: "error",
        error: new ApiError(503, "ENGINE_UNAVAILABLE", "Engine worker is unavailable"),
        fetchStatus: "idle",
      });

    const offlineHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      offlineQc,
    );
    assert.ok(offlineHtml.includes('aria-label="Studio view"'));
    assert.ok(offlineHtml.includes("Simple"));
    assert.ok(offlineHtml.includes("Expert"));
    assert.ok(offlineHtml.includes("Worker · UNKNOWN"));
    assert.ok(offlineHtml.includes("Compute mode"));
    assert.ok(
      offlineHtml.includes("Run cannot be queued yet: Engine worker is offline and no project assets are available."),
    );
    assert.match(offlineHtml, /<button[^>]*disabled=""[^>]*>Queue native run<\/button>/);
    assert.ok(offlineHtml.includes("Engine worker is unavailable"));
    assert.ok(offlineHtml.includes(">Retry</button>"));

    // 2. Extract sheet hides Compute mode in Simple mode
    const extractHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen initialOperation="extract-sheet" />
      </ProjectProvider>,
      offlineQc,
    );
    assert.ok(!extractHtml.includes("Compute mode"));
    assert.match(extractHtml, /<button[^>]*disabled=""[^>]*>Queue native run<\/button>/);

    // 3. System check (demo) hides Compute mode and is NOT blocked by zero assets when worker is ONLINE
    const demoOnlineQc = makeQueryClient();
    demoOnlineQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    demoOnlineQc.setQueryData(["engine-runtime"], { operations: ops, native_operations: ops });
    demoOnlineQc.setQueryData(["engine-inputs", "proj-1"], { resources: [] });
    demoOnlineQc.setQueryData(["engine-capabilities"], { engine: { worker_status: "ONLINE" } });
    demoOnlineQc.setQueryData(["engine-history", "proj-1", null], { runs: [], next_cursor: null });

    const demoOnlineHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen initialOperation="demo" />
      </ProjectProvider>,
      demoOnlineQc,
    );
    assert.ok(!demoOnlineHtml.includes("Compute mode"));
    assert.ok(!demoOnlineHtml.includes("Run cannot be queued yet"));
    assert.match(demoOnlineHtml, /<button(?![^>]*\sdisabled="")[^>]*>Queue native run<\/button>/);

    // 4. Viewer role disables Queue native run even on demo with ONLINE worker
    const viewerProject: Project = { ...PROJECT, role: "viewer" };
    const viewerQc = makeQueryClient();
    viewerQc.setQueryData(["projects", "dev"], { projects: [viewerProject] });
    viewerQc.setQueryData(["engine-runtime"], { operations: ops, native_operations: ops });
    viewerQc.setQueryData(["engine-inputs", "proj-1"], { resources: [] });
    viewerQc.setQueryData(["engine-capabilities"], { engine: { worker_status: "ONLINE" } });
    viewerQc.setQueryData(["engine-history", "proj-1", null], { runs: [], next_cursor: null });

    const viewerHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen initialOperation="demo" />
      </ProjectProvider>,
      viewerQc,
    );
    assert.ok(viewerHtml.includes("read-only"));
    assert.match(viewerHtml, /<button[^>]*disabled=""[^>]*>Queue native run<\/button>/);

    // 5. Viewer role on /engine?run=... omits Resume/Verify controls (via NativeRunMonitor) and omits StudioViewToggle
    env.setUrl("http://localhost:5173/engine?run=run-42");
    viewerQc.setQueryData<EngineRun>(["engine", "proj-1", "run-42"], {
      run_id: "run-42",
      attempt_id: "att-1",
      operation: "run",
      command: "sprezzatura run",
      status: "PAUSED",
      manifest_sha256: "man-sha",
      binary_sha256: "bin-sha",
    });
    const viewerRunHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      viewerQc,
    );
    assert.ok(!viewerRunHtml.includes('aria-label="Studio view"'));
    assert.ok(!viewerRunHtml.includes(">Resume</button>"));
    assert.ok(!viewerRunHtml.includes(">Verify</button>"));
  } finally {
    env.restore();
  }
});

test("computeEngineLaunchBlockers distinguishes capabilitiesError, resourcesPending, and resourcesError", () => {
  const capErr = computeEngineLaunchBlockers({
    role: "operator",
    workerStatus: undefined,
    capabilitiesError: true,
    requiresInput: false,
    noAvailableRevisions: false,
    hasMissingInputSelection: false,
  });
  assert.equal(capErr.blocked, true);
  assert.ok(capErr.message?.includes("Engine worker capabilities could not be loaded"));
  assert.ok(!capErr.message?.includes("Engine worker is offline"));

  const resPending = computeEngineLaunchBlockers({
    role: "operator",
    workerStatus: "ONLINE",
    requiresInput: true,
    resourcesPending: true,
    noAvailableRevisions: false,
    hasMissingInputSelection: true,
  });
  assert.equal(resPending.blocked, true);
  assert.ok(resPending.message?.includes("loading project assets"));
  assert.ok(!resPending.message?.includes("select a project input revision"));

  const resErr = computeEngineLaunchBlockers({
    role: "operator",
    workerStatus: "ONLINE",
    requiresInput: true,
    resourcesError: true,
    noAvailableRevisions: false,
    hasMissingInputSelection: true,
  });
  assert.equal(resErr.blocked, true);
  assert.ok(resErr.message?.includes("project assets could not be loaded"));
  assert.equal(resErr.showImportLink, false);
});

test("EngineScreen shows Retry on capabilities error and syncs recipe/preset across Simple and Expert switches", async () => {
  const env = installBrowserEnv("http://localhost:5173/engine");
  try {
    setStudioView("simple");
    const ops: EngineOperation[] = [
      ...OPERATIONS,
      {
        invocation: "scroll run",
        summary: "Full scroll run",
        budget: null,
        stages: false,
        resume: false,
        resume_stages: false,
        keep_sweeps: false,
        verify: false,
      },
    ];
    const capErrQc = makeQueryClient();
    capErrQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    capErrQc.setQueryData(["engine-runtime"], { operations: ops, native_operations: ops });
    capErrQc.setQueryData(["engine-inputs", "proj-1"], { resources: [] });
    capErrQc.setQueryData(["engine-history", "proj-1", null], { runs: [], next_cursor: null });
    capErrQc
      .getQueryCache()
      .build(capErrQc, { queryKey: ["engine-capabilities"] })
      .setState({
        status: "error",
        error: new ApiError(503, "CAPABILITIES_DOWN", "Capabilities endpoint failed"),
        fetchStatus: "idle",
      });
    const capErrHtml = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      capErrQc,
    );
    assert.ok(capErrHtml.includes("Studio service is temporarily unavailable"));
    assert.ok(capErrHtml.includes(">Retry</button>"));
    assert.ok(capErrHtml.includes("Engine worker capabilities could not be loaded"));
    assert.ok(!capErrHtml.includes("Engine worker is offline"));

    // Simple -> Expert preserves CUDA recipe; Expert -> Simple resets non-preset operation to run
    const fetchStub = stubFetch((rawUrl) => {
      const url = String(rawUrl);
      if (url.includes("/operations")) {
        return new Response(JSON.stringify({ operations: ops, native_operations: ops }), { status: 200 });
      }
      if (url.includes("/capabilities")) {
        return new Response(JSON.stringify({ engine: { worker_status: "ONLINE", cuda_probe_matches: true } }), {
          status: 200,
        });
      }
      if (url.includes("/resources")) {
        return new Response(JSON.stringify({ resources: [], next_cursor: null }), { status: 200 });
      }
      if (url.includes("/engine/runs")) {
        return new Response(JSON.stringify({ runs: [], next_cursor: null }), { status: 200 });
      }
      if (url.includes("/projects")) {
        return new Response(JSON.stringify({ projects: [PROJECT] }), { status: 200 });
      }
      return new Response("{}", { status: 200 });
    });
    try {
      const cudaQc = makeQueryClient();
      cudaQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
      cudaQc.setQueryData(["engine-runtime"], { operations: ops, native_operations: ops });
      cudaQc.setQueryData(["engine-inputs", "proj-1"], { resources: [] });
      cudaQc.setQueryData(["engine-history", "proj-1", null], { runs: [], next_cursor: null });
      cudaQc.setQueryData(["engine-capabilities"], {
        engine: { worker_status: "ONLINE", cuda_probe_matches: true },
      });

      const mounted = await mountWithQuery(
        <ProjectProvider>
          <EngineScreen />
        </ProjectProvider>,
        cudaQc,
      );
      try {
        await act(async () => {
          setStudioView("expert");
          await new Promise((r) => setTimeout(r, 20));
        });
        const textareas: Array<{ tagName?: string; value?: string; childNodes?: unknown[] }> = [];
        const walk = (n: { tagName?: string; value?: string; childNodes?: unknown[] } | undefined) => {
          if (!n) return;
          if (n.tagName === "TEXTAREA") textareas.push(n);
          for (const c of n.childNodes ?? []) walk(c as { tagName?: string; value?: string; childNodes?: unknown[] });
        };
        walk(mounted.container as unknown as { tagName?: string; value?: string; childNodes?: unknown[] });
        assert.ok(textareas.length >= 1, "expected recipe textarea in Expert mode");
        assert.ok(
          (textareas[0].value ?? "").includes("cuda") || (textareas[0].value ?? "").includes("gpu"),
          `expected CUDA recipe preserved in Expert mode, got: ${textareas[0].value}`,
        );
      } finally {
        await mounted.unmount();
      }

      setStudioView("expert");
      const scrollQc = makeQueryClient();
      scrollQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
      scrollQc.setQueryData(["engine-runtime"], { operations: ops, native_operations: ops });
      scrollQc.setQueryData(["engine-inputs", "proj-1"], { resources: [] });
      scrollQc.setQueryData(["engine-history", "proj-1", null], { runs: [], next_cursor: null });
      scrollQc.setQueryData(["engine-capabilities"], {
        engine: { worker_status: "ONLINE", cuda_probe_matches: true },
      });
      const mountedScroll = await mountWithQuery(
        <ProjectProvider>
          <EngineScreen initialOperation="scroll run" />
        </ProjectProvider>,
        scrollQc,
      );
      try {
        await act(async () => {
          setStudioView("simple");
          await new Promise((r) => setTimeout(r, 20));
        });
        const text = mountedScroll.container.textContent ?? "";
        assert.ok(
          text.includes("Compute mode"),
          `expected Expert->Simple from scroll run to reset to run preset, got: ${text.slice(0, 300)}`,
        );
      } finally {
        await mountedScroll.unmount();
      }
    } finally {
      fetchStub.restore();
    }
  } finally {
    setStudioView("simple");
    env.restore();
  }
});
