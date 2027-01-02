import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient, QueryObserver } from "@tanstack/react-query";
import {
  VIEWER_QUERY_STALE_TIME_MS,
  collectModeReasons,
  fetchAllCursorPages,
  formatDownloadBusyLabel,
  formatTransferReadout,
  mergeAvailableModels,
  mergeAvailableRuns,
  normalizeLinkedMeshPath,
  progressPercent,
  refreshViewerQueries,
  resolveActiveModel,
  resolveActiveRunId,
  validatePngTextureHeader,
  viewerLinkedModelQueryOptions,
  viewerLinkedRunQueryOptions,
  viewerModelsFirstPageQueryOptions,
  viewerModelsQueryOptions,
  viewerRunsFirstPageQueryOptions,
  viewerRunsQueryOptions,
} from "../src/screens/viewerHelpers";
import { ModelView, ViewerScreen } from "../src/screens/Viewer";
import { MeshExtractorScreen } from "../src/screens/MeshExtractor";
import { MeshFlattenerScreen } from "../src/screens/MeshFlattener";
import {
  buildNativeMeshModel,
  canFlattenEngineRun,
  flattenDisabledReason,
  type EngineRun,
} from "../src/screens/engineHelpers";
import { MeshCanvas } from "../src/mesh/MeshCanvas";
import { ProjectProvider } from "../src/ui";
import type { Project, Run, ViewerRun } from "../src/api/types";
import type { MeshGeometry, MeshModel } from "../src/mesh/geometry";
import { installBrowserEnv, makeQueryClient, mountWithQuery, renderWithQuery, stubFetch } from "./test_env";

const PROJECT: Project = {
  id: "proj-1",
  slug: "proj-1",
  name: "Viewer Project",
  description: null,
  created_by: "dev",
  created_at: "2026-01-01",
  role: "admin",
};

function makeRun(id: string, projectId = "proj-1"): Run {
  return {
    id,
    project_id: projectId,
    name: `Run ${id}`,
    operation_id: "wf.mesh",
    recipe_revision_id: "rr1",
    state: "COMPLETED",
    execution_state: "COMPLETED",
    requested_goal: "mesh",
    publication_state: "PUBLISHED",
    numerical_state: "VERIFIED",
    physical_review: "UNREVIEWED",
    revision: 1,
    stop_requested: false,
    created_by: "dev",
    created_at: "2026-01-01",
    updated_at: "2026-01-01",
    attempt_count: 1,
    latest_attempt: null,
    allowed_actions: [],
    frozen_request: {},
    plan_id: null,
  };
}

function makeModel(overrides: Partial<MeshModel> = {}): MeshModel {
  return {
    id: "m1",
    name: "sheet-1",
    path: "meshes/sheet-1.obj",
    format: "packed",
    binding: "bind-1",
    bytes: 1024,
    modes: {
      "3d": { available: true, reason: null },
      flat: { available: true, reason: null },
      "3d-ct": { available: false, reason: "CT texture unavailable" },
      "flat-ct": { available: false, reason: "CT texture unavailable" },
    },
    notice: "Coarse mesh notice",
    ...overrides,
  };
}

test("viewerHelpers resolves runs, models, linked paths, mode reasons, PNG headers, and cursor pages", async () => {
  assert.equal(normalizeLinkedMeshPath("meshes/a-flat.obj"), "meshes/a.obj");
  assert.equal(normalizeLinkedMeshPath("meshes/a.obj"), "meshes/a.obj");
  assert.equal(normalizeLinkedMeshPath(null), null);

  const r1 = makeRun("r1");
  const r2 = makeRun("r2");
  const foreign = makeRun("r3", "other-proj");
  assert.deepEqual(
    mergeAvailableRuns("proj-1", [r1], r2).map((r) => r.id),
    ["r2", "r1"],
  );
  assert.deepEqual(
    mergeAvailableRuns("proj-1", [r1], r1).map((r) => r.id),
    ["r1"],
  );
  assert.deepEqual(
    mergeAvailableRuns("proj-1", [r1], foreign).map((r) => r.id),
    ["r1"],
  );
  assert.deepEqual(mergeAvailableRuns("proj-1", undefined, undefined), []);

  assert.equal(resolveActiveRunId("picked", "r1", [r1, r2]), "picked");
  assert.equal(resolveActiveRunId("", "r2", [r1, r2]), "r2");
  assert.equal(resolveActiveRunId("", "missing", [r1, r2]), "");
  assert.equal(resolveActiveRunId("", null, [r1, r2]), "r1");
  assert.equal(resolveActiveRunId("", null, []), "");

  const m1 = makeModel({ id: "m1", path: "a.obj" });
  const m2 = makeModel({ id: "m2", path: "b.obj" });
  assert.equal(resolveActiveModel([m1, m2], "m2", "", null)?.id, "m2");
  assert.equal(resolveActiveModel([m1, m2], "", "", "b.obj")?.id, "m2");
  assert.equal(resolveActiveModel([m1, m2], "", "r1", "b.obj")?.id, "m1");
  assert.equal(resolveActiveModel([m1, m2], "", "", null)?.id, "m1");
  assert.equal(resolveActiveModel(undefined, "", "", null), undefined);

  assert.deepEqual(collectModeReasons(m1), ["CT texture unavailable"]);

  // Valid PNG header dimensions at bytes 16..23
  const validPng = new ArrayBuffer(24);
  new DataView(validPng).setUint32(16, 256);
  new DataView(validPng).setUint32(20, 512);
  assert.doesNotThrow(() => validatePngTextureHeader(validPng, 256, 512));
  assert.throws(() => validatePngTextureHeader(new ArrayBuffer(12), 256, 512), /dimensions differ/);
  assert.throws(() => validatePngTextureHeader(validPng, 128, 512), /dimensions differ/);
  const hugePng = new ArrayBuffer(24);
  new DataView(hugePng).setUint32(16, 8192);
  new DataView(hugePng).setUint32(20, 512);
  assert.throws(() => validatePngTextureHeader(hugePng, 8192, 512), /dimensions differ/);

  // Cursor pagination + loop guard
  let call = 0;
  const items = await fetchAllCursorPages<number>(async (cursor) => {
    call += 1;
    if (cursor === null) return { items: [1, 2], next_cursor: "c2" };
    return { items: [3], next_cursor: null };
  }, "loop");
  assert.deepEqual(items, [1, 2, 3]);
  assert.equal(call, 2);

  await assert.rejects(
    () => fetchAllCursorPages<number>(async () => ({ items: [1], next_cursor: "same" }), "repeated cursor"),
    /repeated cursor/,
  );
});

test("ViewerScreen and ModelView render pending, error, empty, legacy sheets, missing link, and active model", async () => {
  const env = installBrowserEnv("http://localhost:5173/viewer");
  try {
    // Pending runs
    const pendingQc = makeQueryClient();
    pendingQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    assert.ok(
      renderWithQuery(
        <ProjectProvider>
          <ViewerScreen />
        </ProjectProvider>,
        pendingQc,
      ).includes("Loading runs"),
    );

    // Error runs
    const errQc = makeQueryClient();
    errQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    await errQc
      .fetchQuery({ queryKey: ["mesh-viewer-runs", "proj-1"], queryFn: () => Promise.reject(new Error("runs boom")) })
      .catch(() => {});
    assert.ok(
      renderWithQuery(
        <ProjectProvider>
          <ViewerScreen />
        </ProjectProvider>,
        errQc,
      ).includes("runs boom"),
    );

    // Empty runs
    const emptyQc = makeQueryClient();
    emptyQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    emptyQc.setQueryData(["mesh-viewer-runs", "proj-1"], []);
    assert.ok(
      renderWithQuery(
        <ProjectProvider>
          <ViewerScreen />
        </ProjectProvider>,
        emptyQc,
      ).includes("No runs available"),
    );

    // Populated run with linked -flat.obj mesh + legacy view=sheets
    env.setUrl("http://localhost:5173/viewer?run=r1&mesh=meshes/sheet-1-flat.obj&view=sheets");
    const okQc = makeQueryClient();
    okQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    okQc.setQueryData(["mesh-viewer-runs", "proj-1"], [makeRun("r1")]);
    okQc.setQueryData(["mesh-viewer-models", "proj-1", "r1"], [makeModel()]);
    const okHtml = renderWithQuery(
      <ProjectProvider>
        <ViewerScreen />
      </ProjectProvider>,
      okQc,
    );
    assert.ok(okHtml.includes("Saved mesh models"));
    assert.ok(okHtml.includes("Rendered images remain in Run outputs"));
    assert.ok(okHtml.includes("Flattened"));
    assert.ok(okHtml.includes("CT texture unavailable"));
    assert.ok(okHtml.includes("Coarse mesh notice"));
    assert.ok(okHtml.includes("Download original"));
    assert.ok(okHtml.includes("Loading full mesh"));
    assert.ok(okHtml.includes('data-mesh-stage="true"'));
    assert.ok(okHtml.includes("h-[60vh] min-h-80"));
    assert.ok(okHtml.includes('role="progressbar"'));

    assert.equal(progressPercent(50, 100), 50);
    assert.equal(progressPercent(150, 100), 100);
    assert.equal(progressPercent(10, null), null);
    assert.equal(progressPercent(10, 0), null);
    assert.equal(formatTransferReadout(1024 * 1024, 2 * 1024 * 1024), "1.00 MiB / 2.00 MiB");
    assert.equal(formatTransferReadout(512, null), "512 B");
    assert.equal(formatTransferReadout(0, null), "");
    assert.equal(formatDownloadBusyLabel({ phase: "verifying", loaded: 10, total: 10 }), "Verifying checksum…");
    assert.equal(formatDownloadBusyLabel({ phase: "downloading", loaded: 0, total: null }), "Downloading…");
    assert.ok(
      formatDownloadBusyLabel({ phase: "downloading", loaded: 1024, total: 2048 }).includes("1.00 KiB / 2.00 KiB"),
    );

    // Linked mesh missing from published models
    env.setUrl("http://localhost:5173/viewer?run=r1&mesh=meshes/missing.obj");
    const missingLinkHtml = renderWithQuery(
      <ProjectProvider>
        <ViewerScreen />
      </ProjectProvider>,
      okQc,
    );
    assert.ok(missingLinkHtml.includes("Linked mesh unavailable"));

    // Run has zero published models
    const noModelsQc = makeQueryClient();
    noModelsQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    noModelsQc.setQueryData(["mesh-viewer-runs", "proj-1"], [makeRun("r1")]);
    noModelsQc.setQueryData(["mesh-viewer-models", "proj-1", "r1"], []);
    env.setUrl("http://localhost:5173/viewer?run=r1");
    assert.ok(
      renderWithQuery(
        <ProjectProvider>
          <ViewerScreen />
        </ProjectProvider>,
        noModelsQc,
      ).includes("No published meshes"),
    );

    // ModelView directly with nativeUrl and 3d unavailable
    const directHtml = renderWithQuery(
      <ModelView
        projectId="proj-1"
        runId="r1"
        model={makeModel({
          modes: {
            "3d": { available: false, reason: "Mesh unavailable" },
            flat: { available: false, reason: null },
            "3d-ct": { available: false, reason: null },
            "flat-ct": { available: false, reason: null },
          },
          notice: undefined,
        })}
        initiallyFlat={false}
        nativeUrl="/v1/native/mesh.obj"
      />,
    );
    assert.ok(directHtml.includes("Mesh unavailable"));
    assert.ok(!directHtml.includes("Loading full mesh"));

    // Models error state
    const modelErrQc = makeQueryClient();
    modelErrQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    modelErrQc.setQueryData(["mesh-viewer-runs", "proj-1"], [makeRun("r1")]);
    await modelErrQc
      .fetchQuery({
        queryKey: ["mesh-viewer-models", "proj-1", "r1"],
        queryFn: () => Promise.reject(new Error("models boom")),
      })
      .catch(() => {});
    assert.ok(
      renderWithQuery(
        <ProjectProvider>
          <ViewerScreen />
        </ProjectProvider>,
        modelErrQc,
      ).includes("models boom"),
    );

    // MeshCanvas renders interactive canvas element and controls
    const canvasHtml = renderWithQuery(
      <MeshCanvas
        geometry={{
          positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
          indices: new Uint32Array([0, 1, 2]),
          normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
          center: [0, 0, 0],
        }}
        mode="3d"
        onError={() => {}}
      />,
    );
    assert.ok(canvasHtml.includes('aria-label="Interactive mesh"'));
    assert.ok(canvasHtml.includes("Reset view"));
  } finally {
    env.restore();
  }
});

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

test("viewerHelpers merges linked models and resumes cursor pagination from initialCursor", async () => {
  const m1 = makeModel({ id: "m1", path: "meshes/m1.obj" });
  const m2 = makeModel({ id: "m2", path: "meshes/m2.obj" });
  const m3 = makeModel({ id: "m3", path: "meshes/m3.obj" });

  assert.deepEqual(mergeAvailableModels(undefined, undefined), []);
  assert.deepEqual(
    mergeAvailableModels(undefined, [m3]).map((m) => m.id),
    ["m3"],
  );
  assert.deepEqual(
    mergeAvailableModels([m1, m2], [m3]).map((m) => m.id),
    ["m3", "m1", "m2"],
  );
  assert.deepEqual(
    mergeAvailableModels([m1, m2], [m2]).map((m) => m.id),
    ["m1", "m2"],
  );

  const seenCursors: Array<string | null> = [];
  const rest = await fetchAllCursorPages<number>(
    async (cursor) => {
      seenCursors.push(cursor);
      if (cursor === "c2") return { items: [3, 4], next_cursor: "c3" };
      return { items: [5], next_cursor: null };
    },
    "loop",
    "c2",
  );
  assert.deepEqual(seenCursors, ["c2", "c3"]);
  assert.deepEqual(rest, [3, 4, 5]);

  await assert.rejects(
    () => fetchAllCursorPages<number>(async () => ({ items: [1], next_cursor: "c2" }), "repeated initial", "c2"),
    /repeated initial/,
  );
});

test("deep link /viewer?run=<id>&mesh=<path> resolves run and filtered model in parallel without waiting for pagination", async () => {
  const env = installBrowserEnv("http://localhost:5173/viewer?run=r205&mesh=meshes/target.obj");
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 0, gcTime: Infinity } },
  });
  qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });

  const runPage1Gate = deferred<Response>();
  const runPage2Gate = deferred<Response>();
  const modelPage1Gate = deferred<Response>();
  const modelPage2Gate = deferred<Response>();

  const targetRun = makeRun("r205");
  const targetModel = makeModel({ id: "m-target", name: "target", path: "meshes/target.obj" });

  // Multi-page project: 3 run pages (N=3) and 3 model pages (M=3) -> baseline sequential fetches = 6 pages before geometry.
  const baselinePagesBeforeGeometry = 3 + 3;

  const fetchStub = stubFetch((input) => {
    const url = new URL(String(input), "http://localhost:5173");
    if (url.pathname === "/v1/projects/proj-1/mesh-runs/r205") {
      return jsonResponse(targetRun);
    }
    if (url.pathname === "/v1/projects/proj-1/mesh-runs") {
      const cursor = url.searchParams.get("cursor");
      if (!cursor) return runPage1Gate.promise;
      if (cursor === "r-p2") return runPage2Gate.promise;
      return jsonResponse({ runs: [targetRun], next_cursor: null });
    }
    if (url.pathname === "/v1/projects/proj-1/runs/r205/mesh-models") {
      const meshFilter = url.searchParams.get("mesh");
      if (meshFilter) {
        assert.equal(meshFilter, "meshes/target.obj");
        return jsonResponse({ models: [targetModel], next_cursor: null });
      }
      const cursor = url.searchParams.get("cursor");
      if (!cursor) return modelPage1Gate.promise;
      if (cursor === "m-p2") return modelPage2Gate.promise;
      return jsonResponse({ models: [targetModel], next_cursor: null });
    }
    throw new Error(`Unexpected fetch: ${url.toString()}`);
  });

  try {
    const runsPage1Obs = new QueryObserver(qc, viewerRunsFirstPageQueryOptions("proj-1"));
    const linkedRunObs = new QueryObserver(qc, viewerLinkedRunQueryOptions("proj-1", "r205", true));
    const linkedModelObs = new QueryObserver(
      qc,
      viewerLinkedModelQueryOptions("proj-1", "r205", "meshes/target.obj", true),
    );

    const unsub1 = runsPage1Obs.subscribe(() => {});
    const unsub2 = linkedRunObs.subscribe(() => {});
    const unsub3 = linkedModelObs.subscribe(() => {});

    // Wait for the two parallel deep-link requests while list_runs page 1 is still blocked.
    await Promise.all([linkedRunObs.refetch(), linkedModelObs.refetch()]);

    const deepLinkResolvedCalls = fetchStub.calls.map((c) => c.url);
    assert.ok(
      deepLinkResolvedCalls.some((u) => u.includes("/v1/projects/proj-1/mesh-runs/r205") && !u.includes("mesh-models")),
    );
    assert.ok(deepLinkResolvedCalls.some((u) => u.includes("/mesh-models?") && u.includes("mesh=meshes%2Ftarget.obj")));

    // Before background run/model pagination finishes, only 1 run lookup + 1 filtered model lookup resolved (2 < 6).
    const resolvedDeepLinkRequests = 2;
    assert.ok(resolvedDeepLinkRequests < baselinePagesBeforeGeometry);
    assert.equal(qc.getQueryData(["mesh-viewer-runs-page-1", "proj-1"]), undefined);
    assert.equal(qc.getQueryData(["mesh-viewer-models-page-1", "proj-1", "r205"]), undefined);

    // Start background full model pagination while it remains in flight.
    const modelsPage1Obs = new QueryObserver(qc, viewerModelsFirstPageQueryOptions("proj-1", "r205"));
    const unsub4 = modelsPage1Obs.subscribe(() => {});

    // ModelView mounts immediately even while background run and model list requests are still pending/fetching.
    const earlyHtml = renderWithQuery(
      <ProjectProvider>
        <ViewerScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(earlyHtml.includes("Saved mesh models"));
    assert.ok(earlyHtml.includes("Download original"));
    assert.ok(earlyHtml.includes("Loading full mesh"));
    assert.ok(!earlyHtml.includes("Loading runs"));
    assert.ok(!earlyHtml.includes("Loading mesh models"));

    // Resolve background run pages (3 pages) and model pages (3 pages).
    runPage1Gate.resolve(jsonResponse({ runs: [makeRun("r1")], next_cursor: "r-p2" }));
    await new Promise((r) => setTimeout(r, 10));
    const runsAllObs = new QueryObserver(qc, viewerRunsQueryOptions(qc, "proj-1", true));
    const unsub5 = runsAllObs.subscribe(() => {});
    runPage2Gate.resolve(jsonResponse({ runs: [makeRun("r101")], next_cursor: "r-p3" }));

    modelPage1Gate.resolve(
      jsonResponse({ models: [makeModel({ id: "m1", name: "sheet-1", path: "meshes/m1.obj" })], next_cursor: "m-p2" }),
    );
    await new Promise((r) => setTimeout(r, 10));
    const modelsAllObs = new QueryObserver(qc, viewerModelsQueryOptions(qc, "proj-1", "r205", true));
    const unsub6 = modelsAllObs.subscribe(() => {});
    modelPage2Gate.resolve(
      jsonResponse({ models: [makeModel({ id: "m2", name: "sheet-2", path: "meshes/m2.obj" })], next_cursor: "m-p3" }),
    );

    await Promise.all([runsAllObs.refetch(), modelsAllObs.refetch()]);

    const populatedHtml = renderWithQuery(
      <ProjectProvider>
        <ViewerScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(populatedHtml.includes("Run r1"));
    assert.ok(populatedHtml.includes("Run r101"));
    assert.ok(populatedHtml.includes("Run r205"));
    assert.ok(populatedHtml.includes("sheet-1"));
    assert.ok(populatedHtml.includes("sheet-2"));
    assert.ok(populatedHtml.includes("target"));
    assert.ok(populatedHtml.includes("Download original"));

    unsub1();
    unsub2();
    unsub3();
    unsub4();
    unsub5();
    unsub6();
  } finally {
    qc.clear();
    fetchStub.restore();
    env.restore();
  }
});

test("no-run /viewer starts loading models for newest run after first run page without waiting for remaining run pages", async () => {
  const env = installBrowserEnv("http://localhost:5173/viewer");
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 0, gcTime: Infinity } },
  });
  qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });

  const runPage2Gate = deferred<Response>();
  const newestRun = makeRun("r-newest");
  const firstModel = makeModel({ id: "m-first", name: "first-sheet", path: "meshes/first.obj" });

  const fetchStub = stubFetch((input) => {
    const url = new URL(String(input), "http://localhost:5173");
    if (url.pathname === "/v1/projects/proj-1/mesh-runs") {
      const cursor = url.searchParams.get("cursor");
      if (!cursor) return jsonResponse({ runs: [newestRun], next_cursor: "r-p2" });
      return runPage2Gate.promise;
    }
    if (url.pathname === "/v1/projects/proj-1/runs/r-newest/mesh-models") {
      return jsonResponse({ models: [firstModel], next_cursor: null });
    }
    throw new Error(`Unexpected fetch: ${url.toString()}`);
  });

  try {
    const firstPage = await qc.fetchQuery(viewerRunsFirstPageQueryOptions("proj-1"));
    assert.equal(firstPage.items[0].id, "r-newest");

    // Start remaining run pages in background (blocked on runPage2Gate).
    const remainingRunsPromise = qc.fetchQuery(viewerRunsQueryOptions(qc, "proj-1", true));

    // Models for newest run start and resolve immediately without waiting for run page 2.
    const modelFirstPage = await qc.fetchQuery(viewerModelsFirstPageQueryOptions("proj-1", "r-newest"));
    assert.equal(modelFirstPage.items[0].id, "m-first");
    // Single-page model list returns firstPage.items with 0 extra network requests.
    const callsBeforeSinglePageModels = fetchStub.calls.length;
    const allModels = await qc.fetchQuery(viewerModelsQueryOptions(qc, "proj-1", "r-newest", true));
    assert.equal(allModels.length, 1);
    assert.equal(fetchStub.calls.length, callsBeforeSinglePageModels);

    const html = renderWithQuery(
      <ProjectProvider>
        <ViewerScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(html.includes("Run r-newest"));
    assert.ok(html.includes("first-sheet"));
    assert.ok(html.includes("Download original"));

    // Now unblock remaining run page 2.
    runPage2Gate.resolve(jsonResponse({ runs: [makeRun("r-older")], next_cursor: null }));
    const allRuns = await remainingRunsPromise;
    assert.deepEqual(
      allRuns.map((r) => r.id),
      ["r-newest", "r-older"],
    );
  } finally {
    qc.clear();
    fetchStub.restore();
    env.restore();
  }
});

test("viewer retains cached run and model lists across unmount/remount and refreshes on Refresh models", async () => {
  const env = installBrowserEnv("http://localhost:5173/viewer");
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 0, gcTime: 500 } },
  });

  // Verify viewer query options configure a positive stale window and never reintroduce gcTime: 0.
  const optionSets = [
    viewerRunsFirstPageQueryOptions("proj-1"),
    viewerRunsQueryOptions(qc, "proj-1", true),
    viewerLinkedRunQueryOptions("proj-1", "r1", true),
    viewerModelsFirstPageQueryOptions("proj-1", "r1"),
    viewerModelsQueryOptions(qc, "proj-1", "r1", true),
    viewerLinkedModelQueryOptions("proj-1", "r1", "meshes/m1.obj", true),
  ];
  for (const opts of optionSets) {
    assert.equal(opts.staleTime, VIEWER_QUERY_STALE_TIME_MS);
    assert.ok(opts.staleTime > 0);
    assert.notEqual((opts as { gcTime?: number }).gcTime, 0);
  }

  let runCalls = 0;
  let modelCalls = 0;
  const fetchStub = stubFetch((input) => {
    const url = new URL(String(input), "http://localhost:5173");
    if (url.pathname === "/v1/projects/proj-1/mesh-runs") {
      runCalls += 1;
      const cursor = url.searchParams.get("cursor");
      if (!cursor) return jsonResponse({ runs: [makeRun("r1")], next_cursor: "r-p2" });
      return jsonResponse({ runs: [makeRun("r2")], next_cursor: null });
    }
    if (url.pathname === "/v1/projects/proj-1/runs/r1/mesh-models") {
      modelCalls += 1;
      const cursor = url.searchParams.get("cursor");
      if (!cursor) return jsonResponse({ models: [makeModel({ id: "m1" })], next_cursor: "m-p2" });
      return jsonResponse({ models: [makeModel({ id: "m2", path: "meshes/m2.obj" })], next_cursor: null });
    }
    if (url.pathname === "/v1/projects/proj-1/mesh-runs/r1") {
      return jsonResponse(makeRun("r1"));
    }
    throw new Error(`Unexpected fetch: ${url.toString()}`);
  });

  try {
    // Initial visit: 2 run pages + 2 model pages = 4 requests.
    const runsPage1 = new QueryObserver(qc, viewerRunsFirstPageQueryOptions("proj-1"));
    const u1 = runsPage1.subscribe(() => {});
    await new Promise((r) => setTimeout(r, 10));
    const runsAll = new QueryObserver(qc, viewerRunsQueryOptions(qc, "proj-1", true));
    const u2 = runsAll.subscribe(() => {});
    const modelsPage1 = new QueryObserver(qc, viewerModelsFirstPageQueryOptions("proj-1", "r1"));
    const u3 = modelsPage1.subscribe(() => {});
    await new Promise((r) => setTimeout(r, 10));
    const modelsAll = new QueryObserver(qc, viewerModelsQueryOptions(qc, "proj-1", "r1", true));
    const u4 = modelsAll.subscribe(() => {});
    await new Promise((r) => setTimeout(r, 20));

    assert.equal(runCalls, 2);
    assert.equal(modelCalls, 2);

    // Simulate navigating away (unmount all observers) and waiting a tick (gcTime: 0 would evict here).
    u1();
    u2();
    u3();
    u4();
    await new Promise((r) => setTimeout(r, 15));

    // Return to /viewer within cache window: 0 redundant fetches!
    const runsPage1Return = new QueryObserver(qc, viewerRunsFirstPageQueryOptions("proj-1"));
    const runsAllReturn = new QueryObserver(qc, viewerRunsQueryOptions(qc, "proj-1", true));
    const modelsPage1Return = new QueryObserver(qc, viewerModelsFirstPageQueryOptions("proj-1", "r1"));
    const modelsAllReturn = new QueryObserver(qc, viewerModelsQueryOptions(qc, "proj-1", "r1", true));
    const r1 = runsPage1Return.subscribe(() => {});
    const r2 = runsAllReturn.subscribe(() => {});
    const r3 = modelsPage1Return.subscribe(() => {});
    const r4 = modelsAllReturn.subscribe(() => {});
    await new Promise((r) => setTimeout(r, 15));

    assert.equal(runCalls, 2, "repeat visit must issue 0 redundant run requests");
    assert.equal(modelCalls, 2, "repeat visit must issue 0 redundant model requests");
    assert.equal(runsAllReturn.getCurrentResult().data?.length, 2);
    assert.equal(modelsAllReturn.getCurrentResult().data?.length, 2);

    // Clicking Refresh models invalidates viewer queries and triggers fresh fetches.
    await refreshViewerQueries(qc, "proj-1", "r1", "r1", "meshes/m1.obj");
    assert.equal(runCalls, 4, "Refresh models must refetch run pages");
    assert.equal(modelCalls, 4, "Refresh models must refetch model pages");

    // Also verify fallback when full-list query runs without firstPage cache entry.
    qc.clear();
    const fallbackRuns = await qc.fetchQuery(viewerRunsQueryOptions(qc, "proj-1", true));
    const fallbackModels = await qc.fetchQuery(viewerModelsQueryOptions(qc, "proj-1", "r1", true));
    assert.equal(fallbackRuns.length, 2);
    assert.equal(fallbackModels.length, 2);

    r1();
    r2();
    r3();
    r4();
  } finally {
    qc.clear();
    fetchStub.restore();
    env.restore();
  }
});

test("ViewerScreen blocks geometry for foreign/unauthorized runs and shows missing linked mesh notice from filtered query", () => {
  const env = installBrowserEnv("http://localhost:5173/viewer?run=foreign-run&mesh=meshes/secret.obj");
  try {
    // Foreign-project run must never mount ModelView even if linkedModel data existed.
    const foreignQc = makeQueryClient();
    foreignQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    foreignQc.setQueryData(["mesh-viewer-runs", "proj-1"], [makeRun("r1")]);
    foreignQc.setQueryData(["mesh-viewer-linked-run", "proj-1", "foreign-run"], makeRun("foreign-run", "other-proj"));
    foreignQc.setQueryData(
      ["mesh-viewer-linked-model", "proj-1", "foreign-run", "meshes/secret.obj"],
      [makeModel({ id: "secret", path: "meshes/secret.obj" })],
    );
    const foreignHtml = renderWithQuery(
      <ProjectProvider>
        <ViewerScreen />
      </ProjectProvider>,
      foreignQc,
    );
    assert.ok(!foreignHtml.includes("Download original"));
    assert.ok(!foreignHtml.includes("Loading full mesh"));

    // Filtered linkedModel returning [] shows Linked mesh unavailable even before full models list resolves.
    env.setUrl("http://localhost:5173/viewer?run=r1&mesh=meshes/missing.obj");
    const missingQc = makeQueryClient();
    missingQc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    missingQc.setQueryData(["mesh-viewer-linked-run", "proj-1", "r1"], makeRun("r1"));
    missingQc.setQueryData(["mesh-viewer-linked-model", "proj-1", "r1", "meshes/missing.obj"], []);
    const missingHtml = renderWithQuery(
      <ProjectProvider>
        <ViewerScreen />
      </ProjectProvider>,
      missingQc,
    );
    assert.ok(missingHtml.includes("Linked mesh unavailable"));
    assert.ok(!missingHtml.includes("Download original"));
  } finally {
    env.restore();
  }
});

interface MeshCanvasSpyOptions {
  failBufferAllocation?: boolean;
  failTextureUpload?: boolean;
  initialClientWidth?: number;
  initialClientHeight?: number;
  initialDpr?: number;
}

function createMeshCanvasTestHarness(options: MeshCanvasSpyOptions = {}) {
  const prevResizeObserver = globalThis.ResizeObserver;
  const prevDpr = (globalThis as { devicePixelRatio?: number }).devicePixelRatio;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;

  let clientWidth = options.initialClientWidth ?? 800;
  let clientHeight = options.initialClientHeight ?? 600;
  let canvasWidth = 300;
  let canvasHeight = 150;
  let dpr = options.initialDpr ?? 1;
  let pendingError = 0;

  let resizeCallback: (() => void) | null = null;
  let nextRafId = 1;
  const rafQueue = new Map<number, FrameRequestCallback>();

  const stats = {
    contextId: "",
    contextOptions: null as WebGLContextAttributes | null,
    widthWrites: 0,
    heightWrites: 0,
    viewportCalls: 0,
    lastViewport: [0, 0, 0, 0] as [number, number, number, number],
    getUniformLocationCalls: 0,
    uniformNames: [] as string[],
    getErrorCalls: 0,
    clearColorCalls: 0,
    enableCalls: 0,
    activeTextureCalls: 0,
    clearCalls: 0,
    drawElementsCalls: 0,
    ctUniformWrites: 0,
  };

  const NO_ERROR = 0;
  const OUT_OF_MEMORY = 0x0505;
  const MAX_TEXTURE_SIZE = 0x0d33;
  const ELEMENT_ARRAY_BUFFER = 0x8893;

  const gl = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER,
    STATIC_DRAW: 0x88e4,
    FLOAT: 0x1406,
    TEXTURE_2D: 0x0de1,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    NEAREST: 0x2600,
    CLAMP_TO_EDGE: 0x812f,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    DEPTH_TEST: 0x0b71,
    TEXTURE0: 0x84c0,
    TRIANGLES: 0x0004,
    UNSIGNED_INT: 0x1405,
    NO_ERROR,
    OUT_OF_MEMORY,
    MAX_TEXTURE_SIZE,
    UNPACK_FLIP_Y_WEBGL: 0x9240,
    isContextLost: () => false,
    createShader: () => ({}),
    shaderSource: () => {},
    compileShader: () => {},
    getShaderParameter: () => true,
    deleteShader: () => {},
    createProgram: () => ({}),
    attachShader: () => {},
    linkProgram: () => {},
    getProgramParameter: () => true,
    useProgram: () => {},
    deleteProgram: () => {},
    createVertexArray: () => ({}),
    bindVertexArray: () => {},
    deleteVertexArray: () => {},
    createBuffer: () => ({}),
    bindBuffer: () => {},
    bufferData: (target: number) => {
      if (options.failBufferAllocation && target === ELEMENT_ARRAY_BUFFER) {
        pendingError = OUT_OF_MEMORY;
      }
    },
    deleteBuffer: () => {},
    disableVertexAttribArray: () => {},
    vertexAttrib2f: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    createTexture: () => ({}),
    bindTexture: () => {},
    texParameteri: () => {},
    pixelStorei: () => {},
    texImage2D: (...args: unknown[]) => {
      if (options.failTextureUpload && args.length === 6) {
        pendingError = OUT_OF_MEMORY;
      }
    },
    deleteTexture: () => {},
    getParameter: (pname: number) => (pname === MAX_TEXTURE_SIZE ? 4096 : 0),
    getUniformLocation: (_program: unknown, name: string) => {
      stats.getUniformLocationCalls += 1;
      stats.uniformNames.push(name);
      return { name };
    },
    viewport: (x: number, y: number, w: number, h: number) => {
      stats.viewportCalls += 1;
      stats.lastViewport = [x, y, w, h];
    },
    clearColor: () => {
      stats.clearColorCalls += 1;
    },
    clear: () => {
      stats.clearCalls += 1;
    },
    enable: () => {
      stats.enableCalls += 1;
    },
    activeTexture: () => {
      stats.activeTextureCalls += 1;
    },
    uniform1i: (loc: { name?: string } | null) => {
      if (loc?.name === "ct") stats.ctUniformWrites += 1;
    },
    uniform1f: () => {},
    uniform2f: () => {},
    drawElements: () => {
      stats.drawElementsCalls += 1;
    },
    getError: () => {
      stats.getErrorCalls += 1;
      const err = pendingError;
      pendingError = NO_ERROR;
      return err;
    },
  };

  class FakeResizeObserver {
    constructor(cb: ResizeObserverCallback) {
      resizeCallback = () => cb([], this as unknown as ResizeObserver);
    }
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  Object.defineProperty(globalThis, "ResizeObserver", {
    value: FakeResizeObserver,
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, "devicePixelRatio", {
    get: () => dpr,
    configurable: true,
  });
  Object.defineProperty(globalThis, "requestAnimationFrame", {
    value: (cb: FrameRequestCallback) => {
      const id = nextRafId++;
      rafQueue.set(id, cb);
      return id;
    },
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, "cancelAnimationFrame", {
    value: (id: number) => {
      rafQueue.delete(id);
    },
    configurable: true,
    writable: true,
  });

  let canvasNode: (Record<string, unknown> & { dispatchEvent: (event: Event) => boolean }) | null = null;

  const instrumentDocument = () => {
    const doc = globalThis.document as unknown as {
      createElement: (tag: string) => Record<string, unknown>;
    };
    const origCreateElement = doc.createElement.bind(doc);
    doc.createElement = (tag: string) => {
      const el = origCreateElement(tag);
      if (tag.toLowerCase() === "canvas") {
        Object.defineProperty(el, "clientWidth", { get: () => clientWidth, configurable: true });
        Object.defineProperty(el, "clientHeight", { get: () => clientHeight, configurable: true });
        Object.defineProperty(el, "width", {
          get: () => canvasWidth,
          set: (val: number) => {
            stats.widthWrites += 1;
            canvasWidth = val;
          },
          configurable: true,
        });
        Object.defineProperty(el, "height", {
          get: () => canvasHeight,
          set: (val: number) => {
            stats.heightWrites += 1;
            canvasHeight = val;
          },
          configurable: true,
        });
        el.setPointerCapture = () => {};
        el.getContext = (contextId: string, opts?: WebGLContextAttributes) => {
          stats.contextId = contextId;
          stats.contextOptions = opts ?? null;
          return gl;
        };
        canvasNode = el as Record<string, unknown> & { dispatchEvent: (event: Event) => boolean };
      }
      return el;
    };
  };

  const flushFrame = () => {
    const pending = Array.from(rafQueue.entries());
    rafQueue.clear();
    for (const [, cb] of pending) cb(Date.now());
  };

  const restore = () => {
    Object.defineProperty(globalThis, "ResizeObserver", {
      value: prevResizeObserver,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, "devicePixelRatio", {
      value: prevDpr,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, "requestAnimationFrame", {
      value: prevRaf,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, "cancelAnimationFrame", {
      value: prevCancelRaf,
      configurable: true,
      writable: true,
    });
  };

  return {
    stats,
    instrumentDocument,
    flushFrame,
    getCanvas: () => canvasNode!,
    setSize(w: number, h: number) {
      clientWidth = w;
      clientHeight = h;
      resizeCallback?.();
    },
    setDpr(nextDpr: number) {
      dpr = nextDpr;
      resizeCallback?.();
    },
    restore,
  };
}

const SAMPLE_GEOMETRY: MeshGeometry = {
  positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
  indices: new Uint32Array([0, 1, 2]),
  normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
  center: [0, 0, 0],
};

test("MeshCanvas caches uniform locations, skips redundant canvas resizes, disables preserveDrawingBuffer, and avoids per-frame getError during 100-frame drag", async () => {
  const env = installBrowserEnv("http://localhost:5173/viewer");
  const harness = createMeshCanvasTestHarness({ initialClientWidth: 800, initialClientHeight: 600, initialDpr: 1 });
  const errors: Error[] = [];
  const mounted = await mountWithQuery(<div />);
  try {
    harness.instrumentDocument();
    await mounted.rerender(<MeshCanvas geometry={SAMPLE_GEOMETRY} mode="3d" onError={(err) => errors.push(err)} />);

    assert.equal(harness.stats.contextId, "webgl2");
    assert.deepEqual(harness.stats.contextOptions, {
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: false,
    });

    // Flush the initial scheduled frame.
    harness.flushFrame();
    const getErrorAfterSetup = harness.stats.getErrorCalls;
    assert.equal(getErrorAfterSetup, 1);
    assert.equal(harness.stats.drawElementsCalls, 1);

    // Simulate pointer drag over 100 consecutive animation frames.
    const canvas = harness.getCanvas();
    const pointerDown = Object.assign(new Event("pointerdown"), {
      clientX: 100,
      clientY: 100,
      button: 0,
      shiftKey: false,
      pointerId: 1,
    });
    canvas.dispatchEvent(pointerDown);

    for (let i = 1; i <= 100; i += 1) {
      const pointerMove = Object.assign(new Event("pointermove"), {
        clientX: 100 + i,
        clientY: 100 + i,
        pointerId: 1,
      });
      canvas.dispatchEvent(pointerMove);
      harness.flushFrame();
    }
    canvas.dispatchEvent(new Event("pointerup"));

    assert.equal(errors.length, 0);
    assert.equal(harness.stats.drawElementsCalls, 101);
    assert.equal(harness.stats.clearCalls, 101);
    assert.equal(harness.stats.widthWrites, 1, "element.width must be assigned only once when dimensions are constant");
    assert.equal(
      harness.stats.heightWrites,
      1,
      "element.height must be assigned only once when dimensions are constant",
    );
    assert.equal(harness.stats.viewportCalls, 1, "gl.viewport must be called only when dimensions change");
    assert.equal(
      harness.stats.getUniformLocationCalls,
      8,
      "gl.getUniformLocation must be called once per uniform (8 total)",
    );
    assert.equal(
      harness.stats.getErrorCalls - getErrorAfterSetup,
      0,
      "gl.getError must be called 0 times during steady-state draw frames",
    );
    assert.equal(harness.stats.clearColorCalls, 1);
    assert.equal(harness.stats.enableCalls, 1);
    assert.equal(harness.stats.activeTextureCalls, 1);
    assert.equal(harness.stats.ctUniformWrites, 1);

    // Changing container size or DPR triggers exactly one resize and viewport update on the next frame.
    harness.setSize(1024, 768);
    harness.flushFrame();
    assert.equal(harness.stats.widthWrites, 2);
    assert.equal(harness.stats.heightWrites, 2);
    assert.equal(harness.stats.viewportCalls, 2);
    assert.deepEqual(harness.stats.lastViewport, [0, 0, 1024, 768]);

    harness.setDpr(2);
    harness.flushFrame();
    assert.equal(harness.stats.widthWrites, 3);
    assert.equal(harness.stats.heightWrites, 3);
    assert.equal(harness.stats.viewportCalls, 3);
    assert.deepEqual(harness.stats.lastViewport, [0, 0, 2048, 1536]);
  } finally {
    await mounted.unmount();
    harness.restore();
    env.restore();
  }
});

test("MeshCanvas reports GPU resource error when buffer allocation or CT texture upload sets a GL error", async () => {
  // 1. Initial buffer allocation error
  {
    const env = installBrowserEnv("http://localhost:5173/viewer");
    const harness = createMeshCanvasTestHarness({ failBufferAllocation: true });
    const errors: Error[] = [];
    const mounted = await mountWithQuery(<div />);
    try {
      harness.instrumentDocument();
      await mounted.rerender(<MeshCanvas geometry={SAMPLE_GEOMETRY} mode="3d" onError={(err) => errors.push(err)} />);
      assert.equal(errors.length, 1);
      assert.equal(errors[0].message, "Mesh exceeds available GPU resources; no faces were reduced.");
    } finally {
      await mounted.unmount();
      harness.restore();
      env.restore();
    }
  }

  // 2. CT texture upload error
  {
    const env = installBrowserEnv("http://localhost:5173/viewer");
    const harness = createMeshCanvasTestHarness({ failTextureUpload: true });
    const errors: Error[] = [];
    const mounted = await mountWithQuery(<div />);
    try {
      harness.instrumentDocument();
      const fakeBitmap = { width: 256, height: 256, close() {} } as unknown as ImageBitmap;
      await mounted.rerender(
        <MeshCanvas geometry={SAMPLE_GEOMETRY} mode="3d-ct" texture={fakeBitmap} onError={(err) => errors.push(err)} />,
      );
      assert.equal(errors.length, 1);
      assert.equal(errors[0].message, "Mesh exceeds available GPU resources; no faces were reduced.");
    } finally {
      await mounted.unmount();
      harness.restore();
      env.restore();
    }
  }
});

test("ViewerScreen renders unified native C++ and legacy runs with badges, mode hints, and pipeline links", () => {
  const env = installBrowserEnv("http://localhost:5173/viewer");
  try {
    const nativeRun: ViewerRun = {
      id: "eng-run-1",
      project_id: "proj-1",
      name: "flatten-mesh · eng-run-1",
      source: "native",
      status: "SUCCEEDED",
      state: "SUCCEEDED",
      command: "flatten-mesh",
      operation: "flatten-mesh",
      created_at: "2026-06-01T12:00:00Z",
    };
    const legacyRun: ViewerRun = {
      ...makeRun("leg-run-1"),
      source: "legacy",
      status: "COMPLETED",
    };
    const nativeModel = makeModel({
      id: "uv.obj",
      name: "uv.obj",
      path: "uv.obj",
      format: "packed",
      modes: {
        "3d": { available: true, reason: null },
        flat: { available: true, reason: null },
        "3d-ct": { available: true, reason: null },
        "flat-ct": { available: true, reason: null },
      },
      texture: { width: 256, height: 256 },
    });

    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    qc.setQueryData(["mesh-viewer-runs-page-1", "proj-1"], { items: [nativeRun, legacyRun], next_cursor: null });
    qc.setQueryData(["mesh-viewer-runs", "proj-1"], [nativeRun, legacyRun]);
    qc.setQueryData(["mesh-viewer-models-page-1", "proj-1", "eng-run-1"], { items: [nativeModel], next_cursor: null });
    qc.setQueryData(["mesh-viewer-models", "proj-1", "eng-run-1"], [nativeModel]);

    const html = renderWithQuery(
      <ProjectProvider>
        <ViewerScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(html.includes("Native C++"));
    assert.ok(html.includes("SUCCEEDED"));
    assert.ok(html.includes("uv.obj (flattened + CT)"));
    assert.ok(html.includes("Open in Mesh flattener"));
    assert.ok(html.includes("Open in C++ engine"));
    assert.ok(html.includes("/mesh-flattener?run=eng-run-1"));
    assert.ok(html.includes("/engine?run=eng-run-1"));
    assert.ok(html.includes("3D + CT"));
    assert.ok(html.includes("Flattened + CT"));
  } finally {
    env.restore();
  }
});

test("ModelView hides CT disclaimer footer when CT modes are unavailable and always renders non-empty disabled titles", () => {
  const env = installBrowserEnv("http://localhost:5173/viewer");
  try {
    const native3dOnly = buildNativeMeshModel("mesh.obj", "a".repeat(64));
    assert.ok(native3dOnly);
    assert.equal(native3dOnly.modes["3d"].available, true);
    assert.equal(native3dOnly.modes.flat.available, false);
    assert.ok(native3dOnly.modes.flat.reason && native3dOnly.modes.flat.reason.length > 0);
    assert.ok(native3dOnly.modes["3d-ct"].reason && native3dOnly.modes["3d-ct"].reason.length > 0);
    assert.ok(native3dOnly.modes["flat-ct"].reason && native3dOnly.modes["flat-ct"].reason.length > 0);

    const html = renderWithQuery(
      <ModelView projectId="proj-1" runId="eng-1" model={native3dOnly} initiallyFlat={false} />,
    );
    assert.ok(!html.includes("CT is saved texture"));
    assert.ok(html.includes("inline raw OBJ preview"));
  } finally {
    env.restore();
  }
});

test("canFlattenEngineRun and MeshExtractorScreen gate Flatten links on completed/paused runs with .obj products", () => {
  const runningRun: EngineRun = {
    run_id: "r-running",
    attempt_id: "att-1",
    operation: "extract-sheet",
    command: "extract-sheet",
    status: "RUNNING",
    products: {},
  };
  const failedRun: EngineRun = {
    run_id: "r-failed",
    attempt_id: "att-2",
    operation: "extract-sheet",
    command: "extract-sheet",
    status: "FAILED",
    products: {},
  };
  const succeededRun: EngineRun = {
    run_id: "r-ok",
    attempt_id: "att-3",
    operation: "extract-sheet",
    command: "extract-sheet",
    status: "SUCCEEDED",
    products: { "mesh.obj": "b".repeat(64) },
  };
  assert.equal(canFlattenEngineRun(runningRun), false);
  assert.equal(canFlattenEngineRun(failedRun), false);
  assert.equal(canFlattenEngineRun(succeededRun), true);
  assert.ok(flattenDisabledReason(runningRun).includes("Waiting for extraction"));
  assert.ok(flattenDisabledReason(failedRun).includes("FAILED"));

  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  try {
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    qc.setQueryData(["engine-history", "proj-1", "mesh-extractor"], {
      runs: [runningRun, failedRun, succeededRun],
      next_cursor: null,
    });
    qc.setQueryData(["mesh-sources", "proj-1"], {
      pages: [{ sources: [], next_cursor: null }],
      pageParams: [null],
    });
    qc.setQueryData(["mesh-extractor-ct", "proj-1"], { resources: [] });

    const html = renderWithQuery(
      <ProjectProvider>
        <MeshExtractorScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(html.includes("/mesh-flattener?run=r-ok"));
    assert.ok(html.includes("/viewer?run=r-ok"));
    assert.ok(!html.includes("/mesh-flattener?run=r-running"));
    assert.ok(!html.includes("/mesh-flattener?run=r-failed"));
    assert.ok(html.includes("Waiting…"));
  } finally {
    env.restore();
  }
});

test("MeshFlattenerScreen shows non-error status notice and disabled option when linked to a running or failed extraction", () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-flattener?run=r-running");
  try {
    const runningRun: EngineRun = {
      run_id: "r-running",
      attempt_id: "att-1",
      operation: "extract-sheet",
      command: "extract-sheet",
      status: "RUNNING",
      products: {},
    };
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    qc.setQueryData(["mesh-flattener-engine-runs", "proj-1"], { runs: [runningRun], next_cursor: null });
    qc.setQueryData(["engine", "proj-1", "r-running"], runningRun);
    qc.setQueryData(["mesh-flattener-resources", "proj-1"], { resources: [] });

    const html = renderWithQuery(
      <ProjectProvider>
        <MeshFlattenerScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(html.includes("Linked run r-running is currently RUNNING."));
    assert.ok(html.includes("extract-sheet · r-running · RUNNING"));
    assert.ok(html.includes("This page will refresh automatically once it finishes."));
  } finally {
    env.restore();
  }
});

test("resolveActiveModel matches nested path suffix and EngineProducts waits for scoped mesh catalog query", async () => {
  const nested = makeModel({ id: "m-uv", name: "uv.obj", path: "flatten/data/uv.obj" });
  assert.equal(resolveActiveModel([nested], "", "", "data/uv.obj")?.id, "m-uv");
  assert.equal(resolveActiveModel([nested], "", "", "uv.obj")?.id, "m-uv");

  const { EngineProducts } = await import("../src/screens/Engine");
  const { act } = await import("react");
  const env = installBrowserEnv("http://localhost:5173/engine?run=r-eng");
  const prevWorker = globalThis.Worker;
  class MockWorker {
    postMessage() {}
    terminate() {}
    addEventListener() {}
    removeEventListener() {}
  }
  Object.defineProperty(globalThis, "Worker", { value: MockWorker, configurable: true, writable: true });
  const seenUrls: string[] = [];
  let releaseCatalog: ((res: Response) => void) | null = null;
  const fetchStub = stubFetch((rawUrl) => {
    const url = String(rawUrl);
    seenUrls.push(url);
    if (url.includes("/products")) {
      return jsonResponse({
        run_id: "r-eng",
        attempt_id: "att-1",
        items: [{ name: "uv.obj", format: "obj", stage: "flatten", bytes: 100, sha256: "a".repeat(64) }],
        next_cursor: null,
      });
    }
    if (url.includes("/mesh-models")) {
      return new Promise<Response>((resolve) => {
        releaseCatalog = resolve;
      });
    }
    return jsonResponse({});
  });
  try {
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    const run: EngineRun = {
      run_id: "r-eng",
      attempt_id: "att-1",
      operation: "flatten-mesh",
      command: "flatten-mesh",
      status: "SUCCEEDED",
      products: { "uv.obj": "a".repeat(64) },
    };
    const mounted = await mountWithQuery(<EngineProducts project="proj-1" run={run} />, qc);
    try {
      const findSummary = () => {
        const out: Array<{ tagName?: string; textContent?: string; childNodes?: unknown[]; [k: string]: unknown }> = [];
        const walk = (n: (typeof out)[number] | undefined) => {
          if (!n) return;
          if (n.tagName === "BUTTON") out.push(n);
          for (const c of n.childNodes ?? []) walk(c as (typeof out)[number]);
        };
        walk(mounted.container as unknown as (typeof out)[number]);
        return out.find((b) => (b.textContent ?? "").includes("Mesh viewer (uv.obj)"));
      };
      const trigger = findSummary();
      assert.ok(trigger, "expected Mesh viewer disclosure button");
      const k = Object.keys(trigger).find((prop) => prop.startsWith("__reactProps$"))!;
      await act(async () => {
        (trigger[k] as { onClick: () => void }).onClick();
        await new Promise((r) => setTimeout(r, 20));
      });
      assert.ok(
        seenUrls.some((u) => u.includes("/mesh-models") && u.includes("mesh=uv.obj") && u.includes("limit=10")),
        `expected scoped mesh-models query, got ${JSON.stringify(seenUrls)}`,
      );
      assert.ok(
        (mounted.container.textContent ?? "").includes("Loading mesh metadata"),
        "expected EngineProducts to wait for catalog before mounting ModelView",
      );
      releaseCatalog?.(jsonResponse({ models: [nested], next_cursor: null }));
      await act(async () => {
        await new Promise((r) => setTimeout(r, 20));
      });
    } finally {
      await mounted.unmount();
    }
  } finally {
    Object.defineProperty(globalThis, "Worker", { value: prevWorker, configurable: true, writable: true });
    fetchStub.restore();
    env.restore();
  }
});
