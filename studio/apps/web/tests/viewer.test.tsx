import test from "node:test";
import assert from "node:assert/strict";
import {
  collectModeReasons,
  fetchAllCursorPages,
  mergeAvailableRuns,
  normalizeLinkedMeshPath,
  resolveActiveModel,
  resolveActiveRunId,
  validatePngTextureHeader,
} from "../src/screens/viewerHelpers";
import { ModelView, ViewerScreen } from "../src/screens/Viewer";
import { MeshCanvas } from "../src/mesh/MeshCanvas";
import { ProjectProvider } from "../src/ui";
import type { Project, Run } from "../src/api/types";
import type { MeshModel } from "../src/mesh/geometry";
import { installBrowserEnv, makeQueryClient, renderWithQuery } from "./test_env";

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
