import test from "node:test";
import assert from "node:assert/strict";
import { act } from "react";
import type { MeshSource, Resource } from "../src/api/types";
import { MeshExtractorScreen } from "../src/screens/MeshExtractor";
import { ProjectProvider } from "../src/ui";
import { installBrowserEnv, makeQueryClient, mountWithQuery, stubFetch } from "./test_env";

interface TestNode {
  tagName?: string;
  childNodes?: TestNode[];
  textContent?: string;
  getAttribute?: (name: string) => string | null;
  [key: string]: unknown;
}

function collectNodes(root: TestNode, predicate: (node: TestNode) => boolean, result: TestNode[] = []): TestNode[] {
  if (predicate(root)) result.push(root);
  for (const child of root.childNodes ?? []) {
    collectNodes(child, predicate, result);
  }
  return result;
}

function getReactProps(node: TestNode): Record<string, unknown> {
  const key = Object.keys(node).find((k) => k.startsWith("__reactProps$"));
  return key ? ((node[key] as Record<string, unknown>) ?? {}) : {};
}

const PROJECT = {
  id: "p1",
  slug: "p1",
  name: "Scroll Project",
  description: null,
  created_by: "op",
  created_at: "2026-01-01T00:00:00Z",
  role: "operator",
};

const GEOMETRY = {
  frame: "scroll/ct-frame",
  voxel_um: 19.2,
  origin_xyz: [0, 0, 0],
  spacing_xyz: [19.2, 19.2, 19.2],
  shape_zyx: [512, 512, 512],
  sheet_step: 1,
};

const NPY_SOURCE: MeshSource = {
  id: "asset:scroll1_phi",
  name: "scroll1_phi.npy",
  kind: "npy",
  available: true,
  reason: null,
  diagnostic: false,
  geometry: GEOMETRY,
  shape_zyx: [512, 512, 512],
  url: null,
};

const BARE_SOURCE: MeshSource = {
  id: "asset:bare_phi",
  name: "bare_phi.npy",
  kind: "npy",
  available: true,
  reason: null,
  diagnostic: false,
  geometry: null,
  shape_zyx: [64, 64, 64],
  url: null,
};

const ZARR_SOURCE: MeshSource = {
  id: "asset:zarr_phi",
  name: "scroll1_phi_zarr",
  kind: "zarr",
  available: true,
  reason: null,
  diagnostic: true,
  geometry: GEOMETRY,
  shape_zyx: [512, 512, 512],
  url: "https://example.org/field.zarr",
};

const CT_RESOURCE: Resource = {
  id: "ct-1",
  project_id: "p1",
  name: "scroll1_ct_v2",
  kind: "ct",
  status: "AVAILABLE",
  tags: [],
  created_by: "op",
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
  latest_revision_id: "rev-ct-1",
  latest_revision_no: 2,
  verification_scope: null,
};

function setupClient(sources: MeshSource[], ctResources: Resource[] = [CT_RESOURCE]) {
  const qc = makeQueryClient();
  qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
  qc.setQueryData(["mesh-sources", PROJECT.id], {
    pages: [{ sources, next_cursor: null }],
    pageParams: [null],
  });
  qc.setQueryData(["mesh-extractor-ct", PROJECT.id], { resources: ctResources });
  qc.setQueryData(["engine-runtime"], { runtime_identity: {} });
  qc.setQueryData(["engine-capabilities"], {
    engine: {
      cudss_authorized: false,
      surface_cuda_authorized: false,
      surface_cuda_probe_matches: false,
      online_fetch_authorized: true,
    },
  });
  qc.setQueryData(["engine-history", PROJECT.id, "mesh-extractor"], { runs: [], next_cursor: null });
  return qc;
}

test("MeshExtractorScreen hides source search/dropdown on empty projects and hides geometry inputs until a bare source is selected", async () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  const fetchStub = stubFetch(() => new Response("{}", { status: 200 }));
  try {
    const emptyClient = setupClient([], []);
    const emptyMounted = await mountWithQuery(
      <ProjectProvider>
        <MeshExtractorScreen />
      </ProjectProvider>,
      emptyClient,
    );
    try {
      const root = emptyMounted.container as unknown as TestNode;
      const text = root.textContent ?? "";
      assert.ok(text.includes("No compatible fields registered"));
      assert.ok(text.includes("Register Zarr stream"));
      assert.equal(
        collectNodes(root, (n) => n.tagName === "INPUT" && n.getAttribute?.("placeholder") === "Filter fields").length,
        0,
        "Search sources input should be hidden when there are no sources",
      );
      assert.equal(
        collectNodes(root, (n) => n.tagName === "SELECT" && n.getAttribute?.("aria-label") === "Field source").length,
        0,
        "Field source dropdown should be hidden when there are no sources",
      );
      assert.ok(text.includes("Select a field source to view its geometry"));
      assert.equal(
        collectNodes(root, (n) => n.tagName === "INPUT" && n.getAttribute?.("placeholder") === "scroll/ct-frame")
          .length,
        0,
        "Geometry inputs should not render before a source is selected",
      );
      assert.equal(
        collectNodes(root, (n) => n.tagName === "INPUT" && n.getAttribute?.("aria-label") === "Search W levels").length,
        0,
        "Search W should be hidden when only 1 W candidate exists",
      );
    } finally {
      await emptyMounted.unmount();
    }

    const bareClient = setupClient([BARE_SOURCE], []);
    const bareMounted = await mountWithQuery(
      <ProjectProvider>
        <MeshExtractorScreen />
      </ProjectProvider>,
      bareClient,
    );
    try {
      const root = bareMounted.container as unknown as TestNode;
      assert.equal(
        collectNodes(root, (n) => n.tagName === "INPUT" && n.getAttribute?.("placeholder") === "scroll/ct-frame")
          .length,
        0,
      );
      const sourceSelect = collectNodes(
        root,
        (n) => n.tagName === "SELECT" && n.getAttribute?.("aria-label") === "Field source",
      )[0];
      await act(async () => {
        (getReactProps(sourceSelect).onChange as (e: { target: { value: string } }) => void)({
          target: { value: BARE_SOURCE.id },
        });
      });
      assert.equal(
        collectNodes(root, (n) => n.tagName === "INPUT" && n.getAttribute?.("placeholder") === "scroll/ct-frame")
          .length,
        1,
        "Geometry inputs should render once a source without geometry is selected",
      );
    } finally {
      await bareMounted.unmount();
    }
  } finally {
    fetchStub.restore();
    env.restore();
  }
});

test("MeshExtractorScreen guards presets in sheetLock/Zarr modes, updates CT volume status, and provides disclosure + inline recovery actions", async () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  const fetchStub = stubFetch(() => new Response("{}", { status: 200 }));
  try {
    const qc = setupClient([NPY_SOURCE, ZARR_SOURCE], [CT_RESOURCE]);
    qc.setQueryData(["mesh-field-range", PROJECT.id, NPY_SOURCE.id], {
      available: true,
      phi_min: -10.5,
      phi_max: 10.5,
      shape_zyx: [512, 512, 512],
    });
    qc.setQueryData(["mesh-field-range", PROJECT.id, ZARR_SOURCE.id], {
      available: true,
      phi_min: -10.5,
      phi_max: 10.5,
      shape_zyx: [512, 512, 512],
    });

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <MeshExtractorScreen />
      </ProjectProvider>,
      qc,
    );
    try {
      const root = mounted.container as unknown as TestNode;
      const sourceSelect = collectNodes(
        root,
        (n) => n.tagName === "SELECT" && n.getAttribute?.("aria-label") === "Field source",
      )[0];

      // Select NPY source -> detected W -10..10 (21 layers), defaults to single midpoint W=0.
      await act(async () => {
        (getReactProps(sourceSelect).onChange as (e: { target: { value: string } }) => void)({
          target: { value: NPY_SOURCE.id },
        });
      });

      assert.ok((root.textContent ?? "").includes("CT volume"));
      assert.ok(!(root.textContent ?? "").includes("Optional CT volume"));
      assert.ok(!(root.textContent ?? "").includes("Required for multi-layer"));
      assert.equal(
        collectNodes(root, (n) => n.tagName === "INPUT" && n.getAttribute?.("aria-label") === "Search W levels").length,
        1,
        "Search W should appear when > 1 W candidate exists",
      );

      // Click Every 5 (5) -> selects 5 levels, shows Required for multi-layer badge + recovery buttons.
      const every5Btn = collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent === "Every 5 (5)")[0];
      assert.ok(every5Btn);
      await act(async () => {
        (getReactProps(every5Btn).onClick as () => void)();
      });
      assert.ok((root.textContent ?? "").includes("5 W levels selected"));
      assert.ok((root.textContent ?? "").includes("Required for multi-layer"));
      assert.ok((root.textContent ?? "").includes("Required when extracting more than one W layer."));

      const enableFlatBtns = collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent === "Enable flattening");
      const resetMidpointBtns = collectNodes(
        root,
        (n) => n.tagName === "BUTTON" && n.textContent === "Reset to midpoint",
      );
      assert.equal(enableFlatBtns.length, 2, "Enable flattening should appear in both Engine and Launch notices");
      assert.equal(resetMidpointBtns.length, 2, "Reset to midpoint should appear in both Engine and Launch notices");

      // Click Enable flattening -> enables chain, removes Enable flattening buttons, still requires CT volume.
      await act(async () => {
        (getReactProps(enableFlatBtns[0]).onClick as () => void)();
      });
      assert.equal(
        collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent === "Enable flattening").length,
        0,
      );

      // Click Reset to midpoint -> restores 1 W level selected and clears multi-layer badge.
      const resetBtn = collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent === "Reset to midpoint")[0];
      await act(async () => {
        (getReactProps(resetBtn).onClick as () => void)();
      });
      assert.ok((root.textContent ?? "").includes("1 W level selected"));
      assert.ok(!(root.textContent ?? "").includes("Required for multi-layer"));

      // Disclosure Clear -> 0 W levels selected, then Midpoint only -> 1 W level selected.
      const clearBtn = collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent === "Clear")[0];
      await act(async () => {
        (getReactProps(clearBtn).onClick as () => void)();
      });
      assert.ok((root.textContent ?? "").includes("0 W levels selected"));

      const midpointButtons = collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent === "Midpoint only");
      assert.equal(midpointButtons.length, 2, "Midpoint only should appear in preset bar and W-level disclosure");
      await act(async () => {
        (getReactProps(midpointButtons[1]).onClick as () => void)();
      });
      assert.ok((root.textContent ?? "").includes("1 W level selected"));

      // Enable sheetLock -> disables multi-layer presets and shows inline single-level note.
      const sheetLockLabel = collectNodes(
        root,
        (n) => n.tagName === "LABEL" && Boolean(n.textContent?.includes("Sheet-lock to CT")),
      )[0];
      const sheetLockInput = sheetLockLabel
        ? collectNodes(
            sheetLockLabel,
            (n) => n.tagName === "INPUT" && (n.type === "checkbox" || n.getAttribute?.("type") === "checkbox"),
          )[0]
        : undefined;
      assert.ok(sheetLockInput, "Expected Sheet-lock to CT checkbox");
      await act(async () => {
        (getReactProps(sheetLockInput).onChange as (e: { target: { checked: boolean } }) => void)({
          target: { checked: true },
        });
      });
      const every1AfterLock = collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent === "Every 1 (21)")[0];
      assert.equal(getReactProps(every1AfterLock).disabled, true);
      assert.ok(
        (root.textContent ?? "").includes(
          "Sheet-lock to CT (extract-sheet) extracts one level per run. Multi-layer presets are disabled.",
        ),
      );

      // Disable sheetLock and switch to Zarr source -> multi-layer presets stay disabled with Zarr note.
      await act(async () => {
        (getReactProps(sheetLockInput).onChange as (e: { target: { checked: boolean } }) => void)({
          target: { checked: false },
        });
      });
      await act(async () => {
        (getReactProps(sourceSelect).onChange as (e: { target: { value: string } }) => void)({
          target: { value: ZARR_SOURCE.id },
        });
      });
      const every2Zarr = collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent === "Every 2 (11)")[0];
      assert.equal(getReactProps(every2Zarr).disabled, true);
      assert.ok(
        (root.textContent ?? "").includes(
          "Streamed Zarr fields extract one level per run. Multi-layer presets are disabled.",
        ),
      );
    } finally {
      await mounted.unmount();
    }

    // Narrow range (1..6): Every 10 (1) highlights itself (not Midpoint only), Midpoint only restores W=3,
    // and selecting a CT volume hides the amber "Required for multi-layer" badge.
    const narrowSource: MeshSource = {
      ...NPY_SOURCE,
      id: "asset:narrow",
      name: "Narrow field",
    };
    const narrowClient = setupClient([narrowSource], [CT_RESOURCE]);
    narrowClient.setQueryData(["mesh-field-range", PROJECT.id, narrowSource.id], {
      available: true,
      phi_min: 0.5,
      phi_max: 6.5,
      shape_zyx: [512, 512, 512],
    });
    const narrowMounted = await mountWithQuery(
      <ProjectProvider>
        <MeshExtractorScreen />
      </ProjectProvider>,
      narrowClient,
    );
    try {
      const root = narrowMounted.container as unknown as TestNode;
      const sourceSelect = collectNodes(
        root,
        (n) => n.tagName === "SELECT" && n.getAttribute?.("aria-label") === "Field source",
      )[0];
      await act(async () => {
        (getReactProps(sourceSelect).onChange as (e: { target: { value: string } }) => void)({
          target: { value: narrowSource.id },
        });
      });
      const every10Btn = () => collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent === "Every 10 (1)")[0];
      const midpointPresetBtn = () =>
        collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent === "Midpoint only")[0];
      const every1Btn = () => collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent === "Every 1 (6)")[0];
      await act(async () => {
        (getReactProps(every10Btn()).onClick as () => void)();
      });
      assert.equal(getReactProps(every10Btn())["aria-pressed"], true);
      assert.equal(getReactProps(midpointPresetBtn())["aria-pressed"], false);

      await act(async () => {
        (getReactProps(midpointPresetBtn()).onClick as () => void)();
      });
      assert.equal(getReactProps(midpointPresetBtn())["aria-pressed"], true);
      assert.equal(getReactProps(every10Btn())["aria-pressed"], false);

      await act(async () => {
        (getReactProps(every1Btn()).onClick as () => void)();
      });
      assert.ok((root.textContent ?? "").includes("Required for multi-layer"));

      const ctSelect = collectNodes(
        root,
        (n) => n.tagName === "SELECT" && n.getAttribute?.("aria-label") === "CT volume",
      )[0];
      await act(async () => {
        (getReactProps(ctSelect).onChange as (e: { target: { value: string } }) => void)({
          target: { value: CT_RESOURCE.latest_revision_id! },
        });
      });
      assert.ok(!(root.textContent ?? "").includes("Required for multi-layer"));
    } finally {
      await narrowMounted.unmount();
    }
  } finally {
    fetchStub.restore();
    env.restore();
  }
});
