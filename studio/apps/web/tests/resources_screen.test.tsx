import test from "node:test";
import assert from "node:assert/strict";
import { act } from "react";
import { ExplorerScreen } from "../src/screens/Explorer";
import { MeshFlattenerScreen } from "../src/screens/MeshFlattener";
import { ResourcesScreen } from "../src/screens/Resources";
import { ConfirmDialogProvider, ProjectProvider } from "../src/ui";
import type { Project, Resource } from "../src/api/types";
import { installBrowserEnv, makeQueryClient, mountWithQuery, stubFetch } from "./test_env";
import {
  ALL_ASSETS_TAB,
  ASSET_TABS,
  countResourcesByTab,
  isMetadataDirty,
  matchesResourceQuery,
  normalizeTagsInput,
  resourceHandoffActions,
} from "../src/screens/resourceHelpers";

const PROJECT: Project = {
  id: "proj-1",
  slug: "proj-1",
  name: "Test Project",
  description: null,
  created_by: "dev",
  created_at: "2026-01-01T00:00:00Z",
  role: "admin",
};

const sampleResources = [
  {
    id: "ct-1",
    name: "Scroll 1 CT Volume",
    kind: "ct",
    component_kind: "ct",
    status: "AVAILABLE",
    latest_revision_id: "rev-ct-1",
    tags: ["scroll-1", "scan"],
  },
  {
    id: "afv-1",
    name: "Scroll 1 Fibers AFV",
    kind: "fibres_afv",
    component_kind: "fibres_afv",
    status: "AVAILABLE",
    latest_revision_id: "rev-afv-1",
    tags: ["scroll-1"],
  },
  {
    id: "mesh-1",
    name: "Scroll 1 Surface Mesh",
    kind: "mesh",
    component_kind: "mesh",
    status: "AVAILABLE",
    latest_revision_id: "rev-mesh-1",
    tags: ["scroll-1", "surface"],
  },
  {
    id: "field-1",
    name: "Scroll 1 Winding Field",
    kind: "field_array",
    component_kind: "field_array",
    status: "AVAILABLE",
    latest_revision_id: "rev-field-1",
    tags: ["scroll-1"],
  },
  {
    id: "lasagna-1",
    name: "Scroll 2 Lasagna",
    kind: "receipt",
    component_kind: "lasagna",
    status: "AVAILABLE",
    latest_revision_id: "rev-lasagna-1",
    tags: ["scroll-2"],
  },
  {
    id: "sheet-1",
    name: "Flattened sheet",
    kind: "tifxyz_tiff",
    component_kind: "tifxyz_tiff",
    status: "AVAILABLE",
    latest_revision_id: "rev-sheet-1",
    tags: [],
  },
];

test("ASSET_TABS starts with the All tab", () => {
  assert.deepEqual(ASSET_TABS[0], [ALL_ASSETS_TAB, "All"]);
  assert.equal(ASSET_TABS.length, 9);
});

test("matchesResourceQuery and countResourcesByTab compute live cross-kind counts", () => {
  const scroll1 = sampleResources.filter((r) => matchesResourceQuery(r, "scroll-1"));
  assert.equal(scroll1.length, 4);
  const counts = countResourcesByTab(scroll1);
  assert.equal(counts[ALL_ASSETS_TAB], 4);
  assert.equal(counts.ct, 1);
  assert.equal(counts.fibres_afv, 1);
  assert.equal(counts.mesh, 1);
  assert.equal(counts.field_array, 1);
  assert.equal(counts.lasagna, 0);
  assert.equal(counts.tifxyz_tiff, 0);
});

test("resourceHandoffActions returns kind-aware downstream links", () => {
  assert.deepEqual(resourceHandoffActions(sampleResources[0]), [
    { label: "Open in Explorer", to: "/explorer?resource=ct-1", primary: true },
  ]);
  assert.deepEqual(resourceHandoffActions(sampleResources[3]), [
    { label: "Open in Explorer", to: "/explorer?resource=field-1", primary: true },
  ]);
  assert.deepEqual(resourceHandoffActions(sampleResources[2]), [
    { label: "Open in Mesh flattener", to: "/mesh-flattener?resource=mesh-1", primary: true },
    { label: "Open in Mesh viewer", to: "/viewer", primary: false },
  ]);
  assert.deepEqual(resourceHandoffActions(sampleResources[1]), [
    { label: "Open in Engine", to: "/engine", primary: true },
  ]);
  assert.deepEqual(resourceHandoffActions(sampleResources[4]), [
    { label: "Open in Engine", to: "/engine", primary: true },
  ]);
  assert.deepEqual(resourceHandoffActions(sampleResources[5]), []);
});

test("isMetadataDirty tracks normalized name and tag changes", () => {
  const detail = { name: "Scroll 1 Surface Mesh", tags: ["scroll-1", "surface", "mesh"] };
  assert.equal(isMetadataDirty(detail, "Scroll 1 Surface Mesh", "scroll-1, surface, mesh"), false);
  assert.equal(isMetadataDirty(detail, "  Scroll 1 Surface Mesh  ", "scroll-1,  surface , mesh ,"), false);
  assert.equal(isMetadataDirty(detail, "Scroll 1 Mesh v2", "scroll-1, surface, mesh"), true);
  assert.equal(isMetadataDirty(detail, "Scroll 1 Surface Mesh", "scroll-1, surface"), true);
  assert.equal(isMetadataDirty(detail, "Scroll 1 Surface Mesh", "scroll-1, mesh, surface"), true);
  assert.deepEqual(normalizeTagsInput("  a, , b ,c "), ["a", "b", "c"]);
});

test("resourceHandoffActions gates actions on AVAILABLE + latest_revision_id and nativeEngine flag", () => {
  assert.deepEqual(resourceHandoffActions({ ...sampleResources[0], status: "ARCHIVED" }), []);
  assert.deepEqual(resourceHandoffActions({ ...sampleResources[0], latest_revision_id: null }), []);
  assert.deepEqual(resourceHandoffActions({ ...sampleResources[2], latest_revision_id: null }), [
    { label: "Open in Mesh viewer", to: "/viewer", primary: true },
  ]);
  assert.deepEqual(resourceHandoffActions(sampleResources[1], { nativeEngine: false }), []);
});

test("ExplorerScreen and MeshFlattenerScreen handle invalid ?resource= without trapping user", async () => {
  const ctResource: Resource = {
    id: "res-ct",
    project_id: PROJECT.id,
    name: "Valid CT",
    kind: "ct",
    status: "AVAILABLE",
    tags: [],
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    latest_revision_id: "rev-ct",
    latest_revision_no: 1,
    verification_scope: null,
  };
  const env1 = installBrowserEnv("http://localhost:5173/explorer?resource=missing-id");
  const fetchStub1 = stubFetch((rawUrl) => {
    const url = String(rawUrl);
    if (url.includes("/array")) {
      return new Response(
        JSON.stringify({
          level: "0",
          levels: ["0"],
          shape_zyx: [16, 16, 16],
          chunks_zyx: [16, 16, 16],
          dtype: "uint8",
        }),
        { status: 200 },
      );
    }
    return new Response("{}", { status: 200 });
  });
  try {
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    qc.setQueryData(["artifacts", PROJECT.id], { artifacts: [] });
    qc.setQueryData(["resources", PROJECT.id], { resources: [ctResource] });
    const mounted = await mountWithQuery(
      <ProjectProvider>
        <ExplorerScreen />
      </ProjectProvider>,
      qc,
    );
    try {
      await act(async () => {
        await new Promise((r) => setTimeout(r, 20));
      });
      assert.ok((mounted.container.textContent ?? "").includes("was not found in this project"));
      const selects: Array<{ tagName?: string; childNodes?: unknown[]; [k: string]: unknown }> = [];
      const walk = (n: (typeof selects)[number] | undefined) => {
        if (!n) return;
        if (n.tagName === "SELECT") selects.push(n);
        for (const c of n.childNodes ?? []) walk(c as (typeof selects)[number]);
      };
      walk(mounted.container as unknown as (typeof selects)[number]);
      const assetSelect = selects[1];
      const key = Object.keys(assetSelect).find((k) => k.startsWith("__reactProps$"))!;
      const props = assetSelect[key] as { onChange: (e: { target: { value: string } }) => void; value: string };
      await act(async () => {
        props.onChange({ target: { value: "res-ct" } });
        await new Promise((r) => setTimeout(r, 20));
      });
      const selectsAfter: Array<{ tagName?: string; childNodes?: unknown[]; [k: string]: unknown }> = [];
      const walk2 = (n: (typeof selectsAfter)[number] | undefined) => {
        if (!n) return;
        if (n.tagName === "SELECT") selectsAfter.push(n);
        for (const c of n.childNodes ?? []) walk2(c as (typeof selectsAfter)[number]);
      };
      walk2(mounted.container as unknown as (typeof selectsAfter)[number]);
      const key2 = Object.keys(selectsAfter[1]).find((k) => k.startsWith("__reactProps$"))!;
      assert.equal((selectsAfter[1][key2] as { value: string }).value, "res-ct");
    } finally {
      await mounted.unmount();
    }
  } finally {
    fetchStub1.restore();
    env1.restore();
  }

  const env2 = installBrowserEnv("http://localhost:5173/mesh-flattener?resource=missing-mesh");
  const fetchStub2 = stubFetch(() => new Response(JSON.stringify({ runs: [], next_cursor: null }), { status: 200 }));
  try {
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    qc.setQueryData(["mesh-flattener-resources", PROJECT.id], { resources: [] });
    qc.setQueryData(["engine-capabilities"], { engine: { worker_status: "ONLINE" } });
    const mounted = await mountWithQuery(
      <ProjectProvider>
        <MeshFlattenerScreen />
      </ProjectProvider>,
      qc,
    );
    try {
      await act(async () => {
        await new Promise((r) => setTimeout(r, 20));
      });
      assert.ok((mounted.container.textContent ?? "").includes("is not available in this project"));
      const selects: Array<{ tagName?: string; childNodes?: unknown[]; [k: string]: unknown }> = [];
      const walk = (n: (typeof selects)[number] | undefined) => {
        if (!n) return;
        if (n.tagName === "SELECT") selects.push(n);
        for (const c of n.childNodes ?? []) walk(c as (typeof selects)[number]);
      };
      walk(mounted.container as unknown as (typeof selects)[number]);
      const key = Object.keys(selects[0]).find((k) => k.startsWith("__reactProps$"))!;
      assert.equal((selects[0][key] as { value: string }).value, "engine");
    } finally {
      await mounted.unmount();
    }
  } finally {
    fetchStub2.restore();
    env2.restore();
  }
});

test("ResourcesScreen closes detail drawer on Escape and clears ?resource= on archive", async () => {
  const res: Resource = {
    id: "res-mesh-1",
    project_id: PROJECT.id,
    name: "Mesh 1",
    kind: "mesh",
    status: "AVAILABLE",
    tags: [],
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    latest_revision_id: "rev-1",
    latest_revision_no: 1,
    verification_scope: null,
  };
  const detail = {
    ...res,
    latest_revision: {
      id: "rev-1",
      revision_no: 1,
      content_sha256: "a",
      bytes: 100,
      created_at: "2026-01-01T00:00:00Z",
    },
    revisions: [{ id: "rev-1", revision_no: 1, content_sha256: "a", bytes: 100, created_at: "2026-01-01T00:00:00Z" }],
  };
  const env = installBrowserEnv("http://localhost:5173/resources?resource=res-mesh-1");
  const fetchStub = stubFetch((rawUrl, init) => {
    const url = String(rawUrl);
    if (init?.method === "DELETE") return new Response(JSON.stringify({ ok: true }), { status: 200 });
    if (url.includes("/resources/res-mesh-1")) return new Response(JSON.stringify(detail), { status: 200 });
    if (url.includes("/imports")) return new Response(JSON.stringify({ imports: [] }), { status: 200 });
    if (url.includes("/import-roots"))
      return new Response(JSON.stringify({ authorization_root: null, roots: [] }), { status: 200 });
    return new Response(JSON.stringify({ resources: [res], next_cursor: null }), { status: 200 });
  });
  try {
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    qc.setQueryData(["resources", PROJECT.id, null, ""], { resources: [res], next_cursor: null });
    qc.setQueryData(["resource", PROJECT.id, "res-mesh-1"], detail);
    qc.setQueryData(["imports", PROJECT.id], { imports: [] });
    qc.setQueryData(["capabilities"], { engine: { queue: "native" } });

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <ConfirmDialogProvider>
          <ResourcesScreen />
        </ConfirmDialogProvider>
      </ProjectProvider>,
      qc,
    );
    try {
      await act(async () => {
        await new Promise((r) => setTimeout(r, 20));
      });
      const findRegion = () => {
        let found: { [k: string]: unknown } | null = null;
        const walk = (
          n: { childNodes?: unknown[]; getAttribute?: (k: string) => string | null; [k: string]: unknown } | undefined,
        ) => {
          if (!n || found) return;
          if (n.getAttribute?.("id") === "resource-detail") found = n;
          for (const c of n.childNodes ?? []) walk(c as typeof n);
        };
        walk(mounted.container as unknown as Parameters<typeof walk>[0]);
        return found;
      };
      const region = findRegion();
      assert.ok(region, "expected #resource-detail region");
      const key = Object.keys(region).find((k) => k.startsWith("__reactProps$"))!;
      await act(async () => {
        (region[key] as { onKeyDown: (e: { key: string }) => void }).onKeyDown({ key: "Escape" });
        await new Promise((r) => setTimeout(r, 20));
      });
      assert.equal(findRegion(), null, "expected Escape to close #resource-detail");
      assert.equal(window.location.search, "");
    } finally {
      await mounted.unmount();
    }

    // Verify archiving clears ?resource= from URL as well.
    let deleteCalled = false;
    const fetchStubArch = stubFetch((rawUrl, init) => {
      const url = String(rawUrl);
      if (init?.method === "DELETE") {
        deleteCalled = true;
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (url.includes("/resources/res-mesh-1")) return new Response(JSON.stringify(detail), { status: 200 });
      if (url.includes("/imports")) return new Response(JSON.stringify({ imports: [] }), { status: 200 });
      if (url.includes("/import-roots"))
        return new Response(JSON.stringify({ authorization_root: null, roots: [] }), { status: 200 });
      return new Response(JSON.stringify({ resources: [res], next_cursor: null }), { status: 200 });
    });
    env.setUrl("http://localhost:5173/resources?resource=res-mesh-1");
    const qc2 = makeQueryClient();
    qc2.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    qc2.setQueryData(["resources", PROJECT.id, null, ""], { resources: [res], next_cursor: null });
    qc2.setQueryData(["resource", PROJECT.id, "res-mesh-1"], detail);
    qc2.setQueryData(["imports", PROJECT.id], { imports: [] });
    qc2.setQueryData(["capabilities"], { engine: { queue: "native" } });
    const mountedArch = await mountWithQuery(
      <ProjectProvider>
        <ConfirmDialogProvider>
          <ResourcesScreen />
        </ConfirmDialogProvider>
      </ProjectProvider>,
      qc2,
    );
    try {
      await act(async () => {
        await new Promise((r) => setTimeout(r, 20));
      });
      const findButtons = () => {
        const out: Array<{ tagName?: string; textContent?: string; childNodes?: unknown[]; [k: string]: unknown }> = [];
        const walk = (n: (typeof out)[number] | undefined) => {
          if (!n) return;
          if (n.tagName === "BUTTON") out.push(n);
          for (const c of n.childNodes ?? []) walk(c as (typeof out)[number]);
        };
        walk(mountedArch.container as unknown as (typeof out)[number]);
        return out;
      };
      const archiveBtn = findButtons().find((b) => (b.textContent ?? "").trim() === "Archive");
      assert.ok(archiveBtn, "expected Archive button");
      const k1 = Object.keys(archiveBtn).find((k) => k.startsWith("__reactProps$"))!;
      await act(async () => {
        (archiveBtn[k1] as { onClick: () => void }).onClick();
        await new Promise((r) => setTimeout(r, 20));
      });
      const confirmButtons = findButtons().filter((b) => (b.textContent ?? "").trim() === "Archive");
      const confirmBtn = confirmButtons[confirmButtons.length - 1];
      assert.ok(confirmBtn && confirmBtn !== archiveBtn, "expected Archive confirmation button");
      const k2 = Object.keys(confirmBtn).find((k) => k.startsWith("__reactProps$"))!;
      await act(async () => {
        (confirmBtn[k2] as { onClick: () => void }).onClick();
        await new Promise((r) => setTimeout(r, 30));
      });
      assert.equal(deleteCalled, true, "expected DELETE request on Archive confirm");
      assert.equal(window.location.search, "", "expected archive.onSuccess to clear ?resource=");
    } finally {
      await mountedArch.unmount();
      fetchStubArch.restore();
    }
  } finally {
    fetchStub.restore();
    env.restore();
  }
});
