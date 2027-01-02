import test from "node:test";
import assert from "node:assert/strict";
import { act } from "react";
import { ExplorerScreen } from "../src/screens/Explorer";
import { ProjectProvider } from "../src/ui";
import type { Project, Resource, ResourceDetail } from "../src/api/types";
import { installBrowserEnv, makeQueryClient, mountWithQuery, stubFetch } from "./test_env";

const PROJECT: Project = {
  id: "proj-1",
  slug: "proj-1",
  name: "Test Project",
  description: null,
  created_by: "dev",
  created_at: "2026-01-01T00:00:00Z",
  role: "admin",
};

interface TestNode {
  tagName?: string;
  nodeType?: number;
  textContent?: string;
  value?: string;
  type?: string;
  childNodes?: TestNode[];
  getAttribute?: (name: string) => string | null;
  [key: string]: unknown;
}

function collectNodes(root: TestNode | undefined, predicate: (node: TestNode) => boolean, out: TestNode[] = []) {
  if (!root) return out;
  if (predicate(root)) out.push(root);
  for (const child of root.childNodes ?? []) collectNodes(child, predicate, out);
  return out;
}

function nodeText(root: TestNode | undefined): string {
  if (!root) return "";
  if (root.nodeType === 3) return root.textContent ?? "";
  return (root.childNodes ?? []).map(nodeText).join("");
}

function getReactProps(node: TestNode): Record<string, unknown> {
  const key = Object.keys(node).find((k) => k.startsWith("__reactProps$"));
  return key ? ((node[key] as Record<string, unknown>) ?? {}) : {};
}

function makeResource(overrides: Partial<Resource> = {}): Resource {
  return {
    id: "res-1",
    project_id: PROJECT.id,
    name: "scroll1_ct",
    kind: "ct",
    status: "READY",
    tags: [],
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    latest_revision_id: "rev-3",
    latest_revision_no: 3,
    verification_scope: null,
    ...overrides,
  };
}

function makeResourceDetail(resource: Resource, revisions: ResourceDetail["revisions"]): ResourceDetail {
  return {
    ...resource,
    latest_revision: null,
    revisions,
  };
}

async function flush(ms = 20) {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });
}

test("ExplorerScreen auto-selects latest revision, updates axis labels across planes, and falls back when latest_revision_id is absent", async () => {
  const env = installBrowserEnv("http://localhost:5173/explorer");
  const resourceWithLatest = makeResource();
  const resourceWithoutLatest = makeResource({
    id: "res-2",
    name: "legacy_ct",
    latest_revision_id: null,
    latest_revision_no: null,
  });

  const detail1 = makeResourceDetail(resourceWithLatest, [
    { id: "rev-1", revision_no: 1, content_sha256: "a", bytes: 1000, created_at: "2026-01-01T10:00:00Z" },
    { id: "rev-3", revision_no: 3, content_sha256: "c", bytes: 3000, created_at: "2026-01-01T12:00:00Z" },
  ]);
  const detail2 = makeResourceDetail(resourceWithoutLatest, [
    { id: "rev-10", revision_no: 1, content_sha256: "x", bytes: 1000, created_at: "2026-01-01T10:00:00Z" },
    { id: "rev-12", revision_no: 2, content_sha256: "y", bytes: 2000, created_at: "2026-01-01T11:00:00Z" },
  ]);

  const fetchStub = stubFetch((rawUrl) => {
    const url = String(rawUrl);
    if (url.includes("/resources/res-1")) return new Response(JSON.stringify(detail1), { status: 200 });
    if (url.includes("/resources/res-2")) return new Response(JSON.stringify(detail2), { status: 200 });
    if (url.includes("/array")) {
      return new Response(
        JSON.stringify({
          level: "0",
          levels: ["0", "1"],
          shape_zyx: [128, 256, 320],
          chunks_zyx: [32, 64, 64],
          dtype: "uint16",
        }),
        { status: 200 },
      );
    }
    if (url.includes("/tiles")) {
      return new Response(new Uint8Array([137, 80, 78, 71]), {
        status: 200,
        headers: { "content-type": "image/png" },
      });
    }
    return new Response("{}", { status: 200 });
  });

  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    client.setQueryData(["artifacts", PROJECT.id], { artifacts: [] });
    client.setQueryData(["resources", PROJECT.id], { resources: [resourceWithLatest, resourceWithoutLatest] });

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <ExplorerScreen />
      </ProjectProvider>,
      client,
    );
    try {
      const root = mounted.container as unknown as TestNode;
      const selects = collectNodes(root, (n) => n.tagName === "SELECT");
      assert.equal(selects.length, 2, "expected Artifact and Asset revision selects");

      // Pick managed asset with latest_revision_id -> immediately selects rev-3 and loads tile
      const assetOnChange = getReactProps(selects[1]).onChange as (event: { target: { value: string } }) => void;
      await act(async () => {
        assetOnChange({ target: { value: "res-1" } });
      });
      await flush();

      const updatedSelects = collectNodes(root, (n) => n.tagName === "SELECT");
      const revisionSelect = updatedSelects[2];
      assert.ok(revisionSelect, "expected Revision select to appear");
      assert.equal(getReactProps(revisionSelect).value, "rev-3");

      const imgs = collectNodes(root, (n) => n.tagName === "IMG");
      assert.equal(imgs.length, 1, "expected tile image to render automatically");

      // Verify XY labels and caption
      let text = nodeText(root);
      assert.ok(text.includes("X across · Y down at Z"));
      assert.ok(text.includes("Index (Z)"));
      assert.ok(text.includes("Y start"));
      assert.ok(text.includes("Y end"));
      assert.ok(text.includes("X start"));
      assert.ok(text.includes("X end"));
      assert.ok(text.includes("XY · Z 0 · Y 0–256 · X 0–320 · missing chunks render red"));

      // Switch to XZ plane
      const xzButton = collectNodes(root, (n) => n.tagName === "BUTTON" && nodeText(n) === "XZ")[0];
      assert.ok(xzButton, "expected XZ plane button");
      await act(async () => {
        (getReactProps(xzButton).onClick as () => void)();
      });
      await flush();

      text = nodeText(root);
      assert.ok(text.includes("X across · Z down at Y"));
      assert.ok(text.includes("Index (Y)"));
      assert.ok(text.includes("Z start"));
      assert.ok(text.includes("Z end"));
      assert.ok(text.includes("X start"));
      assert.ok(text.includes("X end"));
      assert.ok(text.includes("XZ · Y 0 · Z 0–128 · X 0–320 · missing chunks render red"));

      // Switch to YZ plane
      const yzButton = collectNodes(root, (n) => n.tagName === "BUTTON" && nodeText(n) === "YZ")[0];
      assert.ok(yzButton, "expected YZ plane button");
      await act(async () => {
        (getReactProps(yzButton).onClick as () => void)();
      });
      await flush();

      text = nodeText(root);
      assert.ok(text.includes("Y across · Z down at X"));
      assert.ok(text.includes("Index (X)"));
      assert.ok(text.includes("Z start"));
      assert.ok(text.includes("Z end"));
      assert.ok(text.includes("Y start"));
      assert.ok(text.includes("Y end"));
      assert.ok(text.includes("YZ · X 0 · Z 0–128 · Y 0–256 · missing chunks render red"));

      // Pick managed asset WITHOUT latest_revision_id -> falls back to newest revision (rev-12)
      const assetSelectNow = collectNodes(root, (n) => n.tagName === "SELECT")[1];
      await act(async () => {
        (getReactProps(assetSelectNow).onChange as (event: { target: { value: string } }) => void)({
          target: { value: "res-2" },
        });
      });
      await flush();

      const revSelectAfterFallback = collectNodes(root, (n) => n.tagName === "SELECT")[2];
      assert.equal(getReactProps(revSelectAfterFallback).value, "rev-12");

      // Manually clearing Revision dropdown should stay cleared (not re-auto-selected)
      await act(async () => {
        (getReactProps(revSelectAfterFallback).onChange as (event: { target: { value: string } }) => void)({
          target: { value: "" },
        });
      });
      await flush();
      assert.equal(getReactProps(collectNodes(root, (n) => n.tagName === "SELECT")[2]).value, "");
      assert.equal(collectNodes(root, (n) => n.tagName === "IMG").length, 0);
    } finally {
      await mounted.unmount();
    }
  } finally {
    fetchStub.restore();
    env.restore();
  }
});

test("ExplorerScreen preserves previous tile during slice scrub, revokes old URL only after new URL is created, and clears preview on error", async () => {
  const env = installBrowserEnv("http://localhost:5173/explorer?artifact=art-1");

  let resolveSlice1: ((res: Response) => void) | null = null;
  let failNextTile = false;

  const fetchStub = stubFetch((rawUrl) => {
    const url = String(rawUrl);
    if (url.includes("/tiles")) {
      if (failNextTile) {
        return new Response(JSON.stringify({ code: "TILE_FAILED", message: "Tile decode failed" }), { status: 500 });
      }
      if (url.includes("index=1")) {
        return new Promise<Response>((resolve) => {
          resolveSlice1 = resolve;
        });
      }
      return new Response(new Uint8Array([1, 2, 3, 4]), {
        status: 200,
        headers: { "content-type": "image/png" },
      });
    }
    return new Response("{}", { status: 200 });
  });

  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    client.setQueryData(["artifacts", PROJECT.id], { artifacts: [] });
    client.setQueryData(["resources", PROJECT.id], { resources: [] });
    client.setQueryData(["array-info", PROJECT.id, "artifact:art-1", "0"], {
      level: "0",
      levels: ["0"],
      shape_zyx: [10, 64, 64],
      chunks_zyx: [1, 32, 32],
      dtype: "uint8",
    });

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <ExplorerScreen />
      </ProjectProvider>,
      client,
    );
    try {
      const root = mounted.container as unknown as TestNode;
      await flush();

      // Slice 0 rendered
      const initialImgs = collectNodes(root, (n) => n.tagName === "IMG");
      assert.equal(initialImgs.length, 1);
      const firstUrl = initialImgs[0].getAttribute?.("src");
      assert.equal(firstUrl, "blob:mock-1");
      assert.deepEqual(env.revokedUrls, []);

      // Scrub slider to index 1
      const rangeInput = collectNodes(
        root,
        (n) => n.tagName === "INPUT" && (n.getAttribute?.("type") === "range" || n.type === "range"),
      )[0];
      assert.ok(rangeInput, "expected range slider");

      await act(async () => {
        (getReactProps(rangeInput).onChange as (event: { target: { value: string } }) => void)({
          target: { value: "1" },
        });
      });

      // Immediately after scrub (during debounce) and after debounce (while request in flight):
      // previous tile stays mounted, no Loading replacement, Updating tile badge shown, URL not revoked yet
      assert.equal(collectNodes(root, (n) => n.tagName === "IMG").length, 1);
      assert.equal(collectNodes(root, (n) => n.tagName === "IMG")[0].getAttribute?.("src"), firstUrl);
      assert.ok(nodeText(root).includes("Updating tile"));
      assert.ok(!nodeText(root).includes("Rendering tile"));
      assert.deepEqual(env.revokedUrls, []);

      // Wait for 120ms debounce so tile request for index=1 is in flight
      await flush(160);
      assert.ok(resolveSlice1, "expected in-flight tile request for index=1");
      assert.equal(collectNodes(root, (n) => n.tagName === "IMG").length, 1);
      assert.equal(collectNodes(root, (n) => n.tagName === "IMG")[0].getAttribute?.("src"), firstUrl);
      assert.ok(nodeText(root).includes("Updating tile"));
      assert.ok(!nodeText(root).includes("Rendering tile"));
      assert.deepEqual(env.revokedUrls, []);

      // Resolve slice 1 -> new URL created, then old URL revoked
      await act(async () => {
        resolveSlice1!(
          new Response(new Uint8Array([5, 6, 7, 8, 9]), {
            status: 200,
            headers: { "content-type": "image/png" },
          }),
        );
      });
      await flush();

      const nextImgs = collectNodes(root, (n) => n.tagName === "IMG");
      assert.equal(nextImgs.length, 1);
      assert.equal(nextImgs[0].getAttribute?.("src"), "blob:mock-2");
      assert.deepEqual(env.objectUrls, ["blob:mock-1", "blob:mock-2"]);
      assert.deepEqual(env.revokedUrls, ["blob:mock-1"]);
      assert.ok(!nodeText(root).includes("Updating tile"));

      // Trigger a tile error on slice 2 -> stale preview cleared, blob revoked, ErrorNotice shown
      failNextTile = true;
      await act(async () => {
        (getReactProps(rangeInput).onChange as (event: { target: { value: string } }) => void)({
          target: { value: "2" },
        });
      });
      await flush(180);
      await flush(30);

      assert.equal(collectNodes(root, (n) => n.tagName === "IMG").length, 0);
      assert.deepEqual(env.revokedUrls, ["blob:mock-1", "blob:mock-2"]);
      const alerts = collectNodes(root, (n) => n.getAttribute?.("role") === "alert");
      assert.ok(alerts.length >= 1, "expected ErrorNotice alert on tile failure");
    } finally {
      await mounted.unmount();
    }
  } finally {
    fetchStub.restore();
    env.restore();
  }
});

test("ExplorerScreen does not render Rendering tile spinner for a 2D array", async () => {
  const env = installBrowserEnv("http://localhost:5173/explorer?artifact=art-2d");
  const fetchStub = stubFetch(() => new Response("{}", { status: 200 }));
  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    client.setQueryData(["artifacts", PROJECT.id], { artifacts: [] });
    client.setQueryData(["resources", PROJECT.id], { resources: [] });
    client.setQueryData(["array-info", PROJECT.id, "artifact:art-2d", "0"], {
      level: "0",
      levels: ["0"],
      shape_zyx: [64, 64],
      chunks_zyx: [32, 32],
      dtype: "uint8",
    });

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <ExplorerScreen />
      </ProjectProvider>,
      client,
    );
    try {
      const root = mounted.container as unknown as TestNode;
      await flush();
      const text = nodeText(root);
      assert.ok(text.includes("This array is not 3D"));
      assert.ok(!text.includes("Rendering tile"));
      assert.equal(collectNodes(root, (n) => n.tagName === "IMG").length, 0);
    } finally {
      await mounted.unmount();
    }
  } finally {
    fetchStub.restore();
    env.restore();
  }
});
