import test from "node:test";
import assert from "node:assert/strict";
import { act } from "react";
import type { MeshSource, Project } from "../src/api/types";
import { ProjectProvider } from "../src/ui";
import { MeshExtractorScreen } from "../src/screens/MeshExtractor";
import { installBrowserEnv, makeQueryClient, mountWithQuery, stubFetch } from "./test_env";

const PROJECT: Project = {
  id: "proj-mesh-pag",
  slug: "proj-mesh-pag",
  name: "Pagination Test Project",
  description: null,
  created_by: "dev",
  created_at: "2026-01-01",
  role: "operator",
};

const GEOMETRY = {
  frame: "PHercParis4:L2",
  voxel_um: 9.6,
  origin_xyz: [0, 0, 0],
  spacing_xyz: [32, 32, 32],
  shape_zyx: [8, 8, 8],
  sheet_step: 1.0,
};

const PAGE_1_SOURCE: MeshSource = {
  id: "asset:field-1",
  name: "Field One",
  kind: "npy",
  available: true,
  reason: null,
  diagnostic: true,
  geometry: GEOMETRY,
  shape_zyx: [8, 8, 8],
  url: null,
};

const PAGE_2_SOURCE: MeshSource = {
  id: "asset:field-2",
  name: "Field Two",
  kind: "npy",
  available: true,
  reason: null,
  diagnostic: true,
  geometry: null,
  shape_zyx: [8, 8, 8],
  url: null,
};

const REGISTERED_STREAM: MeshSource = {
  id: "asset:stream-new",
  name: "Stream New",
  kind: "zarr",
  available: true,
  reason: null,
  diagnostic: true,
  geometry: GEOMETRY,
  shape_zyx: [8, 8, 8],
  url: "https://huggingface.co/datasets/LimeGS/field",
};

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

async function flushMicrotasks(ticks = 6): Promise<void> {
  for (let i = 0; i < ticks; i++) {
    await act(async () => {
      await Promise.resolve();
    });
  }
}

test("MeshExtractorScreen fetches only page 1 on mount, loads page 2 on Load more, and invalidates on refresh and stream registration", async () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  const meshSourceCursors: (string | null)[] = [];
  let registered = false;

  const fetchStub = stubFetch((input, init) => {
    const rawUrl = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const url = new URL(rawUrl, "http://localhost:5173");
    const method = (init?.method ?? "GET").toUpperCase();

    if (url.pathname.endsWith("/mesh-sources") && method === "GET") {
      const cursor = url.searchParams.get("cursor");
      meshSourceCursors.push(cursor);
      if (!cursor) {
        return new Response(JSON.stringify({ sources: [PAGE_1_SOURCE], next_cursor: "cursor-page-2" }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          sources: registered ? [PAGE_2_SOURCE, REGISTERED_STREAM] : [PAGE_2_SOURCE],
          next_cursor: null,
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }
    if (url.pathname.endsWith("/mesh-streams") && method === "POST") {
      registered = true;
      return new Response(JSON.stringify(REGISTERED_STREAM), {
        status: 201,
        headers: { "content-type": "application/json" },
      });
    }
    if (url.pathname.endsWith("/resources")) {
      return new Response(JSON.stringify({ resources: [], next_cursor: null }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }
    if (url.pathname.endsWith("/engine/runs")) {
      return new Response(JSON.stringify({ runs: [], next_cursor: null }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }
    if (url.pathname.endsWith("/mesh-field-range")) {
      return new Response(JSON.stringify({ available: true, phi_min: 0, phi_max: 5, shape_zyx: [8, 8, 8] }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }
    return new Response(JSON.stringify({}), { status: 200, headers: { "content-type": "application/json" } });
  });

  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <MeshExtractorScreen />
      </ProjectProvider>,
      client,
    );
    try {
      await flushMicrotasks();
      const root = mounted.container as unknown as TestNode;

      // 1. Only page 1 was fetched on mount (did not drain page 2).
      assert.deepEqual(meshSourceCursors, [null]);
      const getOptionValues = () => {
        const select = collectNodes(
          root,
          (n) => n.tagName === "SELECT" && n.getAttribute?.("aria-label") === "Field source",
        )[0];
        assert.ok(select, "Expected Field source select");
        return collectNodes(select, (n) => n.tagName === "OPTION").map((o) => o.getAttribute?.("value") ?? "");
      };
      assert.deepEqual(getOptionValues(), ["", "asset:field-1"]);

      // 2. Clicking "Load more" fetches page 2 using next_cursor and appends sources.
      const loadMoreBtn = collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent?.trim() === "Load more")[0];
      assert.ok(loadMoreBtn, "Expected Load more button when next_cursor is present");
      await act(async () => {
        (getReactProps(loadMoreBtn).onClick as () => void)();
      });
      await flushMicrotasks();
      assert.deepEqual(meshSourceCursors, [null, "cursor-page-2"]);
      assert.deepEqual(getOptionValues(), ["", "asset:field-1", "asset:field-2"]);

      // Load more button disappears once next_cursor is null.
      const loadMoreAfter = collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent?.trim() === "Load more");
      assert.equal(loadMoreAfter.length, 0);

      // 3. Manual "Refresh sources" invalidates cached pages and triggers refetch.
      const countBeforeRefresh = meshSourceCursors.length;
      const refreshBtn = collectNodes(
        root,
        (n) => n.tagName === "BUTTON" && n.textContent?.trim() === "Refresh sources",
      )[0];
      assert.ok(refreshBtn, "Expected Refresh sources button");
      await act(async () => {
        (getReactProps(refreshBtn).onClick as () => void)();
      });
      await flushMicrotasks();
      assert.ok(meshSourceCursors.length > countBeforeRefresh, "Expected Refresh sources to refetch catalog");

      // 4. Registering a stream invalidates cached pages and selects the new stream.
      const countBeforeRegister = meshSourceCursors.length;
      const urlInput = collectNodes(
        root,
        (n) => n.tagName === "INPUT" && n.getAttribute?.("placeholder") === "https://…/field.zarr",
      )[0];
      assert.ok(urlInput, "Expected Public stream URL input");
      await act(async () => {
        (getReactProps(urlInput).onChange as (e: { target: { value: string } }) => void)({
          target: { value: REGISTERED_STREAM.url! },
        });
      });
      const registerBtn = collectNodes(
        root,
        (n) => n.tagName === "BUTTON" && n.textContent?.trim() === "Register stream",
      )[0];
      assert.ok(registerBtn, "Expected Register stream button");
      await act(async () => {
        (getReactProps(registerBtn).onClick as () => void)();
      });
      await flushMicrotasks(10);
      assert.ok(meshSourceCursors.length > countBeforeRegister, "Expected stream registration to invalidate catalog");
      assert.ok(getOptionValues().includes(REGISTERED_STREAM.id), "Expected newly registered stream in options");
    } finally {
      await mounted.unmount();
    }
  } finally {
    fetchStub.restore();
    env.restore();
  }
});
