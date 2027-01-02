import test from "node:test";
import assert from "node:assert/strict";
import { act } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import type { Resource } from "../src/api/types";
import { FlatteningControls, OptionalCtVolumeField } from "../src/components/NativeMeshControls";
import {
  filterAvailableResources,
  useEngineCapabilities,
  useIdempotentNativeSubmit,
} from "../src/components/nativeMeshHooks";
import { MeshFlattenerScreen } from "../src/screens/MeshFlattener";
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

function makeResource(overrides: Partial<Resource> = {}): Resource {
  return {
    id: "res-1",
    project_id: "p1",
    name: "Scroll CT",
    kind: "ct",
    status: "AVAILABLE",
    tags: [],
    created_by: "op",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    latest_revision_id: "rev-1",
    latest_revision_no: 2,
    verification_scope: null,
    ...overrides,
  };
}

test("filterAvailableResources filters by AVAILABLE status, latest_revision_id, and optional kind", () => {
  const resources: Resource[] = [
    makeResource({ id: "ct-ok", kind: "ct", status: "AVAILABLE", latest_revision_id: "rev-ct-1" }),
    makeResource({ id: "ct-pending", kind: "ct", status: "PENDING", latest_revision_id: "rev-ct-2" }),
    makeResource({ id: "ct-norev", kind: "ct", status: "AVAILABLE", latest_revision_id: null }),
    makeResource({ id: "mesh-ok", kind: "mesh", status: "AVAILABLE", latest_revision_id: "rev-mesh-1" }),
    makeResource({ id: "field-ok", kind: "field", status: "AVAILABLE", latest_revision_id: "rev-field-1" }),
  ];

  assert.deepEqual(filterAvailableResources(undefined), []);
  assert.deepEqual(filterAvailableResources([]), []);
  assert.deepEqual(
    filterAvailableResources(resources).map((r) => r.id),
    ["ct-ok", "mesh-ok", "field-ok"],
  );
  assert.deepEqual(
    filterAvailableResources(resources, "ct").map((r) => r.id),
    ["ct-ok"],
  );
  assert.deepEqual(
    filterAvailableResources(resources, "mesh").map((r) => r.id),
    ["mesh-ok"],
  );
});

test("FlatteningControls renders normal CUDA-gated and locked fibre-slim modes with exact labels", () => {
  const unauthHtml = renderToStaticMarkup(
    <FlatteningControls
      flattening="slim"
      onFlatteningChange={() => {}}
      pitchUm="19.2"
      onPitchUmChange={() => {}}
      cudaAllowed={false}
    />,
  );
  assert.ok(unauthHtml.includes('class="grid gap-3 sm:grid-cols-2"'));
  assert.ok(unauthHtml.includes("Flattening algorithm"));
  assert.ok(unauthHtml.includes("Pixel pitch (µm)"));
  assert.ok(unauthHtml.includes('aria-label="Flattening algorithm"'));
  assert.ok(unauthHtml.includes('aria-label="Pixel pitch"'));
  assert.ok(unauthHtml.includes('placeholder="19.2"'));
  assert.ok(unauthHtml.includes('<option value="slim" selected="">C++ CPU SLIM</option>'));
  assert.ok(unauthHtml.includes('<option value="lscm">C++ LSCM</option>'));
  assert.ok(unauthHtml.includes('<option value="fibre-slim">C++ Fibre-aligned SLIM</option>'));
  assert.ok(unauthHtml.includes('<option value="cuda-slim" disabled="">C++ CUDA SLIM (FP64) (unauthorized)</option>'));

  const authHtml = renderToStaticMarkup(
    <FlatteningControls
      flattening="cuda-slim"
      onFlatteningChange={() => {}}
      pitchUm="9.6"
      onPitchUmChange={() => {}}
      cudaAllowed={true}
    />,
  );
  assert.ok(authHtml.includes('<option value="cuda-slim" selected="">C++ CUDA SLIM (FP64)</option>'));
  assert.ok(!authHtml.includes("(unauthorized)"));

  const lockedHtml = renderToStaticMarkup(
    <FlatteningControls
      flattening="slim"
      onFlatteningChange={() => {}}
      pitchUm="19.2"
      onPitchUmChange={() => {}}
      cudaAllowed={true}
      lockedFibreSlim={true}
    />,
  );
  assert.ok(
    lockedHtml.includes('<option value="fibre-slim" selected="">C++ Fibre-aligned SLIM (extract-sheet)</option>'),
  );
  assert.ok(!lockedHtml.includes("C++ CPU SLIM"));
  assert.ok(!lockedHtml.includes("C++ CUDA SLIM"));
});

test("OptionalCtVolumeField renders custom labels, options, and error notice", () => {
  const ctAssets = [
    makeResource({ id: "ct-1", name: "Paris4 CT", latest_revision_id: "rev-1", latest_revision_no: 3 }),
  ];
  const html = renderToStaticMarkup(
    <OptionalCtVolumeField
      label="Optional CT volume"
      hint="Attach a CT asset to sample TIFXYZ texture layers."
      ariaLabel="Optional CT volume"
      emptyOptionLabel="None (UV + XYZ/normals/mask only)"
      value=""
      onChange={() => {}}
      assets={ctAssets}
      error={new Error("failed to load")}
      onRetry={() => {}}
    />,
  );
  assert.ok(html.includes("Optional CT volume"));
  assert.ok(html.includes("Attach a CT asset to sample TIFXYZ texture layers."));
  assert.ok(html.includes('aria-label="Optional CT volume"'));
  assert.ok(html.includes("None (UV + XYZ/normals/mask only)"));
  assert.ok(html.includes('<option value="rev-1">Paris4 CT · v3</option>'));
  assert.ok(html.includes("failed to load"));
});

test("useEngineCapabilities reads engine-capabilities query and computes CUDA and online fetch flags", async () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  try {
    const qc = makeQueryClient();
    qc.setQueryData(["engine-capabilities"], {
      engine: {
        cudss_authorized: true,
        surface_cuda_authorized: true,
        surface_cuda_probe_matches: false,
        online_fetch_authorized: true,
      },
    });

    let snapshot: ReturnType<typeof useEngineCapabilities> | null = null;
    function Harness() {
      snapshot = useEngineCapabilities();
      return null;
    }

    const mounted = await mountWithQuery(<Harness />, qc);
    try {
      assert.ok(snapshot);
      assert.equal(snapshot.cudssOk, true);
      assert.equal(snapshot.surfCudaOk, false);
      assert.equal(snapshot.onlineFetchOk, true);

      await act(async () => {
        qc.setQueryData(["engine-capabilities"], {
          engine: {
            cudss_authorized: false,
            surface_cuda_authorized: true,
            surface_cuda_probe_matches: true,
            online_fetch_authorized: false,
          },
        });
        await new Promise((resolve) => setTimeout(resolve, 0));
      });
      assert.equal(snapshot.cudssOk, false);
      assert.equal(snapshot.surfCudaOk, true);
      assert.equal(snapshot.onlineFetchOk, false);
    } finally {
      await mounted.unmount();
    }
  } finally {
    env.restore();
  }
});

test("useIdempotentNativeSubmit reuses key on identical retry, mints new key on change/reset, locks concurrent submits, and handles beforeSubmit/scroll", async () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  try {
    const qc = makeQueryClient();
    let apiHandle: ReturnType<typeof useIdempotentNativeSubmit> | null = null;
    function Harness() {
      apiHandle = useIdempotentNativeSubmit();
      return null;
    }

    const mounted = await mountWithQuery(<Harness />, qc);
    try {
      assert.ok(apiHandle);
      const seenKeys: string[] = [];

      // 1. Failing submission mints a key and captures error
      await act(async () => {
        await apiHandle!.run({
          fingerprint: ["p1", { level: 0 }],
          submit: async (key) => {
            seenKeys.push(key);
            throw new Error("transient failure");
          },
          onSuccess: () => {
            assert.fail("onSuccess should not run on failure");
          },
        });
      });
      assert.equal(seenKeys.length, 1);
      assert.equal((apiHandle.error as Error)?.message, "transient failure");
      assert.equal(env.scrollCalls.length, 0);

      // 2. Retrying identical fingerprint reuses the exact same key
      await act(async () => {
        await apiHandle!.run({
          fingerprint: ["p1", { level: 0 }],
          submit: async (key) => {
            seenKeys.push(key);
            throw new Error("transient failure 2");
          },
          onSuccess: () => {},
        });
      });
      assert.equal(seenKeys.length, 2);
      assert.equal(seenKeys[1], seenKeys[0]);

      // 3. Changing payload mints a new key
      await act(async () => {
        await apiHandle!.run({
          fingerprint: ["p1", { level: 1 }],
          submit: async (key) => {
            seenKeys.push(key);
            throw new Error("transient failure 3");
          },
          onSuccess: () => {},
        });
      });
      assert.equal(seenKeys.length, 3);
      assert.notEqual(seenKeys[2], seenKeys[1]);

      // 4. Explicit resetRetryKey (project switch) mints a new key even for same fingerprint
      await act(async () => {
        apiHandle!.resetRetryKey();
      });
      let succeededId = "";
      await act(async () => {
        await apiHandle!.run({
          fingerprint: ["p1", { level: 1 }],
          submit: async (key) => {
            seenKeys.push(key);
            return { run_id: "run-ok" };
          },
          onSuccess: (res) => {
            succeededId = res.run_id;
          },
        });
      });
      assert.equal(seenKeys.length, 4);
      assert.notEqual(seenKeys[3], seenKeys[2]);
      assert.equal(succeededId, "run-ok");
      assert.deepEqual(env.scrollCalls, [{ top: 0, behavior: "smooth" }]);

      // 5. beforeSubmit failure aborts before calling submit
      let submitCalled = false;
      await act(async () => {
        await apiHandle!.run({
          beforeSubmit: async () => {
            throw new Error("geometry save failed");
          },
          fingerprint: ["p1", { level: 2 }],
          submit: async () => {
            submitCalled = true;
            return { run_id: "never" };
          },
          onSuccess: () => {},
        });
      });
      assert.equal(submitCalled, false);
      assert.equal((apiHandle.error as Error)?.message, "geometry save failed");

      // 6. Concurrent call while in-flight is blocked by submitLock
      let resolveInFlight!: (value: { run_id: string }) => void;
      let calls = 0;
      const inFlight = new Promise<{ run_id: string }>((resolve) => {
        resolveInFlight = resolve;
      });
      await act(async () => {
        const first = apiHandle!.run({
          fingerprint: ["p1", { level: 3 }],
          submit: async () => {
            calls += 1;
            return inFlight;
          },
          onSuccess: () => {},
        });
        const second = apiHandle!.run({
          fingerprint: ["p1", { level: 3 }],
          submit: async () => {
            calls += 1;
            return { run_id: "dup" };
          },
          onSuccess: () => {},
        });
        assert.equal(await second, undefined);
        resolveInFlight({ run_id: "first" });
        await first;
      });
      assert.equal(calls, 1);
    } finally {
      await mounted.unmount();
    }
  } finally {
    env.restore();
  }
});

test("MeshFlattenerScreen reuses Idempotency-Key across failed retry and mints a new key when pitch changes", async () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-flattener");
  const seenHeaders: string[] = [];
  let attempt = 0;
  const fetchStub = stubFetch(async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes("/mesh-flatten")) {
      attempt += 1;
      const headers = new Headers(init?.headers);
      seenHeaders.push(headers.get("Idempotency-Key") ?? "");
      if (attempt <= 2) {
        return new Response(JSON.stringify({ detail: "temporary error" }), {
          status: 503,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response(
        JSON.stringify({
          run_id: "flat-1",
          attempt_id: "a1",
          operation: "flatten",
          command: "flatten",
          status: "QUEUED",
          binary_sha256: "b".repeat(64),
          products: {},
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }
    return new Response(JSON.stringify({ runs: [], next_cursor: null }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  });

  try {
    const project = {
      id: "p1",
      slug: "p1",
      name: "Project 1",
      description: null,
      created_by: "op",
      created_at: "2026-01-01T00:00:00Z",
      role: "operator",
    };
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [project] });
    qc.setQueryData(["mesh-flattener-engine-runs", "p1"], { runs: [], next_cursor: null });
    qc.setQueryData(["mesh-flattener-resources", "p1"], {
      resources: [makeResource({ id: "mesh-1", kind: "mesh", name: "Sheet OBJ", latest_revision_id: "rev-mesh-1" })],
    });
    qc.setQueryData(["engine-capabilities"], { engine: { cudss_authorized: true } });

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <MeshFlattenerScreen />
      </ProjectProvider>,
      qc,
    );
    try {
      const root = mounted.container as unknown as TestNode;
      const sourceSelect = collectNodes(
        root,
        (n) => n.tagName === "SELECT" && n.getAttribute?.("aria-label") === "Source type",
      )[0];
      await act(async () => {
        (getReactProps(sourceSelect).onChange as (e: { target: { value: string } }) => void)({
          target: { value: "asset" },
        });
      });
      const meshSelect = collectNodes(
        root,
        (n) => n.tagName === "SELECT" && n.getAttribute?.("aria-label") === "Mesh asset",
      )[0];
      await act(async () => {
        (getReactProps(meshSelect).onChange as (e: { target: { value: string } }) => void)({
          target: { value: "rev-mesh-1" },
        });
      });

      const findLaunchButton = () =>
        collectNodes(root, (n) => n.tagName === "BUTTON" && n.textContent?.includes("Start flattening"))[0];

      // Attempt 1 (fails)
      await act(async () => {
        await (getReactProps(findLaunchButton()).onClick as () => Promise<void>)();
      });
      // Attempt 2 (retry with unchanged inputs -> same key)
      await act(async () => {
        await (getReactProps(findLaunchButton()).onClick as () => Promise<void>)();
      });
      assert.equal(seenHeaders.length, 2);
      assert.ok(seenHeaders[0].length > 0);
      assert.equal(seenHeaders[1], seenHeaders[0]);

      // Change pixel pitch -> mints new key on attempt 3
      const pitchInput = collectNodes(
        root,
        (n) => n.tagName === "INPUT" && n.getAttribute?.("aria-label") === "Pixel pitch",
      )[0];
      await act(async () => {
        (getReactProps(pitchInput).onChange as (e: { target: { value: string } }) => void)({ target: { value: "20" } });
      });
      await act(async () => {
        await (getReactProps(findLaunchButton()).onClick as () => Promise<void>)();
      });
      assert.equal(seenHeaders.length, 3);
      assert.notEqual(seenHeaders[2], seenHeaders[1]);
    } finally {
      await mounted.unmount();
    }
  } finally {
    fetchStub.restore();
    env.restore();
  }
});
