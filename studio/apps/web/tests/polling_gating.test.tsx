import test from "node:test";
import assert from "node:assert/strict";
import { act } from "react";
import { QueryClient } from "@tanstack/react-query";
import type { Project } from "../src/api/types";
import { ProjectProvider } from "../src/ui";
import { AdminScreen } from "../src/screens/Admin";
import { RunsScreen } from "../src/screens/Runs";
import { ResourcesScreen } from "../src/screens/Resources";
import { ExperimentsScreen } from "../src/screens/Experiments";
import { installBrowserEnv, mountWithQuery, stubFetch } from "./test_env";

const ADMIN_PROJECT: Project = {
  id: "proj-1",
  slug: "proj-1",
  name: "Scroll Project",
  description: null,
  created_by: "dev",
  created_at: "2026-01-01T00:00:00Z",
  role: "admin",
};

function makeInfiniteGcClient(project: Project = ADMIN_PROJECT): QueryClient {
  const qc = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: 5_000, gcTime: Infinity },
      mutations: { retry: false },
    },
  });
  qc.setQueryData(["projects", "dev"], { projects: [project] });
  return qc;
}

async function flushMicrotasks(tick?: (ms: number) => void, rounds = 8) {
  for (let i = 0; i < rounds; i += 1) {
    await act(async () => {
      tick?.(0);
      await Promise.resolve();
    });
  }
}

function findButtons(node: { tagName?: string; childNodes?: unknown[]; textContent?: string }): Array<typeof node> {
  const out: Array<typeof node> = [];
  if (node.tagName === "BUTTON") out.push(node);
  for (const child of (node.childNodes ?? []) as Array<typeof node>) {
    out.push(...findButtons(child));
  }
  return out;
}

async function clickElement(el: unknown, tick?: (ms: number) => void) {
  const record = el as Record<string, Record<string, unknown>>;
  const propKey = Object.keys(record).find((k) => k.startsWith("__reactProps$"));
  const props = propKey ? record[propKey] : null;
  const onClick = props?.onClick as ((event?: unknown) => void) | undefined;
  await act(async () => {
    onClick?.({ preventDefault() {}, stopPropagation() {} });
    await Promise.resolve();
  });
  await flushMicrotasks(tick);
}

test("AdminScreen fires only 4 mount queries on runtimes tab, sends 0 idle requests over 60s, and gates restores polling", async (t) => {
  const env = installBrowserEnv("http://localhost:5173/admin");
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval"] });

  let restoreState = "COMPLETED";
  const mock = stubFetch((rawUrl) => {
    const url = String(rawUrl);
    if (url.includes("/v1/capabilities")) return new Response(JSON.stringify({ platform: "linux" }));
    if (url.includes("/v1/admin/runtimes")) return new Response(JSON.stringify({ runtimes: [] }));
    if (url.includes("/v1/admin/workers")) {
      return new Response(
        JSON.stringify({
          workers: [
            {
              id: "w1",
              name: "worker-1",
              status: "ONLINE",
              hostname: "host-1",
              capabilities: {},
              last_heartbeat: "2026-01-01T00:00:00Z",
              started_at: "2026-01-01T00:00:00Z",
            },
          ],
        }),
      );
    }
    if (url.includes("/storage/roots")) {
      return new Response(
        JSON.stringify({
          roots: [],
          usage: { run_count: 2, workspace_bytes: 1024, published_bytes: 512, reserved_bytes: 128, pin_count: 3 },
        }),
      );
    }
    if (url.includes("/storage/pins")) return new Response(JSON.stringify({ pins: [] }));
    if (url.includes("/storage/reservations")) return new Response(JSON.stringify({ reservations: [] }));
    if (url.includes("/archives")) return new Response(JSON.stringify({ archives: [] }));
    if (url.includes("/restores")) {
      return new Response(
        JSON.stringify({
          restores: [
            {
              id: "rest-1",
              archive_id: "arch-12345678",
              project_id: "proj-1",
              state: restoreState,
              request: {},
              result: null,
              created_by: "dev",
              created_at: "2026-01-01T00:00:00Z",
              updated_at: "2026-01-01T00:00:00Z",
            },
          ],
        }),
      );
    }
    if (url.includes("/bookmarks")) return new Response(JSON.stringify({ bookmarks: [] }));
    if (url.includes("/v1/admin/model-tools")) return new Response(JSON.stringify({ model_tools: [] }));
    if (url.includes("/v1/admin/audit")) return new Response(JSON.stringify({ events: [] }));
    return new Response(JSON.stringify({}));
  });

  const qc = makeInfiniteGcClient();
  const mounted = await mountWithQuery(
    <ProjectProvider>
      <AdminScreen />
    </ProjectProvider>,
    qc,
  );
  try {
    await flushMicrotasks();
    const mountUrls = mock.calls.map((c) => String(c.url));
    assert.equal(mountUrls.length, 4, `Expected 4 mount queries, got: ${mountUrls.join(", ")}`);
    assert.ok(mountUrls.some((u) => u.includes("/v1/capabilities")));
    assert.ok(mountUrls.some((u) => u.includes("/v1/admin/runtimes")));
    assert.ok(mountUrls.some((u) => u.includes("/v1/admin/workers")));
    assert.ok(mountUrls.some((u) => u.includes("/storage/roots")));

    // 60-second idle window produces 0 background requests.
    const beforeIdle = mock.calls.length;
    await act(async () => {
      t.mock.timers.tick(60_000);
    });
    await flushMicrotasks();
    assert.equal(mock.calls.length, beforeIdle);

    // Workers panel exposes a manual Refresh button that triggers /v1/admin/workers.
    const workersRefreshBtn = findButtons(mounted.container).find((btn) => btn.textContent?.includes("Refresh"));
    assert.ok(workersRefreshBtn, "Expected Refresh button on Workers panel");
    const workersCountBefore = mock.calls.filter((c) => String(c.url).includes("/v1/admin/workers")).length;
    await clickElement(workersRefreshBtn);
    const workersCountAfter = mock.calls.filter((c) => String(c.url).includes("/v1/admin/workers")).length;
    assert.equal(workersCountAfter, workersCountBefore + 1);
  } finally {
    await mounted.unmount();
  }

  // Switching to storage tab with an active restore job polls restores every 8s and stops once terminal.
  restoreState = "QUEUED";
  env.setUrl("http://localhost:5173/admin?tab=storage");
  const qcStorage = makeInfiniteGcClient();
  const beforeStorage = mock.calls.length;
  const mountedStorage = await mountWithQuery(
    <ProjectProvider>
      <AdminScreen />
    </ProjectProvider>,
    qcStorage,
  );
  try {
    await flushMicrotasks();
    const storageUrls = mock.calls.slice(beforeStorage).map((c) => String(c.url));
    assert.ok(storageUrls.some((u) => u.includes("/storage/pins")));
    assert.ok(storageUrls.some((u) => u.includes("/storage/reservations")));
    assert.ok(storageUrls.some((u) => u.includes("/archives")));
    assert.ok(storageUrls.some((u) => u.includes("/restores")));
    assert.ok(!storageUrls.some((u) => u.includes("/v1/admin/audit")));
    assert.ok(!storageUrls.some((u) => u.includes("/v1/admin/model-tools")));
    assert.ok(!storageUrls.some((u) => u.includes("/bookmarks")));

    const restoresBefore = mock.calls.filter((c) => String(c.url).includes("/restores")).length;
    restoreState = "COMPLETED";
    await act(async () => {
      t.mock.timers.tick(8_000);
    });
    await flushMicrotasks();
    const restoresAfterFirstTick = mock.calls.filter((c) => String(c.url).includes("/restores")).length;
    assert.equal(restoresAfterFirstTick, restoresBefore + 1);

    // Once COMPLETED, no further restore polls fire over 60 seconds.
    await act(async () => {
      t.mock.timers.tick(60_000);
    });
    await flushMicrotasks();
    const restoresAfterIdle = mock.calls.filter((c) => String(c.url).includes("/restores")).length;
    assert.equal(restoresAfterIdle, restoresAfterFirstTick);
  } finally {
    await mountedStorage.unmount();
    mock.restore();
    env.restore();
  }
});

test("RunsScreen stops polling when all runs are terminal and polls every 4s while a run is active", async (t) => {
  const env = installBrowserEnv("http://localhost:5173/runs");
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval"] });

  let runState = "COMPLETED";
  const mock = stubFetch((rawUrl) => {
    const url = String(rawUrl);
    if (url.includes("/runs")) {
      return new Response(
        JSON.stringify({
          runs: [
            {
              id: "run-1",
              project_id: "proj-1",
              name: "Solve 1",
              operation_id: "wf.run",
              recipe_revision_id: "rev-1",
              state: runState,
              execution_state: runState,
              requested_goal: "field",
              publication_state: "NONE",
              numerical_state: "UNASSESSED",
              physical_review: "UNREVIEWED",
              revision: 1,
              stop_requested: false,
              created_by: "dev",
              created_at: "2026-01-01T00:00:00Z",
              updated_at: "2026-01-01T00:00:00Z",
              attempt_count: 1,
              latest_attempt: null,
              allowed_actions: [],
              frozen_request: {},
              plan_id: null,
            },
          ],
          total: 1,
          next_cursor: null,
        }),
      );
    }
    return new Response(JSON.stringify({}));
  });

  const qc = makeInfiniteGcClient();
  const mounted = await mountWithQuery(
    <ProjectProvider>
      <RunsScreen />
    </ProjectProvider>,
    qc,
  );
  try {
    await flushMicrotasks();
    assert.ok(mounted.container.textContent.includes("Auto-refresh · paused"));
    const countAfterMount = mock.calls.length;

    await act(async () => {
      t.mock.timers.tick(60_000);
    });
    await flushMicrotasks();
    assert.equal(mock.calls.length, countAfterMount);

    // Transition to RUNNING via manual Refresh -> polling resumes at 4s and label updates.
    runState = "RUNNING";
    const refreshBtn = findButtons(mounted.container).find((btn) => btn.textContent?.includes("Refresh"));
    assert.ok(refreshBtn);
    await clickElement(refreshBtn, (ms) => t.mock.timers.tick(ms));
    assert.ok(mounted.container.textContent.includes("Auto-refresh · 4s"));

    const countWhenRunning = mock.calls.length;
    runState = "COMPLETED";
    await act(async () => {
      t.mock.timers.tick(4_000);
    });
    await flushMicrotasks((ms) => t.mock.timers.tick(ms));
    assert.equal(mock.calls.length, countWhenRunning + 1);
    assert.ok(mounted.container.textContent.includes("Auto-refresh · paused"));

    // No further polling over 60s once terminal again.
    await act(async () => {
      t.mock.timers.tick(60_000);
    });
    await flushMicrotasks();
    assert.equal(mock.calls.length, countWhenRunning + 1);
  } finally {
    await mounted.unmount();
    mock.restore();
    env.restore();
  }
});

test("ResourcesScreen sends 0 idle requests over 60s and refreshes resources once when an active import finishes", async (t) => {
  const env = installBrowserEnv("http://localhost:5173/resources");
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval"] });

  let importState = "COMPLETED";
  const mock = stubFetch((rawUrl) => {
    const url = String(rawUrl);
    if (url.includes("/v1/capabilities")) return new Response(JSON.stringify({ engine: { queue: "worker" } }));
    if (url.includes("/imports")) {
      return new Response(
        JSON.stringify({
          imports: [
            {
              id: "imp-1",
              project_id: "proj-1",
              name: "scroll.tif",
              state: importState,
              mode: "upload",
              source: null,
              error: null,
              created_at: "2026-01-01T00:00:00Z",
              updated_at: "2026-01-01T00:00:00Z",
              result: null,
            },
          ],
        }),
      );
    }
    if (url.includes("/resources")) {
      return new Response(JSON.stringify({ resources: [], next_cursor: null }));
    }
    return new Response(JSON.stringify({}));
  });

  const qcIdle = makeInfiniteGcClient();
  const mountedIdle = await mountWithQuery(
    <ProjectProvider>
      <ResourcesScreen />
    </ProjectProvider>,
    qcIdle,
  );
  try {
    await flushMicrotasks();
    const afterMount = mock.calls.length;
    await act(async () => {
      t.mock.timers.tick(60_000);
    });
    await flushMicrotasks();
    assert.equal(mock.calls.length, afterMount);
  } finally {
    await mountedIdle.unmount();
  }

  // Active import polls imports at 2s; when it finishes, resources refreshes once and all polling stops.
  importState = "RUNNING";
  const qcActive = makeInfiniteGcClient();
  const mountedActive = await mountWithQuery(
    <ProjectProvider>
      <ResourcesScreen />
    </ProjectProvider>,
    qcActive,
  );
  try {
    await flushMicrotasks();
    const resourceCallsBefore = mock.calls.filter((c) => String(c.url).includes("/resources")).length;
    const importCallsBefore = mock.calls.filter((c) => String(c.url).includes("/imports")).length;

    importState = "COMPLETED";
    await act(async () => {
      t.mock.timers.tick(2_000);
    });
    await flushMicrotasks((ms) => t.mock.timers.tick(ms));

    const importCallsAfter = mock.calls.filter((c) => String(c.url).includes("/imports")).length;
    const resourceCallsAfter = mock.calls.filter((c) => String(c.url).includes("/resources")).length;
    assert.equal(importCallsAfter, importCallsBefore + 1);
    assert.equal(resourceCallsAfter, resourceCallsBefore + 1);

    // 60s idle window produces 0 further requests.
    const totalAfterCompletion = mock.calls.length;
    await act(async () => {
      t.mock.timers.tick(60_000);
    });
    await flushMicrotasks();
    assert.equal(mock.calls.length, totalAfterCompletion);
  } finally {
    await mountedActive.unmount();
    mock.restore();
    env.restore();
  }
});

test("ExperimentsScreen sends 0 idle requests over 60s, polls active experiments, and supports manual refresh", async (t) => {
  const env = installBrowserEnv("http://localhost:5173/experiments");
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval"] });

  let trialRunState: string | null = null;
  let expState = "FROZEN";
  const makeExperiment = () => ({
    id: "exp-1",
    project_id: "proj-1",
    name: "Sweep A",
    state: expState,
    frozen_inputs: { input_revisions: {}, base_parameters: {} },
    evaluation: { metric: "unspecified", frozen: true },
    plan: { recipe_id: "wf.run", sweep: {}, max_trials: 4, budget_seconds: null, trials: 1 },
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    trials: [
      {
        id: "tr-1",
        index: 0,
        state: expState === "FROZEN" ? "PLANNED" : "QUEUED",
        parameters: {},
        run_id: expState === "FROZEN" ? null : "run-1",
        run_state: trialRunState,
        execution_state: trialRunState,
        numerical_state: null,
        physical_review: null,
        evaluations: [],
      },
    ],
    coverage: { planned: 1, queued: expState === "FROZEN" ? 0 : 1, blocked: 0 },
  });

  const mock = stubFetch((rawUrl) => {
    const url = String(rawUrl);
    if (url.includes("/v1/recipes")) return new Response(JSON.stringify({ recipes: [] }));
    if (url.includes("/experiments/exp-1/comparison")) {
      return new Response(
        JSON.stringify({
          experiment_id: "exp-1",
          evaluation_protocol: {},
          denominators: { planned: 1 },
          trials: [],
        }),
      );
    }
    if (url.includes("/experiments/exp-1")) return new Response(JSON.stringify(makeExperiment()));
    if (url.includes("/experiments")) return new Response(JSON.stringify({ experiments: [makeExperiment()] }));
    return new Response(JSON.stringify({}));
  });

  const qc = makeInfiniteGcClient();
  const mounted = await mountWithQuery(
    <ProjectProvider>
      <ExperimentsScreen />
    </ProjectProvider>,
    qc,
  );
  try {
    await flushMicrotasks();
    const afterMount = mock.calls.length;

    // 60s idle window produces 0 background requests when FROZEN.
    await act(async () => {
      t.mock.timers.tick(60_000);
    });
    await flushMicrotasks();
    assert.equal(mock.calls.length, afterMount);

    // Manual refresh picks up a RUNNING experiment with an active trial run and resumes 6s polling.
    expState = "RUNNING";
    trialRunState = "RUNNING";
    const refreshBtn = findButtons(mounted.container).find((btn) => btn.textContent?.includes("Refresh"));
    assert.ok(refreshBtn, "Expected Refresh button on ExperimentsScreen");
    await clickElement(refreshBtn);

    const expCallsAfterRefresh = mock.calls.filter((c) => String(c.url).endsWith("/experiments")).length;
    trialRunState = "COMPLETED";
    await act(async () => {
      t.mock.timers.tick(6_000);
    });
    await flushMicrotasks();
    const expCallsAfterPoll = mock.calls.filter((c) => String(c.url).endsWith("/experiments")).length;
    assert.equal(expCallsAfterPoll, expCallsAfterRefresh + 1);

    // Once all trial runs are terminal, polling stops over a 60s window.
    await act(async () => {
      t.mock.timers.tick(60_000);
    });
    await flushMicrotasks();
    const expCallsAfterIdle = mock.calls.filter((c) => String(c.url).endsWith("/experiments")).length;
    assert.equal(expCallsAfterIdle, expCallsAfterPoll);
  } finally {
    await mounted.unmount();
    mock.restore();
    env.restore();
  }
});

test("ResourcesScreen refreshes resources when an accepted import finishes before the first imports refetch", async () => {
  const env = installBrowserEnv("http://localhost:5173/resources");
  let postDone = false;
  let resourceGetsAfterPost = 0;

  const mock = stubFetch((rawUrl, init) => {
    const url = String(rawUrl);
    const method = (init?.method ?? "GET").toUpperCase();
    if (url.includes("/v1/capabilities")) return new Response(JSON.stringify({ engine: { queue: "worker" } }));
    if (url.includes("/imports") && method === "POST") {
      postDone = true;
      return new Response(
        JSON.stringify({
          id: "imp-fast",
          project_id: "proj-1",
          name: "fast.tif",
          state: "QUEUED",
          mode: "copy",
          source: "/data/fast.tif",
          error: null,
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
          result: null,
        }),
      );
    }
    if (url.includes("/imports")) {
      return new Response(
        JSON.stringify({
          imports: postDone
            ? [
                {
                  id: "imp-fast",
                  project_id: "proj-1",
                  name: "fast.tif",
                  state: "COMPLETED",
                  mode: "copy",
                  source: "/data/fast.tif",
                  error: null,
                  created_at: "2026-01-01T00:00:00Z",
                  updated_at: "2026-01-01T00:00:01Z",
                  result: null,
                },
              ]
            : [],
        }),
      );
    }
    if (url.includes("/resources")) {
      if (postDone) resourceGetsAfterPost += 1;
      return new Response(JSON.stringify({ resources: [], next_cursor: null }));
    }
    return new Response(JSON.stringify({}));
  });

  const qc = makeInfiniteGcClient();
  const mounted = await mountWithQuery(
    <ProjectProvider>
      <ResourcesScreen />
    </ProjectProvider>,
    qc,
  );
  try {
    await flushMicrotasks();
    const findByTag = (
      node: { tagName?: string; childNodes?: unknown[]; textContent?: string },
      tag: string,
    ): Array<typeof node> => {
      const out: Array<typeof node> = [];
      if (node.tagName === tag) out.push(node);
      for (const child of (node.childNodes ?? []) as Array<typeof node>) out.push(...findByTag(child, tag));
      return out;
    };
    const getProps = (el: unknown) => {
      const record = el as Record<string, Record<string, unknown>>;
      const key = Object.keys(record).find((k) => k.startsWith("__reactProps$"));
      return key ? record[key] : null;
    };

    const form = findByTag(mounted.container, "FORM")[0];
    assert.ok(form, "Expected import form on ResourcesScreen");
    const modeSelect = findByTag(form, "SELECT")[0];
    assert.ok(modeSelect, "Expected import mode select");
    await act(async () => {
      (getProps(modeSelect)?.onChange as ((event: { target: { value: string } }) => void) | undefined)?.({
        target: { value: "copy" },
      });
      await Promise.resolve();
    });
    await flushMicrotasks();

    await act(async () => {
      (getProps(form)?.onSubmit as ((event: { preventDefault(): void }) => void) | undefined)?.({
        preventDefault() {},
      });
      await Promise.resolve();
    });
    await flushMicrotasks(undefined, 20);

    assert.equal(postDone, true);
    // 1st GET /resources comes from invalidate() in createImport.onSuccess;
    // 2nd GET /resources must come from didActiveImportFinish detecting imp-fast -> COMPLETED.
    assert.ok(
      resourceGetsAfterPost >= 2,
      `Expected >= 2 resource refetches after fast-completing import, got ${resourceGetsAfterPost}`,
    );
  } finally {
    await mounted.unmount();
    mock.restore();
    env.restore();
  }
});
