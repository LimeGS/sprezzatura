import test from "node:test";
import assert from "node:assert/strict";
import { act } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { App } from "../src/App";
import { ApiError } from "../src/api/client";
import type { Operation, Project, Recipe } from "../src/api/types";
import { ErrorBoundary } from "../src/components/ErrorBoundary";
import { NativeRunMonitor } from "../src/components/NativeRunMonitor";
import { describeError, isEngineUnavailableError, shouldRetryQuery } from "../src/errorRecovery";
import { MeshExtractorScreen } from "../src/screens/MeshExtractor";
import { PlanScreen } from "../src/screens/Plan";
import { ErrorNotice, ProjectProvider, useProject } from "../src/ui";
import { installBrowserEnv, makeQueryClient, mountWithQuery, renderWithQuery, stubFetch } from "./test_env";

const PROJECT: Project = {
  id: "proj-err",
  slug: "proj-err",
  name: "Error Recovery Project",
  description: null,
  created_by: "dev",
  created_at: "2026-01-01",
  role: "admin",
};

test("shouldRetryQuery fast-fails on 4xx and 503 ENGINE_UNAVAILABLE while preserving transient 502/504 retries", () => {
  const unavailable = new ApiError(503, "ENGINE_UNAVAILABLE", "Configure the native worker");
  const badGateway = new ApiError(502, "HTTP_502", "Bad gateway");
  const timeout = new ApiError(504, "HTTP_504", "Gateway timeout");
  const other503 = new ApiError(503, "SERVICE_BUSY", "Temporarily overloaded");
  const badReq = new ApiError(400, "BAD_REQUEST", "Invalid input");
  const netErr = new TypeError("Failed to fetch");

  assert.equal(isEngineUnavailableError(unavailable), true);
  assert.equal(isEngineUnavailableError(other503), false);
  assert.equal(isEngineUnavailableError(badGateway), false);
  assert.equal(isEngineUnavailableError(new Error("boom")), false);

  assert.equal(shouldRetryQuery(0, unavailable), false);
  assert.equal(shouldRetryQuery(0, badReq), false);

  assert.equal(shouldRetryQuery(0, badGateway), true);
  assert.equal(shouldRetryQuery(1, badGateway), true);
  assert.equal(shouldRetryQuery(2, badGateway), false);

  assert.equal(shouldRetryQuery(0, timeout), true);
  assert.equal(shouldRetryQuery(0, other503), true);
  assert.equal(shouldRetryQuery(0, netErr), true);
  assert.equal(shouldRetryQuery(2, netErr), false);
});

test("describeError maps common service, auth, network, and WebGL errors to plain language", () => {
  const engine = describeError(new ApiError(503, "ENGINE_UNAVAILABLE", "Configure worker", { hint: "no binary" }));
  assert.equal(engine.code, "ENGINE_UNAVAILABLE");
  assert.equal(engine.title, "Engine worker is unavailable");
  assert.ok(engine.guidance?.includes("offline or not configured"));
  assert.ok(engine.technicalDetails?.includes("Code: ENGINE_UNAVAILABLE"));
  assert.ok(engine.technicalDetails?.includes("Configure worker"));
  assert.ok(engine.technicalDetails?.includes("no binary"));

  const auth = describeError(new ApiError(401, "UNAUTHORIZED", "Missing token"));
  assert.equal(auth.title, "Sign-in required");
  assert.ok(auth.guidance?.includes("session"));
  assert.deepEqual(auth.recommendedAction, { kind: "reload", label: "Reload page" });

  const forbidden = describeError(new ApiError(403, "FORBIDDEN", "Viewer role"));
  assert.equal(forbidden.title, "Permission required");
  assert.ok(forbidden.guidance?.includes("permission"));

  const gateway = describeError(new ApiError(502, "HTTP_502", "Bad gateway"));
  assert.equal(gateway.title, "Studio service is temporarily unavailable");

  const genericApi = describeError(new ApiError(422, "VALIDATION", "", { field: "pitch" }));
  assert.equal(genericApi.title, "Request failed (422)");
  assert.ok(genericApi.technicalDetails?.includes("pitch"));

  const webgl = describeError(new Error("Graphics context lost. Reload the viewer."));
  assert.equal(webgl.title, "3D viewer graphics context reset");
  assert.ok(webgl.guidance?.includes("GPU graphics context"));

  const network = describeError(new TypeError("Failed to fetch"));
  assert.equal(network.title, "Could not reach Studio");
  assert.ok(network.guidance?.includes("network connection"));

  const plain = describeError(new Error(""));
  assert.equal(plain.title, "Unexpected error");
});

test("ErrorNotice renders guidance, secondaryAction, custom retryLabel, and collapsible technical details", () => {
  const html = renderToStaticMarkup(
    <ErrorNotice
      error={new ApiError(503, "ENGINE_UNAVAILABLE", "Configure worker")}
      guidance="Custom flattener guidance"
      onRetry={() => {}}
      secondaryAction={{ label: "Switch to registered .obj asset", onClick: () => {} }}
    />,
  );
  assert.ok(html.includes('role="alert"'));
  assert.ok(html.includes('aria-atomic="true"'));
  assert.ok(html.includes("Engine worker is unavailable"));
  assert.ok(html.includes("Custom flattener guidance"));
  assert.ok(html.includes("Retry"));
  assert.ok(html.includes("Switch to registered .obj asset"));
  assert.ok(!html.includes("<details"));
  assert.ok(html.includes('data-slot="collapsible"'));
  assert.ok(html.includes('aria-expanded="false"'));
  assert.ok(html.includes("Technical details"));
  assert.ok(html.includes("Copy details"));
  const detailsIdx = html.indexOf('data-slot="collapsible-content"');
  assert.ok(detailsIdx > 0);
  assert.ok(!html.slice(0, detailsIdx).includes("ENGINE_UNAVAILABLE"));
  assert.ok(html.slice(detailsIdx).includes("ENGINE_UNAVAILABLE"));

  const webglHtml = renderToStaticMarkup(
    <ErrorNotice error={new Error("Graphics context lost")} retryLabel="Reload viewer" onRetry={() => {}} />,
  );
  assert.ok(webglHtml.includes("3D viewer graphics context reset"));
  assert.ok(webglHtml.includes("Reload viewer"));
});

test("ErrorBoundary handles root and route recovery cards, resetKey transitions, and lifecycle methods", () => {
  const normal = renderToStaticMarkup(
    <ErrorBoundary variant="route" resetKey="p1:/engine">
      <div>Healthy screen</div>
    </ErrorBoundary>,
  );
  assert.ok(normal.includes("Healthy screen"));

  const fromErr = ErrorBoundary.getDerivedStateFromError(new Error("boom"));
  assert.equal(fromErr.error?.message, "boom");
  const fromStr = ErrorBoundary.getDerivedStateFromError("string boom");
  assert.equal(fromStr.error?.message, "string boom");

  let reloaded = false;
  const routeBoundary = new ErrorBoundary({
    variant: "route",
    resetKey: "p1:/viewer",
    onReload: () => {
      reloaded = true;
    },
    children: <div>Child</div>,
  });
  routeBoundary.state = { error: new Error("Screen crashed") };
  const routeHtml = renderToStaticMarkup(routeBoundary.render() as React.ReactElement);
  assert.ok(routeHtml.includes("SCREEN ERROR"));
  assert.ok(routeHtml.includes("This screen ran into an unexpected error"));
  assert.ok(routeHtml.includes("Try again"));
  assert.ok(routeHtml.includes("Reload app"));
  assert.ok(routeHtml.includes("Technical details"));
  assert.ok(routeHtml.includes("Screen crashed"));

  let nextState: { error: Error | null } | null = null;
  routeBoundary.setState = ((partial: { error: Error | null }) => {
    nextState = partial;
    routeBoundary.state = { ...routeBoundary.state, ...partial };
  }) as typeof routeBoundary.setState;

  routeBoundary.componentDidUpdate({
    variant: "route",
    resetKey: "p1:/engine",
    children: <div>Child</div>,
  });
  assert.deepEqual(nextState, { error: null });

  const rootBoundary = new ErrorBoundary({
    variant: "root",
    onReload: () => {
      reloaded = true;
    },
    children: <div>App</div>,
  });
  rootBoundary.state = { error: new Error("Root crashed") };
  const rootHtml = renderToStaticMarkup(rootBoundary.render() as React.ReactElement);
  assert.ok(rootHtml.includes("APPLICATION ERROR"));
  assert.ok(rootHtml.includes("Something went wrong while loading Studio"));
  assert.ok(rootHtml.includes("Reload app"));
  assert.ok(!rootHtml.includes("Try again"));

  const origConsoleError = console.error;
  console.error = () => {};
  try {
    rootBoundary.componentDidCatch(new Error("caught"), { componentStack: "\n at Broken" });
  } finally {
    console.error = origConsoleError;
  }

  (routeBoundary as unknown as { handleReload: () => void }).handleReload();
  assert.equal(reloaded, true);
  routeBoundary.state = { error: new Error("reset me") };
  (routeBoundary as unknown as { handleReset: () => void }).handleReset();
  assert.equal(routeBoundary.state.error, null);
});

test("NativeRunMonitor renders previously silent report and events query errors with Retry", () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-flattener");
  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    const setErr = (queryKey: unknown[], error: Error) => {
      const q = client.getQueryCache().build(client, { queryKey });
      q.setState({ status: "error", error, fetchStatus: "idle" });
    };

    client.setQueryData(["engine", PROJECT.id, "run-1"], {
      run_id: "run-1",
      attempt_id: "att-1",
      command: "flatten",
      operation: "flatten",
      status: "RUNNING",
      binary_sha256: "abc",
    });
    setErr(["engine-report", PROJECT.id, "run-1", "att-1"], new Error("Report query failed"));
    setErr(["engine-events-monitor", PROJECT.id, "run-1", "att-1", 0], new Error("Events query failed"));
    const monitorHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId={PROJECT.id} runId="run-1" />
      </ProjectProvider>,
      client,
    );
    assert.ok(monitorHtml.includes("Report query failed"));
    assert.ok(monitorHtml.includes("Events query failed"));
    assert.ok(monitorHtml.includes("Retry"));
  } finally {
    env.restore();
  }
});

test("MeshExtractorScreen renders recent runs 503 error with clickable Retry button", () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    client.setQueryData(["mesh-sources", PROJECT.id], {
      pages: [{ sources: [], next_cursor: null }],
      pageParams: [null],
    });
    client.setQueryData(["mesh-extractor-ct", PROJECT.id], { resources: [] });
    client.setQueryData(["engine-runtime"], { runtime_identity: {} });
    client.setQueryData(["engine-capabilities"], { engine: { worker_status: "OFFLINE" } });
    client
      .getQueryCache()
      .build(client, { queryKey: ["engine-history", PROJECT.id, "mesh-extractor"] })
      .setState({
        status: "error",
        error: new ApiError(503, "ENGINE_UNAVAILABLE", "Engine worker is unavailable"),
        fetchStatus: "idle",
      });

    const html = renderWithQuery(
      <ProjectProvider>
        <MeshExtractorScreen />
      </ProjectProvider>,
      client,
    );
    assert.ok(html.includes("Recent C++ extractions"));
    assert.ok(html.includes("Engine worker is unavailable"));
    assert.ok(html.includes(">Retry</button>"));
  } finally {
    env.restore();
  }
});

function collectButtons(node: { tagName?: string; childNodes: unknown[] }): Array<Record<string, unknown>> {
  const out: Array<Record<string, unknown>> = [];
  if (node.tagName === "BUTTON") out.push(node as Record<string, unknown>);
  for (const child of node.childNodes) {
    out.push(...collectButtons(child as { tagName?: string; childNodes: unknown[] }));
  }
  return out;
}

function invokeReactClick(button: Record<string, unknown>): void {
  const propsKey = Object.keys(button).find((key) => key.startsWith("__reactProps$"));
  assert.ok(propsKey, "Expected React props on rendered button");
  const props = button[propsKey] as { onClick?: () => void };
  assert.equal(typeof props.onClick, "function");
  props.onClick!();
}

test("ErrorNotice supplies built-in Reload page button for HTTP 401 and preserves caller action precedence", async () => {
  const env = installBrowserEnv("http://localhost:5173/engine");
  try {
    const authError = new ApiError(401, "UNAUTHORIZED", "Expired session");

    // Without caller-supplied actions, ErrorNotice renders a working Reload page button.
    const mounted = await mountWithQuery(<ErrorNotice error={authError} />);
    try {
      const buttons = collectButtons(mounted.container);
      const reloadButton = buttons.find((button) => String(button.textContent).trim() === "Reload page");
      assert.ok(reloadButton, "Expected built-in Reload page button for HTTP 401");
      await act(async () => {
        invokeReactClick(reloadButton);
      });
      assert.equal(env.reloadCalls, 1);
    } finally {
      await mounted.unmount();
    }

    // With caller onRetry only, caller Retry stays primary and Reload page is secondary.
    const withRetryHtml = renderToStaticMarkup(
      <ErrorNotice error={authError} onRetry={() => {}} retryLabel="Try again" />,
    );
    assert.ok(withRetryHtml.includes("Try again"));
    assert.ok(withRetryHtml.includes("Reload page"));

    // With both caller onRetry and secondaryAction, both caller actions take precedence.
    const withBothHtml = renderToStaticMarkup(
      <ErrorNotice
        error={authError}
        onRetry={() => {}}
        retryLabel="Custom retry"
        secondaryAction={{ label: "Custom secondary", onClick: () => {} }}
      />,
    );
    assert.ok(withBothHtml.includes("Custom retry"));
    assert.ok(withBothHtml.includes("Custom secondary"));
    assert.ok(!withBothHtml.includes("Reload page"));
  } finally {
    env.restore();
  }
});

test("ProjectProvider sanitizes scoped routes on selectProject and createProject before invalidating queries", async () => {
  const env = installBrowserEnv("http://localhost:5173/runs/run-old?run=run-old");
  const projectB: Project = { ...PROJECT, id: "proj-b", slug: "proj-b", name: "Project B" };
  const createdProject: Project = { ...PROJECT, id: "proj-c", slug: "proj-c", name: "Project C" };
  const fetchMock = stubFetch((rawUrl, init) => {
    const url = String(rawUrl);
    if (url.endsWith("/v1/projects") && init?.method === "POST") {
      return new Response(JSON.stringify(createdProject), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }
    return new Response(JSON.stringify({ projects: [PROJECT, projectB] }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  });

  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT, projectB] });
    const urlsAtInvalidate: string[] = [];
    const origInvalidate = client.invalidateQueries.bind(client);
    client.invalidateQueries = ((...args: Parameters<typeof client.invalidateQueries>) => {
      urlsAtInvalidate.push(window.location.pathname + window.location.search);
      return origInvalidate(...args);
    }) as typeof client.invalidateQueries;

    let apiRef: ReturnType<typeof useProject> | null = null;
    function Capture() {
      apiRef = useProject();
      return null;
    }

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <Capture />
      </ProjectProvider>,
      client,
    );
    try {
      assert.ok(apiRef);
      await act(async () => {
        apiRef!.selectProject(projectB.id);
      });
      assert.equal(window.location.pathname + window.location.search, "/runs");
      assert.equal(urlsAtInvalidate.at(-1), "/runs");

      env.setUrl("http://localhost:5173/plan?recipe=ct.run.afv&run=stale&mesh=m1");
      await act(async () => {
        await apiRef!.createProject({ name: "Project C", slug: "proj-c" });
      });
      assert.equal(window.location.pathname + window.location.search, "/plan?recipe=ct.run.afv");
      assert.equal(urlsAtInvalidate.at(-1), "/plan?recipe=ct.run.afv");
    } finally {
      await mounted.unmount();
    }
  } finally {
    fetchMock.restore();
    env.restore();
  }
});

test("App unknown-route fallback renders recovery buttons for native and classic modes", () => {
  const env = installBrowserEnv("http://localhost:5173/missing-screen");
  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });

    env.env.VITE_NATIVE_ENGINE = "1";
    const nativeHtml = renderWithQuery(<App />, client);
    assert.ok(nativeHtml.includes("This screen does not exist"));
    assert.ok(nativeHtml.includes("/missing-screen"));
    assert.ok(nativeHtml.includes('href="/engine"'));
    assert.ok(nativeHtml.includes("Return to Engine"));
    assert.ok(nativeHtml.includes('href="/runs"'));
    assert.ok(nativeHtml.includes("Open Runs"));
    assert.ok(nativeHtml.includes("Switching projects clears stale run and asset links"));

    env.env.VITE_NATIVE_ENGINE = "0";
    const classicHtml = renderWithQuery(<App />, client);
    assert.ok(classicHtml.includes('href="/"'));
    assert.ok(classicHtml.includes("Return to Studio"));
    assert.ok(classicHtml.includes('href="/runs"'));
    assert.ok(classicHtml.includes("Open Runs"));
  } finally {
    env.restore();
  }
});

test("PlanScreen renders ErrorNotice with retry handlers on resources and producerRuns errors instead of empty state", () => {
  const env = installBrowserEnv("http://localhost:5173/plan?recipe=wf.test");
  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    const recipe: Recipe = {
      id: "wf.test",
      operation_id: "wf.op",
      title: "Test recipe",
      category: "test",
      description: "Test description",
      terminal: "terminal",
      notes: [],
      defaults: {},
      run_references: { prior_run: ["wf.producer"] },
      runtime_requirements: {},
      parameters: {
        type: "object",
        required: ["volume"],
        properties: {
          volume: { type: "string" },
        },
      },
    };
    const operation: Operation = {
      operation_id: "wf.op",
      parameters: {
        volume: { value_kind: "path" },
      },
    } as unknown as Operation;

    client.setQueryData(["recipes"], { recipes: [recipe] });
    client.setQueryData(["operations"], { operations: [operation] });

    const setErr = (queryKey: unknown[], error: Error) => {
      const q = client.getQueryCache().build(client, { queryKey });
      q.setState({ status: "error", error, fetchStatus: "idle" });
    };
    setErr(["resources", PROJECT.id], new Error("Resources fetch failed"));
    setErr(["runs", PROJECT.id, "references"], new Error("Producer runs fetch failed"));

    const errorHtml = renderWithQuery(
      <ProjectProvider>
        <PlanScreen />
      </ProjectProvider>,
      client,
    );
    assert.ok(errorHtml.includes("Resources fetch failed"));
    assert.ok(errorHtml.includes("Producer runs fetch failed"));
    assert.ok(errorHtml.includes("Retry"));
    assert.ok(!errorHtml.includes("No available revisions."));

    // When resources succeeds with an empty list, the empty-revisions notice is shown.
    client.setQueryData(["resources", PROJECT.id], { resources: [] });
    client.setQueryData(["runs", PROJECT.id, "references"], { runs: [] });
    const emptyHtml = renderWithQuery(
      <ProjectProvider>
        <PlanScreen />
      </ProjectProvider>,
      client,
    );
    assert.ok(emptyHtml.includes("No available revisions."));
  } finally {
    env.restore();
  }
});

test("ProjectProvider preserves URL hash on project switch and skips same-project route sanitization", async () => {
  const env = installBrowserEnv("http://localhost:5173/engine?run=run-1&tab=logs#details");
  const projectA: Project = { ...PROJECT, id: "proj-a", slug: "proj-a", name: "Project A" };
  const projectB: Project = { ...PROJECT, id: "proj-b", slug: "proj-b", name: "Project B" };
  const client = makeQueryClient();
  client.setQueryData(["projects", "dev"], { projects: [projectA, projectB] });
  env.localStorage.setItem("wf.project", "proj-a");
  let capturedSelect: ((id: string) => void) | null = null;
  function Probe() {
    capturedSelect = useProject().selectProject;
    return null;
  }
  const mounted = await mountWithQuery(
    <ProjectProvider>
      <Probe />
    </ProjectProvider>,
    client,
  );
  try {
    // Calling selectProject with the active project ID leaves ?run= and #details intact.
    await act(async () => {
      capturedSelect?.("proj-a");
    });
    assert.equal(env.historyCalls.length, 0);
    assert.equal(window.location.search, "?run=run-1&tab=logs");
    assert.equal(window.location.hash, "#details");

    // Switching to another project drops ?run= while preserving global params and #details.
    await act(async () => {
      capturedSelect?.("proj-b");
    });
    assert.equal(env.historyCalls.at(-1)?.url, "/engine?tab=logs#details");
    assert.equal(window.location.search, "?tab=logs");
    assert.equal(window.location.hash, "#details");
  } finally {
    await mounted.unmount();
    env.restore();
  }
});
