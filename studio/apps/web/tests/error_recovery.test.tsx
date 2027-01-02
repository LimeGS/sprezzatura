import test from "node:test";
import assert from "node:assert/strict";
import { renderToStaticMarkup } from "react-dom/server";
import { ApiError } from "../src/api/client";
import type { Project } from "../src/api/types";
import { ErrorBoundary } from "../src/components/ErrorBoundary";
import { NativeRunMonitor } from "../src/components/NativeRunMonitor";
import { describeError, isEngineUnavailableError, shouldRetryQuery } from "../src/errorRecovery";
import { MeshExtractorScreen } from "../src/screens/MeshExtractor";
import { ErrorNotice, ProjectProvider } from "../src/ui";
import { installBrowserEnv, makeQueryClient, renderWithQuery } from "./test_env";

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
  assert.ok(html.includes("<details"));
  assert.ok(html.includes("Technical details"));
  assert.ok(html.includes("Copy details"));
  const detailsIdx = html.indexOf("<details");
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
