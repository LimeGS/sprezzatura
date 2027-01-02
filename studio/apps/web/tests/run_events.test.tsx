import test from "node:test";
import assert from "node:assert/strict";
import { act } from "react";
import { QueryClient } from "@tanstack/react-query";
import { openRunEvents, type StreamEvent } from "../src/api/client";
import type { Project } from "../src/api/types";
import { ActivityInspector } from "../src/components/ActivityInspector";
import { RunScreen, mergeEvents } from "../src/screens/Run";
import { ProjectProvider } from "../src/ui";
import { installBrowserEnv, mountWithQuery, stubFetch } from "./test_env";

function makeEvent(id: number, type = "step", payload: Record<string, unknown> = { step: id }): StreamEvent {
  return {
    id,
    type,
    payload,
    created_at: "2026-01-01T00:00:00Z",
  };
}

function referenceMerge(previous: StreamEvent[], incoming: StreamEvent[]): StreamEvent[] {
  const map = new Map(previous.map((event) => [event.id, event]));
  for (const event of incoming) map.set(event.id, event);
  return [...map.values()].sort((a, b) => a.id - b.id);
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

async function flushMicrotasks(rounds = 10): Promise<void> {
  for (let i = 0; i < rounds; i += 1) {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
  }
}

type FakeEl = Awaited<ReturnType<typeof mountWithQuery>>["container"];

function findElements(root: FakeEl, predicate: (node: FakeEl) => boolean): FakeEl[] {
  const out: FakeEl[] = [];
  if (predicate(root)) out.push(root);
  for (const child of root.childNodes) out.push(...findElements(child, predicate));
  return out;
}

function getReactProps(node: FakeEl): Record<string, unknown> | null {
  const key = Object.keys(node).find((k) => k.startsWith("__reactProps$"));
  return key ? (node as unknown as Record<string, Record<string, unknown>>)[key] : null;
}

function makeMonitoring(historical: boolean) {
  return {
    generated_at: 1_700_000_000,
    historical,
    attempt_id: "a1",
    activity: historical ? "Completed" : "Solving field",
    inputs: { lasagna: "local", fibres: "local" },
    timing: { elapsed_seconds: 120, attempt_seconds: 120, queue_seconds: 1 },
    heartbeat: { age_seconds: 1, stale: false },
    last_progress_at: 1_700_000_000,
    resources: { sampled_at: 1_699_999_998, cpu_percent: 25 },
    warnings: [],
    diagnostics: [],
    stages: [
      {
        id: "prepare",
        label: "Prepare",
        state: historical ? "complete" : "running",
        mode: "normal",
        seconds: 120,
        detail: "stage detail",
        counters: {},
      },
    ],
  };
}

function makeTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        gcTime: Infinity,
      },
    },
  });
}

function makeProject(): Project {
  return {
    id: "p1",
    slug: "p1",
    name: "P1",
    description: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    role: "operator",
  };
}

function makeRunDetail(runId: string, state: string) {
  return {
    id: runId,
    project_id: "p1",
    name: `Run ${runId}`,
    state,
    execution_state: state,
    numerical_state: "UNMEASURED",
    publication_state: "UNPUBLISHED",
    physical_review: "UNREVIEWED",
    revision: 1,
    requested_goal: "field",
    recipe_revision_id: "rev1234567890",
    plan_id: null,
    stop_requested: false,
    allowed_actions: state === "RUNNING" ? ["stop"] : [],
    frozen_request: { goal: "field" },
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    latest_attempt: null,
    attempts: [],
    actions: [],
  };
}

test("mergeEvents preserves exact sorted, deduplicated output across monotonic, duplicate, and out-of-order inputs", () => {
  const empty: StreamEvent[] = [];
  assert.strictEqual(mergeEvents(empty, []), empty);

  // Monotonic bursts
  const b1 = [makeEvent(1), makeEvent(2), makeEvent(3)];
  const b2 = [makeEvent(4), makeEvent(5)];
  const afterB1 = mergeEvents([], b1);
  const afterB2 = mergeEvents(afterB1, b2);
  assert.deepEqual(afterB2, referenceMerge(referenceMerge([], b1), b2));

  // Duplicate batch (overlapping IDs; newer payload wins)
  const dupBatch = [makeEvent(3, "updated", { v: 2 }), makeEvent(4, "updated", { v: 2 }), makeEvent(6)];
  const afterDup = mergeEvents(afterB2, dupBatch);
  assert.deepEqual(afterDup, referenceMerge(afterB2, dupBatch));
  assert.equal(afterDup.find((e) => e.id === 3)?.type, "updated");

  // Out-of-order IDs
  const outOfOrder = [makeEvent(10), makeEvent(2, "backfill"), makeEvent(7), makeEvent(10, "dup10")];
  const afterOoo = mergeEvents(afterDup, outOfOrder);
  assert.deepEqual(afterOoo, referenceMerge(afterDup, outOfOrder));
  assert.deepEqual(
    afterOoo.map((e) => e.id),
    [1, 2, 3, 4, 5, 6, 7, 10],
  );
  assert.equal(afterOoo.find((e) => e.id === 10)?.type, "dup10");

  // O(N) monotonic streaming throughput for 1,500 events in 50-event batches
  const batches: StreamEvent[][] = [];
  for (let i = 0; i < 1500; i += 50) {
    const chunk: StreamEvent[] = [];
    for (let j = i + 1; j <= i + 50; j += 1) chunk.push(makeEvent(j));
    batches.push(chunk);
  }
  const start = performance.now();
  let acc: StreamEvent[] = [];
  for (const batch of batches) acc = mergeEvents(acc, batch);
  const elapsedMs = performance.now() - start;
  assert.equal(acc.length, 1500);
  assert.equal(acc[0].id, 1);
  assert.equal(acc[1499].id, 1500);
  assert.ok(elapsedMs < 20, `expected fast O(N) merge, got ${elapsedMs.toFixed(2)} ms`);
});

test("ActivityInspector invokes only the active lazy tab renderer", async () => {
  const env = installBrowserEnv("http://localhost:5173/runs/r1");
  try {
    let logsCalls = 0;
    let eventsCalls = 0;
    let attemptsCalls = 0;
    const tabs = [
      {
        value: "logs",
        label: "Logs",
        content: () => {
          logsCalls += 1;
          return <div>Logs content</div>;
        },
      },
      {
        value: "events",
        label: "Events",
        content: () => {
          eventsCalls += 1;
          return <div>Events content</div>;
        },
      },
      {
        value: "attempts",
        label: "Attempts",
        content: () => {
          attemptsCalls += 1;
          return <div>Attempts content</div>;
        },
      },
    ];

    const mounted = await mountWithQuery(<ActivityInspector tabs={tabs} value="logs" onValueChange={() => {}} />);
    assert.equal(logsCalls, 1);
    assert.equal(eventsCalls, 0);
    assert.equal(attemptsCalls, 0);
    assert.ok(mounted.container.textContent.includes("Logs content"));

    await mounted.rerender(<ActivityInspector tabs={tabs} value="events" onValueChange={() => {}} />);
    assert.equal(logsCalls, 1);
    assert.equal(eventsCalls, 1);
    assert.equal(attemptsCalls, 0);
    assert.ok(mounted.container.textContent.includes("Events content"));

    await mounted.unmount();
  } finally {
    env.restore();
  }
});

test("RunScreen skips automatic SSE on completed runs and defers event payload formatting until expanded", async () => {
  const env = installBrowserEnv("http://localhost:5173/runs/r-done");
  const project = makeProject();
  const runDetail = makeRunDetail("r-done", "COMPLETED");

  let stringifyCounts: Record<number, number> = { 1: 0, 2: 0, 3: 0 };
  const trackedPayload = (id: number) => ({
    detail: `payload-${id}`,
    toJSON() {
      stringifyCounts[id] += 1;
      return { detail: `payload-${id}` };
    },
  });

  const initialEvents = [
    makeEvent(1, "started", trackedPayload(1)),
    makeEvent(2, "progress", trackedPayload(2)),
    makeEvent(3, "finished", trackedPayload(3)),
  ];

  const sseCalls: Array<{ url: string; headers: Headers }> = [];
  const fetchStub = stubFetch((input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const headers = new Headers(init?.headers);
    if (url.includes("/events") && headers.get("Accept") === "text/event-stream") {
      sseCalls.push({ url, headers });
      return new Response("", { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    if (url.includes("/events")) return jsonResponse({ events: initialEvents, run_id: "r-done" });
    if (url.includes("/state")) return jsonResponse({ ...runDetail });
    if (url.includes("/logs")) {
      return jsonResponse({
        stream: "both",
        data: "line alpha\nline beta\nline gamma\n",
        offset: 0,
        next_offset: 31,
        updated_at: 1_700_000_000,
      });
    }
    if (url.includes("/artifacts")) return jsonResponse({ artifacts: [] });
    if (url.includes("/monitoring")) return jsonResponse(makeMonitoring(true));
    if (url.includes("/runs/r-done")) return jsonResponse(runDetail);
    if (url.includes("/runs")) return jsonResponse({ runs: [runDetail], total: 1, next_cursor: null });
    if (url.includes("/projects")) return jsonResponse({ projects: [project] });
    return jsonResponse({});
  });

  const qc = new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        gcTime: Infinity,
        staleTime: Infinity,
      },
    },
  });
  let mounted: Awaited<ReturnType<typeof mountWithQuery>> | null = null;
  try {
    qc.setQueryData(["projects", "dev"], { projects: [project] });
    qc.setQueryData(["run-events", "p1", "r-done"], { events: initialEvents, run_id: "r-done" });

    mounted = await mountWithQuery(
      <ProjectProvider>
        <RunScreen runId="r-done" />
      </ProjectProvider>,
      qc,
    );
    await flushMicrotasks(12);

    // 1. Zero SSE requests on completed run.
    assert.equal(sseCalls.length, 0);

    // 2. Typing in log search while Logs tab is active performs zero payload formatting.
    const searchInputs = findElements(
      mounted.container,
      (n) => n.tagName === "INPUT" && n.getAttribute?.("aria-label") === "Search output",
    );
    assert.equal(searchInputs.length, 1);
    const inputProps = getReactProps(searchInputs[0]);
    await act(async () => {
      (inputProps?.onChange as ((e: { target: { value: string } }) => void) | undefined)?.({
        target: { value: "beta" },
      });
    });
    assert.ok(mounted.container.textContent.includes("line beta"));
    assert.deepEqual(stringifyCounts, { 1: 0, 2: 0, 3: 0 });

    // 3. Switching to Events tab renders rows but does NOT format collapsed Disclosure payloads.
    const eventsTab = findElements(
      mounted.container,
      (n) => n.tagName === "BUTTON" && n.getAttribute?.("role") === "tab" && n.textContent.startsWith("Events"),
    );
    assert.equal(eventsTab.length, 1);
    await act(async () => {
      (getReactProps(eventsTab[0])?.onClick as (() => void) | undefined)?.();
    });
    assert.ok(mounted.container.textContent.includes("started"));
    assert.ok(mounted.container.textContent.includes("finished"));
    assert.deepEqual(stringifyCounts, { 1: 0, 2: 0, 3: 0 });

    // 4. Expanding a single Disclosure formats ONLY that event's payload.
    const disclosureTriggers = findElements(
      mounted.container,
      (n) => n.tagName === "BUTTON" && n.textContent.includes("Event details"),
    );
    assert.equal(disclosureTriggers.length, 3);
    await act(async () => {
      (getReactProps(disclosureTriggers[1])?.onClick as (() => void) | undefined)?.();
    });
    assert.equal(stringifyCounts[1], 0);
    assert.ok(stringifyCounts[2] >= 1);
    assert.equal(stringifyCounts[3], 0);
    assert.ok(mounted.container.textContent.includes("payload-2"));
    assert.ok(!mounted.container.textContent.includes("payload-1"));
    assert.ok(!mounted.container.textContent.includes("payload-3"));
  } finally {
    if (mounted) await mounted.unmount();
    qc.clear();
    fetchStub.restore();
    env.restore();
  }
});

test("RunScreen starts SSE from initial REST cursor and resumes from last seen ID on Reconnect", async () => {
  const env = installBrowserEnv("http://localhost:5173/runs/r-live");
  const encoder = new TextEncoder();
  const project = makeProject();
  const runDetail = makeRunDetail("r-live", "RUNNING");
  const initialEvents = [makeEvent(10, "init"), makeEvent(25, "checkpoint")];

  const sseCalls: Array<{ url: string; lastEventId: string | null }> = [];
  let streamControllers: Array<ReadableStreamDefaultController<Uint8Array>> = [];

  const fetchStub = stubFetch((input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const headers = new Headers(init?.headers);
    if (url.includes("/events") && headers.get("Accept") === "text/event-stream") {
      sseCalls.push({ url, lastEventId: headers.get("Last-Event-ID") });
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          streamControllers.push(controller);
          if (sseCalls.length === 1) {
            controller.enqueue(
              encoder.encode(
                'data: {"id":26,"type":"live-a","payload":{"a":1},"created_at":"2026-01-01T00:00:01Z"}\n\n' +
                  'data: {"id":27,"type":"live-b","payload":{"b":2},"created_at":"2026-01-01T00:00:02Z"}\n\n',
              ),
            );
          }
        },
      });
      return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    if (url.includes("/events")) return jsonResponse({ events: initialEvents, run_id: "r-live" });
    if (url.includes("/state")) return jsonResponse({ ...runDetail });
    if (url.includes("/logs")) {
      return jsonResponse({
        stream: "both",
        data: "running...\n",
        offset: 0,
        next_offset: 11,
        updated_at: 1_700_000_000,
      });
    }
    if (url.includes("/artifacts")) return jsonResponse({ artifacts: [] });
    if (url.includes("/monitoring")) return jsonResponse(makeMonitoring(false));
    if (url.includes("/runs/r-live")) return jsonResponse(runDetail);
    if (url.includes("/runs")) return jsonResponse({ runs: [runDetail], total: 1, next_cursor: null });
    if (url.includes("/projects")) return jsonResponse({ projects: [project] });
    return jsonResponse({});
  });

  const qc = makeTestQueryClient();
  let mounted: Awaited<ReturnType<typeof mountWithQuery>> | null = null;
  try {
    qc.setQueryData(["projects", "dev"], { projects: [project] });

    mounted = await mountWithQuery(
      <ProjectProvider>
        <RunScreen runId="r-live" />
      </ProjectProvider>,
      qc,
    );
    await flushMicrotasks(15);

    // First SSE connection starts at cursor 25 (highest REST event ID).
    assert.equal(sseCalls.length, 1);
    assert.equal(sseCalls[0].url, "/v1/projects/p1/runs/r-live/events?after=25");
    assert.equal(sseCalls[0].lastEventId, "25");

    // Switch to Events tab and verify all 4 events (10, 25, 26, 27) are present.
    const eventsTab = findElements(
      mounted.container,
      (n) => n.tagName === "BUTTON" && n.getAttribute?.("role") === "tab" && n.textContent.startsWith("Events"),
    );
    await act(async () => {
      (getReactProps(eventsTab[0])?.onClick as (() => void) | undefined)?.();
    });
    assert.ok(mounted.container.textContent.includes("Events (4)"));

    // Pause streaming, then click Reconnect and confirm cursor resumes at 27.
    const streamBtn = () =>
      findElements(
        mounted.container,
        (n) => n.tagName === "BUTTON" && (n.textContent === "Streaming" || n.textContent === "Reconnect"),
      )[0];

    assert.equal(streamBtn().textContent, "Streaming");
    await act(async () => {
      (getReactProps(streamBtn())?.onClick as (() => void) | undefined)?.();
    });
    assert.equal(streamBtn().textContent, "Reconnect");

    await act(async () => {
      (getReactProps(streamBtn())?.onClick as (() => void) | undefined)?.();
    });
    await flushMicrotasks(10);

    assert.equal(sseCalls.length, 2);
    assert.equal(sseCalls[1].url, "/v1/projects/p1/runs/r-live/events?after=27");
    assert.equal(sseCalls[1].lastEventId, "27");
  } finally {
    for (const c of streamControllers) {
      try {
        c.close();
      } catch {
        // already closed
      }
    }
    if (mounted) await mounted.unmount();
    qc.clear();
    fetchStub.restore();
    env.restore();
  }
});

test("mergeEvents does not fast-path NaN event IDs", () => {
  const prev = [makeEvent(1), makeEvent(2)];
  const nanEvent = makeEvent(Number.NaN, "bad-id");
  const merged = mergeEvents(prev, [nanEvent, makeEvent(3)]);
  assert.equal(merged.length, 4);
  assert.ok(merged.some((e) => Number.isNaN(e.id)));
  assert.equal(merged[0].id, 1);
  assert.equal(merged[1].id, 2);
});

test("openRunEvents stops dispatching onEvent and onTerminal after abort during onEvents", async () => {
  const env = installBrowserEnv("http://localhost:5173/runs/r-abort");
  const encoder = new TextEncoder();
  const fetchStub = stubFetch(() => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'data: {"id":1,"type":"a","payload":{},"created_at":"2026-01-01T00:00:00Z"}\n\n' +
              'event: terminal\ndata: {"state":"COMPLETED"}\n\n',
          ),
        );
        controller.close();
      },
    });
    return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
  });

  let close: (() => void) | null = null;
  let onEventsCalls = 0;
  let onEventCalls = 0;
  let onTerminalCalls = 0;
  let onErrorCalls = 0;
  try {
    close = openRunEvents("p1", "r-abort", {
      onEvents: () => {
        onEventsCalls += 1;
        close?.();
      },
      onEvent: () => {
        onEventCalls += 1;
      },
      onTerminal: () => {
        onTerminalCalls += 1;
      },
      onError: () => {
        onErrorCalls += 1;
      },
    });
    await flushMicrotasks(8);
    assert.equal(onEventsCalls, 1);
    assert.equal(onEventCalls, 0);
    assert.equal(onTerminalCalls, 0);
    assert.equal(onErrorCalls, 0);
  } finally {
    close?.();
    fetchStub.restore();
    env.restore();
  }
});

test("RunScreen resets terminal and SSE override after operator Retry so live streaming resumes automatically", async () => {
  const env = installBrowserEnv("http://localhost:5173/runs/r-retry");
  const encoder = new TextEncoder();
  const project = makeProject();
  let currentRunState = "RUNNING";
  let allowedActions: string[] = ["stop"];
  const makeDetail = () => ({
    ...makeRunDetail("r-retry", currentRunState),
    allowed_actions: allowedActions,
  });

  const sseCalls: Array<{ url: string; lastEventId: string | null }> = [];
  const streamControllers: Array<ReadableStreamDefaultController<Uint8Array>> = [];

  const fetchStub = stubFetch((input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const method = (init?.method ?? "GET").toUpperCase();
    const headers = new Headers(init?.headers);
    if (url.includes("/actions") && method === "POST") {
      currentRunState = "RUNNING";
      allowedActions = ["stop"];
      return jsonResponse({ ok: true });
    }
    if (url.includes("/events") && headers.get("Accept") === "text/event-stream") {
      sseCalls.push({ url, lastEventId: headers.get("Last-Event-ID") });
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          streamControllers.push(controller);
        },
      });
      return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    if (url.includes("/events")) return jsonResponse({ events: [makeEvent(1, "start")], run_id: "r-retry" });
    if (url.includes("/state")) return jsonResponse(makeDetail());
    if (url.includes("/logs")) {
      return jsonResponse({ stream: "both", data: "log\n", offset: 0, next_offset: 4, updated_at: 1_700_000_000 });
    }
    if (url.includes("/artifacts")) return jsonResponse({ artifacts: [] });
    if (url.includes("/monitoring")) return jsonResponse(makeMonitoring(currentRunState !== "RUNNING"));
    if (url.includes("/runs/r-retry")) return jsonResponse(makeDetail());
    if (url.includes("/runs")) return jsonResponse({ runs: [makeDetail()], total: 1, next_cursor: null });
    if (url.includes("/projects")) return jsonResponse({ projects: [project] });
    return jsonResponse({});
  });

  const qc = makeTestQueryClient();
  let mounted: Awaited<ReturnType<typeof mountWithQuery>> | null = null;
  try {
    qc.setQueryData(["projects", "dev"], { projects: [project] });
    mounted = await mountWithQuery(
      <ProjectProvider>
        <RunScreen runId="r-retry" />
      </ProjectProvider>,
      qc,
    );
    await flushMicrotasks(15);
    assert.equal(sseCalls.length, 1);

    // Deliver terminal SSE event; streaming pauses and backend transitions to FAILED with Retry allowed.
    currentRunState = "FAILED";
    allowedActions = ["retry"];
    await act(async () => {
      streamControllers[0].enqueue(encoder.encode('event: terminal\ndata: {"state":"FAILED"}\n\n'));
    });
    await flushMicrotasks(15);

    const eventsTab = findElements(
      mounted.container,
      (n) => n.tagName === "BUTTON" && n.getAttribute?.("role") === "tab" && n.textContent.startsWith("Events"),
    );
    await act(async () => {
      (getReactProps(eventsTab[0])?.onClick as (() => void) | undefined)?.();
    });
    assert.ok(mounted.container.textContent.includes("Terminal event: Failed"));
    assert.ok(mounted.container.textContent.includes("Reconnect"));

    // Click Retry; act.onSuccess resets terminal + streamingOverride and resumes live SSE automatically.
    const retryBtn = findElements(mounted.container, (n) => n.tagName === "BUTTON" && n.textContent.trim() === "Retry");
    assert.equal(retryBtn.length, 1);
    await act(async () => {
      (getReactProps(retryBtn[0])?.onClick as (() => void) | undefined)?.();
    });
    await flushMicrotasks(20);

    assert.equal(sseCalls.length, 2);
    assert.ok(!mounted.container.textContent.includes("Terminal event: Failed"));
    assert.ok(mounted.container.textContent.includes("Streaming"));
  } finally {
    for (const c of streamControllers) {
      try {
        c.close();
      } catch {
        // already closed
      }
    }
    if (mounted) await mounted.unmount();
    qc.clear();
    fetchStub.restore();
    env.restore();
  }
});

test("RunScreen scopes streamingOverride per run so switching to a completed run fires no spurious SSE", async () => {
  const env = installBrowserEnv("http://localhost:5173/runs/r-one");
  const project = makeProject();
  const rOne = makeRunDetail("r-one", "COMPLETED");
  const rTwo = makeRunDetail("r-two", "COMPLETED");

  const sseCalls: string[] = [];
  const streamControllers: Array<ReadableStreamDefaultController<Uint8Array>> = [];

  const fetchStub = stubFetch((input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const headers = new Headers(init?.headers);
    if (url.includes("/events") && headers.get("Accept") === "text/event-stream") {
      sseCalls.push(url);
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          streamControllers.push(controller);
        },
      });
      return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    if (url.includes("/runs/r-one/events")) return jsonResponse({ events: [makeEvent(1)], run_id: "r-one" });
    if (url.includes("/runs/r-two/events")) return jsonResponse({ events: [makeEvent(2)], run_id: "r-two" });
    if (url.includes("/runs/r-one/state")) return jsonResponse(rOne);
    if (url.includes("/runs/r-two/state")) return jsonResponse(rTwo);
    if (url.includes("/logs")) {
      return jsonResponse({ stream: "both", data: "done\n", offset: 0, next_offset: 5, updated_at: 1_700_000_000 });
    }
    if (url.includes("/artifacts")) return jsonResponse({ artifacts: [] });
    if (url.includes("/monitoring")) return jsonResponse(makeMonitoring(true));
    if (url.includes("/runs/r-one")) return jsonResponse(rOne);
    if (url.includes("/runs/r-two")) return jsonResponse(rTwo);
    if (url.includes("/runs")) return jsonResponse({ runs: [rOne, rTwo], total: 2, next_cursor: null });
    if (url.includes("/projects")) return jsonResponse({ projects: [project] });
    return jsonResponse({});
  });

  const qc = new QueryClient({
    defaultOptions: {
      queries: { retry: false, gcTime: Infinity, staleTime: Infinity },
    },
  });
  let mounted: Awaited<ReturnType<typeof mountWithQuery>> | null = null;
  try {
    qc.setQueryData(["projects", "dev"], { projects: [project] });
    qc.setQueryData(["run", "p1", "r-two"], rTwo);
    qc.setQueryData(["run-state", "p1", "r-two"], rTwo);
    qc.setQueryData(["run-events", "p1", "r-two"], { events: [makeEvent(2)], run_id: "r-two" });

    mounted = await mountWithQuery(
      <ProjectProvider>
        <RunScreen runId="r-one" />
      </ProjectProvider>,
      qc,
    );
    await flushMicrotasks(12);
    assert.equal(sseCalls.length, 0);

    // Manually click Reconnect on completed r-one -> opens SSE for r-one.
    const eventsTab = findElements(
      mounted.container,
      (n) => n.tagName === "BUTTON" && n.getAttribute?.("role") === "tab" && n.textContent.startsWith("Events"),
    );
    await act(async () => {
      (getReactProps(eventsTab[0])?.onClick as (() => void) | undefined)?.();
    });
    const reconnectBtn = findElements(
      mounted.container,
      (n) => n.tagName === "BUTTON" && n.textContent === "Reconnect",
    );
    assert.equal(reconnectBtn.length, 1);
    await act(async () => {
      (getReactProps(reconnectBtn[0])?.onClick as (() => void) | undefined)?.();
    });
    await flushMicrotasks(10);
    assert.equal(sseCalls.length, 1);
    assert.ok(sseCalls[0].includes("/runs/r-one/events"));

    // Switch runId on the same mounted RunScreen to cached completed r-two -> NO SSE for r-two.
    await mounted.rerender(
      <ProjectProvider>
        <RunScreen runId="r-two" />
      </ProjectProvider>,
    );
    await flushMicrotasks(12);
    assert.equal(
      sseCalls.filter((u) => u.includes("/runs/r-two/")).length,
      0,
      `Expected no SSE for r-two, got: ${sseCalls.join(", ")}`,
    );
  } finally {
    for (const c of streamControllers) {
      try {
        c.close();
      } catch {
        // already closed
      }
    }
    if (mounted) await mounted.unmount();
    qc.clear();
    fetchStub.restore();
    env.restore();
  }
});
