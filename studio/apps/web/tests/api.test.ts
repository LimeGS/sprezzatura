import test from "node:test";
import assert from "node:assert/strict";
import {
  ApiError,
  api,
  apiBlob,
  apiJson,
  apiUrl,
  digest,
  downloadBlob,
  downloadBoundFile,
  isAbortError,
  openRunEvents,
  sessionHeaders,
  studioFetch,
  studioUser,
  uploadChunk,
  type StreamEvent,
} from "../src/api/client";
import { newIdempotencyKey } from "../src/api/idempotency";
import { listResources } from "../src/api/resources";
import { abortableSleep, resumeUpload, UPLOAD_CHUNK_BYTES, type UploadProgress } from "../src/api/uploads";
import { cn } from "../src/lib/utils";
import { installBrowserEnv, stubFetch } from "./test_env";

test("cn merges class names and resolves Tailwind conflicts", () => {
  assert.equal(cn("px-2 py-1", false && "hidden", "px-4"), "py-1 px-4");
});

test("newIdempotencyKey produces distinct 32-char lowercase hex keys", () => {
  const a = newIdempotencyKey();
  const b = newIdempotencyKey();
  assert.match(a, /^[0-9a-f]{32}$/);
  assert.match(b, /^[0-9a-f]{32}$/);
  assert.notEqual(a, b);
});

test("ApiError preserves status, code, message, name, and details", () => {
  const err = new ApiError(422, "VALIDATION_FAILED", "bad input", { field: "recipe" });
  assert.equal(err.name, "ApiError");
  assert.equal(err.status, 422);
  assert.equal(err.code, "VALIDATION_FAILED");
  assert.equal(err.message, "bad input");
  assert.deepEqual(err.details, { field: "recipe" });
  assert.ok(err instanceof Error);
});

test("studioUser and sessionHeaders respect protocol, localStorage, env, and default", () => {
  const env = installBrowserEnv("http://localhost:5173/");
  try {
    assert.equal(studioUser(), "dev");
    assert.deepEqual(sessionHeaders(), { "X-Studio-User": "dev" });

    env.env.VITE_STUDIO_USER = "env-user";
    assert.equal(studioUser(), "env-user");

    env.localStorage.setItem("studio.user", "stored-user");
    assert.equal(studioUser(), "stored-user");
    assert.deepEqual(sessionHeaders(), { "X-Studio-User": "stored-user" });

    env.setUrl("https://studio.example.com/");
    assert.equal(studioUser(), "");
    assert.deepEqual(sessionHeaders(), {});
  } finally {
    env.restore();
  }
});

test("studioFetch strips incoming auth headers, injects session user, and enforces same-origin policy", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  env.localStorage.setItem("studio.user", "alice");
  const mock = stubFetch(() => new Response("ok", { status: 200 }));
  try {
    await studioFetch("/v1/projects", {
      headers: { Authorization: "Bearer secret", "X-Studio-User": "spoof", "X-Custom": "1" },
    });
    assert.equal(mock.calls.length, 1);
    const init = mock.calls[0].init!;
    const headers = new Headers(init.headers);
    assert.equal(headers.get("Authorization"), null);
    assert.equal(headers.get("X-Studio-User"), "alice");
    assert.equal(headers.get("X-Custom"), "1");
    assert.equal(init.credentials, "same-origin");
    assert.equal(init.mode, "same-origin");
    assert.equal(init.redirect, "error");
  } finally {
    mock.restore();
    env.restore();
  }
});

test("apiUrl substitutes encoded path params, formats query params, and rejects missing params", () => {
  assert.equal(apiUrl("list_projects_v1_projects_get"), "/v1/projects");
  assert.equal(
    apiUrl("get_run_v1_projects__project_id__runs__run_id__get", {
      path: { project_id: "proj/1", run_id: "run 2" },
      query: { limit: 25, cursor: "abc", empty: undefined, nil: null },
    }),
    "/v1/projects/proj%2F1/runs/run%202?limit=25&cursor=abc",
  );
  assert.throws(
    () =>
      apiUrl("get_run_v1_projects__project_id__runs__run_id__get", {
        path: { project_id: "p1" },
      }),
    /missing path parameter run_id/,
  );
});

test("api and apiJson handle JSON responses, 204 empty responses, and structured/unstructured errors", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  let mode: "ok" | "204" | "json-err" | "text-err" = "ok";
  const mock = stubFetch((_url, init) => {
    if (mode === "ok") {
      const headers = new Headers(init?.headers);
      return new Response(JSON.stringify({ ct: headers.get("Content-Type"), body: init?.body ?? null }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (mode === "204") return new Response(null, { status: 204 });
    if (mode === "json-err") {
      return new Response(
        JSON.stringify({ error: { code: "BAD_PLAN", message: "expired", reason_details: { plan: "p1" } } }),
        { status: 409, statusText: "Conflict" },
      );
    }
    return new Response("gateway down", { status: 502, statusText: "Bad Gateway" });
  });
  try {
    const res = await api<{ ct: string; body: string }>("start_engine_run_v1_projects__project_id__engine_runs_post", {
      path: { project_id: "p1" },
      body: { op: "run" },
    });
    assert.equal(res.ct, "application/json");
    assert.equal(res.body, '{"op":"run"}');

    const raw = await apiJson<{ ct: string | null; body: string | null }>(
      "list_projects_v1_projects_get",
      {},
      undefined,
    );
    assert.equal(raw.ct, null);
    assert.equal(raw.body, null);

    mode = "204";
    const empty = await api("list_projects_v1_projects_get");
    assert.equal(empty, undefined);

    mode = "json-err";
    await assert.rejects(
      () => api("list_projects_v1_projects_get"),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 409 &&
        err.code === "BAD_PLAN" &&
        err.message === "expired" &&
        JSON.stringify(err.details) === '{"plan":"p1"}',
    );

    mode = "text-err";
    await assert.rejects(
      () => api("list_projects_v1_projects_get"),
      (err: unknown) =>
        err instanceof ApiError && err.status === 502 && err.code === "HTTP_502" && err.message === "Bad Gateway",
    );
  } finally {
    mock.restore();
    env.restore();
  }
});

test("apiBlob returns blob and propagates errors", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  let fail = false;
  const mock = stubFetch((_url, init) => {
    const headers = new Headers(init?.headers);
    assert.equal(headers.get("Accept"), "image/png, application/octet-stream");
    if (fail) return new Response("", { status: 404, statusText: "Not Found" });
    return new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 });
  });
  try {
    const blob = await apiBlob("list_projects_v1_projects_get");
    assert.equal(blob.size, 4);

    fail = true;
    await assert.rejects(
      () => apiBlob("list_projects_v1_projects_get"),
      (err: unknown) => err instanceof ApiError && err.status === 404,
    );
  } finally {
    mock.restore();
    env.restore();
  }
});

test("uploadChunk sends PUT with offset and octet-stream content type, and handles errors", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  let fail = false;
  const mock = stubFetch((url, init) => {
    assert.equal(url, "/v1/projects/p1/uploads/u1/chunks");
    assert.equal(init?.method, "PUT");
    const headers = new Headers(init?.headers);
    assert.equal(headers.get("X-Upload-Offset"), "4096");
    assert.equal(headers.get("Content-Type"), "application/octet-stream");
    if (fail)
      return new Response(JSON.stringify({ error: { code: "OFFSET_MISMATCH", message: "bad offset" } }), {
        status: 409,
      });
    return new Response(JSON.stringify({ id: "u1", offset: 4100, state: "OPEN" }), { status: 200 });
  });
  try {
    const controller = new AbortController();
    const result = await uploadChunk("p1", "u1", 4096, new Blob(["abcd"]), controller.signal);
    assert.deepEqual(result, { id: "u1", offset: 4100, state: "OPEN" });
    assert.equal(mock.calls[0].init?.signal, controller.signal);

    fail = true;
    await assert.rejects(
      () => uploadChunk("p1", "u1", 4096, new Blob(["abcd"])),
      (err: unknown) => err instanceof ApiError && err.code === "OFFSET_MISMATCH",
    );
  } finally {
    mock.restore();
    env.restore();
  }
});

test("digest computes SHA-256 across single and multi-chunk blobs, reports progress, and supports AbortSignal", async () => {
  const emptyProgress: Array<[number, number]> = [];
  assert.equal(
    await digest(new Blob([]), { onProgress: (loaded, total) => emptyProgress.push([loaded, total]) }),
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  );
  assert.deepEqual(emptyProgress, [[0, 0]]);
  assert.equal(await digest(new Blob(["abc"])), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  // Multi-chunk (> 8 MiB) exercises the chunking loop without hashing 8 MiB in pure JS.
  let slices = 0;
  const fakeLarge = {
    size: 8 * 1024 * 1024 + 4,
    slice() {
      slices += 1;
      return new Blob(["ab"]);
    },
  } as unknown as Blob;
  const chunkProgress: Array<[number, number]> = [];
  const hash = await digest(fakeLarge, { onProgress: (loaded, total) => chunkProgress.push([loaded, total]) });
  assert.equal(slices, 2);
  assert.equal(hash, await digest(new Blob(["abab"])));
  assert.deepEqual(chunkProgress, [
    [8 * 1024 * 1024, 8 * 1024 * 1024 + 4],
    [8 * 1024 * 1024 + 4, 8 * 1024 * 1024 + 4],
  ]);

  // Pre-aborted signal rejects immediately without slicing.
  const preAborted = new AbortController();
  preAborted.abort();
  await assert.rejects(
    () => digest(new Blob(["abc"]), { signal: preAborted.signal }),
    (err) => isAbortError(err),
  );

  // Aborting mid-hash stops before subsequent chunks.
  const midAbort = new AbortController();
  let midSlices = 0;
  const abortableBlob = {
    size: 8 * 1024 * 1024 + 4,
    slice() {
      midSlices += 1;
      midAbort.abort();
      return new Blob(["ab"]);
    },
  } as unknown as Blob;
  await assert.rejects(
    () => digest(abortableBlob, { signal: midAbort.signal }),
    (err) => isAbortError(err),
  );
  assert.equal(midSlices, 1);

  // Fallback yields to the event loop between chunks so timers are not starved.
  let timerFiredBeforeSecondChunk = false;
  let yieldSlices = 0;
  const yieldingBlob = {
    size: 8 * 1024 * 1024 + 4,
    slice() {
      yieldSlices += 1;
      if (yieldSlices === 1) {
        setTimeout(() => {
          timerFiredBeforeSecondChunk = true;
        }, 0);
      }
      return new Blob(["ab"]);
    },
  } as unknown as Blob;
  await digest(yieldingBlob);
  assert.equal(yieldSlices, 2);
  assert.equal(timerFiredBeforeSecondChunk, true);
});

test("digest delegates to module Web Worker when Worker is available, reports progress, handles abort and errors, and avoids main-thread slicing", async () => {
  type PostedMessage = { file: Blob };
  type WorkerMsg =
    | { type: "progress"; loaded: number; total: number }
    | { type: "done"; digest: string }
    | { type: "error"; error: string };

  interface FakeWorkerRecord {
    url: URL | string;
    options?: WorkerOptions;
    posted: PostedMessage[];
    terminated: boolean;
    instance: FakeWorker;
  }

  const created: FakeWorkerRecord[] = [];
  let behavior: (worker: FakeWorker, data: PostedMessage) => void = () => {};

  class FakeWorker {
    onmessage: ((event: MessageEvent<WorkerMsg>) => void) | null = null;
    onerror: ((event: ErrorEvent) => void) | null = null;
    onmessageerror: ((event: MessageEvent) => void) | null = null;
    readonly record: FakeWorkerRecord;

    constructor(url: URL | string, options?: WorkerOptions) {
      this.record = { url, options, posted: [], terminated: false, instance: this };
      created.push(this.record);
    }

    postMessage(data: PostedMessage) {
      this.record.posted.push(data);
      behavior(this, data);
    }

    terminate() {
      this.record.terminated = true;
    }

    emitMessage(data: WorkerMsg) {
      this.onmessage?.({ data } as MessageEvent<WorkerMsg>);
    }

    emitError(message: string) {
      this.onerror?.({ message } as ErrorEvent);
    }

    emitMessageError() {
      this.onmessageerror?.({} as MessageEvent);
    }
  }

  const prevWorker = (globalThis as Record<string, unknown>).Worker;
  Object.defineProperty(globalThis, "Worker", { value: FakeWorker, configurable: true, writable: true });

  try {
    // 1. Empty file resolves immediately without spawning a Worker.
    const emptyProgress: Array<[number, number]> = [];
    const emptyObjProgress: Array<{ loaded: number; total: number }> = [];
    assert.equal(
      await digest(new Blob([]), { onProgress: (loaded, total) => emptyProgress.push([loaded, total]) }),
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    );
    assert.deepEqual(emptyProgress, [[0, 0]]);
    assert.equal(
      await digest(new Blob([]), (p) => emptyObjProgress.push(p)),
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    );
    assert.deepEqual(emptyObjProgress, [{ loaded: 0, total: 0 }]);
    assert.equal(created.length, 0);

    // 2. Pre-aborted signal rejects immediately without spawning a Worker.
    const preAborted = new AbortController();
    preAborted.abort();
    await assert.rejects(
      () => digest(new Blob(["abc"]), { signal: preAborted.signal }),
      (err) => isAbortError(err),
    );
    assert.equal(created.length, 0);

    // 3. Regression test: when Worker is available, digest delegates off the main thread and never calls file.slice() synchronously.
    let mainThreadSliceCalls = 0;
    const trackedBlob = {
      size: 1024,
      slice() {
        mainThreadSliceCalls += 1;
        throw new Error("file.slice() must not run on the main thread when Worker is available");
      },
    } as unknown as Blob;
    behavior = (worker) => {
      queueMicrotask(() => {
        worker.emitMessage({ type: "progress", loaded: 512, total: 1024 });
        worker.emitMessage({ type: "progress", loaded: 1024, total: 1024 });
        worker.emitMessage({ type: "done", digest: "deadbeef".repeat(8) });
      });
    };
    const progressCalls: Array<[number, number]> = [];
    const result = await digest(trackedBlob, {
      onProgress: (loaded, total) => progressCalls.push([loaded, total]),
    });
    assert.equal(mainThreadSliceCalls, 0);
    assert.equal(result, "deadbeef".repeat(8));
    assert.deepEqual(progressCalls, [
      [512, 1024],
      [1024, 1024],
    ]);
    assert.equal(created.length, 1);
    assert.equal(created[0].options?.type, "module");
    assert.match(String(created[0].url), /digest\.worker\.(ts|js)$/);
    assert.equal(created[0].posted[0].file, trackedBlob);
    assert.equal(created[0].terminated, true);

    // 4. Function callback form receives progress objects and terminates worker.
    const objProgress: Array<{ loaded: number; total: number }> = [];
    const res2 = await digest(new Blob(["xyz"]), (p) => objProgress.push(p));
    assert.equal(res2, "deadbeef".repeat(8));
    assert.deepEqual(objProgress, [
      { loaded: 512, total: 1024 },
      { loaded: 1024, total: 1024 },
    ]);
    assert.equal(created.at(-1)!.terminated, true);

    // 5. Aborting mid-hash terminates worker immediately and rejects with AbortError.
    const midAbort = new AbortController();
    behavior = () => {};
    const pendingAbort = digest(new Blob(["large"]), { signal: midAbort.signal });
    const abortWorker = created.at(-1)!;
    assert.equal(abortWorker.terminated, false);
    midAbort.abort();
    await assert.rejects(
      () => pendingAbort,
      (err) => isAbortError(err),
    );
    assert.equal(abortWorker.terminated, true);

    // 6. Worker error message rejects and terminates worker.
    behavior = (worker) => {
      queueMicrotask(() => worker.emitMessage({ type: "error", error: "disk read failed" }));
    };
    await assert.rejects(() => digest(new Blob(["err"])), /disk read failed/);
    assert.equal(created.at(-1)!.terminated, true);

    // 7. Worker onerror rejects and terminates worker.
    behavior = (worker) => {
      queueMicrotask(() => worker.emitError("worker crashed"));
    };
    await assert.rejects(() => digest(new Blob(["err"])), /worker crashed/);
    assert.equal(created.at(-1)!.terminated, true);

    // 8. Worker onmessageerror rejects and terminates worker.
    behavior = (worker) => {
      queueMicrotask(() => worker.emitMessageError());
    };
    await assert.rejects(() => digest(new Blob(["err"])), /deserialization failed/);
    assert.equal(created.at(-1)!.terminated, true);

    // 9. Synchronous postMessage throw rejects and terminates worker.
    behavior = () => {
      throw new Error("DataCloneError");
    };
    await assert.rejects(() => digest(new Blob(["err"])), /DataCloneError/);
    assert.equal(created.at(-1)!.terminated, true);
  } finally {
    if (prevWorker === undefined) {
      delete (globalThis as Record<string, unknown>).Worker;
    } else {
      Object.defineProperty(globalThis, "Worker", { value: prevWorker, configurable: true, writable: true });
    }
  }
});

test("digest.worker hashes empty, single-chunk, and multi-chunk blobs and reports errors", async () => {
  const posted: Array<
    | { type: "progress"; loaded: number; total: number }
    | { type: "done"; digest: string }
    | { type: "error"; error: string }
  > = [];
  const fakeSelf: {
    onmessage: ((event: MessageEvent<{ file: Blob }>) => Promise<void>) | null;
    postMessage: (message: (typeof posted)[number]) => void;
  } = {
    onmessage: null,
    postMessage(message) {
      posted.push(message);
    },
  };
  const prevSelf = (globalThis as Record<string, unknown>).self;
  Object.defineProperty(globalThis, "self", { value: fakeSelf, configurable: true, writable: true });

  try {
    await import("../src/api/digest.worker");
    assert.ok(typeof fakeSelf.onmessage === "function");

    // 1. Empty blob
    posted.length = 0;
    await fakeSelf.onmessage!({ data: { file: new Blob([]) } } as MessageEvent<{ file: Blob }>);
    assert.deepEqual(posted, [
      { type: "progress", loaded: 0, total: 0 },
      { type: "done", digest: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" },
    ]);

    // 2. Single-chunk blob
    posted.length = 0;
    await fakeSelf.onmessage!({ data: { file: new Blob(["abc"]) } } as MessageEvent<{ file: Blob }>);
    assert.deepEqual(posted, [
      { type: "progress", loaded: 3, total: 3 },
      { type: "done", digest: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" },
    ]);

    // 3. Multi-chunk blob (> 8 MiB)
    posted.length = 0;
    let slices = 0;
    const fakeLarge = {
      size: 8 * 1024 * 1024 + 4,
      slice() {
        slices += 1;
        return new Blob(["ab"]);
      },
    } as unknown as Blob;
    await fakeSelf.onmessage!({ data: { file: fakeLarge } } as MessageEvent<{ file: Blob }>);
    assert.equal(slices, 2);
    assert.deepEqual(posted, [
      { type: "progress", loaded: 8 * 1024 * 1024, total: 8 * 1024 * 1024 + 4 },
      { type: "progress", loaded: 8 * 1024 * 1024 + 4, total: 8 * 1024 * 1024 + 4 },
      { type: "done", digest: await digest(new Blob(["abab"])) },
    ]);

    // 4. Error propagation (Error and non-Error)
    posted.length = 0;
    const failingBlob = {
      size: 16,
      slice() {
        throw new Error("slice read error");
      },
    } as unknown as Blob;
    await fakeSelf.onmessage!({ data: { file: failingBlob } } as MessageEvent<{ file: Blob }>);
    assert.deepEqual(posted, [{ type: "error", error: "slice read error" }]);

    posted.length = 0;
    const nonErrorBlob = {
      size: 16,
      slice() {
        throw "raw-failure";
      },
    } as unknown as Blob;
    await fakeSelf.onmessage!({ data: { file: nonErrorBlob } } as MessageEvent<{ file: Blob }>);
    assert.deepEqual(posted, [{ type: "error", error: "SHA-256 digest failed." }]);
  } finally {
    Object.defineProperty(globalThis, "self", { value: prevSelf, configurable: true, writable: true });
  }
});

test("downloadBlob triggers anchor download and schedules object URL revocation", () => {
  const env = installBrowserEnv("http://localhost:5173/");
  const origSetTimeout = globalThis.setTimeout;
  const scheduled: Array<() => void> = [];
  globalThis.setTimeout = ((fn: () => void) => {
    scheduled.push(fn);
    return 1 as unknown as ReturnType<typeof setTimeout>;
  }) as typeof setTimeout;
  try {
    downloadBlob(new Blob(["hello"]), "mesh.obj");
    assert.equal(env.objectUrls.length, 1);
    assert.equal(env.createdAnchors.length, 1);
    assert.equal(env.createdAnchors[0].href, "blob:mock-1");
    assert.equal(env.createdAnchors[0].download, "mesh.obj");
    assert.equal(env.createdAnchors[0].clicked, true);
    assert.equal(env.revokedUrls.length, 0);
    scheduled.forEach((fn) => fn());
    assert.deepEqual(env.revokedUrls, ["blob:mock-1"]);
  } finally {
    globalThis.setTimeout = origSetTimeout;
    env.restore();
  }
});

test("downloadBoundFile validates status, binding, etag, size, and SHA-256 before downloading", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  const payload = "v 0 0 0\n";
  const expectedSha = await digest(new Blob([payload]));
  const origSetTimeout = globalThis.setTimeout;
  globalThis.setTimeout = (() => 1 as unknown as ReturnType<typeof setTimeout>) as typeof setTimeout;

  let responseFactory = () =>
    new Response(payload, {
      status: 200,
      headers: { "X-Studio-Mesh-Binding": expectedSha, etag: `"${expectedSha}"` },
    });
  const mock = stubFetch(() => responseFactory());
  try {
    const stages: Array<{ phase: string; loaded: number; total: number | null }> = [];
    await downloadBoundFile("/download", "mesh.obj", expectedSha, true, payload.length, (stage) => stages.push(stage));
    assert.equal(env.createdAnchors.length, 1);
    assert.equal(env.createdAnchors[0].download, "mesh.obj");
    assert.ok(stages.some((s) => s.phase === "downloading"));
    assert.ok(stages.some((s) => s.phase === "verifying"));
    assert.equal(stages.at(-1)?.phase, "verifying");
    assert.equal(stages.at(-1)?.loaded, payload.length);

    // Non-native ignores etag and digest when size matches.
    const nonNativeStages: Array<{ phase: string }> = [];
    responseFactory = () => new Response("other", { status: 200, headers: { "X-Studio-Mesh-Binding": "bind-1" } });
    await downloadBoundFile("/download", "out.obj", "bind-1", false, 5, (stage) => nonNativeStages.push(stage));
    assert.equal(env.createdAnchors.length, 2);
    assert.ok(nonNativeStages.some((s) => s.phase === "downloading"));
    assert.ok(!nonNativeStages.some((s) => s.phase === "verifying"));

    // Non-200 status fails.
    responseFactory = () =>
      new Response(payload, {
        status: 206,
        headers: { "X-Studio-Mesh-Binding": expectedSha, etag: `"${expectedSha}"` },
      });
    await assert.rejects(() => downloadBoundFile("/download", "mesh.obj", expectedSha, true), /Download is incomplete/);

    // Binding mismatch fails.
    responseFactory = () =>
      new Response(payload, { status: 200, headers: { "X-Studio-Mesh-Binding": "wrong", etag: `"${expectedSha}"` } });
    await assert.rejects(() => downloadBoundFile("/download", "mesh.obj", expectedSha, true), /Download is incomplete/);

    // Native etag mismatch fails.
    responseFactory = () =>
      new Response(payload, { status: 200, headers: { "X-Studio-Mesh-Binding": expectedSha, etag: '"other"' } });
    await assert.rejects(() => downloadBoundFile("/download", "mesh.obj", expectedSha, true), /Download is incomplete/);

    // Size mismatch fails.
    responseFactory = () =>
      new Response(payload, {
        status: 200,
        headers: { "X-Studio-Mesh-Binding": expectedSha, etag: `"${expectedSha}"` },
      });
    await assert.rejects(
      () => downloadBoundFile("/download", "mesh.obj", expectedSha, true, payload.length + 1),
      /Downloaded bytes do not match/,
    );

    // Native digest mismatch fails.
    responseFactory = () =>
      new Response("tampered", {
        status: 200,
        headers: { "X-Studio-Mesh-Binding": expectedSha, etag: `"${expectedSha}"` },
      });
    await assert.rejects(
      () => downloadBoundFile("/download", "mesh.obj", expectedSha, true),
      /Downloaded bytes do not match/,
    );
  } finally {
    globalThis.setTimeout = origSetTimeout;
    mock.restore();
    env.restore();
  }
});

test("openRunEvents parses split SSE frames, deduplicates IDs, handles terminal events, errors, and abort", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  const encoder = new TextEncoder();

  // 1. Streaming events + comment block + duplicate ID + event without numeric id + terminal event.
  const chunks = [
    ": keepalive\n\n",
    'event: update\ndata: {"id":1,"type":"step",',
    '"payload":{"n":1},"created_at":"2026-01-01T00:00:00Z"}\n\n',
    'data: {"id":1,"type":"dup","payload":{},"created_at":"2026-01-01T00:00:00Z"}\n\n',
    'data: {"type":"no-id","payload":{},"created_at":"2026-01-01T00:00:01Z"}\n\n',
    'event: terminal\ndata: {"state":"COMPLETED"}\n\n',
  ];
  let mock = stubFetch(() => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
        controller.close();
      },
    });
    return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
  });
  try {
    const received: StreamEvent[] = [];
    const terminals: string[] = [];
    const errors: Error[] = [];
    await new Promise<void>((resolve) => {
      openRunEvents("p1", "r1", {
        onEvent: (event) => received.push(event),
        onTerminal: (state) => {
          terminals.push(state);
          resolve();
        },
        onError: (err) => {
          errors.push(err);
          resolve();
        },
      });
    });
    assert.equal(received.length, 2);
    assert.equal(received[0].id, 1);
    assert.equal(received[1].type, "no-id");
    assert.deepEqual(terminals, ["COMPLETED"]);
    assert.equal(errors.length, 0);
    mock.restore();

    // 2. Non-ok response invokes onError.
    mock = stubFetch(() => new Response("nope", { status: 503, statusText: "Unavailable" }));
    const err = await new Promise<Error>((resolve) => {
      openRunEvents("p1", "r2", {
        onEvent: () => {},
        onTerminal: () => {},
        onError: resolve,
      });
    });
    assert.ok(err instanceof ApiError);
    assert.equal(err.status, 503);
    mock.restore();

    // 3. Non-Error throw is wrapped in Error.
    mock = stubFetch(() => Promise.reject("raw failure"));
    const wrapped = await new Promise<Error>((resolve) => {
      openRunEvents("p1", "r3", {
        onEvent: () => {},
        onTerminal: () => {},
        onError: resolve,
      });
    });
    assert.equal(wrapped.message, "raw failure");
    mock.restore();

    // 4. Explicit abort suppresses onError.
    let errorCalled = false;
    mock = stubFetch((_url, init) => {
      return new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(new Error("aborted")));
      });
    });
    const close = openRunEvents("p1", "r4", {
      onEvent: () => {},
      onTerminal: () => {},
      onError: () => {
        errorCalled = true;
      },
    });
    close();
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(errorCalled, false);
  } finally {
    mock.restore();
    env.restore();
  }
});

test("openRunEvents forwards after cursor, sets Last-Event-ID when non-zero, and batches frames per chunk", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  const encoder = new TextEncoder();

  // 1. Default after=0 omits Last-Event-ID header.
  let mock = stubFetch(() => {
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('event: terminal\ndata: {"state":"COMPLETED"}\n\n'));
        controller.close();
      },
    });
    return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
  });
  try {
    await new Promise<void>((resolve, reject) => {
      openRunEvents("p1", "r0", {
        onEvents: () => {},
        onTerminal: () => resolve(),
        onError: reject,
      });
    });
    assert.equal(mock.calls.length, 1);
    assert.equal(mock.calls[0].url, "/v1/projects/p1/runs/r0/events?after=0");
    assert.equal(new Headers(mock.calls[0].init?.headers).get("Last-Event-ID"), null);
    mock.restore();

    // 2. Non-zero after sets query param + Last-Event-ID, filters <= cursor, and batches all frames in a chunk.
    const singleChunkWithThreeEvents = [
      'data: {"id":42,"type":"stale","payload":{},"created_at":"2026-01-01T00:00:00Z"}\n\n',
      'data: {"id":43,"type":"step","payload":{"k":1},"created_at":"2026-01-01T00:00:01Z"}\n\n',
      'data: {"id":44,"type":"step","payload":{"k":2},"created_at":"2026-01-01T00:00:02Z"}\n\n',
      'data: {"id":45,"type":"step","payload":{"k":3},"created_at":"2026-01-01T00:00:03Z"}\n\n',
    ].join("");
    const terminalChunkWithTrailingEvent = [
      'data: {"id":46,"type":"step","payload":{"k":4},"created_at":"2026-01-01T00:00:04Z"}\n\n',
      'event: terminal\ndata: {"state":"COMPLETED"}\n\n',
    ].join("");

    mock = stubFetch(() => {
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode(singleChunkWithThreeEvents));
          controller.enqueue(encoder.encode(terminalChunkWithTrailingEvent));
          controller.close();
        },
      });
      return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    });

    const batches: StreamEvent[][] = [];
    const callOrder: string[] = [];
    await new Promise<void>((resolve, reject) => {
      openRunEvents(
        "p1",
        "r1",
        {
          onEvents: (batch) => {
            batches.push(batch);
            callOrder.push(`batch:${batch.map((e) => e.id).join(",")}`);
          },
          onTerminal: (state) => {
            callOrder.push(`terminal:${state}`);
            resolve();
          },
          onError: reject,
        },
        { after: 42 },
      );
    });

    assert.equal(mock.calls.length, 1);
    assert.equal(mock.calls[0].url, "/v1/projects/p1/runs/r1/events?after=42");
    assert.equal(new Headers(mock.calls[0].init?.headers).get("Last-Event-ID"), "42");
    assert.equal(batches.length, 2);
    assert.deepEqual(
      batches[0].map((e) => e.id),
      [43, 44, 45],
    );
    assert.deepEqual(
      batches[1].map((e) => e.id),
      [46],
    );
    assert.deepEqual(callOrder, ["batch:43,44,45", "batch:46", "terminal:COMPLETED"]);
  } finally {
    mock.restore();
    env.restore();
  }
});

test("listResources paginates until next_cursor is null", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  let page = 0;
  const mock = stubFetch((url) => {
    page += 1;
    if (page === 1) {
      assert.equal(url, "/v1/projects/p1/resources?limit=200");
      return new Response(JSON.stringify({ resources: [{ id: "r1", name: "ct" }], next_cursor: "c2" }), {
        status: 200,
      });
    }
    assert.equal(url, "/v1/projects/p1/resources?limit=200&cursor=c2");
    return new Response(JSON.stringify({ resources: [{ id: "r2", name: "mesh" }], next_cursor: null }), {
      status: 200,
    });
  });
  try {
    const result = await listResources("p1");
    assert.deepEqual(
      result.resources.map((r) => r.id),
      ["r1", "r2"],
    );
  } finally {
    mock.restore();
    env.restore();
  }
});

test("listResources throws when a pagination cursor repeats", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  const mock = stubFetch(
    () =>
      new Response(JSON.stringify({ resources: [{ id: "r1", name: "ct" }], next_cursor: "c2" }), {
        status: 200,
      }),
  );
  try {
    await assert.rejects(() => listResources("p1"), /Resource pagination repeated a cursor/);
  } finally {
    mock.restore();
    env.restore();
  }
});

test("resumeUpload handles fresh, resumed, complete, 404, importing, consumed, cached-sha, and hash-mismatch states", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  const file = new File(["hello-world"], "scan.bin");
  const expectedSha = await digest(file);
  const key = `studio.upload:p1:${expectedSha}:scan.bin`;

  let getResponse: () => Response = () => new Response("", { status: 404 });
  let completeResponse: () => Response = () => new Response(JSON.stringify({ ok: true }), { status: 200 });
  let beganCount = 0;
  let chunkOffsets: number[] = [];

  const mock = stubFetch((rawUrl, init) => {
    const url = String(rawUrl);
    if (url.endsWith("/uploads") && init?.method === "POST") {
      beganCount += 1;
      return new Response(
        JSON.stringify({ id: `u-${beganCount}`, state: "OPEN", offset: 0, expected_sha256: expectedSha }),
        { status: 200 },
      );
    }
    if (url.includes("/chunks") && init?.method === "PUT") {
      const headers = new Headers(init.headers);
      chunkOffsets.push(Number(headers.get("X-Upload-Offset")));
      return new Response(JSON.stringify({ id: "u-1", offset: file.size, state: "OPEN" }), { status: 200 });
    }
    if (url.endsWith("/complete")) return completeResponse();
    if (url.includes("/uploads/")) return getResponse();
    return new Response("unexpected", { status: 500 });
  });

  try {
    // 1. Fresh upload emits hashing, uploading, and verifying phases
    const progressEvents: UploadProgress[] = [];
    let computedSha = "";
    const first = await resumeUpload("p1", file, {
      onProgress: (p) => progressEvents.push(p),
      onDigestComputed: (sha) => {
        computedSha = sha;
      },
    });
    assert.equal(first.status, "uploaded");
    assert.equal(first.id, "u-1");
    assert.equal(first.key, key);
    assert.equal(computedSha, expectedSha);
    assert.equal(env.sessionStorage.getItem(key), "u-1");
    assert.deepEqual(chunkOffsets, [0]);
    assert.ok(progressEvents.some((p) => p.phase === "hashing"));
    assert.ok(progressEvents.some((p) => p.phase === "uploading" && p.percent === 100));
    assert.ok(progressEvents.some((p) => p.phase === "verifying"));

    // 2. Resuming OPEN upload from partial offset with cached SHA skips hashing
    chunkOffsets = [];
    const resumedEvents: UploadProgress[] = [];
    getResponse = () =>
      new Response(JSON.stringify({ id: "u-1", state: "OPEN", offset: 5, expected_sha256: expectedSha }), {
        status: 200,
      });
    const resumed = await resumeUpload("p1", file, {
      expectedSha256: expectedSha,
      onProgress: (p) => resumedEvents.push(p),
    });
    assert.equal(resumed.status, "uploaded");
    assert.equal(resumed.id, "u-1");
    assert.deepEqual(chunkOffsets, [5]);
    assert.equal(
      resumedEvents.some((p) => p.phase === "hashing"),
      false,
    );

    // 3. Already COMPLETE upload skips chunks & complete call
    chunkOffsets = [];
    getResponse = () =>
      new Response(JSON.stringify({ id: "u-1", state: "COMPLETE", offset: file.size, expected_sha256: expectedSha }), {
        status: 200,
      });
    const done = await resumeUpload("p1", file);
    assert.equal(done.status, "uploaded");
    assert.equal(done.id, "u-1");
    assert.deepEqual(chunkOffsets, []);

    // 4. IMPORTING throws
    getResponse = () =>
      new Response(JSON.stringify({ id: "u-1", state: "IMPORTING", offset: file.size, expected_sha256: expectedSha }), {
        status: 200,
      });
    await assert.rejects(() => resumeUpload("p1", file), /already being imported/);

    // 5. CONSUMED returns structured duplicate signal without calling window.confirm; allowDuplicate uploads a second copy
    getResponse = () =>
      new Response(JSON.stringify({ id: "u-1", state: "CONSUMED", offset: file.size, expected_sha256: expectedSha }), {
        status: 200,
      });
    let confirmCalled = false;
    (globalThis.window as unknown as { confirm: () => boolean }).confirm = () => {
      confirmCalled = true;
      return true;
    };
    const duplicate = await resumeUpload("p1", file);
    assert.equal(confirmCalled, false);
    assert.deepEqual(duplicate, {
      status: "duplicate_consumed",
      key,
      previousUploadId: "u-1",
      sha256: expectedSha,
    });

    const secondCopy = await resumeUpload("p1", file, { allowDuplicate: true, expectedSha256: expectedSha });
    assert.equal(secondCopy.status, "uploaded");
    assert.equal(secondCopy.id, "u-2");

    // 6. 404 on stored session starts a fresh upload; non-404 rethrows
    getResponse = () => new Response("", { status: 404 });
    const recovered = await resumeUpload("p1", file);
    assert.equal(recovered.status, "uploaded");
    assert.equal(recovered.id, "u-3");

    getResponse = () => new Response("", { status: 500 });
    await assert.rejects(
      () => resumeUpload("p1", file),
      (err: unknown) => err instanceof ApiError && err.status === 500,
    );

    // 7. UPLOAD_HASH_MISMATCH removes sessionStorage key
    getResponse = () =>
      new Response(JSON.stringify({ id: "u-3", state: "OPEN", offset: file.size, expected_sha256: expectedSha }), {
        status: 200,
      });
    completeResponse = () =>
      new Response(JSON.stringify({ error: { code: "UPLOAD_HASH_MISMATCH", message: "bad sha" } }), { status: 409 });
    await assert.rejects(
      () => resumeUpload("p1", file),
      (err: unknown) => err instanceof ApiError && err.code === "UPLOAD_HASH_MISMATCH",
    );
    assert.equal(env.sessionStorage.getItem(key), null);
  } finally {
    mock.restore();
    env.restore();
  }
});

test("resumeUpload retries transient 502 and network chunk errors with exponential backoff and syncs 409 UPLOAD_OFFSET", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  const file = new File(["0123456789"], "retry.bin");
  const expectedSha = await digest(file);
  const delays: number[] = [];
  const noopSleep = async (ms: number) => {
    delays.push(ms);
  };

  let chunkCalls = 0;
  let chunkMode: "transient-then-ok" | "always-502" | "offset-409" | "non-retryable-422" = "transient-then-ok";
  const seenOffsets: number[] = [];

  const mock = stubFetch((rawUrl, init) => {
    const url = String(rawUrl);
    if (url.endsWith("/uploads") && init?.method === "POST") {
      return new Response(JSON.stringify({ id: "u-retry", state: "OPEN", offset: 0, expected_sha256: expectedSha }), {
        status: 200,
      });
    }
    if (url.includes("/chunks") && init?.method === "PUT") {
      chunkCalls += 1;
      const offset = Number(new Headers(init.headers).get("X-Upload-Offset"));
      seenOffsets.push(offset);
      if (chunkMode === "transient-then-ok") {
        if (chunkCalls === 1) return new Response("bad gateway", { status: 502, statusText: "Bad Gateway" });
        if (chunkCalls === 2) return Promise.reject(new TypeError("Failed to fetch"));
        return new Response(JSON.stringify({ id: "u-retry", offset: file.size, state: "OPEN" }), { status: 200 });
      }
      if (chunkMode === "always-502") {
        return new Response("bad gateway", { status: 502, statusText: "Bad Gateway" });
      }
      if (chunkMode === "offset-409") {
        if (offset === 0) {
          return new Response(
            JSON.stringify({
              error: {
                code: "UPLOAD_OFFSET",
                message: "chunk offset does not match the durable offset",
                reason_details: { expected_offset: 6 },
              },
            }),
            { status: 409 },
          );
        }
        return new Response(JSON.stringify({ id: "u-retry", offset: file.size, state: "OPEN" }), { status: 200 });
      }
      return new Response(JSON.stringify({ error: { code: "INVALID_CHUNK", message: "bad" } }), { status: 422 });
    }
    if (url.endsWith("/complete")) return new Response(JSON.stringify({ ok: true }), { status: 200 });
    return new Response("", { status: 404 });
  });

  try {
    // 1. Transient 502 + network failure recover automatically on attempt 3
    const events: UploadProgress[] = [];
    const ok = await resumeUpload("p1", file, {
      expectedSha256: expectedSha,
      onProgress: (p) => events.push(p),
      retryBaseDelayMs: 100,
      sleep: noopSleep,
    });
    assert.equal(ok.status, "uploaded");
    assert.deepEqual(delays, [100, 200]);
    const retryEvents = events.filter((e) => e.phase === "retrying");
    assert.equal(retryEvents.length, 2);
    assert.equal(retryEvents[0].attempt, 1);
    assert.equal(retryEvents[1].attempt, 2);

    // 2. Exhausting 3 retries throws the 502 ApiError
    env.sessionStorage.clear();
    chunkCalls = 0;
    delays.length = 0;
    chunkMode = "always-502";
    await assert.rejects(
      () => resumeUpload("p1", file, { expectedSha256: expectedSha, retryBaseDelayMs: 50, sleep: noopSleep }),
      (err: unknown) => err instanceof ApiError && err.status === 502,
    );
    assert.equal(chunkCalls, 4); // 1 initial + 3 retries
    assert.deepEqual(delays, [50, 100, 200]);

    // 3. HTTP 409 UPLOAD_OFFSET syncs client offset to expected_offset and completes
    env.sessionStorage.clear();
    chunkCalls = 0;
    seenOffsets.length = 0;
    chunkMode = "offset-409";
    const synced = await resumeUpload("p1", file, { expectedSha256: expectedSha, sleep: noopSleep });
    assert.equal(synced.status, "uploaded");
    assert.deepEqual(seenOffsets, [0, 6]);

    // 4. Non-retryable 422 fails immediately without retry
    env.sessionStorage.clear();
    chunkCalls = 0;
    delays.length = 0;
    chunkMode = "non-retryable-422";
    await assert.rejects(
      () => resumeUpload("p1", file, { expectedSha256: expectedSha, sleep: noopSleep }),
      (err: unknown) => err instanceof ApiError && err.status === 422,
    );
    assert.equal(chunkCalls, 1);
    assert.deepEqual(delays, []);
  } finally {
    mock.restore();
    env.restore();
  }
});

test("resumeUpload and abortableSleep cancel cleanly via AbortSignal", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  const file = new File(["abcdef"], "cancel.bin");
  const expectedSha = await digest(file);

  // abortableSleep resolves normally and aborts immediately when signalled
  await abortableSleep(1);
  const sleepCtrl = new AbortController();
  const pendingSleep = abortableSleep(10_000, sleepCtrl.signal);
  sleepCtrl.abort();
  await assert.rejects(
    () => pendingSleep,
    (err) => isAbortError(err),
  );

  // Cancel during retry backoff in resumeUpload
  const uploadCtrl = new AbortController();
  const mock = stubFetch((rawUrl, init) => {
    const url = String(rawUrl);
    if (url.endsWith("/uploads") && init?.method === "POST") {
      return new Response(JSON.stringify({ id: "u-cancel", state: "OPEN", offset: 0, expected_sha256: expectedSha }), {
        status: 200,
      });
    }
    if (url.includes("/chunks") && init?.method === "PUT") {
      return new Response("bad gateway", { status: 502 });
    }
    return new Response("", { status: 404 });
  });

  try {
    await assert.rejects(
      () =>
        resumeUpload("p1", file, {
          expectedSha256: expectedSha,
          signal: uploadCtrl.signal,
          retryBaseDelayMs: 10_000,
          onProgress: (p) => {
            if (p.phase === "retrying") uploadCtrl.abort();
          },
        }),
      (err) => isAbortError(err),
    );
    assert.equal(UPLOAD_CHUNK_BYTES, 8 * 1024 * 1024);
  } finally {
    mock.restore();
    env.restore();
  }
});
