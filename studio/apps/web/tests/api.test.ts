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
  openRunEvents,
  sessionHeaders,
  studioFetch,
  studioUser,
  uploadChunk,
  type StreamEvent,
} from "../src/api/client";
import { newIdempotencyKey } from "../src/api/idempotency";
import { listResources } from "../src/api/resources";
import { resumeUpload } from "../src/api/uploads";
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
    const result = await uploadChunk("p1", "u1", 4096, new Blob(["abcd"]));
    assert.deepEqual(result, { id: "u1", offset: 4100, state: "OPEN" });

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

test("digest computes SHA-256 across single and multi-chunk blobs", async () => {
  assert.equal(await digest(new Blob([])), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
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
  const hash = await digest(fakeLarge);
  assert.equal(slices, 2);
  assert.equal(hash, await digest(new Blob(["abab"])));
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

test("resumeUpload handles fresh, resumed, complete, 404, importing, consumed, and hash-mismatch states", async () => {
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
    // 1. Fresh upload
    const progressMsgs: string[] = [];
    const first = await resumeUpload("p1", file, (msg) => progressMsgs.push(msg));
    assert.equal(first.id, "u-1");
    assert.equal(first.key, key);
    assert.equal(env.sessionStorage.getItem(key), "u-1");
    assert.deepEqual(chunkOffsets, [0]);
    assert.ok(progressMsgs[0].includes("Uploading"));

    // 2. Resuming OPEN upload from partial offset
    chunkOffsets = [];
    getResponse = () =>
      new Response(JSON.stringify({ id: "u-1", state: "OPEN", offset: 5, expected_sha256: expectedSha }), {
        status: 200,
      });
    const resumed = await resumeUpload("p1", file, () => {});
    assert.equal(resumed.id, "u-1");
    assert.deepEqual(chunkOffsets, [5]);

    // 3. Already COMPLETE upload skips chunks & complete call
    chunkOffsets = [];
    getResponse = () =>
      new Response(JSON.stringify({ id: "u-1", state: "COMPLETE", offset: file.size, expected_sha256: expectedSha }), {
        status: 200,
      });
    const done = await resumeUpload("p1", file, () => {});
    assert.equal(done.id, "u-1");
    assert.deepEqual(chunkOffsets, []);

    // 4. IMPORTING throws
    getResponse = () =>
      new Response(JSON.stringify({ id: "u-1", state: "IMPORTING", offset: file.size, expected_sha256: expectedSha }), {
        status: 200,
      });
    await assert.rejects(() => resumeUpload("p1", file, () => {}), /already being imported/);

    // 5. CONSUMED rejects if confirm returns false, re-uploads if confirm returns true
    getResponse = () =>
      new Response(JSON.stringify({ id: "u-1", state: "CONSUMED", offset: file.size, expected_sha256: expectedSha }), {
        status: 200,
      });
    (globalThis.window as unknown as { confirm: () => boolean }).confirm = () => false;
    await assert.rejects(() => resumeUpload("p1", file, () => {}), /Already imported/);
    (globalThis.window as unknown as { confirm: () => boolean }).confirm = () => true;
    const secondCopy = await resumeUpload("p1", file, () => {});
    assert.equal(secondCopy.id, "u-2");

    // 6. 404 on stored session starts a fresh upload; non-404 rethrows
    getResponse = () => new Response("", { status: 404 });
    const recovered = await resumeUpload("p1", file, () => {});
    assert.equal(recovered.id, "u-3");

    getResponse = () => new Response("", { status: 500 });
    await assert.rejects(
      () => resumeUpload("p1", file, () => {}),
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
      () => resumeUpload("p1", file, () => {}),
      (err: unknown) => err instanceof ApiError && err.code === "UPLOAD_HASH_MISMATCH",
    );
    assert.equal(env.sessionStorage.getItem(key), null);
  } finally {
    mock.restore();
    env.restore();
  }
});
