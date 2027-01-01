import test from "node:test";
import assert from "node:assert/strict";
import {
  admitTexture,
  ENCODED_LIMIT,
  normals,
  parseObj,
  parsePacked,
  readBounded,
  type MeshGeometry,
  type MeshModel,
} from "../src/mesh/geometry";
import { stubFetch } from "./test_env";

function toBuffer(text: string): ArrayBuffer {
  const bytes = new TextEncoder().encode(text);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

function buildPackedBuffer(
  headerObj: Record<string, unknown>,
  arrays: Array<Float32Array | Uint32Array>,
  overrideHeaderLength?: number,
): ArrayBuffer {
  const rawHeader = new TextEncoder().encode(JSON.stringify(headerObj));
  const paddedLen = Math.ceil(rawHeader.byteLength / 4) * 4;
  const headerBytes = new Uint8Array(paddedLen);
  headerBytes.fill(0x20);
  headerBytes.set(rawHeader);
  const payloadLen = arrays.reduce((sum, arr) => sum + arr.byteLength, 0);
  const total = new Uint8Array(4 + paddedLen + payloadLen);
  new DataView(total.buffer).setUint32(0, overrideHeaderLength ?? paddedLen, true);
  total.set(headerBytes, 4);
  let offset = 4 + paddedLen;
  for (const arr of arrays) {
    total.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), offset);
    offset += arr.byteLength;
  }
  return total.buffer;
}

test("readBounded reads multi-chunk responses and enforces Content-Length and streamed byte limits", async () => {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new Uint8Array([1, 2, 3]));
      controller.enqueue(new Uint8Array([4, 5]));
      controller.close();
    },
  });
  const okRes = new Response(stream, { headers: { "Content-Length": "5" } });
  const buf = await readBounded(okRes, 10);
  assert.deepEqual(Array.from(new Uint8Array(buf)), [1, 2, 3, 4, 5]);

  // Content-Length exceeds limit immediately.
  const tooLargeHeader = new Response("123456", { headers: { "Content-Length": "100" } });
  await assert.rejects(() => readBounded(tooLargeHeader, 50), /encoded byte budget/);

  // Stream exceeds limit without Content-Length.
  const overflowStream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new Uint8Array(8));
      controller.enqueue(new Uint8Array(8));
      controller.close();
    },
  });
  const overflowRes = new Response(overflowStream);
  await assert.rejects(() => readBounded(overflowRes, 10), /encoded byte budget/);

  // Progress callback reports throttled intermediate updates and final byte count.
  const updates: Array<{ loaded: number; total: number | null }> = [];
  const multiChunk = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new Uint8Array([1, 2]));
      controller.enqueue(new Uint8Array([3, 4]));
      controller.enqueue(new Uint8Array([5, 6]));
      controller.close();
    },
  });
  const tracked = new Response(multiChunk, { headers: { "Content-Length": "6" } });
  const trackedBuf = await readBounded(tracked, 10, (p) => updates.push(p), 10_000);
  assert.equal(trackedBuf.byteLength, 6);
  // With a huge throttle window, intermediate chunks are throttled; initial (0) and final (6) are always emitted.
  assert.equal(updates[0].loaded, 0);
  assert.equal(updates[0].total, 6);
  assert.equal(updates.at(-1)!.loaded, 6);
  assert.equal(updates.at(-1)!.total, 6);
  assert.ok(updates.length <= 3, `expected throttled updates, got ${updates.length}`);
});

test("admitTexture accepts small meshes and rejects textures exceeding 512 MiB combined budget", () => {
  const shared = new ArrayBuffer(48);
  const geom: MeshGeometry = {
    positions: new Float32Array(shared, 0, 9),
    indices: new Uint32Array(shared, 36, 3),
    normals: new Float32Array(9),
    center: [0, 0, 0],
  };
  assert.doesNotThrow(() => admitTexture(geom, 1024, 1024));
  // 160 MiB overhead + 6000 * 6000 * 12 (~412 MiB) > 512 MiB.
  assert.throws(() => admitTexture(geom, 6000, 6000), /512 MiB display budget/);
});

test("normals computes unit normals for valid triangles and handles degenerate triangles safely", () => {
  const pos = new Float32Array([0, 0, 0, 2, 0, 0, 0, 3, 0]);
  const idx = new Uint32Array([0, 1, 2]);
  const n = normals(pos, idx);
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(n[i * 3]) < 1e-6);
    assert.ok(Math.abs(n[i * 3 + 1]) < 1e-6);
    assert.ok(Math.abs(n[i * 3 + 2] - 1) < 1e-6);
  }

  // Degenerate zero-area triangle produces finite zero normals (no NaN).
  const deg = normals(new Float32Array([1, 1, 1, 1, 1, 1, 1, 1, 1]), new Uint32Array([0, 1, 2]));
  assert.ok(Array.from(deg).every(Number.isFinite));
});

test("parseObj parses triangles, quads, comments, negative indices, and UV seams", () => {
  const simple = parseObj(
    toBuffer(`
      # comment line
      v 10 20 30 # inline comment
      v 12 20 30
      v 12 22 30
      v 10 22 30
      f 1 2 3 4
    `),
  );
  assert.deepEqual(simple.center, [11, 21, 30]);
  assert.equal(simple.positions.length, 12);
  assert.deepEqual(Array.from(simple.indices), [0, 1, 2, 0, 2, 3]);
  assert.equal(simple.texcoords, undefined);

  // UV seam splitting, 3-component vt, negative indices, and shared vertex+UV reuse.
  const uvObj = parseObj(
    toBuffer(`
      v 0 0 0
      v 1 0 0
      v 0 1 0
      vt 0.0 0.0 0.5
      vt 1.0 0.0
      vt 0.0 1.0
      vt 0.5 0.5
      f 1/1 2/2 3/3
      f -3/-1 -2/-3 -1/-2
    `),
  );
  // 4 distinct (v, vt) pairs: (0,0), (1,1), (2,2), (0,3) -> 4 vertices, 6 indices.
  assert.equal(uvObj.positions.length, 12);
  assert.equal(uvObj.texcoords?.length, 8);
  assert.equal(uvObj.indices.length, 6);
  // Reuse of (1,1) and (2,2) in second face.
  assert.equal(uvObj.indices[3], 3);
  assert.equal(uvObj.indices[4], 1);
  assert.equal(uvObj.indices[5], 2);
});

test("parseObj rejects malformed geometry, out-of-bounds indices, long lines, and budget violations", () => {
  assert.throws(() => parseObj({ byteLength: ENCODED_LIMIT + 1 } as ArrayBuffer), /exceeds 256 MiB/);
  assert.throws(() => parseObj(toBuffer("v 0 0 0\nv 1 0 0\n")), /Mesh is empty/);
  assert.throws(() => parseObj(toBuffer("v 1 2\nf 1 1 1")), /three finite OBJ coordinates/);
  assert.throws(() => parseObj(toBuffer("v 1 NaN 3\nf 1 1 1")), /Nonfinite mesh coordinate/);
  assert.throws(() => parseObj(toBuffer("v 0 0 0\nvt 0.5\nf 1/1 1/1 1/1")), /Invalid OBJ texture coordinate/);
  assert.throws(
    () => parseObj(toBuffer("v 0 0 0\nvt 0.1 0.2 0.3 0.4\nf 1/1 1/1 1/1")),
    /Invalid OBJ texture coordinate/,
  );
  assert.throws(() => parseObj(toBuffer("v 0 0 0\nvt 0.1 NaN\nf 1/1 1/1 1/1")), /Invalid OBJ texture coordinate/);
  assert.throws(() => parseObj(toBuffer("v 0 0 0\nv 1 0 0\nf 1 2")), /fewer than three vertices/);
  assert.throws(() => parseObj(toBuffer("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 x 3")), /Invalid OBJ face index/);
  assert.throws(() => parseObj(toBuffer("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2")), /out of bounds/);
  assert.throws(() => parseObj(toBuffer("v 0 0 0\nf 1 2 3\nv 1 0 0\nv 0 1 0")), /references a later record/);
  assert.throws(() => parseObj(toBuffer("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2 3/1")), /Invalid OBJ face index/);
  assert.throws(() => parseObj(toBuffer(`# ${"a".repeat(17000)}\nv 0 0 0\n`)), /bounded parser limit/);
  assert.throws(() => parseObj(toBuffer(`# ${"a".repeat(17000)}`)), /bounded parser limit/);
  assert.throws(
    () => parseObj(toBuffer("v 1e308 0 0\nv -1e308 0 0\nv 0 1 0\nf 1 2 3")),
    /Display coordinate exceeds float32/,
  );
  assert.throws(
    () => parseObj(toBuffer("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 1e308 0\nf 1/1 2/1 3/1")),
    /Display UV exceeds float32/,
  );
});

test("parsePacked parses minimal and UV-bearing packed packets and validates all invariants", () => {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const indices = new Uint32Array([0, 1, 2]);
  const flat = new Float32Array([0, 0, 1, 0, 0, 1]);
  const texcoords = new Float32Array([0, 0, 1, 0, 0, 1]);

  const minimal = parsePacked(
    buildPackedBuffer(
      {
        schema: "studio-mesh-display-v1",
        vertices: 3,
        faces: 1,
        center_xyz: [1, 2, 3],
        arrays: {
          positions: { offset: 0, count: 9, dtype: "<f4", item_size: 4 },
          indices: { offset: 36, count: 3, dtype: "<u4", item_size: 4 },
        },
      },
      [positions, indices],
    ),
  );
  assert.deepEqual(minimal.center, [1, 2, 3]);
  assert.equal(minimal.positions.length, 9);
  assert.equal(minimal.flat, undefined);

  const full = parsePacked(
    buildPackedBuffer(
      {
        schema: "studio-mesh-display-v1",
        vertices: 3,
        faces: 1,
        center_xyz: [0, 0, 0],
        arrays: {
          positions: { offset: 0, count: 9, dtype: "<f4", item_size: 4 },
          indices: { offset: 36, count: 3, dtype: "<u4", item_size: 4 },
          flat: { offset: 48, count: 6, dtype: "<f4", item_size: 4 },
          texcoords: { offset: 72, count: 6, dtype: "<f4", item_size: 4 },
        },
      },
      [positions, indices, flat, texcoords],
    ),
  );
  assert.equal(full.flat?.length, 6);
  assert.equal(full.texcoords?.length, 6);

  // Error cases
  assert.throws(() => parsePacked(new ArrayBuffer(2)), /Invalid display packet size/);
  assert.throws(() => parsePacked({ byteLength: ENCODED_LIMIT + 1 } as ArrayBuffer), /Invalid display packet size/);
  assert.throws(
    () =>
      parsePacked(
        buildPackedBuffer(
          { schema: "studio-mesh-display-v1", vertices: 3, faces: 1, center_xyz: [0, 0, 0], arrays: {} },
          [],
          5,
        ),
      ),
    /Invalid display header/,
  );
  assert.throws(
    () =>
      parsePacked(
        buildPackedBuffer({ schema: "wrong-v0", vertices: 3, faces: 1, center_xyz: [0, 0, 0], arrays: {} }, []),
      ),
    /Unsupported display packet/,
  );
  assert.throws(
    () =>
      parsePacked(
        buildPackedBuffer(
          {
            schema: "studio-mesh-display-v1",
            vertices: 3,
            faces: 1,
            center_xyz: [0, 0, 0],
            arrays: {
              unknown: { offset: 0, count: 3, dtype: "<f4", item_size: 4 },
            },
          },
          [new Float32Array(3)],
        ),
      ),
    /Invalid display array bounds/,
  );
  assert.throws(
    () =>
      parsePacked(
        buildPackedBuffer(
          {
            schema: "studio-mesh-display-v1",
            vertices: 3,
            faces: 1,
            center_xyz: [0, 0, 0],
            arrays: {
              positions: { offset: 0, count: 9, dtype: "<f4", item_size: 4 },
              indices: { offset: 36, count: 3, dtype: "<u4", item_size: 4 },
            },
          },
          [positions, new Uint32Array([0, 1, 99])],
        ),
      ),
    /Invalid display topology/,
  );
  assert.throws(
    () =>
      parsePacked(
        buildPackedBuffer(
          {
            schema: "studio-mesh-display-v1",
            vertices: 3,
            faces: 1,
            center_xyz: [0, 0, 0],
            arrays: {
              positions: { offset: 0, count: 9, dtype: "<f4", item_size: 4 },
              indices: { offset: 36, count: 3, dtype: "<u4", item_size: 4 },
              flat: { offset: 48, count: 4, dtype: "<f4", item_size: 4 },
            },
          },
          [positions, indices, new Float32Array(4)],
        ),
      ),
    /Invalid saved UV data/,
  );
  assert.throws(
    () =>
      parsePacked(
        buildPackedBuffer(
          {
            schema: "studio-mesh-display-v1",
            vertices: 3,
            faces: 1,
            center_xyz: [0, 0, 0],
            arrays: {
              positions: { offset: 0, count: 9, dtype: "<f4", item_size: 4 },
              indices: { offset: 36, count: 3, dtype: "<u4", item_size: 4 },
              texcoords: { offset: 48, count: 6, dtype: "<f4", item_size: 4 },
            },
          },
          [positions, indices, new Float32Array([0, 0, Number.NaN, 0, 0, 1])],
        ),
      ),
    /Invalid saved UV data/,
  );
  // Budget exceeded in admit().
  assert.throws(
    () =>
      parsePacked(
        buildPackedBuffer(
          {
            schema: "studio-mesh-display-v1",
            vertices: 20_000_000,
            faces: 1,
            center_xyz: [0, 0, 0],
            arrays: {},
          },
          [],
        ),
      ),
    /256 MiB input \/ 512 MiB display budget/,
  );
});

test("mesh.worker handles OBJ and packed loads, binding checks, HTTP errors, and parse errors", async () => {
  const posted: Array<{ message: unknown; options?: unknown }> = [];
  const fakeSelf: {
    onmessage:
      | ((event: MessageEvent<{ url: string; headers: Record<string, string>; model: MeshModel }>) => Promise<void>)
      | null;
    postMessage: (message: unknown, options?: unknown) => void;
  } = {
    onmessage: null,
    postMessage(message, options) {
      posted.push({ message, options });
    },
  };
  const prevSelf = (globalThis as Record<string, unknown>).self;
  Object.defineProperty(globalThis, "self", { value: fakeSelf, configurable: true, writable: true });

  const baseModel: MeshModel = {
    id: "m1",
    name: "mesh.obj",
    path: "mesh.obj",
    format: "obj",
    binding: "bind-abc",
    bytes: 40,
    modes: {
      "3d": { available: true, reason: null },
      flat: { available: false, reason: null },
      "3d-ct": { available: false, reason: null },
      "flat-ct": { available: false, reason: null },
    },
  };

  let respond: () => Response | Promise<Response> = () =>
    new Response("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", {
      status: 200,
      headers: { "X-Studio-Mesh-Binding": "bind-abc" },
    });
  const mock = stubFetch(() => respond());

  try {
    await import("../src/mesh/mesh.worker");
    assert.ok(typeof fakeSelf.onmessage === "function");

    // 1. OBJ success
    const beforeObj = posted.length;
    await fakeSelf.onmessage!({ data: { url: "/mesh.obj", headers: {}, model: baseModel } } as MessageEvent);
    const objMessages = posted.slice(beforeObj).map((entry) => entry.message as { type?: string; phase?: string });
    assert.ok(objMessages.some((m) => m.type === "progress" && m.phase === "downloading"));
    assert.ok(objMessages.some((m) => m.type === "progress" && m.phase === "parsing"));
    const first = posted.at(-1)!;
    assert.ok((first.message as { geometry: MeshGeometry }).geometry.indices.length === 3);
    assert.ok(Array.isArray((first.options as { transfer: ArrayBuffer[] }).transfer));

    // 2. Packed success
    const packedBuf = buildPackedBuffer(
      {
        schema: "studio-mesh-display-v1",
        vertices: 3,
        faces: 1,
        center_xyz: [0, 0, 0],
        arrays: {
          positions: { offset: 0, count: 9, dtype: "<f4", item_size: 4 },
          indices: { offset: 36, count: 3, dtype: "<u4", item_size: 4 },
          flat: { offset: 48, count: 6, dtype: "<f4", item_size: 4 },
        },
      },
      [new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), new Uint32Array([0, 1, 2]), new Float32Array(6)],
    );
    respond = () => new Response(packedBuf, { status: 200, headers: { "X-Studio-Mesh-Binding": "bind-abc" } });
    await fakeSelf.onmessage!({
      data: { url: "/mesh.bin", headers: {}, model: { ...baseModel, format: "packed" } },
    } as MessageEvent);
    assert.equal((posted.at(-1)!.message as { geometry: MeshGeometry }).geometry.flat?.length, 6);

    // 3. HTTP error
    respond = () => new Response("", { status: 503 });
    await fakeSelf.onmessage!({ data: { url: "/mesh.obj", headers: {}, model: baseModel } } as MessageEvent);
    assert.equal((posted.at(-1)!.message as { error: string }).error, "Mesh data unavailable (HTTP 503).");

    // 4. Binding mismatch
    respond = () => new Response("v 0 0 0", { status: 200, headers: { "X-Studio-Mesh-Binding": "stale" } });
    await fakeSelf.onmessage!({ data: { url: "/mesh.obj", headers: {}, model: baseModel } } as MessageEvent);
    assert.equal((posted.at(-1)!.message as { error: string }).error, "Mesh publication changed; refresh the catalog.");

    // 5. Non-Error rejection
    respond = () => Promise.reject("boom");
    await fakeSelf.onmessage!({ data: { url: "/mesh.obj", headers: {}, model: baseModel } } as MessageEvent);
    assert.equal((posted.at(-1)!.message as { error: string }).error, "Mesh load failed.");
  } finally {
    mock.restore();
    Object.defineProperty(globalThis, "self", { value: prevSelf, configurable: true, writable: true });
  }
});
