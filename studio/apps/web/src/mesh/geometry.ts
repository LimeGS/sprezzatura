export type ViewMode = "3d" | "flat" | "3d-ct" | "flat-ct";
export interface MeshModel {
  id: string;
  name: string;
  path: string;
  format: "obj" | "packed";
  binding: string;
  bytes: number;
  modes: Record<ViewMode, { available: boolean; reason: string | null }>;
  texture?: { width: number; height: number };
  notice?: string;
}
export interface MeshGeometry {
  positions: Float32Array;
  indices: Uint32Array;
  normals: Float32Array;
  flat?: Float32Array;
  texcoords?: Float32Array;
  center: number[];
}
export interface ReadProgress {
  loaded: number;
  total: number | null;
}

export const ENCODED_LIMIT = 256 << 20;
const WORKING_LIMIT = 512 << 20;

export async function readBounded(
  response: Response,
  limit: number,
  onProgress?: (progress: ReadProgress) => void,
  throttleMs = 50,
): Promise<ArrayBuffer> {
  const contentLengthHeader = response.headers.get("Content-Length");
  const parsedLength =
    contentLengthHeader !== null && contentLengthHeader.trim() !== "" ? Number(contentLengthHeader) : Number.NaN;
  const total = Number.isFinite(parsedLength) && parsedLength >= 0 ? parsedLength : null;
  if (total !== null && total > limit) {
    await response.body?.cancel();
    throw new Error("Display response exceeds its encoded byte budget.");
  }
  const reader = response.body!.getReader(),
    blocks: Uint8Array[] = [];
  let bytes = 0;
  let lastReport = -Infinity;
  const report = (force = false) => {
    if (!onProgress) return;
    const now = performance.now();
    if (!force && now - lastReport < throttleMs) return;
    lastReport = now;
    onProgress({
      loaded: bytes,
      total: total !== null && bytes <= total ? total : force ? bytes : null,
    });
  };
  report(true);
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      bytes += value.byteLength;
      if (bytes > limit) {
        await reader.cancel();
        throw new Error("Display response exceeds its encoded byte budget.");
      }
      blocks.push(value);
      report(false);
    }
  } finally {
    reader.releaseLock();
  }
  report(true);
  const result = new Uint8Array(bytes);
  let offset = 0;
  for (const block of blocks) {
    result.set(block, offset);
    offset += block.length;
  }
  return result.buffer;
}

export function admitTexture(geometry: MeshGeometry, width: number, height: number) {
  const arrays = [geometry.positions, geometry.indices, geometry.normals, geometry.flat, geometry.texcoords].filter(
    (value): value is Float32Array | Uint32Array => Boolean(value),
  );
  const cpu = [...new Set(arrays.map((value) => value.buffer))].reduce((sum, buffer) => sum + buffer.byteLength, 0);
  const gpu = arrays.reduce((sum, value) => sum + value.byteLength, 0);
  if (cpu + gpu + (160 << 20) + width * height * 12 > WORKING_LIMIT)
    throw new Error(
      "CT texture and mesh exceed the combined 512 MiB display budget. Plain mesh and original download remain available.",
    );
}

function admit(encoded: number, vertices: number, corners: number, extra = 0) {
  if (vertices < 1 || corners < 3) {
    throw new Error("Mesh is empty: this level produced no faces to display.");
  }
  if (
    !Number.isSafeInteger(vertices) ||
    !Number.isSafeInteger(corners) ||
    corners % 3 ||
    vertices > 0xffffffff ||
    encoded > ENCODED_LIMIT ||
    encoded * 2 + vertices * 12 * 4 + corners * 4 * 3 + extra * 3 > WORKING_LIMIT
  ) {
    throw new Error("Mesh exceeds the 256 MiB input / 512 MiB display budget.");
  }
}

function* lines(buffer: ArrayBuffer): Generator<string> {
  const bytes = new Uint8Array(buffer),
    decoder = new TextDecoder("utf-8", { fatal: true });
  let carry = "";
  for (let offset = 0; offset < bytes.length; offset += 65536) {
    carry += decoder.decode(bytes.subarray(offset, offset + 65536), { stream: true });
    let begin = 0,
      end;
    while ((end = carry.indexOf("\n", begin)) >= 0) {
      if (end - begin > 16384) throw new Error("OBJ line exceeds the bounded parser limit.");
      yield carry.slice(begin, end).split("#", 1)[0].trim();
      begin = end + 1;
    }
    carry = carry.slice(begin);
    if (carry.length > 16384) throw new Error("OBJ line exceeds the bounded parser limit.");
  }
  carry += decoder.decode();
  if (carry.trim()) yield carry.split("#", 1)[0].trim();
}

export function normals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const result = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3,
      b = indices[i + 1] * 3,
      c = indices[i + 2] * 3;
    const ux = positions[b] - positions[a],
      uy = positions[b + 1] - positions[a + 1],
      uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a],
      vy = positions[c + 1] - positions[a + 1],
      vz = positions[c + 2] - positions[a + 2];
    const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    const scale = Math.hypot(...n) || 1;
    for (const vertex of [a, b, c]) for (let axis = 0; axis < 3; axis++) result[vertex + axis] += n[axis] / scale;
  }
  for (let i = 0; i < result.length; i += 3) {
    const length = Math.hypot(result[i], result[i + 1], result[i + 2]) || 1;
    for (let axis = 0; axis < 3; axis++) result[i + axis] /= length;
  }
  return result;
}

export function parseObj(buffer: ArrayBuffer): MeshGeometry {
  if (buffer.byteLength > ENCODED_LIMIT) throw new Error("Encoded mesh exceeds 256 MiB.");
  let vertices = 0,
    corners = 0,
    textureVertices = 0,
    usesUV = false;
  const low = [Infinity, Infinity, Infinity],
    high = [-Infinity, -Infinity, -Infinity];
  for (const line of lines(buffer)) {
    if (/^v\s/.test(line)) {
      const row = line.split(/\s+/);
      if (row.length !== 4) throw new Error("Expected three finite OBJ coordinates.");
      for (let axis = 0; axis < 3; axis++) {
        const value = Number(row[axis + 1]);
        if (!Number.isFinite(value)) throw new Error("Nonfinite mesh coordinate.");
        low[axis] = Math.min(low[axis], value);
        high[axis] = Math.max(high[axis], value);
      }
      vertices++;
    } else if (/^vt\s/.test(line)) {
      const row = line.split(/\s+/).slice(1).map(Number);
      if (row.length < 2 || row.length > 3 || !row.every(Number.isFinite))
        throw new Error("Invalid OBJ texture coordinate.");
      textureVertices++;
    } else if (/^f\s/.test(line)) {
      const count = line.split(/\s+/).length - 1;
      if (count < 3) throw new Error("Face has fewer than three vertices.");
      corners += (count - 2) * 3;
      usesUV ||= /\d\/-?\d/.test(line);
    }
  }
  admit(buffer.byteLength, vertices, corners, textureVertices * 8 + (usesUV ? corners * 96 : 0));
  const center = low.map((v, i) => (v + high[i]) / 2);
  const positions = new Float32Array(vertices * 3),
    indices = new Uint32Array(corners);
  const sourceUV = new Float32Array(textureVertices * 2);
  const expanded = usesUV ? new Float32Array(corners * 3) : positions;
  const texcoords = usesUV ? new Float32Array(corners * 2) : undefined;
  const seams = new Map<string, number>();
  let seen = 0,
    seenUV = 0,
    cursor = 0;
  const resolve = (raw: string, count: number, available: number) => {
    if (!/^-?\d+$/.test(raw)) throw new Error("Invalid OBJ face index.");
    const value = Number(raw),
      index = value > 0 ? value - 1 : available + value;
    if (!Number.isSafeInteger(value) || value === 0 || index < 0 || index >= count || index >= available)
      throw new Error("OBJ face index out of bounds or references a later record.");
    return index;
  };
  for (const line of lines(buffer)) {
    if (/^v\s/.test(line)) {
      const row = line.split(/\s+/);
      for (let axis = 0; axis < 3; axis++) {
        const value = Number(row[axis + 1]) - center[axis];
        positions[seen * 3 + axis] = value;
        if (!Number.isFinite(positions[seen * 3 + axis])) throw new Error("Display coordinate exceeds float32.");
      }
      seen++;
    } else if (/^vt\s/.test(line)) {
      const row = line.split(/\s+/);
      for (let axis = 0; axis < 2; axis++) {
        sourceUV[seenUV * 2 + axis] = Number(row[axis + 1]);
        if (!Number.isFinite(sourceUV[seenUV * 2 + axis])) throw new Error("Display UV exceeds float32.");
      }
      seenUV++;
    } else if (/^f\s/.test(line)) {
      const ids = line
        .split(/\s+/)
        .slice(1)
        .map((corner) => {
          const fields = corner.split("/");
          const index = resolve(fields[0], vertices, seen);
          if (!usesUV) return index;
          const uv = resolve(fields[1] ?? "", textureVertices, seenUV),
            key = `${index}/${uv}`;
          let output = seams.get(key);
          if (output === undefined) {
            output = seams.size;
            seams.set(key, output);
            expanded.set(positions.subarray(index * 3, index * 3 + 3), output * 3);
            texcoords!.set(sourceUV.subarray(uv * 2, uv * 2 + 2), output * 2);
          }
          return output;
        });
      for (let i = 1; i + 1 < ids.length; i++) {
        indices[cursor++] = ids[0];
        indices[cursor++] = ids[i];
        indices[cursor++] = ids[i + 1];
      }
    }
  }
  const displayed = usesUV ? expanded.slice(0, seams.size * 3) : positions;
  return {
    positions: displayed,
    indices,
    normals: normals(displayed, indices),
    center,
    texcoords: texcoords?.slice(0, seams.size * 2),
  };
}

export function parsePacked(buffer: ArrayBuffer): MeshGeometry {
  if (buffer.byteLength < 4 || buffer.byteLength > ENCODED_LIMIT) throw new Error("Invalid display packet size.");
  const length = new DataView(buffer).getUint32(0, true),
    begin = length + 4;
  if (length > 65536 || length % 4 || begin > buffer.byteLength) throw new Error("Invalid display header.");
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  if (header.schema !== "studio-mesh-display-v1") throw new Error("Unsupported display packet.");
  const entries = Object.entries(header.arrays) as Array<
    [string, { offset: number; count: number; dtype: string; item_size: number }]
  >;
  let previousEnd = 0;
  const decoded: Record<string, Float32Array | Uint32Array> = {};
  const extra = ["flat", "texcoords"].reduce((sum, key) => sum + (header.arrays[key]?.count ?? 0) * 4, 0);
  admit(buffer.byteLength, header.vertices, header.faces * 3, extra);
  for (const [key, spec] of entries) {
    if (
      !["positions", "indices", "flat", "texcoords"].includes(key) ||
      spec.item_size !== 4 ||
      spec.dtype !== (key === "indices" ? "<u4" : "<f4") ||
      !Number.isSafeInteger(spec.offset) ||
      !Number.isSafeInteger(spec.count) ||
      spec.count < 0 ||
      spec.offset % 4 ||
      spec.offset < previousEnd ||
      begin + spec.offset + spec.count * 4 > buffer.byteLength
    )
      throw new Error("Invalid display array bounds.");
    decoded[key] =
      key === "indices"
        ? new Uint32Array(buffer, begin + spec.offset, spec.count)
        : new Float32Array(buffer, begin + spec.offset, spec.count);
    previousEnd = spec.offset + spec.count * 4;
  }
  const positions = decoded.positions as Float32Array,
    indices = decoded.indices as Uint32Array;
  if (
    !positions ||
    !indices ||
    positions.length !== header.vertices * 3 ||
    indices.length !== header.faces * 3 ||
    !positions.every(Number.isFinite) ||
    !indices.every((index) => index < header.vertices)
  )
    throw new Error("Invalid display topology.");
  for (const name of ["flat", "texcoords"])
    if (decoded[name] && (decoded[name].length !== header.vertices * 2 || !decoded[name].every(Number.isFinite)))
      throw new Error("Invalid saved UV data.");
  return {
    positions,
    indices,
    normals: normals(positions, indices),
    center: header.center_xyz,
    flat: decoded.flat as Float32Array | undefined,
    texcoords: decoded.texcoords as Float32Array | undefined,
  };
}
