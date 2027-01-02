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

function checkBudget(encoded: number, vertices: number, corners: number, extra = 0) {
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

function admit(encoded: number, vertices: number, corners: number, extra = 0) {
  if (vertices < 1 || corners < 3) {
    throw new Error("Mesh is empty: this level produced no faces to display.");
  }
  checkBudget(encoded, vertices, corners, extra);
}

const OBJ_LINE_LIMIT = 16384;
const UV_KEY_STRIDE = 67108864; // 2^26; max textureVertices under WORKING_LIMIT is < 2^25.

function isSpace(code: number): boolean {
  return (
    code === 32 ||
    code === 9 ||
    code === 13 ||
    code === 11 ||
    code === 12 ||
    (code >= 0x80 && /\s/.test(String.fromCharCode(code)))
  );
}

function parseSignedInt(text: string, start: number, end: number): number {
  if (start >= end) return Number.NaN;
  let i = start;
  let neg = false;
  if (text.charCodeAt(i) === 45) {
    neg = true;
    i++;
    if (i >= end) return Number.NaN;
  }
  let value = 0;
  for (; i < end; i++) {
    const digit = text.charCodeAt(i) - 48;
    if (digit < 0 || digit > 9) return Number.NaN;
    value = value * 10 + digit;
  }
  return neg ? -value : value;
}

function hasSignedIntPrefix(text: string, start: number, end: number): boolean {
  if (start >= end) return false;
  let c = text.charCodeAt(start);
  if (c === 45) {
    if (start + 1 >= end) return false;
    c = text.charCodeAt(start + 1);
  }
  return c >= 48 && c <= 57;
}

function growFloat64(buf: Float64Array, needed: number) {
  const next = new Float64Array(Math.max(needed, buf.length * 2));
  next.set(buf);
  return next;
}

function growFloat32(buf: Float32Array, needed: number) {
  const next = new Float32Array(Math.max(needed, buf.length * 2));
  next.set(buf);
  return next;
}

function growUint32(buf: Uint32Array, needed: number) {
  const next = new Uint32Array(Math.max(needed, buf.length * 2));
  next.set(buf);
  return next;
}

function resolveObjIndex(text: string, start: number, end: number, available: number): number {
  const value = parseSignedInt(text, start, end);
  if (Number.isNaN(value)) throw new Error("Invalid OBJ face index.");
  const index = value > 0 ? value - 1 : available + value;
  if (!Number.isSafeInteger(value) || value === 0 || index < 0 || index >= available) {
    throw new Error("OBJ face index out of bounds or references a later record.");
  }
  return index;
}

export function normals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const result = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3;
    const b = indices[i + 1] * 3;
    const c = indices[i + 2] * 3;
    const ax = positions[a];
    const ay = positions[a + 1];
    const az = positions[a + 2];
    const ux = positions[b] - ax;
    const uy = positions[b + 1] - ay;
    const uz = positions[b + 2] - az;
    const vx = positions[c] - ax;
    const vy = positions[c + 1] - ay;
    const vz = positions[c + 2] - az;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    const lenSq = nx * nx + ny * ny + nz * nz;
    let inv: number;
    if (lenSq > 0 && lenSq < Infinity) {
      inv = 1 / Math.sqrt(lenSq);
    } else if (nx !== 0 || ny !== 0 || nz !== 0) {
      inv = 1 / Math.hypot(nx, ny, nz);
    } else {
      continue;
    }
    const sx = nx * inv;
    const sy = ny * inv;
    const sz = nz * inv;
    result[a] += sx;
    result[a + 1] += sy;
    result[a + 2] += sz;
    result[b] += sx;
    result[b + 1] += sy;
    result[b + 2] += sz;
    result[c] += sx;
    result[c + 1] += sy;
    result[c + 2] += sz;
  }
  for (let i = 0; i < result.length; i += 3) {
    const rx = result[i];
    const ry = result[i + 1];
    const rz = result[i + 2];
    const lenSq = rx * rx + ry * ry + rz * rz;
    let inv: number;
    if (lenSq > 0 && lenSq < Infinity) {
      inv = 1 / Math.sqrt(lenSq);
    } else if (rx !== 0 || ry !== 0 || rz !== 0) {
      inv = 1 / Math.hypot(rx, ry, rz);
    } else {
      continue;
    }
    result[i] = rx * inv;
    result[i + 1] = ry * inv;
    result[i + 2] = rz * inv;
  }
  return result;
}

export function parseObj(buffer: ArrayBuffer): MeshGeometry {
  const encodedBytes = buffer.byteLength;
  if (encodedBytes > ENCODED_LIMIT) throw new Error("Encoded mesh exceeds 256 MiB.");

  let vertices = 0;
  let corners = 0;
  let textureVertices = 0;
  let usesUV = false;
  let sawFaceWithoutUV = false;
  let uvOverflow = false;

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  let rawPositions = new Float64Array(1024 * 3);
  let rawUVs = new Float32Array(256 * 2);
  let rawIndices = new Uint32Array(1024 * 3);
  let seamVerts = new Uint32Array(0);
  let seamUvs = new Uint32Array(0);
  let seamCount = 0;
  const seams = new Map<number, number>();
  const faceIds: number[] = [];

  const bytes = new Uint8Array(buffer);
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let carry = "";

  for (let offset = 0; ; offset += 65536) {
    const isFinal = offset >= bytes.length;
    if (isFinal) {
      carry += decoder.decode();
      if (carry.length > OBJ_LINE_LIMIT) throw new Error("OBJ line exceeds the bounded parser limit.");
      if (carry.length === 0) break;
    } else {
      carry += decoder.decode(bytes.subarray(offset, offset + 65536), { stream: true });
    }

    let begin = 0;
    let nextHash = carry.indexOf("#", 0);

    while (true) {
      let end: number;
      if (isFinal) {
        end = carry.indexOf("\n", begin);
        if (end < 0) {
          end = carry.length;
          if (begin >= end) break;
        }
      } else {
        end = carry.indexOf("\n", begin);
        if (end < 0) break;
      }

      if (end - begin > OBJ_LINE_LIMIT) throw new Error("OBJ line exceeds the bounded parser limit.");

      while (nextHash >= 0 && nextHash < begin) {
        nextHash = carry.indexOf("#", begin);
      }
      let lineEnd = nextHash >= begin && nextHash < end ? nextHash : end;
      let pos = begin;
      begin = end + 1;

      while (pos < lineEnd && isSpace(carry.charCodeAt(pos))) pos++;
      while (lineEnd > pos && isSpace(carry.charCodeAt(lineEnd - 1))) lineEnd--;
      if (pos >= lineEnd) continue;

      const first = carry.charCodeAt(pos);
      if (first === 118) {
        // 'v' or 'vt'
        if (pos + 1 >= lineEnd) continue;
        const second = carry.charCodeAt(pos + 1);
        if (isSpace(second)) {
          pos += 2;
          while (pos < lineEnd && isSpace(carry.charCodeAt(pos))) pos++;
          if (pos >= lineEnd) throw new Error("Expected three finite OBJ coordinates.");
          const xStart = pos;
          while (pos < lineEnd && !isSpace(carry.charCodeAt(pos))) pos++;
          const xEnd = pos;

          while (pos < lineEnd && isSpace(carry.charCodeAt(pos))) pos++;
          if (pos >= lineEnd) throw new Error("Expected three finite OBJ coordinates.");
          const yStart = pos;
          while (pos < lineEnd && !isSpace(carry.charCodeAt(pos))) pos++;
          const yEnd = pos;

          while (pos < lineEnd && isSpace(carry.charCodeAt(pos))) pos++;
          if (pos >= lineEnd) throw new Error("Expected three finite OBJ coordinates.");
          const zStart = pos;
          while (pos < lineEnd && !isSpace(carry.charCodeAt(pos))) pos++;
          const zEnd = pos;

          if (pos < lineEnd) throw new Error("Expected three finite OBJ coordinates.");

          const x = Number(carry.slice(xStart, xEnd));
          const y = Number(carry.slice(yStart, yEnd));
          const z = Number(carry.slice(zStart, zEnd));
          if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
            throw new Error("Nonfinite mesh coordinate.");
          }
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          if (z < minZ) minZ = z;
          if (z > maxZ) maxZ = z;

          const base = vertices * 3;
          vertices++;
          if (base + 3 > rawPositions.length) {
            checkBudget(encodedBytes, vertices, corners, textureVertices * 8 + (usesUV ? corners * 96 : 0));
            rawPositions = growFloat64(rawPositions, base + 3);
          } else if ((vertices & 4095) === 0) {
            checkBudget(encodedBytes, vertices, corners, textureVertices * 8 + (usesUV ? corners * 96 : 0));
          }
          rawPositions[base] = x;
          rawPositions[base + 1] = y;
          rawPositions[base + 2] = z;
        } else if (second === 116 && pos + 2 < lineEnd && isSpace(carry.charCodeAt(pos + 2))) {
          // 'vt'
          pos += 3;
          while (pos < lineEnd && isSpace(carry.charCodeAt(pos))) pos++;
          if (pos >= lineEnd) throw new Error("Invalid OBJ texture coordinate.");
          const uStart = pos;
          while (pos < lineEnd && !isSpace(carry.charCodeAt(pos))) pos++;
          const uEnd = pos;

          while (pos < lineEnd && isSpace(carry.charCodeAt(pos))) pos++;
          if (pos >= lineEnd) throw new Error("Invalid OBJ texture coordinate.");
          const vStart = pos;
          while (pos < lineEnd && !isSpace(carry.charCodeAt(pos))) pos++;
          const vEnd = pos;

          const u = Number(carry.slice(uStart, uEnd));
          const v = Number(carry.slice(vStart, vEnd));
          if (!Number.isFinite(u) || !Number.isFinite(v)) {
            throw new Error("Invalid OBJ texture coordinate.");
          }

          if (pos < lineEnd) {
            while (pos < lineEnd && isSpace(carry.charCodeAt(pos))) pos++;
            const wStart = pos;
            while (pos < lineEnd && !isSpace(carry.charCodeAt(pos))) pos++;
            const wEnd = pos;
            if (pos < lineEnd) throw new Error("Invalid OBJ texture coordinate.");
            const w = Number(carry.slice(wStart, wEnd));
            if (!Number.isFinite(w)) throw new Error("Invalid OBJ texture coordinate.");
          }

          const base = textureVertices * 2;
          textureVertices++;
          if (base + 2 > rawUVs.length) {
            checkBudget(encodedBytes, vertices, corners, textureVertices * 8 + (usesUV ? corners * 96 : 0));
            rawUVs = growFloat32(rawUVs, base + 2);
          } else if ((textureVertices & 4095) === 0) {
            checkBudget(encodedBytes, vertices, corners, textureVertices * 8 + (usesUV ? corners * 96 : 0));
          }
          rawUVs[base] = u;
          rawUVs[base + 1] = v;
          if (!Number.isFinite(rawUVs[base]) || !Number.isFinite(rawUVs[base + 1])) {
            uvOverflow = true;
          }
        }
      } else if (first === 102 && pos + 1 < lineEnd && isSpace(carry.charCodeAt(pos + 1))) {
        // 'f'
        pos += 2;
        faceIds.length = 0;
        while (pos < lineEnd) {
          while (pos < lineEnd && isSpace(carry.charCodeAt(pos))) pos++;
          if (pos >= lineEnd) break;
          const tokStart = pos;
          let slash1 = -1;
          let slash2 = -1;
          while (pos < lineEnd && !isSpace(carry.charCodeAt(pos))) {
            if (carry.charCodeAt(pos) === 47) {
              if (slash1 < 0) slash1 = pos;
              else if (slash2 < 0) slash2 = pos;
            }
            pos++;
          }
          const tokEnd = pos;
          const vEnd = slash1 >= 0 ? slash1 : tokEnd;
          const vIdx = resolveObjIndex(carry, tokStart, vEnd, vertices);

          let uvStart = tokEnd;
          let uvEnd = tokEnd;
          if (slash1 >= 0) {
            uvStart = slash1 + 1;
            uvEnd = slash2 >= 0 ? slash2 : tokEnd;
          }

          if (!usesUV) {
            if (uvStart < uvEnd && hasSignedIntPrefix(carry, uvStart, uvEnd)) {
              if (sawFaceWithoutUV) throw new Error("Invalid OBJ face index.");
              usesUV = true;
            } else {
              sawFaceWithoutUV = true;
              faceIds.push(vIdx);
              continue;
            }
          }

          const uvIdx = resolveObjIndex(carry, uvStart, uvEnd, textureVertices);
          const key = vIdx * UV_KEY_STRIDE + uvIdx;
          let output = seams.get(key);
          if (output === undefined) {
            output = seamCount++;
            seams.set(key, output);
            if (seamCount > seamVerts.length) {
              const nextCap = seamVerts.length === 0 ? 1024 : seamVerts.length * 2;
              const nextVerts = new Uint32Array(Math.max(seamCount, nextCap));
              nextVerts.set(seamVerts);
              seamVerts = nextVerts;
              const nextUvs = new Uint32Array(nextVerts.length);
              nextUvs.set(seamUvs);
              seamUvs = nextUvs;
            }
            seamVerts[output] = vIdx;
            seamUvs[output] = uvIdx;
          }
          faceIds.push(output);
        }

        const count = faceIds.length;
        if (count < 3) throw new Error("Face has fewer than three vertices.");
        const addedCorners = (count - 2) * 3;
        const needed = corners + addedCorners;
        if (needed > rawIndices.length) {
          checkBudget(encodedBytes, vertices, needed, textureVertices * 8 + (usesUV ? needed * 96 : 0));
          rawIndices = growUint32(rawIndices, needed);
        } else if ((needed & 12287) < addedCorners) {
          checkBudget(encodedBytes, vertices, needed, textureVertices * 8 + (usesUV ? needed * 96 : 0));
        }
        const id0 = faceIds[0];
        for (let i = 1; i + 1 < count; i++) {
          rawIndices[corners++] = id0;
          rawIndices[corners++] = faceIds[i];
          rawIndices[corners++] = faceIds[i + 1];
        }
      }
    }

    if (isFinal) break;
    carry = carry.slice(begin);
    if (carry.length > OBJ_LINE_LIMIT) throw new Error("OBJ line exceeds the bounded parser limit.");
  }

  admit(encodedBytes, vertices, corners, textureVertices * 8 + (usesUV ? corners * 96 : 0));
  if (uvOverflow) throw new Error("Display UV exceeds float32.");

  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const cz = (minZ + maxZ) / 2;
  const center = [cx, cy, cz];
  if (
    !Number.isFinite(Math.fround(minX - cx)) ||
    !Number.isFinite(Math.fround(maxX - cx)) ||
    !Number.isFinite(Math.fround(minY - cy)) ||
    !Number.isFinite(Math.fround(maxY - cy)) ||
    !Number.isFinite(Math.fround(minZ - cz)) ||
    !Number.isFinite(Math.fround(maxZ - cz))
  ) {
    throw new Error("Display coordinate exceeds float32.");
  }

  const indices = rawIndices.length === corners ? rawIndices : rawIndices.slice(0, corners);
  let positions: Float32Array;
  let texcoords: Float32Array | undefined;

  if (usesUV) {
    positions = new Float32Array(seamCount * 3);
    texcoords = new Float32Array(seamCount * 2);
    for (let i = 0; i < seamCount; i++) {
      const vBase = seamVerts[i] * 3;
      const pBase = i * 3;
      const px = rawPositions[vBase] - cx;
      const py = rawPositions[vBase + 1] - cy;
      const pz = rawPositions[vBase + 2] - cz;
      positions[pBase] = px;
      positions[pBase + 1] = py;
      positions[pBase + 2] = pz;
      if (
        !Number.isFinite(positions[pBase]) ||
        !Number.isFinite(positions[pBase + 1]) ||
        !Number.isFinite(positions[pBase + 2])
      ) {
        throw new Error("Display coordinate exceeds float32.");
      }
      const uvBase = seamUvs[i] * 2;
      const tBase = i * 2;
      texcoords[tBase] = rawUVs[uvBase];
      texcoords[tBase + 1] = rawUVs[uvBase + 1];
    }
  } else {
    positions = new Float32Array(vertices * 3);
    for (let i = 0; i < vertices * 3; i += 3) {
      positions[i] = rawPositions[i] - cx;
      positions[i + 1] = rawPositions[i + 1] - cy;
      positions[i + 2] = rawPositions[i + 2] - cz;
      if (!Number.isFinite(positions[i]) || !Number.isFinite(positions[i + 1]) || !Number.isFinite(positions[i + 2])) {
        throw new Error("Display coordinate exceeds float32.");
      }
    }
  }

  return {
    positions,
    indices,
    normals: normals(positions, indices),
    center,
    texcoords,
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
