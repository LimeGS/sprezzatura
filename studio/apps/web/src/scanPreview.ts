/** Client-side preview reader for the public Vesuvius S3 Zarr v2 volumes.
 *
 * S3 serves these volumes with `Access-Control-Allow-Origin: *` and byte
 * ranges, so the browser can read a coarse pyramid level directly. Chunk
 * slices are 16 KiB each; a full preview volume is fetched lazily in the
 * background (see `loadZStack`). No Studio API is involved.
 */

import type { InputCoverage } from "./api/types";

export interface ScanLevel {
  path: string;
  shape: [number, number, number];
  chunks: [number, number, number];
  separator: string;
}

export interface ScanPreview {
  source: string;
  nativeShape: [number, number, number];
  level: ScanLevel;
  /** native / preview voxels, per axis */
  ratio: [number, number, number];
}

export interface Slice {
  width: number;
  height: number;
  data: Uint8Array;
}

export interface ZStack {
  /** preview-level Z indices actually fetched */
  zs: number[];
  slices: Slice[];
}

export interface PreviewPoints {
  positions: Float32Array;
  intensities: Uint8Array;
  count: number;
}

/** Classify before projection so coverage stays attached to the scroll during rotation. */
export function classifyCoverage(
  points: PreviewPoints,
  ratio: [number, number, number],
  inputs: InputCoverage["inputs"],
): Uint8Array {
  const masks = new Uint8Array(points.count);
  for (const input of inputs) {
    const bit = input.parameter === "fibres" ? 1 : input.parameter === "lasagna_input" ? 2 : 0;
    if (!bit || !input.regions?.length) continue;
    for (let index = 0; index < points.count; index += 1) {
      const x = points.positions[index * 3] * ratio[2];
      const y = points.positions[index * 3 + 1] * ratio[1];
      const z = points.positions[index * 3 + 2] * ratio[0];
      if (input.regions.some(([z0, z1, y0, y1, x0, x1]) => z >= z0 && z < z1 && y >= y0 && y < y1 && x >= x0 && x < x1))
        masks[index] |= bit;
    }
  }
  return masks;
}

const PREVIEW_MAX_SIDE = 512;
const MAX_Z_SLICES = 48;
const MAX_POINTS = 90_000;
const THRESHOLD = 8;

async function json<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} ${url}`);
  return (await response.json()) as T;
}

interface ZArray {
  shape: number[];
  chunks: number[];
  dtype: string;
  dimension_separator?: string;
}

const previewCache = new Map<string, Promise<ScanPreview>>();
const sliceCache = new Map<string, Promise<Slice>>();
const stackCache = new Map<string, Promise<ZStack>>();

function tuple3(value: number[], label: string): [number, number, number] {
  if (value.length !== 3 || value.some((item) => !Number.isInteger(item) || item <= 0)) {
    throw new Error(`unexpected ${label}`);
  }
  return [value[0], value[1], value[2]];
}

export function loadScanPreview(source: string): Promise<ScanPreview> {
  const cached = previewCache.get(source);
  if (cached) return cached;
  const promise = readScanPreview(source).catch((error) => {
    previewCache.delete(source);
    throw error;
  });
  previewCache.set(source, promise);
  return promise;
}

async function readScanPreview(source: string): Promise<ScanPreview> {
  const attrs = await json<{
    multiscales?: Array<{ datasets?: Array<{ path?: string }> }>;
  }>(`${source}/.zattrs`);
  const datasets = (attrs.multiscales?.[0]?.datasets ?? [])
    .map((item) => item.path)
    .filter((path): path is string => typeof path === "string");
  if (!datasets.length) throw new Error("this scan has no pyramid levels");

  const metas = await Promise.all(
    datasets.map(async (path) => {
      try {
        const meta = await json<ZArray>(`${source}/${path}/.zarray`);
        if (meta.dtype !== "|u1") throw new Error(`unsupported dtype ${meta.dtype}`);
        return { path, meta };
      } catch {
        return null;
      }
    }),
  );
  const levels = metas.filter((item): item is { path: string; meta: ZArray } => item !== null);
  if (!levels.length) throw new Error("this scan has no readable uint8 levels");

  const native = levels.find((item) => item.path === "0") ?? levels[0];
  const nativeShape = tuple3(native.meta.shape, "native shape");
  const preview =
    [...levels].reverse().find((item) => Math.max(...item.meta.shape) <= PREVIEW_MAX_SIDE) ?? levels[levels.length - 1];
  const shape = tuple3(preview.meta.shape, "preview shape");
  const chunks = tuple3(preview.meta.chunks, "preview chunks");
  return {
    source,
    nativeShape,
    level: {
      path: preview.path,
      shape,
      chunks,
      separator: preview.meta.dimension_separator === "/" ? "/" : ".",
    },
    ratio: [nativeShape[0] / shape[0], nativeShape[1] / shape[1], nativeShape[2] / shape[2]],
  };
}

function chunkUrl(preview: ScanPreview, cz: number, cy: number, cx: number): string {
  const key = [cz, cy, cx].join(preview.level.separator);
  return `${preview.source}/${preview.level.path}/${key}`;
}

async function rangeBytes(url: string, offset: number, length: number): Promise<Uint8Array | null> {
  const response = await fetch(url, {
    headers: { Range: `bytes=${offset}-${offset + length - 1}` },
  });
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(`chunk fetch failed: ${response.status}`);
  const buffer = new Uint8Array(await response.arrayBuffer());
  if (response.status === 206) return buffer;
  // Range ignored: the full chunk arrived, so cut the requested window.
  return buffer.slice(offset, offset + length);
}

export function loadSlice(preview: ScanPreview, z: number): Promise<Slice> {
  const key = `${preview.source}|${z}`;
  const cached = sliceCache.get(key);
  if (cached) return cached;
  const promise = readSliceUncached(preview, z).catch((error) => {
    sliceCache.delete(key);
    throw error;
  });
  sliceCache.set(key, promise);
  if (sliceCache.size > 12) {
    const oldest = sliceCache.keys().next().value;
    if (oldest && oldest !== key) sliceCache.delete(oldest);
  }
  return promise;
}

async function readSliceUncached(preview: ScanPreview, z: number): Promise<Slice> {
  const [depth, height, width] = preview.level.shape;
  const [chunkZ, chunkY, chunkX] = preview.level.chunks;
  if (!Number.isInteger(z) || z < 0 || z >= depth) throw new Error(`Z index ${z} outside 0–${depth - 1}`);
  const cz = Math.floor(z / chunkZ);
  const localZ = z % chunkZ;
  const data = new Uint8Array(width * height);
  const jobs: Array<Promise<void>> = [];
  for (let cy = 0; cy * chunkY < height; cy += 1) {
    for (let cx = 0; cx * chunkX < width; cx += 1) {
      const offset = localZ * chunkY * chunkX;
      jobs.push(
        rangeBytes(chunkUrl(preview, cz, cy, cx), offset, chunkY * chunkX).then((bytes) => {
          if (!bytes) return;
          if (bytes.byteLength !== chunkY * chunkX) {
            throw new Error("S3 returned an unexpected chunk size");
          }
          const rows = Math.min(chunkY, height - cy * chunkY);
          const cols = Math.min(chunkX, width - cx * chunkX);
          for (let row = 0; row < rows; row += 1) {
            data.set(bytes.subarray(row * chunkX, row * chunkX + cols), (cy * chunkY + row) * width + cx * chunkX);
          }
        }),
      );
    }
  }
  await Promise.all(jobs);
  return { width, height, data };
}

export function loadZStack(preview: ScanPreview, onProgress?: (done: number, total: number) => void): Promise<ZStack> {
  const key = preview.source;
  const cached = stackCache.get(key);
  if (cached) return cached;
  const promise = readZStack(preview, onProgress).catch((error) => {
    stackCache.delete(key);
    throw error;
  });
  stackCache.set(key, promise);
  // Keep only a few coarse stacks: each is a few MB.
  if (stackCache.size > 3) {
    const oldest = stackCache.keys().next().value;
    if (oldest && oldest !== key) stackCache.delete(oldest);
  }
  return promise;
}

async function readZStack(preview: ScanPreview, onProgress?: (done: number, total: number) => void): Promise<ZStack> {
  const depth = preview.level.shape[0];
  const stride = Math.max(1, Math.ceil(depth / MAX_Z_SLICES));
  const zs: number[] = [];
  for (let z = 0; z < depth; z += stride) zs.push(z);
  if (zs[zs.length - 1] !== depth - 1) zs.push(depth - 1);

  const slices = new Array<Slice>(zs.length);
  let next = 0;
  let done = 0;
  onProgress?.(0, zs.length);
  const worker = async () => {
    while (next < zs.length) {
      const index = next;
      next += 1;
      slices[index] = await loadSlice(preview, zs[index]);
      done += 1;
      onProgress?.(done, zs.length);
    }
  };
  await Promise.all(Array.from({ length: Math.min(8, zs.length) }, worker));
  return { zs, slices };
}

/** Downsample the coarse stack into a point cloud for the 3D context view. */
export function buildPoints(stack: ZStack): PreviewPoints {
  const { slices, zs } = stack;
  if (!slices.length) return { positions: new Float32Array(), intensities: new Uint8Array(), count: 0 };
  const width = slices[0].width;
  const height = slices[0].height;
  const candidates = width * height * slices.length;
  const step = Math.max(1, Math.round(Math.sqrt(candidates / MAX_POINTS)));
  const positions: number[] = [];
  const intensities: number[] = [];
  for (let index = 0; index < slices.length; index += 1) {
    const slice = slices[index];
    const z = zs[index];
    for (let y = 0; y < height; y += step) {
      for (let x = 0; x < width; x += step) {
        const value = slice.data[y * width + x];
        if (value < THRESHOLD) continue;
        positions.push(x, y, z);
        intensities.push(value);
      }
    }
  }
  return {
    positions: new Float32Array(positions),
    intensities: new Uint8Array(intensities),
    count: intensities.length,
  };
}
