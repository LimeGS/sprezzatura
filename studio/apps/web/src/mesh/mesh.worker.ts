import { ENCODED_LIMIT, parseObj, parsePacked, readBounded, type MeshGeometry, type MeshModel } from "./geometry";

export type MeshWorkerPhase = "downloading" | "parsing";

export interface MeshLoadProgress {
  phase: MeshWorkerPhase;
  loaded: number;
  total: number | null;
}

export type MeshWorkerMessage =
  | { type: "progress"; phase: MeshWorkerPhase; loaded: number; total: number | null }
  | { type: "done"; geometry: MeshGeometry }
  | { type: "error"; error: string };

self.onmessage = async (event: MessageEvent<{ url: string; headers: Record<string, string>; model: MeshModel }>) => {
  try {
    const { url, headers, model } = event.data;
    const response = await fetch(url, {
      headers,
      credentials: "same-origin",
      mode: "same-origin",
      redirect: "error",
      cache: "no-store",
    });
    if (!response.ok) throw new Error(`Mesh data unavailable (HTTP ${response.status}).`);
    if (response.headers.get("X-Studio-Mesh-Binding") !== model.binding)
      throw new Error("Mesh publication changed; refresh the catalog.");
    const fallbackTotal = model.bytes > 0 ? model.bytes : null;
    const input = await readBounded(response, ENCODED_LIMIT, ({ loaded, total }) => {
      const resolvedTotal = total ?? fallbackTotal;
      self.postMessage({
        type: "progress",
        phase: "downloading",
        loaded,
        total: resolvedTotal !== null && loaded <= resolvedTotal ? resolvedTotal : null,
      } satisfies MeshWorkerMessage);
    });
    self.postMessage({
      type: "progress",
      phase: "parsing",
      loaded: input.byteLength,
      total: input.byteLength,
    } satisfies MeshWorkerMessage);
    const geometry = model.format === "obj" ? parseObj(input) : parsePacked(input);
    const transfer = [
      ...new Set(
        [geometry.positions, geometry.indices, geometry.normals, geometry.flat, geometry.texcoords]
          .filter((value): value is Float32Array | Uint32Array => Boolean(value))
          .map((value) => value.buffer),
      ),
    ];
    self.postMessage({ type: "done", geometry } satisfies MeshWorkerMessage, { transfer });
  } catch (error) {
    self.postMessage({
      type: "error",
      error: error instanceof Error ? error.message : "Mesh load failed.",
    } satisfies MeshWorkerMessage);
  }
};
