import { ENCODED_LIMIT, parseObj, parsePacked, readBounded, type MeshModel } from "./geometry";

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
    const input = await readBounded(response, ENCODED_LIMIT);
    const geometry = model.format === "obj" ? parseObj(input) : parsePacked(input);
    const transfer = [
      ...new Set(
        [geometry.positions, geometry.indices, geometry.normals, geometry.flat, geometry.texcoords]
          .filter((value): value is Float32Array | Uint32Array => Boolean(value))
          .map((value) => value.buffer),
      ),
    ];
    self.postMessage({ geometry }, { transfer });
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : "Mesh load failed." });
  }
};
