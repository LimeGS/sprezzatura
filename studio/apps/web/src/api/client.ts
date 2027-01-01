import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";
import { endpoints, type OperationName } from "./schema";

export function isAbortError(error: unknown): boolean {
  return (error instanceof DOMException || error instanceof Error) && error.name === "AbortError";
}

function throwIfAborted(signal?: AbortSignal): void {
  if (!signal?.aborted) return;
  if (signal.reason instanceof Error || signal.reason instanceof DOMException) {
    throw signal.reason;
  }
  throw new DOMException("The operation was aborted.", "AbortError");
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly details?: unknown,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

const USER_KEY = "studio.user";

// On HTTPS the gateway authenticates the same-origin session and passes
// an access token to Studio. The browser never stores the bearer token.
export function studioUser(): string {
  if (location.protocol === "https:") return "";
  return localStorage.getItem(USER_KEY) || import.meta.env.VITE_STUDIO_USER || "dev";
}

export function sessionHeaders(): Record<string, string> {
  const user = studioUser();
  return user ? { "X-Studio-User": user } : {};
}

export function studioFetch(url: string, options: RequestInit = {}): Promise<Response> {
  const headers = new Headers(options.headers);
  headers.delete("Authorization");
  headers.delete("X-Studio-User");
  for (const [key, value] of Object.entries(sessionHeaders())) headers.set(key, value);
  return fetch(url, { ...options, headers, credentials: "same-origin", mode: "same-origin", redirect: "error" });
}

export interface RequestOptions {
  path?: Record<string, string | number>;
  query?: Record<string, unknown>;
  body?: unknown;
  signal?: AbortSignal;
  headers?: Record<string, string>;
}

export function apiUrl(name: OperationName, options: RequestOptions = {}): string {
  const endpoint = endpoints[name];
  let path: string = endpoint.path;
  for (const key of endpoint.pathParams) {
    const value = options.path?.[key];
    if (value === undefined) throw new Error(`missing path parameter ${key}`);
    path = path.replace(`{${key}}`, encodeURIComponent(String(value)));
  }
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(options.query ?? {})) {
    if (value !== undefined && value !== null) query.set(key, String(value));
  }
  const suffix = query.size ? `?${query.toString()}` : "";
  return `${path}${suffix}`;
}

async function failure(response: Response): Promise<ApiError> {
  let detail: { code?: string; message?: string; reason_details?: unknown } | undefined;
  try {
    const payload = (await response.json()) as { error?: typeof detail };
    detail = payload.error;
  } catch {
    detail = undefined;
  }
  return new ApiError(
    response.status,
    detail?.code ?? `HTTP_${response.status}`,
    detail?.message ?? response.statusText ?? "request failed",
    detail?.reason_details,
  );
}

export async function api<T>(name: OperationName, options: RequestOptions = {}): Promise<T> {
  return apiJson(name, options, JSON.stringify(options.body));
}

export async function apiJson<T>(
  name: OperationName,
  options: Omit<RequestOptions, "body">,
  body?: string,
): Promise<T> {
  const endpoint = endpoints[name];
  const headers = new Headers(options.headers);
  if (body !== undefined) headers.set("Content-Type", "application/json");
  const response = await studioFetch(apiUrl(name, options), {
    method: endpoint.method.toUpperCase(),
    headers,
    body,
    signal: options.signal,
  });
  if (!response.ok) throw await failure(response);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export async function apiBlob(name: OperationName, options: RequestOptions = {}): Promise<Blob> {
  const endpoint = endpoints[name];
  const response = await studioFetch(apiUrl(name, options), {
    method: endpoint.method.toUpperCase(),
    headers: { Accept: "image/png, application/octet-stream" },
    signal: options.signal,
  });
  if (!response.ok) throw await failure(response);
  return response.blob();
}

export async function uploadChunk(
  projectId: string,
  uploadId: string,
  offset: number,
  chunk: Blob,
  signal?: AbortSignal,
): Promise<{ id: string; offset: number; state: string }> {
  const response = await studioFetch(
    apiUrl("append_chunk_v1_projects__project_id__uploads__upload_id__chunks_put", {
      path: { project_id: projectId, upload_id: uploadId },
    }),
    {
      method: "PUT",
      headers: {
        "X-Upload-Offset": String(offset),
        "Content-Type": "application/octet-stream",
      },
      body: chunk,
      signal,
    },
  );
  if (!response.ok) throw await failure(response);
  return (await response.json()) as { id: string; offset: number; state: string };
}

export type DownloadStage =
  | { phase: "downloading"; loaded: number; total: number | null }
  | { phase: "verifying"; loaded: number; total: number };

export interface DigestOptions {
  signal?: AbortSignal;
  onProgress?: (hashedBytes: number, totalBytes: number) => void;
}

export async function digest(
  file: Blob,
  options: DigestOptions | ((progress: { loaded: number; total: number }) => void) = {},
): Promise<string> {
  const signal = typeof options === "function" ? undefined : options.signal;
  const onProgress = typeof options === "function" ? undefined : options.onProgress;
  const onProgressObj = typeof options === "function" ? options : undefined;
  throwIfAborted(signal);
  const hash = sha256.create();
  const chunk = 8 * 1024 * 1024;
  if (file.size === 0) {
    onProgress?.(0, 0);
    return bytesToHex(hash.digest());
  }
  for (let offset = 0; offset < file.size; offset += chunk) {
    throwIfAborted(signal);
    const end = Math.min(offset + chunk, file.size);
    const buffer = await file.slice(offset, end).arrayBuffer();
    throwIfAborted(signal);
    hash.update(new Uint8Array(buffer));
    onProgress?.(end, file.size);
    onProgressObj?.({ loaded: end, total: file.size });
  }
  return bytesToHex(hash.digest());
}

export async function downloadBoundFile(
  url: string,
  filename: string,
  binding: string,
  native: boolean,
  size?: number,
  onProgress?: (stage: DownloadStage) => void,
) {
  onProgress?.({ phase: "downloading", loaded: 0, total: size ?? null });
  const response = await studioFetch(url);
  if (
    response.status !== 200 ||
    response.headers.get("X-Studio-Mesh-Binding") !== binding ||
    (native && response.headers.get("etag") !== `"${binding}"`)
  )
    throw new Error("Download is incomplete or the file changed. Refresh before downloading.");
  const headerLen = response.headers.get("Content-Length");
  const parsedLen = headerLen !== null && headerLen.trim() !== "" ? Number(headerLen) : Number.NaN;
  const total = size ?? (Number.isFinite(parsedLen) && parsedLen >= 0 ? parsedLen : null);
  let blob: Blob;
  if (onProgress && response.body) {
    const reader = response.body.getReader();
    const chunks: BlobPart[] = [];
    let loaded = 0;
    let lastReport = -Infinity;
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.byteLength;
        const now = performance.now();
        if (now - lastReport >= 50) {
          lastReport = now;
          onProgress({ phase: "downloading", loaded, total: total !== null && loaded <= total ? total : null });
        }
      }
    } finally {
      reader.releaseLock();
    }
    onProgress({ phase: "downloading", loaded, total: total !== null && loaded <= total ? total : loaded });
    blob = new Blob(chunks, { type: response.headers.get("Content-Type") || undefined });
  } else {
    blob = await response.blob();
    onProgress?.({ phase: "downloading", loaded: blob.size, total: total ?? blob.size });
  }
  if (size !== undefined && blob.size !== size) throw new Error("Downloaded bytes do not match the selected file.");
  if (native) {
    onProgress?.({ phase: "verifying", loaded: 0, total: blob.size });
    const actual = await digest(blob, ({ loaded, total: verifyTotal }) => {
      onProgress?.({ phase: "verifying", loaded, total: verifyTotal });
    });
    if (actual !== binding) throw new Error("Downloaded bytes do not match the selected file.");
  }
  downloadBlob(blob, filename);
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export interface StreamEvent {
  id: number;
  type: string;
  payload: Record<string, unknown>;
  created_at: string;
}

export interface StreamHandlers {
  onEvent?: (event: StreamEvent) => void;
  onEvents?: (events: StreamEvent[]) => void;
  onTerminal: (state: string) => void;
  onError: (error: Error) => void;
}

export interface OpenRunEventsOptions {
  after?: number;
}

/**
 * Use the same session policy for SSE as for other API requests.
 * Returns an abort function; the caller decides whether to reconnect.
 */
export function openRunEvents(
  projectId: string,
  runId: string,
  handlers: StreamHandlers,
  options?: OpenRunEventsOptions,
): () => void {
  const controller = new AbortController();
  let cursor =
    typeof options?.after === "number" && Number.isFinite(options.after) && options.after > 0
      ? Math.floor(options.after)
      : 0;

  const flushBatch = (batch: StreamEvent[]) => {
    if (!batch.length) return;
    handlers.onEvents?.(batch);
    if (handlers.onEvent) {
      for (const event of batch) handlers.onEvent(event);
    }
  };

  const run = async () => {
    try {
      const response = await studioFetch(
        apiUrl("run_events_v1_projects__project_id__runs__run_id__events_get", {
          path: { project_id: projectId, run_id: runId },
          query: { after: cursor },
        }),
        {
          headers: {
            Accept: "text/event-stream",
            ...(cursor > 0 ? { "Last-Event-ID": String(cursor) } : {}),
          },
          signal: controller.signal,
        },
      );
      if (!response.ok || !response.body) throw await failure(response);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const batch: StreamEvent[] = [];
        let split = buffer.indexOf("\n\n");
        while (split >= 0) {
          const block = buffer.slice(0, split);
          buffer = buffer.slice(split + 2);
          split = buffer.indexOf("\n\n");
          let eventName = "message";
          let data = "";
          for (const line of block.split("\n")) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            else if (line.startsWith("data:")) data += line.slice(5).trim();
          }
          if (!data) continue;
          const parsed = JSON.parse(data) as StreamEvent | { state: string };
          if (eventName === "terminal") {
            flushBatch(batch);
            handlers.onTerminal((parsed as { state: string }).state);
            controller.abort();
            return;
          }
          const event = parsed as StreamEvent;
          if (typeof event.id === "number") {
            if (event.id <= cursor) continue;
            cursor = event.id;
          }
          batch.push(event);
        }
        flushBatch(batch);
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      handlers.onError(error instanceof Error ? error : new Error(String(error)));
    }
  };

  void run();
  return () => controller.abort();
}
