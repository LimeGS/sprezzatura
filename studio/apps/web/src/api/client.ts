import { endpoints, type OperationName } from "./schema";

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

export function studioUser(): string {
  return localStorage.getItem(USER_KEY) || import.meta.env.VITE_STUDIO_USER || "dev";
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
    if (value !== undefined && value !== null && value !== "") query.set(key, String(value));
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

function headers(body: unknown): Record<string, string> {
  const result: Record<string, string> = { "X-Studio-User": studioUser() };
  if (body !== undefined) result["Content-Type"] = "application/json";
  return result;
}

export async function api<T>(name: OperationName, options: RequestOptions = {}): Promise<T> {
  const endpoint = endpoints[name];
  const response = await fetch(apiUrl(name, options), {
    method: endpoint.method.toUpperCase(),
    headers: { ...headers(options.body), ...options.headers },
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
    signal: options.signal,
  });
  if (!response.ok) throw await failure(response);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export async function apiBlob(name: OperationName, options: RequestOptions = {}): Promise<Blob> {
  const endpoint = endpoints[name];
  const response = await fetch(apiUrl(name, options), {
    method: endpoint.method.toUpperCase(),
    headers: { ...headers(undefined), Accept: "image/png, application/octet-stream" },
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
): Promise<{ id: string; offset: number; state: string }> {
  const response = await fetch(
    apiUrl("append_chunk_v1_projects__project_id__uploads__upload_id__chunks_put", {
      path: { project_id: projectId, upload_id: uploadId },
    }),
    {
      method: "PUT",
      headers: {
        "X-Studio-User": studioUser(),
        "X-Upload-Offset": String(offset),
        "Content-Type": "application/octet-stream",
      },
      body: chunk,
    },
  );
  if (!response.ok) throw await failure(response);
  return (await response.json()) as { id: string; offset: number; state: string };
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
  onEvent: (event: StreamEvent) => void;
  onTerminal: (state: string) => void;
  onError: (error: Error) => void;
}

/**
 * Fetch-based SSE: EventSource cannot attach the dev auth header.
 * Returns an abort function; the caller decides whether to reconnect.
 */
export function openRunEvents(projectId: string, runId: string, handlers: StreamHandlers): () => void {
  const controller = new AbortController();
  let cursor = 0;

  const run = async () => {
    try {
      const response = await fetch(
        apiUrl("run_events_v1_projects__project_id__runs__run_id__events_get", {
          path: { project_id: projectId, run_id: runId },
          query: { after: cursor },
        }),
        {
          headers: {
            "X-Studio-User": studioUser(),
            Accept: "text/event-stream",
            ...(cursor ? { "Last-Event-ID": String(cursor) } : {}),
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
            handlers.onTerminal((parsed as { state: string }).state);
            controller.abort();
            return;
          }
          const event = parsed as StreamEvent;
          if (typeof event.id === "number") {
            if (event.id <= cursor) continue;
            cursor = event.id;
          }
          handlers.onEvent(event);
        }
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      handlers.onError(error instanceof Error ? error : new Error(String(error)));
    }
  };

  void run();
  return () => controller.abort();
}
