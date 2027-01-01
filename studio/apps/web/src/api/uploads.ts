import { api, ApiError, digest, isAbortError, uploadChunk } from "./client";

export const UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024;
export const DEFAULT_MAX_CHUNK_RETRIES = 3;
export const DEFAULT_RETRY_BASE_DELAY_MS = 500;
const MAX_CONSECUTIVE_OFFSET_SYNCS = 3;

export interface UploadSession {
  id: string;
  state: string;
  offset: number;
  expected_sha256: string;
}

export type UploadPhase = "hashing" | "uploading" | "retrying" | "verifying" | "registering";

export interface UploadProgress {
  phase: UploadPhase;
  loadedBytes: number;
  totalBytes: number;
  percent: number;
  chunkIndex?: number;
  totalChunks?: number;
  attempt?: number;
  maxAttempts?: number;
  retryDelayMs?: number;
  sha256Verified?: boolean;
  detail?: string;
}

export interface ResumeUploadOptions {
  onProgress?: (progress: UploadProgress) => void;
  signal?: AbortSignal;
  expectedSha256?: string;
  onDigestComputed?: (sha256: string) => void;
  allowDuplicate?: boolean;
  maxChunkRetries?: number;
  retryBaseDelayMs?: number;
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
}

export type ResumeUploadResult =
  | { status: "uploaded"; id: string; key: string; sha256: string }
  | { status: "duplicate_consumed"; key: string; previousUploadId: string; sha256: string };

function computePercent(loaded: number, total: number): number {
  if (total <= 0) return 100;
  if (loaded >= total) return 100;
  return Math.max(0, Math.min(99, Math.round((loaded / total) * 100)));
}

function createAbortError(signal?: AbortSignal): Error {
  if (signal?.reason instanceof Error) return signal.reason;
  if (typeof DOMException !== "undefined") {
    return new DOMException("The operation was aborted.", "AbortError");
  }
  const err = new Error("The operation was aborted.");
  err.name = "AbortError";
  return err;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw createAbortError(signal);
}

export function abortableSleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(createAbortError(signal));
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(createAbortError(signal));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function isRetryableChunkError(error: unknown): boolean {
  if (isAbortError(error)) return false;
  if (error instanceof ApiError) {
    return error.status >= 500 && error.status < 600;
  }
  return true;
}

function extractExpectedOffset(error: unknown, fileSize: number): number | null {
  if (!(error instanceof ApiError) || error.status !== 409 || error.code !== "UPLOAD_OFFSET") {
    return null;
  }
  if (!error.details || typeof error.details !== "object") return null;
  const candidate = (error.details as Record<string, unknown>).expected_offset;
  if (typeof candidate !== "number" || !Number.isInteger(candidate) || candidate < 0 || candidate > fileSize) {
    return null;
  }
  return candidate;
}

export async function resumeUpload(
  project: string,
  file: File,
  options: ResumeUploadOptions = {},
): Promise<ResumeUploadResult> {
  const {
    onProgress,
    signal,
    onDigestComputed,
    allowDuplicate = false,
    maxChunkRetries = DEFAULT_MAX_CHUNK_RETRIES,
    retryBaseDelayMs = DEFAULT_RETRY_BASE_DELAY_MS,
    sleep = abortableSleep,
  } = options;

  throwIfAborted(signal);

  let expectedSha = options.expectedSha256;
  if (!expectedSha) {
    onProgress?.({
      phase: "hashing",
      loadedBytes: 0,
      totalBytes: file.size,
      percent: file.size === 0 ? 100 : 0,
      sha256Verified: false,
    });
    expectedSha = await digest(file, {
      signal,
      onProgress: (hashedBytes, totalBytes) => {
        onProgress?.({
          phase: "hashing",
          loadedBytes: hashedBytes,
          totalBytes,
          percent: computePercent(hashedBytes, totalBytes),
          sha256Verified: false,
        });
      },
    });
    onDigestComputed?.(expectedSha);
  }

  throwIfAborted(signal);

  const key = `studio.upload:${project}:${expectedSha}:${file.name}`;
  const id = sessionStorage.getItem(key);
  let session: UploadSession | undefined;
  if (id) {
    try {
      const previous = await api<UploadSession>("get_upload_v1_projects__project_id__uploads__upload_id__get", {
        path: { project_id: project, upload_id: id },
        signal,
      });
      if (previous.expected_sha256 === expectedSha && ["OPEN", "COMPLETE"].includes(previous.state)) {
        session = previous;
      }
      if (previous.state === "IMPORTING") {
        throw new Error("This upload is already being imported.");
      }
      if (previous.state === "CONSUMED" && !allowDuplicate) {
        return {
          status: "duplicate_consumed",
          key,
          previousUploadId: previous.id,
          sha256: expectedSha,
        };
      }
    } catch (error) {
      if (!(error instanceof ApiError && error.status === 404)) throw error;
    }
  }

  if (!session) {
    session = await api<UploadSession>("begin_upload_v1_projects__project_id__uploads_post", {
      path: { project_id: project },
      body: { filename: file.name, expected_bytes: file.size, expected_sha256: expectedSha },
      signal,
    });
    sessionStorage.setItem(key, session.id);
  }

  const totalChunks = Math.max(1, Math.ceil(file.size / UPLOAD_CHUNK_BYTES));
  let offset = session.offset;
  let attempt = 0;
  let consecutiveOffsetSyncs = 0;

  while (offset < file.size) {
    throwIfAborted(signal);
    const chunkIndex = Math.min(totalChunks, Math.floor(offset / UPLOAD_CHUNK_BYTES) + 1);
    if (attempt === 0) {
      onProgress?.({
        phase: "uploading",
        loadedBytes: offset,
        totalBytes: file.size,
        percent: computePercent(offset, file.size),
        chunkIndex,
        totalChunks,
        sha256Verified: true,
      });
    }

    const chunk = file.slice(offset, offset + UPLOAD_CHUNK_BYTES);
    try {
      await uploadChunk(project, session.id, offset, chunk, signal);
      offset += chunk.size;
      attempt = 0;
      consecutiveOffsetSyncs = 0;
      onProgress?.({
        phase: "uploading",
        loadedBytes: offset,
        totalBytes: file.size,
        percent: computePercent(offset, file.size),
        chunkIndex,
        totalChunks,
        sha256Verified: true,
      });
    } catch (error) {
      if (signal?.aborted || isAbortError(error)) throw error;

      const expectedOffset = extractExpectedOffset(error, file.size);
      if (expectedOffset !== null) {
        if (expectedOffset === offset) {
          consecutiveOffsetSyncs += 1;
          if (consecutiveOffsetSyncs > MAX_CONSECUTIVE_OFFSET_SYNCS) throw error;
        } else {
          consecutiveOffsetSyncs = 0;
        }
        offset = expectedOffset;
        attempt = 0;
        onProgress?.({
          phase: "uploading",
          loadedBytes: offset,
          totalBytes: file.size,
          percent: computePercent(offset, file.size),
          chunkIndex: Math.min(totalChunks, Math.floor(offset / UPLOAD_CHUNK_BYTES) + 1),
          totalChunks,
          sha256Verified: true,
          detail: "Synchronized offset with server",
        });
        continue;
      }

      if (isRetryableChunkError(error) && attempt < maxChunkRetries) {
        attempt += 1;
        const retryDelayMs = retryBaseDelayMs * 2 ** (attempt - 1);
        onProgress?.({
          phase: "retrying",
          loadedBytes: offset,
          totalBytes: file.size,
          percent: computePercent(offset, file.size),
          chunkIndex,
          totalChunks,
          attempt,
          maxAttempts: maxChunkRetries,
          retryDelayMs,
          sha256Verified: true,
          detail: error instanceof Error ? error.message : String(error),
        });
        await sleep(retryDelayMs, signal);
        continue;
      }

      throw error;
    }
  }

  if (session.state !== "COMPLETE") {
    throwIfAborted(signal);
    onProgress?.({
      phase: "verifying",
      loadedBytes: file.size,
      totalBytes: file.size,
      percent: 100,
      chunkIndex: totalChunks,
      totalChunks,
      sha256Verified: true,
    });
    try {
      await api("complete_upload_v1_projects__project_id__uploads__upload_id__complete_post", {
        path: { project_id: project, upload_id: session.id },
        signal,
      });
    } catch (error) {
      if (error instanceof ApiError && error.code === "UPLOAD_HASH_MISMATCH") sessionStorage.removeItem(key);
      throw error;
    }
  }

  return { status: "uploaded", id: session.id, key, sha256: expectedSha };
}
