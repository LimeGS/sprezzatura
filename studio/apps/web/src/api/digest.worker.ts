import { sha256 } from "@noble/hashes/sha2.js";
import { bytesToHex } from "@noble/hashes/utils.js";

const DIGEST_CHUNK_BYTES = 8 * 1024 * 1024;

export interface DigestWorkerRequest {
  file: Blob;
}

export type DigestWorkerMessage =
  | { type: "progress"; loaded: number; total: number }
  | { type: "done"; digest: string }
  | { type: "error"; error: string };

self.onmessage = async (event: MessageEvent<DigestWorkerRequest>) => {
  try {
    const { file } = event.data;
    const hash = sha256.create();
    if (file.size === 0) {
      self.postMessage({ type: "progress", loaded: 0, total: 0 } satisfies DigestWorkerMessage);
      self.postMessage({ type: "done", digest: bytesToHex(hash.digest()) } satisfies DigestWorkerMessage);
      return;
    }
    for (let offset = 0; offset < file.size; offset += DIGEST_CHUNK_BYTES) {
      const end = Math.min(offset + DIGEST_CHUNK_BYTES, file.size);
      const buffer = await file.slice(offset, end).arrayBuffer();
      hash.update(new Uint8Array(buffer));
      self.postMessage({ type: "progress", loaded: end, total: file.size } satisfies DigestWorkerMessage);
    }
    self.postMessage({ type: "done", digest: bytesToHex(hash.digest()) } satisfies DigestWorkerMessage);
  } catch (error) {
    self.postMessage({
      type: "error",
      error: error instanceof Error ? error.message : "SHA-256 digest failed.",
    } satisfies DigestWorkerMessage);
  }
};
