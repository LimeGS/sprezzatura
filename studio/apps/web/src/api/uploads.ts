import { api, ApiError, digest, uploadChunk } from "./client";
import { formatBytes } from "../ui";

export const UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024;

export interface UploadSession {
  id: string;
  state: string;
  offset: number;
  expected_sha256: string;
}

export interface ResumeUploadOptions {
  confirmDuplicate?: (file: File) => Promise<boolean> | boolean;
}

export async function resumeUpload(
  project: string,
  file: File,
  progress: (message: string) => void,
  options?: ResumeUploadOptions,
) {
  const expectedSha = await digest(file);
  const key = `studio.upload:${project}:${expectedSha}:${file.name}`;
  const id = sessionStorage.getItem(key);
  let session: UploadSession | undefined;
  if (id) {
    try {
      const previous = await api<UploadSession>("get_upload_v1_projects__project_id__uploads__upload_id__get", {
        path: { project_id: project, upload_id: id },
      });
      if (previous.expected_sha256 === expectedSha && ["OPEN", "COMPLETE"].includes(previous.state)) session = previous;
      if (previous.state === "IMPORTING") throw new Error("This upload is already being imported.");
      if (previous.state === "CONSUMED") {
        const shouldReimport = options?.confirmDuplicate ? await options.confirmDuplicate(file) : false;
        if (!shouldReimport) {
          throw new Error("Already imported. Check Import jobs for the result.");
        }
      }
    } catch (error) {
      if (!(error instanceof ApiError && error.status === 404)) throw error;
    }
  }
  if (!session) {
    session = await api<UploadSession>("begin_upload_v1_projects__project_id__uploads_post", {
      path: { project_id: project },
      body: { filename: file.name, expected_bytes: file.size, expected_sha256: expectedSha },
    });
    sessionStorage.setItem(key, session.id);
  }
  let offset = session.offset;
  while (offset < file.size) {
    const chunk = file.slice(offset, offset + UPLOAD_CHUNK_BYTES);
    await uploadChunk(project, session.id, offset, chunk);
    offset += chunk.size;
    progress(`Uploading ${formatBytes(offset)} / ${formatBytes(file.size)}`);
  }
  if (session.state !== "COMPLETE") {
    try {
      await api("complete_upload_v1_projects__project_id__uploads__upload_id__complete_post", {
        path: { project_id: project, upload_id: session.id },
      });
    } catch (error) {
      if (error instanceof ApiError && error.code === "UPLOAD_HASH_MISMATCH") sessionStorage.removeItem(key);
      throw error;
    }
  }
  return { id: session.id, key };
}
