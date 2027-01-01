import { AlertTriangle, RotateCcw } from "lucide-react";
import type { UploadProgress } from "../api/uploads";
import { ProgressBar } from "./ui/progress";
import { Button, formatBytes } from "../ui";

export interface DuplicateConfirmState {
  filename: string;
  previousUploadId: string;
}

export interface UploadStatusCardProps {
  progress: UploadProgress | null;
  active: boolean;
  error: unknown;
  duplicateConfirm: DuplicateConfirmState | null;
  onCancel: () => void;
  onRetry: () => void;
  onConfirmDuplicate: () => void;
  onCancelDuplicate: () => void;
}

export function phaseTitle(progress: UploadProgress, active: boolean, hasError: boolean): string {
  if (!active && hasError) {
    if (progress.phase === "hashing") return "Hashing interrupted";
    if (progress.chunkIndex && progress.totalChunks) {
      return `Upload paused at chunk ${progress.chunkIndex} of ${progress.totalChunks}`;
    }
    return "Upload paused";
  }
  switch (progress.phase) {
    case "hashing":
      return "Hashing file (SHA-256)…";
    case "uploading":
      if (progress.chunkIndex && progress.totalChunks) {
        return `Uploading chunk ${progress.chunkIndex} of ${progress.totalChunks}`;
      }
      return "Uploading file…";
    case "retrying":
      return `Retrying chunk ${progress.chunkIndex ?? 1} of ${progress.totalChunks ?? 1} (attempt ${progress.attempt ?? 1} of ${progress.maxAttempts ?? 3})…`;
    case "verifying":
      return "Verifying SHA-256 checksum…";
    case "registering":
      return "Registering import…";
  }
}

export function phaseSubtitle(progress: UploadProgress, active: boolean, hasError: boolean): string {
  if (!active && hasError) {
    return progress.sha256Verified
      ? "SHA-256 cached · Retry resumes from server offset without re-hashing"
      : "Retry to restart hashing and upload";
  }
  switch (progress.phase) {
    case "hashing":
      return "Chunked at 8 MiB · Computing SHA-256 checksum";
    case "uploading":
      return progress.detail
        ? `SHA-256 verified · ${progress.detail}`
        : "SHA-256 verified · Auto-retry enabled on transient errors";
    case "retrying": {
      const waitSeconds = progress.retryDelayMs ? `${(progress.retryDelayMs / 1000).toFixed(1)}s` : "shortly";
      return `Transient error · Retrying automatically in ${waitSeconds}`;
    }
    case "verifying":
      return "All chunks uploaded · Verifying server SHA-256 digest";
    case "registering":
      return "SHA-256 verified · Creating import job";
  }
}

export function UploadStatusCard({
  progress,
  active,
  error,
  duplicateConfirm,
  onCancel,
  onRetry,
  onConfirmDuplicate,
  onCancelDuplicate,
}: UploadStatusCardProps) {
  if (duplicateConfirm) {
    return (
      <div
        role="region"
        aria-label="Duplicate import confirmation"
        className="space-y-3 rounded-lg border border-amber-400/30 bg-amber-400/10 p-4"
      >
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-amber-300" aria-hidden="true" />
          <div className="min-w-0 space-y-1">
            <p className="text-sm font-medium text-amber-100">This file was already imported</p>
            <p className="text-xs leading-5 text-amber-200/80">
              <span className="font-mono text-amber-100">{duplicateConfirm.filename}</span> matches a previously
              consumed upload session. Do you want to import a second copy?
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center justify-end gap-2">
          <Button type="button" size="sm" variant="subtle" onClick={onCancelDuplicate}>
            Cancel
          </Button>
          <Button type="button" size="sm" variant="primary" onClick={onConfirmDuplicate}>
            Import second copy
          </Button>
        </div>
      </div>
    );
  }

  if (!progress) return null;

  const hasError = Boolean(error);
  const title = phaseTitle(progress, active, hasError);
  const subtitle = phaseSubtitle(progress, active, hasError);
  const indicatorClassName =
    !active && hasError
      ? "bg-rose-400 transition-all duration-300"
      : progress.phase === "retrying"
        ? "bg-amber-400 transition-all duration-300"
        : "bg-sky-500 transition-all duration-300";

  return (
    <div
      role="status"
      aria-live="polite"
      data-upload-phase={progress.phase}
      className="rounded-lg border border-border bg-black/30 p-4"
    >
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <span className="text-sm font-medium text-stone-100">{title}</span>
        <span className="font-mono text-xs text-stone-300 tabular-nums">
          {formatBytes(progress.loadedBytes)} / {formatBytes(progress.totalBytes)} · {progress.percent}%
        </span>
      </div>

      <ProgressBar
        aria-label={title}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={progress.percent}
        value={progress.percent}
        className="mb-3 h-2 border-white/10 bg-black/60"
        indicatorClassName={indicatorClassName}
      />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <span className="text-xs text-muted-foreground">{subtitle}</span>
        <div className="flex shrink-0 items-center gap-2">
          {active ? (
            <Button type="button" size="sm" variant="subtle" onClick={onCancel}>
              Cancel upload
            </Button>
          ) : hasError ? (
            <>
              <Button type="button" size="sm" variant="ghost" onClick={onCancel}>
                Cancel
              </Button>
              <Button type="button" size="sm" variant="primary" onClick={onRetry}>
                <RotateCcw className="size-3.5" aria-hidden="true" />
                Retry
              </Button>
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}
