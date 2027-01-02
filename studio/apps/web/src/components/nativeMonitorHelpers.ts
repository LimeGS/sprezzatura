import type { EngineEvent } from "../api/schema";

export interface NativeProgress {
  stage: string;
  done: number;
  total: number;
  percent: number | null;
  elapsedSeconds: number | null;
  etaSeconds: number | null;
}

export function extractLatestNativeProgress(events: EngineEvent[] | undefined): NativeProgress | null {
  if (!events?.length) return null;
  for (let i = events.length - 1; i >= 0; i -= 1) {
    const ev = events[i];
    if (
      ev.event === "progress" &&
      typeof ev.done === "number" &&
      typeof ev.total === "number" &&
      Number.isFinite(ev.done) &&
      Number.isFinite(ev.total) &&
      ev.total > 0
    ) {
      const pct = Math.min(100, Math.max(0, Math.round((100 * ev.done) / ev.total)));
      const elapsed = typeof ev.elapsed_s === "number" && Number.isFinite(ev.elapsed_s) ? ev.elapsed_s : null;
      const eta =
        elapsed != null && elapsed > 0 && ev.done > 0 && ev.done < ev.total
          ? (elapsed * (ev.total - ev.done)) / ev.done
          : null;
      return {
        stage: ev.stage ?? "working",
        done: ev.done,
        total: ev.total,
        percent: pct,
        elapsedSeconds: elapsed,
        etaSeconds: eta,
      };
    }
  }
  return null;
}

export function isNativeTerminal(status: string | undefined): boolean {
  return (
    status === "SUCCEEDED" ||
    status === "FAILED" ||
    status === "REJECTED" ||
    status === "CANCELLED" ||
    status === "STOPPED"
  );
}

export function isNativeActiveStatus(status: string | undefined): boolean {
  return status === "QUEUED" || status === "RUNNING" || status === "STOP_REQUESTED";
}

export function nativeStatusTone(status: string | undefined): "good" | "warn" | "bad" | "info" | "neutral" {
  if (status === "SUCCEEDED") return "good";
  if (status === "RUNNING" || status === "QUEUED" || status === "STOP_REQUESTED") return "info";
  if (status === "PAUSED" || status === "STOPPED" || status === "CANCELLED") return "warn";
  if (
    status === "FAILED" ||
    status === "REJECTED" ||
    status === "RECONCILIATION_REQUIRED" ||
    status === "AUDIT_FAILED" ||
    status === "INVALID_RECEIPT"
  ) {
    return "bad";
  }
  return "neutral";
}

export function formatSpan(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "Unavailable";
  const value = Math.max(0, Math.floor(seconds));
  if (value < 60) return `${value}s`;
  if (value < 3600) return `${Math.floor(value / 60)}m ${value % 60}s`;
  return `${Math.floor(value / 3600)}h ${Math.floor(value / 60) % 60}m`;
}
