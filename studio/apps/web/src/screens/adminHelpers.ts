import type { Artifact, Bookmark, Resource, Run } from "../api/types";

export type AdminTab = "runtimes" | "storage" | "bookmarks" | "registry" | "audit";

export interface AdminTabDef {
  id: AdminTab;
  label: string;
  adminOnly: boolean;
}

export const ADMIN_TABS: readonly AdminTabDef[] = [
  { id: "runtimes", label: "Runtimes & Workers", adminOnly: true },
  { id: "storage", label: "Storage & Archives", adminOnly: false },
  { id: "bookmarks", label: "Bookmarks", adminOnly: false },
  { id: "registry", label: "Registry", adminOnly: true },
  { id: "audit", label: "Audit", adminOnly: true },
];

export function visibleAdminTabs(isAdmin: boolean): AdminTabDef[] {
  return ADMIN_TABS.filter((tab) => isAdmin || !tab.adminOnly);
}

export function defaultAdminTab(isAdmin: boolean): AdminTab {
  return isAdmin ? "runtimes" : "storage";
}

export function resolveAdminTab(tabParam: string | null, isAdmin: boolean): AdminTab {
  const allowed = visibleAdminTabs(isAdmin);
  if (tabParam && allowed.some((tab) => tab.id === tabParam)) {
    return tabParam as AdminTab;
  }
  return defaultAdminTab(isAdmin);
}

function parsePlatformString(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const trimmed = value.trim().toLowerCase();
  if (!trimmed) return null;
  if (trimmed === "linux" || trimmed === "darwin" || trimmed === "windows") return trimmed;
  if (/\bdarwin\b|\bmacos\b/.test(trimmed)) return "darwin";
  if (/\blinux\b/.test(trimmed)) return "linux";
  if (/\bwindows\b|\bwin32\b/.test(trimmed)) return "windows";
  return null;
}

export interface CapabilitiesLike {
  platform?: unknown;
  runtime?: Record<string, unknown> | null;
  engine?: Record<string, unknown> | null;
  accelerators?: Record<string, { note?: unknown; reason?: unknown } | undefined> | null;
}

export function deriveHostPlatform(capabilities?: CapabilitiesLike | null): string {
  if (!capabilities) return "linux";
  const direct =
    parsePlatformString(capabilities.platform) ??
    parsePlatformString(capabilities.runtime?.platform) ??
    parsePlatformString(capabilities.runtime?.system) ??
    parsePlatformString(capabilities.engine?.platform) ??
    parsePlatformString(capabilities.engine?.system);
  if (direct) return direct;

  if (capabilities.accelerators) {
    for (const key of ["cpu", "cuda", "mps"]) {
      const accel = capabilities.accelerators[key];
      const parsed = parsePlatformString(accel?.note) ?? parsePlatformString(accel?.reason);
      if (parsed) return parsed;
    }
  }
  return "linux";
}

export type BookmarkTargetType = "resource" | "run" | "artifact";

export interface BookmarkOption {
  id: string;
  label: string;
  searchText: string;
}

export function buildBookmarkOptions(
  targetType: BookmarkTargetType,
  sources: {
    resources?: Resource[];
    runs?: Run[];
    artifacts?: Artifact[];
  },
): BookmarkOption[] {
  if (targetType === "resource") {
    return (sources.resources ?? []).map((resource) => ({
      id: resource.id,
      label: `${resource.name} — ${resource.kind}`,
      searchText: [resource.name, resource.kind, resource.id, ...resource.tags].join(" ").toLowerCase(),
    }));
  }
  if (targetType === "run") {
    return (sources.runs ?? []).map((run) => ({
      id: run.id,
      label: `${run.name} — ${run.operation_id}`,
      searchText: [run.name, run.operation_id, run.state, run.id].join(" ").toLowerCase(),
    }));
  }
  return (sources.artifacts ?? []).map((artifact) => {
    const context = artifact.run_name ? `${artifact.run_name} · ` : "";
    return {
      id: artifact.id,
      label: `${artifact.relative_path} — ${context}${artifact.kind}`,
      searchText: [artifact.relative_path, artifact.run_name ?? "", artifact.kind, artifact.id].join(" ").toLowerCase(),
    };
  });
}

export function filterBookmarkOptions(options: BookmarkOption[], query: string): BookmarkOption[] {
  const normalized = query.trim().toLowerCase();
  if (!normalized) return options;
  return options.filter((option) => option.searchText.includes(normalized));
}

export function bookmarkHref(bookmark: Pick<Bookmark, "target_type" | "target_id">): string {
  if (bookmark.target_type === "run") return `/runs/${bookmark.target_id}`;
  if (bookmark.target_type === "artifact") return `/explorer?artifact=${encodeURIComponent(bookmark.target_id)}`;
  return `/resources?resource=${encodeURIComponent(bookmark.target_id)}`;
}
