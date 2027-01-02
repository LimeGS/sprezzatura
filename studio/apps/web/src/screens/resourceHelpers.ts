import { ASSET_KIND_LABELS } from "../copy";
import type { Resource, ResourceDetail } from "../api/types";
import { componentKind } from "./screenHelpers";

export const ALL_ASSETS_TAB = "all";

export const ASSET_TABS = [
  [ALL_ASSETS_TAB, "All"],
  ["fibres_afv", "Fibers"],
  ["lasagna", "Lasagna"],
  ["ct", "CT"],
  ["field_array", "Fields"],
  ["mesh", "Meshes"],
  ["tifxyz_tiff", "Flattened sheets"],
  ["render", "Renders"],
  ["other", "Other"],
] as const;

export interface ResourceHandoffAction {
  label: string;
  to: string;
  primary: boolean;
}

export function matchesResourceQuery(
  resource: Pick<Resource, "id" | "name" | "kind" | "component_kind" | "tags">,
  query: string,
): boolean {
  const normalized = query.trim().toLowerCase();
  if (!normalized) return true;
  return [
    resource.name,
    resource.id,
    resource.kind,
    ASSET_KIND_LABELS[componentKind(resource)] ?? "Other",
    ...resource.tags,
  ].some((value) => value.toLowerCase().includes(normalized));
}

export function countResourcesByTab(
  resources: ReadonlyArray<Pick<Resource, "kind" | "component_kind">>,
): Record<string, number> {
  const counts: Record<string, number> = { [ALL_ASSETS_TAB]: resources.length };
  for (const [value] of ASSET_TABS) {
    if (value !== ALL_ASSETS_TAB) counts[value] = 0;
  }
  for (const resource of resources) {
    const kind = componentKind(resource);
    counts[kind] = (counts[kind] ?? 0) + 1;
  }
  return counts;
}

export function resourceHandoffActions(
  resource: Pick<Resource, "id" | "kind" | "component_kind" | "status" | "latest_revision_id">,
  options?: { nativeEngine?: boolean },
): ResourceHandoffAction[] {
  const kind = componentKind(resource);
  const encodedId = encodeURIComponent(resource.id);
  const available = resource.status === "AVAILABLE" && Boolean(resource.latest_revision_id);
  if (kind === "ct" || kind === "field_array") {
    return available ? [{ label: "Open in Explorer", to: `/explorer?resource=${encodedId}`, primary: true }] : [];
  }
  if (kind === "mesh") {
    const actions: ResourceHandoffAction[] = [];
    if (available) {
      actions.push({ label: "Open in Mesh flattener", to: `/mesh-flattener?resource=${encodedId}`, primary: true });
    }
    actions.push({ label: "Open in Mesh viewer", to: "/viewer", primary: !available });
    return actions;
  }
  if (kind === "fibres_afv" || kind === "lasagna") {
    return options?.nativeEngine === false ? [] : [{ label: "Open in Engine", to: "/engine", primary: true }];
  }
  return [];
}

export function normalizeTagsInput(value: string): string[] {
  return value
    .split(",")
    .map((tag) => tag.trim())
    .filter(Boolean);
}

export function isMetadataDirty(
  detail: Pick<ResourceDetail, "name" | "tags">,
  editName: string,
  editTags: string,
): boolean {
  if (editName.trim() !== detail.name.trim()) return true;
  const nextTags = normalizeTagsInput(editTags);
  const currentTags = detail.tags.map((tag) => tag.trim()).filter(Boolean);
  if (nextTags.length !== currentTags.length) return true;
  return nextTags.some((tag, index) => tag !== currentTags[index]);
}
