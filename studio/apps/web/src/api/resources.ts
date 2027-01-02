import { api } from "./client";
import { fetchAllCursorPages } from "./pagination";
import type { Resource } from "./types";

export async function listResources(projectId: string): Promise<{ resources: Resource[] }> {
  const resources = await fetchAllCursorPages<Resource>(async (cursor) => {
    const page = await api<{ resources: Resource[]; next_cursor: string | null }>(
      "list_resources_v1_projects__project_id__resources_get",
      { path: { project_id: projectId }, query: { limit: 200, ...(cursor ? { cursor } : {}) } },
    );
    return { items: page.resources, next_cursor: page.next_cursor };
  }, "Resource pagination repeated a cursor.");
  return { resources };
}
