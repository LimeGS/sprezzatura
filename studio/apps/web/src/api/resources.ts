import { api } from "./client";
import type { Resource } from "./types";

export async function listResources(projectId: string): Promise<{ resources: Resource[] }> {
  const resources: Resource[] = [];
  let cursor: string | null = null;
  do {
    const page: { resources: Resource[]; next_cursor: string | null } = await api(
      "list_resources_v1_projects__project_id__resources_get",
      { path: { project_id: projectId }, query: { limit: 200, ...(cursor ? { cursor } : {}) } },
    );
    resources.push(...page.resources);
    cursor = page.next_cursor;
  } while (cursor);
  return { resources };
}
