import type { Run } from "../api/types";
import type { MeshModel } from "../mesh/geometry";

export function normalizeLinkedMeshPath(linkedMesh: string | null): string | null {
  return linkedMesh?.endsWith("-flat.obj") ? linkedMesh.slice(0, -9) + ".obj" : linkedMesh;
}

export function mergeAvailableRuns(projectId: string, runs?: Run[], linkedRun?: Run): Run[] {
  return linkedRun?.project_id === projectId && !runs?.some((run) => run.id === linkedRun.id)
    ? [linkedRun, ...(runs ?? [])]
    : (runs ?? []);
}

export function resolveActiveRunId(pickedRun: string, linkedRunId: string | null, availableRuns: Run[]): string {
  return (
    pickedRun ||
    (linkedRunId
      ? availableRuns.some((run) => run.id === linkedRunId)
        ? linkedRunId
        : ""
      : (availableRuns[0]?.id ?? ""))
  );
}

export function resolveActiveModel(
  models: MeshModel[] | undefined,
  pickedModel: string,
  pickedRun: string,
  linkedPath: string | null,
): MeshModel | undefined {
  return pickedModel
    ? models?.find((item) => item.id === pickedModel)
    : linkedPath && !pickedRun
      ? models?.find((item) => item.path === linkedPath)
      : models?.[0];
}

export function collectModeReasons(model: MeshModel): string[] {
  return [
    ...new Set(
      Object.values(model.modes)
        .map((item) => item.reason)
        .filter((reason): reason is string => Boolean(reason)),
    ),
  ];
}

export function validatePngTextureHeader(bytes: ArrayBuffer, expectedWidth: number, expectedHeight: number): void {
  const header = new DataView(bytes);
  if (
    header.byteLength < 24 ||
    header.getUint32(16) !== expectedWidth ||
    header.getUint32(20) !== expectedHeight ||
    Math.max(header.getUint32(16), header.getUint32(20)) > 4096
  ) {
    throw new Error("CT texture dimensions differ from its publication.");
  }
}

export async function fetchAllCursorPages<T>(
  fetchPage: (cursor: string | null) => Promise<{ items: T[]; next_cursor: string | null }>,
  repeatedMessage: string,
): Promise<T[]> {
  const result: T[] = [];
  const cursors = new Set<string>();
  let cursor: string | null = null;
  do {
    const page = await fetchPage(cursor);
    result.push(...page.items);
    cursor = page.next_cursor;
    if (cursor && cursors.has(cursor)) throw new Error(repeatedMessage);
    if (cursor) cursors.add(cursor);
  } while (cursor);
  return result;
}
