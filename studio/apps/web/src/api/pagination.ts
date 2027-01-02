export interface CursorPage<T> {
  items: T[];
  next_cursor: string | null;
}

export async function fetchAllCursorPages<T>(
  fetchPage: (cursor: string | null) => Promise<CursorPage<T>>,
  repeatedMessage: string,
  initialCursor: string | null = null,
): Promise<T[]> {
  const result: T[] = [];
  const cursors = new Set<string>();
  let cursor: string | null = initialCursor;
  if (cursor) cursors.add(cursor);
  do {
    const page = await fetchPage(cursor);
    result.push(...page.items);
    cursor = page.next_cursor;
    if (cursor && cursors.has(cursor)) throw new Error(repeatedMessage);
    if (cursor) cursors.add(cursor);
  } while (cursor);
  return result;
}
