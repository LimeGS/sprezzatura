// Search content as well as generated symbols. Load the corpus only on demand.
export function rank(entries, term) {
  const query = term.toLowerCase().trim();
  const terms = query.split(/\s+/);
  const found = [];
  for (const [url, name, section, text] of entries) {
    const title = name.toLowerCase();
    const catalog = (name + " " + url + " " + section).toLowerCase();
    const body = text.toLowerCase();
    if (!terms.every((t) => catalog.includes(t) || body.includes(t))) continue;
    const score =
      title === query
        ? 5
        : title.startsWith(query)
          ? 4
          : title.includes(query)
            ? 3
            : catalog.includes(query)
              ? 2
              : body.includes(query)
                ? 1
                : 0;
    const at = body.indexOf(terms[0]);
    const start = Math.max(0, at - 40);
    const info = section + (query && at >= 0 ? " · " + (start ? "…" : "") + text.slice(start, start + 130) : "");
    found.push({ url, name, score, info });
  }
  return found.sort((a, b) => b.score - a.score).slice(0, 30);
}
