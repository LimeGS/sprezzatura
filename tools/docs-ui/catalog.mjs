import { loader } from "fumadocs-core/source";
export const stages = {
  calibration: "CT calibration",
  predictions: "Predictions",
  preparation: "Observation setup",
  field: "Winding field",
  extraction: "Surface extraction",
  flattening: "Surface flattening",
  rendering: "CT rendering",
  verification: "Verification",
  review: "Physical review",
};
export const number = (id) => String(Object.keys(stages).indexOf(id) + 1).padStart(2, "0");
export const stageOf = (url) => {
  const match = /^pipeline\/([^/]+)\/$/.exec(url);
  return match && Object.hasOwn(stages, match[1]) ? match[1] : null;
};
export function catalog(articles, navigation) {
  const files = articles.map((data) => ({
    type: "page",
    path: data.source,
    slugs: data.url.split("/").filter(Boolean),
    data,
  }));
  const source = loader({ source: { files }, baseUrl: "/" });
  const seen = new Set();
  function item(entry, trail = []) {
    if (typeof entry === "string") return page(entry, null, trail);
    const [name, value] = Object.entries(entry)[0];
    if (typeof value === "string") return page(value, name, trail);
    const children = value.map((child) => item(child, [...trail, name]));
    return { name, children };
  }
  const bySource = new Map(source.getPages().map((p) => [p.path, p]));
  const pages = [];
  function page(path, title, trail) {
    const p = bySource.get(path);
    if (!p || seen.has(path)) throw Error("Missing or duplicate source " + path);
    seen.add(path);
    const url = p.url === "/" ? "" : p.url.slice(1) + "/";
    if (url !== p.data.url || /[?#\\]|(^|\/)\.\.?\//.test(url)) throw Error("Route changed for " + path);
    const stage = stageOf(url);
    const name = title || stages[stage] || p.data.title;
    pages.push({ ...p.data, trail, stage, name });
    return { name, url };
  }
  const tree = navigation.map((group) => item(group));
  if (seen.size !== articles.length || new Set(pages.map((p) => p.url)).size !== articles.length)
    throw Error("Incomplete portal");
  return { pages, tree };
}
