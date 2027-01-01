import { build } from "vite";
import { readFile, writeFile, mkdir, mkdtemp, rm } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import { join, resolve } from "node:path";
// Select one React runtime for the loader and the static server renderer.
process.env.NODE_ENV = "production";
const { catalog, stages } = await import("./catalog.mjs");
const root = fileURLToPath(new URL(".", import.meta.url));
const [stage, site] = process.argv.slice(2).map((x) => resolve(x));
if (!site || site !== join(stage, "site")) throw Error("Run make docs-site with a new staging directory");
const json = async (name) => JSON.parse(await readFile(join(stage, name + ".json"), "utf8"));
const { pages, tree } = catalog(await json("articles"), await json("navigation"));
if (pages.filter((p) => p.stage).length !== Object.keys(stages).length) throw Error("Incomplete stage navigation");
const common = { root, base: "./", configFile: false, publicDir: false, logLevel: "warn" };
const bundle = await build({
  ...common,
  build: {
    outDir: site,
    emptyOutDir: false,
    cssCodeSplit: false,
    rollupOptions: {
      onwarn(warn, forward) {
        // Client entry points already run entirely in the browser.
        if (warn.code === "MODULE_LEVEL_DIRECTIVE" && warn.message.includes("use client")) return;
        forward(warn);
      },
      input: join(root, "client.jsx"),
      output: { assetFileNames: "assets/[name]-[hash][extname]" },
    },
  },
});
const assets = bundle.output;
const script = assets.find((f) => f.isEntry).fileName;
const style = assets.find((f) => f.fileName.endsWith(".css")).fileName;
const dir = join(root, "dist");
await mkdir(dir, { recursive: true });
const outDir = await mkdtemp(join(dir, "ssr-"));
try {
  const server = await build({ ...common, build: { ssr: join(root, "render.jsx"), outDir } });
  const { render } = await import(pathToFileURL(join(outDir, server.output.find((f) => f.isEntry).fileName)));
  const search = [];
  for (const [index, page] of pages.entries()) {
    const dest = join(site, page.url);
    await mkdir(dest, { recursive: true });
    const html = render({
      page,
      tree,
      script,
      style,
      previous: pages[index - 1],
      next: pages[index + 1],
    });
    await writeFile(join(dest, "index.html"), html);
    search.push([page.url, page.title, page.trail.join(" / "), page.text]);
  }
  await writeFile(join(site, "assets", "search.json"), JSON.stringify(search));
  await writeFile(
    join(site, "404.html"),
    render({
      page: {
        title: "Page not found",
        html: "<h1>Page not found</h1><p>Use the search or select a guide.</p>",
        toc: [],
        trail: [],
        url: "404.html",
      },
      tree,
      script,
      style,
    }),
  );
  const base = "https://limegs.github.io/sprezzatura/";
  const locations = pages.map(
    (p) => "<url><loc>" + new URL(p.url, base).href.replaceAll("&", "&amp;") + "</loc></url>",
  );
  await writeFile(
    join(site, "sitemap.xml"),
    '<?xml version="1.0" encoding="utf-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' +
      locations.join("") +
      "</urlset>",
  );
  console.log(
    "Fumadocs rendered " + pages.length + " articles with " + Object.keys(stages).length + " interactive stages",
  );
} finally {
  await rm(outDir, { recursive: true, force: true });
}
