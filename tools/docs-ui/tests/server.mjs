import http from "node:http";
import { realpath, readFile, stat } from "node:fs/promises";
import { join, extname, sep } from "node:path";
const dir = await realpath(process.env.DOCS_TEST_SITE || "../../build/site");
const mime = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".css": "text/css",
  ".woff2": "font/woff2",
  ".svg": "image/svg+xml",
  ".json": "application/json",
  ".png": "image/png",
};
http
  .createServer(async (req, res) => {
    try {
      const path = decodeURIComponent(req.url.split("?")[0]);
      if (!path.startsWith("/sprezzatura/") || req.headers.host !== "127.0.0.1:8791") throw Error();
      const file = await realpath(
        join(dir, path.slice("/sprezzatura/".length), path.endsWith("/") ? "index.html" : ""),
      );
      if (!file.startsWith(dir + sep) || !(await stat(file)).isFile()) throw Error();
      const content = await readFile(file);
      res.writeHead(200, {
        "Content-Type": mime[extname(file)] || "application/octet-stream",
        "Cache-Control": "no-store",
        "Cross-Origin-Resource-Policy": "same-origin",
      });
      res.end(content);
    } catch {
      res.writeHead(404).end();
    }
  })
  .listen(8791, "127.0.0.1");
