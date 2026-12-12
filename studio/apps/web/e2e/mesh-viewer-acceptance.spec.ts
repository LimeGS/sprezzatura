import { expect, test, type Route } from "@playwright/test";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { installReferenceApi, runs } from "./fixtures/reference-ui";

test("existing Paris4 OBJ draws every triangle through the worker and real WebGL2", async ({ page }) => {
  const path = process.env.MESH_VIEWER_ACCEPTANCE_OBJ;
  test.skip(
    !path,
    "Set MESH_VIEWER_ACCEPTANCE_OBJ to the existing authorized Paris4 output; never extract a new mesh.",
  );
  test.setTimeout(120_000);
  const raw = readFileSync(path!);
  expect(raw.byteLength).toBe(72_154_584);
  expect(createHash("sha256").update(raw).digest("hex")).toBe(
    "edd52fa9962aade4e287cc08275ea4b82de72ed7014f4f0bc10df526c9ff64b1",
  );
  await installReferenceApi(page, "runs");
  await page.addInitScript(() => {
    const NativeWorker = window.Worker;
    window.Worker = class extends NativeWorker {
      constructor(url: string | URL, options?: WorkerOptions) {
        super(url, options);
        this.addEventListener("message", (event) => {
          if (event.data.geometry) (window as any).meshVertexCount = event.data.geometry.positions.length / 3;
        });
      }
    };
    const draw = WebGL2RenderingContext.prototype.drawElements;
    WebGL2RenderingContext.prototype.drawElements = function (mode, count, type, offset) {
      (window as any).meshDrawCount = count;
      return draw.call(this, mode, count, type, offset);
    };
  });
  const available = { available: true, reason: null },
    missing = { available: false, reason: "Saved product unavailable" };
  const model = {
    id: "paris4",
    path: "level-0000.obj",
    name: "Paris4 original",
    format: "obj",
    bytes: raw.length,
    binding: "existing-paris4-sha",
    modes: { "3d": available, flat: missing, "3d-ct": missing, "flat-ct": missing },
  };
  const serve = (route: Route) =>
    route.request().url().includes("/components/")
      ? route.fulfill({ path: path!, contentType: "text/plain", headers: { "X-Studio-Mesh-Binding": model.binding } })
      : route.fulfill({ json: { models: [model], next_cursor: null } });
  await page.route("**/mesh-models**", serve);
  await page.context().route("**/mesh-models**", serve);
  await page.goto(`/viewer?run=${runs[0].id}&mesh=level-0000.obj`);
  await expect(page.getByText("2102206 faces", { exact: true })).toBeVisible({ timeout: 90_000 });
  await expect.poll(() => page.evaluate(() => (window as any).meshDrawCount), { timeout: 30_000 }).toBe(6_306_618);
  expect(await page.evaluate(() => (window as any).meshVertexCount)).toBe(1_051_165);
  await expect(page.getByText(/GPU resources|failed|exceeds|unavailable.*WebGL/i)).toHaveCount(0);
  await expect
    .poll(() =>
      page.getByLabel("Interactive mesh").evaluate((canvas: HTMLCanvasElement) => {
        const gl = canvas.getContext("webgl2")!,
          pixels = new Uint8Array(canvas.width * canvas.height * 4);
        gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
        let painted = 0;
        for (let i = 0; i < pixels.length; i += 4) if (pixels[i] > 30) painted++;
        return painted;
      }),
    )
    .toBeGreaterThan(100);
});
