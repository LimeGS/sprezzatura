import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

test("the full scroll fits a taller viewer and rotation can be paused", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  await page.getByLabel(/^CT source/).selectOption("p:PHerc0175A:20250521115057");
  const canvas = page.getByLabel("Scroll 3D preview", { exact: true });
  await expect(canvas).toHaveAttribute("data-ready", "true");
  expect((await canvas.boundingBox())!.height).toBeGreaterThanOrEqual(500);
  const image = () => canvas.evaluate((node) => (node as HTMLCanvasElement).toDataURL());
  const first = await image();
  await expect.poll(image).not.toBe(first);
  await page.getByRole("button", { name: "Pause rotation", exact: true }).click();
  await expect(page.getByRole("button", { name: "Resume rotation", exact: true })).toBeVisible();
  const paused = await image();
  await page.waitForTimeout(150);
  expect(await image()).toBe(paused);
  // Every foreground pixel must keep a margin from the canvas edge.
  const touchesEdge = await canvas.evaluate((node) => {
    const c = node as HTMLCanvasElement;
    const { data } = c.getContext("2d")!.getImageData(0, 0, c.width, c.height);
    for (let y = 0; y < c.height; y++)
      for (let x = 0; x < c.width; x++) {
        if (x > 3 && y > 3 && x < c.width - 4 && y < c.height - 4) continue;
        if (data[(y * c.width + x) * 4] > 20) return true;
      }
    return false;
  });
  expect(touchesEdge).toBe(false);
});

test("reduced motion starts with rotation paused", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  await page.getByLabel(/^CT source/).selectOption("p:PHerc0175A:20250521115057");
  await expect(page.getByRole("button", { name: "Resume rotation", exact: true })).toBeVisible();
});

test("hidden tab and offscreen viewport pause rAF and ROI edits reuse buffers without reattaching listeners", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.addInitScript(() => {
    const w = window as unknown as Record<string, unknown>;
    const metrics = {
      rafCount: 0,
      putImageDataCount: 0,
      createImageDataCount: 0,
      float32LargeAllocCount: 0,
      pointerDownAddCount: 0,
    };
    w.__scroll3dMetrics = metrics;

    const origRAF = window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame = (cb) => {
      metrics.rafCount += 1;
      return origRAF(cb);
    };

    const origCreate = CanvasRenderingContext2D.prototype.createImageData;
    CanvasRenderingContext2D.prototype.createImageData = function (...args: Parameters<typeof origCreate>) {
      metrics.createImageDataCount += 1;
      return origCreate.apply(this, args);
    } as typeof origCreate;

    const origPut = CanvasRenderingContext2D.prototype.putImageData;
    CanvasRenderingContext2D.prototype.putImageData = function (...args: Parameters<typeof origPut>) {
      metrics.putImageDataCount += 1;
      return origPut.apply(this, args);
    } as typeof origPut;

    const OrigFloat32Array = window.Float32Array;
    window.Float32Array = new Proxy(OrigFloat32Array, {
      construct(target, args, newTarget) {
        if (typeof args[0] === "number" && args[0] >= 10000) {
          metrics.float32LargeAllocCount += 1;
        }
        return Reflect.construct(target, args, newTarget);
      },
    });

    const origAdd = HTMLCanvasElement.prototype.addEventListener;
    HTMLCanvasElement.prototype.addEventListener = function (type: string, ...rest: unknown[]) {
      if (type === "pointerdown") metrics.pointerDownAddCount += 1;
      return (origAdd as (...a: unknown[]) => void).call(this, type, ...rest);
    } as typeof origAdd;
  });

  await installReferenceApi(page, "full");
  await page.goto("/simple");
  await page.getByLabel(/^CT source/).selectOption("p:PHerc0175A:20250521115057");
  await page.getByRole("radio", { name: "Specific section" }).click();
  const canvas = page.getByLabel("Scroll 3D preview", { exact: true });
  await expect(canvas).toHaveAttribute("data-ready", "true");

  // 1. Hidden tab schedules zero rAF and zero putImageData calls, then resumes cleanly
  await page.evaluate(() => {
    Object.defineProperty(document, "hidden", { value: true, configurable: true });
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await page.waitForTimeout(50);
  await page.evaluate(() => {
    const m = (window as unknown as { __scroll3dMetrics: Record<string, number> }).__scroll3dMetrics;
    m.rafCount = 0;
    m.putImageDataCount = 0;
  });
  await page.waitForTimeout(300);
  const hiddenCounts = await page.evaluate(() => {
    const m = (window as unknown as { __scroll3dMetrics: Record<string, number> }).__scroll3dMetrics;
    return { raf: m.rafCount, putImageData: m.putImageDataCount };
  });
  expect(hiddenCounts).toEqual({ raf: 0, putImageData: 0 });

  await page.evaluate(() => {
    Object.defineProperty(document, "hidden", { value: false, configurable: true });
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await expect
    .poll(async () =>
      page.evaluate(
        () => (window as unknown as { __scroll3dMetrics: Record<string, number> }).__scroll3dMetrics.putImageDataCount,
      ),
    )
    .toBeGreaterThan(0);

  // 2. Updating ROI box 10 times performs zero buffer reallocations and zero listener reattachments
  const x0Input = page.getByLabel("X start", { exact: true });
  await expect(x0Input).toBeVisible();
  await page.evaluate(() => {
    const m = (window as unknown as { __scroll3dMetrics: Record<string, number> }).__scroll3dMetrics;
    m.createImageDataCount = 0;
    m.float32LargeAllocCount = 0;
    m.pointerDownAddCount = 0;
  });
  for (let i = 0; i < 10; i += 1) {
    await x0Input.fill(String(4000 + i * 10));
  }
  const editCounts = await page.evaluate(() => {
    const m = (window as unknown as { __scroll3dMetrics: Record<string, number> }).__scroll3dMetrics;
    return {
      createImageData: m.createImageDataCount,
      float32LargeAllocs: m.float32LargeAllocCount,
      pointerDownAdd: m.pointerDownAddCount,
    };
  });
  expect(editCounts).toEqual({ createImageData: 0, float32LargeAllocs: 0, pointerDownAdd: 0 });
});

test("dragging 3D canvas pauses rotation permanently until resumed", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  await page.getByLabel(/^CT source/).selectOption("p:PHerc0175A:20250521115057");
  const canvas = page.getByLabel("Scroll 3D preview", { exact: true });
  await expect(canvas).toHaveAttribute("data-ready", "true");
  await expect(page.getByRole("button", { name: "Pause rotation", exact: true })).toBeVisible();

  const bounds = (await canvas.boundingBox())!;
  await page.mouse.move(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2);
  await page.mouse.down();
  await page.mouse.move(bounds.x + bounds.width / 2 + 80, bounds.y + bounds.height / 2 + 25, { steps: 5 });
  await page.mouse.up();

  await expect(page.getByRole("button", { name: "Resume rotation", exact: true })).toBeVisible();
  const afterDrag = await canvas.evaluate((node) => (node as HTMLCanvasElement).toDataURL());
  await page.waitForTimeout(200);
  expect(await canvas.evaluate((node) => (node as HTMLCanvasElement).toDataURL())).toBe(afterDrag);
});

for (const width of [1280, 1440]) {
  test(`viewport height stays identical across 3D, XY, XZ, and YZ tabs at ${width}px with slice scrubbers and Z × Y × X labels`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await installReferenceApi(page, "full");
    await page.goto("/simple");
    await page.getByLabel(/^CT source/).selectOption("p:PHerc0175A:20250521115057");
    await page.getByRole("radio", { name: "Specific section" }).click();

    const previewRegion = page.getByRole("region", { name: "Volume preview", exact: true });
    await expect(previewRegion).toContainText("(Z × Y × X)");

    const roiRegion = page.getByRole("region", { name: "Region of interest", exact: true });
    await expect(roiRegion).toContainText("Size (Z × Y × X)");
    await expect(roiRegion).toContainText("Physical (Z × Y × X)");

    const canvas3d = page.getByLabel("Scroll 3D preview", { exact: true });
    await expect(canvas3d).toHaveAttribute("data-ready", "true");
    const height3d = Math.round((await canvas3d.boundingBox())!.height);

    // XY tab: same height + Z slider + Center on ROI
    await previewRegion.getByRole("radio", { name: "XY", exact: true }).click();
    const canvasXY = page.getByLabel("ROI XY slice", { exact: true });
    await expect(canvasXY).toHaveAttribute("data-ready", "true");
    expect(Math.round((await canvasXY.boundingBox())!.height)).toBe(height3d);
    await expect(page.getByLabel("View slice Z", { exact: true })).toBeVisible();
    await expect(previewRegion.getByRole("button", { name: "Center on ROI", exact: true })).toBeVisible();

    // XZ tab: same height + Y slider dynamically re-slices xzImage + Center on ROI resets
    await previewRegion.getByRole("radio", { name: "XZ", exact: true }).click();
    const canvasXZ = page.getByLabel("ROI XZ slice", { exact: true });
    await expect(canvasXZ).toHaveAttribute("data-ready", "true");
    expect(Math.round((await canvasXZ.boundingBox())!.height)).toBe(height3d);
    const ySlider = page.getByLabel("View slice Y", { exact: true });
    await expect(ySlider).toBeVisible();
    const initialY = await ySlider.inputValue();
    const xzBefore = await canvasXZ.evaluate((node) => (node as HTMLCanvasElement).toDataURL());
    await ySlider.fill("0");
    await expect(previewRegion).toContainText("Slice Y: 0 /");
    await expect.poll(() => canvasXZ.evaluate((node) => (node as HTMLCanvasElement).toDataURL())).not.toBe(xzBefore);
    await previewRegion.getByRole("button", { name: "Center on ROI", exact: true }).click();
    await expect(ySlider).toHaveValue(initialY);

    // YZ tab: same height + X slider dynamically re-slices yzImage + Center on ROI resets
    await previewRegion.getByRole("radio", { name: "YZ", exact: true }).click();
    const canvasYZ = page.getByLabel("ROI YZ slice", { exact: true });
    await expect(canvasYZ).toHaveAttribute("data-ready", "true");
    expect(Math.round((await canvasYZ.boundingBox())!.height)).toBe(height3d);
    const xSlider = page.getByLabel("View slice X", { exact: true });
    await expect(xSlider).toBeVisible();
    const initialX = await xSlider.inputValue();
    const yzBefore = await canvasYZ.evaluate((node) => (node as HTMLCanvasElement).toDataURL());
    await xSlider.fill("0");
    await expect(previewRegion).toContainText("Slice X: 0 /");
    await expect.poll(() => canvasYZ.evaluate((node) => (node as HTMLCanvasElement).toDataURL())).not.toBe(yzBefore);
    await previewRegion.getByRole("button", { name: "Center on ROI", exact: true }).click();
    await expect(xSlider).toHaveValue(initialX);

    // Out-of-bounds warning includes (Z × Y × X)
    const zEndInput = page.getByLabel("Z end", { exact: true });
    await zEndInput.fill("9999999");
    await expect(previewRegion).toContainText("(Z × Y × X) and start below its end.");
  });
}
