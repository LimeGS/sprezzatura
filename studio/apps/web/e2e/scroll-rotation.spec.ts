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
