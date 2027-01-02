import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

// 1x1 transparent PNG
const PNG_BYTES = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
  "base64",
);

const ARTIFACTS = [
  {
    id: "art-1",
    relative_path: "volume_a.zarr",
    kind: "zarr",
    bytes: 4096,
    created_at: "2026-11-09T00:00:00Z",
  },
  {
    id: "art-2",
    relative_path: "volume_b.zarr",
    kind: "zarr",
    bytes: 8192,
    created_at: "2026-11-09T00:01:00Z",
  },
];

const ARRAY_INFO = {
  level: "0",
  levels: ["0"],
  shape_zyx: [40, 64, 64],
  chunks_zyx: [8, 32, 32],
  dtype: "uint8",
};

test.describe("Explorer preview sync", () => {
  test.setTimeout(30_000);
  test.use({ viewport: { width: 1280, height: 900 } });

  test("debounces slice slider tile fetches by 120ms and aborts superseded in-flight requests", async ({ page }) => {
    await installReferenceApi(page, "assets");
    await page.addInitScript(() => localStorage.setItem("studio.view", "expert"));

    const requestedIndices: string[] = [];
    const abortedIndices: string[] = [];

    await page.route("**/v1/projects/*/artifacts**", (route) => {
      const url = new URL(route.request().url());
      if (url.pathname.endsWith("/artifacts")) {
        return route.fulfill({ json: { artifacts: ARTIFACTS } });
      }
      if (url.pathname.endsWith("/array")) {
        return route.fulfill({ json: ARRAY_INFO });
      }
      if (url.pathname.endsWith("/tiles")) {
        const idx = url.searchParams.get("index") ?? "";
        requestedIndices.push(idx);
        // Delay slice 12 so we can verify it is aborted when scrubbed to slice 25.
        if (idx === "12") {
          return new Promise<void>((resolve) => {
            const timer = setTimeout(async () => {
              try {
                await route.fulfill({ status: 200, contentType: "image/png", body: PNG_BYTES });
              } catch {
                // Route already aborted/disposed
              }
              resolve();
            }, 600);
            page.once("requestfailed", (req) => {
              if (req.url() === route.request().url()) {
                abortedIndices.push(idx);
                clearTimeout(timer);
                resolve();
              }
            });
          });
        }
        return route.fulfill({ status: 200, contentType: "image/png", body: PNG_BYTES });
      }
      return route.continue();
    });

    await page.goto("/explorer");
    await page.getByRole("combobox", { name: /Artifact/ }).selectOption("art-1");
    await expect(page.getByRole("img", { name: /xy plane/i })).toBeVisible();
    expect(requestedIndices).toEqual(["0"]);

    // Rapidly scrub slider through 3 -> 6 -> 9 -> 12 within <50ms; only 12 should be requested after 120ms.
    const slider = page.getByRole("slider", { name: "Slice index" });
    await slider.fill("3");
    await slider.fill("6");
    await slider.fill("9");
    await slider.fill("12");
    // Numeric readout updates immediately before debounce fires.
    await expect(page.getByLabel(/Index \(Z\)/)).toHaveValue("12");
    expect(requestedIndices).toEqual(["0"]);

    // Wait for debounced fetch for 12 to start.
    await expect.poll(() => requestedIndices).toEqual(["0", "12"]);

    // While 12 is still in-flight (600ms delay), move slider to 25 and wait >120ms.
    await slider.fill("25");
    await expect.poll(() => requestedIndices).toEqual(["0", "12", "25"]);
    await expect.poll(() => abortedIndices).toContain("12");
    await expect(page.getByRole("img", { name: /xy plane at z 25 preview/i })).toBeVisible();
  });

  test("clears stale preview immediately on source switch and on tile error", async ({ page }) => {
    await installReferenceApi(page, "assets");
    await page.addInitScript(() => localStorage.setItem("studio.view", "expert"));

    let failSlice5 = false;
    let holdArt2Tile: (() => void) | null = null;

    await page.route("**/v1/projects/*/artifacts**", (route) => {
      const url = new URL(route.request().url());
      if (url.pathname.endsWith("/artifacts")) {
        return route.fulfill({ json: { artifacts: ARTIFACTS } });
      }
      if (url.pathname.endsWith("/array")) {
        return route.fulfill({ json: ARRAY_INFO });
      }
      if (url.pathname.endsWith("/tiles")) {
        const idx = url.searchParams.get("index");
        if (failSlice5 && idx === "5") {
          return route.fulfill({
            status: 500,
            contentType: "application/json",
            body: JSON.stringify({ code: "TILE_FAILED", message: "Tile render failed" }),
          });
        }
        if (url.pathname.includes("/art-2/")) {
          return new Promise<void>((resolve) => {
            holdArt2Tile = async () => {
              await route.fulfill({ status: 200, contentType: "image/png", body: PNG_BYTES });
              resolve();
            };
          });
        }
        return route.fulfill({ status: 200, contentType: "image/png", body: PNG_BYTES });
      }
      return route.continue();
    });

    await page.goto("/explorer");
    const artifactSelect = page.getByRole("combobox", { name: /Artifact/ });
    await artifactSelect.selectOption("art-1");
    await expect(page.getByRole("img", { name: /xy plane at z 0 preview/i })).toBeVisible();

    // Switching to art-2 while art-2's tile is pending must clear art-1's image immediately.
    await artifactSelect.selectOption("art-2");
    await expect(page.getByRole("img", { name: /preview/i })).toHaveCount(0);
    await expect.poll(() => holdArt2Tile !== null).toBe(true);
    holdArt2Tile!();
    await expect(page.getByRole("img", { name: /xy plane at z 0 preview/i })).toBeVisible();

    // Triggering a tile error must clear the previous image immediately.
    failSlice5 = true;
    await page.getByRole("slider", { name: "Slice index" }).fill("5");
    await expect(page.getByRole("alert")).toContainText("HTTP_500");
    await expect(page.getByRole("img", { name: /preview/i })).toHaveCount(0);
  });
});
