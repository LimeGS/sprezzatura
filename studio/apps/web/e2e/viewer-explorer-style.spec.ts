import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

test("viewer: output selector exposes its active mode and clear empty state", async ({ page }) => {
  await installReferenceApi(page, "runs");
  await page.route("**/mesh-models*", (route) => route.fulfill({ json: { models: [], next_cursor: null } }));
  await page.goto("/viewer");
  await expect(page.getByRole("heading", { name: "Mesh viewer", exact: true })).toBeVisible();
  await expect(page.getByText("No published meshes", { exact: true })).toBeVisible();
  await expect(page.getByLabel("Mesh", { exact: true })).toBeDisabled();
  await expect(page.getByLabel("Interactive mesh")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Download original", exact: true })).toHaveCount(0);
});

test("explorer: clear page title and source controls fit a narrow viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.addInitScript(() => localStorage.setItem("studio.view", "expert"));
  await page.goto("/explorer");
  await expect(page.getByRole("heading", { name: "Explorer", exact: true })).toBeVisible();
  await expect(page.getByRole("combobox", { name: /Artifact/ })).toBeVisible();
  await expect(page.getByRole("combobox", { name: /Resource revision/ })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("assets: import history uses the same readable table styling", async ({ page }) => {
  await installReferenceApi(page, "assets");
  await page.route("**/imports", (route) =>
    route.fulfill({
      json: {
        imports: [
          {
            id: "import-1",
            name: "Volume",
            mode: "upload",
            state: "COMPLETED",
            source: "volume.npy",
            created_at: "2026-11-09T00:00:00Z",
            updated_at: "2026-11-09T00:00:00Z",
            error: null,
          },
        ],
      },
    }),
  );
  await page.goto("/resources");
  await page.getByRole("button", { name: "Import history", exact: true }).click();
  const header = page.getByRole("columnheader", { name: "Mode", exact: true });
  await expect(header).toBeVisible();
  await expect(header).toHaveCSS("text-transform", "none");
  expect(await header.evaluate((el) => parseFloat(getComputedStyle(el).fontSize))).toBeGreaterThanOrEqual(12);
});

test("assets: Expert tables scroll inside cards instead of widening the mobile page", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await installReferenceApi(page, "assets");
  await page.goto("/resources");
  await page.getByRole("radio", { name: "Expert", exact: true }).click();
  await page.getByRole("button", { name: "Toggle sidebar" }).click();
  await page.getByRole("link", { name: "Resources", exact: true }).click();
  await expect(page.getByRole("table", { name: "Resources" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});
