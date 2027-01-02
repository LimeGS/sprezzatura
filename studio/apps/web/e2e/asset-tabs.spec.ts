import { expect, test } from "@playwright/test";
import { assets, installReferenceApi } from "./fixtures/reference-ui";

for (const view of ["simple", "expert"]) {
  test(`Assets separate categories into internal tabs in ${view} view`, async ({ page }) => {
    await installReferenceApi(page, "assets", "viewer");
    await page.route("**/v1/projects/*/resources*", (route) =>
      route.fulfill({
        json: {
          resources: [
            ...assets,
            { ...assets[0], id: "ct", name: "Existing CT", kind: "image_volume", component_kind: "ct" },
            {
              ...assets[0],
              id: "checkpoint",
              name: "Field checkpoint",
              kind: "field_blocks_checkpoint",
              component_kind: undefined,
            },
          ],
          next_cursor: null,
        },
      }),
    );
    await page.goto("/resources");
    if (view === "expert") {
      await page.getByRole("radio", { name: "Expert", exact: true }).click();
      await page.getByRole("link", { name: "Resources", exact: true }).click();
    }
    const tabs = page.getByRole("tablist", { name: "Asset kinds", exact: true });
    for (const [label, count] of [
      ["All", 8],
      ["Fibers", 1],
      ["Lasagna", 1],
      ["CT", 1],
      ["Fields", 2],
      ["Meshes", 1],
    ] as const) {
      await expect(tabs.getByRole("tab", { name: new RegExp(`^${label}\\s+${count}$`) })).toBeVisible();
    }
    const table = page.getByRole("table", { name: view === "simple" ? "Assets" : "Resources", exact: true });
    await expect(table.getByRole("button")).toHaveCount(8);
    for (const [tab, expected] of [
      ["Fibers", ["AFV fibres · PHerc0483B"]],
      ["Lasagna", ["Lasagna · PHerc0483B"]],
      ["CT", ["Existing CT"]],
      ["Fields", ["Winding field · full scroll", "Field checkpoint"]],
      ["Meshes", ["Surface mesh"]],
      ["Flattened sheets", ["Flattened sheet"]],
      ["Renders", ["CT render"]],
    ] as const) {
      await tabs.getByRole("tab", { name: new RegExp(`^${tab}\\s+\\d+$`) }).click();
      await expect(table.getByRole("button")).toHaveText(expected);
    }
    await tabs.getByRole("tab", { name: /^Fields\s+2$/ }).click();
    await page.getByLabel("Search assets", { exact: true }).fill("checkpoint");
    await expect(tabs.getByRole("tab", { name: /^All\s+1$/ })).toBeVisible();
    await expect(tabs.getByRole("tab", { name: /^Fields\s+1$/ })).toBeVisible();
    await expect(tabs.getByRole("tab", { name: /^Meshes\s+0$/ })).toBeVisible();
    await expect(table.getByRole("button")).toHaveText(["Field checkpoint"]);
    await tabs.getByRole("tab", { name: /^Meshes\s+0$/ }).click();
    await expect(table).toHaveCount(0);
    await expect(page.getByText("No matching assets", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Show all matches", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Clear search", exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Show all matches", exact: true }).click();
    await expect(table.getByRole("button")).toHaveText(["Field checkpoint"]);
    await page.setViewportSize({ width: 390, height: 844 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  });
}

test("Source column distinguishes local data, remote data and unknown locations without detail requests", async ({
  page,
}) => {
  await installReferenceApi(page, "assets");
  let details = 0;
  await page.route("**/resources/*", (route) => {
    details++;
    return route.fulfill({ status: 404 });
  });
  await page.route("**/v1/projects/*/resources?*", (route) =>
    route.fulfill({
      json: {
        resources: [
          {
            ...assets[2],
            id: "local",
            name: "Local field",
            source: { kind: "local", uri: "/srv/datasets/fields/phi.npy" },
          },
          {
            ...assets[2],
            id: "remote",
            name: "Remote field",
            source: { kind: "remote", uri: "https://example.org/field.zarr" },
          },
          { ...assets[2], id: "unknown", name: "Unlocated field", source: { kind: "unknown", uri: null } },
        ],
        next_cursor: null,
      },
    }),
  );
  await page.goto("/resources");
  const table = page.getByRole("table", { name: "Assets", exact: true });
  await expect(table.getByRole("columnheader", { name: "Source", exact: true })).toBeVisible();
  const local = table.getByRole("row").filter({ hasText: "Local field" });
  await expect(local.getByText("Local", { exact: true })).toBeVisible();
  await expect(local.getByText("/srv/datasets/fields/phi.npy", { exact: true })).toBeVisible();
  const remote = table.getByRole("row").filter({ hasText: "Remote field" });
  await expect(remote.getByText("Remote", { exact: true })).toBeVisible();
  await expect(remote.getByText("https://example.org/field.zarr", { exact: true })).toBeVisible();
  await expect(
    table.getByRole("row").filter({ hasText: "Unlocated field" }).getByText("Unknown", { exact: true }),
  ).toBeVisible();
  expect(details).toBe(0);
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});
