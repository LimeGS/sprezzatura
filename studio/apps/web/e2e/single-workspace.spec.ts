import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

for (const width of [1586, 390]) {
  test(`single workspace: no project or user switcher at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 });
    await installReferenceApi(page, "assets");
    await page.addInitScript(() => localStorage.setItem("studio.user", "existing-owner"));
    await page.goto("/simple");
    await expect(page.getByRole("heading", { name: "WF Builder" })).toBeVisible();
    if (width < 1024) await page.getByRole("button", { name: "Toggle sidebar" }).click();
    await expect(page.getByRole("combobox", { name: "Project", exact: true })).toHaveCount(0);
    await expect(page.getByRole("textbox", { name: "Dev user" })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Set", exact: true })).toHaveCount(0);
    await page.getByRole("link", { name: "Assets", exact: true }).click();
    await expect(page.getByRole("table", { name: "Assets" })).toBeVisible();
    await page.reload();
    await expect(page.getByRole("table", { name: "Assets" })).toBeVisible();
    expect(await page.evaluate(() => localStorage.getItem("studio.project"))).toBe("reference-project");
    expect(await page.evaluate(() => localStorage.getItem("studio.user"))).toBe("existing-owner");
  });
}

test("single user: Admin has no membership controls or membership requests", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("studio.view", "expert"));
  const membershipRequests: string[] = [];
  page.on("request", (request) => {
    if (request.url().includes("/memberships")) membershipRequests.push(request.url());
  });
  await page.goto("/admin");
  await page.getByRole("tab", { name: "Storage & Archives" }).click();
  await expect(page.getByRole("heading", { name: "Storage", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Project memberships" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Add member" })).toHaveCount(0);
  expect(membershipRequests).toEqual([]);
});
