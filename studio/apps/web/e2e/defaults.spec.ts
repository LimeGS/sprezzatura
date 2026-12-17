import { expect, test } from "@playwright/test";
import type { Resource } from "../src/api/types";

test.use({ actionTimeout: 30_000 });

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("studio.view", "simple"));
});

test("third presets select bounded full-XY sections along Z", async ({ page }) => {
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
  await page.getByRole("radio", { name: /Specific section/ }).click();
  await page.getByRole("button", { name: "Whole level", exact: true }).click();
  const z = Number(await page.getByLabel("Z end").inputValue());
  const y = await page.getByLabel("Y end").inputValue();
  const x = await page.getByLabel("X end").inputValue();
  const third = Math.floor(z / 3);
  const twoThirds = Math.floor((2 * z) / 3);
  for (const [name, low, high] of [
    ["Top 33%", twoThirds, z],
    ["Bottom 33%", 0, third],
    ["Central 33%", third, twoThirds],
  ] as const) {
    await page.getByRole("button", { name, exact: true }).click();
    await expect(page.getByLabel("Z start")).toHaveValue(String(low));
    await expect(page.getByLabel("Z end")).toHaveValue(String(high));
    await expect(page.getByLabel("Y start")).toHaveValue("0");
    await expect(page.getByLabel("Y end")).toHaveValue(y);
    await expect(page.getByLabel("X start")).toHaveValue("0");
    await expect(page.getByLabel("X end")).toHaveValue(x);
  }
});

function asset(projectId: string, id: string, kind: string): Resource {
  return {
    id,
    project_id: projectId,
    name: id,
    kind,
    status: "AVAILABLE",
    tags: [],
    created_by: "dev",
    created_at: "2026-11-09T00:00:00Z",
    updated_at: "2026-11-09T00:00:00Z",
    latest_revision_id: `${id}-revision`,
    latest_revision_no: 1,
    verification_scope: "FULL_TREE_SHA256",
  };
}

test("asset filters and search include the 51st asset from a later page", async ({ page, request }) => {
  const response = await request.post("/v1/projects", {
    data: { name: "Pagination test", slug: `pages-${Date.now()}` },
  });
  expect(response.status()).toBe(201);
  const project = await response.json();
  await page.addInitScript((id) => localStorage.setItem("studio.project", id), project.id);
  await page.route(`**/v1/projects/${project.id}/resources*`, async (route) => {
    const params = new URL(route.request().url()).searchParams;
    const later = params.get("cursor") === "page-2" || params.get("q") === "Older field";
    await route.fulfill({
      json: later
        ? { resources: [asset(project.id, "Older field", "field_array")], next_cursor: null }
        : {
            resources: Array.from({ length: 50 }, (_, i) => asset(project.id, `CT ${i}`, "ct")),
            next_cursor: "page-2",
          },
    });
  });
  await page.goto("/resources");
  await page.getByRole("button", { name: "Next page", exact: true }).click();
  await page.getByRole("tab", { name: "Fields", exact: true }).click();
  await expect(page.getByRole("button", { name: "Older field", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "First page", exact: true }).click();
  await page.getByLabel("Search assets").fill("Older field");
  await expect(page.getByRole("button", { name: "Older field", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "CT 0", exact: true })).toHaveCount(0);
});

test("the current workspace remains selected across reload without project switching", async ({ page, request }) => {
  const projects = [];
  for (const suffix of ["ct", "fields"]) {
    const response = await request.post("/v1/projects", {
      data: { name: `Filter ${suffix}`, slug: `filter-${suffix}-${Date.now()}` },
    });
    expect(response.status()).toBe(201);
    projects.push(await response.json());
  }
  const [a, b] = projects;
  await page.addInitScript((id) => localStorage.setItem("studio.project", id), a.id);
  for (const [project, kind, name] of [
    [a, "ct", "First CT"],
    [b, "field_array", "Second field"],
  ] as const) {
    await page.route(`**/v1/projects/${project.id}/resources*`, async (route) => {
      await route.fulfill({ json: { resources: [asset(project.id, name, kind)], next_cursor: null } });
    });
  }
  await page.goto("/resources");
  await page.getByRole("tab", { name: "CT", exact: true }).click();
  await page.getByLabel("Search assets").fill("First CT");
  await expect(page.getByRole("combobox", { name: "Project", exact: true })).toHaveCount(0);
  await page.reload();
  await expect(page.getByRole("tab", { name: "CT", exact: true })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByLabel("Search assets")).toHaveValue("");
  await expect(page.getByRole("button", { name: "First CT", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Second field", exact: true })).toHaveCount(0);
  expect(await page.evaluate(() => localStorage.getItem("studio.project"))).toBe(a.id);
});
