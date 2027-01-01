import { expect, test } from "@playwright/test";

test.beforeEach(async ({ page, request }) => {
  const response = await request.get("/v1/projects", { headers: { "X-Studio-User": "dev" } });
  expect(response.ok()).toBe(true);
  const { projects } = await response.json();
  const project = projects.find((item: { slug: string }) => item.slug === "default");
  expect(project.role).toBe("admin");
  await page.addInitScript((id: string) => {
    localStorage.setItem("studio.view", "expert");
    localStorage.setItem("studio.user", "dev");
    localStorage.setItem("studio.project", id);
  }, project.id);
  page.on("request", (request) => {
    if (new URL(request.url()).pathname.startsWith("/v1/")) expect(request.method()).toBe("GET");
  });
});

test("Catalog has readable headers, accessible search and keyboard operation details", async ({ page }) => {
  await page.goto("/");
  const header = page.getByRole("columnheader", { name: "Operation", exact: true });
  await expect(header).toBeVisible();
  await expect.soft(header).toHaveCSS("text-transform", "none");
  expect.soft(await header.evaluate((el) => parseFloat(getComputedStyle(el).fontSize))).toBeGreaterThanOrEqual(14);
  const search = page.getByRole("textbox", { name: "Search recipes" });
  await expect(search).toBeVisible({ timeout: 5000 });
  await search.fill("no-matching-recipe-12345");
  await expect(page.getByText("No recipe matches this filter.")).toBeVisible();
  await search.fill("");
  await expect(page.getByRole("link", { name: "Plan this recipe" }).first()).toBeVisible();
  const operation = page.getByRole("table", { name: "Frozen operations", exact: true }).getByRole("button").first();
  await operation.focus();
  await page.keyboard.press("Enter");
  await expect(operation).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByRole("columnheader", { name: "Parameter", exact: true })).toHaveCSS("text-transform", "none");
});

test("Plan keeps labeled controls and readable input guidance", async ({ page }) => {
  await page.goto("/plan?recipe=ct.demo.classical");
  await expect(page.getByLabel(/^Recipe/)).toHaveValue("ct.demo.classical");
  const guidance = page.getByText(/Research\/validation output; do not present it/);
  await expect(guidance).toBeVisible();
  expect(await guidance.evaluate((el) => parseFloat(getComputedStyle(el).fontSize))).toBeGreaterThanOrEqual(14);
  await expect(page.getByRole("button", { name: "Preflight plan" })).toBeEnabled();
  await expect(page.getByRole("link", { name: "All runs" })).toBeVisible();
});

test("Experiments keeps labeled editable JSON readable without launching trials", async ({ page }) => {
  await page.goto("/experiments");
  const parameters = page.getByLabel("Base parameters");
  await expect(parameters).toHaveValue("{}");
  expect(await parameters.evaluate((el) => parseFloat(getComputedStyle(el).fontSize))).toBeGreaterThanOrEqual(14);
  const baseField = await parameters.locator("..").boundingBox();
  const sweepField = await page.getByLabel("Sweep", { exact: false }).locator("..").boundingBox();
  expect(sweepField!.y - baseField!.y - baseField!.height).toBeGreaterThanOrEqual(16);
  await page.getByLabel("Name", { exact: true }).fill("Read-only presentation check");
  await expect(page.getByLabel("Max trials")).toHaveValue("8");
  await expect(page.getByRole("button", { name: "Freeze experiment" })).toBeDisabled();
  await expect(page.getByRole("heading", { name: "Experiment detail", exact: true })).toBeVisible();
});

test("Admin has readable audit headers and all four pages reflow on mobile", async ({ page }) => {
  await page.goto("/admin");
  await expect(page.getByRole("button", { name: "Register runtime" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Add member" })).toHaveCount(0);
  await page.getByRole("tab", { name: "Audit" }).click();
  const header = page.getByRole("columnheader", { name: "Action", exact: true });
  await expect(header).toBeVisible();
  await expect.soft(header).toHaveCSS("text-transform", "none");
  expect.soft(await header.evaluate((el) => parseFloat(getComputedStyle(el).fontSize))).toBeGreaterThanOrEqual(14);
  for (const width of [390, 1024, 1586]) {
    await page.setViewportSize({ width, height: 844 });
    for (const path of ["/", "/plan?recipe=ct.demo.classical", "/experiments", "/admin"]) {
      await page.goto(path);
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      await expect(page.getByRole("heading", { level: 2 }).first()).toBeVisible();
      expect
        .soft(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${path} at ${width}px`)
        .toBe(true);
    }
  }
});
