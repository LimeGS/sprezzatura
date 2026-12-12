import { expect, test } from "@playwright/test";
import { reuseObservations } from "./fixtures/reference-ui";

test.use({ actionTimeout: 10_000 });

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("studio.view", "simple"));
  await page.route("**/v1/projects/*/resources*", async (route) => {
    await route.fulfill({
      json: {
        resources: [
          ["ct", "ct"],
          ["other", "ct"],
          ["lasagna", "receipt"],
          ["afv", "fibres_afv"],
          ["field", "field_array"],
        ].map(([id, kind]) => ({ id, name: id, kind, status: "AVAILABLE", latest_revision_id: `${id}-revision` })),
        next_cursor: null,
      },
    });
  });
});

test("custom coverage clips numeric ROI and full-scroll requests and keeps gaps separate", async ({ page }) => {
  await page.route("**/input-coverage", async (route) => {
    await route.fulfill({
      json: {
        status: "known",
        shape_zyx: [100, 120, 140],
        regions: [
          [30, 50, 20, 70, 10, 50],
          [30, 50, 20, 70, 80, 100],
        ],
        inputs: [{ parameter: "lasagna_input", name: "lasagna", revision_id: "lasagna-revision" }],
        errors: [],
      },
    });
  });
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("r:ct-revision");
  await reuseObservations(page, { lasagna: true });
  await page.getByLabel("Lasagna input").selectOption("lasagna-revision");
  await expect(page.getByText(/ROI limited by.*lasagna/)).toBeVisible({ timeout: 5_000 });
  await expect(page.getByLabel("Z start")).toHaveValue("30");
  await expect(page.getByLabel("X end")).toHaveValue("50");
  await expect(page.getByLabel("X start")).toHaveAttribute("min", "10");
  await page.getByLabel("X end").fill("120");
  await page.getByLabel("X end").blur();
  await expect(page.getByLabel("X end")).toHaveValue("50");
  await page.getByLabel("Covered region").selectOption("1");
  await expect(page.getByLabel("X start")).toHaveValue("80");
  await expect(page.getByLabel("X end")).toHaveValue("100");
  const request = page.waitForRequest((r) => r.url().endsWith("/plans") && r.method() === "POST");
  await page.route("**/plans", async (route) => {
    await route.fulfill({
      json: {
        id: "test",
        state: "INVALID",
        preflight: { errors: [], warnings: [] },
        preview: null,
      },
    });
  });
  await page.getByRole("button", { name: "Run preflight", exact: true }).click();
  expect((await request).postDataJSON().parameters.roi).toEqual([30, 50, 20, 70, 80, 100]);
});

test("unknown fibre coverage blocks preflight but does not leak into Demo", async ({ page }) => {
  await page.route("**/input-coverage", async (route) => {
    await route.fulfill({
      json: {
        status: "unknown",
        regions: [],
        inputs: [],
        errors: [
          { code: "COVERAGE_UNKNOWN", message: "AFV has no acquisition coverage declaration", field_path: "fibres" },
        ],
      },
    });
  });
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("r:ct-revision");
  await reuseObservations(page, { afv: true });
  await page.getByRole("combobox", { name: /^AFV/ }).selectOption("afv-revision");
  await expect(page.getByText("AFV has no acquisition coverage declaration")).toBeVisible({ timeout: 5_000 });
  await expect(page.getByRole("button", { name: "Run preflight", exact: true })).toBeDisabled();
  await page.getByRole("radio", { name: /Offline demo/ }).click();
  await expect(page.getByRole("button", { name: "Run preflight", exact: true })).toBeEnabled();
  await expect(page.getByText("AFV has no acquisition coverage declaration")).toHaveCount(0);
});

test("a late plan response cannot restore Start run after switching CT", async ({ page }) => {
  await page.route("**/input-coverage", async (route) => {
    const valid = route.request().postDataJSON().input_revisions.source === "ct-revision";
    await route.fulfill({
      json: valid
        ? { status: "known", regions: [[30, 50, 20, 70, 10, 50]], inputs: [], errors: [] }
        : {
            status: "unknown",
            regions: [],
            inputs: [],
            errors: [{ code: "COVERAGE_UNKNOWN", message: "Wrong CT", field_path: "source" }],
          },
    });
  });
  let finishPlan!: () => void;
  const gate = new Promise<void>((resolve) => {
    finishPlan = resolve;
  });
  await page.route("**/plans", async (route) => {
    await gate;
    await route.fulfill({
      json: { id: "late-plan", state: "READY", preflight: { errors: [], warnings: [] }, preview: null },
    });
  });
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("r:ct-revision");
  await reuseObservations(page, { lasagna: true });
  await page.getByLabel("Lasagna input").selectOption("lasagna-revision");
  await expect(page.getByRole("button", { name: "Run preflight", exact: true })).toBeEnabled();
  const pending = page.waitForRequest((request) => request.url().endsWith("/plans"));
  await page.getByRole("button", { name: "Run preflight", exact: true }).click();
  await pending;
  await page.getByLabel(/^CT/).selectOption("r:other-revision");
  await expect(page.getByText("Wrong CT", { exact: true })).toBeVisible();
  const response = page.waitForResponse((r) => r.url().endsWith("/plans"));
  finishPlan();
  await response;
  await expect(page.getByRole("button", { name: "Start run", exact: true })).toHaveCount(0, { timeout: 3_000 });
});

test("presets and drawings remain inside partial public-CT coverage", async ({ page }) => {
  await page.route("https://vesuvius-challenge-open-data.s3.amazonaws.com/**", async (route) => {
    const url = route.request().url();
    const headers = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "Range" };
    if (url.endsWith(".zattrs")) {
      await route.fulfill({ headers, json: { multiscales: [{ datasets: [{ path: "0" }, { path: "1" }] }] } });
    } else if (url.endsWith(".zarray")) {
      await route.fulfill({
        headers,
        json: { shape: url.endsWith("/0/.zarray") ? [100, 120, 140] : [10, 12, 14], chunks: [1, 12, 14], dtype: "|u1" },
      });
    } else {
      await route.fulfill({ headers, status: 206, body: Buffer.alloc(168, 32) });
    }
  });
  await page.route("**/input-coverage", async (route) => {
    await route.fulfill({
      json: {
        status: "known",
        regions: [[30, 60, 20, 70, 10, 50]],
        shape_zyx: [100, 120, 140],
        inputs: [{ name: "lasagna", parameter: "lasagna_input" }],
        errors: [],
      },
    });
  });
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
  await page.getByRole("radio", { name: /Specific section/ }).click();
  await reuseObservations(page, { lasagna: true });
  await page.getByLabel("Lasagna input").selectOption("lasagna-revision");
  await expect(page.getByText(/ROI limited by/)).toBeVisible();
  for (const [name, low, high] of [
    ["Top 33%", "50", "60"],
    ["Bottom 33%", "30", "40"],
    ["Central 33%", "40", "50"],
  ]) {
    await page.getByRole("button", { name, exact: true }).click();
    await expect(page.getByLabel("Z start")).toHaveValue(low);
    await expect(page.getByLabel("Z end")).toHaveValue(high);
    await expect(page.getByLabel("X start")).toHaveValue("10");
    await expect(page.getByLabel("X end")).toHaveValue("50");
  }
  await page.getByRole("radio", { name: "XY", exact: true }).click();
  const canvas = page.getByLabel("ROI XY slice");
  await expect(canvas).toHaveAttribute("data-ready", "true");
  const box = (await canvas.boundingBox())!;
  await page.mouse.move(box.x + 1, box.y + 1);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width - 1, box.y + box.height - 1, { steps: 5 });
  await page.mouse.up();
  await expect(page.getByLabel("X start")).toHaveValue("10");
  await expect(page.getByLabel("X end")).toHaveValue("50");
  await expect(page.getByLabel("Y start")).toHaveValue("20");
  await expect(page.getByLabel("Y end")).toHaveValue("70");
});

test("returning to cached coverage restores ROI after CT selection clears it", async ({ page }) => {
  await page.route("**/input-coverage", async (route) => {
    await route.fulfill({ json: { status: "known", regions: [[30, 50, 20, 70, 10, 50]], inputs: [], errors: [] } });
  });
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("r:ct-revision");
  await reuseObservations(page, { lasagna: true });
  await page.getByLabel("Lasagna input").selectOption("lasagna-revision");
  await expect(page.getByLabel("Z start")).toHaveValue("30");
  await page.getByLabel(/^CT/).selectOption("r:other-revision");
  await expect(page.getByLabel("Z start")).toHaveValue("30");
  await page.getByLabel(/^CT/).selectOption("r:ct-revision");
  await expect(page.getByLabel("Z start")).toHaveValue("30", { timeout: 3_000 });
  await expect(page.getByRole("button", { name: "Run preflight", exact: true })).toBeEnabled();
});
