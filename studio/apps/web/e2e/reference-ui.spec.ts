import { expect, test } from "@playwright/test";
import { createHash } from "node:crypto";
import { installReferenceApi, reuseObservations } from "./fixtures/reference-ui";

test.use({ viewport: { width: 1586, height: 992 } });
test("foundation: neutral dark controls and white preflight retain native CT selection", async ({ page }) => {
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  const ct = page.getByLabel(/^CT/);
  await ct.selectOption("p:PHerc0175A:20250521115057");
  await expect(ct).toHaveValue("p:PHerc0175A:20250521115057");
  await expect(ct.locator("optgroup")).toHaveCount(1);
  await ct.focus();
  await expect(ct).toBeFocused();
  const cta = page.getByRole("button", { name: /preflight/i });
  await expect(cta).toBeEnabled();
  await expect(cta).toHaveCSS("background-color", "rgb(90, 213, 191)");
  await expect(page.locator("body")).toHaveCSS("background-color", "rgb(18, 22, 28)");
  await page.evaluate(() => document.fonts.ready);
  expect(await page.evaluate(() => document.fonts.check('14px "Inter"'))).toBe(true);
  await page.screenshot({ path: "test-results/reference-before-foundation.png", fullPage: true });
});

test("start: workflow cards and preflight footer match full-scroll composition", async ({ page }) => {
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  await expect(page.getByRole("heading", { name: "WF Builder" })).toBeVisible();
  await expect(page.getByRole("radiogroup", { name: "Source" }).getByRole("radio")).toHaveCount(2);
  await expect(page.getByRole("radio", { name: "Scroll CT" })).toBeChecked();
  // Later steps appear only once the scan is chosen.
  await expect(page.getByRole("radiogroup", { name: "Region" })).toHaveCount(0);
  await expect(page.getByRole("navigation", { name: "Steps" }).getByRole("listitem")).toHaveCount(5);
  await expect(page.getByRole("navigation", { name: "Steps" }).getByRole("link")).toHaveCount(1);
  await expect(page.getByRole("button", { name: "Run preflight" })).toHaveCount(0);
  await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
  await expect(page.getByRole("radio", { name: /Full scroll/ })).toBeChecked();
  await expect(page.getByRole("button", { name: "Run preflight" })).toBeEnabled();
});

test("start: ROI stays selected across custom inputs and preview modes", async ({ page }) => {
  await installReferenceApi(page, "section");
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
  await page.getByRole("radio", { name: /Specific section/ }).click();
  await expect(page.getByLabel("Scroll 3D preview")).toHaveAttribute("data-ready", "true");
  await expect(page.getByRole("heading", { name: "Region of interest" })).toBeVisible();
  await page.getByRole("button", { name: "Top 33%", exact: true }).click();
  await expect(page.getByLabel("Z start")).toHaveValue("7936");
  await page.getByRole("radiogroup", { name: "Fibres (AFV)" }).getByText("Reuse imported").click();
  await page.getByRole("radiogroup", { name: "Fibres (AFV)" }).getByText("Infer from CT").click();
  await expect(page.getByLabel("Z start")).toHaveValue("7936");
  await page.getByRole("radio", { name: "XY", exact: true }).click();
  await expect(page.getByLabel("ROI XY slice")).toHaveAttribute("data-ready", "true");
  await expect(page.getByLabel("Z start")).toHaveValue("7936");
  const preview = await page.getByRole("region", { name: "Volume preview" }).boundingBox();
  const roi = await page.getByRole("region", { name: "Region of interest" }).boundingBox();
  expect(preview!.x + preview!.width).toBeLessThan(roi!.x);
});

test("start: expanded AFV + Lasagna warns without fabricating missing inputs", async ({ page }) => {
  await installReferenceApi(page, "custom");
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
  await page.getByRole("radio", { name: /Specific section/ }).click();
  await reuseObservations(page, { lasagna: true, afv: true });
  await expect(page.getByRole("link", { name: "Import AFV" })).toHaveAttribute("href", "/resources");
  await expect(page.getByRole("button", { name: "Run preflight" })).toHaveCount(0);
});

test("runs: independent outcomes, live filters and honest loaded-row metrics", async ({ page }) => {
  await installReferenceApi(page, "runs");
  await page.goto("/runs");
  await expect(page.getByRole("heading", { name: "Runs", exact: true })).toBeVisible();
  await expect(page.getByText("Auto-refresh · paused")).toBeVisible();
  const first = page.getByRole("row").filter({ hasText: "Full scroll" });
  await expect(first.getByRole("cell").nth(2)).toHaveText("Exited");
  await expect(first.getByRole("cell").nth(3)).toHaveText("Unmeasured");
  await expect(first.getByRole("cell").nth(4)).toHaveText("Published");
  await expect(page.getByText("Showing 4 of 4 runs")).toBeVisible();
  await page.getByRole("textbox", { name: "Search runs" }).fill("Offline");
  await expect(page.getByRole("row")).toHaveCount(2);
  await page.getByRole("combobox", { name: "Run state" }).selectOption("FAILED");
  await expect(page.getByText("No runs match this filter")).toBeVisible();
});

test("assets: category tabs and collapsed import panels", async ({ page }) => {
  await installReferenceApi(page, "assets");
  await page.goto("/resources");
  await expect(page.getByRole("columnheader", { name: "Revision", exact: true })).toBeVisible();
  await expect(page.getByRole("table", { name: "Assets" }).getByRole("row")).toHaveCount(2);
  await expect(page.getByRole("button", { name: "Import assets", exact: true })).toHaveAttribute(
    "aria-expanded",
    "false",
  );
  await expect(page.getByRole("button", { name: "Import history", exact: true })).toHaveAttribute(
    "aria-expanded",
    "false",
  );
  await page.getByRole("tab", { name: "Lasagna", exact: true }).click();
  await expect(page.getByRole("table", { name: "Assets" }).getByRole("row")).toHaveCount(2);
  await expect(page.getByRole("button", { name: "Lasagna · PHerc0483B", exact: true })).toBeVisible();
});

test("assets: resume a verified multi-chunk upload at the committed offset", async ({ page }) => {
  await installReferenceApi(page, "assets");
  const buffer = Buffer.alloc((8 << 20) + 1, 7);
  const expected_sha256 = createHash("sha256").update(buffer).digest("hex");
  const offsets: string[] = [];
  let starts = 0;
  await page.route("**/uploads", async (route) => {
    starts++;
    expect(route.request().postDataJSON().expected_sha256).toBe(expected_sha256);
    await route.fulfill({ json: { id: "retry", offset: 0, state: "OPEN" } });
  });
  await page.route("**/uploads/retry", (route) =>
    route.fulfill({ json: { id: "retry", offset: 8 << 20, state: "OPEN", expected_sha256 } }),
  );
  await page.route("**/uploads/retry/chunks", async (route) => {
    offsets.push(route.request().headers()["x-upload-offset"]);
    await route.fulfill({ status: offsets.length === 2 ? 503 : 200, json: {} });
  });
  await page.route("**/uploads/retry/complete", (route) => route.fulfill({ json: {} }));
  await page.route("**/imports", (route) => route.abort());
  await page.goto("/resources");
  await page.getByRole("button", { name: "Import assets", exact: true }).click();
  await page.getByLabel(/^File/).setInputFiles({ name: "scan.npy", mimeType: "application/octet-stream", buffer });
  const button = page.getByRole("button", { name: "Upload and import" });
  await button.click();
  await expect.poll(() => offsets.length).toBe(2);
  const completed = page.waitForRequest("**/uploads/retry/complete");
  await button.click();
  await completed;
  expect(starts).toBe(1);
  expect(offsets).toEqual(["0", "8388608", "8388608"]);
  await page.route("**/uploads/retry", (route) =>
    route.fulfill({ json: { id: "retry", state: "CONSUMED", expected_sha256 } }),
  );
  page.once("dialog", (dialog) => dialog.dismiss());
  await button.click();
  await expect(page.getByText(/Already imported\. Check Import jobs/)).toBeVisible();
  expect(starts).toBe(1);
});

test("assets: collapsing imports preserves the visible file actually submitted", async ({ page }) => {
  await installReferenceApi(page, "assets");
  await page.route("**/uploads", (route) =>
    route.fulfill({ status: 400, json: { message: "Test stops before sending bytes" } }),
  );
  await page.goto("/resources");
  const toggle = page.getByRole("button", { name: "Import assets", exact: true });
  await toggle.click();
  await page
    .getByLabel(/^File/)
    .setInputFiles({ name: "selected.npy", mimeType: "application/octet-stream", buffer: Buffer.from([1, 2, 3]) });
  await toggle.click();
  await expect(page.getByLabel(/^File/)).not.toBeVisible();
  await toggle.click();
  expect(await page.getByLabel(/^File/).evaluate((el: HTMLInputElement) => el.files?.[0]?.name)).toBe("selected.npy");
  const request = page.waitForRequest((r) => r.url().endsWith("/uploads") && r.method() === "POST");
  await page.getByRole("button", { name: "Upload and import" }).click();
  expect((await request).postDataJSON()).toMatchObject({ filename: "selected.npy", expected_bytes: 3 });
});

test("full scroll: 3D preview loads without cropping execution or overwriting section bounds", async ({ page }) => {
  await installReferenceApi(page, "full");
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/.zattrs", async (route) => {
    await gate;
    await route.fallback();
  });
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
  try {
    await expect(page.getByRole("status")).toContainText("Preparing 3D view");
  } finally {
    release();
  }
  const canvas = page.getByLabel("Scroll 3D preview");
  await expect(canvas).toHaveAttribute("data-ready", "true");
  await expect(canvas).toHaveAttribute("data-points", /[1-9]\d*/);
  await expect(page.getByRole("status")).toHaveCount(0);
  await expect(page.getByLabel("Z start")).toHaveCount(0);
  await expect(page.getByRole("radiogroup", { name: "Preview view" })).toHaveCount(0);
  await page.route("**/plans", (route) =>
    route.fulfill({
      json: { id: "preview-plan", state: "INVALID", preflight: { errors: [], warnings: [] }, preview: null },
    }),
  );
  const request = page.waitForRequest((r) => r.url().endsWith("/plans") && r.method() === "POST");
  await page.getByRole("button", { name: "Run preflight" }).click();
  expect((await request).postDataJSON().parameters).not.toHaveProperty("roi");
  await page.getByRole("radio", { name: "Specific section", exact: true }).click();
  await page.getByLabel("Z start").fill("100");
  await page.getByLabel("Z end").fill("200");
  await page.getByRole("radio", { name: "Full scroll", exact: true }).click();
  await expect(canvas).toHaveAttribute("data-ready", "true");
  await expect(page.getByLabel("Z start")).toHaveCount(0);
  await page.getByRole("radio", { name: "Specific section", exact: true }).click();
  await expect(page.getByLabel("Z start")).toHaveValue("100");
  await expect(page.getByLabel("Z end")).toHaveValue("200");
});
