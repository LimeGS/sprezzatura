import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

for (const workflow of ["Full scroll", "Specific section"]) {
  test(`field spacing: ${workflow} sends micrometres to both preflight and run`, async ({ page }) => {
    await installReferenceApi(page, "section");
    await page.route("**/plans", (route) =>
      route.fulfill({
        json: { id: "spacing-plan", state: "READY", preflight: { errors: [], warnings: [] }, preview: null },
      }),
    );
    await page.route("**/runs", (route) =>
      route.fulfill({ status: 400, json: { message: "Test stops before creating a run" } }),
    );
    await page.goto("/simple");
    await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
    await page.getByRole("radio", { name: workflow, exact: true }).click();
    const spacing = page.getByLabel("Field spacing (µm)", { exact: true });
    await spacing.fill("69.12");
    const planned = page.waitForRequest((r) => r.url().endsWith("/plans") && r.method() === "POST");
    await page.getByRole("button", { name: "Run preflight", exact: true }).click();
    const payload = (await planned).postDataJSON();
    expect(payload.parameters).toMatchObject({ field_spacing_um: 69.12, until: "field", ct_mode: "stream" });
    expect(payload.parameters).not.toHaveProperty("stride");
    expect(payload.parameters).not.toHaveProperty("bounded_preparation");
    if (workflow === "Full scroll") expect(payload.parameters).not.toHaveProperty("roi");
    else expect(payload.parameters.roi).toHaveLength(6);
    const started = page.waitForRequest((r) => r.url().endsWith("/runs") && r.method() === "POST");
    await page.getByRole("button", { name: "Start run", exact: true }).click();
    expect((await started).postDataJSON()).toMatchObject({ parameters: payload.parameters, plan_id: "spacing-plan" });
    await spacing.fill("138.24");
    await expect(page.getByRole("button", { name: "Start run", exact: true })).toHaveCount(0);
  });
}

test("field spacing: optional default, positive finite validation and demo isolation", async ({ page }) => {
  await installReferenceApi(page, "full");
  await page.route("**/plans", (route) =>
    route.fulfill({
      json: { id: "default-plan", state: "READY", preflight: { errors: [], warnings: [] }, preview: null },
    }),
  );
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
  const spacing = page.getByLabel("Field spacing (µm)", { exact: true });
  await expect(spacing).toHaveValue("");
  const preflight = page.getByRole("button", { name: "Run preflight", exact: true });
  for (const value of ["0", "-1", "1e309"]) {
    await spacing.fill(value);
    await expect(preflight).toHaveCount(0);
    await expect(spacing).toHaveAttribute("aria-invalid", "true");
  }
  await spacing.fill("");
  const planned = page.waitForRequest((r) => r.url().endsWith("/plans") && r.method() === "POST");
  await preflight.click();
  expect((await planned).postDataJSON().parameters).not.toHaveProperty("field_spacing_um");
  await spacing.fill("-1");
  await page.getByRole("radio", { name: "Offline demo", exact: true }).click();
  await expect(spacing).toHaveCount(0);
  await expect(preflight).toBeEnabled();
  const demo = page.waitForRequest((r) => r.url().endsWith("/plans") && r.method() === "POST");
  await preflight.click();
  expect((await demo).postDataJSON().parameters).toEqual({});
  await page.getByRole("radio", { name: "Scroll CT", exact: true }).click();
  await expect(spacing).toBeVisible();
  // An existing .npy field is handled by the Mesh extractor, not the builder.
  await expect(page.getByRole("link", { name: /Extract meshes from it/ })).toHaveAttribute("href", "/mesh-extractor");
});

test("field spacing: Expert exposes the existing CLI parameter", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("studio.view", "expert"));
  await page.goto("/plan?recipe=ct.run.ct-only.qual-v2.native");
  const spacing = page.getByRole("spinbutton", { name: /^field_spacing_um\b/ });
  await expect(spacing).toBeVisible();
  await spacing.fill("69.12");
  await expect(spacing).toHaveValue("69.12");
});
