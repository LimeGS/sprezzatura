import { expect, test } from "@playwright/test";
import { installReferenceApi, reuseObservations } from "./fixtures/reference-ui";

test("select pair, configure region and resolution, then start without a prepared set", async ({ page }) => {
  await installReferenceApi(page, "full", "operator");
  let planned: Record<string, any> | undefined;
  let started: Record<string, any> | undefined;
  await page.route("**/plans", async (route) => {
    planned = route.request().postDataJSON();
    await route.fulfill({
      status: 201,
      json: {
        id: "automatic-plan",
        state: "READY",
        preflight: { ok: true, errors: [], warnings: [] },
        preview: { argv: ["winding-field", "run", "--bounded-preparation"] },
      },
    });
  });
  await page.route("**/runs", async (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    started = route.request().postDataJSON();
    await route.fulfill({ status: 422, json: { error: { message: "captured run request" } } });
  });
  await page.goto("/simple");
  await page.getByLabel(/^CT source/).selectOption("p:PHerc0175A:20250521115057");
  await reuseObservations(page, { lasagna: true, afv: true });
  await page.getByLabel(/^AFV/).selectOption("revision-0");
  await page.getByLabel(/^Lasagna input/).selectOption("revision-1");
  await expect(page.getByLabel("Z start", { exact: true })).toHaveValue("0");
  await expect(page.getByRole("button", { name: "Run preflight", exact: true })).toHaveCount(0);
  await page.getByLabel("Field spacing (µm)", { exact: true }).fill("40");
  await page.getByLabel("Z end", { exact: true }).fill("1024");
  await expect(page.getByText(/Preparation runs automatically/)).toBeVisible();
  await page.getByRole("button", { name: "Run preflight", exact: true }).click();
  await expect(page.getByRole("button", { name: "Start run", exact: true })).toBeEnabled();
  await page.getByRole("button", { name: "Start run", exact: true }).click();
  await expect.poll(() => started).toBeTruthy();
  expect(planned?.input_revisions).toEqual({ fibres: "revision-0", lasagna_input: "revision-1" });
  expect(planned?.parameters).toMatchObject({ field_spacing_um: 40, until: "field", roi: [0, 1024, 0, 8352, 0, 8352] });
  expect(planned?.parameters).not.toHaveProperty("prepared_asset_revision_id");
  expect(started).toMatchObject({ ...planned, plan_id: "automatic-plan" });
});
