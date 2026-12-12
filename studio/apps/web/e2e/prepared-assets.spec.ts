import { expect, test } from "@playwright/test";
import { assets, installReferenceApi } from "./fixtures/reference-ui";

test("prepared import pins pair, CT and geometry and links the producer", async ({ page }) => {
  await installReferenceApi(page, "assets", "operator");
  await page.route("**/imports", async (route) => {
    if (route.request().method() === "POST") {
      expect(route.request().postDataJSON()).toMatchObject({
        mode: "prepared_assets",
        preparation_inputs: { fibres: "revision-0", lasagna_input: "revision-1" },
        preparation_parameters: {
          roi: [0, 8, 0, 8, 0, 8],
          field_spacing_um: 40,
          scroll: "PHerc0175A",
          scan: "20250521115057",
        },
      });
      return route.fulfill({ status: 202, json: { id: "prepared-job", state: "PREPARING" } });
    }
    return route.fulfill({
      json: {
        imports: [
          {
            id: "prepared-job",
            state: "PREPARATION_BLOCKED",
            name: "Prepared pair",
            mode: "prepared_assets",
            producer_run_id: "producer-1",
          },
        ],
      },
    });
  });
  await page.goto("/resources");
  await page.getByRole("button", { name: "Import history", exact: true }).click();
  await expect(page.getByRole("link", { name: "Preparation run" })).toHaveAttribute("href", "/runs/producer-1");
  await page.getByRole("button", { name: "Import assets", exact: true }).click();
  await page.getByRole("combobox", { name: "Mode", exact: true }).selectOption("prepared_assets");
  await page.getByLabel("AFV asset", { exact: true }).selectOption("revision-0");
  await page.getByLabel("Lasagna asset", { exact: true }).selectOption("revision-1");
  await page.getByLabel("Preparation ROI", { exact: true }).fill("0,8,0,8,0,8");
  await page.getByLabel("Prepared field spacing (µm)", { exact: true }).fill("40");
  await page.getByLabel(/^Source CT/).selectOption("p:PHerc0175A:20250521115057");
  await page.getByLabel(/I confirm this Lasagna uses/).check();
  await page.getByRole("button", { name: "Register import", exact: true }).click();
  await expect(page.getByText(/Import prepared accepted/)).toBeVisible();
});

test("prepared field request uses the pinned revision without geometry overrides", async ({ page }) => {
  await installReferenceApi(page, "full", "operator");
  await page.route(/\/v1\/.*\/resources(?:\?.*)?$/, (route) =>
    route.fulfill({
      json: {
        resources: [
          {
            ...assets[0],
            id: "prepared",
            name: "Prepared pair",
            kind: "prepared_asset",
            latest_revision_id: "prepared-revision",
          },
        ],
      },
    }),
  );
  let planned = false;
  await page.route("**/plans", async (route) => {
    const body = route.request().postDataJSON();
    expect(body.input_revisions).toEqual({});
    expect(body.parameters.prepared_asset_revision_id).toBe("prepared-revision");
    expect(body.parameters).not.toHaveProperty("field_spacing_um");
    expect(body.parameters).not.toHaveProperty("roi");
    planned = true;
    return route.fulfill({ status: 422, json: { error: { message: "request captured" } } });
  });
  await page.goto("/");
  await page.getByRole("button", { name: /Advanced · use a prepared asset set/ }).click();
  await page.getByLabel(/^Use a prepared asset set/).check();
  await page.getByLabel("Prepared asset set", { exact: true }).selectOption("prepared-revision");
  await expect(page.getByLabel("Field spacing (µm)", { exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "Run preflight", exact: true }).click();
  await expect.poll(() => planned).toBe(true);
});
