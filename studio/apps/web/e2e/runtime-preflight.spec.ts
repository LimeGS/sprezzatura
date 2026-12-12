import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

test("preflight: Simple shows missing Lasagna runtime guidance and cannot start", async ({ page }) => {
  await installReferenceApi(page, "full");
  await page.route("**/plans", (route) =>
    route.fulfill({
      json: {
        id: "blocked-runtime",
        state: "INVALID",
        preview: null,
        preflight: {
          errors: [
            {
              code: "LASAGNA_RUNTIME_UNAVAILABLE",
              message:
                "Lasagna inference runtime is unavailable. Select imported Lasagna or configure the isolated Lasagna runtime on the execution host.",
            },
          ],
          warnings: [],
        },
      },
    }),
  );
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
  await page.getByLabel("Field spacing (µm)", { exact: true }).fill("302.4");
  await page.getByRole("button", { name: "Run preflight", exact: true }).click();
  await expect(page.getByText("LASAGNA_RUNTIME_UNAVAILABLE", { exact: true })).toBeVisible();
  await expect(page.getByText(/Select imported Lasagna or configure/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Start run", exact: true })).toHaveCount(0);
});
