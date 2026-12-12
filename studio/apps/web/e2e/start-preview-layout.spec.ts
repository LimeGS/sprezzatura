import { expect, test } from "@playwright/test";
import { assets, installReferenceApi } from "./fixtures/reference-ui";

test("workflow cards stay compact when switching between full scroll and a section", async ({ page }) => {
  await page.setViewportSize({ width: 1586, height: 992 });
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  await page.getByLabel(/^CT source/).selectOption("p:PHerc0175A:20250521115057");
  await expect(page.getByRole("radio", { name: "Full scroll", exact: true })).toBeChecked();
  const cards = page.getByRole("radiogroup", { name: "Region", exact: true }).locator("label");
  const full = await cards.first().boundingBox();
  expect(full!.height).toBeLessThanOrEqual(110);
  await page.getByRole("radio", { name: "Specific section", exact: true }).click();
  const section = await cards.first().boundingBox();
  expect(full!.height).toBeCloseTo(section!.height, 0);
});

for (const width of [1586, 390]) {
  test(`empty 3D preview remains visible across workflows without fetching a scan at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 992 });
    await installReferenceApi(page, "full");
    const scanRequests: string[] = [];
    page.on("request", (request) => {
      if (request.url().startsWith("https://vesuvius-challenge-open-data.s3.amazonaws.com/"))
        scanRequests.push(request.url());
    });
    await page.goto("/simple");
    // Without a scan the region step (and its preview) has not appeared yet; the demo has none.
    await expect(page.getByRole("region", { name: "Volume preview", exact: true })).toHaveCount(0);
    await page.getByRole("radio", { name: "Offline demo", exact: true }).click();
    await expect(page.getByRole("region", { name: "Volume preview", exact: true })).toHaveCount(0);
    await page.getByRole("radio", { name: "Scroll CT", exact: true }).click();
    await expect(page.getByRole("region", { name: "Volume preview", exact: true })).toHaveCount(0);
    expect(scanRequests).toEqual([]);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  });
}

test("clearing a selected scan restores the empty preview without retaining the scroll", async ({ page }) => {
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  const ct = page.getByLabel(/^CT source/);
  await ct.selectOption("p:PHerc0175A:20250521115057");
  await expect(page.getByLabel("Scroll 3D preview", { exact: true })).toHaveAttribute("data-ready", "true");
  await ct.selectOption("");
  await expect(page.getByLabel("Scroll 3D preview", { exact: true })).toHaveCount(0);
  await expect(page.getByRole("region", { name: "Volume preview", exact: true })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Run preflight", exact: true })).toHaveCount(0);
});

test("an imported copy of a public scan shows its 3D preview as soon as it is selected", async ({ page }) => {
  await installReferenceApi(page, "full");
  await page.route(/\/v1\/.*\/resources(?:\?.*)?$/, (route) =>
    route.fulfill({
      json: {
        resources: [
          {
            ...assets[0],
            id: "imported-ct",
            name: "CT PHerc0175A 20250521115057",
            kind: "ct",
            latest_revision_id: "ct-revision",
          },
        ],
      },
    }),
  );
  await page.goto("/simple");
  await page.getByLabel(/^CT source/).selectOption("r:ct-revision");
  await expect(page.getByLabel("Scroll 3D preview", { exact: true })).toHaveAttribute("data-ready", "true");
});
