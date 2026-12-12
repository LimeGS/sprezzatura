import { expect, test } from "@playwright/test";
import { installReferenceApi, reuseObservations } from "./fixtures/reference-ui";

for (const scenario of ["full", "section", "custom", "runs", "assets"] as const) {
  test(`reference ${scenario}`, async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await installReferenceApi(page, scenario);
    await page.goto(scenario === "runs" ? "/runs" : scenario === "assets" ? "/resources" : "/simple");
    if (["full", "section", "custom"].includes(scenario)) {
      await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
      if (scenario !== "full") await page.getByRole("radio", { name: "Specific section", exact: true }).click();
      await expect(page.getByLabel("Scroll 3D preview")).toHaveAttribute("data-ready", "true");
      if (scenario !== "full") {
        await expect(page.getByLabel("Scroll 3D preview")).toHaveAttribute("data-ready", "true");
        await page.getByRole("button", { name: "Central 33%", exact: true }).click();
      }
      if (scenario === "custom") {
        await reuseObservations(page, { lasagna: true, afv: true });
        await expect(page.getByRole("link", { name: "Import AFV" })).toBeVisible();
      }
    }
    await page.evaluate(() => document.fonts.ready);
    await page.evaluate(() => window.scrollTo(0, 0));
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    expect(errors).toEqual([]);
    await expect(page).toHaveScreenshot(`${scenario}.png`, { fullPage: true });
  });
}
