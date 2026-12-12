import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

for (const screen of ["Start", "Lasagna import"]) {
  test(`${screen} shows full CT acquisition names and keeps scans of one scroll distinct`, async ({ page }) => {
    await installReferenceApi(page, "full");
    await page.goto(screen === "Start" ? "/simple" : "/resources");
    if (screen === "Lasagna import") {
      await page.getByText("Import assets", { exact: false }).click();
      await page.getByRole("combobox", { name: "Mode", exact: true }).selectOption("lasagna_stream");
    }
    const ct = page.getByLabel(screen === "Start" ? /^CT source/ : /^Source CT/);
    for (const [value, label] of [
      ["p:PHerc0175A:20250521115057", "PHerc0175A · 20250521115057-8.640um-1.2m-116keV-masked.zarr"],
      ["p:PHerc0139:20251107132835", "PHerc0139 · 20251107132835-9.362um-1.2m-113keV-pag0-masked.zarr"],
      ["p:PHerc0139:20251107135911", "PHerc0139 · 20251107135911-9.362um-1.2m-113keV-pag50-masked.zarr"],
    ]) {
      await expect(ct.locator(`option[value="${value}"]`)).toHaveText(label, { timeout: 5000 });
    }
    await ct.selectOption("p:PHerc0139:20251107135911");
    await expect(ct).toHaveValue("p:PHerc0139:20251107135911");
  });
}
