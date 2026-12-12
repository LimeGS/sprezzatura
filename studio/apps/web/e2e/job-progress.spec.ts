import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

test("import history shows measured copy progress without changing layout", async ({ page }) => {
  await installReferenceApi(page, "assets", "operator");
  await page.route("**/imports", (route) =>
    route.fulfill({
      json: {
        imports: [
          {
            id: "copy",
            name: "Copying data",
            state: "RUNNING",
            mode: "copy",
            source: "/source",
            progress: {
              phase: "Copying imported file",
              completed: 50,
              total: 100,
              unit: "bytes",
              status: "running",
              elapsed_seconds: 5,
              rate_per_second: 10,
              eta_seconds: 5,
              counters: {},
            },
          },
        ],
      },
    }),
  );
  await page.goto("/resources");
  await page.getByRole("button", { name: "Import history", exact: true }).click();
  const history = page.getByRole("table", { name: "Import history" });
  await expect(history).toContainText("Copying imported file");
  await expect(history).toContainText("50 / 100 bytes");
  await expect(history.getByRole("progressbar")).toHaveAttribute("value", "50");
});
