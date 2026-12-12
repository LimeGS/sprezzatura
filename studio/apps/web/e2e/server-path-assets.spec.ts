import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

for (const path of [
  "/data/imports/predictions/input.lasagna.json",
  "/data/imports/fibres.afv",
  "/data/imports/field with spaces.npy",
  "/data/imports/existing run",
]) {
  test(`server path registers in place without uploading: ${path}`, async ({ page }) => {
    await installReferenceApi(page, "assets");
    const uploads: string[] = [];
    page.on("request", (request) => {
      if (request.url().includes("/uploads")) uploads.push(request.url());
    });
    await page.route("**/imports", async (route) => {
      if (route.request().method() !== "POST") return route.fallback();
      expect(route.request().postDataJSON()).toMatchObject({
        mode: "register",
        source_path: path,
        source_url: null,
        upload_id: null,
        kind_hint: null,
        name: path.split("/").pop(),
      });
      return route.fulfill({ status: 202, json: { id: "server-job", state: "QUEUED" } });
    });
    await page.goto("/resources");
    await page.getByRole("button", { name: "Import assets", exact: true }).click();
    await page
      .getByLabel(/^File/)
      .setInputFiles({ name: "stale-upload.npy", mimeType: "application/octet-stream", buffer: Buffer.from([1]) });
    await page.getByRole("combobox", { name: "Mode", exact: true }).selectOption({ label: "Server path · no copy" });
    await expect(page.getByRole("button", { name: "Register import", exact: true })).toBeDisabled();
    await expect(page.getByText(/Files stay at their original server location/)).toBeVisible();
    await page.getByLabel("Server path", { exact: true }).fill(path);
    await page.getByRole("button", { name: "Register import", exact: true }).click();
    await expect(page.getByText(/Import server-j accepted \(QUEUED\)/)).toBeVisible();
    expect(uploads).toEqual([]);
  });
}

test("server path displays access errors and preserves the entered path", async ({ page }) => {
  await installReferenceApi(page, "assets");
  await page.route("**/imports", async (route) =>
    route.request().method() === "POST"
      ? route.fulfill({
          status: 403,
          json: { error: { code: "IMPORT_OUTSIDE_ROOTS", message: "Path is outside authorized import roots" } },
        })
      : route.fallback(),
  );
  await page.goto("/resources");
  await page.getByRole("button", { name: "Import assets", exact: true }).click();
  await page.getByRole("combobox", { name: "Mode", exact: true }).selectOption("register");
  await page.getByLabel("Server path", { exact: true }).fill("/private/not-authorized.npy");
  await page.getByRole("button", { name: "Register import", exact: true }).click();
  await expect(page.getByText("Path is outside authorized import roots")).toBeVisible();
  await expect(page.getByLabel("Server path", { exact: true })).toHaveValue("/private/not-authorized.npy");
});

test("viewers cannot register server files", async ({ page }) => {
  await installReferenceApi(page, "assets", "viewer");
  await page.goto("/resources");
  await page.getByRole("button", { name: "Import assets", exact: true }).click();
  await expect(page.getByText("Only operators and admins can ingest resources.")).toBeVisible();
  await expect(page.getByRole("combobox", { name: "Mode", exact: true })).toHaveCount(0);
});
