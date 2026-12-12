import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

test("one Assets screen authorizes a folder and binds local Lasagna without uploads or an admin workflow", async ({
  page,
}) => {
  await installReferenceApi(page, "assets", "operator");
  const uploads: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/uploads")) uploads.push(r.url());
  });
  let authorized = false;
  const folder = "/srv/datasets/lasagna-175A/data";
  await page.route("**/import-roots", async (route) => {
    if (route.request().method() === "POST") {
      expect(route.request().postDataJSON()).toEqual({ path: folder });
      authorized = true;
      return route.fulfill({ status: 201, json: { id: "folder-1", path: folder, read_only: true } });
    }
    return route.fulfill({
      json: {
        authorization_root: "/srv/datasets",
        roots: authorized ? [{ id: "folder-1", path: folder, read_only: true }] : [],
      },
    });
  });
  await page.route("**/imports", async (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    expect(authorized).toBe(true);
    expect(route.request().postDataJSON()).toMatchObject({
      mode: "register",
      source_path: folder + "/PHerc0175A.lasagna.json",
      stream_scroll: "PHerc0175A",
      stream_scan: "20250521115057",
      confirm_ct_binding: true,
      stream_ct_revision_id: null,
      source_url: null,
      upload_id: null,
    });
    return route.fulfill({ status: 202, json: { id: "bound-local-job", state: "QUEUED" } });
  });
  await page.goto("/resources");
  await page.getByRole("button", { name: "Import assets", exact: true }).click();
  await page.getByRole("combobox", { name: "Mode", exact: true }).selectOption("register");
  const path = page.getByLabel("Server path", { exact: true });
  await path.fill(folder + "/PHerc0175A.lasagna.json");
  await expect(page.getByLabel("Folder to authorize", { exact: true })).toHaveValue(folder);
  await page.getByRole("button", { name: "Authorize folder", exact: true }).click();
  await expect(page.getByText("Folder authorized for read-only imports.", { exact: true })).toBeVisible();
  await page.getByLabel("Bind local Lasagna to a CT", { exact: true }).check();
  const start = page.getByRole("button", { name: "Register import", exact: true });
  await expect(start).toBeDisabled();
  await page.getByLabel(/^Source CT/).selectOption("p:PHerc0175A:20250521115057");
  const confirm = page.getByLabel(/I confirm this Lasagna uses/);
  await confirm.check();
  await expect(start).toBeEnabled();
  await path.fill(folder + "/other.lasagna.json");
  await expect(confirm).not.toBeChecked();
  await expect(start).toBeDisabled();
  await path.fill(folder + "/PHerc0175A.lasagna.json");
  await confirm.check();
  await page.getByLabel(/^Source CT/).selectOption("p:PHerc0139:20251107132835");
  await expect(confirm).not.toBeChecked();
  await page.getByLabel(/^Source CT/).selectOption("p:PHerc0175A:20250521115057");
  await confirm.check();
  await start.click();
  await expect(page.getByText(/Import bound-lo accepted/)).toBeVisible();
  expect(uploads).toEqual([]);
});

test("leaving local binding clears CT confirmation and keeps ordinary path imports unchanged", async ({ page }) => {
  await installReferenceApi(page, "assets", "operator");
  await page.route("**/import-roots", (route) =>
    route.fulfill({ json: { authorization_root: "/srv/datasets", roots: [] } }),
  );
  await page.route("**/imports", async (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    expect(route.request().postDataJSON()).toMatchObject({
      mode: "register",
      stream_ct_revision_id: null,
      stream_scroll: null,
      stream_scan: null,
      confirm_ct_binding: false,
    });
    return route.fulfill({ status: 202, json: { id: "ordinary", state: "QUEUED" } });
  });
  await page.goto("/resources");
  await page.getByRole("button", { name: "Import assets", exact: true }).click();
  const mode = page.getByRole("combobox", { name: "Mode", exact: true });
  await mode.selectOption("register");
  await page.getByLabel("Server path", { exact: true }).fill("/srv/datasets/inputs/fibres.afv");
  await page.getByLabel("Bind local Lasagna to a CT", { exact: true }).check();
  await page.getByLabel(/^Source CT/).selectOption("p:PHerc0175A:20250521115057");
  await page.getByLabel(/I confirm this Lasagna uses/).check();
  await mode.selectOption("upload");
  await mode.selectOption("register");
  await expect(page.getByLabel("Bind local Lasagna to a CT", { exact: true })).not.toBeChecked();
  await page.getByRole("button", { name: "Register import", exact: true }).click();
});

test("folder authorization is hidden when the server has no dataset root", async ({ page }) => {
  await installReferenceApi(page, "assets", "operator");
  await page.route("**/import-roots", (route) => route.fulfill({ json: { authorization_root: null, roots: [] } }));
  await page.goto("/resources");
  await page.getByRole("button", { name: "Import assets", exact: true }).click();
  await page.getByRole("combobox", { name: "Mode", exact: true }).selectOption("register");
  await expect(page.getByLabel("Server path", { exact: true })).toBeVisible();
  await expect(page.getByLabel("Folder to authorize", { exact: true })).toHaveCount(0);
});
