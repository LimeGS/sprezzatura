import { expect, test } from "@playwright/test";

test("Assets imports a streaming URL with an explicit CT binding, without upload bytes", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("studio.view", "simple"));
  await page.goto("/resources");
  await page.getByText("Import assets", { exact: false }).click();
  await page.getByRole("combobox", { name: "Mode", exact: true }).selectOption("lasagna_stream");
  const url =
    "https://huggingface.co/buckets/SharpMeow/lasagna-fields/resolve/PHerc0483A/representations/predictions/lasagna/20250521140913-lasagna-de45f011/PHerc0483A.lasagna.json";
  await page.getByLabel("Source URL").fill(url);
  await page.getByLabel("Source CT").selectOption("p:PHerc0483A:20250521140913");
  await expect(page.getByText(/Only metadata is imported/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Register import", exact: true })).toBeDisabled();
  await page.getByLabel(/I confirm this Lasagna uses the selected CT/).check();
  await page.getByLabel("Source URL").fill(url.replace("PHerc0483A.lasagna.json", "other.lasagna.json"));
  await expect(page.getByRole("button", { name: "Register import", exact: true })).toBeDisabled();
  await page.getByLabel("Source URL").fill(url);
  await page.getByLabel(/I confirm this Lasagna uses the selected CT/).check();
  await page.route("**/imports", async (route) => {
    if (route.request().method() === "POST") {
      const body = route.request().postDataJSON();
      expect(body.mode).toBe("lasagna_stream");
      expect(body.source_url).toBe(url);
      expect(body.stream_scroll).toBe("PHerc0483A");
      expect(body.stream_scan).toBe("20250521140913");
      expect(body.confirm_ct_binding).toBe(true);
      expect(body.upload_id).toBeNull();
      await route.fulfill({ status: 202, json: { id: "stream-job", state: "QUEUED" } });
    } else await route.continue();
  });
  await page.getByRole("button", { name: "Register import", exact: true }).click();
  await expect(page.getByText(/Import stream-j accepted/)).toBeVisible();
});

test("Assets filters scientific components rather than receipt formats", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("studio.view", "simple"));
  await page.route("**/resources?*", async (route) =>
    route.fulfill({
      json: {
        resources: [
          {
            id: "lasagna-asset",
            name: "Community predictions",
            kind: "receipt",
            component_kind: "lasagna",
            status: "AVAILABLE",
            tags: [],
          },
          {
            id: "ordinary-receipt",
            name: "Run log",
            kind: "receipt",
            component_kind: "other",
            status: "AVAILABLE",
            tags: [],
          },
        ],
        next_cursor: null,
      },
    }),
  );
  await page.goto("/resources");
  const kinds = page.getByRole("tablist", { name: "Asset kinds", exact: true });
  for (const label of ["Fibers", "Lasagna", "CT", "Fields", "Meshes"]) {
    await expect(kinds.getByRole("tab", { name: new RegExp(`^${label}\\s+\\d+$`) })).toHaveCount(1);
  }
  await expect(kinds.getByRole("tab", { name: /receipt|bundle/i })).toHaveCount(0);
  await kinds.getByRole("tab", { name: /^Lasagna\s+\d+$/ }).click();
  await expect(page.getByRole("button", { name: "Community predictions", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Run log", exact: true })).toHaveCount(0);
});
