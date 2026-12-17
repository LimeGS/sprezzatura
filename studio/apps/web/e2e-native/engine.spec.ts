import { expect, test } from "@playwright/test";
import { createHash, randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";

for (const width of [1586, 1424, 1024, 390]) {
  test("native workspace fits " + width + "px", async ({ page }) => {
    await page.setViewportSize({ width, height: 844 });
    await page.goto("/simple");
    await expect(page.getByRole("heading", { name: "Run a C++ workflow" })).toBeVisible();
    await page.getByRole("button", { name: "Add input", exact: true }).click();
    await expect(page.getByLabel("Revision 2")).toBeVisible();
    await page.evaluate(() => document.fonts.ready);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  });
}

test("only a configured queue offers the CUDA field example", async ({ page }) => {
  await page.route("**/v1/operations", (route) =>
    route.fulfill({ json: { runtime_identity: { cuda_sha256: "a".repeat(64) } } }),
  );
  await page.goto("/engine");
  await page.getByRole("button", { name: "Load CUDA field example" }).click();
  const recipe = JSON.parse(await page.getByLabel("Recipe JSON").inputValue());
  expect(recipe.solver).toMatchObject({
    device: "cuda:0",
    mode: "resident",
    method: "pcg",
    preconditioner: "jacobi",
    dtype: "float64",
  });
});

test("submit registered CT, resume and verify through the C++ worker", async ({ page, request }) => {
  const fixture = process.env.STUDIO_ENGINE_FIXTURE;
  if (!fixture) throw new Error("STUDIO_ENGINE_FIXTURE must point to a fresh sprezzatura demo");
  const data = readFileSync(join(fixture, "ct.npy"));
  const headers = { "X-Studio-User": "dev" };
  const projects = await request.get("/v1/projects", { headers });
  const project = (await projects.json()).projects[0].id;
  const url = "/v1/projects/" + project;
  const started = await request.post(url + "/uploads", {
    headers,
    data: {
      filename: "ct.npy",
      expected_bytes: data.length,
      expected_sha256: createHash("sha256").update(data).digest("hex"),
    },
  });
  expect(started.ok()).toBeTruthy();
  const { id } = await started.json();
  const chunks = await request.put(url + "/uploads/" + id + "/chunks", {
    headers: { ...headers, "X-Upload-Offset": "0" },
    data,
  });
  expect(chunks.ok()).toBeTruthy();
  expect((await request.post(url + "/uploads/" + id + "/complete", { headers })).ok()).toBeTruthy();
  const name = "Synthetic " + randomUUID();
  const imported = await request.post(url + "/imports", {
    headers,
    data: { name, kind_hint: "ct", mode: "upload", upload_id: id },
  });
  expect(imported.ok()).toBeTruthy();
  const job = (await imported.json()).id;
  await expect
    .poll(async () => (await (await request.get(url + "/imports/" + job, { headers })).json()).state)
    .toBe("COMPLETED");
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Run a C++ workflow" })).toBeVisible();
  await expect(
    page.getByRole("navigation", { name: "Workspace" }).getByRole("link", { name: "C++ engine" }),
  ).toBeVisible();
  await expect(page.getByRole("button", { name: "Load CUDA field example" })).toHaveCount(0);
  await page.getByLabel("Revision 1").selectOption({ label: name + " · v1" });
  await page.getByRole("button", { name: "Load synthetic CT example" }).click();
  await page.getByLabel("Absolute iteration").fill("0");
  await page.getByRole("button", { name: "Queue native run" }).click();
  await expect(page.getByText("PAUSED", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Resume", exact: true }).click();
  await expect(page.getByText("SUCCEEDED", { exact: true })).toBeVisible();
  await expect(page.locator("pre")).toContainText('"last_stage": "render"');
  await page.getByRole("button", { name: "Verify", exact: true }).click();
  await expect(page.getByRole("heading", { name: "verify ·" }).getByRole("status")).toHaveText("SUCCEEDED");
});
