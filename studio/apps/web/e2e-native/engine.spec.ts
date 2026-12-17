import { expect, test } from "@playwright/test";
import { createHash, randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";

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
  await page.goto("/engine");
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
