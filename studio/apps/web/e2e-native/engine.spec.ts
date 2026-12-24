import { expect, test, type APIRequestContext } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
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

test("only an online queue with a matching CUDA probe offers the field example", async ({ page }) => {
  await page.route("**/v1/operations", (route) =>
    route.fulfill({ json: { runtime_identity: { cuda_sha256: "a".repeat(64) } } }),
  );
  const button = page.getByRole("button", { name: "Load CUDA field example" });
  for (const [worker_status, cuda_probe_matches] of [
    ["ONLINE", false],
    ["OFFLINE", true],
    ["ONLINE", true],
  ] as const) {
    await page.route("**/v1/capabilities", (route) =>
      route.fulfill({ json: { engine: { worker_status, cuda_probe_matches } } }),
    );
    const loaded = page.waitForResponse((response) => response.url().endsWith("/v1/capabilities"));
    await page.goto("/engine");
    await loaded;
    if (worker_status !== "ONLINE" || !cuda_probe_matches) await expect(button).toHaveCount(0);
    else await button.click();
    await page.unroute("**/v1/capabilities");
  }
  const recipe = JSON.parse(await page.getByLabel("Recipe JSON").inputValue());
  expect(recipe.solver).toMatchObject({
    device: "cuda:0",
    mode: "resident",
    method: "pcg",
    preconditioner: "jacobi",
    dtype: "float64",
  });
});

async function register(request: APIRequestContext, file: string) {
  const data = readFileSync(file);
  const headers = { "X-Studio-User": "dev" };
  const projects = await request.get("/v1/projects", { headers });
  const project = (await projects.json()).projects[0].id;
  const url = "/v1/projects/" + project;
  const started = await request.post(url + "/uploads", {
    headers,
    data: {
      filename: file.split("/").pop(),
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
  return { name, project };
}

test("submit registered CT, resume and verify through the C++ worker", async ({ page, request }) => {
  const fixture = process.env.STUDIO_ENGINE_FIXTURE;
  if (!fixture) throw new Error("STUDIO_ENGINE_FIXTURE must point to a fresh sprezzatura demo");
  const { name } = await register(request, join(fixture, "ct.npy"));
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Run a C++ workflow" })).toBeVisible();
  await expect(
    page.getByRole("navigation", { name: "Workspace" }).getByRole("link", { name: "C++ engine" }),
  ).toBeVisible();
  await expect(page.getByRole("button", { name: "Load CUDA field example" })).toHaveCount(0);
  await page.getByLabel("Revision 1").selectOption({ label: name + " · v1" });
  for (const text of [
    '{"ct":0,"ct":"ct.npy"}',
    '{"ct":-0}',
    '{"ct":1e400}',
    '{"ct":1e-999}',
    `{"ct":1.${"0".repeat(255)}}`,
  ]) {
    await page.getByLabel("Recipe JSON").fill(text);
    const submitted = page.waitForResponse((r) => r.request().method() === "POST" && r.url().endsWith("/engine/runs"));
    await page.getByRole("button", { name: "Queue native run" }).click();
    const response = await submitted;
    expect(response.request().postData()).toContain(text);
    expect(response.status()).toBe(422);
  }
  await page.getByRole("button", { name: "Load synthetic CT example" }).click();
  await page.getByLabel("Absolute iteration").fill("0");
  await page.getByRole("button", { name: "Queue native run" }).click();
  await expect(page.getByText("PAUSED", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Resume", exact: true }).click();
  await expect(page.getByText("SUCCEEDED", { exact: true })).toBeVisible();
  await expect(page.locator("pre")).toContainText('"last_stage": "render"');
  await page.getByText("Attempt history", { exact: true }).click();
  await page.getByRole("button", { name: /^run ·/ }).click();
  await expect(page.getByText(/· PAUSED$/)).toBeVisible();
  await expect(page.getByRole("listitem").filter({ hasText: "run.end" })).toBeVisible();
  await page.getByRole("button", { name: "Verify", exact: true }).click();
  await expect(page.getByRole("heading", { name: "verify ·" }).getByRole("status")).toHaveText("SUCCEEDED");
});

test("resume inline CT options and compare the field with direct options", async ({ page, request }) => {
  const fixture = process.env.STUDIO_ENGINE_FIXTURE!;
  const { name } = await register(request, join(fixture, "ct.npy"));
  await page.goto("/engine");
  await page.getByLabel("Revision 1").selectOption({ label: name + " · v1" });
  await page.getByText("Inline CT options", { exact: true }).click();
  await page.getByRole("button", { name: "Load inline CT example" }).click();
  const { schema, ...options } = JSON.parse(await page.getByLabel("Recipe JSON").inputValue());
  expect(schema).toBe("sprezzatura-inline-v1");
  const output = join(fixture, randomUUID());
  const words = Object.entries(options).flatMap(([key, value]) => ["--" + key, String(value)]);
  execFileSync(process.env.STUDIO_TEST_ENGINE!, ["field", ...words, "--output", output], { cwd: fixture });
  await page.getByLabel("Absolute iteration").fill("0");
  await page.getByRole("button", { name: "Queue native run" }).click();
  await expect(page.getByRole("heading").getByRole("status")).toHaveText("PAUSED");
  await page.getByLabel("Stop after stage").selectOption("field");
  const submitted = page.waitForResponse((r) => r.request().method() === "POST" && r.url().includes("/engine/runs/"));
  await page.getByRole("button", { name: "Resume", exact: true }).click();
  const response = await submitted;
  expect(response.status()).toBe(202);
  await expect(page.getByRole("heading").getByRole("status")).toHaveText("SUCCEEDED");
  const field = await request.get(response.url() + "/products/field.npy", { headers: { "X-Studio-User": "dev" } });
  expect(field.status()).toBe(200);
  expect(await field.body()).toEqual(readFileSync(join(output, "field/data/field.npy")));
  const download = page.getByRole("button", { name: "field.npy", exact: true });
  const saved = page.waitForEvent("download");
  await download.click();
  const downloaded = await saved;
  expect(readFileSync(await downloaded.path())).toEqual(await field.body());
  await page.route("**/products/field.npy", (route) =>
    route.fulfill({ status: 206, headers: { ...field.headers(), "content-length": "7" }, body: "partial" }),
  );
  await download.click();
  await expect(page.getByText(/Download is incomplete/)).toBeVisible();
  await page.route("**/products/field.npy", (route) =>
    route.fulfill({ response: field, body: Buffer.alloc(Number(field.headers()["content-length"])) }),
  );
  await download.click();
  await expect(page.getByText(/Downloaded bytes do not match/)).toBeVisible();
});

type PilotCase = {
  operation: string;
  inputs: string[];
  recipe: object;
  source?: object;
  iterations?: number;
  keep_sweeps?: number;
  status: string;
  hashes: Record<string, string>;
};

test("compare all eight Web starts with direct CPU products", async ({ page, request }) => {
  test.setTimeout(360_000);
  const fixture = process.env.STUDIO_ENGINE_FIXTURE!;
  const cases: PilotCase[] = JSON.parse(readFileSync(process.env.STUDIO_PILOT_CASES!, "utf8"));
  expect(new Set(cases.map((item) => item.operation)).size).toBe(8);
  const revisions = new Map<string, string>();
  for (const file of new Set(cases.flatMap((item) => item.inputs))) {
    const folder =
      file === "ct.npy" ? fixture : join(fixture, "run", file === "field.npy" ? "field" : "prepare", "data");
    const { name } = await register(request, join(folder, file));
    revisions.set(file, name + " · v1");
  }
  for (const item of cases) {
    await test.step(item.operation, async () => {
      await page.goto("/engine");
      await page.getByLabel("Operation", { exact: true }).selectOption(item.operation);
      for (const [index, file] of item.inputs.entries()) {
        if (index) await page.getByRole("button", { name: "Add input", exact: true }).click();
        await page.getByLabel("Filename " + (index + 1)).fill(file);
        await page.getByLabel("Revision " + (index + 1)).selectOption({ label: revisions.get(file)! });
      }
      await page.getByLabel("Recipe JSON").fill(JSON.stringify(item.recipe));
      if (item.source) await page.getByLabel("source.json", { exact: true }).fill(JSON.stringify(item.source));
      if (item.iterations !== undefined) await page.getByLabel("Absolute iteration").fill(String(item.iterations));
      if (item.keep_sweeps !== undefined) await page.getByLabel("Latest sweep fields").fill(String(item.keep_sweeps));
      const submitted = page.waitForResponse(
        (r) => r.request().method() === "POST" && r.url().endsWith("/engine/runs"),
      );
      await page.getByRole("button", { name: "Queue native run" }).click();
      const response = await submitted;
      expect(response.status()).toBe(202);
      await expect(page.getByRole("heading").getByRole("status")).toHaveText(item.status, { timeout: 15000 });
      const project = new URL(response.url()).pathname.split("/").at(-3)!;
      const key = createHash("sha256").update(project).digest("hex");
      const product = join(
        process.env.STUDIO_DATA_ROOT!,
        "engine",
        key,
        (await response.json()).run_id,
        "work",
        "product",
      );
      const files = readdirSync(product, { recursive: true }).filter((path) => /\.(npy|obj|bin|tif|rows)$/.test(path));
      expect(files.sort()).toEqual(Object.keys(item.hashes).sort());
      for (const [path, sha] of Object.entries(item.hashes)) {
        expect(
          createHash("sha256")
            .update(readFileSync(join(product, path)))
            .digest("hex"),
          path,
        ).toBe(sha);
      }
    });
  }
});
