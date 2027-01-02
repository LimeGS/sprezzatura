import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";
import type { Operation, Plan, Recipe } from "../src/api/types";

const recipe: Recipe = {
  id: "ct.demo.classical",
  title: "Offline demo",
  operation_id: "ct.demo",
  category: "demo",
  description: "Synthetic offline workflow",
  terminal: "field",
  parameters: { type: "object", properties: {} },
  defaults: {},
  runtime_requirements: {},
  compatibility_rules: [],
  notes: [],
};
const operation: Operation = {
  operation_id: "ct.demo",
  cli_path: ["demo"],
  classification: "scientific",
  description: null,
  parameters: {},
};
const plan: Plan = {
  id: "http-plan",
  project_id: "reference-project",
  state: "READY",
  recipe_id: recipe.id,
  operation_id: operation.operation_id,
  recipe_revision_id: "recipe-revision",
  recipe_revision: 1,
  request_digest: "request-digest",
  contract_digest: "contract-digest",
  input_revisions: {},
  resolved_inputs: {},
  preflight: { ok: true, errors: [], warnings: [], runtime_requirements: {} },
  workspace_policy: "managed",
  preview: null,
  reservation_estimate_bytes: null,
  expires_at: "2099-01-01T00:00:00Z",
  created_by: "dev",
  created_at: "2026-11-11T00:00:00Z",
};

for (const workflow of [
  { name: "Simple", path: "/simple", heading: "Workflow builder", preflight: "Run preflight" },
  {
    name: "Expert",
    path: "/plan?recipe=ct.demo.classical",
    heading: "Build a durable execution plan",
    preflight: "Preflight plan",
  },
]) {
  test(`${workflow.name} works on non-secure HTTP and preserves idempotency across retries`, async ({ page }) => {
    // A non-loopback HTTP origin reproduces the deployed browser API restrictions.
    await page.route("http://studio.test/**", async (route) => {
      const url = new URL(route.request().url());
      const response = await route.fetch({ url: "http://127.0.0.1:5173" + url.pathname + url.search });
      await route.fulfill({ response });
    });
    await installReferenceApi(page, "full");
    await page.route("**/recipes", (route) => route.fulfill({ json: { recipes: [recipe] } }));
    await page.route("**/operations", (route) => route.fulfill({ json: { operations: [operation] } }));
    await page.route("**/plans", (route) => route.fulfill({ json: plan }));
    await page.route("**/runs", (route) => route.fulfill({ status: 503, json: { message: "Retry the same request" } }));
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto("http://studio.test" + workflow.path);
    expect(
      await page.evaluate(() => ({
        secure: isSecureContext,
        uuid: typeof crypto.randomUUID,
        random: typeof crypto.getRandomValues,
      })),
    ).toEqual({ secure: false, uuid: "undefined", random: "function" });
    await expect(page.getByRole("heading", { name: workflow.heading, exact: true })).toBeVisible({ timeout: 5000 });
    if (workflow.name === "Simple") await page.getByRole("radio", { name: "Offline demo", exact: true }).click();
    const preflight = page.getByRole("button", { name: workflow.preflight, exact: true });
    await preflight.click();
    const start = page.getByRole("button", { name: "Start run", exact: true });
    const keys: string[] = [];
    for (let attempt = 0; attempt < 3; attempt++) {
      if (attempt === 2) await preflight.click();
      const sent = page.waitForRequest((r) => r.method() === "POST" && new URL(r.url()).pathname.endsWith("/runs"));
      await start.click();
      keys.push((await sent).headers()["idempotency-key"]);
      await expect(start).toBeEnabled();
    }
    expect(keys.every((key) => typeof key === "string" && key.length >= 32)).toBe(true);
    expect(keys[1]).toBe(keys[0]);
    expect(keys[2]).not.toBe(keys[0]);
    expect(errors).toEqual([]);
  });
}
