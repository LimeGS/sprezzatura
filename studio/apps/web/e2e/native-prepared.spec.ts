import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

test("prepared NPY binds native arrays as revisions and clears them for Python", async ({ page }) => {
  await installReferenceApi(page, "full");
  const names = ["config", "target", "weights", "observed", "fixed", "constraints"];
  const operation_id = "wf.prepared_build";
  const id = "prepared.build.npy";
  const properties = {
    ...Object.fromEntries(names.map((name) => [name, { type: "string" }])),
    engine: { type: "string", enum: ["python", "native"], default: "python" },
    device: { type: "string", default: "auto" },
    native_iterations: { type: "integer" },
    native_spill_rows: { type: "boolean", default: false },
  };
  const recipe = {
    id,
    operation_id,
    title: "Prepared NPY",
    category: "prepared",
    runtime_requirements: {},
    defaults: {},
    notes: [],
    parameters: { type: "object", properties, required: ["config", "output"] },
  };
  const operation = {
    operation_id,
    parameters: Object.fromEntries(names.map((name) => [name, { value_kind: name === "config" ? "path" : "string" }])),
  };
  await page.route("**/recipes", (route) => route.fulfill({ json: { recipes: [recipe] } }));
  await page.route("**/operations", (route) => route.fulfill({ json: { operations: [operation] } }));
  const requests: unknown[] = [];
  await page.route("**/plans", (route) => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({ status: 422, json: { message: "Check submitted payload" } });
  });
  await page.goto("/plan?recipe=" + id);
  const engine = page.getByLabel(/^engine/);
  const submit = page.getByRole("button", { name: "Preflight plan" });
  await page.getByLabel(/^config \*/).selectOption("revision-0");
  await engine.selectOption("native");
  await expect(submit).toBeDisabled({ timeout: 1500 });
  await page.getByLabel(/^native_iterations/).fill("3");
  for (const [i, name] of names.slice(1, 4).entries()) {
    await page.getByLabel(new RegExp("^" + name + " \\*")).selectOption("revision-" + (i + 1));
  }
  await expect(submit).toBeEnabled();
  await page.getByLabel(/^fixed/).selectOption("revision-4");
  await page.getByLabel(/^constraints/).selectOption("revision-5");
  await submit.click();
  await expect.poll(() => requests.length).toBe(1);
  expect(requests[0]).toEqual({
    recipe_id: id,
    parameters: { engine: "native", native_iterations: 3, native_spill_rows: false },
    input_revisions: Object.fromEntries(names.map((name, i) => [name, "revision-" + i])),
  });
  await engine.selectOption("python");
  await submit.click();
  await expect.poll(() => requests.length).toBe(2);
  expect(requests[1]).toEqual({
    recipe_id: id,
    parameters: { engine: "python", device: "auto" },
    input_revisions: { config: "revision-0" },
  });
});
