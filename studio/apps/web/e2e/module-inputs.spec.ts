import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

for (const patch of [true, false]) {
  test(`module plan keeps ${patch ? "identity hashes" : "compilers"} out of the revision picker`, async ({ page }) => {
    await installReferenceApi(page, "full");
    const id = patch ? "patch.continue" : "admin.tifxyz_build";
    const operation_id = patch ? "wf.patch_continue" : "wf.tifxyz_build";
    const paths = patch ? ["config", "mesh_bundle", "source_export"] : ["compiler", "host_compiler"];
    const properties = {
      ...Object.fromEntries(paths.map((name) => [name, { type: "string", readOnly: !patch }])),
      ...(patch
        ? { source_identity_sha256: { type: "string", pattern: "^[0-9a-f]{64}$" } }
        : { backend: { type: "string", enum: ["cpu", "cuda"], default: "cpu" } }),
    };
    const recipe = {
      id,
      operation_id,
      title: id,
      category: "module",
      runtime_requirements: {},
      defaults: {},
      notes: [],
      parameters: { type: "object", properties, required: patch ? Object.keys(properties) : ["backend"] },
    };
    const operation = {
      operation_id,
      parameters: Object.fromEntries(
        Object.keys(properties).map((name) => [name, { value_kind: name === "backend" ? "enum" : "path" }]),
      ),
    };
    await page.route("**/recipes", (route) => route.fulfill({ json: { recipes: [recipe] } }));
    await page.route("**/operations", (route) => route.fulfill({ json: { operations: [operation] } }));
    const requests: unknown[] = [];
    await page.route("**/plans", (route) => {
      requests.push(route.request().postDataJSON());
      return route.fulfill({ status: 422, json: { message: "Check submitted payload" } });
    });
    await page.goto("/plan?recipe=" + id);
    const digest = "d".repeat(64);
    if (patch) {
      for (const [i, name] of paths.entries()) {
        await page.getByLabel(new RegExp("^" + name)).selectOption("revision-" + i);
      }
      await page.getByLabel(/^source_identity_sha256/).fill(digest);
    } else {
      await page.getByLabel(/^backend/).selectOption("cuda");
      await expect(page.getByLabel(/^(host_)?compiler/)).toHaveCount(0);
    }
    await page.getByRole("button", { name: "Preflight plan" }).click();
    await expect.poll(() => requests.length).toBe(1);
    expect(requests[0]).toEqual({
      recipe_id: id,
      parameters: patch ? { source_identity_sha256: digest } : { backend: "cuda" },
      input_revisions: patch ? Object.fromEntries(paths.map((name, i) => [name, "revision-" + i])) : {},
    });
  });
}
