import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

const sourceRunId = "a".repeat(32);
const flatRunId = "b".repeat(32);

const sourceRun = {
  run_id: sourceRunId,
  attempt_id: "c".repeat(32),
  operation: "run",
  command: "run",
  status: "SUCCEEDED",
  binary_sha256: "d".repeat(64),
  products: { "mesh.obj": "e".repeat(64), "data~mesh.obj": "f".repeat(64) },
  result: { last_stage: "mesh" },
};
const flatRun = {
  run_id: flatRunId,
  attempt_id: "1".repeat(32),
  operation: "run",
  command: "run",
  status: "QUEUED",
  binary_sha256: "d".repeat(64),
  products: {},
  result: null,
};

test.describe("Mesh flattener (native C++)", () => {
  test.setTimeout(30_000);
  test.use({ viewport: { width: 1280, height: 900 } });

  test("flattens a finished C++ engine run product and shows NativeRunMonitor", async ({ page }) => {
    await installReferenceApi(page, "assets", "operator");
    const posts: { body: Record<string, unknown>; key: string | undefined }[] = [];

    await page.route("**/v1/operations", (route) =>
      route.fulfill({
        json: {
          operations: [{ invocation: "run", resume: true }],
          native_operations: [{ invocation: "run", resume: true }],
        },
      }),
    );
    await page.route("**/v1/capabilities", (route) =>
      route.fulfill({
        json: {
          engine: { cudss_authorized: false, surface_cuda_authorized: false, surface_cuda_probe_matches: false },
        },
      }),
    );
    await page.route("**/v1/projects/*/engine/runs*", (route) =>
      route.fulfill({ json: { runs: [sourceRun], next_cursor: null } }),
    );
    await page.route(`**/v1/projects/*/engine/runs/${sourceRunId}`, (route) => route.fulfill({ json: sourceRun }));
    await page.route(`**/v1/projects/*/engine/runs/${flatRunId}`, (route) => route.fulfill({ json: flatRun }));
    await page.route(`**/v1/projects/*/engine/runs/${flatRunId}/attempts/*/report`, (route) =>
      route.fulfill({ json: { terminal: false, elapsed_s: 1, stages: [], warnings: [], errors: [] } }),
    );
    await page.route(`**/v1/projects/*/engine/runs/${flatRunId}/attempts/*/events*`, (route) =>
      route.fulfill({ json: { terminal: false, events: [], next_cursor: null } }),
    );
    await page.route("**/v1/projects/*/mesh-flatten", (route) => {
      posts.push({ body: route.request().postDataJSON(), key: route.request().headers()["idempotency-key"] });
      return route.fulfill({ status: 202, json: flatRun });
    });

    await page.goto("/mesh-flattener");
    const nav = page.getByRole("navigation", { name: "Workspace" });
    await expect(nav.getByRole("link", { name: "Mesh flattener" })).toHaveAttribute("aria-current", "page");
    const launch = page.getByRole("button", { name: "Start flattening", exact: true });
    await expect(launch).toBeDisabled();

    await page.getByLabel("C++ engine run", { exact: true }).selectOption(sourceRunId);
    await expect(page.getByLabel("OBJ product", { exact: true })).toHaveValue("mesh.obj");
    await page.getByLabel("Flattening algorithm", { exact: true }).selectOption("lscm");
    await page.getByLabel("Pixel pitch", { exact: true }).fill("12.5");
    await expect(launch).toBeEnabled();
    await launch.click();

    await expect(page.getByRole("region", { name: "Submitted flattening" })).toBeVisible();
    await expect(page.getByRole("status").filter({ hasText: "QUEUED" })).toBeVisible();
    expect(posts).toHaveLength(1);
    expect(posts[0].key).toBeTruthy();
    expect(posts[0].body).toEqual({
      run_id: sourceRunId,
      product: "mesh.obj",
      flattening: "lscm",
      pitch_um: 12.5,
      frame: "native/mesh",
    });
  });

  test("linked engine run selects product and disables unauthorized cuda-slim", async ({ page }) => {
    await installReferenceApi(page, "assets", "operator");
    await page.route("**/v1/operations", (route) =>
      route.fulfill({ json: { operations: [{ invocation: "run", resume: true }] } }),
    );
    await page.route("**/v1/capabilities", (route) =>
      route.fulfill({
        json: {
          engine: { cudss_authorized: false, surface_cuda_authorized: false, surface_cuda_probe_matches: false },
        },
      }),
    );
    await page.route("**/v1/projects/*/engine/runs*", (route) =>
      route.fulfill({ json: { runs: [sourceRun], next_cursor: null } }),
    );
    await page.route(`**/v1/projects/*/engine/runs/${sourceRunId}`, (route) => route.fulfill({ json: sourceRun }));
    await page.goto(`/mesh-flattener?run=${sourceRunId}`);
    await expect(page.getByLabel("C++ engine run", { exact: true })).toHaveValue(sourceRunId);
    await expect(
      page.getByLabel("Flattening algorithm", { exact: true }).locator("option[value='cuda-slim']"),
    ).toBeDisabled();
    await expect(page.getByRole("button", { name: "Start flattening", exact: true })).toBeEnabled();
  });
});
