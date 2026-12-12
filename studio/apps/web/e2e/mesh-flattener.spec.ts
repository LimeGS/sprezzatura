import { expect, test } from "@playwright/test";
import { installReferenceApi, runs } from "./fixtures/reference-ui";

const finished = {
  ...runs[0],
  id: "mesh-done",
  name: "Extraction A",
  operation_id: "wf.prepared_mesh",
  state: "COMPLETED",
  execution_state: "COMPLETED",
  attempts: [],
};
const running = { ...finished, id: "mesh-running", name: "Extraction B", state: "RUNNING", execution_state: "RUNNING" };
const flatten = {
  ...runs[0],
  id: "flatten-job",
  name: "Extraction A · flatten",
  operation_id: "wf.export_sheets",
  state: "QUEUED",
  execution_state: "QUEUED",
  attempts: [],
};

test.describe("Mesh flattener", () => {
  test.setTimeout(30_000);
  test.use({ viewport: { width: 1280, height: 900 } });
  test("flattens a finished extraction as TIFXYZ, separate from the extractor", async ({ page }) => {
    await installReferenceApi(page, "assets", "operator");
    const posts: { body: Record<string, unknown>; key: string | undefined }[] = [];
    const queries: string[] = [];
    await page.route(
      (url) => url.pathname.endsWith("/runs"),
      (route) => {
        queries.push(new URL(route.request().url()).searchParams.get("operation_id") ?? "");
        return route.fulfill({ json: { runs: [finished, running], total: 2, next_cursor: null } });
      },
    );
    await page.route("**/v1/projects/*/runs/mesh-done/outputs", (route) =>
      route.fulfill({
        json: {
          run_id: finished.id,
          output_root: "",
          exists: true,
          sheets: [],
          truncated: false,
          meshes: [
            { path: "level-0000/mesh.obj", bytes: 10 },
            { path: "level-0001/mesh.obj", bytes: 10 },
          ],
        },
      }),
    );
    await page.route("**/v1/projects/*/mesh-flatten", (route) => {
      posts.push({ body: route.request().postDataJSON(), key: route.request().headers()["idempotency-key"] });
      return route.fulfill({ status: 202, json: flatten });
    });
    await page.route("**/v1/projects/*/runs/flatten-job", (route) => route.fulfill({ json: flatten }));
    await page.route("**/v1/projects/*/runs/flatten-job/monitoring*", (route) =>
      route.fulfill({ status: 404, json: {} }),
    );

    await page.goto("/mesh-flattener");
    const nav = page.getByRole("navigation", { name: "Workspace" });
    await expect(nav.getByRole("link", { name: "Mesh flattener" })).toHaveAttribute("aria-current", "page");
    await expect(nav.getByRole("link", { name: "Mesh extractor" })).not.toHaveAttribute("aria-current", "page");
    const launch = page.getByRole("button", { name: "Start flattening", exact: true });
    await expect(launch).toBeDisabled();
    const picker = page.getByLabel("Mesh extraction", { exact: true });
    await expect(picker.locator("option[value=mesh-running]")).toBeDisabled();
    expect(queries).toContain("wf.prepared_mesh");
    await picker.selectOption("mesh-done");
    await expect(page.getByText("2 OBJ", { exact: true })).toBeVisible();
    await expect(page.getByLabel(/Save as TIFXYZ/)).toBeChecked();
    await expect(page.getByLabel(/Save as TIFXYZ/)).toBeDisabled();
    // The CLI's default sheet route is preselected; the matrix lanes are experimental.
    await expect(page.getByLabel("Flattening algorithm")).toHaveValue("native");
    await expect(page.getByLabel("Flattening domain")).toBeDisabled();
    await page.getByLabel("Flattening algorithm").selectOption("lscm");
    await page.getByLabel("Flattening domain").selectOption("patches");
    await launch.click();
    await expect(page.getByRole("region", { name: "Submitted flattening" })).toBeVisible();
    expect(posts).toHaveLength(1);
    expect(posts[0].body).toEqual({ run_id: "mesh-done", solver: "lscm", scope: "patches" });
    expect(posts[0].key).toBeTruthy();
  });

  test("a linked extraction needs confirmed OBJ outputs before submitting native CUDA SLIM", async ({ page }) => {
    await installReferenceApi(page, "assets", "operator");
    await page.route(
      (url) => url.pathname.endsWith("/runs"),
      (route) => route.fulfill({ json: { runs: [finished], total: 1, next_cursor: null } }),
    );
    let release!: () => void;
    const ready = new Promise<void>((resolve) => {
      release = resolve;
    });
    await page.route("**/v1/projects/*/runs/mesh-done/outputs", async (route) => {
      await ready;
      await route.fulfill({
        json: {
          run_id: finished.id,
          output_root: "",
          exists: true,
          sheets: [],
          truncated: false,
          meshes: [{ path: "level-0000/mesh.obj", bytes: 10 }],
        },
      });
    });
    await page.route("**/v1/projects/*/mesh-flatten", (route) => route.fulfill({ status: 202, json: flatten }));
    await page.route("**/v1/projects/*/runs/flatten-job", (route) => route.fulfill({ json: flatten }));
    await page.route("**/v1/projects/*/runs/flatten-job/monitoring*", (route) =>
      route.fulfill({ status: 404, json: {} }),
    );
    await page.goto("/mesh-flattener?run=mesh-done");
    await expect(page.getByLabel("Mesh extraction", { exact: true })).toHaveValue("mesh-done");
    const launch = page.getByRole("button", { name: "Start flattening", exact: true });
    try {
      await expect(page.getByText("Checking extraction outputs…")).toBeVisible();
      await expect(launch).toBeDisabled();
    } finally {
      release();
    }
    await expect(launch).toBeEnabled();
    const submission = page.waitForRequest("**/v1/projects/*/mesh-flatten");
    await launch.click();
    expect((await submission).postDataJSON()).toEqual({ run_id: "mesh-done", solver: "native", scope: "sheet" });
    await expect(page.getByRole("region", { name: "Submitted flattening" })).toBeVisible();
  });
});
