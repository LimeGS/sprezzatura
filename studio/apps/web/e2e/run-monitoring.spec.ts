import { expect, test, type Page } from "@playwright/test";
import { installReferenceApi, runs } from "./fixtures/reference-ui";

async function setup(page: Page, unavailable = false) {
  await installReferenceApi(page, "runs");
  const run = {
    ...runs[0],
    name: "483A-TestRun",
    state: "RUNNING",
    execution_state: "RUNNING",
    publication_state: "PENDING",
    physical_review: "UNVALIDATED",
    allowed_actions: ["stop"],
    frozen_request: {},
    attempts: [1, 2].map((n) => ({
      id: `attempt-${n}`,
      attempt_no: n,
      state: n === 2 ? "RUNNING" : "EXITED",
      action: "start",
      compiled: { argv: ["winding-field", "run"] },
      observation: {},
    })),
    actions: [],
  };
  await page.route("**/v1/projects/reference-project/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith("/runs/run-0") || url.pathname.endsWith("/state")) return route.fulfill({ json: run });
    if (url.pathname.endsWith("/monitoring")) {
      if (unavailable)
        return route.fulfill({ status: 503, json: { error: { message: "Monitor temporarily unavailable" } } });
      const historical = url.searchParams.get("attempt_id") === "attempt-1";
      return route.fulfill({
        json: {
          generated_at: Date.now() / 1000,
          attempt_id: historical ? "attempt-1" : "attempt-2",
          activity: historical ? "Failed" : "Field calculation",
          inputs: { lasagna: "imported", fibres: "imported" },
          timing: { elapsed_seconds: 240, attempt_seconds: 180, queue_seconds: 60 },
          heartbeat: { age_seconds: 2, stale: false },
          last_progress_at: Date.now() / 1000 - 10,
          resources: {
            rss_bytes: 1073741824,
            cpu_percent: 150,
            disk_free_bytes: 8589934592,
            process_metrics_available: true,
          },
          warnings: [],
          diagnostics: [],
          stages: [
            {
              id: "prepare",
              label: "CT & prediction preparation",
              state: "complete",
              seconds: 12,
              mode: "calculated",
              counters: {},
              detail: "Lasagna reused from imported input",
            },
            {
              id: "fibres",
              label: "Fibres",
              state: "complete",
              seconds: 10,
              mode: "imported",
              counters: {},
              detail: "Reused imported AFV; no fibre inference.",
            },
            {
              id: "field",
              label: "Field calculation",
              state: historical ? "interrupted" : "running",
              seconds: 158,
              mode: "calculated",
              counters: { blocks_in_sweep: 3, blocks_per_sweep: 8, completed_sweeps: 1 },
              checkpoint: { file: "field/CHECKPOINT.json", verified: false, note: "Resumability is not verified." },
              detail: "Solver work",
            },
          ],
        },
      });
    }
    if (url.pathname.endsWith("/logs"))
      return route.fulfill({
        json: {
          data:
            url.searchParams.get("attempt_id") === "attempt-1"
              ? "OLD ATTEMPT FAILURE"
              : "FIELD block 3 complete\nWARNING diagnostic",
          offset: 100,
          next_offset: 180,
          size: 180,
          ordering: "grouped-by-stream",
        },
      });
    if (url.pathname.endsWith("/events")) {
      return route.fulfill(
        route.request().headers().accept === "text/event-stream"
          ? { contentType: "text/event-stream", body: ": keepalive\n\n" }
          : { json: { events: [], run_id: "run-0" } },
      );
    }
    if (url.pathname.endsWith("/artifacts")) return route.fulfill({ json: { artifacts: [] } });
    return route.fallback();
  });
}

test("monitor shows actual stage, reuse, counters, timings and resources", async ({ page }) => {
  await setup(page);
  await page.goto("/runs/run-0");
  await expect(page.getByRole("heading", { name: "Run monitor", exact: true })).toBeVisible();
  const overview = page.getByRole("region", { name: "Run overview" });
  await expect(overview).toBeVisible();
  await expect(overview.getByText("Run elapsed", { exact: true })).toBeVisible();
  await expect(overview.getByRole("button", { name: /CT & prediction preparation.*complete.*12s/i })).toBeVisible();
  await expect(overview.getByRole("button", { name: /Fibres.*complete.*10s.*Imported input/i })).toBeVisible();
  await expect(overview.getByRole("button", { name: /Field calculation.*running.*2m/i })).toBeVisible();
  await expect(page.getByRole("progressbar", { name: "Blocks in current sweep" })).toHaveAttribute(
    "aria-valuenow",
    "3",
  );
  await expect(page.getByRole("region", { name: "Selected stage" })).toContainText("5 remaining");
  await expect(page.getByText("Lasagna reused from imported input", { exact: true })).toBeVisible();
  await expect(page.getByText("Fibres imported", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: /^Resources/ }).click();
  await expect(page.getByText("Process-group RAM", { exact: true })).toBeVisible();
  await page.getByText("Stage details", { exact: true }).click();
  await expect(page.getByText("Queue time", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: /Fibres.*complete/i }).click();
  await expect(page.getByText("Reused imported AFV; no fibre inference.", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Stop run", exact: true })).toBeEnabled();
});

const meshRequested = [-510, -255, 0].map((phi) => ({ phi, w: phi }));

async function serveMesh(page: Page, mesh: Record<string, unknown>) {
  await page.route("**/v1/projects/reference-project/runs/run-0/monitoring*", (route) =>
    route.fulfill({
      json: {
        generated_at: Date.now() / 1000,
        attempt_id: "attempt-2",
        activity: "Mesh extraction",
        inputs: { lasagna: "not required", fibres: "not required" },
        timing: { elapsed_seconds: 500, attempt_seconds: 420, queue_seconds: 5 },
        heartbeat: { age_seconds: 2, stale: false },
        last_progress_at: Date.now() / 1000 - 8,
        resources: {},
        warnings: [],
        diagnostics: [],
        stages: [
          {
            id: "operation",
            label: "Mesh extraction",
            state: mesh.finished ? "complete" : "running",
            seconds: 400,
            mode: "calculated",
            counters: {},
            detail: "Extraction advances tile by tile.",
            mesh_monitor: mesh,
          },
        ],
      },
    }),
  );
}

test("mesh monitor shows tile progress, ETA and the frozen requested levels", async ({ page }) => {
  await setup(page);
  await serveMesh(page, {
    phase: "Extracting tiles",
    unit: "tiles",
    completed: 18,
    total: 32,
    rate_per_second: 0.0625,
    eta_seconds: 280,
    last_progress_at: null,
    finished: false,
    sheet_step: 1,
    requested: meshRequested,
    levels: null,
  });
  await page.goto("/runs/run-0");
  const bar = page.getByRole("progressbar", { name: "Field blocks processed" });
  await expect(bar).toHaveAttribute("aria-valuenow", "18");
  await expect(bar).toHaveAttribute("aria-valuemax", "32");
  await expect(page.getByText("18 / 32 · 56%", { exact: true })).toBeVisible();
  await expect(page.getByText(/about 4m 40s remaining/)).toBeVisible();
  await expect(page.getByText(/3\.8 tiles\/min/)).toBeVisible();
  await expect(page.getByText(/Requested · 3 layer surfaces · W -510 … W 0/)).toBeVisible();
  await expect(page.getByRole("listitem").filter({ hasText: "φ -255" })).toHaveCount(1);
});

test("finished mesh monitor reports completion and lists empty meshes", async ({ page }) => {
  await setup(page);
  await serveMesh(page, {
    phase: "Finished",
    unit: "tiles",
    completed: 32,
    total: 32,
    rate_per_second: null,
    eta_seconds: null,
    last_progress_at: null,
    finished: true,
    sheet_step: 1,
    requested: meshRequested,
    levels: [
      { level: -510, faces: 24, vertices: 18, components: 3, empty: false },
      { level: 0, faces: 0, vertices: 0, components: 0, empty: true },
    ],
  });
  await page.goto("/runs/run-0");
  await expect(page.getByRole("progressbar", { name: "Field blocks processed" })).toHaveAttribute(
    "aria-valuenow",
    "32",
  );
  await expect(page.getByText(/^Finished/)).toBeVisible();
  await expect(page.getByText("Result per mesh · 1 empty", { exact: true })).toBeVisible();
});

test("saved cache warning can be dismissed without hiding heartbeat warnings or later attempts", async ({ page }) => {
  await setup(page);
  let attempt = "attempt-2",
    polls = 0;
  const warning = "disk cache entry outside its root: /cache/encoded/previous.blob";
  await page.route("**/monitoring*", (route) => {
    polls++;
    return route.fulfill({
      json: {
        generated_at: Date.now() / 1000,
        attempt_id: attempt,
        activity: "Field calculation",
        inputs: { lasagna: "imported", fibres: "imported" },
        timing: { elapsed_seconds: 1000 },
        heartbeat: { age_seconds: 200, stale: true },
        last_progress_at: null,
        resources: {},
        warnings: [warning, "Worker heartbeat overdue or not received."],
        diagnostics: [],
        stages: [{ id: "field", label: "Field calculation", state: "running", counters: {} }],
      },
    });
  });
  await page.goto("/runs/run-0");
  await expect(page.getByText(warning, { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Dismiss saved cache error" }).click();
  await expect(page.getByText(warning, { exact: true })).toHaveCount(0);
  await expect(page.getByText("Worker heartbeat overdue or not received.", { exact: true })).toBeVisible();
  await expect.poll(() => polls).toBeGreaterThan(1);
  await expect(page.getByText(warning, { exact: true })).toHaveCount(0);
  attempt = "attempt-3";
  await expect(page.getByText(warning, { exact: true })).toBeVisible();
});

test("logs support history, bounded tail, search and pause without mutation", async ({ page }) => {
  await setup(page);
  const mutations: string[] = [];
  page.on("request", (r) => {
    if (r.method() !== "GET") mutations.push(r.url());
  });
  await page.goto("/runs/run-0");
  await expect(page.getByRole("log", { name: "Worker output" })).toContainText("FIELD block 3");
  await page.getByRole("textbox", { name: "Search output" }).fill("WARNING");
  await expect(page.getByRole("log", { name: "Worker output" })).not.toContainText("FIELD block 3");
  await page.getByRole("button", { name: "Pause output" }).click();
  await expect(page.getByRole("button", { name: "Follow output" })).toBeVisible();
  await page.getByRole("textbox", { name: "Search output" }).fill("");
  await page.getByText("Run history & retained checkpoints", { exact: true }).click();
  await page.getByRole("combobox", { name: "Monitor attempt" }).selectOption("attempt-1");
  await expect(page.getByRole("log", { name: "Worker output" })).toContainText("OLD ATTEMPT FAILURE");
  expect(mutations).toEqual([]);
});

test("missing monitoring is explicit and mobile does not overflow", async ({ page }) => {
  await setup(page, true);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/runs/run-0");
  await expect(page.getByText("Monitor temporarily unavailable", { exact: false })).toBeVisible();
  await expect(page.getByRole("log", { name: "Worker output" })).toContainText("FIELD block 3");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("following output reaches the latest line in a large initial tail", async ({ page }) => {
  await setup(page);
  await page.route("**/logs?**", (route) =>
    route.fulfill({
      json: {
        data: Array.from({ length: 300 }, (_, i) => `Line ${i}`).join("\n"),
        offset: 0,
        next_offset: 3000,
      },
    }),
  );
  await page.goto("/runs/run-0");
  const output = page.getByRole("log", { name: "Worker output" });
  await expect(output).toContainText("Line 299");
  await expect.poll(() => output.evaluate((e) => e.scrollHeight - e.clientHeight - e.scrollTop)).toBeLessThan(5);
});

test("reference layout groups activity into keyboard-accessible tabs and keeps independent results visible", async ({
  page,
}) => {
  await setup(page);
  await page.goto("/runs/run-0");
  await expect(page.getByRole("heading", { name: "Results & validation", exact: true })).toBeVisible();
  const logsTab = page.getByRole("tab", { name: "Logs", exact: true });
  await expect(logsTab).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("button", { name: /^Resources/ })).toHaveAttribute("aria-expanded", "false");
  await logsTab.focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: /^Events/ })).toHaveAttribute("aria-selected", "true");
  await page.getByRole("tab", { name: /^Attempts/ }).click();
  await expect(page.getByRole("tabpanel")).toContainText("#2");
  await page.getByRole("tab", { name: "Configuration", exact: true }).click();
  await expect(page.getByRole("button", { name: "View raw request", exact: true })).toBeVisible();
  await page.getByRole("tab", { name: "Logs", exact: true }).click();
  await expect(page.getByRole("log", { name: "Worker output" })).toContainText("FIELD block 3");
});

test("results retain local nonconvergence alongside verified global convergence", async ({ page }) => {
  await setup(page);
  await page.route("**/v1/projects/reference-project/runs/run-0", (route) =>
    route.fulfill({
      json: {
        ...runs[0],
        state: "COMPLETED",
        execution_state: "COMPLETE",
        numerical_state: "NOT_CONVERGED",
        physical_review: "UNVALIDATED",
        publication_state: "PUBLISHED",
        allowed_actions: [],
        attempts: [],
        actions: [],
        latest_attempt: {
          id: "attempt-2",
          observation: {
            progress: {
              field: {
                local_solves_converged: false,
                global_converged: true,
                nonconverged_solves: 4,
              },
            },
          },
        },
      },
    }),
  );
  await page.goto("/runs/run-0");
  const local = page.locator("dl > div").filter({ has: page.locator("dt", { hasText: "Local solves" }) });
  const global = page.locator("dl > div").filter({ has: page.locator("dt", { hasText: "Global equations" }) });
  await expect(local).toContainText("Not converged", { timeout: 5000 });
  await expect(global).toContainText("Converged");
});

test("a complete but stale counter is not labeled as a completed stage or a proven stall", async ({
  page,
}, testInfo) => {
  await setup(page);
  await page.setViewportSize({ width: 1504, height: 1046 });
  await page.route("**/monitoring*", (route) =>
    route.fulfill({
      json: {
        generated_at: Date.now() / 1000,
        attempt_id: "attempt-2",
        activity: "CT & prediction preparation",
        inputs: { lasagna: "imported", fibres: "imported" },
        timing: { elapsed_seconds: 7620, attempt_seconds: null, queue_seconds: null },
        heartbeat: { age_seconds: 4, stale: false },
        last_progress_at: Date.now() / 1000 - 1401,
        resources: {},
        warnings: [],
        diagnostics: [],
        stages: [
          {
            id: "prepare",
            label: "CT & prediction preparation",
            state: "running",
            mode: "calculated",
            seconds: 7620,
            counters: { tiles_completed: 19321, tiles_total: 19321 },
            detail: "Preparation",
          },
          {
            id: "fibres",
            label: "Fibres",
            state: "pending",
            mode: "imported",
            seconds: null,
            counters: {},
            detail: "Imported input",
          },
          {
            id: "field",
            label: "Field calculation",
            state: "pending",
            mode: "calculated",
            seconds: null,
            counters: {},
            detail: "Field calculation pending",
          },
        ],
      },
    }),
  );
  await page.goto("/runs/run-0");
  await expect(
    page.getByText("Phase counter complete. Stage completion is not confirmed.", { exact: true }),
  ).toBeVisible();
  await expect(page.getByRole("status")).toContainText("No progress update for");
  await expect(page.getByRole("status")).toContainText("does not confirm progress or establish a stall");
  await expect(page.getByRole("progressbar", { name: "Completed tiles" })).toHaveAttribute("aria-valuenow", "19321");
  await expect(page.getByRole("button", { name: /^Resources/ })).toContainText("Telemetry unavailable");
  await page.screenshot({ path: testInfo.outputPath("reference-desktop.png"), fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: testInfo.outputPath("reference-mobile.png"), fullPage: true });
});

test("a newly reported stage does not inherit the previous stage stale-progress warning", async ({ page }) => {
  await setup(page);
  await page.route("**/monitoring*", (route) =>
    route.fulfill({
      json: {
        generated_at: Date.now() / 1000,
        attempt_id: "attempt-2",
        activity: "Fibres",
        inputs: { lasagna: "imported", fibres: "imported" },
        timing: { elapsed_seconds: 9000, attempt_seconds: null, queue_seconds: null },
        heartbeat: { age_seconds: 2, stale: false },
        last_progress_at: Date.now() / 1000 - 3600,
        resources: {},
        warnings: [
          "No progress metadata update for over 5 minutes. Quiet computation is not proof of a stall; inspect resources and logs.",
        ],
        diagnostics: [],
        stages: [
          {
            id: "fibres",
            label: "Fibres",
            state: "running",
            mode: "imported",
            seconds: 30,
            counters: {},
            detail: "Import validation",
          },
        ],
      },
    }),
  );
  await page.goto("/runs/run-0");
  await expect(page.getByText("Current step", { exact: true })).toBeVisible();
  await expect(page.getByRole("status")).toHaveCount(0, { timeout: 5000 });
});
