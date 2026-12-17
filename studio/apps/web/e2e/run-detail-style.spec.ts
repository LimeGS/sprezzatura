import { expect, test } from "@playwright/test";
import { installReferenceApi, runs } from "./fixtures/reference-ui";
import type { FieldMonitor } from "../src/api/types";

function fieldMonitoring() {
  return {
    generated_at: Date.now() / 1000,
    attempt_id: "attempt-1",
    activity: "Field calculation",
    inputs: { lasagna: "imported", fibres: "imported" },
    timing: { elapsed_seconds: 1000 },
    heartbeat: { age_seconds: 1, stale: false },
    last_progress_at: null,
    resources: {},
    warnings: [],
    diagnostics: [],
    stages: [
      {
        id: "field",
        label: "Field calculation",
        state: "running",
        mode: "calculated",
        seconds: 100,
        detail: "Observed committed field work, including retained work.",
        counters: {},
        field_monitor: {
          phase: "catalog",
          phases: [
            { id: "catalog", label: "Pair catalog", state: "running", completed: 2, total: 4, unit: "curves" },
            {
              id: "initialization",
              label: "Field initialization",
              state: "pending",
              completed: null,
              total: null,
              unit: "blocks",
            },
            {
              id: "solve",
              label: "Field sweeps",
              state: "pending",
              completed: null,
              total: null,
              unit: "block solves",
            },
            {
              id: "verification",
              label: "Global verification",
              state: "pending",
              completed: null,
              total: null,
              unit: "checks",
            },
          ],
          last_pair_id: 9,
          sweep: null as number | null,
          sweeps: 4,
          blocks_per_sweep: null as number | null,
          latest_solver: {} as Record<string, number>,
          verification: { global_converged: null as boolean | null, residual_l2: null, rhs_l2: null },
          rate_per_second: null as number | null,
          eta_seconds: null as number | null,
          last_progress_at: null,
          updated_at: Date.now() / 1000,
        },
      },
    ],
  };
}

function finishedFieldMonitoring() {
  const data = fieldMonitoring(),
    field = data.stages[0].field_monitor;
  data.stages[0].state = "complete";
  field.phase = "verification";
  field.phases.forEach((p) => (p.state = "complete"));
  Object.assign(field, {
    result: {
      execution_finished: true,
      global_converged: false,
      ready: false,
      completed_sweeps: 4,
      sweep_budget: 4,
      completed_solves: 1024,
      blocks_per_sweep: 256,
      continuation: { available: true, budget: 4, max_total: 1048576 },
      specs: [
        { label: "Execution", value: "Completed successfully" },
        { label: "Global convergence", value: "Not reached" },
        { label: "Field readiness", value: "Not qualified for publication" },
        { label: "Relative residual", value: 0.35864852490356036 },
        { label: "Relative target (rtol)", value: 1e-6 },
        { label: "Residual L2", value: 761.9382288906617 },
        { label: "RHS L2", value: 2124.470549810695 },
        { label: "Absolute target (rtol × RHS L2)", value: 0.002124470549810695 },
        { label: "Fixed storage max error", value: 0 },
        { label: "Completed / target sweeps", value: "4 / 4" },
        { label: "Committed block solves", value: 1024 },
        { label: "Blocks per sweep", value: 256 },
        { label: "Grid shape (ZYX)", value: [214, 470, 470] },
        { label: "Stored field payload (bytes)", value: 347097917 },
        { label: "Grid spacing (XYZ, µm)", value: [172.4684008528785, 172.4684008528785, 172.3132394366197] },
        { label: "Grid origin (XYZ, µm)", value: [0, 0, 36711.36] },
        { label: "Grid nodes", value: 47272600 },
        { label: "Free nodes", value: 47272599 },
        { label: "Observed nodes", value: 14366252 },
        { label: "Precision", value: "float64" },
        { label: "Device", value: "cuda:0" },
        { label: "GPU", value: "NVIDIA GeForce GTX 1660" },
        { label: "Max iterations per block", value: 2000 },
        { label: "Chunk", value: 64 },
        { label: "Halo", value: 2 },
        { label: "Solver elapsed (s)", value: 2208.7676691779634 },
        { label: "Verification time (s)", value: null },
        { label: "Checkpoint SHA-256", value: "10839d9fb5cc08bd9d2278596cb73e2627c5d24805d47f5879e23554f2b7fc43" },
        { label: "Attempt duration (s)", value: 8118.548065900803 },
        { label: "Total elapsed including pauses (s)", value: 230950.45248293877 },
      ],
    },
  });
  return data;
}

function verifyingFieldMonitoring(now: number) {
  const data = fieldMonitoring(),
    stage = data.stages[0],
    f = stage.field_monitor;
  Object.assign(data, { generated_at: now });
  Object.assign(data.timing, { started_at: now - 3600, ended_at: null });
  Object.assign(stage, {
    counters: { sweep_max_update: 5.65725097580254 },
    progress_inherited: false,
    checkpoint: { file: "field/CHECKPOINT.json", updated_at: now - 1116, verified: false, note: "Observed checkpoint" },
  });
  f.phase = "verification";
  f.sweep = 8;
  f.sweeps = 8;
  f.blocks_per_sweep = 256;
  f.phases.forEach((p) => (p.state = p.id === "verification" ? "running" : "complete"));
  Object.assign(f.phases[2], { completed: 2048, total: 2048 });
  return data;
}

function sweepHistoryMonitoring() {
  const data = fieldMonitoring(),
    field = data.stages[0].field_monitor;
  field.phase = "solve";
  field.sweep = 5;
  field.sweeps = 8;
  field.blocks_per_sweep = 256;
  field.phases.forEach(
    (p) => (p.state = p.id === "solve" ? "running" : p.id === "verification" ? "pending" : "complete"),
  );
  Object.assign(field.phases[2], { completed: 1030, total: 2048 });
  const history = {
    checkpoint_sha256: "c".repeat(64),
    sweep_budget: 8,
    blocks_per_sweep: 256,
    completed_sweeps: 4,
    omitted_sweeps: 0,
    rows: [75.71066064386939, 19.949889342919917, 13.539525009887768, 10.520523225122488].map((value, i) => ({
      sweep: i + 1,
      cores: 256,
      max_core_update: value,
      verification:
        i === 3
          ? {
              relative_residual: 0.35864852490356036,
              residual_l2: 761.9382288906617,
              rhs_l2: 2124.470549810695,
              rtol: 1e-6,
              global_converged: false,
              checkpoint_sha256: "a".repeat(64),
              sweep_budget: 4,
              attempt_id: "older-attempt",
              attempt_no: 8,
              observed_at: 1794921067,
            }
          : null,
    })),
  };
  return {
    ...data,
    stages: [
      { ...data.stages[0], field_monitor: { ...field, sweep_history: history as FieldMonitor["sweep_history"] } },
    ],
  };
}

test("completed sweep history appends saved changes and never fills unmeasured global residuals", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = sweepHistoryMonitoring(),
    field = data.stages[0].field_monitor;
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const history = page.getByRole("region", { name: "Completed sweep history", exact: true });
  const table = history.getByRole("table");
  await expect(table.getByRole("row")).toHaveCount(5);
  await expect(table).toContainText("75.71066064386939");
  await expect(table).toContainText("0.35864852490356036");
  await expect(table).toContainText("0.000001");
  await expect(table).toContainText("Attempt #8 · budget 4");
  await expect(table.getByText("Not measured", { exact: true })).toHaveCount(3);
  await expect(history).toContainText("Maximum change is not a global residual");
  field.sweep_history = {
    ...field.sweep_history!,
    completed_sweeps: 5,
    rows: [...field.sweep_history!.rows, { sweep: 5, cores: 256, max_core_update: 0, verification: null }],
  };
  await expect(table.getByRole("row")).toHaveCount(6);
  const last = table.getByRole("row").last();
  await expect(last.getByRole("cell").first()).toHaveText("0");
  await expect(last).toContainText("Not measured");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.reload();
  await expect(table.getByRole("row")).toHaveCount(6);
});

test("sweep history retains missing polling reads but replaces regressed or new-attempt history", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = sweepHistoryMonitoring(),
    field = data.stages[0].field_monitor;
  let unavailable = false;
  await page.route("**/monitoring*", (route) =>
    unavailable ? route.fulfill({ status: 503, json: { detail: "Unavailable" } }) : route.fulfill({ json: data }),
  );
  await page.goto("/runs/run-0");
  const history = page.getByRole("region", { name: "Completed sweep history", exact: true });
  await expect(history).toContainText("0.35864852490356036");
  const saved = field.sweep_history!;
  field.sweep_history = null;
  await expect(history).toContainText("Last measured sweep history");
  await expect(history).toContainText("0.35864852490356036");
  field.sweep_history = {
    ...saved,
    checkpoint_sha256: "d".repeat(64),
    completed_sweeps: 1,
    rows: saved.rows.slice(0, 1),
  };
  await expect(history.getByRole("row")).toHaveCount(2);
  await expect(history).not.toContainText("0.35864852490356036");
  await expect(history).not.toContainText("Last measured sweep history");
  unavailable = true;
  await expect(history).toContainText("Last measured sweep history");
  unavailable = false;
  data.attempt_id = "attempt-2";
  field.sweep_history = null;
  await expect(history).not.toContainText("75.71066064386939");
  await expect(history).toContainText("History unavailable");
  field.sweep_history = { ...saved, sweep_budget: 16, completed_sweeps: 0, rows: [] };
  await expect(history).toContainText("0 / 16");
  await expect(history).toContainText("No completed sweeps recorded");
  await expect(history).not.toContainText("75.71066064386939");
});

test("same-checkpoint history keeps missing measured residuals with retained labels", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = sweepHistoryMonitoring(),
    field = data.stages[0].field_monitor;
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const history = page.getByRole("region", { name: "Completed sweep history", exact: true });
  await expect(history).toContainText("0.35864852490356036");
  field.sweep_history = {
    ...field.sweep_history!,
    rows: field.sweep_history!.rows.map((row) => ({ ...row, verification: null, max_core_update: null })),
  };
  await expect(history).toContainText("Last measured sweep history");
  await expect(history).toContainText("0.35864852490356036");
  await expect(history).toContainText("75.71066064386939");
  field.sweep_history = { ...field.sweep_history!, checkpoint_sha256: "f".repeat(64) };
  await expect(history).not.toContainText("0.35864852490356036");
  await expect(history).not.toContainText("75.71066064386939");
});

for (const [budget, blocks] of [
  [16, 256],
  [8, 128],
]) {
  test(`missing sweep history does not cross changed budget ${budget} or block count ${blocks}`, async ({ page }) => {
    await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
    const data = sweepHistoryMonitoring(),
      field = data.stages[0].field_monitor;
    await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
    await page.goto("/runs/run-0");
    const history = page.getByRole("region", { name: "Completed sweep history", exact: true });
    await expect(history).toContainText("0.35864852490356036");
    field.sweeps = budget;
    field.blocks_per_sweep = blocks;
    field.sweep_history = null;
    await expect(history).toContainText("History unavailable");
    await expect(history).not.toContainText("0.35864852490356036");
    await expect(history).not.toContainText("75.71066064386939");
  });
}

test("global verification shows saved change and elapsed boundary without inventing percentage", async ({ page }) => {
  const now = 1794932188;
  await page.clock.setFixedTime(new Date(now * 1000));
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = verifyingFieldMonitoring(now);
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const metrics = page.getByRole("region", { name: "Field convergence measurements" });
  await expect(metrics).toContainText("8 / 8");
  await expect(metrics).toContainText("2,048 committed block solves");
  await expect(metrics).toContainText("5.657251");
  await expect(metrics).toContainText("18m 36s");
  await expect(metrics).toContainText("Not the recorded verifier start");
  const verification = page.getByRole("region", { name: "Global verification status" });
  await expect(verification).toContainText("Verification in progress");
  await expect(verification).toContainText("Percentage not measured");
  await expect(verification).toContainText("No live global residual is reported");
  await expect(verification.getByRole("progressbar")).toHaveCount(0);
  await page.clock.setFixedTime(new Date((now + 2) * 1000));
  await expect(metrics).toContainText("18m 38s");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("verification history freezes boundary time and inherited checkpoints do not start a new timer", async ({
  page,
}) => {
  const now = 1794932188;
  await page.clock.install({ time: new Date(now * 1000) });
  await installRunDetail(page, { state: "PAUSED", execution_state: "PAUSED" });
  const data = verifyingFieldMonitoring(now);
  data.stages[0].state = "interrupted";
  data.stages[0].field_monitor.phases[3].state = "interrupted";
  Object.assign(data.timing, { ended_at: now - 300 });
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const metrics = page.getByRole("region", { name: "Field convergence measurements" });
  await expect(metrics).toContainText("13m 36s");
  await expect(page.getByRole("region", { name: "Global verification status" })).toContainText(
    "Verification interrupted",
  );
  await page.clock.fastForward(5000);
  await expect(metrics).toContainText("13m 36s");
  Object.assign(data.stages[0], { progress_inherited: true });
  await page.clock.fastForward(3000);
  await expect(metrics).toContainText("Not recorded for this attempt");
});

test("verification keeps last saved update across missing reads and labels zero honestly", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = verifyingFieldMonitoring(Date.now() / 1000);
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const metrics = page.getByRole("region", { name: "Field convergence measurements" });
  await expect(metrics).toContainText("5.657251");
  Object.assign(data.stages[0], { counters: {} });
  await expect(metrics).toContainText("Last measured update");
  await expect(metrics).toContainText("5.657251");
  Object.assign(data.stages[0], { counters: { sweep_max_update: 0 } });
  await expect(metrics.getByLabel("Maximum saved field change")).toHaveText("0");
  await expect(metrics.getByText("Last measured update", { exact: false })).toHaveCount(0);
});

for (const [state, label] of [
  ["pending", "Waiting for verification"],
  ["failed", "Verification failed"],
]) {
  test(`global verification ${state} is not displayed as active progress`, async ({ page }) => {
    await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
    const data = verifyingFieldMonitoring(Date.now() / 1000);
    data.stages[0].field_monitor.phases[3].state = state;
    await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
    await page.goto("/runs/run-0");
    const region = page.getByRole("region", { name: "Global verification status" });
    await expect(region).toContainText(label);
    await expect(region).not.toContainText("Verification in progress");
    await expect(region).toContainText("Percentage not measured");
  });
}

test("finished nonconverged field has finished ETA, complete verification and visible results", async ({ page }) => {
  await installRunDetail(page, { state: "PAUSED", execution_state: "PAUSED", allowed_actions: ["resume"] });
  await page.route("**/monitoring*", (route) => route.fulfill({ json: finishedFieldMonitoring() }));
  await page.goto("/runs/run-0");
  const panel = page.getByRole("region", { name: "Field phase progress" });
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Completed · not converged");
  await expect(panel.getByRole("region", { name: "Current phase ETA" })).toContainText("Finished");
  await expect(panel.getByRole("progressbar", { name: "Check global convergence", exact: true })).toHaveAttribute(
    "aria-valuenow",
    "100",
  );
  const table = panel.getByRole("table", { name: "Field results and specifications" });
  await expect(table).toContainText("0.35864852490356036");
  await expect(table).toContainText("0.000001");
  await expect(table).toContainText("214 × 470 × 470");
  await expect(table).toContainText("347,097,917");
  await expect(table).not.toContainText("Verification time");
  await expect(panel.locator(".progress-active")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Resume", exact: true })).toHaveCount(0);
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("field specifications keep essentials visible and all technical values keyboard-expandable", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await installRunDetail(page, { state: "PAUSED", execution_state: "PAUSED", allowed_actions: ["resume"] });
  await page.route("**/monitoring*", (route) => route.fulfill({ json: finishedFieldMonitoring() }));
  await page.goto("/runs/run-0");
  const panel = page.getByRole("region", { name: "Field phase progress" });
  const main = panel.getByRole("table", { name: "Field results and specifications", exact: true });
  await expect(main.getByRole("row")).toHaveCount(11);
  for (const label of [
    "Execution",
    "Global convergence",
    "Field readiness",
    "Relative residual",
    "Relative target (rtol)",
    "Completed / target sweeps",
    "Grid shape (ZYX)",
    "Stored field payload (bytes)",
    "Solver elapsed (s)",
    "Attempt duration (s)",
    "Total elapsed including pauses (s)",
  ]) {
    await expect(main.getByRole("rowheader", { name: label, exact: true })).toBeVisible();
  }
  await expect(panel.getByText("Checkpoint SHA-256", { exact: true })).not.toBeVisible();
  const disclosure = panel.locator("summary").filter({ hasText: "Additional specifications" });
  await expect(disclosure).toContainText("19");
  await disclosure.focus();
  await page.keyboard.press("Enter");
  const extra = panel.getByRole("table", { name: "Additional field specifications", exact: true });
  await expect(extra).toBeVisible();
  await expect(extra.getByRole("row")).toHaveCount(19);
  await expect(extra).toContainText("float64");
  await expect(extra).toContainText("10839d9fb5cc08bd9d2278596cb73e2627c5d24805d47f5879e23554f2b7fc43");
  await expect(extra).toContainText("Not recorded");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await disclosure.press("Enter");
  await expect(extra).not.toBeVisible();
  await expect(main).toBeVisible();
});

test("additional sweeps submit explicitly and preserve errors without automatic launch", async ({ page }) => {
  await installRunDetail(page, { state: "PAUSED", execution_state: "PAUSED", allowed_actions: ["resume"] });
  await page.route("**/monitoring*", (route) => route.fulfill({ json: finishedFieldMonitoring() }));
  const posts: Array<unknown> = [];
  await page.route("**/actions", (route) => {
    posts.push(route.request().postDataJSON());
    return route.fulfill({
      status: 409,
      json: { error: { code: "INSUFFICIENT_STORAGE", message: "Insufficient storage to continue" } },
    });
  });
  await page.goto("/runs/run-0");
  const input = page.getByRole("spinbutton", { name: "Additional sweeps" });
  await input.fill("0");
  await expect(page.getByRole("button", { name: "Run additional sweeps" })).toBeDisabled();
  await input.fill("4");
  await expect(page.getByText("4 completed + 4 additional = 8 total", { exact: true })).toBeVisible();
  expect(posts).toEqual([]);
  page.once("dialog", (dialog) => dialog.accept());
  await page.getByRole("button", { name: "Run additional sweeps" }).click();
  await expect(page.getByRole("alert")).toContainText("Insufficient storage");
  expect(posts).toEqual([{ action: "resume", expected_revision: 7, payload: { additional_field_sweeps: 4 } }]);
  await expect(input).toHaveValue("4");
  await expect(page.getByRole("table", { name: "Field results and specifications" })).toBeVisible();
});

test("finished field continuation respects viewer permission", async ({ page }) => {
  await installRunDetail(page, { state: "PAUSED", execution_state: "PAUSED", allowed_actions: ["resume"] });
  await page.route("**/v1/projects", (route) =>
    route.fulfill({ json: { projects: [{ id: "reference-project", name: "Default", role: "viewer" }] } }),
  );
  await page.route("**/monitoring*", (route) => route.fulfill({ json: finishedFieldMonitoring() }));
  await page.goto("/runs/run-0");
  await expect(page.getByRole("table", { name: "Field results and specifications" })).toBeVisible();
  await expect(page.getByRole("spinbutton", { name: "Additional sweeps" })).toHaveCount(0);
});

test("unsupported field continuation is disabled with the server reason", async ({ page }) => {
  await installRunDetail(page, { state: "PAUSED", execution_state: "PAUSED", allowed_actions: ["resume"] });
  const data = finishedFieldMonitoring();
  Object.assign(data.stages[0].field_monitor, {
    result: {
      ...(data.stages[0].field_monitor as unknown as { result: Record<string, unknown> }).result,
      continuation: { available: false, reason: "The original CUDA runtime is unavailable; no CPU fallback." },
    },
  });
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  await expect(page.getByRole("button", { name: "Run additional sweeps" })).toBeDisabled();
  await expect(
    page.getByText("The original CUDA runtime is unavailable; no CPU fallback.", { exact: true }),
  ).toBeVisible();
});

for (const loss of ["error", "missing"] as const) {
  test(`lost field report ${loss} retains display but never enables execution`, async ({ page }) => {
    await installRunDetail(page, { state: "PAUSED", execution_state: "PAUSED", allowed_actions: ["resume"] });
    const data = finishedFieldMonitoring();
    let lost = false,
      posts = 0;
    await page.route("**/actions", (route) => {
      posts++;
      return route.fulfill({ json: {} });
    });
    await page.route("**/monitoring*", (route) => {
      if (lost && loss === "error")
        return route.fulfill({ status: 503, json: { error: { message: "Monitoring unavailable" } } });
      if (lost) Object.assign(data.stages[0].field_monitor, { result: null });
      return route.fulfill({ json: data });
    });
    await page.goto("/runs/run-0");
    await expect(page.getByRole("button", { name: "Run additional sweeps" })).toBeEnabled();
    lost = true;
    await expect(page.getByRole("button", { name: "Run additional sweeps" })).toBeDisabled();
    await expect(page.getByRole("button", { name: "Resume", exact: true })).toHaveCount(0);
    await expect(page.getByRole("table", { name: "Field results and specifications" })).toBeVisible();
    await expect(
      page.getByText("Last measured field result · current validation unavailable.", { exact: true }),
    ).toBeVisible();
    expect(posts).toBe(0);
  });
}

test("field monitor shows catalog bars and bounded observed activity beside raw logs", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring();
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const panel = page.getByRole("region", { name: "Field phase progress" });
  await expect(panel.getByRole("progressbar", { name: "Build fibre constraints" })).toHaveAttribute(
    "aria-valuenow",
    "2",
  );
  await expect(panel.getByRole("progressbar")).toHaveCount(2);
  await expect(panel.getByRole("list", { name: "Field phases" })).toHaveCount(0);
  await expect(panel.getByText("Inner PCG progress is not reported", { exact: false })).not.toBeVisible();
  await expect(panel).toContainText("2 / 4 curves");
  await expect(panel).toContainText("Global convergence: Not reported");
  await expect(panel).toContainText("Inner PCG progress is not reported");
  await expect(page.getByRole("log", { name: "Observed field activity" })).toContainText("2 / 4 curves");
  data.stages[0].field_monitor.phases[0].completed = 3;
  data.stages[0].field_monitor.last_pair_id = 12;
  data.stages[0].field_monitor.rate_per_second = 0.2;
  data.stages[0].field_monitor.eta_seconds = 5;
  await expect(panel.getByRole("progressbar", { name: "Build fibre constraints" })).toHaveAttribute(
    "aria-valuenow",
    "3",
  );
  await expect(page.getByRole("log", { name: "Observed field activity" })).toContainText("3 / 4 curves");
  await expect(page.getByRole("log", { name: "Observed field activity" })).toContainText("2 / 4 curves");
  await expect(panel.getByRole("region", { name: "Extrapolated phase ETA" })).toContainText("≈");
  await expect(panel).toContainText("0.2 curves/s");
  await expect(page.getByRole("log", { name: "Worker output" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("field layout prioritizes one active phase and rounded work percentage", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring(),
    f = data.stages[0].field_monitor;
  f.phases[0].completed = 133572;
  f.phases[0].total = 433006;
  f.last_pair_id = 8942359;
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const panel = page.getByRole("region", { name: "Field phase progress" });
  await expect(panel.getByRole("heading", { name: "Build fibre constraints", exact: true })).toBeVisible();
  await expect(panel.getByText("30.8%", { exact: true })).toBeVisible();
  await expect(panel.getByRole("progressbar")).toHaveCount(2);
  await expect(panel.getByText("Count unavailable / unknown blocks", { exact: true })).toHaveCount(0);
  await expect(panel.getByText("Last pair ID:", { exact: false })).not.toBeVisible();
  await expect(panel.getByText("Latest committed local solve", { exact: true })).toHaveCount(0);
  await panel.getByText("Field step history", { exact: true }).click();
  await expect(panel.getByRole("list", { name: "Field phases" }).getByRole("listitem")).toHaveCount(4);
  await panel.getByText("Field step history", { exact: true }).click();
  await panel.screenshot({
    path: "../../.superpowers/sdd/2026-11-15-runtime-progress/deployment/field-redesign-desktop.png",
  });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await panel.screenshot({
    path: "../../.superpowers/sdd/2026-11-15-runtime-progress/deployment/field-redesign-mobile.png",
  });
  await panel.getByText("Technical details", { exact: true }).click();
  await expect(panel.getByText("Last pair ID:", { exact: false })).toBeVisible();
});

test("field solve progress explains sweeps and extrapolates only newly observed work", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring(),
    f = data.stages[0].field_monitor;
  f.phase = "solve";
  f.phases[0].state = "complete";
  f.phases[1].state = "complete";
  f.phases[2] = {
    id: "solve",
    label: "Field sweeps",
    state: "running",
    completed: 43,
    total: 1024,
    unit: "block solves",
  };
  f.sweep = 1;
  f.blocks_per_sweep = 256;
  const start = Date.now();
  data.generated_at = start / 1000;
  await page.clock.install({ time: start });
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const panel = page.getByRole("region", { name: "Field phase progress" });
  await expect(panel.getByRole("progressbar", { name: "Completed sweeps" })).toHaveAttribute("aria-valuenow", "0");
  await expect(panel.getByText("43 / 256 blocks", { exact: true })).toBeVisible();
  await expect(panel).toContainText("213 blocks remaining in this sweep");
  const eta = panel.getByRole("region", { name: "Extrapolated phase ETA" });
  await expect(eta).toContainText("Measuring speed");
  // 10 newly committed solves / 60 seconds; 971 remaining = 97.1 minutes.
  f.phases[2].completed = 53;
  data.generated_at += 60;
  await page.clock.fastForward(60000);
  await expect(panel.getByRole("progressbar", { name: "Blocks in sweep 1" })).toHaveAttribute("aria-valuenow", "53");
  await expect(eta).toContainText("≈ 1h 38m");
  await expect(eta).toContainText("Scheduled solves only");
  // Same checkpoint on the next poll must not make the estimate disappear.
  data.generated_at += 3;
  await page.clock.runFor(3000);
  await expect(eta).toContainText("≈");
  await panel.screenshot({
    path: "../../.superpowers/sdd/2026-11-15-runtime-progress/deployment/field-eta-desktop.png",
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await panel.screenshot({
    path: "../../.superpowers/sdd/2026-11-15-runtime-progress/deployment/field-eta-mobile.png",
  });
  // A budget change is a new baseline, not speed measured against the old plan.
  f.phases[2].total = 2048;
  data.generated_at += 3;
  await page.clock.runFor(3000);
  await expect(eta).toContainText("Measuring speed");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("field ETA resets unknown or regressed work and never extrapolates stale or historical snapshots", async ({
  page,
}) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = { ...fieldMonitoring(), historical: false },
    f = data.stages[0].field_monitor;
  f.phases[0].completed = 1000;
  f.phases[0].total = 2000;
  const start = Date.now();
  data.generated_at = start / 1000;
  await page.clock.install({ time: start });
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const eta = page.getByRole("region", { name: "Extrapolated phase ETA" });
  await expect(eta).toContainText("Measuring speed");
  f.phases[0].completed = 1010;
  data.generated_at += 30;
  await page.clock.fastForward(30000);
  await expect(eta).toContainText("≈ 50 min");
  // Regressed counters cannot reuse the previous rate.
  f.phases[0].completed = 900;
  data.generated_at += 3;
  await page.clock.runFor(3000);
  await expect(eta).toContainText("Measuring speed");
  f.phases[0].completed = null;
  data.generated_at += 3;
  await page.clock.runFor(3000);
  await expect(eta).not.toContainText("≈");
  f.phases[0].completed = 1100;
  data.generated_at += 30;
  await page.clock.fastForward(30000);
  await expect(eta).toContainText("Measuring speed");
  f.phases[0].completed = 1110;
  data.generated_at += 30;
  await page.clock.fastForward(30000);
  await expect(eta).toContainText("≈ 45 min");
  data.attempt_id = "attempt-2";
  data.generated_at += 3;
  await page.clock.runFor(3000);
  await expect(eta).toContainText("Measuring speed");
  f.phases[0].completed = 1120;
  data.generated_at += 30;
  await page.clock.fastForward(30000);
  await expect(eta).toContainText("≈ 44 min");
  f.phases[0].completed = 1130;
  data.generated_at += 90;
  await page.clock.fastForward(90000);
  await expect(eta).toContainText("Last estimate");
  // A stale monitoring response is not a new observation, even with a rate.
  f.rate_per_second = 1;
  f.eta_seconds = 900;
  await page.clock.fastForward(15000);
  await expect(eta).toContainText("Last estimate");
  data.historical = true;
  data.generated_at += 48;
  await page.clock.runFor(3000);
  await expect(eta).toContainText("Unavailable");
});

test("three field levels distinguish readiness, completed sweeps and blocks within the current sweep", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 1200 });
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring(),
    f = data.stages[0].field_monitor;
  f.phase = "solve";
  f.phases[0].state = "complete";
  f.phases[1].state = "complete";
  f.phases[2] = {
    id: "solve",
    label: "Field sweeps",
    state: "running",
    completed: 354,
    total: 1024,
    unit: "block solves",
  };
  f.sweep = 2;
  f.blocks_per_sweep = 256;
  f.latest_solver = { iterations: 201 };
  f.rate_per_second = 0.25;
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const panel = page.getByRole("region", { name: "Field phase progress" });
  const readiness = panel.getByRole("progressbar", { name: "Field readiness" });
  await expect(readiness).toBeVisible();
  await expect(readiness).not.toHaveAttribute("aria-valuenow");
  await expect(panel.getByText("Not ready · final verification pending", { exact: true })).toBeVisible();
  await expect(panel.getByRole("progressbar", { name: "Completed sweeps" })).toHaveAttribute("aria-valuenow", "1");
  await expect(panel.getByRole("progressbar", { name: "Completed sweeps" })).toHaveAttribute("aria-valuemax", "4");
  const blocks = panel.getByRole("progressbar", { name: "Blocks in sweep 2" });
  await expect(blocks).toHaveAttribute("aria-valuenow", "98");
  await expect(blocks).toHaveAttribute("aria-valuemax", "256");
  await expect(panel.getByText("98 / 256 blocks", { exact: true })).toBeVisible();
  await expect(panel.getByText("38.3%", { exact: true })).toBeVisible();
  await expect(panel.getByRole("progressbar")).toHaveCount(3);
  await expect(panel.getByText("201 iterations", { exact: false })).not.toBeVisible();
  await panel.screenshot({
    path: "../../.superpowers/sdd/2026-11-15-runtime-progress/deployment/three-level-field-desktop.png",
  });
  await page.setViewportSize({ width: 390, height: 1200 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await panel.screenshot({
    path: "../../.superpowers/sdd/2026-11-15-runtime-progress/deployment/three-level-field-mobile.png",
  });
  f.phases[2].completed = 512;
  f.sweep = 2;
  await expect(blocks).toHaveAttribute("aria-valuenow", "256");
  f.sweep = 3;
  await expect(panel.getByRole("progressbar", { name: "Blocks in sweep 3" })).toHaveAttribute("aria-valuenow", "0");
  await expect(panel.getByRole("progressbar", { name: "Completed sweeps" })).toHaveAttribute("aria-valuenow", "2");
  f.phases[2].completed = null;
  await expect(panel.getByText("Last measured counts", { exact: false })).toBeVisible();
  await expect(panel.getByRole("progressbar", { name: "Blocks in sweep 3" })).toHaveAttribute("aria-valuenow", "0");
});

test("field readiness requires both global convergence and recorded field completion", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring(),
    stage = data.stages[0],
    f = stage.field_monitor;
  f.phase = "verification";
  f.phases.forEach((p) => (p.state = "complete"));
  f.verification.global_converged = false;
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const panel = page.getByRole("region", { name: "Field phase progress" });
  await expect(panel.getByText("Not ready · global tolerance not reached", { exact: true })).toBeVisible();
  f.verification.global_converged = true;
  await expect(panel.getByText("Verified · waiting for field completion", { exact: true })).toBeVisible();
  stage.state = "complete";
  await expect(panel.getByText("Ready · globally verified", { exact: true })).toBeVisible();
});

test("polling keeps measured blocks and both ETAs visible until replacement measurements arrive", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring(),
    f = data.stages[0].field_monitor;
  f.phase = "solve";
  f.phases[0].state = "complete";
  f.phases[1].state = "complete";
  f.phases[2] = {
    id: "solve",
    label: "Field sweeps",
    state: "running",
    completed: 354,
    total: 1024,
    unit: "block solves",
  };
  f.sweep = 2;
  f.blocks_per_sweep = 256;
  f.rate_per_second = 0.25;
  let release: () => void = () => {},
    pending: Promise<void> | null = null,
    waiting = false;
  await page.route("**/monitoring*", async (route) => {
    if (pending) {
      waiting = true;
      await pending;
    }
    await route.fulfill({ json: data });
  });
  await page.goto("/runs/run-0");
  const panel = page.getByRole("region", { name: "Field phase progress" });
  await expect(panel.getByText("98 / 256 blocks", { exact: true })).toBeVisible();
  await expect(panel.getByRole("region", { name: "Current sweep ETA" })).toContainText("≈ 11 min");
  await expect(panel.getByRole("region", { name: "All sweeps ETA" })).toContainText("≈ 45 min");
  pending = new Promise<void>((resolve) => {
    release = resolve;
  });
  await expect.poll(() => waiting).toBe(true);
  await expect(panel.getByText("98 / 256 blocks", { exact: true })).toBeVisible();
  f.phases[2].completed = null;
  f.phases[2].total = null;
  f.rate_per_second = null;
  f.sweep = null;
  f.blocks_per_sweep = null;
  data.generated_at = Date.now() / 1000;
  release();
  pending = null;
  await expect(panel.getByText("Last measured counts", { exact: false })).toBeVisible();
  await expect(panel.getByText("98 / 256 blocks", { exact: true })).toBeVisible();
  await expect(panel.getByRole("region", { name: "Current sweep ETA" })).toContainText("≈ 11 min");
  await expect(panel.getByRole("region", { name: "All sweeps ETA" })).toContainText("≈ 45 min");
  await expect(panel).toContainText("Last estimate");
  f.phases[2].completed = 355;
  f.phases[2].total = 1024;
  f.rate_per_second = 0.25;
  f.sweep = 2;
  f.blocks_per_sweep = 256;
  data.generated_at = Date.now() / 1000;
  await expect(panel.getByText("99 / 256 blocks", { exact: true })).toBeVisible();
  await expect(panel.getByText("Last measured counts", { exact: false })).toHaveCount(0);
  data.attempt_id = "attempt-2";
  f.phases[2].completed = null;
  f.rate_per_second = null;
  data.generated_at = Date.now() / 1000;
  await expect(panel.getByText("99 / 256 blocks", { exact: true })).toHaveCount(0);
  await expect(panel.getByText("Last measured counts", { exact: false })).toHaveCount(0);
  await expect(panel.getByRole("region", { name: "All sweeps ETA" })).not.toContainText("≈");
});

test("active field bars animate without changing counters and respect reduced motion", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring(),
    f = data.stages[0].field_monitor;
  f.phase = "solve";
  f.phases[0].state = "complete";
  f.phases[1].state = "complete";
  f.phases[2] = {
    id: "solve",
    label: "Field sweeps",
    state: "running",
    completed: 354,
    total: 1024,
    unit: "block solves",
  };
  f.sweep = 2;
  f.blocks_per_sweep = 256;
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const panel = page.getByRole("region", { name: "Field phase progress" });
  await expect(panel.getByRole("heading", { name: "Solve field", exact: true })).toBeVisible();
  const steps = panel.getByRole("list", { name: "Field readiness steps" });
  for (const label of ["Build fibre constraints", "Prepare field blocks", "Solve field", "Check global convergence"]) {
    await expect(steps.getByText(label, { exact: true })).toBeVisible();
  }
  const sweeps = panel.getByRole("progressbar", { name: "Completed sweeps" });
  await expect(sweeps).toHaveAttribute("aria-valuenow", "1");
  await expect.poll(() => sweeps.evaluate((e) => getComputedStyle(e, "::after").animationName)).not.toBe("none");
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect.poll(() => sweeps.evaluate((e) => getComputedStyle(e, "::after").animationName)).toBe("none");
  f.phases[2].state = "interrupted";
  data.stages[0].state = "interrupted";
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await expect.poll(() => sweeps.evaluate((e) => getComputedStyle(e, "::after").animationName)).toBe("none");
  await expect(sweeps).toHaveAttribute("aria-valuenow", "1");
});

test("field sweeps and last solve never imply global convergence or live PCG iterations", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring(),
    f = data.stages[0].field_monitor;
  f.phase = "verification";
  f.phases[0].state = "complete";
  f.phases[1] = {
    id: "initialization",
    label: "Field initialization",
    state: "complete",
    completed: 8,
    total: 8,
    unit: "blocks",
  };
  f.phases[2] = {
    id: "solve",
    label: "Field sweeps",
    state: "complete",
    completed: 32,
    total: 32,
    unit: "block solves",
  };
  f.phases[3].state = "running";
  f.latest_solver = { iterations: 209, relative_residual: 9e-7 };
  f.verification.global_converged = false;
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const panel = page.getByRole("region", { name: "Field phase progress" });
  await expect(panel).toContainText("32 / 32 block solves");
  await expect(panel).toContainText("Latest committed local solve: 209 iterations");
  await expect(panel).toContainText("Global convergence: Not reached");
  await expect(panel.getByRole("progressbar", { name: "Check global convergence" })).toHaveCount(0);
  await expect(panel.getByRole("region", { name: "Global verification status" })).toContainText(
    "Percentage not measured",
  );
  await expect(panel.getByRole("progressbar", { name: /PCG/ })).toHaveCount(0);
});

test("pending field monitoring does not replace active fibre activity", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring();
  data.stages[0].state = "pending";
  const response = {
    ...data,
    stages: [
      { id: "prepare", label: "Preparation", state: "complete", counters: {} },
      {
        id: "fibres",
        label: "Fibres",
        state: "running",
        mode: "imported",
        counters: {
          source_blocks_completed: 2,
          source_blocks_total: 4,
          input_validation_complete: 1,
          retained_pieces: 2,
        },
      },
      ...data.stages,
    ],
  };
  await page.route("**/monitoring*", (route) => route.fulfill({ json: response }));
  await page.goto("/runs/run-0");
  await expect(page.getByRole("region", { name: "Fibre activity" })).toBeVisible();
  await expect(page.getByRole("log", { name: "Observed field activity" })).toHaveCount(0);
});

test("resume startup activity uses current attempt telemetry, not retained counters, then yields to field work", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await installRunDetail(page, {
    state: "RUNNING",
    execution_state: "RUNNING",
    attempts: [{ id: "attempt-1", attempt_no: 7, state: "RUNNING", action: "resume" }],
  });
  const data = {
    ...fieldMonitoring(),
    activity: "Waiting for resumed runtime",
    resources_stale: false,
    timing: { elapsed_seconds: 20000, attempt_seconds: 120 },
    resources: {
      sampled_at: Date.now() / 1000,
      cpu_percent: 47,
      read_bytes: 7 * 1024 ** 3,
      write_bytes: 17 * 1024 ** 2,
    },
  };
  data.stages[0].state = "pending";
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const activity = page.getByRole("region", { name: "Resume startup activity" });
  await expect(activity).toContainText("Startup elapsed");
  await expect(activity.getByText("47.0%", { exact: true })).not.toBeVisible();
  await expect(activity.getByText("7.00 GiB", { exact: true })).not.toBeVisible();
  await activity.getByText("Startup diagnostics", { exact: true }).click();
  await expect(activity).toContainText("47.0%");
  await expect(activity).toContainText("7.00 GiB");
  await expect(activity).toContainText("I/O is process activity, not validated bytes");
  await expect(activity).toContainText("Validation counts and ETA are not reported");
  await expect(activity.getByRole("progressbar")).toHaveCount(0);
  await expect(page.getByRole("log", { name: "Observed field activity" })).toHaveCount(0);
  data.resources.read_bytes = 8 * 1024 ** 3;
  await expect(activity).toContainText("8.00 GiB");
  data.resources_stale = true;
  data.resources.cpu_percent = 99;
  await expect(activity).toContainText("stale; live metrics unavailable");
  await expect(activity).not.toContainText("99.0%");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  data.activity = "Field calculation";
  data.stages[0].state = "running";
  await expect(activity).toHaveCount(0);
  await expect(page.getByRole("log", { name: "Observed field activity" })).toBeVisible();
});

test("startup shows only current step, never the completed preparation bar or receipt wall", async ({ page }) => {
  await installRunDetail(page, {
    state: "RUNNING",
    execution_state: "RUNNING",
    attempts: [{ id: "attempt-1", attempt_no: 8, state: "RUNNING", action: "resume" }],
  });
  const data = {
    ...fieldMonitoring(),
    activity: "Waiting for resumed runtime",
    timing: { elapsed_seconds: 223000, attempt_seconds: 94 },
  };
  data.stages[0].state = "pending";
  const response = {
    ...data,
    stages: [
      {
        id: "prepare",
        label: "Preparation",
        state: "complete",
        progress_inherited: true,
        counters: { preparation_cycles_completed: 23529, preparation_cycles_min: 23529, preparation_cycles_max: 23529 },
      },
      ...data.stages,
    ],
  };
  await page.route("**/monitoring*", (route) => route.fulfill({ json: response }));
  await page.route("**/logs?**", (route) => route.fulfill({ json: { data: "", offset: 0, next_offset: 0 } }));
  await page.route("**/artifacts*", (route) =>
    route.fulfill({
      json: {
        artifacts: [
          { id: "receipt", kind: "run_receipt", relative_path: "RUN.json", verified: true, bytes: 500, metadata: {} },
        ],
      },
    }),
  );
  await page.goto("/runs/run-0");
  await expect(page.getByRole("region", { name: "Resume startup activity" })).toHaveCount(1);
  await expect(page.getByRole("region", { name: "Selected stage" })).not.toContainText("23,529");
  await expect(page.getByRole("progressbar")).toHaveCount(0);
  await expect(page.getByText("Run elapsed", { exact: true })).toBeVisible();
  await expect(page.getByRole("list", { name: "Run stages" })).toBeVisible();
  await expect(page.getByText("RUN.json", { exact: true })).not.toBeVisible();
  await expect(page.getByRole("log", { name: "Worker output" })).not.toBeVisible();
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.screenshot({
    path: "../../.superpowers/sdd/2026-11-15-runtime-progress/deployment/current-step-startup.png",
    fullPage: true,
  });
});

test("historical startup snapshot does not become live startup activity", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = { ...fieldMonitoring(), activity: "Waiting for resumed runtime", historical: true };
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  await expect(page.getByText("Historical snapshot", { exact: true })).toBeVisible();
  await expect(page.getByRole("region", { name: "Resume startup activity" })).toHaveCount(0);
});

test("quiet legacy runtime without an advancement timestamp keeps the server warning", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  await page.route("**/monitoring*", (route) =>
    route.fulfill({
      json: {
        generated_at: Date.now() / 1000,
        activity: "Field",
        inputs: { lasagna: "imported", fibres: "imported" },
        timing: { elapsed_seconds: 1000 },
        heartbeat: { age_seconds: 1, stale: false },
        last_progress_at: null,
        resources: {},
        warnings: [
          "No progress metadata update for over 5 minutes. Quiet computation is not proof of a stall; inspect resources and logs.",
        ],
        diagnostics: [],
        stages: [{ id: "field", label: "Field", state: "running", counters: {} }],
      },
    }),
  );
  await page.goto("/runs/run-0");
  await expect(
    page.getByRole("status").filter({ hasText: "No progress metadata update for over 5 minutes" }),
  ).toBeVisible();
});

test("zero-work phase is not unknown and a historical ETA is unavailable", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  await page.route("**/monitoring*", (route) =>
    route.fulfill({
      json: {
        generated_at: Date.now() / 1000 - 60,
        historical: true,
        activity: "Field",
        inputs: { lasagna: "imported", fibres: "imported" },
        timing: { elapsed_seconds: 100 },
        heartbeat: { age_seconds: 1, stale: false },
        last_progress_at: null,
        resources: {},
        warnings: [],
        diagnostics: [],
        stages: [
          {
            id: "field",
            label: "Field",
            state: "running",
            counters: {},
            progress: {
              phase: "Empty phase",
              completed: 0,
              total: 0,
              unit: "chunks",
              elapsed_seconds: 0,
              rate_per_second: null,
              eta_seconds: 60,
              counters: {},
            },
          },
        ],
      },
    }),
  );
  await page.goto("/runs/run-0");
  await expect(page.getByRole("region", { name: "Runtime phase progress" })).toContainText("No work in this phase");
  await expect(page.getByText("Phase time remaining", { exact: true })).toHaveCount(0);
  await expect(page.getByRole("region", { name: "Selected stage" })).not.toContainText("total unavailable");
});

test("runtime replay shows measured phase progress and scoped ETA in the existing activity panel", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const now = Date.now() / 1000;
  await page.route("**/monitoring*", (route) =>
    route.fulfill({
      json: {
        generated_at: now,
        activity: "Fibres",
        historical: false,
        inputs: { lasagna: "imported", fibres: "imported" },
        timing: { elapsed_seconds: 1000 },
        heartbeat: { age_seconds: 1, stale: false },
        last_progress_at: now,
        last_activity_at: now,
        resources: {},
        warnings: [],
        diagnostics: [],
        stages: [
          { id: "prepare", label: "Preparation", state: "complete", counters: {} },
          {
            id: "fibres",
            label: "Fibres",
            state: "running",
            mode: "imported",
            seconds: 100,
            counters: { inherited: 100, rechecked: 50, new: 0 },
            progress: {
              phase: "Checking retained blocks",
              completed: 50,
              total: 100,
              unit: "blocks",
              elapsed_seconds: 100,
              eta_seconds: 60,
              rate_per_second: 0.5,
              counters: { inherited: 100, rechecked: 50, new: 0 },
            },
          },
          { id: "field", label: "Field", state: "pending", counters: {} },
        ],
      },
    }),
  );
  await page.goto("/runs/run-0");
  const phase = page.getByRole("region", { name: "Runtime phase progress" });
  await expect(phase).toContainText("Checking retained blocks");
  await expect(phase).toContainText("50 / 100 blocks");
  await expect(phase).toContainText("New: 0");
  await expect(page.getByText("Phase time remaining", { exact: true })).toBeVisible();
  await expect(page.getByRole("region", { name: "Selected stage" })).not.toContainText(
    "No measured counters reported.",
  );
});

test("fibre activity replaces completed Lasagna bars without relabelling historical reads as fibres", async ({
  page,
}) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  await page.route("**/monitoring*", (route) =>
    route.fulfill({
      json: {
        generated_at: Date.now() / 1000,
        activity: "Fibres",
        historical: false,
        inputs: { lasagna: "imported", fibres: "imported" },
        timing: {},
        heartbeat: { age_seconds: 1 },
        resources: {},
        warnings: [],
        diagnostics: [],
        stages: [
          { id: "prepare", label: "Preparation", state: "complete", counters: { preparation_cycles_completed: 23529 } },
          {
            id: "fibres",
            label: "Fibres",
            state: "running",
            mode: "imported",
            counters: {
              source_blocks_completed: 27119,
              source_blocks_total: 966453,
              retained_pieces: 1527,
              input_validation_complete: 1,
              final_validation_complete: 0,
            },
          },
          { id: "field", label: "Field", state: "pending", counters: {} },
        ],
      },
    }),
  );
  await page.route("**/logs?**", (route) =>
    route.fulfill({
      json: {
        data: "[prepare] Lasagna nx: completed 1 chunk reads in 0.0s\n[prepare] other preparation message",
        offset: 0,
        next_offset: 100,
      },
    }),
  );
  await page.goto("/runs/run-0");
  const activity = page.getByRole("region", { name: "Fibre activity" });
  await expect(activity).toContainText("Checking imported AFV against Lasagna support");
  await expect(activity).toContainText("27,119 / 966,453 blocks");
  await expect(activity).toContainText("939,334 remaining");
  await expect(activity).toContainText("2.81%");
  await expect(activity).toContainText("1,527");
  await expect(page.getByRole("region", { name: "Lasagna channel progress" })).toHaveCount(0);
  await expect(activity.getByRole("progressbar")).toHaveCount(3);
  await expect(activity.getByRole("progressbar", { name: "AFV support checks" })).toHaveAttribute("value", "27119");
  await expect(activity.getByRole("progressbar", { name: "Final fibre validation" })).toHaveAttribute("value", "0");
  await expect(page.getByRole("log")).toContainText("[Lasagna input] nx: completed 1 chunk reads");
  await expect(page.getByRole("log")).toContainText("[prepare] other preparation message");
});

test("resumed run shows retained preparation without inventing new progress or field publication", async ({ page }) => {
  await installRunDetail(page, {
    state: "RUNNING",
    execution_state: "RUNNING",
    publication_state: "PUBLISHED",
    attempts: [{ id: "attempt-3", attempt_no: 3, state: "RUNNING", action: "resume" }],
  });
  await page.route("**/logs?**", (route) =>
    route.fulfill({ json: { data: "", offset: 0, next_offset: 0, updated_at: Date.now() / 1000 } }),
  );
  await page.route("**/artifacts*", (route) =>
    route.fulfill({
      json: {
        artifacts: [
          { id: "receipt", kind: "run_receipt", relative_path: "RUN.json", verified: true, bytes: 500, metadata: {} },
        ],
      },
    }),
  );
  await page.route("**/monitoring*", (route) =>
    route.fulfill({
      json: {
        generated_at: Date.now() / 1000,
        activity: "Waiting for resumed runtime",
        historical: false,
        attempt_id: "attempt-3",
        inputs: { lasagna: "imported", fibres: "imported" },
        timing: { elapsed_seconds: 32000, attempt_seconds: 1900 },
        heartbeat: { age_seconds: 0, stale: false },
        last_progress_at: Date.now() / 1000 - 25000,
        resources: {},
        warnings: ["No progress metadata update for over 5 minutes."],
        diagnostics: [],
        stages: [
          {
            id: "prepare",
            label: "Preparation",
            state: "pending",
            progress_inherited: true,
            counters: {
              calibration_cycles_completed: 24,
              calibration_complete: 0,
              preparation_cycles_completed: 24,
              preparation_cycles_min: 284,
              preparation_cycles_max: 284,
              coarse_tiles_total: 256,
            },
          },
          { id: "fibres", label: "Fibres", state: "pending", counters: {} },
          { id: "field", label: "Field", state: "pending", counters: {} },
        ],
      },
    }),
  );
  await page.goto("/runs/run-0");
  await expect(page.getByRole("heading", { name: "Resume startup", exact: true })).toBeVisible();
  await expect(page.getByRole("region", { name: "Resume startup activity" })).toContainText("Previous checkpoints");
  await expect(page.getByRole("region", { name: "Lasagna channel progress" })).toHaveCount(0);
  await expect(page.getByRole("region", { name: "Selected stage" })).not.toContainText("24 / 284");
  await expect(page.getByText("No measured counters reported.", { exact: true })).toHaveCount(0);
  await expect(page.getByText("No progress update for", { exact: false }).first()).toBeVisible();
  await page.getByText("Artifacts & validation details", { exact: false }).click();
  await expect(page.getByText("Metadata only · no field result", { exact: true })).toBeVisible();
  await page.getByText("Logs & run history", { exact: true }).click();
  await expect(page.getByRole("log", { name: "Worker output" })).toContainText("This attempt has not emitted output");
  await expect(page.getByText("Last log output: not reported", { exact: false })).toBeVisible();
});

export async function installRunDetail(page: import("@playwright/test").Page, overrides: Record<string, unknown> = {}) {
  await installReferenceApi(page, "runs");
  const run = {
    ...runs[0],
    state: "FAILED",
    execution_state: "FAILED",
    revision: 7,
    allowed_actions: ["retry"],
    frozen_request: { scroll: "PHerc0490A", device: "cpu", roi: [4000, 5000, 0, 9101, 0, 9101] },
    attempts: [
      {
        id: "attempt-1",
        attempt_no: 1,
        state: "EXITED",
        action: "start",
        exit_code: 1,
        worker_id: "worker-1",
        reason: null,
        observation: { receipts: { run: { error: "insufficient disk space for products and reserve" } } },
        compiled: { argv: ["winding-field", "run"] },
      },
    ],
    actions: [],
    ...overrides,
  };
  await page.route("**/v1/projects/reference-project/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith("/runs/run-0")) return route.fulfill({ json: run });
    if (url.pathname.endsWith("/state")) return route.fulfill({ json: run });
    if (url.pathname.endsWith("/events")) {
      if (route.request().headers().accept === "text/event-stream")
        return route.fulfill({
          contentType: "text/event-stream",
          body: `event: terminal\ndata: ${JSON.stringify({ state: run.state })}\n\n`,
        });
      return route.fulfill({ json: { events: [], run_id: "run-0" } });
    }
    if (url.pathname.endsWith("/logs"))
      return route.fulfill({
        json: {
          data:
            url.searchParams.get("stream") === "stderr"
              ? "ModuleNotFoundError: missing runtime dependency"
              : "Worker output",
          offset: 0,
          next_offset: 42,
        },
      });
    if (url.pathname.endsWith("/artifacts")) return route.fulfill({ json: { artifacts: [] } });
    return route.fallback();
  });
}

test("run detail: failure is prominent, logs are readable and technical request is folded", async ({ page }) => {
  await installRunDetail(page);
  await page.goto("/runs/run-0");
  await expect(page.getByRole("alert")).toContainText("insufficient disk space for products and reserve");
  await expect(page.getByRole("alert")).toContainText("Retrying unchanged parameters will fail again.");
  await expect(page.getByRole("combobox", { name: "Log stream" })).toHaveValue("stderr");
  await expect(page.getByRole("log", { name: "Worker output" })).toContainText("ModuleNotFoundError");
  await page.getByRole("tab", { name: "Configuration", exact: true }).click();
  await expect(page.getByRole("button", { name: "View raw request" })).toHaveAttribute("aria-expanded", "false");
  await page.getByRole("button", { name: "View raw request" }).click();
  await expect(page.getByText('"PHerc0490A"', { exact: false })).toBeVisible();
  await page.getByRole("tab", { name: "Logs", exact: true }).click();
  await page.getByRole("combobox", { name: "Log stream" }).selectOption("stdout");
  await expect(page.getByRole("log", { name: "Worker output" })).toContainText("Worker output");
  await expect(page.getByRole("button", { name: "Retry", exact: true })).toBeEnabled();
});

for (const exitCode of [0, 1]) {
  test(`run detail: exit ${exitCode} without receipt shows stderr without inventing successful execution`, async ({
    page,
  }) => {
    await installRunDetail(page, {
      state: "EXITED_NO_RECEIPT",
      execution_state: "EXITED",
      publication_state: "NONE",
      allowed_actions: [],
      attempts: [
        {
          id: "attempt-1",
          attempt_no: 1,
          state: "EXITED",
          action: "start",
          exit_code: exitCode,
          reason: null,
          observation: { receipts: {} },
          compiled: { argv: ["winding-field", "run"] },
        },
      ],
    });
    await page.route("**/logs?**", (route) =>
      route.fulfill({
        json: {
          data:
            new URL(route.request().url()).searchParams.get("stream") === "stderr"
              ? "winding-field: Lasagna Python runtime missing: /missing/python"
              : "",
          offset: 0,
          next_offset: 80,
        },
      }),
    );
    await page.goto("/runs/run-0");
    const alert = page.getByRole("alert");
    await expect(alert).toContainText("Process exited without a receipt");
    await expect(alert).toContainText(`Exit code: ${exitCode}`);
    await expect(page.getByRole("combobox", { name: "Log stream" })).toHaveValue("stderr");
    await expect(page.getByRole("log", { name: "Worker output" })).toContainText("Lasagna Python runtime missing");
    await expect(page.getByText("Exited no receipt", { exact: true })).toBeVisible();
    await expect(page.getByText("Exited", { exact: true }).first()).toBeVisible();
    await expect(page.getByTitle("UNMEASURED", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Retry", exact: true })).toHaveCount(0);
    await page.getByRole("combobox", { name: "Log stream" }).selectOption("stdout");
    await page.waitForResponse((r) => new URL(r.url()).pathname.endsWith("/state"));
    await expect(page.getByRole("combobox", { name: "Log stream" })).toHaveValue("stdout");
  });
}

test("run detail: summary and actions reflow on mobile without changing independent states", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await installRunDetail(page);
  await page.goto("/runs/run-0");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(page.getByTitle("UNMEASURED", { exact: true })).toBeVisible();
  await expect(page.getByText("Published", { exact: true }).first()).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("Lasagna summary separates candidates, reads and batch resets", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  let data =
    "[prepare] Lasagna grad_mag: chunks 0/3770, reading 4; elapsed=0.0s\n" +
    "[prepare] Lasagna grad_mag: completed 3770 chunk reads in 804.2s\n" +
    "[prepare] Lasagna nx: chunks 3680/3770, reading 0; elapsed=534.7s\n" +
    "[prepare] Lasagna nx: completed 1244 chunk reads in 534.7s\n" +
    "[prepare] Lasagna ny: chunks 532/3770, reading 4; elapsed=76.6s\n";
  await page.route("**/logs?**", (route) => route.fulfill({ json: { data, offset: 0, next_offset: data.length } }));
  await page.route("**/monitoring*", (route) =>
    route.fulfill({
      json: {
        generated_at: Date.now() / 1000,
        activity: "Preparation",
        inputs: { lasagna: "imported", fibres: "imported" },
        timing: { elapsed_seconds: 100 },
        heartbeat: { age_seconds: 1, stale: false },
        resources: {},
        warnings: [],
        diagnostics: [],
        stages: [
          {
            id: "prepare",
            label: "Preparation",
            state: "running",
            counters: {
              calibration_cycles_completed: 2,
              calibration_cycles_min: 12,
              calibration_cycles_max: 28,
              calibration_axis_budget: 16,
              calibration_replicate: 2,
              calibration_batch: 1,
              calibration_batches_per_replicate: 2,
              calibration_complete: 0,
              coarse_tiles_total: 256,
              preparation_cycles_completed: 2,
              preparation_cycles_min: 268,
              preparation_cycles_max: 284,
            },
          },
        ],
      },
    }),
  );
  await page.goto("/runs/run-0");
  const summary = page.getByRole("region", { name: "Lasagna channel progress" });
  await expect(summary).toContainText("1244 reads · 2526 skipped");
  await expect(summary).toContainText("532 / 3770");
  await expect(summary).toContainText("3238 remaining");
  await expect(summary.getByRole("progressbar")).toHaveCount(8);
  for (const channel of ["grad_mag", "nx", "ny", "cos"]) {
    await expect(summary.getByRole("progressbar", { name: `${channel} · Current cycle`, exact: true })).toHaveCount(1);
    await expect(summary.getByRole("progressbar", { name: `${channel} · Stage total`, exact: true })).toHaveAttribute(
      "value",
      "2",
    );
    await expect(summary.getByRole("progressbar", { name: `${channel} · Stage total`, exact: true })).toHaveAttribute(
      "max",
      "284",
    );
  }
  await expect(summary).toContainText("Cycle 3");
  await expect(summary).toContainText("268–284");
  data += "[prepare] Lasagna grad_mag: chunks 0/100, reading 4; elapsed=0.0s\n";
  await page.getByRole("button", { name: "Refresh", exact: true }).click();
  await expect(summary).toContainText("0 / 100");
  await expect(summary).not.toContainText("1244 reads");
  await expect(summary).not.toContainText("532 / 3770");
  await expect(summary.getByRole("progressbar", { name: "nx · Stage total", exact: true })).toHaveAttribute(
    "value",
    "2",
  );
  data = "[prepare] Lasagna nx: completed 1244 chunk reads in 534.7s\n";
  await page.getByRole("button", { name: "Refresh", exact: true }).click();
  await expect(summary).toContainText("Candidate total unknown");
  await expect(summary).toContainText("1244 reads · skips unknown");
  await expect(summary).not.toContainText("Channel ETA");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("two-level Schwarz shows the coarse step, coarse level and residual per sweep", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring(),
    f = data.stages[0].field_monitor as FieldMonitor;
  f.phase = "solve";
  f.phases[0].state = "complete";
  f.phases[1].state = "complete";
  f.phases[2] = {
    id: "solve",
    label: "Field sweeps",
    state: "running",
    completed: 512,
    total: 3840,
    unit: "block solves",
  };
  f.sweep = 3;
  f.sweeps = 15;
  f.blocks_per_sweep = 256;
  f.schwarz = {
    coarse_factor: 8,
    step: "coarse-solve",
    coarse: {
      size: 4096,
      method: "amg-pcg",
      setup_s: 12.5,
      solve_s: 3.25,
      relative_residual: 0.01,
      sweep: 3,
      stage: "coarse-solve",
    },
    residual_history: [
      { sweep: 1, relative_residual: 1, coarse_s: 3 },
      { sweep: 2, relative_residual: 0.02, coarse_s: 3.1 },
      { sweep: 3, relative_residual: null, coarse_s: null },
    ],
  };
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const schwarz = page.getByRole("region", { name: "Two-level Schwarz" });
  await expect(schwarz).toContainText("coarse factor 8");
  await expect(schwarz.getByRole("listitem").filter({ hasText: "Coarse solve" })).toHaveAttribute(
    "aria-current",
    "step",
  );
  await expect(schwarz).toContainText("Global residual at sweep start: 2.000e-2");
  await expect(schwarz).toContainText("4,096");
  await expect(schwarz).toContainText("amg-pcg");
  await expect(schwarz.getByRole("figure", { name: "Global residual per sweep" })).toContainText("sweeps 1–2");
});

test("one-level block runs show no Schwarz panel", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring(),
    f = data.stages[0].field_monitor;
  f.phase = "solve";
  f.phases[0].state = "complete";
  f.phases[1].state = "complete";
  f.phases[2] = {
    id: "solve",
    label: "Field sweeps",
    state: "running",
    completed: 43,
    total: 1024,
    unit: "block solves",
  };
  f.sweep = 1;
  f.blocks_per_sweep = 256;
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  await expect(page.getByRole("region", { name: "Field phase progress" })).toBeVisible();
  await expect(page.getByRole("region", { name: "Two-level Schwarz" })).toHaveCount(0);
});

test("a disk memory tier is a visible warning and the checkpoint policy says what a crash loses", async ({ page }) => {
  await installRunDetail(page, { state: "RUNNING", execution_state: "RUNNING" });
  const data = fieldMonitoring(),
    f = data.stages[0].field_monitor as FieldMonitor;
  f.phase = "solve";
  f.phases[0].state = "complete";
  f.phases[1].state = "complete";
  f.phases[2] = {
    id: "solve",
    label: "Field sweeps",
    state: "running",
    completed: 43,
    total: 1024,
    unit: "block solves",
  };
  f.sweep = 1;
  f.blocks_per_sweep = 256;
  f.memory = {
    tier: "disk",
    requested: "auto",
    source: "cgroup",
    checkpoint: "sweep",
    warning: "Not enough RAM for the field; streaming it from disk.",
    note: null,
    available_bytes: 8 * 2 ** 30,
    reserve_bytes: 2 ** 30,
    usable_bytes: 7 * 2 ** 30,
    field_bytes: 64 * 2 ** 30,
    observation_bytes: 2 ** 30,
    field_cache_bytes: 0,
    observation_cache_bytes: 2 ** 29,
    observations_cached_fraction: 0.5,
  };
  f.checkpoint_policy = {
    policy: "sweep",
    running: false,
    pending_chunks: 43,
    flushes: 3,
    chunks: 256,
    bytes: 2 ** 20,
    seconds: 4,
    last_s: 1.25,
  };
  await page.route("**/monitoring*", (route) => route.fulfill({ json: data }));
  await page.goto("/runs/run-0");
  const panel = page.getByRole("region", { name: "Field memory and checkpoints" });
  await expect(panel.getByRole("alert")).toContainText("Warning · Not enough RAM for the field");
  await expect(panel).toContainText("Field streamed from disk");
  await expect(panel).toContainText("50%");
  await expect(panel).toContainText(
    "Checkpoint every sweep · 43 tiles not yet on disk (lost on a crash, redone on resume)",
  );
});
