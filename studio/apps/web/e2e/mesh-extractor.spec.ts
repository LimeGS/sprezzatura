import { expect, test, type Page, type Route } from "@playwright/test";
import { installReferenceApi, project, runs } from "./fixtures/reference-ui";

const geometry = {
  frame: "PHercParis4:L2",
  voxel_um: 9.6,
  origin_xyz: [0, 2, -3],
  spacing_xyz: [32, 32, 32],
  shape_zyx: [593, 256, 256],
  sheet_step: 1.192497988541921,
};
const sources = [
  {
    id: "asset:field",
    name: "Paris4 coarse",
    kind: "npy",
    available: true,
    reason: null,
    diagnostic: false,
    geometry,
    shape_zyx: [593, 256, 256],
  },
  {
    id: "run:stopped",
    name: "Stopped checkpoint",
    kind: "chunks",
    available: true,
    reason: null,
    diagnostic: true,
    geometry,
    shape_zyx: [593, 256, 256],
  },
  {
    id: "run:active",
    name: "Active checkpoint",
    kind: "chunks",
    available: false,
    reason: "Producer is still running",
    diagnostic: true,
    geometry,
    shape_zyx: [593, 256, 256],
  },
  {
    id: "asset:unknown",
    name: "Unknown geometry",
    kind: "npy",
    available: true,
    reason: null,
    diagnostic: false,
    geometry: null,
    shape_zyx: [13, 17, 19],
  },
];
const stream = {
  id: "asset:stream",
  name: "Pinned HF stream",
  kind: "zarr",
  available: true,
  reason: null,
  diagnostic: true,
  geometry,
  shape_zyx: [593, 256, 256],
};
const plan = {
  id: "mesh-plan",
  project_id: project.id,
  state: "READY",
  recipe_id: "prepared.field.mesh",
  operation_id: "wf.prepared_mesh",
  recipe_revision_id: "mesh-recipe",
  recipe_revision: 1,
  request_digest: "request",
  contract_digest: "contract",
  input_revisions: {},
  resolved_inputs: {},
  preflight: { ok: true, errors: [], warnings: [], runtime_requirements: { runtime_profile: "cpu" } },
  workspace_policy: "new",
  preview: null,
  reservation_estimate_bytes: 1024,
  expires_at: "2099-01-01T00:00:00Z",
  created_by: "dev",
  created_at: "2026-11-17T00:00:00Z",
};
const job = {
  ...runs[0],
  id: "mesh-job",
  name: "Mesh extraction",
  operation_id: "wf.prepared_mesh",
  state: "FAILED",
  execution_state: "FAILED",
  publication_state: "UNPUBLISHED",
  attempts: [],
};
const obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";

async function setup(page: Page, role = "operator") {
  await installReferenceApi(page, "assets", role);
  const plans: Record<string, any>[] = [];
  const posts: { body: Record<string, any>; key: string | undefined }[] = [];
  const streams: unknown[] = [];
  const declared: Record<string, any>[] = [];
  const cursors: (string | null)[] = [];
  let registered = false;
  await page.route("**/v1/projects/*/mesh-sources*", (route) => {
    const cursor = new URL(route.request().url()).searchParams.get("cursor");
    cursors.push(cursor);
    return route.fulfill({
      json: {
        sources: cursor ? [...sources.slice(1), ...(registered ? [stream] : [])] : sources.slice(0, 1),
        next_cursor: cursor ? null : "page-two",
      },
    });
  });
  await page.route("**/v1/projects/*/mesh-sources/geometry", (route) => {
    declared.push(route.request().postDataJSON());
    return route.fulfill({ json: sources.find((item) => item.id === "asset:unknown") });
  });
  await page.route("**/v1/projects/*/mesh-field-range*", (route) =>
    route.fulfill({
      json: {
        available: false,
        reason: "Field range is unavailable for streamed sources; enter raw phi levels.",
      },
    }),
  );
  await page.route("**/v1/projects/*/mesh-streams", (route) => {
    streams.push(route.request().postDataJSON());
    registered = true;
    return route.fulfill({ json: stream });
  });
  await page.route("**/v1/projects/*/plans", (route) => {
    plans.push(route.request().postDataJSON());
    return route.fulfill({ json: plan });
  });
  await page.route("**/v1/projects/*/runs", (route) => {
    if (route.request().method() !== "POST")
      return route.fulfill({ json: { runs: [job], total: 1, next_cursor: null } });
    posts.push({ body: route.request().postDataJSON(), key: route.request().headers()["idempotency-key"] });
    return route.fulfill({ json: job });
  });
  await page.route("**/v1/projects/*/runs/mesh-job", (route) => route.fulfill({ json: job }));
  await page.route("**/v1/projects/*/runs/mesh-job/monitoring*", (route) =>
    route.fulfill({
      json: {
        generated_at: Date.now() / 1000,
        attempt_id: null,
        activity: "Mesh extraction failed",
        inputs: { lasagna: "not required", fibres: "not required" },
        timing: { elapsed_seconds: 5, attempt_seconds: 5, queue_seconds: 0 },
        heartbeat: { age_seconds: null, stale: false },
        last_progress_at: null,
        resources: {},
        warnings: [],
        diagnostics: [],
        stages: [
          {
            id: "mesh",
            label: "Mesh extraction",
            state: "failed",
            mode: "native",
            seconds: 5,
            detail: "Source chunk failed integrity",
            counters: {},
          },
        ],
      },
    }),
  );
  await page.route("**/v1/projects/*/runs/mesh-job/logs*", (route) =>
    route.fulfill({
      json: {
        stream: "both",
        offset: 0,
        next_offset: 29,
        data: "Source chunk failed integrity",
      },
    }),
  );
  await page.route("**/v1/projects/*/runs/mesh-job/outputs", (route) =>
    route.fulfill({
      json: {
        run_id: job.id,
        output_root: "",
        exists: true,
        sheets: [],
        meshes: [
          { path: "level-0000/mesh.obj", bytes: obj.length },
          { path: "level-0001/mesh.obj", bytes: 40 << 20 },
        ],
        truncated: false,
      },
    }),
  );
  await page.route("**/v1/projects/*/runs/mesh-job/outputs/file?*", (route) =>
    route.fulfill({ contentType: "application/octet-stream", body: obj }),
  );
  const models = [0, 1].map((index) => ({
    id: `mesh-${index}`,
    name: `level-000${index}/mesh.obj`,
    path: `level-000${index}/mesh.obj`,
    format: "obj",
    bytes: obj.length,
    binding: "saved-mesh",
    modes: {
      "3d": { available: true, reason: null },
      flat: { available: false, reason: "Flattening unavailable" },
      "3d-ct": { available: false, reason: "CT texture unavailable" },
      "flat-ct": { available: false, reason: "CT texture unavailable" },
    },
  }));
  const serve = (route: Route) =>
    route.request().url().includes("/components/")
      ? route.fulfill({ body: obj, contentType: "text/plain", headers: { "X-Studio-Mesh-Binding": "saved-mesh" } })
      : route.fulfill({ json: { models, next_cursor: null } });
  await page.route("**/runs/mesh-job/mesh-models**", serve);
  await page.context().route("**/runs/mesh-job/mesh-models**", serve);
  return { declared, plans, posts, streams, cursors };
}

async function pick(page: Page, id = "asset:field") {
  await page.goto("/mesh-extractor");
  await page.getByLabel("Field source", { exact: true }).selectOption(id);
}
async function rawList(page: Page) {
  await page.getByLabel("Level entry").selectOption("list");
  return page.getByLabel("Raw phi levels", { exact: true });
}
const preflight = (page: Page) => page.getByRole("button", { name: "Preflight", exact: true });
const start = (page: Page) => page.getByRole("button", { name: "Start extraction", exact: true });

test.describe("Mesh extractor", () => {
  test.setTimeout(30_000);
  test.use({ viewport: { width: 1280, height: 900 } });
  test("navigation works in Simple, Expert and mobile; source search spans every page", async ({ page }) => {
    const fixture = await setup(page);
    await page.goto("/mesh-extractor");
    await expect(page.getByRole("heading", { name: "Mesh extractor", exact: true })).toBeVisible();
    await expect(
      page.getByRole("navigation", { name: "Workspace" }).getByRole("link", { name: "Mesh extractor" }),
    ).toHaveAttribute("aria-current", "page");
    await page.getByLabel("Search sources").fill("stopped");
    await page.getByLabel("Field source", { exact: true }).selectOption("run:stopped");
    expect(fixture.cursors).toContain("page-two");
    await page.getByRole("radio", { name: "Expert" }).click();
    await page.getByRole("link", { name: "Mesh extractor", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Mesh extractor", exact: true })).toBeVisible();
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole("button", { name: "Toggle sidebar" }).click();
    await page.getByRole("link", { name: "Mesh extractor", exact: true }).click();
    await expect(page.getByRole("dialog")).not.toBeVisible();
  });

  test("preflight preserves raw levels, exact geometry and defaults, then submits only once", async ({ page }) => {
    const fixture = await setup(page);
    await pick(page);
    const list = await rawList(page);
    await expect(start(page)).toBeDisabled();
    await list.fill("-1, 0, 1.25");
    await preflight(page).click();
    await expect(start(page)).toBeEnabled();
    expect(fixture.plans[0]).toEqual({
      recipe_id: "prepared.field.mesh",
      input_revisions: {},
      parameters: {
        source_id: "asset:field",
        levels: [-1, 0, 1.25],
        geometry,
        support_policy: "stored",
        diagnostic_ack: false,
        execution: { tile: 128, level_batch: 4, cache_bytes: 0, mesh_bytes: 536870912, reserve_bytes: 0 },
      },
    });
    await start(page).dblclick();
    await expect(page.getByRole("link", { name: "Run detail", exact: true })).toHaveAttribute("href", "/runs/mesh-job");
    const monitor = await page.getByRole("button", { name: /Mesh extraction/ }).boundingBox();
    const source = await page.getByRole("heading", { name: "Field source", exact: true }).boundingBox();
    expect(monitor!.y).toBeLessThan(source!.y);
    expect(fixture.posts).toHaveLength(1);
    expect(fixture.posts[0].key).toBeTruthy();
    expect(fixture.posts[0].body.plan_id).toBe("mesh-plan");
    await expect(page).toHaveURL(/\/mesh-extractor$/);
    await expect(start(page)).toBeDisabled();
  });

  test("Winding checklist converts W to raw phi with the source sheet step and excludes unchecked levels", async ({
    page,
  }) => {
    const fixture = await setup(page);
    await pick(page);
    await expect(page.getByText("1 of 1 layers selected", { exact: true })).toBeVisible();
    await page.getByLabel("W start", { exact: true }).fill("-2");
    await page.getByLabel("W end", { exact: true }).fill("0");
    await expect(page.getByText("3 of 3 layers selected", { exact: true })).toBeVisible();
    await expect(page.getByText("raw phi -2.384996", { exact: true })).toBeVisible();
    await page.getByLabel("Search W levels").fill("-1");
    await expect(page.getByRole("checkbox", { name: /W = -2/ })).toHaveCount(0);
    await page.getByRole("checkbox", { name: /W = -1/ }).uncheck();
    await expect(page.getByText("2 of 3 layers selected", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Select all 3", exact: true }).click();
    await expect(page.getByText("3 of 3 layers selected", { exact: true })).toBeVisible();
    await preflight(page).click();
    await expect(start(page)).toBeEnabled();
    expect(fixture.plans[0].parameters.levels).toEqual([-2.384995977083842, -1.192497988541921, 0]);
  });

  test("detected field range proposes in-range W levels and can be reapplied", async ({ page }) => {
    await setup(page);
    await page.route("**/v1/projects/*/mesh-field-range*", (route) =>
      route.fulfill({
        json: {
          available: true,
          phi_min: -3.4,
          phi_max: 0.2,
          shape_zyx: [593, 256, 256],
        },
      }),
    );
    await pick(page);
    await expect(page.getByLabel("W start", { exact: true })).toHaveValue("-2");
    await expect(page.getByLabel("W end", { exact: true })).toHaveValue("0");
    await expect(page.getByText("3 of 3 layers selected", { exact: true })).toBeVisible();
    await expect(page.getByRole("checkbox", { name: /W = -2/ })).toBeChecked();
    await page.getByLabel("W end", { exact: true }).fill("1");
    await expect(page.getByRole("checkbox", { name: /W = 1/ })).toBeChecked();
    await page.getByRole("button", { name: "Use detected range", exact: true }).click();
    await expect(page.getByLabel("W end", { exact: true })).toHaveValue("0");
    await expect(page.getByText("3 of 3 layers selected", { exact: true })).toBeVisible();
  });

  test("large stacks start at every fifth layer and skip the empty field limits", async ({ page }) => {
    await setup(page);
    await page.route("**/v1/projects/*/mesh-field-range*", (route) =>
      route.fulfill({
        json: {
          available: true,
          phi_min: -510.1747217356023,
          phi_max: 0.0,
          shape_zyx: [214, 470, 470],
        },
      }),
    );
    await pick(page);
    await expect(page.getByLabel("W start", { exact: true })).toHaveValue("-427");
    await expect(page.getByLabel("W end", { exact: true })).toHaveValue("-1");
    await expect(page.getByLabel("W step", { exact: true })).toHaveValue("5");
    await expect(page.getByText("86 of 86 layers selected", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Select all 86", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Every 5th layer · 86", exact: true })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    await expect(page.getByRole("button", { name: "Every layer · 427", exact: true })).toBeVisible();
    await expect(page.getByText(/86 layer surfaces selected of 427 · every 5 layers/)).toBeVisible();
    await page.getByRole("button", { name: "Every layer · 427", exact: true }).click();
    await expect(page.getByText("427 of 427 layers selected", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Every 5th layer · 86", exact: true }).click();
    await expect(page.getByText("86 of 86 layers selected", { exact: true })).toBeVisible();
    await expect(page.getByText("511", { exact: true })).toHaveCount(0);
  });

  test("late detected range never overwrites an explicit choice", async ({ page }) => {
    await setup(page);
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    let asked!: () => void;
    const requested = new Promise<void>((resolve) => {
      asked = resolve;
    });
    await page.route("**/v1/projects/*/mesh-field-range*", async (route) => {
      asked();
      await gate;
      await route
        .fulfill({ json: { available: true, phi_min: -3.4, phi_max: 0.2, shape_zyx: [593, 256, 256] } })
        .catch(() => {});
    });
    await pick(page);
    await requested;
    await page.getByRole("button", { name: /^Select all/ }).click();
    release();
    await expect(page.getByText(/Detected φ range/)).toBeVisible();
    await expect(page.getByLabel("W start", { exact: true })).toHaveValue("0");
    await expect(page.getByText("1 of 1 layers selected", { exact: true })).toBeVisible();
  });

  test("Winding levels reject fractional W, inverted ranges and an empty selection", async ({ page }) => {
    await setup(page);
    await pick(page);
    for (const [lo, hi, stride] of [
      ["0", "1", "0.5"],
      ["1", "0", "1"],
      ["0", "1", "0"],
      ["a", "1", "1"],
    ]) {
      await page.getByLabel("W start", { exact: true }).fill(lo);
      await page.getByLabel("W end", { exact: true }).fill(hi);
      await page.getByLabel("W step", { exact: true }).fill(stride);
      await expect(preflight(page)).toBeDisabled();
      await expect(start(page)).toBeDisabled();
    }
    await page.getByLabel("W start", { exact: true }).fill("0");
    await page.getByLabel("W end", { exact: true }).fill("0");
    await page.getByLabel("W step", { exact: true }).fill("1");
    await page.getByRole("button", { name: "Clear", exact: true }).click();
    await expect(page.getByText("0 of 1 layers selected", { exact: true })).toBeVisible();
    await expect(preflight(page)).toBeDisabled();
  });

  test("chained flattening is an opt-in second job; the flattener stays its own menu", async ({ page }) => {
    const fixture = await setup(page);
    await pick(page);
    await preflight(page).click();
    expect(fixture.plans[0].parameters.followups).toBeUndefined();
    await expect(page.getByText("Mesh only", { exact: true })).toBeVisible();
    await page.getByLabel(/Continue with flattening and CT render/).check();
    await page.getByLabel("Flattening algorithm").selectOption("lscm");
    await page.getByLabel("Flattening domain").selectOption("patches");
    await expect(start(page)).toBeDisabled();
    await preflight(page).click();
    expect(fixture.plans[1].parameters.followups).toEqual({ flatten: true, solver: "lscm", scope: "patches" });
    await expect(page.getByText("Flatten · LSCM × patches · TIFXYZ + CT", { exact: true })).toBeVisible();
    await page.getByRole("navigation", { name: "Workspace" }).getByRole("link", { name: "Mesh flattener" }).click();
    await expect(page.getByRole("heading", { name: "Mesh flattener", exact: true })).toBeVisible();
  });

  test("levels reject blanks, nonfinite values, duplicates and oversized lists; ranges count only reached endpoints", async ({
    page,
  }) => {
    const fixture = await setup(page);
    await pick(page);
    const raw = await rawList(page);
    for (const value of ["", "0,,1", "NaN", "Infinity", "0,0", Array.from({ length: 4097 }, (_, i) => i).join(",")]) {
      await raw.fill(value);
      await expect(preflight(page)).toBeDisabled();
    }
    await page.getByLabel("Level entry").selectOption("range");
    await page.getByLabel("Range start", { exact: true }).fill("0");
    await page.getByLabel("Range end", { exact: true }).fill("1");
    await page.getByLabel("Range step", { exact: true }).fill("0.3");
    await expect(page.getByText("4 levels requested", { exact: true })).toBeVisible();
    await preflight(page).click();
    await expect(start(page)).toBeEnabled();
    expect(fixture.plans[0].parameters.levels).toEqual([0, 0.3, 0.6, 0.8999999999999999]);
    for (const value of ["", "0", "-1", "Infinity", "1e-12"]) {
      await page.getByLabel("Range step", { exact: true }).fill(value);
      await expect(preflight(page)).toBeDisabled();
      await expect(start(page)).toBeDisabled();
    }
  });

  test("missing geometry requires explicit finite origin, frame, positive voxel units and spacing", async ({
    page,
  }) => {
    const fixture = await setup(page);
    await pick(page, "asset:unknown");
    await expect(preflight(page)).toBeDisabled();
    // The blocker names the Geometry field to fill, not a generic number error.
    await expect(page.getByText("Geometry · Origin XYZ", { exact: false })).toHaveCount(0);
    await expect(page.getByText(/Geometry · Spacing XYZ: enter finite numbers/)).toBeVisible();
    await page.getByLabel("Coordinate frame", { exact: true }).fill("user-declared:L0");
    await page.getByLabel("Micrometres per world unit", { exact: true }).fill("8.64");
    await page.getByLabel("Spacing XYZ", { exact: true }).fill("16,16,0");
    await expect(preflight(page)).toBeDisabled();
    await page.getByLabel("Spacing XYZ", { exact: true }).fill("16,16,16");
    await page.getByLabel("Origin XYZ", { exact: true }).fill("0,NaN,0");
    await expect(preflight(page)).toBeDisabled();
    await page.getByLabel("Origin XYZ", { exact: true }).fill("0,-2,3");
    await preflight(page).click();
    await expect(start(page)).toBeEnabled();
    expect(fixture.plans[0].parameters.geometry).toEqual({
      frame: "user-declared:L0",
      voxel_um: 8.64,
      origin_xyz: [0, -2, 3],
      spacing_xyz: [16, 16, 16],
      shape_zyx: [13, 17, 19],
      sheet_step: 1,
    });
    // Saved once with the asset (the checkbox is on by default), without the shape it already has.
    expect(fixture.declared).toEqual([
      {
        source_id: "asset:unknown",
        geometry: {
          frame: "user-declared:L0",
          voxel_um: 8.64,
          origin_xyz: [0, -2, 3],
          spacing_xyz: [16, 16, 16],
          sheet_step: 1,
        },
      },
    ]);
  });

  test("unavailable sources show reasons; diagnostic acknowledgment gates preflight and Start", async ({ page }) => {
    await setup(page);
    await pick(page, "run:stopped");
    await expect(page.getByRole("option", { name: /Active checkpoint.*Producer is still running/ })).toBeDisabled();
    await expect(preflight(page)).toBeDisabled();
    await page.getByLabel("I acknowledge this source is diagnostic").check();
    await preflight(page).click();
    await expect(start(page)).toBeEnabled();
    await page.getByLabel("I acknowledge this source is diagnostic").uncheck();
    await expect(preflight(page)).toBeDisabled();
    await expect(start(page)).toBeDisabled();
  });

  test("registers public HF metadata, refreshes and selects pinned Zarr with valid stored support", async ({
    page,
  }) => {
    const fixture = await setup(page);
    await page.goto("/mesh-extractor");
    await page.getByText("Register Zarr v2 stream", { exact: true }).click();
    await page.getByLabel("Public stream URL", { exact: true }).fill("https://huggingface.co/datasets/LimeGS/field");
    await page.getByRole("button", { name: "Register stream", exact: true }).click();
    await expect(page.getByLabel("Field source", { exact: true })).toHaveValue("asset:stream");
    expect(fixture.streams).toEqual([{ url: "https://huggingface.co/datasets/LimeGS/field" }]);
    await page.getByText("Advanced settings", { exact: true }).click();
    await expect(page.getByRole("option", { name: /Observed-only/ })).toBeDisabled();
    await expect(page.getByLabel("Support policy", { exact: true })).toHaveValue("stored");
    await page.getByLabel("I acknowledge this source is diagnostic").check();
    await preflight(page).click();
    await expect(start(page)).toBeEnabled();
    expect(fixture.plans[0].parameters.support_policy).toBe("stored");
  });

  test("settings changes discard late preflight and require a new exact successful plan", async ({ page }) => {
    await setup(page);
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    let requested!: () => void;
    const received = new Promise<void>((resolve) => {
      requested = resolve;
    });
    await page.route("**/v1/projects/*/plans", async (route) => {
      requested();
      await gate;
      await route.fulfill({ json: plan }).catch(() => {});
    });
    await pick(page);
    await preflight(page).click();
    await received;
    const list = await rawList(page);
    await list.fill("2");
    release();
    await expect(start(page)).toBeDisabled();
    await page.unroute("**/v1/projects/*/plans");
    await page.route("**/v1/projects/*/plans", (route) => route.fulfill({ json: plan }));
    await preflight(page).click();
    await expect(start(page)).toBeEnabled();
    await page.getByText("Advanced settings", { exact: true }).click();
    await page.getByLabel("Tile size", { exact: true }).fill("64");
    await expect(start(page)).toBeDisabled();
    await preflight(page).click();
    await expect(start(page)).toBeEnabled();
    await page.getByLabel("Field source", { exact: true }).selectOption("run:stopped");
    await expect(start(page)).toBeDisabled();
  });

  test("viewers can inspect sources but cannot preflight, register or start", async ({ page }) => {
    const fixture = await setup(page, "viewer");
    await pick(page);
    await expect(preflight(page)).toBeDisabled();
    await expect(start(page)).toBeDisabled();
    await page.getByText("Register Zarr v2 stream", { exact: true }).click();
    await page.getByLabel("Public stream URL", { exact: true }).fill("https://huggingface.co/datasets/LimeGS/field");
    await expect(page.getByRole("button", { name: "Register stream", exact: true })).toBeDisabled();
    expect(fixture.plans).toHaveLength(0);
    expect(fixture.posts).toHaveLength(0);
  });

  test("shows actual failed job, logs and real outputs with authenticated original download and exact Viewer deep link", async ({
    page,
  }) => {
    await setup(page);
    await pick(page);
    await preflight(page).click();
    await start(page).click();
    await expect(page.getByText("Mesh extraction failed", { exact: true })).toBeVisible();
    await expect(page.getByRole("progressbar")).toHaveCount(0);
    await expect(page.locator("pre").filter({ hasText: "Source chunk failed integrity" })).toBeVisible();
    const first = page.getByRole("row").filter({ hasText: "level-0000/mesh.obj" });
    const downloaded = page.waitForEvent("download");
    await first.getByRole("button", { name: "Download" }).click();
    expect((await downloaded).suggestedFilename()).toBe("mesh.obj");
    const second = page.getByRole("row").filter({ hasText: "level-0001/mesh.obj" });
    await second.getByRole("link", { name: "Open in Mesh viewer" }).click();
    await expect(page.getByRole("button", { name: "3D", exact: true })).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByLabel("Mesh", { exact: true })).toHaveValue("mesh-1");
    await expect(page.getByLabel("Interactive mesh")).toBeVisible();
    await expect(page.getByText("1 faces", { exact: true })).toBeVisible();
  });

  test("rejected preflight and stream failures are visible and never enable Start", async ({ page }) => {
    await setup(page);
    await page.route("**/v1/projects/*/plans", (route) =>
      route.fulfill({
        json: {
          ...plan,
          state: "BLOCKED",
          preflight: {
            ...plan.preflight,
            ok: false,
            errors: [{ code: "SOURCE_CHANGED", message: "Source changed since registration" }],
          },
        },
      }),
    );
    await pick(page);
    await preflight(page).click();
    await expect(page.getByText("Source changed since registration", { exact: true })).toBeVisible();
    await expect(start(page)).toBeDisabled();
    await page.route("**/v1/projects/*/mesh-streams", (route) =>
      route.fulfill({
        status: 400,
        json: {
          error: { code: "UNPINNED", message: "Cannot pin this source" },
        },
      }),
    );
    await page.getByText("Register Zarr v2 stream", { exact: true }).click();
    await page.getByLabel("Public stream URL", { exact: true }).fill("https://example.org/field");
    await page.getByRole("button", { name: "Register stream", exact: true }).click();
    await expect(page.getByText(/Cannot pin this source/)).toBeVisible();
  });

  test("project changes reset draft, admission, source catalog and displayed job", async ({ page }) => {
    await setup(page);
    await pick(page);
    await preflight(page).click();
    await start(page).click();
    await expect(page.getByRole("link", { name: "Run detail", exact: true })).toBeVisible();
    await page.route("**/v1/projects", (route) =>
      route.fulfill({ json: { projects: [{ ...project, id: "other-project", role: "operator" }] } }),
    );
    await page.route("**/v1/projects/other-project/mesh-sources*", (route) =>
      route.fulfill({ json: { sources: [], next_cursor: null } }),
    );
    await page.evaluate(() => localStorage.setItem("studio.project", "other-project"));
    await page.reload();
    await expect(page.getByLabel("Field source", { exact: true })).toHaveValue("");
    await expect(page.getByLabel("W start", { exact: true })).toHaveValue("0");
    await expect(start(page)).toBeDisabled();
    await expect(page.getByRole("link", { name: "Run detail", exact: true })).toHaveCount(0);
    await expect(page.getByRole("option", { name: /Paris4 coarse/ })).toHaveCount(0);
  });

  test("uncertain submission retries reuse the same current-preflight idempotency key", async ({ page }) => {
    const fixture = await setup(page);
    const keys: (string | undefined)[] = [];
    const bodies: unknown[] = [];
    await page.route("**/v1/projects/*/runs", (route) => {
      keys.push(route.request().headers()["idempotency-key"]);
      bodies.push(route.request().postDataJSON());
      return keys.length === 1
        ? route.fulfill({
            status: 503,
            json: { error: { code: "RETRY", message: "Response uncertain; retry safely" } },
          })
        : route.fulfill({ json: job });
    });
    await pick(page);
    await preflight(page).click();
    await start(page).click();
    await expect(page.getByText(/Response uncertain/)).toBeVisible();
    await start(page).click();
    await expect(page.getByRole("link", { name: "Run detail", exact: true })).toBeVisible();
    expect(keys).toHaveLength(2);
    expect(keys[0]).toBeTruthy();
    expect(keys[1]).toBe(keys[0]);
    expect(bodies[1]).toEqual(bodies[0]);
    expect(fixture.plans).toHaveLength(1);
  });

  test("repeated extractions use distinct length-bounded job names", async ({ page }) => {
    const fixture = await setup(page);
    await page.route("**/v1/projects/*/mesh-sources*", (route) =>
      route.fulfill({
        json: {
          sources: [{ ...sources[0], name: "Long field ".repeat(30) }],
          next_cursor: null,
        },
      }),
    );
    await pick(page);
    await preflight(page).click();
    await start(page).click();
    await expect(start(page)).toBeDisabled();
    await preflight(page).click();
    await start(page).click();
    await expect.poll(() => fixture.posts.length).toBe(2);
    expect(fixture.posts[0].body.name.length).toBeLessThanOrEqual(200);
    expect(fixture.posts[1].body.name).not.toBe(fixture.posts[0].body.name);
  });

  test("preflight expires without a settings change and cannot launch", async ({ page }) => {
    await page.clock.install({ time: new Date("2026-11-17T00:00:00Z") });
    const fixture = await setup(page);
    await page.route("**/v1/projects/*/plans", (route) =>
      route.fulfill({ json: { ...plan, expires_at: "2026-11-17T00:00:10Z" } }),
    );
    await pick(page);
    await preflight(page).click();
    await expect(start(page)).toBeEnabled();
    await page.clock.fastForward(11_000);
    await expect(start(page)).toBeDisabled();
    expect(fixture.posts).toHaveLength(0);
  });

  test("Viewer deep links select an explicit authorized run outside the recent list", async ({ page }) => {
    await setup(page);
    await page.route("**/v1/projects/*/runs*", (route) =>
      new URL(route.request().url()).pathname.endsWith("/runs")
        ? route.fulfill({ json: { runs, total: runs.length, next_cursor: null } })
        : route.fallback(),
    );
    await page.goto("/viewer?run=mesh-job&view=mesh&mesh=level-0000%2Fmesh.obj");
    await expect(page.getByRole("combobox", { name: "Run", exact: true })).toHaveValue("mesh-job", { timeout: 3000 });
    await expect(page.getByLabel("Mesh", { exact: true })).toHaveValue("mesh-0");
    await expect(page.getByLabel("Interactive mesh")).toBeVisible();
  });
});
