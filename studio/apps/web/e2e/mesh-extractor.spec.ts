import { expect, test, type Page } from "@playwright/test";
import { installReferenceApi, project } from "./fixtures/reference-ui";

const geometry = {
  frame: "PHercParis4:L2",
  voxel_um: 9.6,
  origin_xyz: [0, 2, -3],
  spacing_xyz: [32, 32, 32],
  shape_zyx: [8, 8, 8],
  sheet_step: 1.0,
};
const engineId = "a".repeat(32);
const createdId = "b".repeat(32);

const sources = [
  {
    id: "asset:field",
    name: "Paris4 coarse",
    kind: "npy",
    available: true,
    reason: null,
    diagnostic: false,
    geometry,
    shape_zyx: [8, 8, 8],
    url: null,
  },
  {
    id: `engine:${engineId}/field.npy`,
    name: `C++ run · ${engineId.slice(0, 8)} · field.npy`,
    kind: "npy",
    available: true,
    reason: null,
    diagnostic: false,
    geometry,
    shape_zyx: [8, 8, 8],
    url: null,
  },
  {
    id: "asset:unknown",
    name: "Bare field",
    kind: "npy",
    available: true,
    reason: null,
    diagnostic: false,
    geometry: null,
    shape_zyx: [8, 8, 8],
    url: null,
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
  shape_zyx: [8, 8, 8],
  url: "https://huggingface.co/datasets/LimeGS/field",
};

const createdRun = {
  run_id: createdId,
  attempt_id: "c".repeat(32),
  operation: "run",
  command: "run",
  status: "SUCCEEDED",
  binary_sha256: "d".repeat(64),
  products: { "mesh.obj": "e".repeat(64) },
  result: { last_stage: "mesh" },
};

async function setup(page: Page, role = "operator", onlineFetchAuthorized = false) {
  await installReferenceApi(page, "assets", role);
  const enginePosts: { body: Record<string, any>; key: string | undefined }[] = [];
  const declared: Record<string, any>[] = [];
  const streams: Record<string, any>[] = [];
  const cursors: (string | null)[] = [];
  let registered = false;

  await page.route("**/v1/operations", (route) =>
    route.fulfill({
      json: {
        operations: [{ invocation: "run", resume: true }],
        native_operations: [{ invocation: "run", resume: true }],
        runtime_identity: {},
      },
    }),
  );
  await page.route("**/v1/capabilities", (route) =>
    route.fulfill({
      json: {
        engine: {
          worker_status: "ONLINE",
          cudss_authorized: false,
          surface_cuda_authorized: false,
          surface_cuda_probe_matches: false,
          online_fetch_authorized: onlineFetchAuthorized,
        },
      },
    }),
  );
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
    return route.fulfill({ json: { ...sources[2], geometry } });
  });
  await page.route("**/v1/projects/*/mesh-field-range*", (route) =>
    route.fulfill({ json: { available: true, phi_min: 0, phi_max: 7, shape_zyx: [8, 8, 8] } }),
  );
  await page.route("**/v1/projects/*/mesh-streams", (route) => {
    streams.push(route.request().postDataJSON());
    registered = true;
    return route.fulfill({ status: 201, json: stream });
  });
  await page.route("**/v1/projects/*/engine/runs", (route) => {
    if (route.request().method() === "POST") {
      enginePosts.push({ body: route.request().postDataJSON(), key: route.request().headers()["idempotency-key"] });
      return route.fulfill({ status: 202, json: createdRun });
    }
    return route.fulfill({ json: { runs: enginePosts.length ? [createdRun] : [], next_cursor: null } });
  });
  await page.route(`**/v1/projects/*/engine/runs/${createdId}`, (route) => route.fulfill({ json: createdRun }));
  await page.route(`**/v1/projects/*/engine/runs/${createdId}/attempts/*/report`, (route) =>
    route.fulfill({ json: { terminal: true, elapsed_s: 3, stages: ["mesh"], warnings: [], errors: [] } }),
  );
  await page.route(`**/v1/projects/*/engine/runs/${createdId}/attempts/*/events*`, (route) =>
    route.fulfill({ json: { terminal: true, events: [], next_cursor: null } }),
  );
  return { enginePosts, declared, streams, cursors };
}

test.describe("Mesh extractor (native C++)", () => {
  test.setTimeout(30_000);
  test.use({ viewport: { width: 1280, height: 900 } });

  test("lists assets and engine runs, submits single-level C++ run and shows NativeRunMonitor", async ({ page }) => {
    const fixture = await setup(page);
    await page.goto("/mesh-extractor");
    await expect(page.getByRole("heading", { name: "Mesh extractor", exact: true })).toBeVisible();
    expect(fixture.cursors.length).toBeGreaterThanOrEqual(1);
    expect(fixture.cursors.every((c) => c === null)).toBe(true);
    await expect(page.getByRole("button", { name: "Load more", exact: true })).toBeVisible();
    await page.getByLabel("Field source", { exact: true }).selectOption("asset:field");
    await page.getByLabel("Level entry").selectOption("list");
    await page.getByLabel("Raw phi levels", { exact: true }).fill("3.5");
    await page.getByRole("button", { name: "Start C++ extraction", exact: true }).click();
    await expect(page.getByRole("region", { name: "Submitted extraction" })).toBeVisible();
    await expect(page.getByRole("status").filter({ hasText: "SUCCEEDED" })).toBeVisible();
    await expect(page.getByRole("link", { name: "Flatten these meshes" })).toHaveAttribute(
      "href",
      `/mesh-flattener?run=${createdId}`,
    );
    expect(fixture.enginePosts).toHaveLength(1);
    expect(fixture.enginePosts[0].key).toBeTruthy();
    expect(fixture.enginePosts[0].body.operation).toBe("run");
    expect(fixture.enginePosts[0].body.until).toBe("mesh");
    expect(fixture.enginePosts[0].body.inputs).toEqual({ "field.npy": "field" });
  });

  test("declares bare asset geometry and supports engine source + Zarr stream registration", async ({ page }) => {
    const fixture = await setup(page, "operator", true);
    await page.goto("/mesh-extractor");
    await page.getByRole("button", { name: "Load more", exact: true }).click();
    await expect.poll(() => fixture.cursors).toContain("page-two");
    await page.getByLabel("Field source", { exact: true }).selectOption("asset:unknown");
    await page.getByLabel("Coordinate frame", { exact: true }).fill("PHercParis4:L2");
    await page.getByLabel("Micrometres per world unit", { exact: true }).fill("9.6");
    await page.getByLabel("Origin XYZ", { exact: true }).fill("0,2,-3");
    await page.getByLabel("Spacing XYZ", { exact: true }).fill("32,32,32");
    await page.getByLabel("Level entry").selectOption("list");
    await page.getByLabel("Raw phi levels", { exact: true }).fill("2.5");
    await page.getByRole("button", { name: "Start C++ extraction", exact: true }).click();
    await expect.poll(() => fixture.declared.length).toBe(1);
    expect(fixture.declared[0].source_id).toBe("asset:unknown");

    await page.getByText("Register Zarr stream", { exact: true }).click();
    await page.getByLabel("Public stream URL", { exact: true }).fill(stream.url);
    await page.getByRole("button", { name: "Register stream", exact: true }).click();
    await expect.poll(() => fixture.streams.length).toBe(1);
    await expect(page.getByLabel("Field source", { exact: true })).toHaveValue("asset:stream");
  });

  test("viewers cannot register streams or launch extractions", async ({ page }) => {
    const fixture = await setup(page, "viewer");
    await page.goto("/mesh-extractor");
    await page.getByRole("button", { name: "Load more", exact: true }).click();
    await expect.poll(() => fixture.cursors).toContain("page-two");
    await page.getByLabel("Field source", { exact: true }).selectOption(`engine:${engineId}/field.npy`);
    await expect(page.getByRole("button", { name: "Start C++ extraction", exact: true })).toBeDisabled();
    await page.getByText("Register Zarr stream", { exact: true }).click();
    await page.getByLabel("Public stream URL", { exact: true }).fill(stream.url);
    await expect(page.getByRole("button", { name: "Register stream", exact: true })).toBeDisabled();
    expect(fixture.enginePosts).toHaveLength(0);
  });

  test("project change resets selection and submitted run", async ({ page }) => {
    await setup(page);
    await page.goto("/mesh-extractor");
    await page.getByLabel("Field source", { exact: true }).selectOption("asset:field");
    await page.getByLabel("Level entry").selectOption("list");
    await page.getByLabel("Raw phi levels", { exact: true }).fill("3.5");
    await page.getByRole("button", { name: "Start C++ extraction", exact: true }).click();
    await expect(page.getByRole("region", { name: "Submitted extraction" })).toBeVisible();

    await page.route("**/v1/projects", (route) =>
      route.fulfill({ json: { projects: [{ ...project, id: "other-project", role: "operator" }] } }),
    );
    await page.route("**/v1/projects/other-project/mesh-sources*", (route) =>
      route.fulfill({ json: { sources: [], next_cursor: null } }),
    );
    await page.evaluate(() => localStorage.setItem("studio.project", "other-project"));
    await page.reload();
    await expect(page.getByText("No compatible fields registered")).toBeVisible();
    await expect(page.getByLabel("Field source", { exact: true })).toHaveCount(0);
    await expect(page.getByLabel("Search sources", { exact: true })).toHaveCount(0);
    await expect(page.getByRole("region", { name: "Submitted extraction" })).toHaveCount(0);
  });

  test("guards presets in sheetLock mode, updates CT volume status, and supports one-click recovery actions", async ({
    page,
  }) => {
    await setup(page);
    await page.goto("/mesh-extractor");

    // Pre-selection Geometry panel shows placeholder instead of editable inputs.
    await expect(page.getByText("Select a field source to view its geometry")).toBeVisible();
    await expect(page.getByLabel("Coordinate frame", { exact: true })).toHaveCount(0);

    await page.getByLabel("Field source", { exact: true }).selectOption("asset:field");
    await expect(page.getByText("1 W level selected")).toBeVisible();

    // Selecting Every 2 (3) triggers multi-level CT volume badge and inline recovery buttons.
    await page.getByRole("button", { name: "Every 2 (3)", exact: true }).click();
    await expect(page.getByText("3 W levels selected")).toBeVisible();
    await expect(page.getByText("Required for multi-layer")).toBeVisible();
    await expect(page.getByRole("button", { name: "Enable flattening", exact: true }).first()).toBeVisible();

    // Clicking Reset to midpoint restores single-level valid state in one click.
    await page.getByRole("button", { name: "Reset to midpoint", exact: true }).first().click();
    await expect(page.getByText("1 W level selected")).toBeVisible();
    await expect(page.getByText("Required for multi-layer")).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Start C++ extraction", exact: true })).toBeEnabled();

    // Enabling sheet-lock disables multi-layer presets and shows inline single-level note.
    await page.getByLabel("Sheet-lock to CT (extract-sheet)").check();
    await expect(page.getByRole("button", { name: "Every 1 (6)", exact: true })).toBeDisabled();
    await expect(
      page.getByText("Sheet-lock to CT (extract-sheet) extracts one level per run. Multi-layer presets are disabled."),
    ).toBeVisible();
  });

  test("defaults detected multi-level range to a single valid midpoint W level without validation error", async ({
    page,
  }) => {
    const fixture = await setup(page);
    await page.goto("/mesh-extractor");
    await page.getByLabel("Field source", { exact: true }).selectOption("asset:field");

    // Detected range is phi 0..7 (W 0..7, 8 layers). Default should pick single midpoint W=3.
    await expect(page.getByText("1 W level selected")).toBeVisible();
    await expect(page.getByRole("button", { name: "Start C++ extraction", exact: true })).toBeEnabled();
    await expect(page.getByText(/sheet-lock/i).filter({ hasText: /Multi-level/i })).toHaveCount(0);

    await page.getByRole("button", { name: "Start C++ extraction", exact: true }).click();
    await expect(page.getByRole("region", { name: "Submitted extraction" })).toBeVisible();
    expect(fixture.enginePosts).toHaveLength(1);
    expect(fixture.enginePosts[0].body.operation).toBe("run");
    expect(fixture.enginePosts[0].body.until).toBe("mesh");
    expect(fixture.enginePosts[0].body.recipe.surface.level).toBe(3);
  });

  test("discloses truncated W levels above 200, supports show more and deselect hidden, and shows actionable multi-level guidance", async ({
    page,
  }) => {
    await setup(page);
    await page.route("**/v1/projects/*/mesh-field-range*", (route) =>
      route.fulfill({ json: { available: true, phi_min: -0.5, phi_max: 320.5, shape_zyx: [512, 512, 512] } }),
    );
    await page.goto("/mesh-extractor");
    await page.getByLabel("Field source", { exact: true }).selectOption("asset:field");

    // Initial default for 321 layers (stride 5 -> 65 candidates) selects single midpoint W=160 and is valid.
    await expect(page.getByText("1 W level selected")).toBeVisible();
    await expect(page.getByRole("button", { name: "Start C++ extraction", exact: true })).toBeEnabled();

    // Selecting "Every 1 (321)" selects all 321 levels, triggering >200 disclosure and actionable multi-level guidance.
    await page.getByRole("button", { name: "Every 1 (321)", exact: true }).click();
    await expect(page.getByText("321 W levels selected")).toBeVisible();
    await expect(
      page.getByText("Showing 200 of 321 matching W levels · 121 hidden levels remain selected"),
    ).toBeVisible();
    await expect(
      page
        .getByText(
          "Multi-level extraction requires enabling flattening and selecting a CT volume, or selecting a single W level.",
        )
        .first(),
    ).toBeVisible();
    await expect(page.getByRole("button", { name: "Start C++ extraction", exact: true })).toBeDisabled();

    // Deselect hidden reduces selection to the 200 visible levels and updates disclosure text.
    await page.getByRole("button", { name: "Deselect hidden", exact: true }).click();
    await expect(page.getByText("200 W levels selected")).toBeVisible();
    await expect(page.getByText("Showing 200 of 321 matching W levels · 0 hidden levels selected")).toBeVisible();
    await expect(page.getByRole("button", { name: "Deselect hidden", exact: true })).toHaveCount(0);

    // Expanding shows the remaining 121 levels and removes the truncation bar.
    await page.getByRole("button", { name: "Show 121 more", exact: true }).click();
    await expect(page.getByRole("list", { name: "Winding levels" }).getByRole("listitem")).toHaveCount(321);
    await expect(page.getByText(/Showing \d+ of 321 matching W levels/)).toHaveCount(0);
  });
});
