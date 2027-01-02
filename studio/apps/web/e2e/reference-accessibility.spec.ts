import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

test("shell: desktop header, workspace navigation and persistent mode", async ({ page }) => {
  await page.setViewportSize({ width: 1586, height: 992 });
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  await expect(page.getByRole("banner")).toContainText("Studio");
  await expect(page.getByRole("banner")).toContainText("Workflow builder");
  await expect(page.getByRole("navigation", { name: "Workspace" }).getByRole("link")).toHaveText([
    "Workflow builder",
    "Runs",
    "Mesh extractor",
    "Mesh flattener",
    "Mesh viewer",
    "Assets",
  ]);
  await expect(page.getByRole("radio", { name: "Simple", exact: true })).toBeChecked();
  await page.getByRole("radio", { name: "Expert", exact: true }).click();
  await expect(
    page.getByRole("navigation", { name: "Workspace" }).getByRole("link", { name: "Catalog", exact: true }),
  ).toBeVisible();
  await expect.poll(() => page.evaluate(() => localStorage.getItem("studio.view"))).toBe("expert");
});

test("shell: mobile drawer closes with Escape and restores focus without overflow", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  const trigger = page.getByRole("button", { name: "Toggle sidebar" });
  await trigger.click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(page.getByRole("dialog").getByRole("navigation", { name: "Workspace" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(trigger).toBeFocused();
  await trigger.click();
  await page.getByRole("dialog").getByRole("link", { name: "Assets", exact: true }).click();
  await expect(page).toHaveURL(/\/resources$/);
  await expect(page.getByRole("dialog")).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("reflow: 200-percent equivalent viewport keeps Start controls reachable", async ({ page }) => {
  await page.setViewportSize({ width: 793, height: 496 });
  await installReferenceApi(page, "section");
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
  await page.getByRole("radio", { name: "Specific section", exact: true }).click();
  await page.getByLabel("Z start").fill("100");
  await page.getByLabel("Z start").press("Tab");
  await expect(page.getByLabel("Z end")).toBeFocused();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.getByRole("button", { name: "Run preflight" }).scrollIntoViewIfNeeded();
  await expect(page.getByRole("button", { name: "Run preflight" })).toBeInViewport();
});

test("assets: viewer can inspect but cannot import, rename, archive or verify", async ({ page }) => {
  await installReferenceApi(page, "assets", "viewer");
  await page.route("**/resources/asset-0", (route) =>
    route.fulfill({
      json: {
        id: "asset-0",
        name: "AFV fibres · PHerc0483B",
        kind: "fibres_afv",
        status: "AVAILABLE",
        tags: [],
        latest_revision: null,
        revisions: [],
      },
    }),
  );
  await page.goto("/resources");
  const asset = page.getByRole("button", { name: "AFV fibres · PHerc0483B", exact: true });
  await asset.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("region", { name: "Asset detail" })).toBeVisible();
  await expect(page.getByRole("button", { name: /Verify revision|Archive|Save changes/ })).toHaveCount(0);
  await page.getByRole("button", { name: "Import assets", exact: true }).click();
  await expect(page.getByText("Read-only role")).toBeVisible();
  await expect(page.getByRole("button", { name: "Upload and import" })).toHaveCount(0);
});

test("expert: shared controls remain semantic and pages fit desktop and tablet", async ({ page }) => {
  await installReferenceApi(page, "full");
  await page.addInitScript(() => localStorage.setItem("studio.view", "expert"));
  await page.route("**/v1/**", async (route) => {
    const { pathname } = new URL(route.request().url());
    if (pathname.endsWith("/recipes"))
      return route.fulfill({
        json: {
          recipes: [
            {
              id: "ct.demo.classical",
              operation_id: "ct.demo",
              title: "Offline demo",
              category: "demo",
              runtime_requirements: {},
              defaults: {},
              notes: [],
              run_references: {},
              parameters: { type: "object", properties: {}, required: [] },
            },
          ],
        },
      });
    if (pathname.endsWith("/operations"))
      return route.fulfill({
        json: {
          operations: [
            {
              operation_id: "ct.demo",
              cli_path: ["ct", "demo"],
              classification: "user",
              description: "Offline demo",
              parameters: {},
            },
          ],
          native_operations: [],
          contract_digest: "0000000000000000",
        },
      });
    if (pathname.endsWith("/experiments")) return route.fulfill({ json: { experiments: [] } });
    if (pathname.endsWith("/members")) return route.fulfill({ json: { members: [] } });
    if (pathname.endsWith("/audit")) return route.fulfill({ json: { events: [], next_cursor: null } });
    if (pathname.endsWith("/presets")) return route.fulfill({ json: { presets: [] } });
    if (pathname.endsWith("/models")) return route.fulfill({ json: { models: [] } });
    if (pathname.endsWith("/engine/runs")) return route.fulfill({ json: { runs: [], next_cursor: null } });
    if (pathname.endsWith("/admin/runtimes")) return route.fulfill({ json: { runtimes: [] } });
    if (pathname.endsWith("/admin/workers")) return route.fulfill({ json: { workers: [] } });
    if (pathname.endsWith("/admin/model-tools")) return route.fulfill({ json: { model_tools: [] } });
    if (pathname.endsWith("/bookmarks")) return route.fulfill({ json: { bookmarks: [] } });
    if (pathname.endsWith("/storage/roots"))
      return route.fulfill({
        json: {
          roots: [],
          usage: { total_bytes: 0, pinned_bytes: 0, reserved_bytes: 0, reclaimable_bytes: 0, free_bytes: 1_000_000 },
        },
      });
    if (pathname.endsWith("/storage/pins")) return route.fulfill({ json: { pins: [] } });
    if (pathname.endsWith("/storage/reservations")) return route.fulfill({ json: { reservations: [] } });
    if (pathname.endsWith("/archives")) return route.fulfill({ json: { archives: [] } });
    if (pathname.endsWith("/restores")) return route.fulfill({ json: { restores: [] } });
    if (pathname.endsWith("/capabilities"))
      return route.fulfill({
        json: {
          contract_digest: "0000000000000000",
          cli: { commit: null, dirty: false },
          core: { pinned_revision: null, matches_pinned_revision: true },
          accelerators: { cpu: { available: true }, cuda: { available: false }, mps: { available: false } },
          engine: { cudss_authorized: false, surface_cuda_authorized: false, surface_cuda_probe_matches: false },
        },
      });
    return route.fallback();
  });
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  for (const width of [1586, 1024]) {
    await page.setViewportSize({ width, height: 992 });
    for (const path of ["/", "/resources", "/plan", "/viewer", "/explorer", "/experiments", "/admin"]) {
      await page.goto(path);
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      await expect(page.locator("a button, button a")).toHaveCount(0);
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), path).toBe(true);
      await page.keyboard.press("Tab");
      expect(await page.evaluate(() => document.activeElement?.tagName)).not.toBe("BODY");
    }
  }
  expect(errors).toEqual([]);
});

test("drawer: entering desktop closes the mobile modal and unlocks controls", async ({ page }) => {
  await page.setViewportSize({ width: 900, height: 700 });
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  await page.getByRole("button", { name: "Toggle sidebar" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.setViewportSize({ width: 1280, height: 800 });
  await expect(page.locator('[data-slot="sheet-overlay"]')).toHaveCount(0);
  await expect(page.locator("body")).not.toHaveCSS("pointer-events", "none");
  await page.getByRole("button", { name: "Toggle sidebar" }).click();
  await expect(page.locator("aside")).toHaveCount(0);
});

test("drawer: short Expert viewport keeps Admin reachable", async ({ page }) => {
  await page.setViewportSize({ width: 793, height: 400 });
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  await page.getByRole("radio", { name: "Expert", exact: true }).click();
  await page.getByRole("button", { name: "Toggle sidebar" }).click();
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("link", { name: "Admin & library" }).scrollIntoViewIfNeeded();
  await expect(dialog.getByRole("link", { name: "Admin & library" })).toBeInViewport();
});

test("contrast: controls expose native focus outlines, high-contrast borders, and forced-colors outlines", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1586, height: 992 });
  await installReferenceApi(page, "section");
  await page.goto("/simple");
  const select = page.getByLabel(/^CT/);
  await select.selectOption("p:PHerc0175A:20250521115057");
  await page.getByRole("radio", { name: "Specific section", exact: true }).click();

  const zStart = page.getByLabel("Z start");
  await zStart.focus();
  await page.keyboard.press("Tab");
  const zEnd = page.getByLabel("Z end");
  await expect(zEnd).toBeFocused();

  const focusStyle = await zEnd.evaluate((el) => {
    const s = getComputedStyle(el);
    return {
      outlineStyle: s.outlineStyle,
      outlineWidth: s.outlineWidth,
      outlineColor: s.outlineColor,
      outlineOffset: s.outlineOffset,
    };
  });
  expect(focusStyle).toEqual({
    outlineStyle: "solid",
    outlineWidth: "2px",
    outlineColor: "rgb(90, 213, 191)",
    outlineOffset: "2px",
  });

  const selectStyle = await select.evaluate((el) => {
    const s = getComputedStyle(el);
    const icon = el.parentElement?.querySelector('[data-slot="native-select-icon"]');
    const iconStyle = icon ? getComputedStyle(icon) : null;
    return {
      borderColor: s.borderTopColor,
      iconOpacity: iconStyle?.opacity,
      iconColor: iconStyle?.color,
    };
  });
  expect(selectStyle).toEqual({
    borderColor: "rgb(102, 117, 138)",
    iconOpacity: "1",
    iconColor: "rgb(157, 171, 192)",
  });

  await page.emulateMedia({ forcedColors: "active" });
  const forcedFocus = await zEnd.evaluate((el) => {
    const s = getComputedStyle(el);
    return { outlineStyle: s.outlineStyle, outlineWidth: s.outlineWidth };
  });
  expect(forcedFocus.outlineStyle).toBe("solid");
  expect(forcedFocus.outlineWidth).toBe("2px");
});

test("semantics: Field bindings, multi-control fieldsets, and TableHead scope='col' hold across screens", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1586, height: 992 });
  await page.addInitScript(() => localStorage.setItem("studio.view", "expert"));
  await installReferenceApi(page, "full");

  // 1. Resources: upload file input binding, remote fieldset without nested labels, and TableHead scope="col"
  await page.goto("/resources");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(page.locator("label label")).toHaveCount(0);

  // Switch to Import assets -> Upload a file
  const importTab = page.getByRole("button", { name: "Import assets", exact: true });
  if ((await importTab.count()) > 0) await importTab.click();
  await page.getByLabel("Source", { exact: true }).selectOption("upload");
  const fileInput = page.getByLabel("File", { exact: true });
  await expect(fileInput).toHaveAttribute("type", "file");
  const fileDescribedBy = await fileInput.getAttribute("aria-describedby");
  expect(fileDescribedBy).toBeTruthy();
  await expect(page.locator(`[id="${fileDescribedBy}"]`)).toContainText("resumable parts");

  // Switch to Remote URL mode -> verify fieldset, legend, Source URL binding, and no nested <label>
  await page.getByLabel("Source", { exact: true }).selectOption("remote");
  const remoteGroup = page.getByRole("group", { name: "Remote source" });
  await expect(remoteGroup).toBeVisible();
  const sourceUrl = remoteGroup.getByLabel("Source URL", { exact: true });
  await expect(sourceUrl).toBeVisible();
  const urlDescribedBy = await sourceUrl.getAttribute("aria-describedby");
  expect(urlDescribedBy).toBeTruthy();
  await expect(page.locator(`[id="${urlDescribedBy}"]`)).toContainText("remote imports are disabled");
  await expect(remoteGroup.getByLabel(/Register metadata only/)).toBeVisible();
  await expect(page.locator("label label")).toHaveCount(0);

  // 2. Plan screen with run reference having both producer select and secondary path input
  const recipe = {
    id: "mesh.from_run",
    operation_id: "wf.mesh_extract",
    title: "Mesh from run",
    category: "module",
    runtime_requirements: {},
    defaults: {},
    notes: [],
    run_references: {
      field_run: ["wf.prepared_mesh"],
    },
    parameters: {
      type: "object",
      properties: {
        field_run: { type: "string" },
      },
      required: ["field_run"],
    },
  };
  const operation = {
    operation_id: "wf.mesh_extract",
    parameters: {
      field_run: { value_kind: "run_ref", producers: ["wf.prepared_mesh"] },
    },
  };
  await page.route("**/recipes", (route) => route.fulfill({ json: { recipes: [recipe] } }));
  await page.route("**/operations", (route) => route.fulfill({ json: { operations: [operation] } }));
  await page.goto("/plan?recipe=mesh.from_run");
  const refGroup = page.getByRole("group", { name: "field_run *" });
  await expect(refGroup).toBeVisible();
  await expect(refGroup.getByLabel("Producer run", { exact: true })).toBeVisible();
  await expect(refGroup.getByLabel("Level folder", { exact: true })).toBeVisible();
  await expect(page.locator("label label")).toHaveCount(0);

  // 3. Verify every TableHead renders scope="col" on Catalog, Runs, and Resources
  for (const routePath of ["/", "/runs", "/resources"]) {
    await page.goto(routePath);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    const tableHeads = page.locator('th[data-slot="table-head"]');
    const count = await tableHeads.count();
    if (count > 0) {
      for (let i = 0; i < count; i += 1) {
        await expect(tableHeads.nth(i)).toHaveAttribute("scope", "col");
      }
    }
  }
});

test("shell a11y: skip link, dynamic titles, sidebar disclosure ARIA, focus transfer, and fallback landmarks", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await installReferenceApi(page, "full");
  await page.addInitScript(() => {
    localStorage.setItem("studio.view", "expert");
  });

  await page.goto("/");
  await expect(page).toHaveTitle("Catalog - Winding Field Studio");

  // First Tab reveals the skip link and activating it focuses <main id="main-content">
  await page.keyboard.press("Tab");
  const skipLink = page.getByRole("link", { name: "Skip to main content" });
  await expect(skipLink).toBeFocused();
  await expect(skipLink).toBeVisible();
  await page.keyboard.press("Enter");
  await expect(page.locator("main#main-content")).toBeFocused();

  // Desktop sidebar toggle exposes aria-expanded and aria-controls="studio-sidebar"
  const toggle = page.getByRole("button", { name: "Toggle sidebar" });
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(toggle).toHaveAttribute("aria-controls", "studio-sidebar");
  await expect(page.locator("aside#studio-sidebar")).toBeVisible();
  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await expect(page.locator("aside#studio-sidebar")).toHaveCount(0);
  await toggle.click();
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await expect(page.locator("aside#studio-sidebar")).toBeVisible();

  // Navigating to a different pathname updates document.title and moves focus to <main>
  await page.getByRole("navigation", { name: "Workspace" }).getByRole("link", { name: "Assets", exact: true }).click();
  await expect(page).toHaveURL(/\/resources$/);
  await expect(page).toHaveTitle("Assets - Winding Field Studio");
  await expect(page.locator("main#main-content")).toBeFocused();

  // Browser Back moves focus to <main> and restores document.title
  await page.goBack();
  await expect(page).toHaveURL(/\/(#main-content)?$/);
  await expect(page).toHaveTitle("Catalog - Winding Field Studio");
  await expect(page.locator("main#main-content")).toBeFocused();

  // Unknown 404 route renders h1 inside <main> and sets "Page not found - Winding Field Studio"
  await page.goto("/unknown-route-404");
  await expect(page).toHaveTitle("Page not found - Winding Field Studio");
  await expect(page.locator("main#main-content h1")).toHaveText("This screen does not exist");

  // Empty projects fallback renders <main> and <h1> with descriptive document.title
  await page.route("**/v1/projects", (route) => route.fulfill({ json: { projects: [] } }));
  await page.goto("/");
  await expect(page).toHaveTitle("Create your first project - Winding Field Studio");
  await expect(page.locator("main#main-content h1")).toHaveText("Create your first project");
});
