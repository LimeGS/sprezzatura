import { expect, test } from "@playwright/test";
import { installReferenceApi } from "./fixtures/reference-ui";

test("shell: desktop header, workspace navigation and persistent mode", async ({ page }) => {
  await page.setViewportSize({ width: 1586, height: 992 });
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  await expect(page.getByRole("banner")).toContainText("Studio");
  await expect(page.getByRole("banner")).toContainText("WF Builder");
  await expect(page.getByRole("navigation", { name: "Workspace" }).getByRole("link")).toHaveText([
    "WF Builder",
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
  await expect(page.getByRole("region", { name: "Resource detail" })).toBeVisible();
  await expect(page.getByRole("button", { name: /Verify revision|Archive|Save changes/ })).toHaveCount(0);
  await page.getByRole("button", { name: "Import assets", exact: true }).click();
  await expect(page.getByText("Read-only role")).toBeVisible();
  await expect(page.getByRole("button", { name: "Upload and import" })).toHaveCount(0);
});

test("expert: shared controls remain semantic and pages fit desktop and tablet", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("studio.view", "expert"));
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
    outlineColor: "rgb(212, 212, 212)",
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
    borderColor: "rgb(110, 115, 115)",
    iconOpacity: "1",
    iconColor: "rgb(163, 163, 163)",
  });

  await page.emulateMedia({ forcedColors: "active" });
  const forcedFocus = await zEnd.evaluate((el) => {
    const s = getComputedStyle(el);
    return { outlineStyle: s.outlineStyle, outlineWidth: s.outlineWidth };
  });
  expect(forcedFocus.outlineStyle).toBe("solid");
  expect(forcedFocus.outlineWidth).toBe("2px");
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
  await page
    .getByRole("navigation", { name: "Workspace" })
    .getByRole("link", { name: "Resources", exact: true })
    .click();
  await expect(page).toHaveURL(/\/resources$/);
  await expect(page).toHaveTitle("Resources - Winding Field Studio");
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
  await expect(page).toHaveTitle("No project available - Winding Field Studio");
  await expect(page.locator("main#main-content h1")).toHaveText("No project available");
});
