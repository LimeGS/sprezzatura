import { expect, test, type Page } from "@playwright/test";
import { assets, installReferenceApi, project } from "./fixtures/reference-ui";

const manyResources = Array.from({ length: 24 }, (_, index) => ({
  ...assets[index % assets.length],
  id: `resource-${String(index).padStart(2, "0")}`,
  name: `${assets[index % assets.length].name} #${index + 1}`,
}));

const manyAuditEvents = Array.from({ length: 24 }, (_, index) => ({
  id: index + 1,
  project_id: project.id,
  action: `resource.verify.${index + 1}`,
  object_type: "resource",
  object_id: `resource-${String(index).padStart(2, "0")}`,
  actor: "admin",
  detail: { index: index + 1, status: "ok" },
  created_at: "2026-11-09T00:00:00Z",
}));

async function installStudioApis(page: Page, view: "simple" | "expert") {
  await installReferenceApi(page, "section", "admin");
  await page.addInitScript((mode) => {
    localStorage.setItem("studio.view", mode);
    localStorage.setItem("studio.project", "reference-project");
  }, view);

  await page.route("**/v1/**", async (route) => {
    const url = new URL(route.request().url());
    const { pathname } = url;

    if (pathname === "/v1/projects") return route.fulfill({ json: { projects: [project] } });
    if (pathname.endsWith("/resources"))
      return route.fulfill({ json: { resources: manyResources, next_cursor: null } });
    if (pathname.endsWith("/imports")) return route.fulfill({ json: { imports: [] } });
    if (pathname.endsWith("/input-coverage"))
      return route.fulfill({
        json: { status: "known", regions: [[0, 11904, 0, 8352, 0, 8352]], inputs: [], errors: [] },
      });
    if (pathname === "/v1/operations")
      return route.fulfill({
        json: {
          operations: [{ invocation: "run", resume: true }],
          native_operations: [{ invocation: "run", resume: true }],
        },
      });
    if (pathname === "/v1/capabilities")
      return route.fulfill({
        json: {
          engine: { cudss_authorized: false, surface_cuda_authorized: false, surface_cuda_probe_matches: false },
        },
      });
    if (pathname.endsWith("/engine/runs")) return route.fulfill({ json: { runs: [], next_cursor: null } });
    if (pathname.endsWith("/mesh-extractor/sources"))
      return route.fulfill({ json: { sources: [], default_source_id: null } });
    if (pathname === "/v1/admin/runtimes") return route.fulfill({ json: { runtimes: [] } });
    if (pathname === "/v1/admin/workers") return route.fulfill({ json: { workers: [] } });
    if (pathname.endsWith("/storage/roots"))
      return route.fulfill({
        json: {
          roots: [],
          usage: {
            total_bytes: 0,
            pinned_bytes: 0,
            reserved_bytes: 0,
            reclaimable_bytes: 0,
            free_bytes: 1_000_000,
          },
        },
      });
    if (pathname.endsWith("/storage/pins")) return route.fulfill({ json: { pins: [] } });
    if (pathname.endsWith("/storage/reservations")) return route.fulfill({ json: { reservations: [] } });
    if (pathname.endsWith("/archives")) return route.fulfill({ json: { archives: [] } });
    if (pathname.endsWith("/restores")) return route.fulfill({ json: { restores: [] } });
    if (pathname.endsWith("/bookmarks")) return route.fulfill({ json: { bookmarks: [] } });
    if (pathname === "/v1/admin/model-tools") return route.fulfill({ json: { model_tools: [] } });
    if (pathname === "/v1/admin/audit") return route.fulfill({ json: { events: manyAuditEvents } });
    if (pathname.endsWith("/runs")) return route.fulfill({ json: { runs: [], total: 0, next_cursor: null } });

    return route.fulfill({ status: 404, json: { message: `No fixture for ${pathname}` } });
  });
}

type OverlapFailure = {
  direction: "forward" | "reverse";
  step: number;
  tag: string;
  label: string;
  top: number;
  bottom: number;
  height: number;
  headerBottom: number;
};

async function checkTabbingInMain(
  page: Page,
  direction: "forward" | "reverse",
): Promise<{ checked: number; failures: OverlapFailure[] }> {
  const focusableSelector =
    'main a[href], main button:not(:disabled), main input:not(:disabled), main select:not(:disabled), main textarea:not(:disabled), main summary, main [tabindex]:not([tabindex="-1"])';

  const count = await page.evaluate(
    ({ selector, dir }) => {
      const items = Array.from(document.querySelectorAll<HTMLElement>(selector)).filter((el) => {
        const style = getComputedStyle(el);
        const rect = el.getBoundingClientRect();
        return style.visibility !== "hidden" && style.display !== "none" && rect.width > 0 && rect.height > 0;
      });
      if (items.length === 0) return 0;
      if (dir === "reverse") {
        window.scrollTo(0, document.documentElement.scrollHeight);
        items[items.length - 1].focus();
      } else {
        window.scrollTo(0, 0);
        items[0].focus();
      }
      return items.length;
    },
    { selector: focusableSelector, dir: direction },
  );

  expect(count).toBeGreaterThan(0);

  const failures: OverlapFailure[] = [];
  let checked = 0;

  for (let step = 0; step < Math.min(count + 5, 160); step += 1) {
    const state = await page.evaluate(() => {
      const active = document.activeElement as HTMLElement | null;
      const header = document.querySelector("header");
      if (!active || !header) return { inMain: false };
      const inMain = Boolean(active.closest("main"));
      if (!inMain) return { inMain: false };
      const rect = active.getBoundingClientRect();
      const headerRect = header.getBoundingClientRect();
      const label =
        active.getAttribute("aria-label") ||
        active.textContent?.trim().replace(/\s+/g, " ").slice(0, 40) ||
        active.getAttribute("name") ||
        active.id ||
        active.tagName;
      return {
        inMain: true,
        tag: active.tagName,
        role: active.getAttribute("role") ?? "",
        label,
        top: rect.top,
        bottom: rect.bottom,
        height: rect.height,
        headerBottom: headerRect.bottom,
        availableHeight: window.innerHeight - headerRect.bottom,
      };
    });

    if (!state.inMain) break;
    checked += 1;
    const isTallContainer = state.role === "tabpanel" && state.height! > state.availableHeight!;
    const fullyObscured = state.bottom! <= state.headerBottom! + 0.5;
    const partiallyObscured = !isTallContainer && state.top! < state.headerBottom! - 0.5;
    if (fullyObscured || partiallyObscured) {
      failures.push({
        direction,
        step,
        tag: state.tag!,
        label: state.label!,
        top: Math.round(state.top! * 10) / 10,
        bottom: Math.round(state.bottom! * 10) / 10,
        height: Math.round(state.height! * 10) / 10,
        headerBottom: Math.round(state.headerBottom! * 10) / 10,
      });
    }
    await page.keyboard.press(direction === "reverse" ? "Shift+Tab" : "Tab");
  }

  return { checked, failures };
}

test.describe("Focus visibility and sticky header scroll offsets", () => {
  test("root scroll-padding-top and sticky header height use shared CSS tokens", async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 720 });
    await installStudioApis(page, "simple");
    await page.goto("/simple");
    await expect(page.getByRole("banner")).toBeVisible();

    const metrics = await page.evaluate(() => {
      const rootStyle = getComputedStyle(document.documentElement);
      const header = document.querySelector("header")!;
      const initial = {
        headerHeightToken: rootStyle.getPropertyValue("--shell-header-height").trim(),
        scrollOffsetToken: rootStyle.getPropertyValue("--scroll-offset-top").trim(),
        htmlScrollPaddingTop: parseFloat(rootStyle.scrollPaddingTop),
        headerHeightPx: header.getBoundingClientRect().height,
      };
      document.documentElement.style.setProperty("--shell-header-height", "4rem");
      const updatedStyle = getComputedStyle(document.documentElement);
      const updated = {
        htmlScrollPaddingTop: parseFloat(updatedStyle.scrollPaddingTop),
        headerHeightPx: header.getBoundingClientRect().height,
      };
      document.documentElement.style.removeProperty("--shell-header-height");
      return { initial, updated };
    });

    expect(metrics.initial.headerHeightToken).toBe("3.5rem");
    expect(metrics.initial.scrollOffsetToken).toBe("calc(3.5rem + 1rem)");
    expect(metrics.initial.headerHeightPx).toBeCloseTo(56, 0);
    expect(metrics.initial.htmlScrollPaddingTop).toBeCloseTo(72, 0);
    expect(metrics.updated.headerHeightPx).toBeCloseTo(64, 0);
    expect(metrics.updated.htmlScrollPaddingTop).toBeCloseTo(80, 0);
  });

  for (const viewport of [
    { width: 1280, height: 720 },
    { width: 1280, height: 500 },
  ]) {
    test(`reverse tabbing never obscures focused controls at ${viewport.width}x${viewport.height}`, async ({
      page,
    }) => {
      await page.setViewportSize(viewport);
      const routes: Array<{ path: string; view: "simple" | "expert" }> = [
        { path: "/admin", view: "expert" },
        { path: "/resources", view: "expert" },
        { path: "/mesh-extractor", view: "simple" },
        { path: "/mesh-flattener", view: "simple" },
        { path: "/simple", view: "simple" },
      ];

      for (const { path, view } of routes) {
        await installStudioApis(page, view);
        await page.goto(path);
        await expect(page.getByRole("banner")).toBeVisible();
        await expect(page.locator("main")).toBeVisible();
        await expect(page.locator("main h1, main h2").first()).toBeVisible();

        const forward = await checkTabbingInMain(page, "forward");
        expect(forward.checked, `${path} should have focusable controls in main (forward)`).toBeGreaterThan(2);
        expect(
          forward.failures,
          `${path} at ${viewport.width}x${viewport.height} had obscured controls (forward)`,
        ).toEqual([]);

        const reverse = await checkTabbingInMain(page, "reverse");
        expect(reverse.checked, `${path} should have focusable controls in main (reverse)`).toBeGreaterThan(2);
        expect(
          reverse.failures,
          `${path} at ${viewport.width}x${viewport.height} had obscured controls (reverse)`,
        ).toEqual([]);
      }
    });
  }

  test("sticky table headers in Resources and Admin never obscure focused row controls", async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 720 });
    await installStudioApis(page, "expert");

    for (const { path, tableLabel, rowControlSelector } of [
      { path: "/resources", tableLabel: "Resources", rowControlSelector: "tbody button" },
      { path: "/admin?tab=audit", tableLabel: "Audit events", rowControlSelector: "tbody summary" },
    ]) {
      await page.goto(path);
      const table = page.getByRole("table", { name: tableLabel });
      await expect(table).toBeVisible();

      const setup = await table.evaluate((tableEl, selector) => {
        const container = tableEl.closest('[data-slot="table-container"]') as HTMLElement | null;
        if (!container) return { ok: false, reason: "missing table-container" };
        const parentStyle = container.parentElement ? getComputedStyle(container.parentElement) : null;
        const containerStyle = getComputedStyle(container);
        const controls = Array.from(tableEl.querySelectorAll<HTMLElement>(selector));
        // Scroll table container to the bottom and focus the last row control
        container.scrollIntoView({ block: "center" });
        container.scrollTop = container.scrollHeight;
        controls[controls.length - 1]?.focus();
        const thead = tableEl.querySelector("thead");
        const containerRect = container.getBoundingClientRect();
        const theadRect = thead?.getBoundingClientRect();
        return {
          ok: true,
          scrollHeight: container.scrollHeight,
          clientHeight: container.clientHeight,
          scrollTop: container.scrollTop,
          scrollPaddingTop: parseFloat(containerStyle.scrollPaddingTop),
          parentOverflowY: parentStyle?.overflowY ?? "",
          theadStickyDelta: theadRect ? Math.abs(theadRect.top - containerRect.top) : -1,
          controlCount: controls.length,
        };
      }, rowControlSelector);

      expect(setup.ok, `${path}: container setup`).toBe(true);
      expect(setup.scrollHeight, `${path}: table should overflow vertically`).toBeGreaterThan(setup.clientHeight!);
      expect(setup.scrollTop, `${path}: table should scroll`).toBeGreaterThan(0);
      expect(setup.scrollPaddingTop, `${path}: table container should set scroll-padding-top`).toBeGreaterThanOrEqual(
        50,
      );
      expect(setup.parentOverflowY, `${path}: should not have nested scroll container`).not.toBe("auto");
      expect(setup.parentOverflowY, `${path}: should not have nested scroll container`).not.toBe("scroll");
      expect(setup.theadStickyDelta, `${path}: sticky thead should stay pinned to container top`).toBeLessThanOrEqual(
        2,
      );

      const failures: Array<{ step: number; top: number; theadBottom: number; headerBottom: number }> = [];
      for (let step = 0; step < Math.min(setup.controlCount!, 20); step += 1) {
        const result = await table.evaluate((tableEl) => {
          const active = document.activeElement as HTMLElement | null;
          const thead = tableEl.querySelector("thead");
          const header = document.querySelector("header");
          if (!active || !tableEl.contains(active) || !thead || !header) return { inside: false };
          return {
            inside: true,
            top: active.getBoundingClientRect().top,
            theadBottom: thead.getBoundingClientRect().bottom,
            headerBottom: header.getBoundingClientRect().bottom,
          };
        });
        if (!result.inside) break;
        if (result.top! < result.theadBottom! - 0.5 || result.top! < result.headerBottom! - 0.5) {
          failures.push({
            step,
            top: Math.round(result.top! * 10) / 10,
            theadBottom: Math.round(result.theadBottom! * 10) / 10,
            headerBottom: Math.round(result.headerBottom! * 10) / 10,
          });
        }
        await page.keyboard.press("Shift+Tab");
      }

      expect(failures, `${path}: focused table row controls were obscured`).toEqual([]);
    }
  });

  test("Simple step anchors and xl sticky sidebar clear the sticky header", async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 720 });
    await installStudioApis(page, "simple");
    await page.goto("/simple");
    await expect(page.getByRole("navigation", { name: "Steps" })).toBeVisible();

    await page.evaluate(() => window.scrollTo(0, 400));
    const sidebarMetrics = await page.evaluate(() => {
      const header = document.querySelector("header")!;
      const nav = document.querySelector('nav[aria-label="Steps"]')!;
      return {
        headerBottom: header.getBoundingClientRect().bottom,
        sidebarTop: nav.getBoundingClientRect().top,
      };
    });
    expect(sidebarMetrics.sidebarTop).toBeGreaterThanOrEqual(sidebarMetrics.headerBottom + 15);

    const stepLinks = page.getByRole("navigation", { name: "Steps" }).getByRole("link");
    const lastStepHref = await stepLinks.last().getAttribute("href");
    expect(lastStepHref).toBeTruthy();
    await stepLinks.last().click();

    await expect
      .poll(async () => {
        return page.evaluate((href) => {
          const id = href.replace(/^#/, "");
          const section = document.getElementById(id);
          const header = document.querySelector("header");
          if (!section || !header) return -999;
          return section.getBoundingClientRect().top - header.getBoundingClientRect().bottom;
        }, lastStepHref!);
      })
      .toBeGreaterThanOrEqual(0);
  });
});
