import { expect, test, type Page } from "@playwright/test";

const PROJECT = {
  id: "native-project",
  name: "Native project",
  slug: "native",
  description: null,
  role: "admin",
  created_by: "dev",
  created_at: "2026-11-09T00:00:00Z",
};

const ENGINE_RUNS = [
  {
    run_id: "eng_01j9k2m4",
    attempt_id: "att_01",
    operation: "run",
    command: "run",
    status: "RUNNING",
    submitted_at: "2026-11-09T14:20:00Z",
  },
  {
    run_id: "eng_01j9k1p8",
    attempt_id: "att_02",
    operation: "extract-sheet",
    command: "extract-sheet",
    status: "SUCCEEDED",
    submitted_at: "2026-11-09T14:05:00Z",
  },
  {
    run_id: "eng_01j9j8x2",
    attempt_id: "att_03",
    operation: "reconstruct",
    command: "reconstruct",
    status: "SUCCEEDED",
    submitted_at: "2026-11-09T13:15:00Z",
  },
  {
    run_id: "eng_01j9j4c9",
    attempt_id: "att_04",
    operation: "run",
    command: "run",
    status: "FAILED",
    submitted_at: "2026-11-08T17:48:00Z",
  },
];

async function installNativeApi(page: Page) {
  await page.addInitScript(() => {
    localStorage.setItem("studio.view", "simple");
    localStorage.setItem("studio.project", "native-project");
  });
  await page.route("**/v1/**", async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname;
    if (path === "/v1/projects") {
      return route.fulfill({ json: { projects: [PROJECT] } });
    }
    if (path === "/v1/operations") {
      return route.fulfill({
        json: {
          operations: [
            {
              invocation: "run",
              summary: "Run full native pipeline",
              budget: "iterations",
              stages: true,
              resume: true,
              resume_stages: true,
              keep_sweeps: true,
              verify: true,
            },
          ],
          native_operations: [
            {
              invocation: "run",
              summary: "Run full native pipeline",
              budget: "iterations",
              stages: true,
              resume: true,
              resume_stages: true,
              keep_sweeps: true,
              verify: true,
            },
          ],
        },
      });
    }
    if (path === "/v1/capabilities") {
      return route.fulfill({
        json: {
          engine: { worker_status: "ONLINE", queue: "native" },
        },
      });
    }
    if (path === `/v1/projects/${PROJECT.id}/engine/runs`) {
      const statusParam = (url.searchParams.get("status") ?? "").trim().toUpperCase();
      const qParam = (url.searchParams.get("q") ?? "").trim().toLowerCase();
      const filtered = ENGINE_RUNS.filter((run) => {
        if (statusParam && run.status.toUpperCase() !== statusParam) return false;
        if (
          qParam &&
          !run.run_id.toLowerCase().includes(qParam) &&
          !run.operation.toLowerCase().includes(qParam) &&
          !run.command.toLowerCase().includes(qParam)
        ) {
          return false;
        }
        return true;
      });
      return route.fulfill({ json: { runs: filtered, next_cursor: null } });
    }
    if (path.startsWith(`/v1/projects/${PROJECT.id}/engine/runs/`)) {
      const rest = path.slice(`/v1/projects/${PROJECT.id}/engine/runs/`.length);
      const [runId, sub, _attemptId, detail] = rest.split("/");
      const found = ENGINE_RUNS.find((r) => r.run_id === runId) ?? ENGINE_RUNS[0];
      if (!sub) {
        return route.fulfill({
          json: {
            ...found,
            binary_sha256: "a".repeat(64),
            products: {},
          },
        });
      }
      if (sub === "attempts" && !detail) {
        return route.fulfill({ json: { attempts: [], next_cursor: null } });
      }
      if (sub === "attempts" && detail === "events") {
        return route.fulfill({
          json: {
            attempt_id: found.attempt_id,
            status: found.status,
            terminal: found.status === "SUCCEEDED" || found.status === "FAILED",
            events: [],
            next_cursor: null,
            diagnostic: null,
          },
        });
      }
      if (sub === "attempts" && detail === "logs") {
        return route.fulfill({
          json: {
            attempt_id: found.attempt_id,
            status: found.status,
            terminal: found.status === "SUCCEEDED" || found.status === "FAILED",
            logs: [],
            next_cursor: null,
            diagnostic: null,
          },
        });
      }
      if (sub === "products") {
        return route.fulfill({ json: { attempt_id: found.attempt_id, items: [], next_cursor: null } });
      }
      return route.fulfill({ json: {} });
    }
    if (path === `/v1/projects/${PROJECT.id}/resources`) {
      return route.fulfill({ json: { resources: [], next_cursor: null } });
    }
    if (path === `/v1/projects/${PROJECT.id}/imports`) {
      return route.fulfill({ json: { imports: [] } });
    }
    if (path === `/v1/projects/${PROJECT.id}/artifacts`) {
      return route.fulfill({ json: { artifacts: [], next_cursor: null } });
    }
    if (path === `/v1/projects/${PROJECT.id}/runs`) {
      return route.fulfill({ json: { runs: [], total: 0, next_cursor: null } });
    }
    if (path === `/v1/projects/${PROJECT.id}/storage/roots`) {
      return route.fulfill({ json: { roots: [], usage: { total_bytes: 0, by_tier: {} } } });
    }
    if (path === `/v1/projects/${PROJECT.id}/storage/pins`) {
      return route.fulfill({ json: { pins: [] } });
    }
    if (path === `/v1/projects/${PROJECT.id}/storage/reservations`) {
      return route.fulfill({ json: { reservations: [] } });
    }
    if (path === `/v1/projects/${PROJECT.id}/archives`) {
      return route.fulfill({ json: { archives: [] } });
    }
    if (path === `/v1/projects/${PROJECT.id}/restores`) {
      return route.fulfill({ json: { restores: [] } });
    }
    if (path === `/v1/projects/${PROJECT.id}/bookmarks`) {
      return route.fulfill({ json: { bookmarks: [] } });
    }
    if (path === "/v1/admin/runtimes") {
      return route.fulfill({ json: { runtimes: [] } });
    }
    if (path === "/v1/admin/workers") {
      return route.fulfill({ json: { workers: [] } });
    }
    if (path === "/v1/admin/model-tools") {
      return route.fulfill({ json: { model_tools: [] } });
    }
    if (path === "/v1/admin/audit") {
      return route.fulfill({ json: { events: [] } });
    }
    return route.fulfill({ json: {} });
  });
}

test.use({ viewport: { width: 1440, height: 960 } });

test("native mode renders two-group sidebar, dedicated NativeRunsScreen, filters, and opens run detail", async ({
  page,
}) => {
  await installNativeApi(page);
  await page.goto("/runs");

  const header = page.locator("header");
  await expect(header).toContainText("Studio");
  await expect(header).toContainText("Runs");
  await expect(header.getByRole("radiogroup", { name: "Studio view" })).toHaveCount(0);

  const nav = page.locator("aside nav");
  await expect(nav).toContainText("Workspace");
  await expect(nav).toContainText("System");
  await expect(nav.getByRole("link", { name: "Runs" })).toHaveAttribute("aria-current", "page");
  await expect(nav.getByRole("link", { name: "C++ engine" })).toBeVisible();
  await expect(nav.getByRole("link", { name: "Mesh extractor" })).toBeVisible();
  await expect(nav.getByRole("link", { name: "Mesh flattener" })).toBeVisible();
  await expect(nav.getByRole("link", { name: "Mesh viewer" })).toBeVisible();
  await expect(nav.getByRole("link", { name: "Resources" })).toBeVisible();
  await expect(nav.getByRole("link", { name: "Explorer" })).toBeVisible();
  await expect(nav.getByRole("link", { name: "Admin & library" })).toBeVisible();

  await expect(page.getByRole("heading", { name: "Runs", exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "New C++ run" })).toHaveAttribute("href", "/engine");
  const rows = page.getByRole("table", { name: "Native engine runs" }).locator("tbody tr");
  await expect(rows).toHaveCount(4);

  // Filter by status (Completed -> SUCCEEDED)
  await page.getByLabel("Filter by status").selectOption("SUCCEEDED");
  await expect(rows).toHaveCount(2);
  await expect(page.getByText("2 matching runs")).toBeVisible();

  // Filter by operation or run ID
  await page.getByLabel("Filter by operation or run ID").fill("extract-sheet");
  await expect(rows).toHaveCount(1);
  await expect(page.getByText("1 matching run")).toBeVisible();
  await expect(rows.first()).toContainText("eng_01j9k1p8");

  // Clear filters resets status and search and reloads all runs
  await page.getByRole("button", { name: "Clear filters" }).click();
  await expect(rows).toHaveCount(4);

  // Re-filter and open run directly in /engine?run=<id>
  await page.getByLabel("Filter by status").selectOption("SUCCEEDED");
  await page.getByLabel("Filter by operation or run ID").fill("extract-sheet");
  await expect(rows).toHaveCount(1);
  await rows.first().getByRole("link", { name: "extract-sheet" }).click();
  await expect(page).toHaveURL(/\/engine\?run=eng_01j9k1p8$/);
  await expect(header).toContainText("C++ engine");
  await expect(nav.getByRole("link", { name: "C++ engine" })).toHaveAttribute("aria-current", "page");
});

test("native mode highlights Explorer and Admin & library with accurate breadcrumbs", async ({ page }) => {
  await installNativeApi(page);
  await page.goto("/explorer");

  const header = page.locator("header");
  const nav = page.locator("aside nav");
  await expect(header).toContainText("Explorer");
  await expect(nav.getByRole("link", { name: "Explorer" })).toHaveAttribute("aria-current", "page");

  await nav.getByRole("link", { name: "Admin & library" }).click();
  await expect(page).toHaveURL(/\/admin$/);
  await expect(header).toContainText("Admin & library");
  await expect(nav.getByRole("link", { name: "Admin & library" })).toHaveAttribute("aria-current", "page");
});

test("native mode normalizes legacy routes and brand logo clicks to /engine", async ({ page }) => {
  await installNativeApi(page);

  for (const legacyPath of ["/", "/simple", "/plan", "/experiments"]) {
    await page.goto(legacyPath);
    await expect(page).toHaveURL(/\/engine$/);
    await expect(page.locator("header")).toContainText("C++ engine");
    await expect(page.locator("aside nav").getByRole("link", { name: "C++ engine" })).toHaveAttribute(
      "aria-current",
      "page",
    );
  }

  // Navigate to Runs, then click brand logo to return to /engine
  await page.locator("aside nav").getByRole("link", { name: "Runs" }).click();
  await expect(page).toHaveURL(/\/runs$/);
  await page.locator("aside a").first().click();
  await expect(page).toHaveURL(/\/engine$/);
  await expect(page.locator("header")).toContainText("C++ engine");
});

test("native mode keeps local view toggle on Resources without redirecting away", async ({ page }) => {
  await installNativeApi(page);
  await page.goto("/resources");

  await expect(page.locator("header")).toContainText("Resources");
  await expect(page.locator("header").getByRole("radiogroup", { name: "Studio view" })).toHaveCount(0);

  const localToggle = page.locator("main").getByRole("radiogroup", { name: "Studio view" });
  await expect(localToggle).toBeVisible();
  await localToggle.getByRole("radio", { name: "Expert" }).click();
  await expect(page).toHaveURL(/\/resources$/);
  await expect(page.getByRole("heading", { name: "Measured inputs, with provenance" })).toBeVisible();
});
