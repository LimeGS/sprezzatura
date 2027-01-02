import { expect, test, type Page } from "@playwright/test";

interface MockOptions {
  role: "admin" | "operator" | "viewer";
  system?: "Linux" | "Darwin";
}

async function installAdminApis(page: Page, { role, system = "Linux" }: MockOptions) {
  const project = {
    id: "proj-1",
    slug: "winding-field",
    name: "Winding Field",
    description: "Scroll reconstruction workspace",
    created_by: "elena",
    created_at: "2026-01-01T00:00:00Z",
    role,
  };

  const resources = [
    {
      id: "res-afv-1",
      project_id: project.id,
      name: "Scroll 1 fibres",
      kind: "fibres_afv",
      status: "AVAILABLE",
      tags: ["scroll-1"],
      created_by: "elena",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      latest_revision_id: "rev-afv-1",
      latest_revision_no: 1,
      verification_scope: "sha256",
      source: { kind: "local", uri: "/data/scroll1/fibres.afv" },
    },
    {
      id: "res-mesh-3",
      project_id: project.id,
      name: "Scroll 1 mesh v3",
      kind: "mesh",
      status: "AVAILABLE",
      tags: ["scroll-1", "mesh"],
      created_by: "elena",
      created_at: "2026-01-02T00:00:00Z",
      updated_at: "2026-01-02T00:00:00Z",
      latest_revision_id: "rev-mesh-3",
      latest_revision_no: 3,
      verification_scope: "sha256",
      source: { kind: "local", uri: "/data/scroll1/mesh_v3.obj" },
    },
  ];

  const runs = [
    {
      id: "run-baseline-1",
      project_id: project.id,
      name: "Baseline field solve",
      operation_id: "wf.run",
      recipe_revision_id: "rr-1",
      state: "COMPLETED",
      execution_state: "COMPLETED",
      requested_goal: "field",
      publication_state: "PUBLISHED",
      numerical_state: "UNMEASURED",
      physical_review: "UNREVIEWED",
      revision: 1,
      stop_requested: false,
      created_by: "marcus",
      created_at: "2026-01-02T00:00:00Z",
      updated_at: "2026-01-02T00:00:00Z",
      attempt_count: 1,
      latest_attempt: null,
      allowed_actions: [],
      frozen_request: {},
      plan_id: null,
    },
  ];

  const artifacts = [
    {
      id: "art-sheet-a4",
      project_id: project.id,
      run_id: "run-baseline-1",
      run_name: "Baseline field solve",
      kind: "tifxyz_tiff",
      relative_path: "sheets/flattened_a4.tif",
      sha256: "a".repeat(64),
      bytes: 4_194_304,
      schema: null,
      verified: true,
      metadata: {},
      raw_preserved: true,
      created_at: "2026-01-02T00:00:00Z",
    },
  ];

  const bookmarks = [
    {
      id: "bm-1",
      project_id: project.id,
      name: "Scroll 1 mesh v3",
      target_type: "resource",
      target_id: "res-mesh-3",
      view: {},
      created_by: "Elena Vance",
      created_at: "2026-01-03T00:00:00Z",
    },
    {
      id: "bm-2",
      project_id: project.id,
      name: "Baseline field solve",
      target_type: "run",
      target_id: "run-baseline-1",
      view: {},
      created_by: "Marcus Chen",
      created_at: "2026-01-03T00:00:00Z",
    },
  ];

  await page.addInitScript(() => {
    localStorage.setItem("studio.view", "expert");
    localStorage.setItem("studio.project", "proj-1");
  });

  await page.route("**/v1/**", async (route) => {
    const url = new URL(route.request().url());
    const pathname = url.pathname;
    const method = route.request().method();

    if (pathname === "/v1/projects") {
      return route.fulfill({ json: { projects: [project] } });
    }
    if (pathname === "/v1/capabilities") {
      return route.fulfill({
        json: {
          contract_digest: "abc",
          cli: { commit: "deadbeef", dirty: false, operation_count: 4 },
          core: { pinned_revision: "deadbeef", matches_pinned_revision: true, root: "/app", dirty: false },
          accelerators: {
            cpu: {
              available: true,
              qualified: false,
              note: `CPU path on x86_64/${system}; timing qualification pending.`,
            },
          },
          runtime: {},
        },
      });
    }
    if (pathname === "/v1/admin/runtimes") {
      return route.fulfill({
        json: {
          runtimes: [
            {
              id: "rt-1",
              name: "cpu-local",
              kind: "cpu",
              platform: system.toLowerCase(),
              python_executable: "/opt/venv/bin/python",
              cli_executable: "/opt/venv/bin/winding-field",
              cuda: false,
              status: "AVAILABLE",
              capabilities: {},
            },
          ],
        },
      });
    }
    if (pathname === "/v1/admin/workers") {
      return route.fulfill({
        json: {
          workers: [
            {
              id: "native",
              name: "studio-worker-1",
              status: "ONLINE",
              hostname: "linux-box-01",
              last_heartbeat: "2026-01-03T00:00:00Z",
              started_at: "2026-01-01T00:00:00Z",
              capabilities: {},
            },
          ],
        },
      });
    }
    if (pathname === `/v1/projects/${project.id}/storage/roots`) {
      return route.fulfill({
        json: {
          roots: [
            {
              id: "root-1",
              name: "managed-data",
              kind: "workspace",
              path: "/var/studio/data",
              managed: true,
              read_only: false,
              free_bytes: 500 * 1024 ** 3,
            },
          ],
          usage: {
            workspace_bytes: 4.2 * 1024 ** 3,
            published_bytes: 2.0 * 1024 ** 3,
            reserved_bytes: 1.1 * 1024 ** 3,
            run_count: 12,
            pin_count: 3,
          },
        },
      });
    }
    if (pathname === `/v1/projects/${project.id}/storage/pins`) {
      return route.fulfill({
        json: {
          pins: [
            { id: "pin-1", revision_id: "rev-mesh-3-abcdef", reason: "release", created_by: "elena" },
            { id: "pin-2", revision_id: "rev-afv-1-123456", reason: "baseline", created_by: "marcus" },
            { id: "pin-3", revision_id: "rev-ct-1-789012", reason: "reference", created_by: "elena" },
          ],
        },
      });
    }
    if (pathname === `/v1/projects/${project.id}/storage/reservations`) {
      return route.fulfill({ json: { reservations: [] } });
    }
    if (pathname === `/v1/projects/${project.id}/archives`) {
      return route.fulfill({ json: { archives: [] } });
    }
    if (pathname === `/v1/projects/${project.id}/restores`) {
      return route.fulfill({ json: { restores: [] } });
    }
    if (pathname === `/v1/projects/${project.id}/bookmarks`) {
      if (method === "POST") {
        const body = route.request().postDataJSON() as {
          name: string;
          target_type: string;
          target_id: string;
        };
        const created = {
          id: `bm-${bookmarks.length + 1}`,
          project_id: project.id,
          name: body.name,
          target_type: body.target_type,
          target_id: body.target_id,
          view: {},
          created_by: "Studio User",
          created_at: "2026-01-04T00:00:00Z",
        };
        bookmarks.push(created);
        return route.fulfill({ json: created });
      }
      return route.fulfill({ json: { bookmarks } });
    }
    if (pathname === `/v1/projects/${project.id}/resources`) {
      return route.fulfill({ json: { resources, next_cursor: null } });
    }
    if (pathname === `/v1/projects/${project.id}/resources/res-mesh-3`) {
      return route.fulfill({
        json: {
          ...resources[1],
          latest_revision: {
            id: "rev-mesh-3",
            resource_id: "res-mesh-3",
            resource_name: "Scroll 1 mesh v3",
            resource_kind: "mesh",
            resource_status: "AVAILABLE",
            revision_no: 3,
            content_sha256: "b".repeat(64),
            bytes: 128 * 1024 * 1024,
            media_type: "model/obj",
            schema: null,
            scientific_metadata: {},
            raw_receipt_preserved: true,
            created_by: "elena",
            created_at: "2026-01-02T00:00:00Z",
            geometry: null,
            locations: [],
            verifications: [],
          },
          revisions: [],
        },
      });
    }
    if (pathname === `/v1/projects/${project.id}/imports`) {
      return route.fulfill({ json: { imports: [] } });
    }
    if (pathname === `/v1/projects/${project.id}/runs`) {
      return route.fulfill({ json: { runs, total: runs.length, next_cursor: null } });
    }
    if (pathname === `/v1/projects/${project.id}/artifacts`) {
      return route.fulfill({ json: { artifacts } });
    }
    if (pathname === "/v1/admin/model-tools") {
      return route.fulfill({ json: { model_tools: [] } });
    }
    if (pathname === "/v1/admin/audit") {
      return route.fulfill({ json: { events: [] } });
    }
    return route.fulfill({ json: {} });
  });
}

test("admin sees 5 role-gated tabs, linux platform default, searchable bookmark picker, and resource deep-link", async ({
  page,
}) => {
  await installAdminApis(page, { role: "admin", system: "Linux" });
  await page.goto("/admin");

  const tabs = page.getByRole("tab");
  await expect(tabs).toHaveCount(5);
  await expect(page.getByRole("tab", { name: "Runtimes & Workers" })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByLabel("Platform")).toHaveValue("linux");

  // Switch to Bookmarks tab via keyboard and verify URL query param sync
  await page.getByRole("tab", { name: "Runtimes & Workers" }).focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: "Storage & Archives" })).toHaveAttribute("aria-selected", "true");
  await page.getByRole("tab", { name: "Bookmarks" }).click();
  await expect(page).toHaveURL(/\/admin\?tab=bookmarks/);
  await expect(page.getByRole("heading", { name: /Saved bookmarks · 2/ })).toBeVisible();

  // Search and pick a resource by name without entering a raw UUID
  await page.getByLabel("Name").fill("Scroll 1 fibres quicklink");
  await page.getByLabel("Search resources").fill("fibres");
  await page.getByLabel("Target item").selectOption("res-afv-1");
  await page.getByRole("button", { name: "Add bookmark" }).click();
  await expect(page.getByRole("link", { name: "Scroll 1 fibres quicklink" })).toBeVisible();

  // Verify optional manual ID fallback toggle works
  await page.getByRole("button", { name: "Enter ID manually" }).click();
  await expect(page.getByLabel("Target id")).toBeVisible();
  await page.getByRole("button", { name: "Pick from list" }).click();
  await expect(page.getByLabel("Target item")).toBeVisible();

  // Click a resource bookmark and verify /resources?resource=<id> keeps All tab selected and opens detail panel
  await page.getByRole("link", { name: "Scroll 1 mesh v3" }).click();
  await expect(page).toHaveURL(/\/resources\?resource=res-mesh-3/);
  await expect(page.getByRole("tab", { name: /^All\s+\d+$/ })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("region", { name: "Asset detail" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Scroll 1 mesh v3" })).toBeVisible();
});

test("viewer sees only 2 project tabs and project stat cards without blank Runtimes or Workers", async ({ page }) => {
  await installAdminApis(page, { role: "viewer" });
  await page.goto("/admin");

  const main = page.locator("main");
  const tabs = page.getByRole("tab");
  await expect(tabs).toHaveCount(2);
  await expect(page.getByRole("tab", { name: "Storage & Archives" })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("tab", { name: "Bookmarks" })).toBeVisible();

  // No blank Runtimes or Workers stat cards
  await expect(main.getByText("Runtimes", { exact: true })).toHaveCount(0);
  await expect(main.getByText("Workers", { exact: true })).toHaveCount(0);
  await expect(main.getByText("Workspace", { exact: true })).toBeVisible();
  await expect(main.getByText("Reserved", { exact: true })).toBeVisible();
  await expect(main.getByText("Pins", { exact: true })).toBeVisible();
  await expect(main.getByText("Bookmarks", { exact: true }).first()).toBeVisible();

  // Attempting to visit an admin-only tab falls back to Storage & Archives
  await page.goto("/admin?tab=audit");
  await expect(page.getByRole("tab", { name: "Storage & Archives" })).toHaveAttribute("aria-selected", "true");
});
