import { expect, test, type Page } from "@playwright/test";

interface MockProject {
  id: string;
  slug: string;
  name: string;
  description: string | null;
  created_by: string;
  created_at: string;
  role: string;
}

async function installOnboardingMockApi(
  page: Page,
  options: {
    initialProjects: MockProject[];
    resourcesByProject?: Record<string, Array<Record<string, unknown>>>;
    workerStatus?: string;
  },
) {
  const projects: MockProject[] = [...options.initialProjects];
  const resourcesByProject = options.resourcesByProject ?? {};
  const workerStatus = options.workerStatus ?? "ONLINE";

  await page.route("**/v1/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const pathname = url.pathname;
    const method = request.method();

    if (pathname === "/v1/projects" && method === "GET") {
      return route.fulfill({ json: { projects } });
    }

    if (pathname === "/v1/projects" && method === "POST") {
      const body = request.postDataJSON() as { name: string; slug: string; description?: string | null };
      if (projects.some((p) => p.slug === body.slug) || body.slug === "taken-slug") {
        return route.fulfill({
          status: 409,
          json: { error: { code: "PROJECT_SLUG_TAKEN", message: "project slug already exists" } },
        });
      }
      const created: MockProject = {
        id: `proj-${projects.length + 1}`,
        slug: body.slug,
        name: body.name,
        description: body.description ?? null,
        created_by: "dev",
        created_at: "2026-06-01T12:00:00Z",
        role: "admin",
      };
      projects.push(created);
      return route.fulfill({ status: 201, json: created });
    }

    if (pathname === "/v1/capabilities") {
      return route.fulfill({
        json: {
          contract_digest: "abc",
          cli: { commit: "abc", dirty: false, operation_count: 1 },
          core: { pinned_revision: "abc", matches_pinned_revision: true, root: "/core", dirty: false },
          accelerators: {},
          runtime: {},
          engine: { queue: "native", worker_status: workerStatus, cuda_probe_matches: false },
        },
      });
    }

    if (pathname === "/v1/operations") {
      const operations = [
        {
          invocation: "run",
          summary: "Run full native pipeline",
          budget: "iterations",
          stages: true,
          resume: true,
          resume_stages: true,
          keep_sweeps: true,
          verify: true,
          input_fields: ["ct.npy"],
        },
        {
          invocation: "extract-sheet",
          summary: "Extract surface sheet",
          budget: null,
          stages: false,
          resume: false,
          resume_stages: false,
          keep_sweeps: false,
          verify: false,
          input_fields: ["field.npy"],
        },
        {
          invocation: "doctor",
          summary: "System check",
          budget: null,
          stages: false,
          resume: false,
          resume_stages: false,
          keep_sweeps: false,
          verify: false,
          input_fields: [],
        },
      ];
      return route.fulfill({ json: { operations, native_operations: operations } });
    }

    const resourcesMatch = pathname.match(/^\/v1\/projects\/([^/]+)\/resources$/);
    if (resourcesMatch) {
      const projectId = resourcesMatch[1];
      return route.fulfill({ json: { resources: resourcesByProject[projectId] ?? [], next_cursor: null } });
    }

    if (/^\/v1\/projects\/[^/]+\/imports$/.test(pathname)) {
      return route.fulfill({ json: { imports: [] } });
    }

    if (/^\/v1\/projects\/[^/]+\/engine\/runs$/.test(pathname)) {
      return route.fulfill({ json: { runs: [], next_cursor: null } });
    }

    if (/^\/v1\/projects\/[^/]+\/runs$/.test(pathname)) {
      return route.fulfill({ json: { runs: [], next_cursor: null } });
    }

    if (/^\/v1\/projects\/[^/]+\/artifacts$/.test(pathname)) {
      return route.fulfill({ json: { artifacts: [] } });
    }

    return route.fulfill({ json: {} });
  });
}

test("first-run project creation handles 409 slug conflict and enters Studio immediately", async ({ page }) => {
  await installOnboardingMockApi(page, { initialProjects: [] });
  await page.goto("/resources");

  await expect(page.getByRole("heading", { name: "Create your first project" })).toBeVisible();

  await page.getByLabel("Project name").fill("Scroll 1");
  await expect(page.getByLabel("Project slug")).toHaveValue("scroll-1");

  // Trigger 409 PROJECT_SLUG_TAKEN and verify inline field error
  await page.getByLabel("Project slug").fill("taken-slug");
  await page.getByRole("button", { name: "Create project" }).click();
  await expect(page.getByText("This project slug is already taken. Choose another slug.")).toBeVisible();

  // Fix slug and create project
  await page.getByLabel("Project slug").fill("scroll-1");
  await page.getByLabel("Description").fill("First scroll workspace");
  await page.getByRole("button", { name: "Create project" }).click();

  // Enters Studio immediately with active project in Shell switcher
  const switcher = page.getByRole("combobox", { name: "Active project" });
  await expect(switcher).toBeVisible();
  await expect(switcher).toHaveValue("proj-1");
  await expect(page.getByRole("heading", { name: "Assets", exact: true })).toBeVisible();
});

test("Shell project switcher switches projects, persists across reload, and creates new projects", async ({ page }) => {
  const scroll1: MockProject = {
    id: "proj-1",
    slug: "scroll-1",
    name: "Scroll 1",
    description: null,
    created_by: "dev",
    created_at: "2026-06-01T12:00:00Z",
    role: "admin",
  };
  const scroll2: MockProject = {
    id: "proj-2",
    slug: "scroll-2",
    name: "Scroll 2",
    description: null,
    created_by: "dev",
    created_at: "2026-06-02T12:00:00Z",
    role: "admin",
  };
  await installOnboardingMockApi(page, {
    initialProjects: [scroll1, scroll2],
    resourcesByProject: {
      "proj-1": [],
      "proj-2": [
        {
          id: "res-2",
          project_id: "proj-2",
          name: "Scroll2 CT",
          kind: "ct",
          component_kind: "ct",
          status: "AVAILABLE",
          tags: [],
          created_by: "dev",
          created_at: "2026-06-02T12:00:00Z",
          updated_at: "2026-06-02T12:00:00Z",
          latest_revision_id: "rev-2",
          latest_revision_no: 1,
          verification_scope: null,
        },
      ],
    },
  });

  await page.goto("/resources");
  const switcher = page.getByRole("combobox", { name: "Active project" });
  await expect(switcher).toHaveValue("proj-1");

  // Empty project: Import assets auto-expands, Import first asset focuses the form
  const importToggle = page.getByRole("button", { name: "Import assets", exact: true });
  await expect(importToggle).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByRole("button", { name: "Import history", exact: true })).toHaveAttribute(
    "aria-expanded",
    "false",
  );
  await page.getByRole("button", { name: "Import first asset" }).click();
  await expect(page.getByPlaceholder("Volume 04")).toBeFocused();

  // Switch to Scroll 2 (which has 1 resource): Import assets stays collapsed by default
  await switcher.selectOption("proj-2");
  await expect(switcher).toHaveValue("proj-2");
  await expect(importToggle).toHaveAttribute("aria-expanded", "false");

  // Reload and verify selection persists
  await page.reload();
  await expect(page.getByRole("combobox", { name: "Active project" })).toHaveValue("proj-2");

  // Create a new project via "+ New" trigger
  await page.getByRole("button", { name: "New project" }).click();
  await page.getByLabel("Project name").fill("Scroll 3");
  await expect(page.getByLabel("Project slug")).toHaveValue("scroll-3");
  await page.getByRole("button", { name: "Create project" }).click();
  await expect(page.getByRole("combobox", { name: "Active project" })).toHaveValue("proj-3");
});

test("empty Engine, Viewer, and Explorer screens show contextual CTAs and worker readiness", async ({ page }) => {
  await installOnboardingMockApi(page, {
    initialProjects: [
      {
        id: "proj-1",
        slug: "scroll-1",
        name: "Scroll 1",
        description: null,
        created_by: "dev",
        created_at: "2026-06-01T12:00:00Z",
        role: "admin",
      },
    ],
    workerStatus: "ONLINE",
  });

  // Engine: worker readiness badge + Import assets CTA
  await page.goto("/engine");
  await expect(page.getByText("Worker · ONLINE")).toBeVisible();
  await expect(page.getByText("No available project assets yet")).toBeVisible();
  await page.getByRole("link", { name: "Import assets" }).first().click();
  await expect(page).toHaveURL(/\/resources$/);

  // Expert view on Engine: EngineHistory renders empty state instead of nothing
  await page.getByRole("radio", { name: "Expert" }).click();
  await page.goto("/engine");
  await expect(page.getByRole("heading", { name: "Project runs" })).toBeVisible();
  await expect(page.getByText("No native runs yet")).toBeVisible();

  // Viewer: Start a run CTA routes to /engine
  await page.goto("/viewer");
  await expect(page.getByText("No runs available")).toBeVisible();
  await page.getByRole("link", { name: "Start a run" }).click();
  await expect(page).toHaveURL(/\/engine$/);

  // Explorer: Import assets and Run C++ engine CTAs
  await page.goto("/explorer");
  await expect(page.getByText("No previewable sources yet")).toBeVisible();
  await expect(page.getByRole("link", { name: "Import assets" })).toBeVisible();
  await page.getByRole("link", { name: "Run C++ engine" }).click();
  await expect(page).toHaveURL(/\/engine$/);
});
