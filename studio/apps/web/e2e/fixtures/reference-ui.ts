import type { Page } from "@playwright/test";
import type { Project, Resource, Run } from "../../src/api/types";

export const project: Project = {
  id: "reference-project",
  name: "Default project",
  slug: "default",
  description: null,
  role: "admin",
  created_by: "dev",
  created_at: "2026-11-09T00:00:00Z",
};
export const assets: Resource[] = [
  ["AFV fibres · PHerc0483B", "fibres_afv"],
  ["Lasagna · PHerc0483B", "lasagna"],
  ["Winding field · full scroll", "field_array"],
  ["Surface mesh", "mesh"],
  ["Flattened sheet", "tifxyz_tiff"],
  ["CT render", "render"],
].map(([name, kind], i) => ({
  id: `asset-${i}`,
  project_id: project.id,
  name,
  kind: kind === "lasagna" ? "receipt" : kind,
  component_kind: kind,
  status: "AVAILABLE",
  tags: [],
  created_by: "dev",
  created_at: "2026-11-09T00:00:00Z",
  updated_at: "2026-11-09T00:00:00Z",
  latest_revision_id: `revision-${i}`,
  latest_revision_no: 1,
  verification_scope: "FULL_TREE_SHA256",
}));
export const runs: Run[] = ["Full scroll", "Specific section", "AFV + Lasagna", "Offline demo"].map((name, i) => ({
  id: `run-${i}`,
  project_id: project.id,
  name,
  operation_id: "ct.run",
  recipe_revision_id: "recipe-1",
  state: "COMPLETED",
  execution_state: i === 0 ? "EXITED" : "COMPLETE",
  requested_goal: "field",
  publication_state: "PUBLISHED",
  numerical_state: "UNMEASURED",
  physical_review: "UNREVIEWED",
  revision: 1,
  stop_requested: false,
  created_by: "dev",
  created_at: "2026-11-09T00:00:00Z",
  updated_at: "2026-11-09T00:00:00Z",
  attempt_count: 1,
  latest_attempt: null,
  allowed_actions: [],
  frozen_request: {},
  plan_id: null,
}));

export async function installReferenceApi(
  page: Page,
  scenario: "full" | "section" | "custom" | "runs" | "assets",
  role = "admin",
) {
  await page.addInitScript(() => {
    localStorage.setItem("studio.view", "simple");
    localStorage.setItem("studio.project", "reference-project");
  });
  await page.route("**/v1/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === "/v1/projects") return route.fulfill({ json: { projects: [{ ...project, role }] } });
    if (url.pathname.endsWith("/resources"))
      return route.fulfill({
        json: {
          resources: scenario === "custom" ? assets.filter((a) => a.kind !== "fibres_afv") : assets,
          next_cursor: null,
        },
      });
    if (url.pathname.endsWith("/runs")) {
      const q = url.searchParams.get("q")?.toLowerCase() ?? "";
      const state = url.searchParams.get("state");
      const filtered = runs.filter((r) => r.name.toLowerCase().includes(q) && (!state || r.state === state));
      return route.fulfill({ json: { runs: filtered, total: filtered.length, next_cursor: null } });
    }
    if (url.pathname.endsWith("/imports")) return route.fulfill({ json: { imports: [] } });
    if (url.pathname.endsWith("/input-coverage"))
      return route.fulfill({
        json: { status: "known", regions: [[0, 11904, 0, 8352, 0, 8352]], inputs: [], errors: [] },
      });
    return route.fulfill({ status: 404, json: { message: `No reference fixture for ${url.pathname}` } });
  });
  await installPreviewFixture(page);
}

export async function installPreviewFixture(page: Page) {
  await page.route("https://vesuvius-challenge-open-data.s3.amazonaws.com/**", async (route) => {
    const url = route.request().url();
    const headers = { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "Range" };
    if (url.endsWith(".zattrs"))
      return route.fulfill({ headers, json: { multiscales: [{ datasets: [{ path: "0" }, { path: "5" }] }] } });
    if (url.endsWith(".zarray"))
      return route.fulfill({
        headers,
        json: {
          shape: url.endsWith("/0/.zarray") ? [11904, 8352, 8352] : [96, 64, 64],
          chunks: [1, 64, 64],
          dtype: "|u1",
        },
      });
    const bytes = Buffer.alloc(64 * 64);
    for (let y = 0; y < 64; y++)
      for (let x = 0; x < 64; x++) {
        const r = Math.hypot(x - 32, (y - 32) * 1.25);
        bytes[y * 64 + x] = r < 28 && r > 3 && Math.floor(r * 2.5) % 3 === 0 ? 150 : 0;
      }
    return route.fulfill({ headers, status: 206, body: bytes });
  });
}

/** Builder step 3: reuse imported inputs instead of inferring them. */
export async function reuseObservations(page: Page, inputs: { lasagna?: boolean; afv?: boolean }) {
  if (inputs.lasagna)
    await page.getByRole("radiogroup", { name: "Sheet surfaces (Lasagna)" }).getByText("Reuse imported").click();
  if (inputs.afv) await page.getByRole("radiogroup", { name: "Fibres (AFV)" }).getByText("Reuse imported").click();
}

/** Builder step 4: open the folded solver settings. */
export async function openSolver(page: Page) {
  await page.getByRole("button", { name: /^Advanced · solver/ }).click();
}
