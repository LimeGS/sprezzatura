import { expect, request, test } from "@playwright/test";
import { reuseObservations } from "./fixtures/reference-ui";
import { mkdirSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const BASE = "http://127.0.0.1:5173";
const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
const DATA_ROOT = process.env.STUDIO_DATA_ROOT
  ? path.resolve(process.env.STUDIO_DATA_ROOT)
  : path.join(REPO_ROOT, "studio-data");
const RECIPE = "ct.demo.classical";
const SHAPE = [6, 16, 20];
const CHUNKS = [3, 8, 10];

interface ImportJob {
  id: string;
  state: string;
  resource: { id: string; latest_revision_id: string | null } | null;
  error: string | null;
}

let projectId = "";
let api: Awaited<ReturnType<typeof request.newContext>>;
let resourceId = "";
let revisionId = "";
let fieldRevisionId = "";
let runId = "";

function npyBytes(shape: number[], values: number[]): Buffer {
  const header = Buffer.from(`{'descr': '<f4', 'fortran_order': False, 'shape': (${shape.join(", ")}), }`, "latin1");
  const padding = (64 - ((10 + header.length + 1) % 64)) % 64;
  const padded = Buffer.concat([header, Buffer.alloc(padding, 0x20), Buffer.from("\n")]);
  const length = Buffer.alloc(2);
  length.writeUInt16LE(padded.length);
  const data = Buffer.alloc(values.length * 4);
  values.forEach((value, index) => data.writeFloatLE(value, index * 4));
  return Buffer.concat([Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]), length, padded, data]);
}

function writeStore(store: string) {
  mkdirSync(path.join(store, "0"), { recursive: true });
  writeFileSync(path.join(store, ".zgroup"), JSON.stringify({ zarr_format: 2 }));
  writeFileSync(
    path.join(store, ".zattrs"),
    JSON.stringify({
      multiscales: [
        {
          version: "0.4",
          axes: [{ name: "z" }, { name: "y" }, { name: "x" }],
          datasets: [
            {
              path: "0",
              coordinateTransformations: [{ type: "scale", scale: [4, 4, 4] }],
            },
          ],
        },
      ],
    }),
  );
  writeFileSync(
    path.join(store, "0", ".zarray"),
    JSON.stringify({
      zarr_format: 2,
      shape: SHAPE,
      chunks: CHUNKS,
      dtype: "<u2",
      compressor: null,
      filters: null,
      fill_value: 0,
      order: "C",
      dimension_separator: ".",
    }),
  );
  const counts = SHAPE.map((size, axis) => Math.ceil(size / CHUNKS[axis]));
  for (let cz = 0; cz < counts[0]; cz += 1) {
    for (let cy = 0; cy < counts[1]; cy += 1) {
      for (let cx = 0; cx < counts[2]; cx += 1) {
        const zs = Math.min(CHUNKS[0], SHAPE[0] - cz * CHUNKS[0]);
        const ys = Math.min(CHUNKS[1], SHAPE[1] - cy * CHUNKS[1]);
        const xs = Math.min(CHUNKS[2], SHAPE[2] - cx * CHUNKS[2]);
        const buffer = Buffer.alloc(zs * ys * xs * 2);
        let offset = 0;
        for (let z = 0; z < zs; z += 1) {
          for (let y = 0; y < ys; y += 1) {
            for (let x = 0; x < xs; x += 1) {
              const value = 1000 + z * 40 + (cy * CHUNKS[1] + y) * 50 + (cx * CHUNKS[2] + x) * 60;
              buffer.writeUInt16LE(value, offset);
              offset += 2;
            }
          }
        }
        writeFileSync(path.join(store, "0", `${cz}.${cy}.${cx}`), buffer);
      }
    }
  }
}

test.describe.configure({ mode: "serial" });

test.beforeAll(async () => {
  api = await request.newContext({ baseURL: BASE });
  const slug = `e2e-${Date.now()}`;
  const created = await api.post("/v1/projects", { data: { name: `E2E ${slug}`, slug } });
  expect(created.status(), await created.text()).toBe(201);
  projectId = (await created.json()).id;

  const incoming = path.join(DATA_ROOT, "incoming");
  mkdirSync(incoming, { recursive: true });
  const store = path.join(incoming, `e2e-zarr-${Date.now()}`);
  writeStore(store);
  const job = await api.post(`/v1/projects/${projectId}/imports`, {
    data: { name: "E2E CT", mode: "copy", source_path: store },
  });
  expect(job.status(), await job.text()).toBe(202);
  const jobId = (await job.json()).id;

  await expect
    .poll(
      async () => {
        const response = await api.get(`/v1/projects/${projectId}/imports/${jobId}`);
        const payload = (await response.json()) as ImportJob;
        if (payload.state === "FAILED") throw new Error(payload.error ?? "import failed");
        return payload.state;
      },
      { timeout: 90_000, intervals: [500, 1000, 2000] },
    )
    .toBe("COMPLETED");

  const resources = await api.get(`/v1/projects/${projectId}/resources`);
  const list = (await resources.json()).resources as Array<{
    id: string;
    name: string;
    latest_revision_id: string | null;
  }>;
  const imported = list.find((item) => item.name === "E2E CT");
  expect(imported, "imported resource is registered").toBeTruthy();
  resourceId = imported!.id;
  revisionId = imported!.latest_revision_id ?? "";
  expect(revisionId).not.toBe("");

  const fieldPath = path.join(incoming, `e2e-field-${Date.now()}.npy`);
  writeFileSync(
    fieldPath,
    npyBytes(
      [4, 5, 6],
      Array.from({ length: 120 }, (_, index) => index / 10 - 6),
    ),
  );
  const fieldJob = await api.post(`/v1/projects/${projectId}/imports`, {
    data: { name: "E2E Field", kind_hint: "field_array", mode: "copy", source_path: fieldPath },
  });
  expect(fieldJob.status(), await fieldJob.text()).toBe(202);
  const fieldJobId = (await fieldJob.json()).id;
  await expect
    .poll(
      async () => {
        const response = await api.get(`/v1/projects/${projectId}/imports/${fieldJobId}`);
        const payload = (await response.json()) as ImportJob;
        if (payload.state === "FAILED") throw new Error(payload.error ?? "field import failed");
        return payload.state;
      },
      { timeout: 90_000, intervals: [500, 1000, 2000] },
    )
    .toBe("COMPLETED");
  const fieldResources = await api.get(`/v1/projects/${projectId}/resources`);
  const field = (
    (await fieldResources.json()).resources as Array<{
      name: string;
      latest_revision_id: string | null;
    }>
  ).find((item) => item.name === "E2E Field");
  expect(field, "imported field is registered").toBeTruthy();
  fieldRevisionId = field!.latest_revision_id ?? "";
  expect(fieldRevisionId).not.toBe("");
});

test.afterAll(async () => {
  await api?.dispose();
});

test.beforeEach(async ({ page }) => {
  await page.addInitScript(
    ([project]) => {
      localStorage.setItem("studio.project", project);
      localStorage.setItem("studio.user", "dev");
      localStorage.setItem("studio.view", "expert");
    },
    [projectId],
  );
});

test("catalog and resources render the frozen contract and the imported revision", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "The frozen contract, made operable" })).toBeVisible();
  const { operations } = await (await api.get("/v1/operations")).json();
  expect(operations.length).toBeGreaterThan(0);
  await expect(page.getByRole("heading", { name: "Frozen operations · " + operations.length })).toBeVisible();
  await expect(page.getByText(String(operations.length), { exact: true }).first()).toBeVisible();

  await page
    .getByRole("link", { name: /Resources/ })
    .first()
    .click();
  await expect(page.getByRole("heading", { name: "Measured inputs, with provenance" })).toBeVisible();
  await expect(page.getByText("E2E CT", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("AVAILABLE", { exact: true }).first()).toBeVisible();
});

test("simple toggle hides the catalog and expert mode restores it", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "The frozen contract, made operable" })).toBeVisible();

  await page.getByRole("radio", { name: "Simple", exact: true }).click();
  await expect(page.getByRole("heading", { name: "WF Builder" })).toBeVisible();
  await expect(page.getByRole("link", { name: /Catalog/ })).toHaveCount(0);
  await expect(page.locator("aside nav a")).toHaveText([
    "WF Builder",
    "C++ engine",
    "Runs",
    "Mesh extractor",
    "Mesh flattener",
    "Mesh viewer",
    "Assets",
  ]);

  await page.getByRole("radio", { name: "Expert", exact: true }).click();
  await expect(page.getByRole("heading", { name: "The frozen contract, made operable" })).toBeVisible();
  await expect(page.getByRole("link", { name: /Catalog/ })).toBeVisible();
});

test("simple assets filters and searches registered assets without showing stats", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("radio", { name: "Simple", exact: true }).click();
  await page.getByRole("link", { name: /Assets/ }).click();
  await expect(page.getByRole("heading", { name: "Assets", exact: true })).toBeVisible();
  await expect(page.getByText("latest revisions are immutable", { exact: true })).toHaveCount(0);
  const assets = page.getByRole("table", { name: "Assets" });
  await expect(assets.getByText("E2E CT", { exact: true })).toBeVisible();
  await expect(assets.getByText("E2E Field", { exact: true })).toHaveCount(0);
  const mainBox = await page.locator("main").boundingBox();
  const tableBox = await assets.boundingBox();
  expect(tableBox!.width).toBeGreaterThan(mainBox!.width * 0.8);

  await page.getByRole("tab", { name: "Fields", exact: true }).click();
  await expect(assets.getByText("E2E Field", { exact: true })).toBeVisible();
  await expect(assets.getByText("E2E CT", { exact: true })).toHaveCount(0);
  await page.getByLabel("Search assets", { exact: true }).fill("not-a-registered-asset");
  await expect(page.getByText("No matching assets", { exact: true })).toBeVisible();
  await expect(page.getByText("No resources yet", { exact: true })).toHaveCount(0);
  await page.getByLabel("Search assets", { exact: true }).fill("  e2e FIELD  ");
  await expect(assets.getByText("E2E Field", { exact: true })).toBeVisible();
  await page.getByRole("tab", { name: "CT", exact: true }).click();
  await expect(page.getByText("No matching assets", { exact: true })).toBeVisible();
  await page.getByLabel("Search assets", { exact: true }).fill("");
  await expect(assets.getByText("E2E CT", { exact: true })).toBeVisible();
});

test("simple assets opens field details by keyboard and keeps import tools collapsed", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("radio", { name: "Simple", exact: true }).click();
  await page.getByRole("link", { name: /Assets/ }).click();
  await expect(page.getByLabel(/^Mode/)).not.toBeVisible();
  await expect(page.getByRole("heading", { name: /^Import jobs/ })).not.toBeVisible();
  await page.getByRole("tab", { name: "Fields", exact: true }).click();
  const field = page.getByRole("button", { name: "E2E Field", exact: true });
  await field.focus();
  await page.keyboard.press("Enter");
  await expect(field).toHaveAttribute("aria-expanded", "true");
  const detail = page.getByRole("region", { name: "Resource detail", exact: true });
  await expect(detail.getByRole("heading", { name: "E2E Field", exact: true })).toBeVisible();
  await expect(detail.getByRole("button", { name: "Verify revision" })).toBeVisible();
  await expect(detail.getByRole("button", { name: "Archive", exact: true })).toBeVisible();
  await expect(detail.getByLabel("Display name")).toHaveValue("E2E Field");
  await detail.getByRole("button", { name: "Close", exact: true }).click();
  await expect(detail).toHaveCount(0);
  await page.getByText("Import assets", { exact: true }).click();
  await expect(page.getByLabel(/^Mode/)).toBeVisible();
  await page.getByText("Import history", { exact: true }).click();
  await expect(page.getByRole("heading", { name: /^Import jobs/ })).toBeVisible();
});

test("simple CT picker lists public S3 scans", async ({ page }) => {
  await page.goto("/simple");
  await expect(page.getByRole("heading", { name: "WF Builder" })).toBeVisible();
  const ct = page.getByLabel(/^CT/);
  await expect(ct.locator("option", { hasText: "PHerc0175A" })).toHaveCount(1);
  await expect(
    ct.locator("option", { hasText: "PHerc0139 · 20251107132835-9.362um-1.2m-113keV-pag0-masked.zarr" }),
  ).toHaveCount(1);
});

test("ROI picker draws on a public CT slice and mirrors the box in the numeric fields", async ({ page }) => {
  // Hold the 3D canvas size until we can check loading through its first draw.
  await page.addInitScript(() => {
    const NativeObserver = window.ResizeObserver;
    let released = false;
    let pending: (() => void) | null = null;
    window.ResizeObserver = class extends NativeObserver {
      constructor(callback: ResizeObserverCallback) {
        super((entries, observer) => {
          if (
            !released &&
            entries.some((entry) => entry.target.querySelector('canvas[aria-label="Scroll 3D preview"]'))
          ) {
            pending = () => callback(entries, observer);
          } else {
            callback(entries, observer);
          }
        });
      }
    };
    window.addEventListener(
      "test:release-3d-size",
      () => {
        released = true;
        pending?.();
      },
      { once: true },
    );
  });
  let releaseMetadata!: () => void;
  const metadataGate = new Promise<void>((resolve) => {
    releaseMetadata = resolve;
  });
  await page.route("**/.zattrs", async (route) => {
    await metadataGate;
    await route.continue();
  });
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
  await page.getByRole("radio", { name: /Specific section/ }).click();
  try {
    await expect(page.getByRole("status")).toContainText("Preparing 3D view");
    await expect(page.getByRole("radio", { name: "3D", exact: true })).toBeChecked();
    await expect(page.locator('canvas[aria-label^="ROI "]')).toHaveCount(0);
  } finally {
    releaseMetadata();
  }

  const scroll = page.locator('canvas[aria-label="Scroll 3D preview"]');
  await expect(scroll).toBeAttached({ timeout: 180_000 });
  await expect(scroll).toHaveAttribute("data-ready", "false");
  await expect(page.getByRole("status")).toContainText("Preparing 3D view");
  await page.evaluate(() => window.dispatchEvent(new Event("test:release-3d-size")));
  await expect(scroll).toHaveAttribute("data-points", /[1-9]\d*/, { timeout: 180_000 });
  await expect(page.getByRole("status")).toHaveCount(0);
  await page.getByRole("radio", { name: "XY", exact: true }).click();
  await expect(scroll).toHaveCount(0);

  const xy = page.locator('canvas[aria-label="ROI XY slice"]');
  await expect(xy).toHaveAttribute("data-ready", "true", { timeout: 120_000 });
  await expect(page.getByLabel("Z start")).toHaveValue(/\d+/);
  const zStartBefore = await page.getByLabel("Z start").inputValue();
  const zEndBefore = await page.getByLabel("Z end").inputValue();

  await xy.scrollIntoViewIfNeeded();
  const box = await xy.boundingBox();
  expect(box).not.toBeNull();
  await page.mouse.move(box!.x + box!.width / 2 - 40, box!.y + box!.height / 2 - 40);
  await page.mouse.down();
  await page.mouse.move(box!.x + box!.width / 2 + 40, box!.y + box!.height / 2 + 40, { steps: 8 });
  await page.mouse.up();

  await expect(page.getByLabel("X start")).not.toHaveValue("");
  await expect(page.getByLabel("Y start")).not.toHaveValue("");
  await expect(page.getByLabel("Z start")).toHaveValue(zStartBefore);

  await page.getByRole("radio", { name: "XZ", exact: true }).click();
  await expect(xy).toHaveCount(0);
  const xz = page.locator('canvas[aria-label="ROI XZ slice"]');
  await expect(xz).toHaveAttribute("data-ready", "true", { timeout: 180_000 });
  await xz.scrollIntoViewIfNeeded();
  const side = await xz.boundingBox();
  expect(side).not.toBeNull();
  await page.mouse.move(side!.x + side!.width / 2 - 20, side!.y + side!.height / 2 - 10);
  await page.mouse.down();
  await page.mouse.move(side!.x + side!.width / 2 + 20, side!.y + side!.height / 2 + 10, { steps: 8 });
  await page.mouse.up();
  await expect(page.getByLabel("Z end")).not.toHaveValue(zEndBefore);

  const xStart = await page.getByLabel("X start").inputValue();
  await page.getByRole("radio", { name: "YZ", exact: true }).click();
  await expect(xz).toHaveCount(0);
  await expect(page.locator('canvas[aria-label="ROI YZ slice"]')).toHaveAttribute("data-ready", "true");
  await page.getByRole("radio", { name: "3D", exact: true }).click();
  await expect(page.locator('canvas[aria-label^="ROI "]')).toHaveCount(0);
  await expect(page.getByLabel("X start")).toHaveValue(xStart);
  await expect(scroll).toHaveAttribute("data-points", /\d+/, { timeout: 60_000 });
  const plotted = Number(await scroll.getAttribute("data-points"));
  expect(plotted).toBeGreaterThan(0);
});

test("Simple demo ignores retained CT and custom inputs when switching tasks", async ({ page }) => {
  await page.goto("/simple");
  await page.getByLabel(/^CT/).selectOption("p:PHerc0175A:20250521115057");
  await page.getByRole("radio", { name: /Offline demo/ }).click();
  const preflight = page.getByRole("button", { name: "Run preflight", exact: true });
  const checkDemo = async () => {
    await expect(preflight).toBeEnabled();
    const sent = page.waitForRequest((request) => request.method() === "POST" && request.url().endsWith("/plans"));
    await preflight.click();
    const payload = (await sent).postDataJSON();
    expect(payload.recipe_id).toBe("ct.demo.classical");
    expect(payload.parameters).toEqual({});
    expect(payload.input_revisions).toEqual({});
    await expect(page.getByText("READY", { exact: true })).toBeVisible();
  };
  await checkDemo();

  for (const custom of [{ afv: true }, { lasagna: true }, { afv: true, lasagna: true }]) {
    await page.getByRole("radio", { name: "Scroll CT", exact: true }).click();
    await page.getByRole("radio", { name: /Full scroll/ }).click();
    for (const group of ["Sheet surfaces (Lasagna)", "Fibres (AFV)"])
      await page.getByRole("radiogroup", { name: group }).getByText("Infer from CT").click();
    await reuseObservations(page, custom);
    await page.getByRole("radio", { name: /Offline demo/ }).click();
    await checkDemo();
  }

  await page.getByLabel("Run name").fill(`Simple demo switch ${Date.now()}`);
  const sentRun = page.waitForRequest((request) => request.method() === "POST" && request.url().endsWith("/runs"));
  await page.getByRole("button", { name: "Start run", exact: true }).click();
  const payload = (await sentRun).postDataJSON();
  expect(payload.parameters).toEqual({});
  expect(payload.input_revisions).toEqual({});
  await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/);
  await expect(page.getByText("Completed", { exact: true }).first()).toBeVisible({ timeout: 600_000 });
});

test("plan preflights, starts a real demo run and shows its completed receipts", async ({ page }) => {
  await page.goto(`/plan?recipe=${RECIPE}`);
  await expect(page.getByLabel(/Recipe/).first()).toHaveValue(RECIPE);

  await page.getByRole("button", { name: "Preflight plan" }).click();
  const planResult = page.locator("section").filter({ has: page.getByRole("heading", { name: "Plan result" }) });
  await expect(planResult.getByText("READY", { exact: true })).toBeVisible({ timeout: 60_000 });
  await expect(planResult.getByText("Compiled argv")).toBeVisible();

  const name = `e2e demo ${Date.now()}`;
  await page.getByLabel("Run name").fill(name);
  await page.getByRole("button", { name: "Start run" }).click();
  await expect(page).toHaveURL(/\/runs\/[0-9a-f-]{36}$/, { timeout: 60_000 });
  runId = page.url().split("/").pop() ?? "";
  expect(runId).not.toBe("");

  await expect(page.getByRole("heading", { name })).toBeVisible();
  await expect(page.getByText("Completed", { exact: true }).first()).toBeVisible({ timeout: 600_000 });
  await expect(page.getByText("Published", { exact: true }).first()).toBeVisible();
  await expect(page.getByRole("heading", { name: /Artifacts · [1-9]/ })).toBeVisible();
  await page.getByRole("tab", { name: /^Events/ }).click();
  await expect(page.getByText("run.finished", { exact: false }).first()).toBeVisible();
});

test("runs list and run detail expose the completed execution", async ({ page }) => {
  await page.goto("/runs");
  await expect(page.getByRole("heading", { name: "Runs", exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: /e2e demo/ }).first()).toBeVisible();
  await page
    .getByRole("link", { name: /e2e demo/ })
    .first()
    .click();
  await expect(page).toHaveURL(new RegExp(`/runs/${runId}$`));
  await expect(page.getByRole("heading", { name: "Artifacts ·", exact: false })).toBeVisible();
  await page.getByRole("tab", { name: /^Events/ }).click();
  await expect(page.getByText("Event stream")).toBeVisible();
});

test("mesh viewer shows existing geometry without starting processing", async ({ page }) => {
  await page.goto(`/viewer?run=${runId}`);
  await expect(page.getByRole("heading", { name: "Mesh viewer", exact: true })).toBeVisible();
  const canvas = page.getByLabel("Interactive mesh");
  await expect(canvas).toBeVisible({ timeout: 60_000 });
  const painted = await canvas.evaluate((element) => {
    const context = (element as HTMLCanvasElement).getContext("webgl2");
    if (!context) return 0;
    const data = new Uint8Array((element as HTMLCanvasElement).width * (element as HTMLCanvasElement).height * 4);
    context.readPixels(
      0,
      0,
      (element as HTMLCanvasElement).width,
      (element as HTMLCanvasElement).height,
      context.RGBA,
      context.UNSIGNED_BYTE,
      data,
    );
    let count = 0;
    for (let index = 0; index < data.length; index += 4) if (data[index] > 30) count += 1;
    return count;
  });
  expect(painted).toBeGreaterThan(0);
  await expect(page.getByText(/Drag to rotate/)).toBeVisible();
});

test("explorer renders a plane from the managed Zarr revision", async ({ page }) => {
  await page.goto("/explorer");
  const source = page.locator("section").filter({ has: page.getByRole("heading", { name: "Source" }) });
  await expect(source).toBeVisible();
  await source.locator("select").nth(1).selectOption(resourceId);
  await source.locator("select").nth(2).selectOption(revisionId);

  await expect(page.getByRole("heading", { name: "Array" })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText(/ZYX · 6 × 16 × 20/)).toBeVisible();

  const image = page.locator('img[alt*="plane"]');
  await expect(image).toBeVisible({ timeout: 60_000 });
  const width = await image.evaluate((element) => (element as HTMLImageElement).naturalWidth);
  expect(width).toBeGreaterThan(0);
  await expect(page.getByText(/missing chunks render red/)).toBeVisible();
});

test("experiments freeze a sweep with an explicit denominator", async ({ page }) => {
  await page.goto("/experiments");
  const form = page.locator("section").filter({ has: page.getByRole("heading", { name: "New experiment" }) });
  const name = `e2e experiment ${Date.now()}`;
  await form.getByLabel("Name").fill(name);
  await form.getByLabel("Recipe").selectOption(RECIPE);
  await form.getByRole("button", { name: "Freeze experiment" }).click();

  await expect(page.getByRole("heading", { name })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("FROZEN", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("Denominators")).toBeVisible();
});

test("admin exposes workers, storage and audit without membership management", async ({ page }) => {
  await page.goto("/admin");
  await expect(page.getByRole("heading", { name: "Runtimes, storage and proof" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Runtime profiles" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Workers" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Project memberships" })).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Storage", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Retention" })).toBeVisible();
  await expect(page.getByText("ONLINE", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("managed-data", { exact: true }).first()).toBeVisible();
  await expect(page.getByRole("heading", { name: /Audit · [1-9]/ })).toBeVisible();
});
