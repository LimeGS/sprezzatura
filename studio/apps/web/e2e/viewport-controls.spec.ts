import { expect, test, type Page, type Route } from "@playwright/test";
import { installReferenceApi, runs } from "./fixtures/reference-ui";

const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAYAAAB/qH1jAAAAGklEQVR4nGNkYGD4b2NjwwDDTCIiIgxImBEAWVkEEMcul9cAAAAASUVORK5CYII=",
  "base64",
);
const modes = Object.fromEntries(
  ["3d", "flat", "3d-ct", "flat-ct"].map((key) => [key, { available: true, reason: null }]),
);
const model = {
  id: "paired",
  name: "Saved chart",
  path: "flat/chart.obj",
  format: "packed",
  bytes: 512,
  binding: "fixture-binding",
  modes,
  texture: { width: 4, height: 2 },
};

function packed() {
  const buffers = {
    positions: new Float32Array([-1, -1, -0.2, 1, -1, 0.2, -1, 1, -0.2, 1, 1, 0.2]),
    indices: new Uint32Array([0, 1, 2, 2, 1, 3]),
    flat: new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
    texcoords: new Float32Array([0.125, 0.25, 0.875, 0.25, 0.125, 0.75, 0.875, 0.75]),
  };
  const arrays: Record<string, unknown> = {};
  let size = 0;
  for (const [key, data] of Object.entries(buffers)) {
    arrays[key] = { offset: size, count: data.length, item_size: 4, dtype: key === "indices" ? "<u4" : "<f4" };
    size += data.byteLength;
  }
  let header = Buffer.from(
    JSON.stringify({ schema: "studio-mesh-display-v1", vertices: 4, faces: 2, center_xyz: [0, 0, 0], arrays }),
  );
  header = Buffer.concat([header, Buffer.alloc((4 - (header.length % 4)) % 4, 32)]);
  const prefix = Buffer.alloc(4);
  prefix.writeUInt32LE(header.length);
  return Buffer.concat([prefix, header, ...Object.values(buffers).map((data) => Buffer.from(data.buffer))]);
}

async function setupMeshViewer(page: Page) {
  await installReferenceApi(page, "runs", "operator");
  const serve = async (route: Route) => {
    if (route.request().url().includes("/components/")) {
      return route.fulfill({
        body: route.request().url().endsWith("/texture") ? png : packed(),
        contentType: route.request().url().endsWith("/texture") ? "image/png" : "application/octet-stream",
        headers: { "X-Studio-Mesh-Binding": model.binding },
      });
    }
    return route.fulfill({ json: { models: [model], next_cursor: null } });
  };
  await page.route("**/v1/projects/*/runs/*/mesh-models**", serve);
  await page.context().route("**/v1/projects/*/runs/*/mesh-models**", serve);
}

test("Scroll3D supports keyboard navigation, single-pointer toolbar controls, and ARIA semantics", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await installReferenceApi(page, "full");
  await page.goto("/simple");
  await page.getByLabel(/^CT source/).selectOption("p:PHerc0175A:20250521115057");

  const canvas = page.getByLabel("Scroll 3D preview", { exact: true });
  await expect(canvas).toHaveAttribute("data-ready", "true");
  await expect(canvas).toHaveAttribute("role", "application");
  await expect(canvas).toHaveAttribute("tabindex", "0");
  await expect(canvas).toHaveAttribute("aria-roledescription", "3D scroll preview");

  const describedBy = await canvas.getAttribute("aria-describedby");
  expect(describedBy).toBeTruthy();
  const helpText = page.locator(`[id="${describedBy}"]`);
  await expect(helpText).toContainText("arrow keys");
  await expect(helpText).toContainText("Tab to leave canvas");

  const toolbar = page.getByRole("toolbar", { name: "Scroll 3D preview controls", exact: true });
  await expect(toolbar).toBeVisible();
  const buttons = toolbar.getByRole("button");
  const count = await buttons.count();
  expect(count).toBe(8);
  for (let i = 0; i < count; i += 1) {
    const box = await buttons.nth(i).boundingBox();
    expect(box).not.toBeNull();
    expect(box!.width).toBeGreaterThanOrEqual(24);
    expect(box!.height).toBeGreaterThanOrEqual(24);
  }

  // Keyboard orbit pauses auto-rotation and updates the rendered canvas
  await canvas.focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("button", { name: "Resume rotation", exact: true })).toBeVisible();
  const snapshot = () => canvas.evaluate((node) => (node as HTMLCanvasElement).toDataURL());
  const afterKeyRotate = await snapshot();

  await page.keyboard.press("+");
  await expect.poll(snapshot).not.toBe(afterKeyRotate);
  const afterKeyZoom = await snapshot();

  await page.keyboard.press("Home");
  await expect.poll(snapshot).not.toBe(afterKeyZoom);
  const afterReset = await snapshot();

  // Single-pointer button clicks update the canvas without dragging
  await toolbar.getByRole("button", { name: "Rotate left", exact: true }).click();
  await expect.poll(snapshot).not.toBe(afterReset);
  const afterBtnRotate = await snapshot();

  await toolbar.getByRole("button", { name: "Zoom in", exact: true }).click();
  await expect.poll(snapshot).not.toBe(afterBtnRotate);
  const afterBtnZoom = await snapshot();

  await toolbar.getByRole("button", { name: "Reset view", exact: true }).click();
  await expect.poll(snapshot).toBe(afterReset);
});

test("MeshCanvas supports keyboard navigation, single-pointer toolbar controls, flat-mode disable, and ARIA semantics", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await setupMeshViewer(page);
  await page.goto(`/viewer?run=${runs[0].id}`);

  const canvas = page.getByLabel("Interactive mesh", { exact: true });
  await expect(canvas).toBeVisible();
  await expect(canvas).toHaveAttribute("role", "application");
  await expect(canvas).toHaveAttribute("tabindex", "0");
  await expect(canvas).toHaveAttribute("aria-roledescription", "3D mesh viewport");

  const describedBy = await canvas.getAttribute("aria-describedby");
  expect(describedBy).toBeTruthy();
  const helpText = page.locator(`[id="${describedBy}"]`);
  await expect(helpText).toContainText("arrow keys");
  await expect(helpText).toContainText("Tab to leave canvas");

  const toolbar = page.getByRole("toolbar", { name: "Mesh viewport controls", exact: true });
  await expect(toolbar).toBeVisible();
  const buttons = toolbar.getByRole("button");
  const count = await buttons.count();
  expect(count).toBe(11);
  for (let i = 0; i < count; i += 1) {
    const box = await buttons.nth(i).boundingBox();
    expect(box).not.toBeNull();
    expect(box!.width).toBeGreaterThanOrEqual(24);
    expect(box!.height).toBeGreaterThanOrEqual(24);
  }

  const snapshot = () => canvas.evaluate((node) => (node as HTMLCanvasElement).toDataURL());
  const baseline = await snapshot();

  // Single-pointer rotate, pan, zoom, reset in 3D mode
  await toolbar.getByRole("button", { name: "Rotate right", exact: true }).click();
  await expect.poll(snapshot).not.toBe(baseline);
  const afterRotate = await snapshot();

  await toolbar.getByRole("button", { name: "Pan left", exact: true }).click();
  await expect.poll(snapshot).not.toBe(afterRotate);
  const afterPan = await snapshot();

  await toolbar.getByRole("button", { name: "Zoom in", exact: true }).click();
  await expect.poll(snapshot).not.toBe(afterPan);

  await toolbar.getByRole("button", { name: "Reset view", exact: true }).click();
  await expect.poll(snapshot).toBe(baseline);

  // Keyboard navigation in 3D mode
  await canvas.focus();
  await page.keyboard.press("ArrowRight");
  await expect.poll(snapshot).not.toBe(baseline);
  const afterKeyRotate = await snapshot();

  await page.keyboard.press("Shift+ArrowUp");
  await expect.poll(snapshot).not.toBe(afterKeyRotate);

  await page.keyboard.press("0");
  await expect.poll(snapshot).toBe(baseline);

  // Flat mode disables rotate buttons while keeping pan enabled
  await page.getByRole("button", { name: "Flattened", exact: true }).click();
  await expect(canvas).toHaveAttribute("aria-roledescription", "Flattened mesh viewport");
  await expect(toolbar.getByRole("button", { name: "Rotate left", exact: true })).toBeDisabled();
  await expect(toolbar.getByRole("button", { name: "Pan right", exact: true })).toBeEnabled();

  const flatBaseline = await snapshot();
  await toolbar.getByRole("button", { name: "Pan right", exact: true }).click();
  await expect.poll(snapshot).not.toBe(flatBaseline);
});
