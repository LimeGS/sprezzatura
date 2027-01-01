import { expect, test, type Page, type Route } from "@playwright/test";
import { installReferenceApi, project, runs } from "./fixtures/reference-ui";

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

async function setup(page: Page, textured = true, role = "operator") {
  await installReferenceApi(page, "runs", role);
  const requests: string[] = [];
  const selected = textured
    ? model
    : {
        ...model,
        modes: {
          ...modes,
          "3d-ct": { available: false, reason: "CT texture unavailable" },
          "flat-ct": { available: false, reason: "CT texture unavailable" },
        },
      };
  const serve = async (route: Route) => {
    requests.push(route.request().method());
    if (route.request().url().includes("/components/")) {
      return route.fulfill({
        body: route.request().url().endsWith("/texture") ? png : packed(),
        contentType: route.request().url().endsWith("/texture") ? "image/png" : "application/octet-stream",
        headers: { "X-Studio-Mesh-Binding": selected.binding },
      });
    }
    return route.fulfill({ json: { models: [selected], next_cursor: null } });
  };
  await page.route("**/v1/projects/*/runs/*/mesh-models**", serve);
  await page.context().route("**/v1/projects/*/runs/*/mesh-models**", serve);
  return { requests };
}

test.describe("Mesh viewer", () => {
  test.setTimeout(60_000);
  test("four read-only modes use real WebGL geometry and saved CT pixels", async ({ page }) => {
    const fixture = await setup(page);
    await page.goto(`/viewer?run=${runs[0].id}`);
    await expect(page.getByRole("heading", { name: "Mesh viewer", exact: true })).toBeVisible();
    await expect(page.getByText("2 faces", { exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "3D", exact: true })).toHaveAttribute("aria-pressed", "true");
    for (const name of ["Flattened", "3D + CT", "Flattened + CT"]) {
      await page.getByRole("button", { name, exact: true }).click();
      await expect(page.getByRole("button", { name, exact: true })).toHaveAttribute("aria-pressed", "true");
    }
    await expect(page.getByLabel("Interactive mesh")).toBeVisible();
    await page.getByRole("button", { name: "Reset view", exact: true }).click();
    await expect
      .poll(() =>
        page.getByLabel("Interactive mesh").evaluate((element: HTMLCanvasElement) => {
          const gl = element.getContext("webgl2")!;
          const d = ((Math.min(element.width, element.height) * 0.88) / Math.sqrt(2)) * 0.4;
          return [
            [-1, -1],
            [1, -1],
            [-1, 1],
            [1, 1],
          ].map(([x, y]) => {
            const pixel = new Uint8Array(4);
            gl.readPixels(
              element.width / 2 + x * d,
              element.height / 2 + y * d,
              1,
              1,
              gl.RGBA,
              gl.UNSIGNED_BYTE,
              pixel,
            );
            return pixel[0];
          });
        }),
      )
      .toEqual([0, 180, 20, 71]);
    await page.getByRole("button", { name: "3D + CT", exact: true }).click();
    await expect
      .poll(() =>
        page.getByLabel("Interactive mesh").evaluate((element: HTMLCanvasElement) => {
          const gl = element.getContext("webgl2")!,
            radius = Math.sqrt(2.04);
          return [
            [-0.8, -0.8],
            [0.8, -0.8],
            [-0.8, 0.8],
            [0.8, 0.8],
          ].map(([x, y]) => {
            const z = x * 0.2,
              rx = Math.cos(0.7) * x + Math.sin(0.7) * z;
            const rz = -Math.sin(0.7) * x + Math.cos(0.7) * z,
              ry = Math.cos(0.35) * y - Math.sin(0.35) * rz;
            const scale = (Math.min(element.width, element.height) * 0.88) / radius / 2,
              pixel = new Uint8Array(4);
            gl.readPixels(
              element.width / 2 + rx * scale,
              element.height / 2 + ry * scale,
              1,
              1,
              gl.RGBA,
              gl.UNSIGNED_BYTE,
              pixel,
            );
            return pixel[0];
          });
        }),
      )
      .toEqual([0, 180, 20, 71]);
    expect(fixture.requests.every((method) => method === "GET")).toBe(true);
    await expect(page.getByLabel(/contrast|opacity|depth/i)).toHaveCount(0);
  });

  test("missing CT never starts processing and remains explicit for viewers", async ({ page }) => {
    const fixture = await setup(page, false, "viewer");
    await page.goto(`/viewer?run=${runs[0].id}`);
    await expect(page.getByRole("button", { name: "3D + CT", exact: true })).toBeDisabled();
    await expect(page.getByText("CT texture unavailable", { exact: true }).first()).toBeVisible();
    await expect(page.getByRole("button", { name: "Download original", exact: true })).toBeEnabled();
    expect(fixture.requests.every((method) => method === "GET")).toBe(true);
  });

  test("geometry parser preserves all faces above the old preview cap and validates indices", async ({ page }) => {
    await setup(page);
    await page.goto("/viewer");
    const result = await page.evaluate(async () => {
      const { parseObj } = await import("/src/mesh/geometry.ts");
      const text = "v 0 0 0\nv 1 0 0\nv 0 1 0\n" + "f -3 -2 -1\n".repeat(40_003);
      const mesh = parseObj(new TextEncoder().encode(text).buffer);
      let rejected = false;
      try {
        parseObj(new TextEncoder().encode("v 0 0 0\nf 1 2 99\n").buffer);
      } catch {
        rejected = true;
      }
      let empty = "";
      try {
        parseObj(new TextEncoder().encode("# no levels crossed\n").buffer);
      } catch (error) {
        empty = String(error);
      }
      return { faces: mesh.indices.length / 3, rejected, empty: /Mesh is empty/.test(empty) };
    });
    expect(result).toEqual({ faces: 40_003, rejected: true, empty: true });
  });

  test("project switch clears the old model and cancels stale geometry", async ({ page }) => {
    await setup(page);
    await page.goto(`/viewer?run=${runs[0].id}`);
    await expect(page.getByText("2 faces", { exact: true })).toBeVisible();
    await page.route("**/v1/projects", (route) =>
      route.fulfill({ json: { projects: [{ ...project, id: "other", role: "viewer" }] } }),
    );
    await page.route("**/v1/projects/other/runs*", (route) =>
      route.fulfill({ json: { runs: [], total: 0, next_cursor: null } }),
    );
    await page.evaluate(() => localStorage.setItem("studio.project", "other"));
    await page.goto("/viewer");
    await expect(page.getByLabel("Interactive mesh")).toHaveCount(0);
  });

  test("OBJ texture seams remain distinct and huge coordinates retain finite normals", async ({ page }) => {
    await setup(page);
    await page.goto("/viewer");
    const result = await page.evaluate(async () => {
      const { parseObj } = await import("/src/mesh/geometry.ts");
      const seam = parseObj(
        new TextEncoder().encode(
          "v\t0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n" +
            "vt 0 0\nvt 1 0\nvt 0 1\nvt 1 1\nvt .5 .5\nf 1/1 2/2 3/3\nf 1/-1 3/3 4/4 # seam\n",
        ).buffer,
      );
      const huge = parseObj(new TextEncoder().encode("v 0 0 0\nv 1e30 0 0\nv 0 1e30 0\nf 1 2 3\n").buffer);
      return {
        vertices: seam.positions.length / 3,
        faces: seam.indices.length / 3,
        uv: seam.texcoords?.length,
        finite: huge.normals.every(Number.isFinite),
      };
    });
    expect(result).toEqual({ vertices: 5, faces: 2, uv: 10, finite: true });
  });

  test("missing explicit mesh never silently displays another model", async ({ page }) => {
    await setup(page);
    await page.goto(`/viewer?run=${runs[0].id}&mesh=missing.obj`);
    await expect(page.getByText("Linked mesh unavailable", { exact: true })).toBeVisible();
    await expect(page.getByLabel("Interactive mesh")).toHaveCount(0);
  });

  test("geometry failure stays explicit when switching display modes", async ({ page }) => {
    await setup(page);
    const unavailable = (route: Route) =>
      route.fulfill({ status: 409, json: { error: { message: "Geometry rejected" } } });
    await page.route("**/components/geometry", unavailable);
    await page.context().route("**/components/geometry", unavailable);
    await page.goto(`/viewer?run=${runs[0].id}`);
    await expect(page.getByText("Mesh data unavailable (HTTP 409).", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Flattened", exact: true }).click();
    await expect(page.getByText("Mesh data unavailable (HTTP 409).", { exact: true })).toBeVisible();
    await expect(page.getByText("Loading full mesh", { exact: true })).toHaveCount(0);
  });

  test("OBJ rejects forward UV references rather than substituting zero coordinates", async ({ page }) => {
    await setup(page);
    await page.goto("/viewer");
    const rejected = await page.evaluate(async () => {
      const { parseObj } = await import("/src/mesh/geometry.ts");
      const input = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/1 2/2 3/3\nvt 0 0\nvt 1 0\nvt 0 1\n";
      try {
        parseObj(new TextEncoder().encode(input).buffer);
        return false;
      } catch {
        return true;
      }
    });
    expect(rejected).toBe(true);
  });

  test("texture loading charges resident geometry and cancels oversized bodies", async ({ page }) => {
    await setup(page);
    await page.goto("/viewer");
    const result = await page.evaluate(async () => {
      const { admitTexture, readBounded } = await import("/src/mesh/geometry.ts");
      const buffer = new ArrayBuffer(90 << 20);
      let rejected = false,
        cancelled = false;
      try {
        admitTexture(
          {
            positions: new Float32Array(buffer),
            normals: new Float32Array(buffer),
            indices: new Uint32Array([0, 1, 2]),
            center: [0, 0, 0],
          },
          4096,
          4096,
        );
      } catch {
        rejected = true;
      }
      const response = new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(new Uint8Array(20));
          },
          cancel() {
            cancelled = true;
          },
        }),
      );
      try {
        await readBounded(response, 10);
      } catch {
        /* expected admission rejection */
      }
      return { rejected, cancelled };
    });
    expect(result).toEqual({ rejected: true, cancelled: true });
  });

  test("WebGL failure persists across mode changes and keeps original download", async ({ page }) => {
    await setup(page);
    await page.addInitScript(() => {
      const get = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (kind, ...args) {
        return kind === "webgl2" ? null : get.call(this, kind, ...args);
      } as typeof get;
    });
    await page.goto(`/viewer?run=${runs[0].id}`);
    await expect(page.getByText(/WebGL2 is unavailable/)).toBeVisible();
    await page.getByRole("button", { name: "Flattened", exact: true }).click();
    await expect(page.getByText(/WebGL2 is unavailable/)).toBeVisible();
    await expect(page.getByRole("button", { name: "Download original", exact: true })).toBeEnabled();
  });

  test("packed parser rejects overlapping arrays, wrong topology and nonfinite UV", async ({ page }) => {
    await setup(page);
    await page.goto("/viewer");
    const result = await page.evaluate(
      async (bytes) => {
        const { parsePacked } = await import("/src/mesh/geometry.ts");
        const raw = new Uint8Array(bytes).buffer;
        const length = new DataView(raw).getUint32(0, true);
        const header = JSON.parse(new TextDecoder().decode(new Uint8Array(raw, 4, length)));
        const mutations = [
          (h: any) => {
            h.arrays.indices.offset = 0;
          },
          (h: any) => {
            h.vertices = 1_000_000_000;
          },
          (h: any) => {
            h.arrays.positions.count = 6;
          },
        ];
        return mutations.map((change) => {
          const h = structuredClone(header);
          change(h);
          let text = JSON.stringify(h);
          text += " ".repeat((4 - (text.length % 4)) % 4);
          const encoded = new TextEncoder().encode(text),
            packet = new Uint8Array(4 + encoded.length + raw.byteLength - 4 - length);
          new DataView(packet.buffer).setUint32(0, encoded.length, true);
          packet.set(encoded, 4);
          packet.set(new Uint8Array(raw, 4 + length), 4 + encoded.length);
          try {
            parsePacked(packet.buffer);
            return false;
          } catch {
            return true;
          }
        });
      },
      [...packed()],
    );
    expect(result).toEqual([true, true, true]);
  });

  test("reserved stage avoids vertical layout shift across mesh and CT texture loads with live progress", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 1000 });
    await installReferenceApi(page, "runs", "operator");

    let releaseGeometry!: () => void;
    const geometryGate = new Promise<void>((resolve) => {
      releaseGeometry = resolve;
    });
    let releaseTexture!: () => void;
    const textureGate = new Promise<void>((resolve) => {
      releaseTexture = resolve;
    });

    const serve = async (route: Route) => {
      const url = route.request().url();
      if (url.endsWith("/components/geometry")) {
        await geometryGate;
        const body = packed();
        return route.fulfill({
          body,
          contentType: "application/octet-stream",
          headers: {
            "X-Studio-Mesh-Binding": model.binding,
            "Content-Length": String(body.byteLength),
          },
        });
      }
      if (url.endsWith("/components/texture")) {
        await textureGate;
        return route.fulfill({
          body: png,
          contentType: "image/png",
          headers: {
            "X-Studio-Mesh-Binding": model.binding,
            "Content-Length": String(png.byteLength),
          },
        });
      }
      return route.fulfill({ json: { models: [model], next_cursor: null } });
    };
    await page.route("**/v1/projects/*/runs/*/mesh-models**", serve);
    await page.context().route("**/v1/projects/*/runs/*/mesh-models**", serve);

    await page.goto(`/viewer?run=${runs[0].id}`);

    const stage = page.locator('[data-mesh-stage="true"]');
    await expect(stage).toBeVisible();
    await expect(page.getByText("Loading full mesh", { exact: true })).toBeVisible();
    await expect(page.getByRole("progressbar", { name: "Loading full mesh" })).toBeVisible();

    const loadingBox = await stage.boundingBox();
    expect(loadingBox).not.toBeNull();
    expect(loadingBox!.height).toBeGreaterThanOrEqual(320);

    releaseGeometry();
    await expect(page.getByLabel("Interactive mesh")).toBeVisible();
    await expect(page.getByText("2 faces", { exact: true })).toBeVisible();

    const mountedBox = await stage.boundingBox();
    expect(mountedBox).not.toBeNull();
    expect(Math.abs(mountedBox!.y - loadingBox!.y)).toBeLessThanOrEqual(1);
    expect(Math.abs(mountedBox!.height - loadingBox!.height)).toBeLessThanOrEqual(1);

    await page.getByRole("button", { name: "3D + CT", exact: true }).click();
    const texturePill = page.locator('[data-texture-progress="true"]');
    await expect(texturePill).toBeVisible();
    await expect(texturePill).toContainText("Loading saved CT texture");
    await expect(texturePill.getByRole("progressbar", { name: "Loading saved CT texture" })).toBeVisible();

    const textureLoadingBox = await stage.boundingBox();
    expect(textureLoadingBox).not.toBeNull();
    expect(Math.abs(textureLoadingBox!.y - mountedBox!.y)).toBeLessThanOrEqual(1);
    expect(Math.abs(textureLoadingBox!.height - mountedBox!.height)).toBeLessThanOrEqual(1);

    releaseTexture();
    await expect(texturePill).toHaveCount(0);
    const textureLoadedBox = await stage.boundingBox();
    expect(textureLoadedBox).not.toBeNull();
    expect(Math.abs(textureLoadedBox!.y - mountedBox!.y)).toBeLessThanOrEqual(1);
    expect(Math.abs(textureLoadedBox!.height - mountedBox!.height)).toBeLessThanOrEqual(1);
  });

  test("webglcontextlost shows recovery overlay and webglcontextrestored restores mesh with preserved camera pose", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 1000 });
    await setup(page);
    await page.goto(`/viewer?run=${runs[0].id}`);

    const canvas = page.getByLabel("Interactive mesh", { exact: true });
    await expect(canvas).toBeVisible();
    const snapshot = () => canvas.evaluate((node) => (node as HTMLCanvasElement).toDataURL());
    const baseline = await snapshot();

    const toolbar = page.getByRole("toolbar", { name: "Mesh viewport controls", exact: true });
    await toolbar.getByRole("button", { name: "Rotate right", exact: true }).click();
    await toolbar.getByRole("button", { name: "Rotate right", exact: true }).click();
    await toolbar.getByRole("button", { name: "Zoom in", exact: true }).click();
    await expect.poll(snapshot).not.toBe(baseline);
    const posed = await snapshot();

    const defaultPrevented = await canvas.evaluate((node) => {
      const event = new Event("webglcontextlost", { cancelable: true });
      node.dispatchEvent(event);
      return event.defaultPrevented;
    });
    expect(defaultPrevented).toBe(true);

    const overlay = page.locator('[data-recovery-overlay="true"]');
    await expect(overlay).toBeVisible();
    await expect(overlay).toContainText("Restoring graphics context");
    await expect(overlay.getByRole("button", { name: "Reload viewer", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Download original", exact: true })).toBeEnabled();
    // Canvas remains mounted inside the stage so webglcontextrestored can fire.
    await expect(canvas).toHaveCount(1);

    await canvas.evaluate((node) => {
      node.dispatchEvent(new Event("webglcontextrestored"));
    });

    await expect(overlay).toHaveCount(0);
    await expect.poll(snapshot).toBe(posed);
  });

  test("Reload viewer recovers from initial WebGL2 failure while keeping Download original enabled", async ({
    page,
  }) => {
    await setup(page);
    await page.addInitScript(() => {
      const get = HTMLCanvasElement.prototype.getContext;
      let calls = 0;
      HTMLCanvasElement.prototype.getContext = function (kind, ...args) {
        if (kind === "webgl2" && calls === 0) {
          calls += 1;
          return null;
        }
        return get.call(this, kind, ...args);
      } as typeof get;
    });
    await page.goto(`/viewer?run=${runs[0].id}`);

    const overlay = page.locator('[data-recovery-overlay="true"]');
    await expect(overlay).toBeVisible();
    await expect(overlay).toContainText(/WebGL2 is unavailable/);
    await expect(page.getByRole("button", { name: "Download original", exact: true })).toBeEnabled();

    await overlay.getByRole("button", { name: "Reload viewer", exact: true }).click();
    await expect(overlay).toHaveCount(0);
    await expect(page.getByLabel("Interactive mesh", { exact: true })).toBeVisible();
  });

  test("Download original disables during download, blocks duplicate requests, and re-enables on completion", async ({
    page,
  }) => {
    await installReferenceApi(page, "runs", "operator");
    let downloadRequests = 0;
    let releaseDownload!: () => void;
    const downloadGate = new Promise<void>((resolve) => {
      releaseDownload = resolve;
    });
    const originalBody = Buffer.alloc(model.bytes, 65);

    const serve = async (route: Route) => {
      const url = route.request().url();
      if (url.endsWith("/components/geometry")) {
        return route.fulfill({
          body: packed(),
          contentType: "application/octet-stream",
          headers: { "X-Studio-Mesh-Binding": model.binding },
        });
      }
      if (url.endsWith("/components/original")) {
        downloadRequests += 1;
        await downloadGate;
        return route.fulfill({
          body: originalBody,
          contentType: "application/octet-stream",
          headers: {
            "X-Studio-Mesh-Binding": model.binding,
            "Content-Length": String(originalBody.byteLength),
          },
        });
      }
      return route.fulfill({ json: { models: [model], next_cursor: null } });
    };
    await page.route("**/v1/projects/*/runs/*/mesh-models**", serve);
    await page.context().route("**/v1/projects/*/runs/*/mesh-models**", serve);

    await page.goto(`/viewer?run=${runs[0].id}`);
    const downloadBtn = page.getByRole("button", { name: "Download original", exact: true });
    await expect(downloadBtn).toBeEnabled();

    await downloadBtn.click();
    const busyBtn = page.getByRole("button", { name: /Downloading|Verifying checksum/ });
    await expect(busyBtn).toBeDisabled();
    await expect(busyBtn).toHaveAttribute("aria-busy", "true");
    // Attempting a forced second click while disabled must not trigger a duplicate request.
    await busyBtn.click({ force: true });
    expect(downloadRequests).toBe(1);

    releaseDownload();
    await expect(page.getByRole("button", { name: "Download original", exact: true })).toBeEnabled();
    expect(downloadRequests).toBe(1);
  });
});
