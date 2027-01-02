import test from "node:test";
import assert from "node:assert/strict";
import { renderToStaticMarkup } from "react-dom/server";
import { ViewportControls } from "../src/components/ViewportControls";
import { createViewportKeyDownHandler, type ViewportKeyEvent } from "../src/components/useViewportKeyboard";
import { MeshCanvas } from "../src/mesh/MeshCanvas";
import { installBrowserEnv, renderWithQuery } from "./test_env";

function makeKeyEvent(
  key: string,
  overrides: Partial<Omit<ViewportKeyEvent, "key" | "preventDefault">> = {},
): { event: ViewportKeyEvent; prevented: () => boolean } {
  let isPrevented = false;
  return {
    event: {
      key,
      shiftKey: false,
      ctrlKey: false,
      metaKey: false,
      altKey: false,
      ...overrides,
      preventDefault() {
        isPrevented = true;
      },
    },
    prevented: () => isPrevented,
  };
}

test("createViewportKeyDownHandler maps arrows, Shift+arrows, flat mode, zoom, reset, and ignores modifiers", () => {
  const calls: string[] = [];
  const actions = {
    rotate(dx: number, dy: number) {
      calls.push(`rotate:${dx},${dy}`);
    },
    pan(dx: number, dy: number) {
      calls.push(`pan:${dx},${dy}`);
    },
    zoom(dir: 1 | -1) {
      calls.push(`zoom:${dir}`);
    },
    reset() {
      calls.push("reset");
    },
  };

  const handler3d = createViewportKeyDownHandler({ actions, canRotate: true });
  for (const [key, expected] of [
    ["ArrowLeft", "rotate:-1,0"],
    ["ArrowRight", "rotate:1,0"],
    ["ArrowUp", "rotate:0,1"],
    ["ArrowDown", "rotate:0,-1"],
    ["+", "zoom:1"],
    ["=", "zoom:1"],
    ["-", "zoom:-1"],
    ["0", "reset"],
    ["Home", "reset"],
  ] as const) {
    const { event, prevented } = makeKeyEvent(key);
    handler3d(event);
    assert.equal(prevented(), true, `${key} should call preventDefault`);
    assert.equal(calls.at(-1), expected);
  }

  // Shift + arrows pans in 3D mode
  const shiftLeft = makeKeyEvent("ArrowLeft", { shiftKey: true });
  handler3d(shiftLeft.event);
  assert.equal(shiftLeft.prevented(), true);
  assert.equal(calls.at(-1), "pan:-1,0");

  // Flat mode routes plain arrows to pan
  const handlerFlat = createViewportKeyDownHandler({ actions, canRotate: false });
  const flatUp = makeKeyEvent("ArrowUp");
  handlerFlat(flatUp.event);
  assert.equal(flatUp.prevented(), true);
  assert.equal(calls.at(-1), "pan:0,1");

  // Modifier keys (Ctrl, Meta, Alt) and unrelated keys are ignored
  const countBefore = calls.length;
  for (const ev of [
    makeKeyEvent("ArrowLeft", { ctrlKey: true }),
    makeKeyEvent("=", { metaKey: true }),
    makeKeyEvent("0", { altKey: true }),
    makeKeyEvent("Tab"),
    makeKeyEvent("Escape"),
  ]) {
    handler3d(ev.event);
    assert.equal(ev.prevented(), false);
  }
  assert.equal(calls.length, countBefore);

  // When pan is omitted, Shift+Arrow is a no-op and does not rotate
  const rotateOnlyCalls: string[] = [];
  const rotateOnly = createViewportKeyDownHandler({
    actions: {
      rotate(dx, dy) {
        rotateOnlyCalls.push(`rotate:${dx},${dy}`);
      },
      zoom(dir) {
        rotateOnlyCalls.push(`zoom:${dir}`);
      },
      reset() {
        rotateOnlyCalls.push("reset");
      },
    },
  });
  const shiftNoPan = makeKeyEvent("ArrowRight", { shiftKey: true });
  rotateOnly(shiftNoPan.event);
  assert.equal(shiftNoPan.prevented(), false);
  assert.deepEqual(rotateOnlyCalls, []);
});

test("ViewportControls renders accessible toolbar, button sizes, flat-mode disable, optional pan, and trailing slot", () => {
  const fullHtml = renderToStaticMarkup(
    <ViewportControls
      label="Mesh viewport controls"
      canRotate
      onRotate={() => {}}
      onPan={() => {}}
      onZoom={() => {}}
      onReset={() => {}}
      trailing={<button type="button">Pause rotation</button>}
    />,
  );
  assert.ok(fullHtml.includes('role="toolbar"'));
  assert.ok(fullHtml.includes('aria-label="Mesh viewport controls"'));
  for (const label of [
    "Rotate left",
    "Rotate right",
    "Rotate up",
    "Rotate down",
    "Pan left",
    "Pan right",
    "Pan up",
    "Pan down",
    "Zoom in",
    "Zoom out",
  ]) {
    assert.ok(fullHtml.includes(`aria-label="${label}"`), `missing button ${label}`);
  }
  assert.ok(fullHtml.includes("Reset view"));
  assert.ok(fullHtml.includes("Pause rotation"));
  assert.ok(fullHtml.includes('data-size="icon-sm"'));
  assert.ok(fullHtml.includes('data-size="sm"'));
  assert.ok(fullHtml.includes('aria-hidden="true"'));
  assert.ok(!fullHtml.includes("disabled="));

  // Flat mode disables rotate buttons and omits pan/trailing when not provided
  const flatHtml = renderToStaticMarkup(
    <ViewportControls canRotate={false} onRotate={() => {}} onZoom={() => {}} onReset={() => {}} />,
  );
  assert.ok(flatHtml.includes('aria-label="Viewport controls"'));
  assert.ok(flatHtml.includes("disabled="));
  assert.ok(!flatHtml.includes('aria-label="Pan left"'));
});

test("MeshCanvas exposes role=application, aria-roledescription, aria-describedby, fallback text, and ViewportControls", () => {
  const env = installBrowserEnv("http://localhost:5173/viewer");
  try {
    const geometry = {
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      indices: new Uint32Array([0, 1, 2]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
      center: [0, 0, 0] as [number, number, number],
    };

    const mesh3dHtml = renderWithQuery(<MeshCanvas geometry={geometry} mode="3d" onError={() => {}} />);
    assert.ok(mesh3dHtml.includes('role="application"'));
    assert.ok(mesh3dHtml.includes('aria-roledescription="3D mesh viewport"'));
    assert.ok(mesh3dHtml.includes('aria-label="Interactive mesh"'));
    assert.ok(mesh3dHtml.includes('tabindex="0"'));
    assert.ok(mesh3dHtml.includes("focus-ring-inset"));
    assert.ok(mesh3dHtml.includes("focus-visible:ring-inset"));
    assert.ok(mesh3dHtml.includes("focus-visible:ring-ring"));
    assert.ok(!mesh3dHtml.includes("focus-visible:ring-ring/50"));
    assert.ok(mesh3dHtml.includes("Interactive mesh canvas."));
    assert.ok(mesh3dHtml.includes('role="toolbar"'));
    assert.ok(mesh3dHtml.includes('aria-label="Mesh viewport controls"'));
    assert.ok(mesh3dHtml.includes("Tab to leave canvas"));
    const meshDescribedBy = mesh3dHtml.match(/aria-describedby="([^"]+)"/)?.[1];
    assert.ok(meshDescribedBy, "MeshCanvas canvas must have aria-describedby");
    assert.ok(mesh3dHtml.includes(`id="${meshDescribedBy}"`), "MeshCanvas help text must match aria-describedby");

    const meshFlatHtml = renderWithQuery(<MeshCanvas geometry={geometry} mode="flat" onError={() => {}} />);
    assert.ok(meshFlatHtml.includes('aria-roledescription="Flattened mesh viewport"'));
    assert.ok(meshFlatHtml.includes("disabled="));
  } finally {
    env.restore();
  }
});
