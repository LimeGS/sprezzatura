import test from "node:test";
import assert from "node:assert/strict";
import {
  createScroll3DController,
  type Scroll3DRenderState,
  type Scroll3DView,
} from "../src/screens/scroll3dController";
import type { PreviewPoints, ScanPreview } from "../src/scanPreview";
import type { Box } from "../src/screens/roiHelpers";

interface MockHarness {
  canvas: HTMLCanvasElement;
  wrapper: HTMLElement;
  viewRef: { current: Scroll3DView };
  metrics: {
    createImageData: number;
    putImageData: number;
    lastImageData: ImageData | null;
    float32Allocs: number;
    rafScheduled: number;
    rafCanceled: number;
    strokes: number;
    arcs: number;
    canvasAddListeners: number;
    canvasRemoveListeners: number;
    docAddListeners: number;
    docRemoveListeners: number;
    ioObserved: number;
    ioDisconnected: number;
    readyCalls: number;
  };
  pendingFrames: Map<number, FrameRequestCallback>;
  flushNextFrame: (timestamp: number) => boolean;
  setHidden: (hidden: boolean) => void;
  setIntersecting: (isIntersecting: boolean) => void;
  dispatchCanvasEvent: (type: string, event: Record<string, unknown>) => void;
  restore: () => void;
}

function createHarness(initialHidden = false): MockHarness {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevRAF = globalThis.requestAnimationFrame;
  const prevCancelRAF = globalThis.cancelAnimationFrame;
  const prevIO = globalThis.IntersectionObserver;
  const prevFloat32 = globalThis.Float32Array;

  const metrics = {
    createImageData: 0,
    putImageData: 0,
    lastImageData: null as ImageData | null,
    float32Allocs: 0,
    rafScheduled: 0,
    rafCanceled: 0,
    strokes: 0,
    arcs: 0,
    canvasAddListeners: 0,
    canvasRemoveListeners: 0,
    docAddListeners: 0,
    docRemoveListeners: 0,
    ioObserved: 0,
    ioDisconnected: 0,
    readyCalls: 0,
  };

  let nextFrameId = 1;
  const pendingFrames = new Map<number, FrameRequestCallback>();

  globalThis.requestAnimationFrame = ((cb: FrameRequestCallback) => {
    const id = nextFrameId++;
    metrics.rafScheduled += 1;
    pendingFrames.set(id, cb);
    return id;
  }) as typeof requestAnimationFrame;

  globalThis.cancelAnimationFrame = ((id: number) => {
    if (pendingFrames.delete(id)) {
      metrics.rafCanceled += 1;
    }
  }) as typeof cancelAnimationFrame;

  let ioCallback: IntersectionObserverCallback | null = null;
  class MockIntersectionObserver {
    constructor(cb: IntersectionObserverCallback) {
      ioCallback = cb;
    }
    observe() {
      metrics.ioObserved += 1;
    }
    disconnect() {
      metrics.ioDisconnected += 1;
    }
    unobserve() {}
    takeRecords() {
      return [];
    }
  }
  Object.defineProperty(globalThis, "IntersectionObserver", {
    value: MockIntersectionObserver,
    configurable: true,
    writable: true,
  });

  const OrigFloat32Array = prevFloat32;
  const TrackedFloat32Array = new Proxy(OrigFloat32Array, {
    construct(target, args, newTarget) {
      metrics.float32Allocs += 1;
      return Reflect.construct(target, args, newTarget);
    },
  });
  Object.defineProperty(globalThis, "Float32Array", {
    value: TrackedFloat32Array,
    configurable: true,
    writable: true,
  });

  const docListeners = new Map<string, Set<EventListener>>();
  const documentObj = {
    hidden: initialHidden,
    addEventListener(type: string, listener: EventListener) {
      metrics.docAddListeners += 1;
      let set = docListeners.get(type);
      if (!set) {
        set = new Set();
        docListeners.set(type, set);
      }
      set.add(listener);
    },
    removeEventListener(type: string, listener: EventListener) {
      metrics.docRemoveListeners += 1;
      docListeners.get(type)?.delete(listener);
    },
  };
  Object.defineProperty(globalThis, "document", { value: documentObj, configurable: true, writable: true });
  Object.defineProperty(globalThis, "window", {
    value: { devicePixelRatio: 1 },
    configurable: true,
    writable: true,
  });

  const context = {
    strokeStyle: "",
    fillStyle: "",
    lineWidth: 1,
    createImageData(width: number, height: number): ImageData {
      metrics.createImageData += 1;
      return {
        width,
        height,
        data: new Uint8ClampedArray(width * height * 4),
        colorSpace: "srgb",
      } as ImageData;
    },
    putImageData(imageData: ImageData) {
      metrics.putImageData += 1;
      metrics.lastImageData = imageData;
    },
    setTransform() {},
    beginPath() {},
    moveTo() {},
    lineTo() {},
    stroke() {
      metrics.strokes += 1;
    },
    arc() {
      metrics.arcs += 1;
    },
    fillRect() {},
  };

  const canvasListeners = new Map<string, Set<EventListener>>();
  const canvas = {
    width: 0,
    height: 0,
    dataset: {} as Record<string, string>,
    style: { cursor: "" },
    getContext(type: string) {
      return type === "2d" ? context : null;
    },
    setPointerCapture() {},
    addEventListener(type: string, listener: EventListener) {
      metrics.canvasAddListeners += 1;
      let set = canvasListeners.get(type);
      if (!set) {
        set = new Set();
        canvasListeners.set(type, set);
      }
      set.add(listener);
    },
    removeEventListener(type: string, listener: EventListener) {
      metrics.canvasRemoveListeners += 1;
      canvasListeners.get(type)?.delete(listener);
    },
  } as unknown as HTMLCanvasElement;

  const wrapper = {} as HTMLElement;
  const viewRef = { current: { yaw: 0.7, pitch: 0.35, zoom: 1 } };

  return {
    canvas,
    wrapper,
    viewRef,
    metrics,
    pendingFrames,
    flushNextFrame(timestamp: number) {
      const next = pendingFrames.entries().next();
      if (next.done) return false;
      const [id, cb] = next.value;
      pendingFrames.delete(id);
      cb(timestamp);
      return true;
    },
    setHidden(hidden: boolean) {
      documentObj.hidden = hidden;
      for (const listener of docListeners.get("visibilitychange") ?? []) {
        listener({ type: "visibilitychange" } as Event);
      }
    },
    setIntersecting(isIntersecting: boolean) {
      if (ioCallback) {
        ioCallback([{ isIntersecting } as IntersectionObserverEntry], {} as IntersectionObserver);
      }
    },
    dispatchCanvasEvent(type: string, event: Record<string, unknown>) {
      for (const listener of canvasListeners.get(type) ?? []) {
        listener(event as unknown as Event);
      }
    },
    restore() {
      Object.defineProperty(globalThis, "window", { value: prevWindow, configurable: true, writable: true });
      Object.defineProperty(globalThis, "document", { value: prevDocument, configurable: true, writable: true });
      globalThis.requestAnimationFrame = prevRAF;
      globalThis.cancelAnimationFrame = prevCancelRAF;
      Object.defineProperty(globalThis, "IntersectionObserver", { value: prevIO, configurable: true, writable: true });
      Object.defineProperty(globalThis, "Float32Array", { value: prevFloat32, configurable: true, writable: true });
    },
  };
}

function makeFixture(): {
  preview: ScanPreview;
  points: PreviewPoints;
  masks: Uint8Array;
  box: Box;
} {
  const preview: ScanPreview = {
    source: "https://example.invalid/scan.zarr",
    nativeShape: [64, 64, 64],
    level: { path: "1", shape: [32, 32, 32], chunks: [32, 32, 32], separator: "/" },
    ratio: [2, 2, 2],
  };
  const points: PreviewPoints = {
    positions: new Float32Array([10, 12, 14, 16, 16, 16, 20, 18, 22]),
    intensities: new Uint8Array([100, 150, 200]),
    count: 3,
  };
  const masks = new Uint8Array([0, 1, 3]);
  const box: Box = { x0: 10, x1: 40, y0: 10, y1: 40, z0: 10, z1: 40 };
  return { preview, points, masks, box };
}

test("Scroll3D pauses rAF and putImageData when tab is hidden and resumes cleanly on visibilitychange", () => {
  const fixture = makeFixture();
  const h = createHarness(false);
  try {
    const controller = createScroll3DController({
      canvas: h.canvas,
      wrapper: h.wrapper,
      viewRef: h.viewRef,
      onReady: () => {
        h.metrics.readyCalls += 1;
      },
    });

    const state: Scroll3DRenderState = {
      ...fixture,
      size: { width: 200, height: 150 },
      spinning: true,
      visibleLayers: 3,
    };
    controller.update(state);
    assert.equal(h.metrics.readyCalls, 1);
    assert.equal(h.metrics.putImageData, 1);
    assert.equal(h.pendingFrames.size, 1);

    // Advance two frames while visible
    h.flushNextFrame(100);
    const yawAfterFirst = h.viewRef.current.yaw;
    h.flushNextFrame(150);
    assert.ok(h.viewRef.current.yaw > yawAfterFirst, "yaw should advance while visible and spinning");

    // Hide tab -> pending rAF canceled, 0 frames scheduled, 0 putImageData calls
    h.setHidden(true);
    assert.equal(h.pendingFrames.size, 0, "no rAF should remain scheduled when document.hidden is true");
    const putBeforeHidden = h.metrics.putImageData;
    const rafBeforeHidden = h.metrics.rafScheduled;
    const yawWhenHidden = h.viewRef.current.yaw;

    // Updating box while hidden must NOT draw or schedule rAF
    controller.update({ ...state, box: { ...fixture.box, x0: 12 } });
    assert.equal(h.metrics.putImageData, putBeforeHidden);
    assert.equal(h.metrics.rafScheduled, rafBeforeHidden);
    assert.equal(h.pendingFrames.size, 0);

    // Restore visibility -> immediately draws latest box and resumes spinning without yaw jump
    h.setHidden(false);
    assert.equal(h.metrics.putImageData, putBeforeHidden + 1);
    assert.equal(h.viewRef.current.yaw, yawWhenHidden, "resuming visibility must not jump yaw");
    assert.equal(h.pendingFrames.size, 1);

    // First rAF after resume establishes baseline time without jumping yaw
    h.flushNextFrame(10000);
    assert.equal(h.viewRef.current.yaw, yawWhenHidden);
    // Second rAF advances smoothly
    h.flushNextFrame(10050);
    assert.ok(h.viewRef.current.yaw > yawWhenHidden);

    controller.dispose();
    assert.equal(h.pendingFrames.size, 0);
    assert.equal(h.metrics.ioDisconnected, 1);
    assert.equal(h.metrics.docRemoveListeners, 1);
    assert.equal(h.metrics.canvasRemoveListeners, h.metrics.canvasAddListeners);
  } finally {
    h.restore();
  }
});

test("Scroll3D pauses rendering when IntersectionObserver reports offscreen and resumes on re-entry", () => {
  const fixture = makeFixture();
  const h = createHarness(false);
  try {
    const controller = createScroll3DController({
      canvas: h.canvas,
      wrapper: h.wrapper,
      viewRef: h.viewRef,
      onReady: () => {
        h.metrics.readyCalls += 1;
      },
    });
    const state: Scroll3DRenderState = {
      ...fixture,
      size: { width: 200, height: 150 },
      spinning: true,
      visibleLayers: 3,
    };
    controller.update(state);
    assert.equal(h.pendingFrames.size, 1);

    // Scroll canvas out of viewport
    h.setIntersecting(false);
    assert.equal(h.pendingFrames.size, 0, "offscreen canvas must cancel pending rAF");
    const putCount = h.metrics.putImageData;
    const rafCount = h.metrics.rafScheduled;

    // Duplicate false entry is a no-op
    h.setIntersecting(false);
    assert.equal(h.metrics.putImageData, putCount);
    assert.equal(h.metrics.rafScheduled, rafCount);

    // Re-enter viewport -> resumes spinning cleanly
    h.setIntersecting(true);
    assert.equal(h.pendingFrames.size, 1, "re-entering viewport while spinning must resume rAF");
    h.flushNextFrame(100);
    assert.equal(h.metrics.putImageData, putCount + 1);

    controller.dispose();
  } finally {
    h.restore();
  }
});

test("Scroll3D reuses ImageData and Float32Array across 10 box edits, spinning toggles, and layer toggles", () => {
  const fixture = makeFixture();
  const h = createHarness(false);
  try {
    const controller = createScroll3DController({
      canvas: h.canvas,
      wrapper: h.wrapper,
      viewRef: h.viewRef,
      onReady: () => {
        h.metrics.readyCalls += 1;
      },
    });
    const baseState: Scroll3DRenderState = {
      ...fixture,
      size: { width: 240, height: 180 },
      spinning: false,
      visibleLayers: 3,
    };

    // Initial mount allocates exactly one ImageData and one Float32Array
    controller.update(baseState);
    assert.equal(h.metrics.createImageData, 1);
    assert.equal(h.metrics.float32Allocs, 1);
    const initialImageData = h.metrics.lastImageData;
    const initialAddListeners = h.metrics.canvasAddListeners;

    // 10 sequential ROI box edits -> 0 buffer reallocations, 0 listener reattachments, 0 rAFs
    for (let i = 1; i <= 10; i += 1) {
      controller.update({
        ...baseState,
        box: { ...fixture.box, x0: 10 + i, x1: 40 + i },
      });
    }
    assert.equal(h.metrics.createImageData, 1, "10 box edits must perform 0 createImageData reallocations");
    assert.equal(h.metrics.float32Allocs, 1, "10 box edits must perform 0 Float32Array reallocations");
    assert.equal(h.metrics.lastImageData, initialImageData, "putImageData must reuse the same ImageData instance");
    assert.equal(h.metrics.canvasAddListeners, initialAddListeners, "pointer/wheel listeners must stay attached");
    assert.equal(h.metrics.canvasRemoveListeners, 0);
    assert.equal(h.pendingFrames.size, 0, "paused Scroll3D must not schedule background rAF on box edits");

    // Small-span box triggers target reticle (arc) without reallocating
    controller.update({
      ...baseState,
      box: { x0: 20, x1: 21, y0: 20, y1: 21, z0: 20, z1: 21 },
    });
    assert.ok(h.metrics.arcs > 0, "small-span box must draw target reticle");
    assert.equal(h.metrics.createImageData, 1);
    assert.equal(h.metrics.float32Allocs, 1);

    // Null box & layer toggles & spinning toggles reuse buffers
    controller.update({ ...baseState, box: null, visibleLayers: 1 });
    controller.update({ ...baseState, box: null, visibleLayers: 2, spinning: true });
    assert.equal(h.pendingFrames.size, 1);
    controller.update({ ...baseState, box: null, visibleLayers: 2, spinning: false });
    assert.equal(h.pendingFrames.size, 0);
    assert.equal(h.metrics.createImageData, 1);
    assert.equal(h.metrics.float32Allocs, 1);

    // Resizing reallocates buffers exactly once for the new dimensions
    controller.update({ ...baseState, size: { width: 320, height: 200 } });
    assert.equal(h.metrics.createImageData, 2);
    assert.equal(h.metrics.float32Allocs, 2);
    assert.notEqual(h.metrics.lastImageData, initialImageData);

    // Zero size cancels frames and skips drawing
    controller.update({ ...baseState, size: { width: 0, height: 0 }, spinning: true });
    assert.equal(h.pendingFrames.size, 0);

    controller.dispose();
  } finally {
    h.restore();
  }
});

test("Scroll3D renders strictly on demand for pointer drag and wheel zoom when spinning is false", () => {
  const fixture = makeFixture();
  const h = createHarness(false);
  try {
    const controller = createScroll3DController({
      canvas: h.canvas,
      wrapper: h.wrapper,
      viewRef: h.viewRef,
      onReady: () => {
        h.metrics.readyCalls += 1;
      },
    });
    controller.update({
      ...fixture,
      size: { width: 200, height: 150 },
      spinning: false,
      visibleLayers: 3,
    });
    assert.equal(h.pendingFrames.size, 0);
    const initialYaw = h.viewRef.current.yaw;
    const initialZoom = h.viewRef.current.zoom;

    // Pointer drag schedules a single rAF and does not continue looping
    h.dispatchCanvasEvent("pointerdown", { clientX: 50, clientY: 50, pointerId: 1 });
    assert.equal(h.canvas.style.cursor, "grabbing");
    h.dispatchCanvasEvent("pointermove", { clientX: 70, clientY: 60 });
    h.dispatchCanvasEvent("pointermove", { clientX: 80, clientY: 65 });
    assert.equal(h.pendingFrames.size, 1, "multiple pointermove events should coalesce into one rAF");
    assert.notEqual(h.viewRef.current.yaw, initialYaw);
    h.flushNextFrame(100);
    assert.equal(h.pendingFrames.size, 0, "on-demand drag render must not schedule follow-up rAF when paused");
    h.dispatchCanvasEvent("pointerup", {});
    assert.equal(h.canvas.style.cursor, "grab");

    // Wheel zoom schedules a single rAF and calls preventDefault
    let prevented = false;
    h.dispatchCanvasEvent("wheel", {
      deltaY: -120,
      preventDefault() {
        prevented = true;
      },
    });
    assert.equal(prevented, true);
    assert.ok(h.viewRef.current.zoom > initialZoom);
    assert.equal(h.pendingFrames.size, 1);
    h.flushNextFrame(200);
    assert.equal(h.pendingFrames.size, 0);

    // Zero buffer reallocations during drag + zoom
    assert.equal(h.metrics.createImageData, 1);
    assert.equal(h.metrics.float32Allocs, 1);

    controller.dispose();
  } finally {
    h.restore();
  }
});

test("Scroll3D controller imperative rotate, zoom, and reset clamp bounds and redraw when pausing spin", () => {
  const fixture = makeFixture();
  const h = createHarness(false);
  try {
    const controller = createScroll3DController({
      canvas: h.canvas,
      wrapper: h.wrapper,
      viewRef: h.viewRef,
      onReady: () => {
        h.metrics.readyCalls += 1;
      },
    });
    const state: Scroll3DRenderState = {
      ...fixture,
      size: { width: 200, height: 150 },
      spinning: true,
      visibleLayers: 3,
    };
    controller.update(state);
    const putBefore = h.metrics.putImageData;

    // Manual orbit + pausing spinning in the same turn still redraws the rotated frame
    controller.rotate(1, 1);
    assert.ok(h.viewRef.current.yaw > 0.7);
    assert.ok(h.viewRef.current.pitch > 0.35);
    controller.update({ ...state, spinning: false });
    assert.equal(h.metrics.putImageData, putBefore + 1, "dirty view must redraw when spinning pauses");
    assert.equal(h.pendingFrames.size, 0);

    // Pitch clamps to [-1.2, 1.2]
    for (let i = 0; i < 30; i += 1) controller.rotate(0, 1);
    assert.equal(h.viewRef.current.pitch, 1.2);
    for (let i = 0; i < 60; i += 1) controller.rotate(0, -1);
    assert.equal(h.viewRef.current.pitch, -1.2);

    // Zoom clamps to [0.5, 60]
    for (let i = 0; i < 40; i += 1) controller.zoom(1);
    assert.equal(h.viewRef.current.zoom, 60);
    for (let i = 0; i < 60; i += 1) controller.zoom(-1);
    assert.equal(h.viewRef.current.zoom, 0.5);

    // Reset restores default camera and schedules redraw
    h.flushNextFrame(100);
    controller.reset();
    assert.deepEqual(h.viewRef.current, { yaw: 0.7, pitch: 0.35, zoom: 1 });
    assert.equal(h.pendingFrames.size, 1);
    h.flushNextFrame(200);
    assert.equal(h.pendingFrames.size, 0);

    // Disposed controller ignores imperative calls
    controller.dispose();
    controller.rotate(1, 0);
    controller.zoom(1);
    controller.reset();
    assert.deepEqual(h.viewRef.current, { yaw: 0.7, pitch: 0.35, zoom: 1 });
  } finally {
    h.restore();
  }
});

test("Scroll3D invokes onInteract once on pointer drag, redraws when spinning pauses, and does not resume on pointerup", () => {
  const fixture = makeFixture();
  const h = createHarness(false);
  try {
    let interactCalls = 0;
    let spinning = true;
    const state = (): Scroll3DRenderState => ({
      ...fixture,
      size: { width: 200, height: 150 },
      spinning,
      visibleLayers: 3,
    });
    const controller = createScroll3DController({
      canvas: h.canvas,
      wrapper: h.wrapper,
      viewRef: h.viewRef,
      onReady: () => {
        h.metrics.readyCalls += 1;
      },
      onInteract: () => {
        interactCalls += 1;
        spinning = false;
        controller.update(state());
      },
    });
    controller.update(state());
    assert.equal(h.pendingFrames.size, 1);

    // Click without dragging does not invoke onInteract
    h.dispatchCanvasEvent("pointerdown", { clientX: 50, clientY: 50, pointerId: 1 });
    h.dispatchCanvasEvent("pointermove", { clientX: 50, clientY: 50 });
    h.dispatchCanvasEvent("pointerup", {});
    assert.equal(interactCalls, 0);
    assert.equal(spinning, true);

    // Pointer drag invokes onInteract once, pauses spinning, redraws rotated frame, and stays paused after pointerup
    const putBeforeDrag = h.metrics.putImageData;
    const yawBeforeDrag = h.viewRef.current.yaw;
    h.dispatchCanvasEvent("pointerdown", { clientX: 50, clientY: 50, pointerId: 2 });
    h.dispatchCanvasEvent("pointermove", { clientX: 80, clientY: 60 });
    h.dispatchCanvasEvent("pointermove", { clientX: 95, clientY: 65 });
    assert.equal(interactCalls, 1, "onInteract should fire once per drag");
    assert.equal(spinning, false, "dragging must pause spinning");
    assert.ok(h.viewRef.current.yaw > yawBeforeDrag);
    assert.ok(h.metrics.putImageData > putBeforeDrag, "dirty rotated frame must draw when spinning pauses");
    h.flushNextFrame(200);
    h.dispatchCanvasEvent("pointerup", {});
    assert.equal(h.pendingFrames.size, 0, "pointerup must not resume background rAF");
    assert.equal(spinning, false);

    controller.dispose();
  } finally {
    h.restore();
  }
});
