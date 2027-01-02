import type { PreviewPoints, ScanPreview } from "../scanPreview";
import { clamp, popcount, type Box } from "./roiHelpers";

export const COVERAGE_COLORS = [null, [66, 211, 237], [255, 189, 88], [197, 153, 255]] as const;

export interface Scroll3DView {
  yaw: number;
  pitch: number;
  zoom: number;
}

export interface Scroll3DRenderState {
  preview: ScanPreview;
  points: PreviewPoints;
  masks: Uint8Array;
  box: Box | null;
  size: { width: number; height: number };
  spinning: boolean;
  visibleLayers: number;
}

interface RenderBuffers {
  pixelWidth: number;
  pixelHeight: number;
  pixels: ImageData;
  words: Uint32Array;
  depthBuffer: Float32Array;
}

export interface Scroll3DController {
  update: (next: Scroll3DRenderState) => void;
  rotate: (dx: number, dy: number) => void;
  zoom: (direction: 1 | -1) => void;
  reset: () => void;
  dispose: () => void;
}

function buildBoxCorners(box: Box | null, ratio: [number, number, number]): number[][] {
  if (!box) return [];
  const [ratioZ, ratioY, ratioX] = ratio;
  const corners: number[][] = [];
  for (const x of [box.x0 / ratioX, box.x1 / ratioX]) {
    for (const y of [box.y0 / ratioY, box.y1 / ratioY]) {
      for (const z of [box.z0 / ratioZ, box.z1 / ratioZ]) {
        corners.push([x, y, z]);
      }
    }
  }
  return corners;
}

export function createScroll3DController({
  canvas,
  wrapper,
  viewRef,
  onReady,
  onInteract,
}: {
  canvas: HTMLCanvasElement;
  wrapper: HTMLElement;
  viewRef: { current: Scroll3DView };
  onReady: () => void;
  onInteract?: () => void;
}): Scroll3DController {
  const context = canvas.getContext("2d");

  let state: Scroll3DRenderState | null = null;
  let corners: number[][] = [];
  let buffers: RenderBuffers | null = null;
  let frame = 0;
  let previousTime = 0;
  let dragging: [number, number] | null = null;
  let dragNotified = false;
  let inViewport = true;
  let dirty = true;
  let hasDrawn = false;
  let readyNotified = false;
  let disposed = false;

  const isVisible = () => !document.hidden && inViewport;

  const cancelFrame = () => {
    if (frame) {
      cancelAnimationFrame(frame);
      frame = 0;
    }
  };

  const ensureBuffers = (ctx: CanvasRenderingContext2D, pixelWidth: number, pixelHeight: number): RenderBuffers => {
    if (!buffers || buffers.pixelWidth !== pixelWidth || buffers.pixelHeight !== pixelHeight) {
      const pixels = ctx.createImageData(pixelWidth, pixelHeight);
      const words = new Uint32Array(pixels.data.buffer);
      const depthBuffer = new Float32Array(pixelWidth * pixelHeight);
      buffers = { pixelWidth, pixelHeight, pixels, words, depthBuffer };
    }
    return buffers;
  };

  const draw = (time?: number) => {
    if (disposed || !context || !state) return;
    cancelFrame();
    const { preview, points, masks, box, size, spinning, visibleLayers } = state;
    if (!size.width || !size.height) return;
    if (!isVisible()) {
      previousTime = 0;
      dirty = true;
      return;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(size.width * dpr);
    const pixelHeight = Math.round(size.height * dpr);
    if (!pixelWidth || !pixelHeight) return;

    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }

    const { pixels, words, depthBuffer } = ensureBuffers(context, pixelWidth, pixelHeight);

    if (typeof time === "number" && time > 0) {
      if (spinning && !dragging && previousTime > 0) {
        viewRef.current.yaw =
          (viewRef.current.yaw + (Math.min(time - previousTime, 100) * Math.PI * 2) / 30000) % (Math.PI * 2);
      }
      previousTime = time;
    }

    const [depth, height, width] = preview.level.shape;
    const [ratioZ, ratioY, ratioX] = preview.ratio;
    const pivot = [width / 2, height / 2, depth / 2];
    const diameter = Math.max(Math.hypot(width, height), 1);

    const { yaw, pitch, zoom } = viewRef.current;
    const cosYaw = Math.cos(yaw);
    const sinYaw = Math.sin(yaw);
    const cosPitch = Math.cos(pitch);
    const sinPitch = Math.sin(pitch);
    // Fit the entire volume throughout a turn, even with an off-centre ROI.
    const projectedHeight = depth * Math.abs(cosPitch) + diameter * Math.abs(sinPitch);
    const scale = Math.min(size.width / diameter, size.height / Math.max(projectedHeight, 1)) * 0.9 * zoom;
    const project = (x: number, y: number, z: number) => {
      const dx = x - pivot[0];
      const dy = y - pivot[1];
      const dz = z - pivot[2];
      const rotatedX = dx * cosYaw - dy * sinYaw;
      const rotatedY = dx * sinYaw + dy * cosYaw;
      const up = dz * cosPitch - rotatedY * sinPitch;
      const towards = rotatedY * cosPitch + dz * sinPitch;
      return [size.width / 2 + rotatedX * scale, size.height / 2 - up * scale, towards];
    };

    words.fill(0xff0c0c0b);
    depthBuffer.fill(-1e30);
    let plotted = 0;
    for (let index = 0; index < points.count; index += 1) {
      const x = points.positions[index * 3];
      const y = points.positions[index * 3 + 1];
      const z = points.positions[index * 3 + 2];
      const dx = x - pivot[0];
      const dy = y - pivot[1];
      const dz = z - pivot[2];
      const rotatedX = dx * cosYaw - dy * sinYaw;
      const rotatedY = dx * sinYaw + dy * cosYaw;
      const sx = size.width / 2 + rotatedX * scale;
      const sy = size.height / 2 - (dz * cosPitch - rotatedY * sinPitch) * scale;
      const towards = rotatedY * cosPitch + dz * sinPitch;
      const px = Math.round(sx * dpr);
      const py = Math.round(sy * dpr);
      if (px < 0 || py < 0 || px >= pixelWidth - 1 || py >= pixelHeight - 1) continue;
      const slot = py * pixelWidth + px;
      if (towards <= depthBuffer[slot]) continue;
      depthBuffer[slot] = towards;
      const tone = 30 + Math.round(Math.min(1, points.intensities[index] / 190) * 210);
      const rgb = COVERAGE_COLORS[masks[index] & visibleLayers];
      const r = rgb ? Math.round((rgb[0] * tone) / 240) : tone;
      const g = rgb ? Math.round((rgb[1] * tone) / 240) : tone;
      const b = rgb ? Math.round((rgb[2] * tone) / 240) : tone;
      const colour = 0xff000000 | (b << 16) | (g << 8) | r;
      words[slot] = colour;
      words[slot + 1] = colour;
      words[slot + pixelWidth] = colour;
      words[slot + pixelWidth + 1] = colour;
      plotted += 1;
    }
    context.putImageData(pixels, 0, 0);

    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (box) {
      const projected = corners.map(([x, y, z]) => project(x, y, z));
      context.strokeStyle = "rgba(255, 255, 255, 0.95)";
      context.lineWidth = 1.5;
      for (let a = 0; a < 8; a += 1) {
        for (let b = a + 1; b < 8; b += 1) {
          if (popcount(a ^ b) !== 1) continue;
          context.beginPath();
          context.moveTo(projected[a][0], projected[a][1]);
          context.lineTo(projected[b][0], projected[b][1]);
          context.stroke();
        }
      }
      const centre = project(
        (box.x0 + box.x1) / 2 / ratioX,
        (box.y0 + box.y1) / 2 / ratioY,
        (box.z0 + box.z1) / 2 / ratioZ,
      );
      const xs = projected.map((item) => item[0]);
      const ys = projected.map((item) => item[1]);
      const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
      if (span < 14) {
        context.beginPath();
        context.arc(centre[0], centre[1], 6, 0, Math.PI * 2);
        context.strokeStyle = "#ffffff";
        context.stroke();
        context.fillStyle = "#ffffff";
        context.fillRect(centre[0] - 1, centre[1] - 1, 2, 2);
      }
    }
    canvas.dataset.points = String(plotted);
    dirty = false;
    hasDrawn = true;
    if (!readyNotified) {
      readyNotified = true;
      onReady();
    }
    if (spinning && isVisible()) {
      frame = requestAnimationFrame(draw);
    }
  };

  const schedule = () => {
    if (disposed || frame || !state || !state.size.width || !state.size.height) return;
    if (!isVisible()) {
      dirty = true;
      return;
    }
    frame = requestAnimationFrame(draw);
  };

  const syncVisibility = () => {
    if (disposed) return;
    if (!isVisible()) {
      cancelFrame();
      previousTime = 0;
      return;
    }
    previousTime = 0;
    if (!state || !state.size.width || !state.size.height) return;
    if (dirty || !hasDrawn) {
      draw();
    } else if (state.spinning) {
      schedule();
    }
  };

  const handleVisibilityChange = () => {
    syncVisibility();
  };

  let intersectionObserver: IntersectionObserver | null = null;
  if (typeof IntersectionObserver !== "undefined") {
    intersectionObserver = new IntersectionObserver((entries) => {
      const entry = entries[entries.length - 1];
      if (!entry) return;
      const nextInViewport = entry.isIntersecting;
      if (nextInViewport === inViewport) return;
      inViewport = nextInViewport;
      syncVisibility();
    });
    intersectionObserver.observe(wrapper);
  }

  document.addEventListener("visibilitychange", handleVisibilityChange);

  const down = (event: PointerEvent) => {
    dragging = [event.clientX, event.clientY];
    dragNotified = false;
    canvas.setPointerCapture(event.pointerId);
    canvas.style.cursor = "grabbing";
  };
  const move = (event: PointerEvent) => {
    if (!dragging) return;
    const dx = event.clientX - dragging[0];
    const dy = event.clientY - dragging[1];
    if (dx === 0 && dy === 0) return;
    const view = viewRef.current;
    view.yaw += dx * 0.008;
    view.pitch = clamp(view.pitch + dy * 0.006, -1.2, 1.2);
    dragging = [event.clientX, event.clientY];
    dirty = true;
    if (!dragNotified) {
      dragNotified = true;
      onInteract?.();
    }
    schedule();
  };
  const up = () => {
    dragging = null;
    dragNotified = false;
    canvas.style.cursor = "grab";
  };
  const wheel = (event: WheelEvent) => {
    event.preventDefault();
    const view = viewRef.current;
    view.zoom = clamp(view.zoom * Math.exp(-event.deltaY * 0.0015), 0.5, 60);
    schedule();
  };

  canvas.addEventListener("pointerdown", down);
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("wheel", wheel, { passive: false });

  return {
    update(next: Scroll3DRenderState) {
      if (disposed) return;
      const prev = state;
      const cornersChanged = !prev || prev.box !== next.box || prev.preview !== next.preview;
      const visualChanged =
        !prev ||
        prev.preview !== next.preview ||
        prev.points !== next.points ||
        prev.masks !== next.masks ||
        prev.box !== next.box ||
        prev.size.width !== next.size.width ||
        prev.size.height !== next.size.height ||
        prev.visibleLayers !== next.visibleLayers;
      const spinningChanged = !prev || prev.spinning !== next.spinning;

      state = next;
      if (cornersChanged) {
        corners = buildBoxCorners(next.box, next.preview.ratio);
      }

      if (!next.size.width || !next.size.height) {
        cancelFrame();
        previousTime = 0;
        return;
      }

      if (spinningChanged) {
        previousTime = 0;
        if (!next.spinning) {
          cancelFrame();
        }
      }

      if (visualChanged) {
        dirty = true;
      }

      if (!isVisible()) {
        cancelFrame();
        previousTime = 0;
        return;
      }

      if (dirty || !hasDrawn) {
        draw();
      } else if (next.spinning) {
        schedule();
      }
    },
    rotate(dx: number, dy: number) {
      if (disposed) return;
      const view = viewRef.current;
      view.yaw += dx * 0.15;
      view.pitch = clamp(view.pitch + dy * 0.1, -1.2, 1.2);
      dirty = true;
      schedule();
    },
    zoom(direction: 1 | -1) {
      if (disposed) return;
      const view = viewRef.current;
      view.zoom = clamp(direction > 0 ? view.zoom * 1.2 : view.zoom / 1.2, 0.5, 60);
      dirty = true;
      schedule();
    },
    reset() {
      if (disposed) return;
      viewRef.current.yaw = 0.7;
      viewRef.current.pitch = 0.35;
      viewRef.current.zoom = 1;
      dirty = true;
      schedule();
    },
    dispose() {
      disposed = true;
      cancelFrame();
      intersectionObserver?.disconnect();
      document.removeEventListener("visibilitychange", handleVisibilityChange);
      canvas.removeEventListener("pointerdown", down);
      canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerup", up);
      canvas.removeEventListener("pointercancel", up);
      canvas.removeEventListener("wheel", wheel);
      canvas.style.cursor = "";
    },
  };
}
