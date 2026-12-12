import { useEffect, useMemo, useRef, useState } from "react";
import { publicScanUrl, type PublicScan } from "../publicScans";
import type { InputCoverage, RoiBounds } from "../api/types";
import {
  buildPoints,
  classifyCoverage,
  loadScanPreview,
  loadSlice,
  loadZStack,
  type ScanPreview,
  type Slice,
  type ZStack,
} from "../scanPreview";
import { Button, Input } from "../ui";
import { ToggleGroup, ToggleGroupItem } from "../components/ui/toggle-group";

type RoiKey = "z0" | "z1" | "y0" | "y1" | "x0" | "x1";

interface Box {
  z0: number;
  z1: number;
  y0: number;
  y1: number;
  x0: number;
  x1: number;
}

interface PlaneRect {
  a0: number;
  a1: number;
  b0: number;
  b1: number;
}

const ROI_FIELDS: Array<[RoiKey, string]> = [
  ["z0", "Z start"],
  ["z1", "Z end"],
  ["y0", "Y start"],
  ["y1", "Y end"],
  ["x0", "X start"],
  ["x1", "X end"],
];

const ROI_KEYS: RoiKey[] = ["z0", "z1", "y0", "y1", "x0", "x1"];
const MIN_VOXELS = 2;
const DEFAULT_SIDE = 48;

function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value));
}

export function emptyRoi(): Record<RoiKey, string> {
  return { z0: "", z1: "", y0: "", y1: "", x0: "", x1: "" };
}

export function boundedRoi(roi: Record<string, string>, limits: RoiBounds): Record<RoiKey, string> {
  const next = emptyRoi();
  for (const [axis, i] of [
    ["z", 0],
    ["y", 2],
    ["x", 4],
  ] as const) {
    const span = Math.min(MIN_VOXELS, limits[i + 1] - limits[i]);
    const from = roi[`${axis}0`]?.trim();
    const to = roi[`${axis}1`]?.trim();
    const low = clamp(
      from && Number.isFinite(Number(from)) ? Math.round(Number(from)) : limits[i],
      limits[i],
      limits[i + 1] - span,
    );
    const high = clamp(
      to && Number.isFinite(Number(to)) ? Math.round(Number(to)) : limits[i + 1],
      low + span,
      limits[i + 1],
    );
    next[`${axis}0`] = String(low);
    next[`${axis}1`] = String(high);
  }
  return next;
}

function axisRange(size: number, length: number): [number, number] {
  const span = Math.min(length, size);
  const start = Math.max(0, Math.floor((size - span) / 2));
  return [start, start + span];
}

function centredRoi(shape: [number, number, number], length = DEFAULT_SIDE): Record<RoiKey, string> {
  const [z0, z1] = axisRange(shape[0], length);
  const [y0, y1] = axisRange(shape[1], length);
  const [x0, x1] = axisRange(shape[2], length);
  return { z0: String(z0), z1: String(z1), y0: String(y0), y1: String(y1), x0: String(x0), x1: String(x1) };
}

function bandRoi(shape: [number, number, number]): Record<RoiKey, string> {
  return { ...centredRoi(shape), y0: "0", y1: String(shape[1]), x0: "0", x1: String(shape[2]) };
}

function wholeRoi(shape: [number, number, number]): Record<RoiKey, string> {
  return { z0: "0", z1: String(shape[0]), y0: "0", y1: String(shape[1]), x0: "0", x1: String(shape[2]) };
}

function thirdRoi(shape: [number, number, number], part: 0 | 1 | 2): Record<RoiKey, string> {
  const z0 = Math.floor((shape[0] * part) / 3);
  const z1 = Math.max(z0 + 1, Math.floor((shape[0] * (part + 1)) / 3));
  return { ...wholeRoi(shape), z0: String(z0), z1: String(z1) };
}

function numberBox(roi: Record<string, string>): Box | null {
  const values = ROI_KEYS.map((key) => (roi[key] ?? "").trim());
  if (values.some((value) => value === "" || !Number.isInteger(Number(value)))) return null;
  const [z0, z1, y0, y1, x0, x1] = values.map(Number);
  return { z0, z1, y0, y1, x0, x1 };
}

function inside(box: Box, shape: [number, number, number]): boolean {
  return (
    box.z0 >= 0 &&
    box.y0 >= 0 &&
    box.x0 >= 0 &&
    box.z1 <= shape[0] &&
    box.y1 <= shape[1] &&
    box.x1 <= shape[2] &&
    box.z0 < box.z1 &&
    box.y0 < box.y1 &&
    box.x0 < box.x1
  );
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function PreviewLoader({
  label = "Preparing 3D view",
  progress,
}: {
  label?: string;
  progress?: { done: number; total: number } | null;
}) {
  return (
    <div
      role="status"
      className="flex h-[clamp(420px,65vh,760px)] flex-col items-center justify-center gap-4 rounded border border-white/[0.06] bg-black/40"
    >
      <span
        aria-hidden="true"
        className="h-10 w-10 animate-spin rounded-full border-2 border-amber-300/15 border-t-amber-300 motion-reduce:animate-none"
      />
      <div className="space-y-1 text-center">
        <p className="text-sm text-stone-200">{label}…</p>
        <p className="text-xs text-stone-400">
          {progress
            ? `${progress.done} of ${progress.total} preview slices loaded`
            : "Reading the coarse scroll preview"}
        </p>
      </div>
      {progress ? (
        <progress
          aria-label="Preview slices loaded"
          value={progress.done}
          max={progress.total}
          className="h-1 w-48 accent-amber-300"
        />
      ) : null}
    </div>
  );
}

/** Draw on X/Y, X/Z or Y/Z. Image coordinates are preview voxels. */
function PlaneView({
  image,
  rect,
  label,
  heightClass,
  onRect,
}: {
  image: Slice | null;
  rect: PlaneRect | null;
  label: string;
  heightClass: string;
  onRect: (rect: PlaneRect) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const cachedRef = useRef<{ source: Slice; canvas: HTMLCanvasElement } | null>(null);
  const fitRef = useRef({ scale: 1, ox: 0, oy: 0 });
  const startRef = useRef<{ a: number; b: number } | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [drag, setDrag] = useState<PlaneRect | null>(null);

  useEffect(() => {
    const wrapper = wrapRef.current;
    if (!wrapper) return;
    const observer = new ResizeObserver(() => {
      const bounds = wrapper.getBoundingClientRect();
      setSize({ width: Math.round(bounds.width), height: Math.round(bounds.height) });
    });
    observer.observe(wrapper);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context || !size.width || !size.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(size.width * dpr);
    const pixelHeight = Math.round(size.height * dpr);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, size.width, size.height);
    if (!image) {
      fitRef.current = { scale: 1, ox: 0, oy: 0 };
      return;
    }

    let cached = cachedRef.current;
    if (!cached || cached.source !== image) {
      const offscreen = document.createElement("canvas");
      offscreen.width = image.width;
      offscreen.height = image.height;
      const offContext = offscreen.getContext("2d");
      if (!offContext) return;
      const pixels = offContext.createImageData(image.width, image.height);
      for (let index = 0; index < image.data.length; index += 1) {
        const tone = Math.min(255, Math.round(image.data[index] * 2.4));
        pixels.data[index * 4] = tone;
        pixels.data[index * 4 + 1] = tone;
        pixels.data[index * 4 + 2] = tone;
        pixels.data[index * 4 + 3] = 255;
      }
      offContext.putImageData(pixels, 0, 0);
      cached = { source: image, canvas: offscreen };
      cachedRef.current = cached;
    }

    const scale = Math.min(size.width / image.width, size.height / image.height);
    const ox = (size.width - image.width * scale) / 2;
    const oy = (size.height - image.height * scale) / 2;
    fitRef.current = { scale, ox, oy };
    context.imageSmoothingEnabled = false;
    context.drawImage(cached.canvas, ox, oy, image.width * scale, image.height * scale);

    const xOf = (value: number) => ox + value * scale;
    const yOf = (value: number) => oy + value * scale;
    const drawRect = (bounds: PlaneRect, dashed: boolean) => {
      const x = xOf(Math.min(bounds.a0, bounds.a1));
      const y = yOf(Math.min(bounds.b0, bounds.b1));
      const width = Math.abs(bounds.a1 - bounds.a0) * scale;
      const height = Math.abs(bounds.b1 - bounds.b0) * scale;
      context.save();
      context.fillStyle = "rgba(251, 191, 36, 0.10)";
      context.strokeStyle = "rgba(251, 191, 36, 0.95)";
      context.lineWidth = 1.5;
      if (dashed) context.setLineDash([4, 3]);
      context.fillRect(x, y, width, height);
      context.strokeRect(x, y, width, height);
      context.setLineDash([]);
      context.fillStyle = "#facc15";
      for (const [cx, cy] of [
        [x, y],
        [x + width, y],
        [x, y + height],
        [x + width, y + height],
      ]) {
        context.fillRect(cx - 2, cy - 2, 4, 4);
      }
      context.restore();
    };
    if (rect) drawRect(rect, false);
    if (drag) drawRect(drag, true);

    context.font = "10px ui-monospace, SFMono-Regular, monospace";
    context.fillStyle = "rgba(245, 245, 244, 0.75)";
    context.fillText(label, 6, 14);
  }, [image, rect, drag, size, label]);

  const pointOf = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!image) return null;
    const bounds = event.currentTarget.getBoundingClientRect();
    const { scale, ox, oy } = fitRef.current;
    return {
      a: clamp((event.clientX - bounds.left - ox) / scale, 0, image.width - 0.001),
      b: clamp((event.clientY - bounds.top - oy) / scale, 0, image.height - 0.001),
    };
  };

  return (
    <div
      ref={wrapRef}
      className={`relative overflow-hidden rounded border border-white/[0.06] bg-black/40 ${heightClass}`}
    >
      <canvas
        ref={canvasRef}
        aria-label={`ROI ${label.split("·")[0].trim()} slice`}
        data-ready={image ? "true" : "false"}
        className="h-full w-full cursor-crosshair touch-none"
        onPointerDown={(event) => {
          const point = pointOf(event);
          if (!point) return;
          startRef.current = point;
          setDrag({ a0: point.a, b0: point.b, a1: point.a, b1: point.b });
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={(event) => {
          const start = startRef.current;
          const point = start ? pointOf(event) : null;
          if (!start || !point) return;
          setDrag({ a0: start.a, b0: start.b, a1: point.a, b1: point.b });
        }}
        onPointerUp={(event) => {
          const start = startRef.current;
          const point = start ? pointOf(event) : null;
          startRef.current = null;
          setDrag(null);
          if (!start || !point) return;
          const rect = {
            a0: Math.min(start.a, point.a),
            a1: Math.max(start.a, point.a),
            b0: Math.min(start.b, point.b),
            b1: Math.max(start.b, point.b),
          };
          if (rect.a1 - rect.a0 < 0.75 && rect.b1 - rect.b0 < 0.75) return;
          onRect(rect);
        }}
        onPointerCancel={() => {
          startRef.current = null;
          setDrag(null);
        }}
      />
      {!image ? (
        <p className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-stone-500">
          Loading slice…
        </p>
      ) : null}
    </div>
  );
}

function Scroll3D({
  preview,
  stack,
  box,
  coverage,
}: {
  preview: ScanPreview;
  stack: ZStack;
  box: Box | null;
  coverage?: InputCoverage;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef({ yaw: 0.7, pitch: 0.35, zoom: 1 });
  const [spinning, setSpinning] = useState(() => !window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [ready, setReady] = useState(false);
  const points = useMemo(() => buildPoints(stack), [stack]);
  const [visibleLayers, setVisibleLayers] = useState(3);
  const masks = useMemo(
    () => classifyCoverage(points, preview.ratio, coverage?.inputs ?? []),
    [points, preview, coverage],
  );

  useEffect(() => {
    viewRef.current = { yaw: 0.7, pitch: 0.35, zoom: 1 };
  }, [stack]);

  useEffect(() => {
    const wrapper = wrapRef.current;
    if (!wrapper) return;
    const observer = new ResizeObserver(() => {
      const bounds = wrapper.getBoundingClientRect();
      setSize({ width: Math.round(bounds.width), height: Math.round(bounds.height) });
    });
    observer.observe(wrapper);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context || !size.width || !size.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(size.width * dpr);
    const pixelHeight = Math.round(size.height * dpr);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }

    const [depth, height, width] = preview.level.shape;
    const [ratioZ, ratioY, ratioX] = preview.ratio;
    const pivot = [width / 2, height / 2, depth / 2];
    const diameter = Math.max(Math.hypot(width, height), 1);
    const pixels = context.createImageData(pixelWidth, pixelHeight);
    const depthBuffer = new Float32Array(pixelWidth * pixelHeight);
    const corners: number[][] = [];
    if (box) {
      for (const x of [box.x0 / ratioX, box.x1 / ratioX]) {
        for (const y of [box.y0 / ratioY, box.y1 / ratioY]) {
          for (const z of [box.z0 / ratioZ, box.z1 / ratioZ]) {
            corners.push([x, y, z]);
          }
        }
      }
    }

    let frame = 0;
    let previousTime = 0;
    let dragging: [number, number] | null = null;
    const draw = (time = 0) => {
      frame = 0;
      if (spinning && !dragging && previousTime && !document.hidden) {
        viewRef.current.yaw =
          (viewRef.current.yaw + (Math.min(time - previousTime, 100) * Math.PI * 2) / 30000) % (Math.PI * 2);
      }
      previousTime = time;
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
      const words = new Uint32Array(pixels.data.buffer);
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
      setReady(true);
      if (spinning) frame = requestAnimationFrame(draw);
    };

    const schedule = () => {
      if (frame) return;
      frame = requestAnimationFrame(draw);
    };

    const down = (event: PointerEvent) => {
      dragging = [event.clientX, event.clientY];
      canvas.setPointerCapture(event.pointerId);
      canvas.style.cursor = "grabbing";
    };
    const move = (event: PointerEvent) => {
      if (!dragging) return;
      const view = viewRef.current;
      view.yaw += (event.clientX - dragging[0]) * 0.008;
      view.pitch = clamp(view.pitch + (event.clientY - dragging[1]) * 0.006, -1.2, 1.2);
      dragging = [event.clientX, event.clientY];
      schedule();
    };
    const up = () => {
      dragging = null;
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
    draw();
    return () => {
      if (frame) cancelAnimationFrame(frame);
      canvas.removeEventListener("pointerdown", down);
      canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerup", up);
      canvas.removeEventListener("pointercancel", up);
      canvas.removeEventListener("wheel", wheel);
      canvas.style.cursor = "";
    };
  }, [preview, box, points, size, spinning, masks, visibleLayers]);

  return (
    <div className="space-y-3">
      <div
        ref={wrapRef}
        className="relative h-[clamp(420px,65vh,760px)] overflow-hidden rounded border border-white/[0.06] bg-black/40"
        aria-busy={!ready}
      >
        <canvas
          ref={canvasRef}
          aria-label="Scroll 3D preview"
          data-ready={ready ? "true" : "false"}
          className="h-full w-full cursor-grab touch-none"
        />
        <Button className="absolute right-3 top-3" size="sm" onClick={() => setSpinning((value) => !value)}>
          {spinning ? "Pause rotation" : "Resume rotation"}
        </Button>
        {!ready ? (
          <div className="absolute inset-0">
            <PreviewLoader />
          </div>
        ) : null}
        {ready && !points.count ? (
          <p className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-stone-500">
            Scroll silhouette needs a few bright voxels…
          </p>
        ) : null}
      </div>
      <fieldset className="space-y-2 text-xs text-stone-300">
        <legend className="mb-2 font-medium">Selected asset coverage</legend>
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
          {(
            [
              ["fibres", "Fibres", 1],
              ["lasagna_input", "Lasagna", 2],
            ] as const
          ).map(([parameter, label, bit]) => {
            const input = coverage?.inputs.find((item) => item.parameter === parameter);
            return (
              <label key={parameter} className="flex items-center gap-2" title={input?.name}>
                <input
                  type="checkbox"
                  aria-label={`${label} coverage`}
                  checked={!!(visibleLayers & bit)}
                  disabled={!input?.regions}
                  onChange={(event) => setVisibleLayers((value) => (event.target.checked ? value | bit : value & ~bit))}
                />
                <span
                  aria-hidden="true"
                  className="inline-block size-3 rounded-sm"
                  style={{ backgroundColor: `rgb(${COVERAGE_COLORS[bit]!.join(",")})` }}
                />
                <span>
                  {!input?.regions
                    ? `${label} coverage unavailable`
                    : !input.regions.length
                      ? `${label}: no declared coverage`
                      : label}
                </span>
              </label>
            );
          })}
          <span className="flex items-center gap-2">
            <span aria-hidden="true" className="size-3 rounded-sm bg-[#c599ff]" />
            Both assets overlap
          </span>
          <span className="flex items-center gap-2">
            <span aria-hidden="true" className="size-3 rounded-sm bg-stone-400" />
            No visible coverage
          </span>
        </div>
        <p className="text-stone-400">
          Declared acquisition coverage, not individual fibres or data quality. Gray includes uncovered, hidden or
          unavailable regions.
        </p>
      </fieldset>
    </div>
  );
}

const COVERAGE_COLORS = [null, [66, 211, 237], [255, 189, 88], [197, 153, 255]] as const;

function popcount(value: number): number {
  let count = 0;
  for (let bits = value; bits; bits >>= 1) count += bits & 1;
  return count;
}

export function RoiPicker({
  scan,
  roi,
  onChange,
  limits,
  coverage,
  previewOnly = false,
}: {
  scan: PublicScan | null;
  roi: Record<string, string>;
  onChange: (next: Record<string, string>) => void;
  limits?: RoiBounds;
  coverage?: InputCoverage;
  previewOnly?: boolean;
}) {
  const [preview, setPreview] = useState<ScanPreview | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [stack, setStack] = useState<ZStack | null>(null);
  const [stackError, setStackError] = useState<string | null>(null);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [slice, setSlice] = useState<Slice | null>(null);
  const [sliceError, setSliceError] = useState<string | null>(null);
  const [viewZ, setViewZ] = useState(0);
  const [selectedView, setView] = useState<"3d" | "xy" | "xz" | "yz">("3d");
  const view = previewOnly ? "3d" : selectedView;
  const [attempt, setAttempt] = useState(0);

  const shape = preview?.nativeShape ?? null;
  const commit = (next: Record<string, string>) => onChange(limits ? boundedRoi(next, limits) : next);
  const presetShape: [number, number, number] | null = limits
    ? [limits[1] - limits[0], limits[3] - limits[2], limits[5] - limits[4]]
    : shape;
  const preset = (next: Record<RoiKey, string>) =>
    commit(
      Object.fromEntries(
        ROI_KEYS.map((key, index) => [key, String(Number(next[key]) + (limits?.[Math.floor(index / 2) * 2] ?? 0))]),
      ),
    );
  const box = useMemo(() => {
    if (previewOnly) return null;
    const raw = numberBox(roi);
    return preview && raw && inside(raw, preview.nativeShape) ? raw : null;
  }, [roi, preview, previewOnly]);

  useEffect(() => {
    let cancelled = false;
    setPreview(null);
    setPreviewError(null);
    setStack(null);
    setStackError(null);
    setProgress(null);
    setSlice(null);
    setSliceError(null);
    setView("3d");
    if (!scan) return;
    loadScanPreview(publicScanUrl(scan))
      .then((value) => {
        if (!cancelled) setPreview(value);
      })
      .catch((error) => {
        if (!cancelled) setPreviewError(errorText(error));
      });
    return () => {
      cancelled = true;
    };
  }, [scan, attempt]);

  useEffect(() => {
    if (!preview) return;
    let cancelled = false;
    loadZStack(preview, (done, total) => {
      if (!cancelled) setProgress({ done, total });
    })
      .then((value) => {
        if (!cancelled) {
          setStack(value);
          setProgress(null);
        }
      })
      .catch((error) => {
        if (!cancelled) {
          setStackError(errorText(error));
          setProgress(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [preview, attempt]);

  // A fresh scan starts with the README 48³ box at the scroll centre.
  useEffect(() => {
    if (!scan || !preview || limits || previewOnly) return;
    if (ROI_KEYS.some((key) => (roi[key] ?? "").trim() !== "")) return;
    onChange(centredRoi(preview.nativeShape));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scan, preview, previewOnly]);

  const boxCentreZ = box ? Math.round((box.z0 + box.z1) / 2) : null;
  useEffect(() => {
    if (boxCentreZ !== null) setViewZ(boxCentreZ);
  }, [preview, boxCentreZ]);

  const previewZ = preview ? clamp(Math.floor(viewZ / preview.ratio[0]), 0, preview.level.shape[0] - 1) : 0;
  useEffect(() => {
    if (!preview || previewOnly) return;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      loadSlice(preview, previewZ)
        .then((value) => {
          if (cancelled) return;
          setSlice(value);
          setSliceError(null);
        })
        .catch((error) => {
          if (!cancelled) setSliceError(errorText(error));
        });
    }, 120);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [preview, previewZ, previewOnly]);

  const planeY = preview
    ? clamp(
        Math.round(box ? (box.y0 + box.y1) / 2 / preview.ratio[1] : preview.level.shape[1] / 2),
        0,
        preview.level.shape[1] - 1,
      )
    : 0;
  const planeX = preview
    ? clamp(
        Math.round(box ? (box.x0 + box.x1) / 2 / preview.ratio[2] : preview.level.shape[2] / 2),
        0,
        preview.level.shape[2] - 1,
      )
    : 0;

  const xzImage = useMemo(() => {
    if (!stack?.slices.length) return null;
    const width = stack.slices[0].width;
    const rows = stack.zs.length;
    const data = new Uint8Array(width * rows);
    const y = clamp(planeY, 0, stack.slices[0].height - 1);
    stack.slices.forEach((item, index) => {
      data.set(item.data.subarray(y * width, (y + 1) * width), index * width);
    });
    return { width, height: rows, data };
  }, [stack, planeY]);

  const yzImage = useMemo(() => {
    if (!stack?.slices.length) return null;
    const width = stack.slices[0].height;
    const rows = stack.zs.length;
    const data = new Uint8Array(width * rows);
    const x = clamp(planeX, 0, stack.slices[0].width - 1);
    stack.slices.forEach((item, index) => {
      const target = index * width;
      for (let y = 0; y < width; y += 1) {
        data[target + y] = item.data[y * item.width + x];
      }
    });
    return { width, height: rows, data };
  }, [stack, planeX]);

  const zRow = (nativeZ: number) => {
    if (!stack || stack.zs.length < 2) return 0;
    const start = stack.zs[0];
    const stride = stack.zs[1] - stack.zs[0];
    return (nativeZ / (preview?.ratio[0] ?? 1) - start) / stride;
  };

  const axisFrom = (from: number, to: number, ratio: number, size: number): [number, number] => {
    const low = clamp(Math.round(Math.min(from, to) * ratio), 0, size - MIN_VOXELS);
    const high = clamp(Math.round(Math.max(from, to) * ratio), low + MIN_VOXELS, size);
    return [low, high];
  };
  const zFrom = (rect: PlaneRect): [number, number] | null => {
    if (!shape || !stack) return null;
    const ratio = preview?.ratio[0] ?? 1;
    const low = clamp(Math.floor(Math.min(rect.b0, rect.b1)), 0, stack.zs.length - 1);
    const high = clamp(Math.floor(Math.max(rect.b0, rect.b1)), low, stack.zs.length - 1);
    const z0 = clamp(Math.round(stack.zs[low] * ratio), 0, shape[0] - MIN_VOXELS);
    const rawEnd = high + 1 < stack.zs.length ? Math.round(stack.zs[high + 1] * ratio) : shape[0];
    const z1 = clamp(Math.max(rawEnd, z0 + Math.max(MIN_VOXELS, Math.round(ratio))), z0 + MIN_VOXELS, shape[0]);
    return [z0, z1];
  };
  const commitXY = (rect: PlaneRect) => {
    if (!shape) return;
    const [x0, x1] = axisFrom(rect.a0, rect.a1, preview?.ratio[2] ?? 1, shape[2]);
    const [y0, y1] = axisFrom(rect.b0, rect.b1, preview?.ratio[1] ?? 1, shape[1]);
    commit({ ...roi, x0: String(x0), x1: String(x1), y0: String(y0), y1: String(y1) });
  };
  const commitXZ = (rect: PlaneRect) => {
    const z = zFrom(rect);
    if (!shape || !z) return;
    const [x0, x1] = axisFrom(rect.a0, rect.a1, preview?.ratio[2] ?? 1, shape[2]);
    commit({ ...roi, x0: String(x0), x1: String(x1), z0: String(z[0]), z1: String(z[1]) });
  };
  const commitYZ = (rect: PlaneRect) => {
    const z = zFrom(rect);
    if (!shape || !z) return;
    const [y0, y1] = axisFrom(rect.a0, rect.a1, preview?.ratio[1] ?? 1, shape[1]);
    commit({ ...roi, y0: String(y0), y1: String(y1), z0: String(z[0]), z1: String(z[1]) });
  };

  const rectPreview = (values: Box | null): PlaneRect | null => {
    if (!values || !preview) return null;
    return {
      a0: values.x0 / preview.ratio[2],
      a1: values.x1 / preview.ratio[2],
      b0: values.y0 / preview.ratio[1],
      b1: values.y1 / preview.ratio[1],
    };
  };
  const rectXZ =
    box && stack
      ? {
          a0: box.x0 / (preview?.ratio[2] ?? 1),
          a1: box.x1 / (preview?.ratio[2] ?? 1),
          b0: zRow(box.z0),
          b1: zRow(box.z1),
        }
      : null;
  const rectYZ =
    box && stack
      ? {
          a0: box.y0 / (preview?.ratio[1] ?? 1),
          a1: box.y1 / (preview?.ratio[1] ?? 1),
          b0: zRow(box.z0),
          b1: zRow(box.z1),
        }
      : null;

  const sizes = box ? [box.z1 - box.z0, box.y1 - box.y0, box.x1 - box.x0] : null;
  const rawBox = numberBox(roi);

  const numeric = (
    <div>
      <div className="grid grid-cols-[48px_minmax(0,1fr)_minmax(0,1fr)] items-center gap-x-3 gap-y-2">
        <span className="text-xs text-muted-foreground">Axis</span>
        <span className="text-xs text-muted-foreground">Start</span>
        <span className="text-xs text-muted-foreground">End</span>
        {ROI_FIELDS.map(([key, label], index) => (
          <label key={key} className={index % 2 === 0 ? "col-span-2 grid grid-cols-subgrid items-center" : "block"}>
            {index % 2 === 0 ? <span className="text-sm">{label[0]}</span> : null}
            <Input
              aria-label={label}
              className="h-8"
              type="number"
              step={1}
              min={limits?.[Math.floor(index / 2) * 2]}
              max={limits?.[Math.floor(index / 2) * 2 + 1]}
              value={roi[key] ?? ""}
              onChange={(event) => onChange({ ...roi, [key]: event.target.value })}
              onBlur={() => {
                if (limits) commit(roi);
              }}
            />
          </label>
        ))}
      </div>
      <p className="mt-1 text-[11px] text-stone-500">Voxels at the selected level; end bounds are exclusive.</p>
    </div>
  );

  return (
    <div
      className={`grid gap-6 border-t border-border pt-4 ${previewOnly ? "" : "xl:grid-cols-[minmax(0,1.85fr)_minmax(0,1fr)]"}`}
    >
      <section aria-label="Volume preview" className="min-w-0 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-semibold">Volume preview</h3>
          {scan && preview ? (
            <span className="text-xs text-muted-foreground">
              Preview level {preview.level.path} · {preview.level.shape.join(" × ")} · native {scan.voxel_um} µm/vox
            </span>
          ) : null}
        </div>

        {!previewOnly ? (
          <ToggleGroup
            disabled={!scan}
            type="single"
            value={view}
            onValueChange={(mode) => {
              if (mode === "3d" || mode === "xy" || mode === "xz" || mode === "yz") setView(mode);
            }}
            aria-label="Preview view"
            className="rounded-md border border-border p-0.5"
          >
            {(["3d", "xy", "xz", "yz"] as const).map((mode) => (
              <ToggleGroupItem
                key={mode}
                value={mode}
                className="h-6 px-4 text-xs data-[state=on]:bg-primary data-[state=on]:text-primary-foreground"
              >
                {mode.toUpperCase()}
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
        ) : null}

        {!scan ? (
          <div
            role="status"
            aria-label="Empty 3D preview"
            className="flex h-[clamp(420px,65vh,760px)] flex-col items-center justify-center gap-2 rounded border border-white/[0.06] bg-black/40 px-4 text-center"
          >
            <p className="text-sm text-stone-200">No CT preview selected</p>
            <p className="text-xs text-muted-foreground">Select a public CT to display its 3D preview.</p>
          </div>
        ) : null}

        {scan && previewError ? (
          <div className="flex flex-wrap items-center gap-2 text-xs text-rose-300">
            <span>Could not read this scan’s preview: {previewError}</span>
            <Button size="sm" variant="ghost" onClick={() => setAttempt((value) => value + 1)}>
              Retry
            </Button>
          </div>
        ) : null}

        {scan && !preview && !previewError ? (
          <PreviewLoader label={view === "3d" ? "Preparing 3D view" : "Preparing slice view"} />
        ) : null}

        {scan && preview && shape ? (
          <>
            {view === "xy" ? (
              <div className="space-y-1">
                <PlaneView
                  image={slice}
                  rect={rectPreview(box)}
                  label={`XY · X → · Y ↓ · Z ${viewZ}`}
                  heightClass="h-80 sm:h-[340px]"
                  onRect={commitXY}
                />
                <input
                  type="range"
                  min={0}
                  max={shape[0] - 1}
                  step={Math.max(1, Math.round(preview.ratio[0]))}
                  value={viewZ}
                  aria-label="View slice Z"
                  className="w-full accent-amber-300"
                  onChange={(event) => setViewZ(Number(event.target.value))}
                />
                <p className="text-[11px] text-stone-600">
                  Browse Z, then drag a box on the slice. Z steps are {Math.max(1, Math.round(preview.ratio[0]))} native
                  voxels at this level.
                </p>
                {sliceError ? <p className="text-xs text-rose-300">Slice failed: {sliceError}</p> : null}
              </div>
            ) : stackError ? (
              <div className="flex h-[clamp(420px,65vh,760px)] flex-col items-center justify-center gap-3 rounded border border-white/[0.06] bg-black/40 px-4 text-center text-xs text-rose-300">
                <p>Scroll preview unavailable: {stackError}</p>
                <Button size="sm" onClick={() => setAttempt((value) => value + 1)}>
                  Retry
                </Button>
              </div>
            ) : !stack ? (
              <PreviewLoader label={view === "3d" ? "Preparing 3D view" : "Preparing slice view"} progress={progress} />
            ) : view === "3d" ? (
              <div className="space-y-1">
                <Scroll3D preview={preview} stack={stack} box={box} coverage={coverage} />
                <p className="flex flex-wrap justify-between gap-2 text-xs text-muted-foreground">
                  <span>Drag to rotate · Scroll to zoom</span>
                  {!previewOnly ? (
                    <span className="flex items-center gap-2">
                      <span className="size-3 rounded-[2px] border border-white" />
                      Selected region
                    </span>
                  ) : null}
                </p>
              </div>
            ) : (
              <>
                <PlaneView
                  key={view}
                  image={view === "xz" ? xzImage : yzImage}
                  rect={view === "xz" ? rectXZ : rectYZ}
                  label={
                    view === "xz"
                      ? `XZ · X → · Z ↓ · Y ${Math.round(planeY * preview.ratio[1])}`
                      : `YZ · Y → · Z ↓ · X ${Math.round(planeX * preview.ratio[2])}`
                  }
                  heightClass="h-80 sm:h-[340px]"
                  onRect={view === "xz" ? commitXZ : commitYZ}
                />
                <p className="text-[11px] text-stone-600">
                  Side views use the coarse stack; Z snaps to{" "}
                  {Math.max(1, Math.round((stack.zs[1] - stack.zs[0]) * preview.ratio[0]))} native voxels. Numeric
                  fields stay exact.
                </p>
              </>
            )}

            {!previewOnly && rawBox && !box ? (
              <p className="text-xs text-amber-200/80">
                ROI must fit inside 0…{shape[0]} × 0…{shape[1]} × 0…{shape[2]} and start below its end.
              </p>
            ) : null}
          </>
        ) : null}
      </section>
      {!previewOnly ? (
        <section aria-label="Region of interest" className="min-w-0 space-y-3 xl:border-l xl:border-border xl:pl-6">
          <div>
            <h3 className="text-base font-semibold">Region of interest</h3>
            <p className="mt-1 text-xs text-muted-foreground">Define bounds in voxel coordinates.</p>
          </div>
          {scan && preview && shape ? (
            <div>
              <p className="mb-2 text-xs">Presets</p>
              <div className="grid grid-cols-2 gap-1.5 [&_button]:h-7 [&_button]:text-xs">
                <Button size="sm" onClick={() => preset(centredRoi(presetShape!))}>
                  48³ centre
                </Button>
                <Button size="sm" onClick={() => preset(bandRoi(presetShape!))}>
                  Full XY · 48 Z
                </Button>
                <Button size="sm" onClick={() => preset(wholeRoi(presetShape!))}>
                  Whole level
                </Button>
                <Button
                  size="sm"
                  title="Upper third along Z; full X and Y within coverage"
                  onClick={() => preset(thirdRoi(presetShape!, 2))}
                >
                  Top 33%
                </Button>
                <Button
                  size="sm"
                  title="Lower third along Z; full X and Y within coverage"
                  onClick={() => preset(thirdRoi(presetShape!, 0))}
                >
                  Bottom 33%
                </Button>
                <Button
                  size="sm"
                  title="Middle third along Z; full X and Y within coverage"
                  onClick={() => preset(thirdRoi(presetShape!, 1))}
                >
                  Central 33%
                </Button>
              </div>
            </div>
          ) : null}
          {numeric}
          {scan && sizes ? (
            <div className="space-y-1 border-t border-border pt-3 text-sm text-stone-300">
              <h4 className="text-xs font-semibold text-foreground">Selected region</h4>
              <p>{sizes.join(" × ")} vox</p>
              <p>{sizes.map((size) => ((size * scan.voxel_um) / 1000).toFixed(2)).join(" × ")} mm</p>
            </div>
          ) : null}
        </section>
      ) : null}
    </div>
  );
}
