import { useEffect, useId, useMemo, useRef, useState } from "react";
import { ViewportControls } from "../components/ViewportControls";
import { useViewportKeyboard } from "../components/useViewportKeyboard";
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
import { Button, InlineNotice, Input, SplitLayout } from "../ui";
import { ToggleGroup, ToggleGroupItem } from "../components/ui/toggle-group";
import {
  bandRoi,
  boundedRoi,
  centredRoi,
  clamp,
  emptyRoi,
  errorText,
  inside,
  MIN_VOXELS,
  numberBox,
  ROI_FIELDS,
  ROI_KEYS,
  thirdRoi,
  wholeRoi,
  type Box,
  type RoiKey,
} from "./roiHelpers";
import { COVERAGE_COLORS, createScroll3DController, type Scroll3DController } from "./scroll3dController";

export { boundedRoi, emptyRoi };

const VIEWPORT_HEIGHT_CLASS = "h-[clamp(420px,65vh,760px)]";

interface PlaneRect {
  a0: number;
  a1: number;
  b0: number;
  b1: number;
}

function SliceScrubber({
  axis,
  value,
  max,
  step,
  onChange,
  onCenter,
}: {
  axis: "Z" | "Y" | "X";
  value: number;
  max: number;
  step: number;
  onChange: (next: number) => void;
  onCenter: () => void;
}) {
  const safeMax = Math.max(0, max);
  const clamped = clamp(value, 0, safeMax);
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="font-mono text-xs tabular-nums whitespace-nowrap text-foreground">
        Slice {axis}: {clamped} / {safeMax}
      </span>
      <input
        type="range"
        min={0}
        max={safeMax}
        step={step}
        value={clamped}
        aria-label={`View slice ${axis}`}
        className="min-w-[80px] flex-1 accent-amber-300"
        onChange={(event) => onChange(Number(event.target.value))}
      />
      <span className="font-mono text-[11px] tabular-nums whitespace-nowrap text-muted-foreground">
        step {step} vox
      </span>
      <Button size="sm" onClick={onCenter}>
        Center on ROI
      </Button>
    </div>
  );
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
      className={`flex ${VIEWPORT_HEIGHT_CLASS} flex-col items-center justify-center gap-4 rounded border border-white/[0.06] bg-black/40`}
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
        <p className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-muted-foreground">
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
  showSelectedRegionLegend = false,
}: {
  preview: ScanPreview;
  stack: ZStack;
  box: Box | null;
  coverage?: InputCoverage;
  showSelectedRegionLegend?: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const helpId = useId();
  const viewRef = useRef({ yaw: 0.7, pitch: 0.35, zoom: 1 });
  const controllerRef = useRef<Scroll3DController | null>(null);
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
      const width = Math.round(bounds.width);
      const height = Math.round(bounds.height);
      setSize((prev) => (prev.width === width && prev.height === height ? prev : { width, height }));
    });
    observer.observe(wrapper);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrapper = wrapRef.current;
    if (!canvas || !wrapper) return;
    const controller = createScroll3DController({
      canvas,
      wrapper,
      viewRef,
      onReady: () => setReady(true),
      onInteract: () => setSpinning(false),
    });
    controllerRef.current = controller;
    return () => {
      controllerRef.current = null;
      controller.dispose();
    };
  }, []);

  useEffect(() => {
    controllerRef.current?.update({
      preview,
      points,
      masks,
      box,
      size,
      spinning,
      visibleLayers,
    });
  }, [preview, box, points, size, spinning, masks, visibleLayers]);

  const handleRotate = (dx: number, dy: number) => {
    setSpinning(false);
    controllerRef.current?.rotate(dx, dy);
  };
  const handleZoom = (direction: 1 | -1) => {
    controllerRef.current?.zoom(direction);
  };
  const handleReset = () => {
    controllerRef.current?.reset();
  };
  const onKeyDown = useViewportKeyboard({
    actions: {
      rotate: handleRotate,
      zoom: handleZoom,
      reset: handleReset,
    },
  });

  return (
    <div className="space-y-3">
      <div
        ref={wrapRef}
        className={`relative ${VIEWPORT_HEIGHT_CLASS} overflow-hidden rounded border border-white/[0.06] bg-black/40`}
        aria-busy={!ready}
      >
        <canvas
          ref={canvasRef}
          role="application"
          aria-roledescription="3D scroll preview"
          aria-label="Scroll 3D preview"
          aria-describedby={helpId}
          tabIndex={0}
          onKeyDown={onKeyDown}
          data-ready={ready ? "true" : "false"}
          className="focus-ring-inset h-full w-full cursor-grab touch-none rounded-[inherit] outline-none focus-visible:ring-[3px] focus-visible:ring-inset focus-visible:ring-ring"
        >
          Interactive 3D scroll preview canvas. Use the scroll 3D preview controls toolbar or keyboard shortcuts to
          rotate, zoom, and reset the view.
        </canvas>
        {!ready ? (
          <div className="absolute inset-0">
            <PreviewLoader />
          </div>
        ) : null}
        {ready && !points.count ? (
          <p className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-muted-foreground">
            Scroll silhouette needs a few bright voxels…
          </p>
        ) : null}
      </div>
      <ViewportControls
        label="Scroll 3D preview controls"
        onRotate={handleRotate}
        onZoom={handleZoom}
        onReset={handleReset}
        trailing={
          <Button size="sm" onClick={() => setSpinning((value) => !value)}>
            {spinning ? "Pause rotation" : "Resume rotation"}
          </Button>
        }
      />
      <p id={helpId} className="flex flex-wrap justify-between gap-2 text-xs text-muted-foreground">
        <span>Drag or use arrow keys to rotate · Scroll or +/− to zoom · 0 or Home resets · Tab to leave canvas</span>
        {showSelectedRegionLegend ? (
          <span className="flex items-center gap-2">
            <span aria-hidden="true" className="size-3 rounded-[2px] border border-white" />
            Selected region
          </span>
        ) : null}
      </p>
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
  const [viewY, setViewY] = useState(0);
  const [viewX, setViewX] = useState(0);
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
  const boxCentreY = box ? Math.round((box.y0 + box.y1) / 2) : null;
  const boxCentreX = box ? Math.round((box.x0 + box.x1) / 2) : null;

  const centerZ = shape ? clamp(boxCentreZ ?? Math.floor(shape[0] / 2), 0, Math.max(0, shape[0] - 1)) : 0;
  const centerY = shape ? clamp(boxCentreY ?? Math.floor(shape[1] / 2), 0, Math.max(0, shape[1] - 1)) : 0;
  const centerX = shape ? clamp(boxCentreX ?? Math.floor(shape[2] / 2), 0, Math.max(0, shape[2] - 1)) : 0;

  useEffect(() => {
    if (shape) setViewZ(centerZ);
  }, [preview, centerZ, shape]);

  useEffect(() => {
    if (shape) setViewY(centerY);
  }, [preview, centerY, shape]);

  useEffect(() => {
    if (shape) setViewX(centerX);
  }, [preview, centerX, shape]);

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

  const previewY = preview ? clamp(Math.floor(viewY / preview.ratio[1]), 0, preview.level.shape[1] - 1) : 0;
  const previewX = preview ? clamp(Math.floor(viewX / preview.ratio[2]), 0, preview.level.shape[2] - 1) : 0;

  const xzImage = useMemo(() => {
    if (!stack?.slices.length) return null;
    const width = stack.slices[0].width;
    const rows = stack.zs.length;
    const data = new Uint8Array(width * rows);
    const y = clamp(previewY, 0, stack.slices[0].height - 1);
    stack.slices.forEach((item, index) => {
      data.set(item.data.subarray(y * width, (y + 1) * width), index * width);
    });
    return { width, height: rows, data };
  }, [stack, previewY]);

  const yzImage = useMemo(() => {
    if (!stack?.slices.length) return null;
    const width = stack.slices[0].height;
    const rows = stack.zs.length;
    const data = new Uint8Array(width * rows);
    const x = clamp(previewX, 0, stack.slices[0].width - 1);
    stack.slices.forEach((item, index) => {
      const target = index * width;
      for (let y = 0; y < width; y += 1) {
        data[target + y] = item.data[y * item.width + x];
      }
    });
    return { width, height: rows, data };
  }, [stack, previewX]);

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
      <p className="mt-1 text-[11px] text-muted-foreground">Voxels at the selected level; end bounds are exclusive.</p>
    </div>
  );

  return (
    <SplitLayout ratio="preview-left" singleColumn={previewOnly} className="border-t border-border pt-4">
      <section aria-label="Volume preview" className="min-w-0 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-semibold">Volume preview</h3>
          {scan && preview ? (
            <span className="text-xs text-muted-foreground">
              Preview level {preview.level.path} · {preview.level.shape.join(" × ")} (Z × Y × X) · native{" "}
              {scan.voxel_um} µm/vox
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
            className="rounded-md border border-input p-0.5"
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
            className={`flex ${VIEWPORT_HEIGHT_CLASS} flex-col items-center justify-center gap-2 rounded border border-white/[0.06] bg-black/40 px-4 text-center`}
          >
            <p className="text-sm text-stone-200">No CT preview selected</p>
            <p className="text-xs text-muted-foreground">Select a public CT to display its 3D preview.</p>
          </div>
        ) : null}

        {scan && previewError ? (
          <InlineNotice
            tone="error"
            className={`flex ${VIEWPORT_HEIGHT_CLASS} flex-col items-center justify-center gap-3 rounded border border-white/[0.06] bg-black/40 px-4 text-center text-xs text-rose-300`}
            actions={
              <Button size="sm" variant="ghost" onClick={() => setAttempt((value) => value + 1)}>
                Retry
              </Button>
            }
          >
            <span>Could not read this scan’s preview: {previewError}</span>
          </InlineNotice>
        ) : null}

        {scan && !preview && !previewError ? (
          <PreviewLoader label={view === "3d" ? "Preparing 3D view" : "Preparing slice view"} />
        ) : null}

        {scan && preview && shape ? (
          <>
            {view === "xy" ? (
              <div className="space-y-3">
                <PlaneView
                  image={slice}
                  rect={rectPreview(box)}
                  label={`XY · X → · Y ↓ · Z ${viewZ}`}
                  heightClass={VIEWPORT_HEIGHT_CLASS}
                  onRect={commitXY}
                />
                <SliceScrubber
                  axis="Z"
                  value={viewZ}
                  max={shape[0] - 1}
                  step={Math.max(1, Math.round(preview.ratio[0]))}
                  onChange={setViewZ}
                  onCenter={() => setViewZ(centerZ)}
                />
                <p className="text-[11px] text-text-subtle">
                  Browse Z, then drag a box on the slice. Z steps are {Math.max(1, Math.round(preview.ratio[0]))} native
                  voxels at this level.
                </p>
                {sliceError ? (
                  <InlineNotice as="p" tone="error" className="text-xs text-rose-300">
                    Slice failed: {sliceError}
                  </InlineNotice>
                ) : null}
              </div>
            ) : stackError ? (
              <InlineNotice
                tone="error"
                className={`flex ${VIEWPORT_HEIGHT_CLASS} flex-col items-center justify-center gap-3 rounded border border-white/[0.06] bg-black/40 px-4 text-center text-xs text-rose-300`}
                actions={
                  <Button size="sm" onClick={() => setAttempt((value) => value + 1)}>
                    Retry
                  </Button>
                }
              >
                <p>Scroll preview unavailable: {stackError}</p>
              </InlineNotice>
            ) : !stack ? (
              <PreviewLoader label={view === "3d" ? "Preparing 3D view" : "Preparing slice view"} progress={progress} />
            ) : view === "3d" ? (
              <Scroll3D
                preview={preview}
                stack={stack}
                box={box}
                coverage={coverage}
                showSelectedRegionLegend={!previewOnly}
              />
            ) : (
              <div className="space-y-3">
                <PlaneView
                  key={view}
                  image={view === "xz" ? xzImage : yzImage}
                  rect={view === "xz" ? rectXZ : rectYZ}
                  label={view === "xz" ? `XZ · X → · Z ↓ · Y ${viewY}` : `YZ · Y → · Z ↓ · X ${viewX}`}
                  heightClass={VIEWPORT_HEIGHT_CLASS}
                  onRect={view === "xz" ? commitXZ : commitYZ}
                />
                <SliceScrubber
                  axis={view === "xz" ? "Y" : "X"}
                  value={view === "xz" ? viewY : viewX}
                  max={view === "xz" ? shape[1] - 1 : shape[2] - 1}
                  step={Math.max(1, Math.round(preview.ratio[view === "xz" ? 1 : 2]))}
                  onChange={view === "xz" ? setViewY : setViewX}
                  onCenter={() => (view === "xz" ? setViewY(centerY) : setViewX(centerX))}
                />
                <p className="text-[11px] text-text-subtle">
                  Browse {view === "xz" ? "Y" : "X"}, then drag a box on the slice. Side views use the coarse stack; Z
                  snaps to{" "}
                  {Math.max(1, Math.round((stack.zs.length >= 2 ? stack.zs[1] - stack.zs[0] : 1) * preview.ratio[0]))}{" "}
                  native voxels. Numeric fields stay exact.
                </p>
              </div>
            )}

            {!previewOnly && rawBox && !box ? (
              <InlineNotice as="p" tone="error" className="text-xs text-amber-200/80">
                ROI must fit inside 0…{shape[0]} × 0…{shape[1]} × 0…{shape[2]} (Z × Y × X) and start below its end.
              </InlineNotice>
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
            <div className="space-y-2 border-t border-border pt-3 text-sm text-stone-300">
              <h4 className="text-xs font-semibold text-foreground">Selected region</h4>
              <dl className="space-y-2 rounded border border-border bg-black/20 p-2.5 text-xs">
                <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5">
                  <dt className="whitespace-nowrap text-muted-foreground">Size (Z × Y × X)</dt>
                  <dd className="whitespace-nowrap font-mono tabular-nums text-foreground">{sizes.join(" × ")} vox</dd>
                </div>
                <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5">
                  <dt className="whitespace-nowrap text-muted-foreground">Physical (Z × Y × X)</dt>
                  <dd className="whitespace-nowrap font-mono tabular-nums text-amber-200">
                    {sizes.map((size) => ((size * scan.voxel_um) / 1000).toFixed(2)).join(" × ")} mm
                  </dd>
                </div>
              </dl>
            </div>
          ) : null}
        </section>
      ) : null}
    </SplitLayout>
  );
}
