import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { PUBLIC_SCANS, publicScanKey, publicScanUrl } from "../src/publicScans";
import {
  buildPoints,
  classifyCoverage,
  loadScanPreview,
  loadSlice,
  loadZStack,
  type ScanPreview,
} from "../src/scanPreview";
import {
  isNativeEngine,
  Link,
  matchRoute,
  navigate,
  replaceRoute,
  routeTitle,
  sanitizeRouteForProjectChange,
  subscribe,
  useLocation,
  useSearchParam,
} from "../src/router";
import {
  buildNativeExtractionSubmission,
  levelsFor,
  numbers,
  spread,
  windingsFor,
} from "../src/screens/meshExtractorHelpers";
import {
  extractLatestNativeProgress,
  isNativeActiveStatus,
  isNativeTerminal,
  nativeStatusTone,
} from "../src/components/nativeMonitorHelpers";
import { formatDuration } from "../src/lib/formatDuration";
import {
  axisRange,
  bandRoi,
  boundedRoi,
  centredRoi,
  clamp,
  emptyRoi,
  errorText,
  inside,
  numberBox,
  popcount,
  thirdRoi,
  wholeRoi,
} from "../src/screens/roiHelpers";
import { coerceParameters, initialValues } from "../src/screens/planHelpers";
import {
  arrayShapeName,
  AXES,
  clampInt,
  componentKind,
  defaultRunName,
  didActiveImportFinish,
  displayState,
  experimentDetailRefetchInterval,
  experimentsRefetchInterval,
  hasActiveImports,
  importsRefetchInterval,
  initialWindow,
  isExperimentActive,
  isTerminalImportState,
  isTerminalRunState,
  latestRevisionIdForResource,
  parseObject,
  resourcesRefetchInterval,
  runsRefetchInterval,
  windowFieldLabel,
} from "../src/screens/screenHelpers";
import {
  computeSinceSweepSeconds,
  mergeRunMonitoring,
  metricLabel,
  preparationLabel,
  selectActiveStage,
} from "../src/components/monitorHelpers";
import type { RunMonitoring } from "../src/api/types";
import { installBrowserEnv, stubFetch } from "./test_env";

/* ----------------------------------------------------------- publicScans.ts */

test("publicScans exports catalog entries and constructs keys and S3 URLs", () => {
  assert.ok(Array.isArray(PUBLIC_SCANS) && PUBLIC_SCANS.length > 0);
  const first = PUBLIC_SCANS[0];
  assert.equal(publicScanKey(first), `p:${first.scroll}:${first.scan}`);
  assert.equal(
    publicScanUrl(first),
    `https://vesuvius-challenge-open-data.s3.amazonaws.com/${first.scroll}/volumes/${first.volume}`,
  );
});

/* ------------------------------------------------------------ scanPreview.ts */

test("classifyCoverage maps preview coordinates via ratio into fibre/lasagna bitmasks", () => {
  const points = {
    positions: new Float32Array([
      1,
      2,
      3, // native (x=2, y=4, z=6) -> both
      10,
      2,
      3, // native (x=20, y=4, z=6) -> fibres only
      1,
      20,
      3, // native (x=2, y=40, z=6) -> lasagna only
      99,
      99,
      99, // outside
    ]),
    intensities: new Uint8Array([20, 30, 40, 50]),
    count: 4,
  };
  const masks = classifyCoverage(
    points,
    [2, 2, 2],
    [
      { parameter: "fibres", revision_id: "r1", name: "f", regions: [[0, 10, 0, 10, 0, 25]] },
      { parameter: "lasagna_input", revision_id: "r2", name: "l", regions: [[0, 10, 0, 50, 0, 10]] },
      { parameter: "other", revision_id: "r3", name: "o", regions: [[0, 999, 0, 999, 0, 999]] },
      { parameter: "fibres", revision_id: "r4", name: "empty", regions: [] },
    ],
  );
  assert.deepEqual(Array.from(masks), [3, 1, 2, 0]);
});

test("loadScanPreview picks coarsest level <= 512, caches hits, and handles fallback/error cases", async () => {
  const mock = stubFetch((rawUrl) => {
    const url = String(rawUrl);
    if (url === "https://s3/ok/.zattrs") {
      return new Response(
        JSON.stringify({ multiscales: [{ datasets: [{ path: "0" }, { path: "1" }, { path: "2" }, { path: "bad" }] }] }),
      );
    }
    if (url === "https://s3/ok/0/.zarray") {
      return new Response(JSON.stringify({ shape: [1000, 1000, 1000], chunks: [64, 64, 64], dtype: "|u1" }));
    }
    if (url === "https://s3/ok/1/.zarray") {
      return new Response(
        JSON.stringify({ shape: [250, 250, 250], chunks: [32, 32, 32], dtype: "|u1", dimension_separator: "/" }),
      );
    }
    if (url === "https://s3/ok/2/.zarray") {
      return new Response(JSON.stringify({ shape: [125, 125, 125], chunks: [32, 32, 32], dtype: "<u2" }));
    }
    if (url === "https://s3/ok/bad/.zarray") return new Response("err", { status: 500 });

    // No "0" path and all levels > 512 -> picks last level, dot separator
    if (url === "https://s3/big/.zattrs") {
      return new Response(JSON.stringify({ multiscales: [{ datasets: [{ path: "1" }, { path: "2" }] }] }));
    }
    if (url === "https://s3/big/1/.zarray") {
      return new Response(JSON.stringify({ shape: [2048, 2048, 2048], chunks: [64, 64, 64], dtype: "|u1" }));
    }
    if (url === "https://s3/big/2/.zarray") {
      return new Response(JSON.stringify({ shape: [1024, 1024, 1024], chunks: [64, 64, 64], dtype: "|u1" }));
    }

    // No pyramid levels
    if (url === "https://s3/empty/.zattrs") return new Response(JSON.stringify({ multiscales: [{ datasets: [] }] }));

    // No readable uint8 levels
    if (url === "https://s3/no-u8/.zattrs") {
      return new Response(JSON.stringify({ multiscales: [{ datasets: [{ path: "0" }] }] }));
    }
    if (url === "https://s3/no-u8/0/.zarray") {
      return new Response(JSON.stringify({ shape: [10, 10, 10], chunks: [5, 5, 5], dtype: "<f4" }));
    }

    // Bad tuple3 shape
    if (url === "https://s3/bad-shape/.zattrs") {
      return new Response(JSON.stringify({ multiscales: [{ datasets: [{ path: "0" }] }] }));
    }
    if (url === "https://s3/bad-shape/0/.zarray") {
      return new Response(JSON.stringify({ shape: [10, 0, 10], chunks: [5, 5, 5], dtype: "|u1" }));
    }

    return new Response("not found", { status: 404 });
  });

  try {
    const preview = await loadScanPreview("https://s3/ok");
    assert.deepEqual(preview.nativeShape, [1000, 1000, 1000]);
    assert.equal(preview.level.path, "1");
    assert.equal(preview.level.separator, "/");
    assert.deepEqual(preview.ratio, [4, 4, 4]);

    // Cached second call does not trigger extra fetch.
    const callsBefore = mock.calls.length;
    const cached = await loadScanPreview("https://s3/ok");
    assert.equal(cached, preview);
    assert.equal(mock.calls.length, callsBefore);

    const big = await loadScanPreview("https://s3/big");
    assert.equal(big.level.path, "2");
    assert.equal(big.level.separator, ".");
    assert.deepEqual(big.ratio, [2, 2, 2]);

    await assert.rejects(() => loadScanPreview("https://s3/empty"), /no pyramid levels/);
    await assert.rejects(() => loadScanPreview("https://s3/no-u8"), /no readable uint8 levels/);
    await assert.rejects(() => loadScanPreview("https://s3/bad-shape"), /unexpected native shape/);
    await assert.rejects(() => loadScanPreview("https://s3/missing"), /404/);
  } finally {
    mock.restore();
  }
});

test("loadSlice, loadZStack, and buildPoints decode chunks, handle 206/200/404/eviction, and downsample", async () => {
  const preview: ScanPreview = {
    source: "https://s3/slice-test",
    nativeShape: [6, 5, 5],
    level: { path: "0", shape: [6, 5, 5], chunks: [2, 4, 4], separator: "." },
    ratio: [1, 1, 1],
  };

  let failChunk = false;
  let badSize = false;
  const mock = stubFetch((rawUrl) => {
    const url = String(rawUrl);
    if (failChunk) return new Response("err", { status: 500 });
    if (badSize) return new Response(new Uint8Array(3), { status: 206 });
    // Edge chunk (cy=1 or cx=1) returns 404 (empty zeros)
    if (url.endsWith(".1.1")) return new Response(null, { status: 404 });
    // Tile (0,1) returns 200 full chunk (2 * 16 = 32 bytes) so slice window cutting is exercised
    if (url.endsWith(".0.1")) {
      const full = new Uint8Array(32);
      full.fill(20);
      return new Response(full, { status: 200 });
    }
    // Other tiles return 206 exact 16-byte plane
    const plane = new Uint8Array(16);
    plane.fill(42);
    return new Response(plane, { status: 206 });
  });

  try {
    const slice = await loadSlice(preview, 1);
    assert.equal(slice.width, 5);
    assert.equal(slice.height, 5);
    assert.equal(slice.data[0], 42);
    assert.equal(slice.data[4], 20); // clipped edge col from tile (0,1)
    assert.equal(slice.data[4 * 5 + 4], 0); // 404 tile (1,1)

    // Cache hit
    assert.equal(await loadSlice(preview, 1), slice);

    // Invalid Z
    await assert.rejects(() => loadSlice(preview, -1), /outside/);
    await assert.rejects(() => loadSlice(preview, 6), /outside/);
    await assert.rejects(() => loadSlice(preview, 1.5), /outside/);

    // Error paths clear cache
    failChunk = true;
    await assert.rejects(() => loadSlice(preview, 2), /chunk fetch failed: 500/);
    failChunk = false;
    badSize = true;
    await assert.rejects(() => loadSlice(preview, 2), /unexpected chunk size/);
    badSize = false;

    // Exercise sliceCache LRU eviction (> 12 entries) and stackCache LRU eviction (> 3 entries)
    for (let i = 0; i < 4; i++) {
      const p: ScanPreview = {
        source: `https://s3/stack-${i}`,
        nativeShape: [52, 4, 4],
        level: { path: "0", shape: [52, 4, 4], chunks: [4, 4, 4], separator: "/" },
        ratio: [1, 1, 1],
      };
      const progressCalls: Array<[number, number]> = [];
      const stack = await loadZStack(p, (done, total) => progressCalls.push([done, total]));
      assert.equal(stack.zs[0], 0);
      assert.equal(stack.zs.at(-1), 51);
      assert.equal(progressCalls[0][0], 0);
      assert.equal(progressCalls.at(-1)![0], stack.zs.length);
      // Cache hit on same stack
      assert.equal(await loadZStack(p), stack);
    }

    // Stack error evicts cache
    failChunk = true;
    await assert.rejects(
      () =>
        loadZStack({
          source: "https://s3/stack-err",
          nativeShape: [2, 4, 4],
          level: { path: "0", shape: [2, 4, 4], chunks: [2, 4, 4], separator: "." },
          ratio: [1, 1, 1],
        }),
      /chunk fetch failed/,
    );
    failChunk = false;

    // buildPoints: empty, below threshold, above threshold, and large downsampling
    assert.equal(buildPoints({ zs: [], slices: [] }).count, 0);
    const smallData = new Uint8Array([0, 7, 8, 250]);
    const pts = buildPoints({ zs: [5], slices: [{ width: 2, height: 2, data: smallData }] });
    assert.equal(pts.count, 2);
    assert.deepEqual(Array.from(pts.intensities), [8, 250]);
    assert.deepEqual(Array.from(pts.positions), [0, 1, 5, 1, 1, 5]);

    // Large stack forces step > 1 downsampling
    const bigSliceData = new Uint8Array(400 * 400).fill(100);
    const bigPts = buildPoints({
      zs: [0, 1],
      slices: [
        { width: 400, height: 400, data: bigSliceData },
        { width: 400, height: 400, data: bigSliceData },
      ],
    });
    assert.ok(bigPts.count > 0 && bigPts.count < 400 * 400 * 2);
  } finally {
    mock.restore();
  }
});

/* ---------------------------------------------------------------- router.tsx */

test("matchRoute matches all Studio screens, decodes runId, and returns null on unknown paths", () => {
  assert.deepEqual(matchRoute("/"), { screen: "catalog", params: {} });
  assert.deepEqual(matchRoute("/simple"), { screen: "simple", params: {} });
  assert.deepEqual(matchRoute("/resources"), { screen: "resources", params: {} });
  assert.deepEqual(matchRoute("/mesh-extractor"), { screen: "mesh-extractor", params: {} });
  assert.deepEqual(matchRoute("/mesh-flattener"), { screen: "mesh-flattener", params: {} });
  assert.deepEqual(matchRoute("/plan"), { screen: "plan", params: {} });
  assert.deepEqual(matchRoute("/engine"), { screen: "engine", params: {} });
  assert.deepEqual(matchRoute("/runs"), { screen: "runs", params: {} });
  assert.deepEqual(matchRoute("/runs/run%2F42"), { screen: "run", params: { runId: "run/42" } });
  assert.deepEqual(matchRoute("/viewer"), { screen: "viewer", params: {} });
  assert.deepEqual(matchRoute("/explorer"), { screen: "explorer", params: {} });
  assert.deepEqual(matchRoute("/experiments"), { screen: "experiments", params: {} });
  assert.deepEqual(matchRoute("/admin"), { screen: "admin", params: {} });
  assert.equal(matchRoute("/unknown/path"), null);
  assert.equal(matchRoute("/runs/a/extra"), null);

  assert.equal(routeTitle("/engine", { native: true }), "Engine");
  assert.equal(routeTitle("/runs", { native: true }), "Runs");
  assert.equal(routeTitle("/runs/run-1", { native: true }), "Run detail");
  assert.equal(routeTitle("/explorer", { native: true }), "Explorer");
  assert.equal(routeTitle("/admin", { native: true }), "Admin & library");
  assert.equal(routeTitle("/resources", { native: true }), "Assets");
  assert.equal(routeTitle("/", { native: true }), "Engine");
  assert.equal(routeTitle("/simple", { native: true }), "Engine");
  assert.equal(routeTitle("/plan", { native: true }), "Engine");
  assert.equal(routeTitle("/experiments", { native: true }), "Engine");
  assert.equal(routeTitle("/unknown/path", { native: true }), "Studio");

  assert.equal(routeTitle("/", { native: false, view: "simple" }), "Workflow builder");
  assert.equal(routeTitle("/", { native: false, view: "expert" }), "Catalog");
  assert.equal(routeTitle("/resources", { native: false, view: "simple" }), "Assets");
  assert.equal(routeTitle("/resources", { native: false, view: "expert" }), "Assets");
  assert.equal(routeTitle("/explorer", { native: false, view: "simple" }), "Explorer");
  assert.equal(routeTitle("/admin", { native: false, view: "simple" }), "Admin & library");
});

test("sanitizeRouteForProjectChange strips project-scoped paths and query params while keeping global params", () => {
  assert.equal(sanitizeRouteForProjectChange("/runs/run-42"), "/runs");
  assert.equal(sanitizeRouteForProjectChange("/runs/run%2F42?run=stale&tab=logs"), "/runs?tab=logs");
  assert.equal(sanitizeRouteForProjectChange("/engine?run=run-123"), "/engine");
  assert.equal(sanitizeRouteForProjectChange("/resources?resource=res-9"), "/resources");
  assert.equal(sanitizeRouteForProjectChange("/explorer?artifact=art-7"), "/explorer");
  assert.equal(sanitizeRouteForProjectChange("/viewer?run=run-1&mesh=mesh-2"), "/viewer");
  assert.equal(sanitizeRouteForProjectChange("/mesh-flattener?run=run-1"), "/mesh-flattener");
  assert.equal(sanitizeRouteForProjectChange("/plan?recipe=ct.run.afv&run=old&resource=r1"), "/plan?recipe=ct.run.afv");
  assert.equal(sanitizeRouteForProjectChange("/plan?recipe=ct.run.afv"), "/plan?recipe=ct.run.afv");
  assert.equal(sanitizeRouteForProjectChange("/engine?run=run-1#details"), "/engine#details");
  assert.equal(sanitizeRouteForProjectChange("/missing-screen?artifact=a1"), "/missing-screen");
});

test("navigate, useLocation, useSearchParam, and Link handle SPA routing and modifier keys", () => {
  const env = installBrowserEnv("http://localhost:5173/engine?run=abc&tab=logs");
  try {
    function Probe() {
      const loc = useLocation();
      const run = useSearchParam("run");
      const missing = useSearchParam("nope");
      return createElement("div", null, `${loc}|${run}|${missing}`);
    }
    const html = renderToStaticMarkup(createElement(Probe));
    assert.ok(html.includes("/engine?run=abc&amp;tab=logs|abc|null"));

    let notified = 0;
    const unsubscribe = subscribe(() => {
      notified += 1;
    });
    navigate("/runs/r99");
    assert.equal(notified, 1);
    env.dispatchWindowEvent("popstate");
    assert.equal(notified, 2);
    unsubscribe();
    env.dispatchWindowEvent("popstate");
    assert.equal(notified, 2);
    assert.equal(env.historyCalls.length, 1);
    assert.equal(env.historyCalls[0].url, "/runs/r99");
    assert.deepEqual(env.scrollCalls, [{ top: 0 }]);

    env.env.VITE_NATIVE_ENGINE = "1";
    assert.equal(isNativeEngine(), true);
    env.env.VITE_NATIVE_ENGINE = "0";
    assert.equal(isNativeEngine(), false);

    replaceRoute("/runs/r99");
    assert.equal(env.historyCalls.length, 1);
    replaceRoute("/engine");
    assert.equal(env.historyCalls.length, 2);
    assert.equal(env.historyCalls[1].url, "/engine");
    replaceRoute("/runs/r99");

    const htmlAfter = renderToStaticMarkup(createElement(Probe));
    assert.ok(htmlAfter.includes("/runs/r99|null|null"));

    // Link renders anchor and exercises onClick branches.
    let customClicked = 0;
    const linkEl = Link({
      to: "/viewer",
      onClick: () => {
        customClicked += 1;
      },
      children: "Open Viewer",
    });
    const rendered = renderToStaticMarkup(linkEl);
    assert.ok(rendered.includes('href="/viewer"'));
    assert.ok(rendered.includes("Open Viewer"));

    const onClick = linkEl.props.onClick as (event: Record<string, unknown>) => void;
    let prevented = false;
    onClick({
      defaultPrevented: false,
      metaKey: false,
      ctrlKey: false,
      shiftKey: false,
      button: 0,
      preventDefault() {
        prevented = true;
      },
    });
    assert.equal(customClicked, 1);
    assert.equal(prevented, true);
    assert.equal(env.historyCalls.at(-1)?.url, "/viewer");

    // Modifier key or non-primary button or defaultPrevented skips navigate.
    const countBefore = env.historyCalls.length;
    onClick({
      defaultPrevented: true,
      metaKey: false,
      ctrlKey: false,
      shiftKey: false,
      button: 0,
      preventDefault() {},
    });
    onClick({
      defaultPrevented: false,
      metaKey: true,
      ctrlKey: false,
      shiftKey: false,
      button: 0,
      preventDefault() {},
    });
    onClick({
      defaultPrevented: false,
      metaKey: false,
      ctrlKey: true,
      shiftKey: false,
      button: 0,
      preventDefault() {},
    });
    onClick({
      defaultPrevented: false,
      metaKey: false,
      ctrlKey: false,
      shiftKey: true,
      button: 0,
      preventDefault() {},
    });
    onClick({
      defaultPrevented: false,
      metaKey: false,
      ctrlKey: false,
      shiftKey: false,
      button: 1,
      preventDefault() {},
    });
    assert.equal(env.historyCalls.length, countBefore);
  } finally {
    env.restore();
  }
});

/* -------------------------------------------------- meshExtractorHelpers.ts */

test("meshExtractorHelpers parses numbers, phi levels, W windings, spreads, and expiration dates", () => {
  assert.deepEqual(numbers("1, 2.5, -3"), [1, 2.5, -3]);
  assert.throws(() => numbers("  "), /blank entries/);
  assert.throws(() => numbers("1,,2"), /blank entries/);
  assert.throws(() => numbers("1, NaN", "Phi"), /Phi: all values must be finite/);

  assert.deepEqual(levelsFor("list", "0.5, 1.5", "", "", ""), [0.5, 1.5]);
  assert.deepEqual(levelsFor("range", "", "0", "1", "0.5"), [0, 0.5, 1]);
  assert.throws(() => levelsFor("list", "1, 1", "", "", ""), /distinct levels/);
  assert.throws(() => levelsFor("range", "", "", "1", "0.5"), /Enter range start/);
  assert.throws(() => levelsFor("range", "", "2", "1", "0.5"), /finite start/);
  assert.throws(() => levelsFor("range", "", "0", "1", "0"), /finite start/);
  assert.throws(() => levelsFor("range", "", "0", "5000", "1"), /1 and 4096 distinct levels/);

  assert.deepEqual(windingsFor("-2", "4", "2"), [-2, 0, 2, 4]);
  assert.throws(() => windingsFor("", "4", "1"), /Enter W start/);
  assert.throws(() => windingsFor("0.5", "4", "1"), /must be integers/);
  assert.throws(() => windingsFor("5", "2", "1"), /requires start/);
  assert.throws(() => windingsFor("0", "5000", "1"), /1 and 4096 W levels/);

  assert.deepEqual(spread([1, 2, 3], 5), [1, 2, 3]);
  const sampled = spread(
    Array.from({ length: 100 }, (_, i) => i),
    5,
  );
  assert.deepEqual(sampled, [0, 25, 50, 74, 99]);
});

/* ------------------------------------------------------------ roiHelpers.ts */

test("roiHelpers clamps, constructs presets, validates bounds, and counts bits", () => {
  assert.equal(clamp(5, 0, 10), 5);
  assert.equal(clamp(-3, 0, 10), 0);
  assert.equal(clamp(20, 0, 10), 10);

  assert.deepEqual(emptyRoi(), { z0: "", z1: "", y0: "", y1: "", x0: "", x1: "" });
  assert.deepEqual(
    boundedRoi({ z0: "-5", z1: "999", y0: "abc", y1: "10", x0: "4", x1: "4" }, [0, 100, 10, 50, 0, 10]),
    {
      z0: "0",
      z1: "100",
      y0: "10",
      y1: "12",
      x0: "4",
      x1: "6",
    },
  );
  assert.deepEqual(axisRange(100, 48), [26, 74]);
  assert.deepEqual(axisRange(10, 48), [0, 10]);

  assert.deepEqual(centredRoi([100, 100, 100], 20), {
    z0: "40",
    z1: "60",
    y0: "40",
    y1: "60",
    x0: "40",
    x1: "60",
  });
  assert.deepEqual(bandRoi([100, 80, 60]), {
    z0: "26",
    z1: "74",
    y0: "0",
    y1: "80",
    x0: "0",
    x1: "60",
  });
  assert.deepEqual(wholeRoi([10, 20, 30]), { z0: "0", z1: "10", y0: "0", y1: "20", x0: "0", x1: "30" });
  assert.deepEqual(thirdRoi([90, 20, 30], 0), { z0: "0", z1: "30", y0: "0", y1: "20", x0: "0", x1: "30" });
  assert.deepEqual(thirdRoi([90, 20, 30], 2), { z0: "60", z1: "90", y0: "0", y1: "20", x0: "0", x1: "30" });

  assert.deepEqual(numberBox({ z0: "0", z1: "10", y0: "1", y1: "5", x0: "2", x1: "8" }), {
    z0: 0,
    z1: 10,
    y0: 1,
    y1: 5,
    x0: 2,
    x1: 8,
  });
  assert.equal(numberBox({ z0: "0", z1: "1.5", y0: "0", y1: "2", x0: "0", x1: "2" }), null);
  assert.equal(numberBox({ z0: "0" }), null);

  assert.equal(inside({ z0: 0, z1: 10, y0: 0, y1: 20, x0: 0, x1: 30 }, [10, 20, 30]), true);
  assert.equal(inside({ z0: -1, z1: 10, y0: 0, y1: 20, x0: 0, x1: 30 }, [10, 20, 30]), false);
  assert.equal(inside({ z0: 5, z1: 5, y0: 0, y1: 20, x0: 0, x1: 30 }, [10, 20, 30]), false);
  assert.equal(inside({ z0: 0, z1: 11, y0: 0, y1: 20, x0: 0, x1: 30 }, [10, 20, 30]), false);

  assert.equal(errorText(new Error("boom")), "boom");
  assert.equal(errorText(404), "404");
  assert.equal(popcount(0), 0);
  assert.equal(popcount(0b101101), 4);
});

/* ----------------------------------------------------------- planHelpers.ts */

test("planHelpers coerces schema types and initializes recipe form defaults", () => {
  const entries: Array<[string, import("../src/api/types").JsonSchema]> = [
    ["flag", { type: "boolean" }],
    ["mode", { type: "string", enum: ["fast", "exact", 2] }],
    ["sweeps", { type: "integer" }],
    ["rtol", { type: "number" }],
    ["extra", { type: "object" }],
    ["items", { type: "array" }],
    ["label", { type: "string" }],
    ["skipped", { type: "string" }],
  ];
  const out = coerceParameters(entries, {
    flag: true,
    mode: "2",
    sweeps: "12",
    rtol: "1e-6",
    extra: '{"a":1}',
    items: "[1,2]",
    label: "run-1",
    skipped: "",
  });
  assert.deepEqual(out, {
    flag: true,
    mode: 2,
    sweeps: 12,
    rtol: 1e-6,
    extra: { a: 1 },
    items: [1, 2],
    label: "run-1",
  });
  // Unmatched enum falls back to raw string.
  assert.deepEqual(coerceParameters([["mode", { enum: ["a", "b"] }]], { mode: "custom" }), { mode: "custom" });
  assert.throws(() => coerceParameters([["sweeps", { type: "integer" }]], { sweeps: "abc" }), /must be an integer/);
  assert.throws(() => coerceParameters([["rtol", { type: "number" }]], { rtol: "xyz" }), /must be a number/);
  assert.throws(() => coerceParameters([["extra", { type: "object" }]], { extra: "{" }), /not valid JSON/);

  const init = initialValues({
    defaults: { sweeps: 8, flag: true, meta: { x: 1 }, output: "/tmp/out" },
    parameters: {
      properties: {
        output: { type: "string", default: "ignored" },
        readonlyField: { type: "string", readOnly: true, default: "ro" },
        sweeps: { type: "integer", default: 4 },
        flag: { type: "boolean" },
        meta: { type: "object" },
        rtol: { type: "number", default: 0.01 },
        unset: { type: "string" },
      },
    },
  });
  assert.deepEqual(init, {
    sweeps: "8",
    flag: true,
    meta: '{"x":1}',
    rtol: "0.01",
  });
});

/* --------------------------------------------------------- screenHelpers.ts */

test("screenHelpers handles Explorer, Experiments, Resources, Simple, and Runs helpers", () => {
  assert.deepEqual(initialWindow([800, 600, 400], "xy"), { row0: 0, row1: 512, col0: 0, col1: 400 });
  assert.deepEqual(initialWindow([800, 600, 400], "xz"), { row0: 0, row1: 512, col0: 0, col1: 400 });
  assert.deepEqual(initialWindow([800, 600, 400], "yz"), { row0: 0, row1: 512, col0: 0, col1: 512 });
  assert.equal(arrayShapeName([10, 20, 30]), "ZYX");
  assert.equal(arrayShapeName([20, 30]), "YX");
  assert.equal(clampInt(Number.NaN, 2, 10), 2);
  assert.equal(clampInt(5.9, 2, 10), 5);
  assert.equal(clampInt(99, 2, 10), 10);

  assert.deepEqual(parseObject("   ", "Sweep"), {});
  assert.deepEqual(parseObject('{"k":1}', "Sweep"), { k: 1 });
  assert.throws(() => parseObject("[1,2]", "Sweep"), /Sweep must be a JSON object/);
  assert.throws(() => parseObject("null", "Sweep"), /Sweep must be a JSON object/);

  assert.equal(componentKind({ kind: "unknown", component_kind: "lasagna" }), "lasagna");
  assert.equal(componentKind({ kind: "afv_descriptor" }), "fibres_afv");
  assert.equal(componentKind({ kind: "mesh" }), "mesh");
  assert.equal(componentKind({ kind: "custom_blob" }), "other");

  assert.equal(defaultRunName("Full scroll", new Date("2026-05-01T14:23:45Z")), "Full scroll · 14:23:45");
  assert.match(defaultRunName("Demo"), /^Demo · \d\d:\d\d:\d\d$/);
  assert.equal(displayState("STOP_REQUESTED"), "Stop requested");
  assert.equal(displayState("COMPLETED"), "Completed");

  assert.deepEqual(AXES.xy, {
    index: 0,
    row: 1,
    col: 2,
    indexAxis: "Z",
    rowAxis: "Y",
    colAxis: "X",
    title: "X across · Y down at Z",
  });
  assert.deepEqual(AXES.xz, {
    index: 1,
    row: 0,
    col: 2,
    indexAxis: "Y",
    rowAxis: "Z",
    colAxis: "X",
    title: "X across · Z down at Y",
  });
  assert.deepEqual(AXES.yz, {
    index: 2,
    row: 0,
    col: 1,
    indexAxis: "X",
    rowAxis: "Z",
    colAxis: "Y",
    title: "Y across · Z down at X",
  });

  assert.equal(windowFieldLabel("xy", "row0"), "Y start");
  assert.equal(windowFieldLabel("xy", "row1"), "Y end");
  assert.equal(windowFieldLabel("xy", "col0"), "X start");
  assert.equal(windowFieldLabel("xy", "col1"), "X end");
  assert.equal(windowFieldLabel("xz", "row0"), "Z start");
  assert.equal(windowFieldLabel("xz", "row1"), "Z end");
  assert.equal(windowFieldLabel("xz", "col0"), "X start");
  assert.equal(windowFieldLabel("xz", "col1"), "X end");
  assert.equal(windowFieldLabel("yz", "row0"), "Z start");
  assert.equal(windowFieldLabel("yz", "row1"), "Z end");
  assert.equal(windowFieldLabel("yz", "col0"), "Y start");
  assert.equal(windowFieldLabel("yz", "col1"), "Y end");

  assert.equal(
    latestRevisionIdForResource({ latest_revision_id: "rev-3" }, [
      { id: "rev-1", revision_no: 1 },
      { id: "rev-2", revision_no: 2 },
    ]),
    "rev-3",
  );
  assert.equal(
    latestRevisionIdForResource({ latest_revision_id: null }, [
      { id: "rev-1", revision_no: 1 },
      { id: "rev-4", revision_no: 4 },
      { id: "rev-2", revision_no: 2 },
    ]),
    "rev-4",
  );
  assert.equal(latestRevisionIdForResource({ latest_revision_id: null }, []), null);
  assert.equal(latestRevisionIdForResource(undefined), null);
});

test("screenHelpers polling predicates gate runs, imports, resources, and experiments on active jobs", () => {
  // Runs polling
  assert.equal(isTerminalRunState("COMPLETED"), true);
  assert.equal(isTerminalRunState("FAILED"), true);
  assert.equal(isTerminalRunState("CANCELLED"), true);
  assert.equal(isTerminalRunState("EXITED_NO_RECEIPT"), true);
  assert.equal(isTerminalRunState("QUEUED"), false);
  assert.equal(isTerminalRunState("DISPATCHED"), false);
  assert.equal(isTerminalRunState("RUNNING"), false);
  assert.equal(isTerminalRunState("STOP_REQUESTED"), false);
  assert.equal(isTerminalRunState("RECONCILIATION_REQUIRED"), false);
  assert.equal(isTerminalRunState(null), false);
  assert.equal(isTerminalRunState(undefined), false);

  assert.equal(runsRefetchInterval(undefined), false);
  assert.equal(runsRefetchInterval([]), false);
  assert.equal(
    runsRefetchInterval([
      { state: "COMPLETED" },
      { state: "FAILED" },
      { state: "CANCELLED" },
      { state: "EXITED_NO_RECEIPT" },
    ]),
    false,
  );
  assert.equal(runsRefetchInterval([{ state: "COMPLETED" }, { state: "RUNNING" }]), 4_000);
  assert.equal(runsRefetchInterval([{ state: "QUEUED" }]), 4_000);

  // Imports and resources polling
  assert.equal(isTerminalImportState("COMPLETED"), true);
  assert.equal(isTerminalImportState("FAILED"), true);
  assert.equal(isTerminalImportState("QUEUED"), false);
  assert.equal(isTerminalImportState("RUNNING"), false);
  assert.equal(isTerminalImportState(null), false);

  assert.equal(hasActiveImports(undefined), false);
  assert.equal(hasActiveImports([]), false);
  assert.equal(hasActiveImports([{ state: "COMPLETED" }, { state: "FAILED" }]), false);
  assert.equal(hasActiveImports([{ state: "COMPLETED" }, { state: "QUEUED" }]), true);

  assert.equal(importsRefetchInterval(undefined), false);
  assert.equal(importsRefetchInterval([{ state: "COMPLETED" }, { state: "FAILED" }]), false);
  assert.equal(importsRefetchInterval([{ state: "RUNNING" }]), 2_000);

  assert.equal(resourcesRefetchInterval(false), false);
  assert.equal(resourcesRefetchInterval(true), 8_000);

  const initial = didActiveImportFinish(new Set(), [{ id: "imp-1", state: "RUNNING" }]);
  assert.equal(initial.finished, false);
  assert.deepEqual(Array.from(initial.nextActiveIds), ["imp-1"]);

  const stillRunning = didActiveImportFinish(initial.nextActiveIds, [
    { id: "imp-1", state: "RUNNING" },
    { id: "imp-2", state: "QUEUED" },
  ]);
  assert.equal(stillRunning.finished, false);
  assert.deepEqual(Array.from(stillRunning.nextActiveIds), ["imp-1", "imp-2"]);

  const oneFinished = didActiveImportFinish(stillRunning.nextActiveIds, [
    { id: "imp-1", state: "COMPLETED" },
    { id: "imp-2", state: "RUNNING" },
  ]);
  assert.equal(oneFinished.finished, true);
  assert.deepEqual(Array.from(oneFinished.nextActiveIds), ["imp-2"]);

  const allFinished = didActiveImportFinish(oneFinished.nextActiveIds, [
    { id: "imp-1", state: "COMPLETED" },
    { id: "imp-2", state: "FAILED" },
  ]);
  assert.equal(allFinished.finished, true);
  assert.deepEqual(Array.from(allFinished.nextActiveIds), []);

  const steadyIdle = didActiveImportFinish(allFinished.nextActiveIds, [
    { id: "imp-1", state: "COMPLETED" },
    { id: "imp-2", state: "FAILED" },
  ]);
  assert.equal(steadyIdle.finished, false);

  // Experiments polling
  const makeTrial = (state: string, run_id: string | null, run_state: string | null) => ({
    id: "t1",
    index: 0,
    state,
    parameters: {},
    run_id,
    run_state,
    execution_state: null,
    numerical_state: null,
    physical_review: null,
    evaluations: [],
  });

  assert.equal(isExperimentActive(null), false);
  assert.equal(isExperimentActive(undefined), false);
  assert.equal(isExperimentActive({ state: "FROZEN", trials: [makeTrial("PLANNED", null, null)] }), false);
  assert.equal(isExperimentActive({ state: "BLOCKED", trials: [makeTrial("BLOCKED", null, null)] }), false);
  assert.equal(isExperimentActive({ state: "RUNNING", trials: [] }), true);
  assert.equal(isExperimentActive({ state: "RUNNING", trials: [makeTrial("QUEUED", "r1", null)] }), true);
  assert.equal(isExperimentActive({ state: "RUNNING", trials: [makeTrial("QUEUED", "r1", "RUNNING")] }), true);
  assert.equal(
    isExperimentActive({
      state: "RUNNING",
      trials: [makeTrial("QUEUED", "r1", "COMPLETED"), makeTrial("BLOCKED", null, null)],
    }),
    false,
  );
  assert.equal(
    isExperimentActive({
      state: "FROZEN",
      trials: [makeTrial("QUEUED", "r1", "QUEUED")],
    }),
    true,
  );

  assert.equal(experimentsRefetchInterval(undefined), false);
  assert.equal(experimentsRefetchInterval([]), false);
  assert.equal(
    experimentsRefetchInterval([
      { state: "FROZEN", trials: [makeTrial("PLANNED", null, null)] },
      { state: "RUNNING", trials: [makeTrial("QUEUED", "r1", "COMPLETED")] },
    ]),
    false,
  );
  assert.equal(
    experimentsRefetchInterval([
      { state: "FROZEN", trials: [makeTrial("PLANNED", null, null)] },
      { state: "RUNNING", trials: [makeTrial("QUEUED", "r2", "RUNNING")] },
    ]),
    6_000,
  );

  assert.equal(experimentDetailRefetchInterval(null), false);
  assert.equal(experimentDetailRefetchInterval({ state: "FROZEN", trials: [] }), false);
  assert.equal(
    experimentDetailRefetchInterval({ state: "RUNNING", trials: [makeTrial("QUEUED", "r1", "COMPLETED")] }),
    false,
  );
  assert.equal(
    experimentDetailRefetchInterval({ state: "RUNNING", trials: [makeTrial("QUEUED", "r1", "QUEUED")] }),
    5_000,
  );
});

/* -------------------------------------------------------- formatDuration.ts */

test("formatDuration formats null, non-finite, negative, second, minute, and hour spans", () => {
  assert.equal(formatDuration(null), "Unavailable");
  assert.equal(formatDuration(undefined), "Unavailable");
  assert.equal(formatDuration(Number.NaN), "Unavailable");
  assert.equal(formatDuration(-5), "0s");
  assert.equal(formatDuration(45.8), "45s");
  assert.equal(formatDuration(125), "2m 5s");
  assert.equal(formatDuration(3665), "1h 1m");
});

/* -------------------------------------------------------- monitorHelpers.ts */

test("monitorHelpers formats labels and merges/retains field monitoring history", () => {
  assert.equal(metricLabel("blocks_in_sweep"), "Blocks in current sweep");
  assert.equal(metricLabel("custom_metric_name"), "custom metric name");

  assert.equal(
    preparationLabel({
      id: "prep",
      label: "Prep",
      state: "running",
      mode: "normal",
      seconds: 1,
      detail: "",
      counters: { preparation_cycles_completed: 2 },
    }),
    "Confirmed preparation cycles · calibration + coarse maps",
  );
  assert.equal(
    preparationLabel({
      id: "field",
      label: "Field",
      state: "running",
      mode: "normal",
      seconds: 1,
      detail: "",
      counters: {},
    }),
    "Latest reported block count · current sweep",
  );
  assert.equal(
    preparationLabel({
      id: "fibres",
      label: "Fibres",
      state: "running",
      mode: "normal",
      seconds: 1,
      detail: "",
      counters: {},
    }),
    "Committed AFV source blocks",
  );
  assert.equal(preparationLabel(undefined), "Latest reported tile count");

  const stages: RunMonitoring["stages"] = [
    { id: "prep", label: "Prep", state: "complete", mode: "reused", seconds: 2, detail: "", counters: {} },
    { id: "field", label: "Field", state: "running", mode: "normal", seconds: 10, detail: "", counters: {} },
    { id: "mesh", label: "Mesh", state: "pending", mode: "normal", seconds: null, detail: "", counters: {} },
  ];
  assert.equal(selectActiveStage(stages, "prep")?.id, "prep");
  assert.equal(selectActiveStage(stages, "")?.id, "field");
  assert.equal(selectActiveStage([stages[0], stages[2]], "")?.id, "mesh");
  assert.equal(selectActiveStage([stages[0]], "")?.id, "prep");
  assert.equal(selectActiveStage(undefined, ""), undefined);

  const baseMonitoring: RunMonitoring = {
    generated_at: 1000,
    attempt_id: "a1",
    activity: "Solving",
    inputs: { lasagna: "local", fibres: "local" },
    timing: { elapsed_seconds: 50, attempt_seconds: 50, queue_seconds: 1, started_at: 900, ended_at: 990 },
    heartbeat: { age_seconds: 1, stale: false },
    last_progress_at: 995,
    resources: {},
    warnings: [],
    diagnostics: [],
    stages: [
      {
        id: "field",
        label: "Field",
        state: "running",
        mode: "normal",
        seconds: 10,
        detail: "",
        counters: {},
        checkpoint: { file: "ckpt.bin", updated_at: 960, verified: true, note: "ok" },
        field_monitor: {
          phase: "solve",
          phases: [],
          last_pair_id: null,
          sweep: 1,
          sweeps: 2,
          blocks_per_sweep: 10,
          latest_solver: {},
          verification: { global_converged: null, residual_l2: null, rhs_l2: null },
          rate_per_second: null,
          eta_seconds: null,
          last_progress_at: null,
          updated_at: null,
          result: {
            execution_finished: true,
            global_converged: true,
            ready: true,
            completed_sweeps: 2,
            sweep_budget: 2,
            completed_solves: 20,
            blocks_per_sweep: 10,
            specs: [],
          },
          sweep_history: {
            checkpoint_sha256: "sha1",
            sweep_budget: 2,
            blocks_per_sweep: 10,
            completed_sweeps: 1,
            omitted_sweeps: 0,
            rows: [
              {
                sweep: 1,
                cores: 10,
                max_core_update: 0.05,
                verification: {
                  relative_residual: 1e-4,
                  residual_l2: 1e-3,
                  rhs_l2: 10,
                  rtol: 1e-5,
                  global_converged: false,
                  checkpoint_sha256: "sha1",
                  sweep_budget: 2,
                  attempt_id: "a1",
                  attempt_no: 1,
                  observed_at: 990,
                },
              },
            ],
          },
        },
      },
    ],
  };

  assert.equal(computeSinceSweepSeconds(baseMonitoring, baseMonitoring.stages[0], true, 1020), 60);
  assert.equal(computeSinceSweepSeconds(baseMonitoring, baseMonitoring.stages[0], false, 1020), 30);
  assert.equal(
    computeSinceSweepSeconds(baseMonitoring, { ...baseMonitoring.stages[0], progress_inherited: true }, true, 1020),
    null,
  );

  // Merge retains finished result and missing sweep_history on transient poll drop.
  const nextMissing: RunMonitoring = structuredClone(baseMonitoring);
  nextMissing.generated_at = 1005;
  nextMissing.stages[0].field_monitor!.result = null;
  nextMissing.stages[0].field_monitor!.sweep_history = null;
  const mergedMissing = mergeRunMonitoring(baseMonitoring, nextMissing);
  assert.equal(mergedMissing.stages[0].field_monitor?.result_retained, true);
  assert.equal(mergedMissing.stages[0].field_monitor?.history_retained_at, 1000);
  assert.equal(mergedMissing.stages[0].field_monitor?.sweep_history?.rows.length, 1);

  // Merge restores missing per-row max_core_update / verification when checkpoint matches.
  const nextPartialRows: RunMonitoring = structuredClone(baseMonitoring);
  nextPartialRows.stages[0].field_monitor!.sweep_history!.rows = [
    { sweep: 1, cores: 10, max_core_update: null, verification: null },
    { sweep: 2, cores: 10, max_core_update: 0.01, verification: null },
  ];
  const mergedRows = mergeRunMonitoring(baseMonitoring, nextPartialRows);
  assert.equal(mergedRows.stages[0].field_monitor?.sweep_history?.rows[0].max_core_update, 0.05);
  assert.equal(mergedRows.stages[0].field_monitor?.sweep_history?.rows[0].verification?.relative_residual, 1e-4);
  assert.equal(mergedRows.stages[0].field_monitor?.sweep_history?.rows[1].max_core_update, 0.01);

  // Different attempt_id skips merge completely.
  const otherAttempt: RunMonitoring = structuredClone(baseMonitoring);
  otherAttempt.attempt_id = "a2";
  otherAttempt.stages[0].field_monitor!.result = null;
  const unmerged = mergeRunMonitoring(baseMonitoring, otherAttempt);
  assert.equal(unmerged.stages[0].field_monitor?.result, null);
});

/* --------------------------------------------------- nativeMonitorHelpers.ts */

test("nativeMonitorHelpers extracts progress, ETA, tones, terminal flags, and spans", () => {
  assert.equal(extractLatestNativeProgress(undefined), null);
  assert.equal(extractLatestNativeProgress([]), null);
  assert.equal(extractLatestNativeProgress([{ event: "run.start", seq: 0 } as never]), null);
  assert.deepEqual(
    extractLatestNativeProgress([
      { event: "progress", seq: 0, stage: "field", done: 1, total: 4, elapsed_s: 10 } as never,
      { event: "log", seq: 1 } as never,
      { event: "progress", seq: 2, stage: "mesh", done: 5, total: 4, elapsed_s: 20 } as never,
    ]),
    { stage: "mesh", done: 5, total: 4, percent: 100, elapsedSeconds: 20, etaSeconds: null },
  );
  assert.deepEqual(
    extractLatestNativeProgress([
      { event: "progress", seq: 0, stage: "mesh", done: 2, total: 8, elapsed_s: 10 } as never,
    ]),
    { stage: "mesh", done: 2, total: 8, percent: 25, elapsedSeconds: 10, etaSeconds: 30 },
  );

  assert.equal(isNativeTerminal("SUCCEEDED"), true);
  assert.equal(isNativeTerminal("FAILED"), true);
  assert.equal(isNativeTerminal("PAUSED"), false);
  assert.equal(isNativeTerminal("RUNNING"), false);
  assert.equal(isNativeActiveStatus("QUEUED"), true);
  assert.equal(isNativeActiveStatus("RUNNING"), true);
  assert.equal(isNativeActiveStatus("STOP_REQUESTED"), true);
  assert.equal(isNativeActiveStatus("SUCCEEDED"), false);
  assert.equal(isNativeActiveStatus("PAUSED"), false);
  assert.equal(nativeStatusTone("SUCCEEDED"), "good");
  assert.equal(nativeStatusTone("QUEUED"), "info");
  assert.equal(nativeStatusTone("RUNNING"), "info");
  assert.equal(nativeStatusTone("STOP_REQUESTED"), "info");
  assert.equal(nativeStatusTone("PAUSED"), "warn");
  assert.equal(nativeStatusTone("STOPPED"), "warn");
  assert.equal(nativeStatusTone("CANCELLED"), "warn");
  assert.equal(nativeStatusTone("FAILED"), "bad");
  assert.equal(nativeStatusTone("REJECTED"), "bad");
  assert.equal(nativeStatusTone("RECONCILIATION_REQUIRED"), "bad");
  assert.equal(nativeStatusTone("AUDIT_FAILED"), "bad");
  assert.equal(nativeStatusTone("INVALID_RECEIPT"), "bad");
  assert.equal(nativeStatusTone("UNKNOWN"), "neutral");
});

/* ------------------------------------------- buildNativeExtractionSubmission */

test("buildNativeExtractionSubmission builds run, sheets, and extract-sheet payloads with pin checks", () => {
  const geom = {
    frame: "test/frame",
    voxel_um: 8.64,
    origin_xyz: [0, 0, 0],
    spacing_xyz: [8.64, 8.64, 8.64],
    shape_zyx: [8, 8, 8],
    sheet_step: 1,
  };
  const assetSrc = {
    id: "asset:rev1",
    name: "Field",
    kind: "npy" as const,
    available: true,
    reason: null,
    diagnostic: false,
    geometry: geom,
    shape_zyx: [8, 8, 8],
  };
  const engineSrc = { ...assetSrc, id: `engine:${"a".repeat(32)}/field.npy` };
  const zarrSrc = { ...assetSrc, id: "asset:z1", kind: "zarr" as const, url: "https://example.org/field.zarr" };

  const meshOnly = buildNativeExtractionSubmission({
    source: assetSrc,
    geometry: geom,
    levels: [3.5],
    extractor: "surface-nets",
    chain: false,
    sheetLock: false,
    flattening: "slim",
    pitchUm: 19.2,
  });
  assert.equal(meshOnly.operation, "run");
  assert.equal(meshOnly.until, "mesh");
  assert.deepEqual(meshOnly.inputs, { "field.npy": "rev1" });

  const fromEngine = buildNativeExtractionSubmission({
    source: engineSrc,
    geometry: geom,
    levels: [3.5],
    extractor: "tetra",
    chain: true,
    sheetLock: false,
    flattening: "cuda-slim",
    pitchUm: 12.5,
    ctRevisionId: "ct1",
    cudssAuthorized: true,
    cudssSha256: "c".repeat(64),
  });
  assert.equal(fromEngine.operation, "run");
  assert.equal(fromEngine.until, undefined);
  assert.deepEqual(fromEngine.inputs, { "field.npy": `engine:${"a".repeat(32)}/field.npy`, "ct.npy": "ct1" });
  assert.equal((fromEngine.recipe.surface as Record<string, unknown>).cudss, "c".repeat(64));

  assert.throws(
    () =>
      buildNativeExtractionSubmission({
        source: assetSrc,
        geometry: geom,
        levels: [3.5],
        extractor: "surface-nets",
        chain: true,
        sheetLock: false,
        flattening: "cuda-slim",
        pitchUm: 19.2,
      }),
    /CUDA SLIM is not authorized/,
  );

  assert.throws(
    () =>
      buildNativeExtractionSubmission({
        source: assetSrc,
        geometry: geom,
        levels: [1, 2],
        extractor: "surface-nets",
        chain: false,
        sheetLock: false,
        flattening: "slim",
        pitchUm: 19.2,
      }),
    (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.match(error.message, /enabling flattening and selecting a CT volume/i);
      assert.match(error.message, /single W level/i);
      assert.doesNotMatch(error.message, /sheet-lock/i);
      return true;
    },
  );
  assert.throws(
    () =>
      buildNativeExtractionSubmission({
        source: assetSrc,
        geometry: geom,
        levels: [1, 2],
        extractor: "surface-nets",
        chain: true,
        sheetLock: false,
        flattening: "slim",
        pitchUm: 19.2,
      }),
    /CT volume/,
  );
  const sheets = buildNativeExtractionSubmission({
    source: assetSrc,
    geometry: geom,
    levels: [2, 1],
    extractor: "surface-nets",
    chain: true,
    sheetLock: false,
    flattening: "fibre-slim",
    pitchUm: 19.2,
    ctRevisionId: "ct1",
    surfaceCudaAuthorized: true,
    surfaceCudaSha256: "d".repeat(64),
  });
  assert.equal(sheets.operation, "sheets");
  assert.deepEqual((sheets.recipe.surface as Record<string, unknown>).levels, [1, 2]);
  assert.equal((sheets.recipe.surface as Record<string, unknown>).surface_cuda, "d".repeat(64));

  assert.throws(
    () =>
      buildNativeExtractionSubmission({
        source: assetSrc,
        geometry: geom,
        levels: [1, 2],
        extractor: "surface-nets",
        chain: false,
        sheetLock: true,
        flattening: "fibre-slim",
        pitchUm: 19.2,
      }),
    /Multi-level extract-sheet requires turn/,
  );
  assert.throws(
    () =>
      buildNativeExtractionSubmission({
        source: assetSrc,
        geometry: geom,
        levels: [1],
        extractor: "surface-nets",
        chain: false,
        sheetLock: true,
        flattening: "slim",
        pitchUm: 19.2,
      }),
    /extract-sheet supports fibre-slim only/,
  );
  const locked = buildNativeExtractionSubmission({
    source: assetSrc,
    geometry: geom,
    levels: [1],
    extractor: "surface-nets",
    chain: false,
    sheetLock: true,
    flattening: "fibre-slim",
    pitchUm: 19.2,
    surfaceCudaAuthorized: true,
    surfaceCudaSha256: "d".repeat(64),
  });
  assert.equal(locked.operation, "extract-sheet");
  assert.equal(locked.recipe.flattening, "fibre-slim");
  assert.equal(locked.recipe.surface_cuda, "d".repeat(64));
  assert.throws(
    () =>
      buildNativeExtractionSubmission({
        source: { ...zarrSrc, url: null },
        geometry: geom,
        levels: [1],
        extractor: "surface-nets",
        chain: false,
        sheetLock: true,
        flattening: "fibre-slim",
        pitchUm: 19.2,
        onlineFetchAuthorized: true,
      }),
    /URL descriptor/,
  );
  assert.throws(
    () =>
      buildNativeExtractionSubmission({
        source: zarrSrc,
        geometry: geom,
        levels: [1],
        extractor: "surface-nets",
        chain: false,
        sheetLock: true,
        flattening: "fibre-slim",
        pitchUm: 19.2,
        onlineFetchAuthorized: false,
      }),
    /online fetch authorization/,
  );
  const streamed = buildNativeExtractionSubmission({
    source: zarrSrc,
    geometry: geom,
    levels: [1],
    extractor: "surface-nets",
    chain: false,
    sheetLock: false,
    flattening: "fibre-slim",
    pitchUm: 19.2,
    onlineFetchAuthorized: true,
    surfaceCudaAuthorized: true,
    surfaceCudaSha256: "d".repeat(64),
  });
  assert.equal(streamed.operation, "extract-sheet");
  assert.equal(streamed.recipe.flattening, "fibre-slim");
  assert.equal(streamed.recipe.surface_cuda, "d".repeat(64));
  assert.deepEqual(streamed.recipe.field, {
    url: "https://example.org/field.zarr",
    cache_dir: "zarr-cache",
    online: true,
  });
});
