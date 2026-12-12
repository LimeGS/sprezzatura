import { expect, test, type Page } from "@playwright/test";
import type { InputCoverage } from "../src/api/types";
import * as preview from "../src/scanPreview";
import { assets, installReferenceApi, reuseObservations } from "./fixtures/reference-ui";

const coverage: InputCoverage = {
  status: "known",
  regions: [[4000, 6000, 0, 8352, 0, 8352]],
  errors: [],
  inputs: [
    { parameter: "fibres", revision_id: "revision-0", name: "Fibres", regions: [[0, 6000, 0, 8352, 0, 8352]] },
    {
      parameter: "lasagna_input",
      revision_id: "revision-1",
      name: "Lasagna",
      regions: [
        [4000, 8000, 0, 8352, 0, 8352],
        [10000, 11000, 0, 8352, 0, 8352],
      ],
    },
  ],
};

async function selectPair(page: Page) {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/simple");
  await page.getByLabel(/^CT source/).selectOption("p:PHerc0175A:20250521115057");
  await reuseObservations(page, { lasagna: true, afv: true });
  await page.getByLabel(/^AFV/).selectOption("revision-0");
  await page.getByLabel(/^Lasagna input/).selectOption("revision-1");
  await expect(page.getByLabel("Scroll 3D preview", { exact: true })).toHaveAttribute("data-ready", "true");
}

async function colors(page: Page) {
  return page.getByLabel("Scroll 3D preview", { exact: true }).evaluate((node) => {
    const canvas = node as HTMLCanvasElement;
    const { data } = canvas.getContext("2d")!.getImageData(0, 0, canvas.width, canvas.height);
    const found = { fibres: false, lasagna: false, both: false, gray: false };
    for (let i = 0; i < data.length; i += 4) {
      const [r, g, b] = [data[i], data[i + 1], data[i + 2]];
      if (b > g && g > r * 2) found.fibres = true;
      if (r > g && g > b * 1.5) found.lasagna = true;
      if (b > r && r > g * 1.15) found.both = true;
      if (r > 50 && r < 245 && r === g && g === b) found.gray = true;
    }
    return found;
  });
}

test("point classification uses native ZYX ratios, exclusive edges and box unions", () => {
  // Missing/wrong coordinate mapping must fail independently of canvas projection.
  const positions = new Float32Array([
    2,
    3,
    4, // native XYZ 8,9,8: lower edges included, both
    3,
    3,
    4, // native X=12: fibre upper edge excluded
    2,
    4,
    4, // native Y=12: excluded from both
    2,
    3,
    5, // native Z=10: excluded from both
    6,
    3,
    4, // gap between fibre boxes
    8,
    3,
    4, // second fibre box
  ]);
  const result = preview.classifyCoverage(
    { positions, intensities: new Uint8Array(6), count: 6 },
    [2, 3, 4],
    [
      {
        parameter: "fibres",
        revision_id: "f",
        name: "F",
        regions: [
          [8, 10, 9, 12, 8, 12],
          [8, 10, 9, 12, 32, 36],
        ],
      },
      { parameter: "lasagna_input", revision_id: "l", name: "L", regions: [[8, 10, 9, 12, 8, 16]] },
    ],
  );
  expect([...result]).toEqual([3, 2, 0, 0, 0, 1]);
});

test("selected coverage colors rotate with the scroll and toggle independently", async ({ page }) => {
  await installReferenceApi(page, "full");
  await page.route("**/input-coverage", (route) => route.fulfill({ json: coverage }));
  await selectPair(page);
  await expect.poll(() => colors(page)).toEqual({ fibres: true, lasagna: true, both: true, gray: true });
  const canvas = page.getByLabel("Scroll 3D preview", { exact: true });
  const image = () => canvas.evaluate((node) => (node as HTMLCanvasElement).toDataURL());
  const before = await image();
  await page.getByRole("button", { name: "Resume rotation", exact: true }).click();
  await expect.poll(image).not.toBe(before);
  await page.getByRole("button", { name: "Pause rotation", exact: true }).click();
  await expect.poll(() => colors(page)).toEqual({ fibres: true, lasagna: true, both: true, gray: true });
  await page.getByRole("checkbox", { name: "Fibres coverage", exact: true }).uncheck();
  await expect.poll(() => colors(page)).toEqual({ fibres: false, lasagna: true, both: false, gray: true });
  await page.getByRole("checkbox", { name: "Lasagna coverage", exact: true }).uncheck();
  await expect.poll(() => colors(page)).toEqual({ fibres: false, lasagna: false, both: false, gray: true });
  await page.getByRole("checkbox", { name: "Fibres coverage", exact: true }).check();
  await expect.poll(() => colors(page)).toEqual({ fibres: true, lasagna: false, both: false, gray: true });
  await expect(page.getByLabel("Z start", { exact: true })).toHaveValue("4000");
});

test("disjoint coverage stays visible and missing declarations are unavailable", async ({ page }) => {
  await installReferenceApi(page, "full");
  let response: InputCoverage = {
    ...coverage,
    status: "incompatible",
    regions: [],
    inputs: [coverage.inputs[0], { ...coverage.inputs[1], regions: [[8000, 9000, 0, 8352, 0, 8352]] }],
  };
  await page.route("**/input-coverage", (route) => route.fulfill({ json: response }));
  await selectPair(page);
  await expect.poll(() => colors(page)).toEqual({ fibres: true, lasagna: true, both: false, gray: true });
  response = {
    ...response,
    status: "unknown",
    inputs: [
      { ...coverage.inputs[0], regions: undefined },
      { ...coverage.inputs[1], regions: [] },
    ],
  };
  // A new selection forces a fresh request rather than reusing query cache.
  await page.getByRole("radiogroup", { name: "Fibres (AFV)" }).getByText("Infer from CT").click();
  await expect(page.getByText("Fibres coverage unavailable", { exact: true })).toBeVisible();
  await expect(page.getByText("Lasagna: no declared coverage", { exact: true })).toBeVisible();
  await expect.poll(() => colors(page)).toEqual({ fibres: false, lasagna: false, both: false, gray: true });
});

test("asset changes clear stale colors during pending and failed coverage requests", async ({ page }) => {
  await installReferenceApi(page, "full");
  await page.route("**/resources?*", (route) =>
    route.fulfill({
      json: {
        resources: [
          ...assets,
          { ...assets[0], id: "other-afv", latest_revision_id: "other-revision", name: "Other fibres" },
        ],
        next_cursor: null,
      },
    }),
  );
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/input-coverage", async (route) => {
    if (route.request().postDataJSON().input_revisions.fibres === "other-revision") {
      await gate;
      return route.fulfill({ status: 422, json: { error: { code: "UNAVAILABLE", message: "Coverage unavailable" } } });
    }
    return route.fulfill({ json: coverage });
  });
  await selectPair(page);
  await expect.poll(() => colors(page)).toMatchObject({ both: true });
  await page.getByLabel(/^AFV/).selectOption("other-revision");
  try {
    await expect.poll(() => colors(page)).toEqual({ fibres: false, lasagna: false, both: false, gray: true });
  } finally {
    release();
  }
  await expect(page.getByRole("button", { name: "Retry", exact: true })).toBeVisible();
  await expect.poll(() => colors(page)).toEqual({ fibres: false, lasagna: false, both: false, gray: true });
});
