import { crosses } from "../crossing.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import { catalog, stageOf, stages } from "../catalog.mjs";
import { rank } from "../search.mjs";
const docs = [
  { source: "README.md", url: "", title: "Home" },
  { source: "pipeline/field.md", url: "pipeline/field/", title: "Field" },
];
const nav = [{ Manual: ["README.md", { Pipeline: ["pipeline/field.md"] }] }];
test("Fumadocs preserves nested URLs and page order", () => {
  const { pages } = catalog(docs, nav);
  assert.deepEqual(
    pages.map((p) => p.url),
    ["", "pipeline/field/"],
  );
  assert.deepEqual(pages[1].trail, ["Manual", "Pipeline"]);
  assert.equal(pages[1].stage, "field");
  assert.equal(stageOf("science/field/"), null);
  assert.equal(Object.keys(stages).length, 9);
});
test("missing references, duplicate pages and omitted articles stop publication", () => {
  for (const broken of [["absent.md"], ["README.md", "README.md"], ["README.md"]])
    assert.throws(() => catalog(docs, broken));
});
test("search matches code and prose, and orders exact titles first", () => {
  const items = [
    ["home/", "Intro", "Start", "Example of mesh.obj"],
    ["mesh/", "Mesh.obj", "API", "Read UV charts"],
  ];
  assert.equal(rank(items, "mesh.obj")[0].url, "mesh/");
  assert.equal(rank(items, "uv mesh")[0].url, "mesh/");
  assert.deepEqual(rank(items, "absent"), []);
});

test("a node at the requested level belongs to the low side of the edge", () => {
  for (const [a, b, hit] of [
    [0, 1, true],
    [-1, 0, false],
    [0, 0, false],
    [-1, 1, true],
  ]) {
    assert.equal(crosses(a, b, 0), hit);
    assert.equal(crosses(b, a, 0), hit);
  }
});
