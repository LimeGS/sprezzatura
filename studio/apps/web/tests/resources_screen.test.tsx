import test from "node:test";
import assert from "node:assert/strict";
import {
  ALL_ASSETS_TAB,
  ASSET_TABS,
  countResourcesByTab,
  isMetadataDirty,
  matchesResourceQuery,
  normalizeTagsInput,
  resourceHandoffActions,
} from "../src/screens/resourceHelpers";

const sampleResources = [
  { id: "ct-1", name: "Scroll 1 CT Volume", kind: "ct", component_kind: "ct", tags: ["scroll-1", "scan"] },
  { id: "afv-1", name: "Scroll 1 Fibers AFV", kind: "fibres_afv", component_kind: "fibres_afv", tags: ["scroll-1"] },
  { id: "mesh-1", name: "Scroll 1 Surface Mesh", kind: "mesh", component_kind: "mesh", tags: ["scroll-1", "surface"] },
  {
    id: "field-1",
    name: "Scroll 1 Winding Field",
    kind: "field_array",
    component_kind: "field_array",
    tags: ["scroll-1"],
  },
  { id: "lasagna-1", name: "Scroll 2 Lasagna", kind: "receipt", component_kind: "lasagna", tags: ["scroll-2"] },
  { id: "sheet-1", name: "Flattened sheet", kind: "tifxyz_tiff", component_kind: "tifxyz_tiff", tags: [] },
];

test("ASSET_TABS starts with the All tab", () => {
  assert.deepEqual(ASSET_TABS[0], [ALL_ASSETS_TAB, "All"]);
  assert.equal(ASSET_TABS.length, 9);
});

test("matchesResourceQuery and countResourcesByTab compute live cross-kind counts", () => {
  const scroll1 = sampleResources.filter((r) => matchesResourceQuery(r, "scroll-1"));
  assert.equal(scroll1.length, 4);
  const counts = countResourcesByTab(scroll1);
  assert.equal(counts[ALL_ASSETS_TAB], 4);
  assert.equal(counts.ct, 1);
  assert.equal(counts.fibres_afv, 1);
  assert.equal(counts.mesh, 1);
  assert.equal(counts.field_array, 1);
  assert.equal(counts.lasagna, 0);
  assert.equal(counts.tifxyz_tiff, 0);
});

test("resourceHandoffActions returns kind-aware downstream links", () => {
  assert.deepEqual(resourceHandoffActions(sampleResources[0]), [
    { label: "Open in Explorer", to: "/explorer?resource=ct-1", primary: true },
  ]);
  assert.deepEqual(resourceHandoffActions(sampleResources[3]), [
    { label: "Open in Explorer", to: "/explorer?resource=field-1", primary: true },
  ]);
  assert.deepEqual(resourceHandoffActions(sampleResources[2]), [
    { label: "Open in Mesh flattener", to: "/mesh-flattener?resource=mesh-1", primary: true },
    { label: "Open in Mesh viewer", to: "/viewer", primary: false },
  ]);
  assert.deepEqual(resourceHandoffActions(sampleResources[1]), [
    { label: "Open in Engine", to: "/engine", primary: true },
  ]);
  assert.deepEqual(resourceHandoffActions(sampleResources[4]), [
    { label: "Open in Engine", to: "/engine", primary: true },
  ]);
  assert.deepEqual(resourceHandoffActions(sampleResources[5]), []);
});

test("isMetadataDirty tracks normalized name and tag changes", () => {
  const detail = { name: "Scroll 1 Surface Mesh", tags: ["scroll-1", "surface", "mesh"] };
  assert.equal(isMetadataDirty(detail, "Scroll 1 Surface Mesh", "scroll-1, surface, mesh"), false);
  assert.equal(isMetadataDirty(detail, "  Scroll 1 Surface Mesh  ", "scroll-1,  surface , mesh ,"), false);
  assert.equal(isMetadataDirty(detail, "Scroll 1 Mesh v2", "scroll-1, surface, mesh"), true);
  assert.equal(isMetadataDirty(detail, "Scroll 1 Surface Mesh", "scroll-1, surface"), true);
  assert.equal(isMetadataDirty(detail, "Scroll 1 Surface Mesh", "scroll-1, mesh, surface"), true);
  assert.deepEqual(normalizeTagsInput("  a, , b ,c "), ["a", "b", "c"]);
});
