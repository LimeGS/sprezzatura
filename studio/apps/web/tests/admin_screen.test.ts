import test from "node:test";
import assert from "node:assert/strict";
import {
  bookmarkHref,
  buildBookmarkOptions,
  defaultAdminTab,
  deriveHostPlatform,
  filterBookmarkOptions,
  resolveAdminTab,
  visibleAdminTabs,
} from "../src/screens/adminHelpers";
import type { Artifact, Resource, Run } from "../src/api/types";

test("visibleAdminTabs gates admin-only tabs by role", () => {
  const adminTabs = visibleAdminTabs(true).map((tab) => tab.id);
  const nonAdminTabs = visibleAdminTabs(false).map((tab) => tab.id);
  assert.deepEqual(adminTabs, ["runtimes", "storage", "bookmarks", "registry", "audit"]);
  assert.deepEqual(nonAdminTabs, ["storage", "bookmarks"]);
});

test("resolveAdminTab defaults by role and rejects disallowed or invalid tabs", () => {
  assert.equal(defaultAdminTab(true), "runtimes");
  assert.equal(defaultAdminTab(false), "storage");

  assert.equal(resolveAdminTab(null, true), "runtimes");
  assert.equal(resolveAdminTab("bookmarks", true), "bookmarks");
  assert.equal(resolveAdminTab("audit", true), "audit");
  assert.equal(resolveAdminTab("unknown", true), "runtimes");

  assert.equal(resolveAdminTab(null, false), "storage");
  assert.equal(resolveAdminTab("bookmarks", false), "bookmarks");
  assert.equal(resolveAdminTab("runtimes", false), "storage");
  assert.equal(resolveAdminTab("registry", false), "storage");
  assert.equal(resolveAdminTab("audit", false), "storage");
});

test("deriveHostPlatform detects OS from capabilities and falls back to linux", () => {
  assert.equal(deriveHostPlatform(undefined), "linux");
  assert.equal(deriveHostPlatform({}), "linux");
  assert.equal(deriveHostPlatform({ platform: "Darwin" }), "darwin");
  assert.equal(deriveHostPlatform({ runtime: { system: "Linux" } }), "linux");
  assert.equal(deriveHostPlatform({ engine: { platform: "win32" } }), "windows");
  assert.equal(
    deriveHostPlatform({
      accelerators: { cpu: { note: "CPU path on x86_64/Linux; timing qualification pending." } },
    }),
    "linux",
  );
  assert.equal(
    deriveHostPlatform({
      accelerators: { cpu: { note: "CPU path on arm64/Darwin; timing qualification pending." } },
    }),
    "darwin",
  );
});

test("buildBookmarkOptions and filterBookmarkOptions support resources, runs, and artifacts", () => {
  const resources = [
    {
      id: "res-1",
      project_id: "proj-1",
      name: "Scroll 1 mesh v3",
      kind: "mesh",
      status: "AVAILABLE",
      tags: ["scroll-1"],
      created_by: "elena",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      latest_revision_id: "rev-1",
      latest_revision_no: 1,
      verification_scope: null,
    },
  ] as Resource[];

  const runs = [
    {
      id: "run-1",
      project_id: "proj-1",
      name: "Baseline field solve",
      operation_id: "wf.run",
      state: "COMPLETED",
    },
  ] as Run[];

  const artifacts = [
    {
      id: "art-1",
      project_id: "proj-1",
      run_id: "run-1",
      run_name: "Baseline field solve",
      kind: "tifxyz_tiff",
      relative_path: "sheets/sheet-a4.tif",
    },
  ] as Artifact[];

  const resourceOpts = buildBookmarkOptions("resource", { resources });
  assert.equal(resourceOpts.length, 1);
  assert.equal(resourceOpts[0].label, "Scroll 1 mesh v3 — mesh");
  assert.equal(filterBookmarkOptions(resourceOpts, "scroll 1").length, 1);
  assert.equal(filterBookmarkOptions(resourceOpts, "missing").length, 0);

  const runOpts = buildBookmarkOptions("run", { runs });
  assert.equal(runOpts[0].label, "Baseline field solve — wf.run");
  assert.equal(filterBookmarkOptions(runOpts, "baseline").length, 1);

  const artifactOpts = buildBookmarkOptions("artifact", { artifacts });
  assert.equal(artifactOpts[0].label, "sheets/sheet-a4.tif — Baseline field solve · tifxyz_tiff");
  assert.equal(filterBookmarkOptions(artifactOpts, "sheet-a4").length, 1);
});

test("bookmarkHref deep-links resources to /resources?resource=<id>", () => {
  assert.equal(bookmarkHref({ target_type: "resource", target_id: "res-123" }), "/resources?resource=res-123");
  assert.equal(bookmarkHref({ target_type: "run", target_id: "run-456" }), "/runs/run-456");
  assert.equal(bookmarkHref({ target_type: "artifact", target_id: "art-789" }), "/explorer?artifact=art-789");
});
