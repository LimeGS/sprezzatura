import test from "node:test";
import assert from "node:assert/strict";
import { act } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { ApiError } from "../src/api/client";
import type { Project } from "../src/api/types";
import { ErrorNotice, InlineNotice, Loading, ProjectProvider } from "../src/ui";
import { EngineScreen } from "../src/screens/Engine";
import { ExplorerScreen } from "../src/screens/Explorer";
import { MeshExtractorScreen } from "../src/screens/MeshExtractor";
import { ResourcesScreen, shouldAnnounceUploadProgress } from "../src/screens/Resources";
import { RunScreen } from "../src/screens/Run";
import { installBrowserEnv, makeQueryClient, mountWithQuery, renderWithQuery, stubFetch } from "./test_env";

const PROJECT: Project = {
  id: "proj-a11y",
  slug: "proj-a11y",
  name: "Accessibility Test Project",
  description: null,
  created_by: "dev",
  created_at: "2026-01-01",
  role: "admin",
};

interface TestNode {
  tagName?: string;
  childNodes?: TestNode[];
  textContent?: string;
  getAttribute?: (name: string) => string | null;
  [key: string]: unknown;
}

function collectNodes(root: TestNode, predicate: (node: TestNode) => boolean, result: TestNode[] = []): TestNode[] {
  if (predicate(root)) result.push(root);
  for (const child of root.childNodes ?? []) {
    collectNodes(child, predicate, result);
  }
  return result;
}

function getReactProps(node: TestNode): Record<string, unknown> {
  const key = Object.keys(node).find((k) => k.startsWith("__reactProps$"));
  return key ? ((node[key] as Record<string, unknown>) ?? {}) : {};
}

test("Loading exposes polite live region attributes and hides decorative pulsing dot", () => {
  const html = renderToStaticMarkup(<Loading label="Loading runs" />);
  assert.ok(html.includes('role="status"'));
  assert.ok(html.includes('aria-live="polite"'));
  assert.ok(html.includes('aria-atomic="true"'));
  assert.ok(html.includes('aria-hidden="true"'));
  assert.ok(html.includes("Loading runs…"));
});

test("ErrorNotice exposes assertive alert role and aria-atomic=true", () => {
  const html = renderToStaticMarkup(<ErrorNotice error={new ApiError(500, "INTERNAL", "Server failed")} />);
  assert.ok(html.includes('role="alert"'));
  assert.ok(html.includes('aria-atomic="true"'));
  assert.ok(html.includes("INTERNAL"));
});

test("InlineNotice maps status, warning, and error tones to WCAG 4.1.3 ARIA live attributes", () => {
  const statusHtml = renderToStaticMarkup(
    <InlineNotice tone="status" id="notice-status" as="p">
      Action accepted.
    </InlineNotice>,
  );
  assert.ok(statusHtml.includes('<p id="notice-status"'));
  assert.ok(statusHtml.includes('role="status"'));
  assert.ok(statusHtml.includes('aria-live="polite"'));
  assert.ok(statusHtml.includes('aria-atomic="true"'));
  assert.ok(statusHtml.includes("Action accepted."));

  const warnHtml = renderToStaticMarkup(
    <InlineNotice tone="warning" id="notice-warn">
      Preflight warning
    </InlineNotice>,
  );
  assert.ok(warnHtml.includes('id="notice-warn"'));
  assert.ok(warnHtml.includes('role="status"'));
  assert.ok(warnHtml.includes('aria-live="polite"'));
  assert.ok(warnHtml.includes('aria-atomic="true"'));

  const errorHtml = renderToStaticMarkup(
    <InlineNotice tone="error" id="notice-err" actions={<button type="button">Retry</button>}>
      <span>Preview failed</span>
    </InlineNotice>,
  );
  assert.ok(errorHtml.includes('id="notice-err"'));
  assert.ok(errorHtml.includes('role="alert"'));
  assert.ok(errorHtml.includes('aria-live="assertive"'));
  assert.ok(errorHtml.includes('aria-atomic="true"'));
  assert.ok(errorHtml.includes("Preview failed"));
  assert.ok(errorHtml.includes("<button"));
});

test("shouldAnnounceUploadProgress throttles rapid chunk updates while preserving phase transitions", () => {
  assert.equal(shouldAnnounceUploadProgress("Hashing file…", 1000, 900, 1500), true);
  assert.equal(shouldAnnounceUploadProgress("Registering import…", 1000, 900, 1500), true);
  assert.equal(shouldAnnounceUploadProgress("Uploading 8.0 MiB / 64.0 MiB", 1000, 0, 1500), true);
  assert.equal(shouldAnnounceUploadProgress("Uploading 16.0 MiB / 64.0 MiB", 1500, 1000, 1500), false);
  assert.equal(shouldAnnounceUploadProgress("Uploading 24.0 MiB / 64.0 MiB", 2500, 1000, 1500), true);
});

test("ResourcesScreen mounts persistent polite status containers for upload progress and completion messages", () => {
  const env = installBrowserEnv("http://localhost:5173/resources");
  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    client.setQueryData(["capabilities"], { engine: { queue: "local" } });
    client.setQueryData(["resources", PROJECT.id, null, ""], { resources: [], next_cursor: null });
    client.setQueryData(["imports", PROJECT.id], { imports: [] });

    const html = renderWithQuery(
      <ProjectProvider>
        <ResourcesScreen />
      </ProjectProvider>,
      client,
    );
    const statusMatches = html.match(/role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"/g) ?? [];
    assert.ok(statusMatches.length >= 2, `expected persistent status regions, found ${statusMatches.length}`);
  } finally {
    env.restore();
  }
});

test("EngineScreen renders fallback failure guidance inside an alert live region", () => {
  const env = installBrowserEnv("http://localhost:5173/engine?run=eng-fail-1");
  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    client.setQueryData(["engine-capabilities"], {
      available: true,
      operations: [{ id: "flatten", name: "flatten", command: "flatten", inputs: [], resume: false }],
    });
    client.setQueryData(["engine", PROJECT.id, "eng-fail-1"], {
      run_id: "eng-fail-1",
      attempt_id: "att-1",
      command: "flatten",
      operation: "flatten",
      status: "FAILED",
      diagnostic: null,
      binary_sha256: "abc123",
    });

    const html = renderWithQuery(
      <ProjectProvider>
        <EngineScreen />
      </ProjectProvider>,
      client,
    );
    assert.ok(
      html.includes(
        'role="alert" aria-live="assertive" aria-atomic="true" class="text-sm text-amber-200">Check the input revisions and recipe. The worker log contains the diagnostic.</p>',
      ),
    );
  } finally {
    env.restore();
  }
});

test("ExplorerScreen links window coordinate inputs to invalid window alert via aria-invalid and aria-describedby", async () => {
  const env = installBrowserEnv("http://localhost:5173/explorer?artifact=art-1");
  const fetchStub = stubFetch(() => new Response("{}", { status: 200 }));
  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    client.setQueryData(["resources", PROJECT.id], { resources: [] });
    client.setQueryData(["artifacts", PROJECT.id], { artifacts: [] });
    client.setQueryData(["array-info", PROJECT.id, "artifact:art-1", "0"], {
      level: "0",
      levels: ["0"],
      shape_zyx: [10, 64, 64],
      chunks_zyx: [1, 32, 32],
      dtype: "uint8",
    });

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <ExplorerScreen />
      </ProjectProvider>,
      client,
    );
    try {
      const root = mounted.container as unknown as TestNode;
      const numberInputs = collectNodes(
        root,
        (n) => n.tagName === "INPUT" && (n.getAttribute?.("type") === "number" || n.type === "number"),
      );
      assert.ok(numberInputs.length >= 5, `expected index + 4 window coordinate inputs, got ${numberInputs.length}`);

      const coordInputs = numberInputs.slice(1, 5);
      assert.equal(coordInputs[0].getAttribute?.("aria-invalid"), "false");
      assert.equal(coordInputs[0].getAttribute?.("aria-describedby"), null);

      const onChange = getReactProps(coordInputs[0]).onChange as
        ((event: { target: { value: string } }) => void) | undefined;
      assert.ok(typeof onChange === "function", "expected onChange handler on row0 input");

      await act(async () => {
        onChange?.({ target: { value: "999" } });
      });

      const alerts = collectNodes(root, (n) => n.getAttribute?.("id") === "explorer-window-error");
      assert.equal(alerts.length, 1, "expected #explorer-window-error alert to render");
      assert.equal(alerts[0].getAttribute?.("role"), "alert");
      assert.equal(alerts[0].getAttribute?.("aria-live"), "assertive");
      assert.equal(alerts[0].getAttribute?.("aria-atomic"), "true");

      const updatedInputs = collectNodes(
        root,
        (n) => n.tagName === "INPUT" && (n.getAttribute?.("type") === "number" || n.type === "number"),
      ).slice(1, 5);
      for (const coordInput of updatedInputs) {
        assert.equal(coordInput.getAttribute?.("aria-invalid"), "true");
        assert.equal(coordInput.getAttribute?.("aria-describedby"), "explorer-window-error");
      }
    } finally {
      await mounted.unmount();
    }
  } finally {
    fetchStub.restore();
    env.restore();
  }
});

test("RunScreen renders invalid sweeps alert and avoids duplicate role=alert wrappers", () => {
  const env = installBrowserEnv("http://localhost:5173/runs/run-1");
  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    client.setQueryData(["runs", PROJECT.id, "", ""], { runs: [], total: 0, next_cursor: null });
    client.setQueryData(["run", PROJECT.id, "run-1"], {
      id: "run-1",
      project_id: PROJECT.id,
      plan_id: "plan-1",
      name: "Field run",
      state: "COMPLETED",
      execution_state: "COMPLETED",
      numerical_state: "UNCONVERGED",
      publication_state: "UNPUBLISHED",
      physical_review: "UNREVIEWED",
      revision: 1,
      allowed_actions: ["resume"],
      operation_id: "field",
      recipe_id: "field",
      recipe_revision_id: "rev-0123456789ab",
      contract_digest: "0123456789abcdef0123456789abcdef",
      request_digest: "fedcba9876543210fedcba9876543210",
      parameters: {},
      inputs: {},
      created_by: "dev",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:01:00Z",
      attempts: [
        {
          id: "att-1",
          attempt_number: 1,
          state: "COMPLETED",
          started_at: "2026-01-01T00:00:00Z",
          finished_at: "2026-01-01T00:01:00Z",
          exit_code: 0,
        },
      ],
      actions: [],
      artifacts: [],
      continue_field: { available: true, max_total: 100, default_additional: 100 },
      field_result: {
        attempt_id: "att-1",
        converged: false,
        completed_sweeps: 100,
        sweep_budget: 100,
      },
    });
    client.setQueryData(["run-state", PROJECT.id, "run-1"], {
      state: "COMPLETED",
      execution_state: "COMPLETED",
      numerical_state: "UNCONVERGED",
      publication_state: "UNPUBLISHED",
      physical_review: "UNREVIEWED",
      revision: 1,
      allowed_actions: ["resume"],
    });
    client.setQueryData(["run-events", PROJECT.id, "run-1"], { run_id: "run-1", events: [] });
    client.setQueryData(["run-logs", PROJECT.id, "run-1", "both", ""], {
      stream: "both",
      data: "",
      offset: 0,
      next_offset: 0,
      updated_at: 1_700_000_000,
    });
    client.setQueryData(["run-artifacts", PROJECT.id, "run-1"], { artifacts: [] });
    client.setQueryData(["run-monitoring", PROJECT.id, "run-1", ""], {
      attempt_id: "att-1",
      historical: false,
      generated_at: Date.now() / 1000,
      activity: "Completed",
      inputs: { lasagna: "local", fibres: "local" },
      timing: { started_at: null, ended_at: null, elapsed_seconds: 10, attempt_seconds: 10, queue_seconds: 1 },
      heartbeat: { age_seconds: 1, stale: false },
      last_progress_at: Date.now() / 1000,
      resources: {},
      warnings: [],
      diagnostics: [],
      stages: [
        {
          id: "field",
          label: "Field",
          state: "complete",
          counters: {},
          timing: { started_at: null, last_heartbeat_at: null },
          field_monitor: {
            phase: "done",
            result_retained: false,
            phases: [],
            steps: [],
            sweeps: [],
            result: {
              execution_finished: true,
              converged: false,
              completed_sweeps: 100,
              sweep_budget: 100,
              continuation: { available: true, max_total: 100 },
            },
          },
        },
      ],
    });

    const html = renderWithQuery(
      <ProjectProvider>
        <RunScreen runId="run-1" />
      </ProjectProvider>,
      client,
    );
    assert.ok(
      html.includes(
        'role="alert" aria-live="assertive" aria-atomic="true" class="text-sm text-amber-200">Enter a positive whole number within the sweep limit.</p>',
      ),
    );
    assert.ok(!html.includes('<div role="alert"><div role="alert"'));
  } finally {
    env.restore();
  }
});

test("MeshExtractorScreen renders levelError inside an alert live region when raw phi list is invalid", async () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  const fetchStub = stubFetch(() => new Response("{}", { status: 200 }));
  try {
    const client = makeQueryClient();
    client.setQueryData(["projects", "dev"], { projects: [PROJECT] });
    client.setQueryData(["mesh-sources", PROJECT.id], {
      pages: [{ sources: [], next_cursor: null }],
      pageParams: [null],
    });
    client.setQueryData(["mesh-extractor-ct", PROJECT.id], { resources: [] });

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <MeshExtractorScreen />
      </ProjectProvider>,
      client,
    );
    try {
      const root = mounted.container as unknown as TestNode;
      const selects = collectNodes(root, (n) => n.tagName === "SELECT");
      const modeSelect = selects.find((s) => s.getAttribute?.("aria-label") === "Level mode");
      if (modeSelect) {
        const onModeChange = getReactProps(modeSelect).onChange as
          ((e: { target: { value: string } }) => void) | undefined;
        await act(async () => {
          onModeChange?.({ target: { value: "list" } });
        });
        const listInputs = collectNodes(
          root,
          (n) => n.tagName === "INPUT" && n.getAttribute?.("aria-label") === "Raw phi levels",
        );
        assert.equal(listInputs.length, 1);
        const onListChange = getReactProps(listInputs[0]).onChange as
          ((e: { target: { value: string } }) => void) | undefined;
        await act(async () => {
          onListChange?.({ target: { value: "not-a-number" } });
        });
        const alerts = collectNodes(root, (n) => n.getAttribute?.("role") === "alert");
        assert.ok(alerts.length >= 1, "expected levelError alert to render");
        assert.equal(alerts[0].getAttribute?.("aria-live"), "assertive");
        assert.equal(alerts[0].getAttribute?.("aria-atomic"), "true");
      }
    } finally {
      await mounted.unmount();
    }
  } finally {
    fetchStub.restore();
    env.restore();
  }
});
