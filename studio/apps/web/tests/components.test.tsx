import test from "node:test";
import assert from "node:assert/strict";
import { renderToStaticMarkup } from "react-dom/server";
import { ApiError } from "../src/api/client";
import type { Attempt, FieldMonitor, MeshMonitor, Project, RunMonitoring } from "../src/api/types";
import { Badge as ShadcnBadge } from "../src/components/ui/badge";
import { Button as ShadcnButton } from "../src/components/ui/button";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "../src/components/ui/card";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "../src/components/ui/collapsible";
import { Input as ShadcnInput } from "../src/components/ui/input";
import { NativeSelect, NativeSelectOptGroup, NativeSelectOption } from "../src/components/ui/native-select";
import { RadioGroup, RadioGroupItem } from "../src/components/ui/radio-group";
import {
  Sheet,
  SheetClose,
  SheetContent,
  SheetDescription,
  SheetFooter,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "../src/components/ui/sheet";
import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableFooter,
  TableHead,
  TableHeader,
  TableRow,
} from "../src/components/ui/table";
import { Textarea as ShadcnTextarea } from "../src/components/ui/textarea";
import { Toggle } from "../src/components/ui/toggle";
import { ToggleGroup, ToggleGroupItem } from "../src/components/ui/toggle-group";
import {
  Badge,
  Button,
  Empty,
  ErrorNotice,
  Field,
  formatBytes,
  formatDate,
  Input,
  KeyValue,
  Loading,
  PageHeader,
  Panel,
  pretty,
  ProjectProvider,
  Select,
  setStudioView,
  Shell,
  Stat,
  stateTone,
  Textarea,
  useProject,
  useStudioView,
} from "../src/ui";
import { RuntimeProgress } from "../src/components/RuntimeProgress";
import { LasagnaProgress } from "../src/components/LasagnaProgress";
import { FibreProgress } from "../src/components/FibreProgress";
import { MeshProgress } from "../src/components/MeshProgress";
import { ResumeActivity } from "../src/components/ResumeActivity";
import {
  FieldActivity,
  FieldProgress,
  FieldResources,
  FieldSweepHistory,
  SchwarzProgress,
} from "../src/components/FieldProgress";
import { RunMonitor } from "../src/components/RunMonitor";
import { NativeRunMonitor } from "../src/components/NativeRunMonitor";
import { installBrowserEnv, makeQueryClient, renderWithQuery } from "./test_env";

/* ----------------------------------------------------- src/components/ui/* */

test("shadcn UI primitives render all exported slots and variants", () => {
  const html = renderToStaticMarkup(
    <div>
      <ShadcnBadge variant="secondary">Tag</ShadcnBadge>
      <ShadcnBadge asChild variant="outline">
        <a href="/x">LinkTag</a>
      </ShadcnBadge>
      <ShadcnButton variant="destructive" size="sm">
        Delete
      </ShadcnButton>
      <ShadcnButton asChild size="lg">
        <a href="/go">Go</a>
      </ShadcnButton>
      <Card>
        <CardHeader>
          <CardTitle>Card title</CardTitle>
          <CardDescription>Card desc</CardDescription>
          <CardAction>Act</CardAction>
        </CardHeader>
        <CardContent>Body</CardContent>
        <CardFooter>Foot</CardFooter>
      </Card>
      <Collapsible defaultOpen>
        <CollapsibleTrigger>Toggle</CollapsibleTrigger>
        <CollapsibleContent>Hidden content</CollapsibleContent>
      </Collapsible>
      <ShadcnInput type="text" defaultValue="abc" />
      <ShadcnTextarea defaultValue="notes" />
      <NativeSelect defaultValue="a">
        <NativeSelectOptGroup label="Group">
          <NativeSelectOption value="a">Alpha</NativeSelectOption>
        </NativeSelectOptGroup>
      </NativeSelect>
      <RadioGroup defaultValue="one">
        <RadioGroupItem value="one" />
      </RadioGroup>
      <Table>
        <TableCaption>Caption</TableCaption>
        <TableHeader>
          <TableRow>
            <TableHead>Col</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          <TableRow>
            <TableCell>Val</TableCell>
          </TableRow>
        </TableBody>
        <TableFooter>
          <TableRow>
            <TableCell>Total</TableCell>
          </TableRow>
        </TableFooter>
      </Table>
      <Toggle variant="outline" size="sm">
        Pin
      </Toggle>
      <ToggleGroup type="single" variant="outline" size="sm" spacing={2} value="a">
        <ToggleGroupItem value="a">A</ToggleGroupItem>
        <ToggleGroupItem value="b" variant="default" size="lg">
          B
        </ToggleGroupItem>
      </ToggleGroup>
      {(["right", "left", "top", "bottom"] as const).map((side) => (
        <Sheet key={side} open>
          <SheetTrigger>Open {side}</SheetTrigger>
          <SheetContent side={side} showCloseButton={side !== "bottom"}>
            <SheetHeader>
              <SheetTitle>Title {side}</SheetTitle>
              <SheetDescription>Desc</SheetDescription>
            </SheetHeader>
            <SheetFooter>
              <SheetClose>Close</SheetClose>
            </SheetFooter>
          </SheetContent>
        </Sheet>
      ))}
      <Sheet open>
        <SheetHeader>
          <SheetTitle>Direct title</SheetTitle>
          <SheetDescription>Direct desc</SheetDescription>
        </SheetHeader>
        <SheetFooter>
          <SheetClose>Direct close</SheetClose>
        </SheetFooter>
      </Sheet>
    </div>,
  );
  assert.ok(html.includes('data-slot="badge"'));
  assert.ok(html.includes('data-slot="button"'));
  assert.ok(html.includes('data-slot="card-footer"'));
  assert.ok(html.includes('data-slot="collapsible-content"'));
  assert.ok(html.includes('data-slot="native-select-optgroup"'));
  assert.ok(html.includes('data-slot="radio-group-item"'));
  assert.ok(html.includes('data-slot="table-caption"'));
  assert.ok(html.includes('data-slot="toggle-group-item"'));
  assert.ok(html.includes('data-slot="sheet-trigger"'));
});

/* --------------------------------------------------------------- src/ui.tsx */

test("ui.tsx pure helpers format bytes, dates, JSON, tones, and studio view", () => {
  assert.equal(stateTone("completed"), "good");
  assert.equal(stateTone("RUNNING"), "warn");
  assert.equal(stateTone("FAILED"), "bad");
  assert.equal(stateTone("SOMETHING_ELSE"), "neutral");
  assert.equal(stateTone(null), "neutral");
  assert.equal(stateTone(undefined), "neutral");

  assert.equal(formatBytes(null), "—");
  assert.equal(formatBytes(undefined), "—");
  assert.equal(formatBytes(512), "512 B");
  assert.equal(formatBytes(1536), "1.50 KiB");
  assert.equal(formatBytes(15 * 1024), "15.0 KiB");
  assert.equal(formatBytes(2.5 * 1024 * 1024), "2.50 MiB");
  assert.equal(formatBytes(12 * 1024 * 1024 * 1024), "12.0 GiB");
  assert.equal(formatBytes(3 * 1024 ** 4), "3.00 TiB");

  assert.equal(formatDate(null), "—");
  assert.equal(formatDate(undefined), "—");
  assert.equal(formatDate("not-a-date"), "not-a-date");
  assert.match(formatDate("2026-06-15T12:30:00Z"), /2026/);
  assert.match(formatDate("2026-06-15T12:30:00"), /2026/);
  assert.match(formatDate("2026-06-15T12:30:00+02:00"), /2026/);

  assert.equal(pretty({ a: 1 }), '{\n  "a": 1\n}');

  const env = installBrowserEnv("http://localhost:5173/");
  try {
    function ViewProbe() {
      return <span>{useStudioView()}</span>;
    }
    assert.ok(renderToStaticMarkup(<ViewProbe />).includes("simple"));
    setStudioView("expert");
    assert.ok(renderToStaticMarkup(<ViewProbe />).includes("expert"));
    setStudioView("simple");
    assert.ok(renderToStaticMarkup(<ViewProbe />).includes("simple"));
  } finally {
    env.restore();
  }
});

/* ----------------------------------------------------- NativeRunMonitor.tsx */

test("NativeRunMonitor renders loading, active progress, stop action, and succeeded details", () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  try {
    const loadingHtml = renderWithQuery(
      <NativeRunMonitor projectId="p1" runId="r1" title="Native job" />,
      makeQueryClient(),
    );
    assert.ok(loadingHtml.includes("Loading native run status"));

    const activeQc = makeQueryClient();
    activeQc.setQueryData(["engine", "p1", "r1"], {
      run_id: "r1",
      attempt_id: "a1",
      operation: "run",
      command: "run",
      status: "RUNNING",
      binary_sha256: "b".repeat(64),
      cuda_sha256: "c".repeat(64),
      surface_cuda_sha256: "d".repeat(64),
      cudss_sha256: "e".repeat(64),
      products: {},
      diagnostic: { field: "solver", hint: "Check residual" },
    });
    activeQc.setQueryData(["engine-runtime"], {
      operations: [{ invocation: "run", resume: true }],
    });
    activeQc.setQueryData(["engine-report", "p1", "r1", "a1"], {
      terminal: false,
      elapsed_s: 120,
      stages: ["field", "mesh"],
      warnings: ["slow"],
      errors: [],
    });
    activeQc.setQueryData(["engine-events-monitor", "p1", "r1", "a1"], {
      terminal: false,
      events: [{ event: "progress", seq: 1, stage: "mesh", done: 3, total: 10, elapsed_s: 30 }],
    });
    const activeHtml = renderWithQuery(<NativeRunMonitor projectId="p1" runId="r1" title="Extraction job" />, activeQc);
    assert.ok(activeHtml.includes("Extraction job"));
    assert.ok(activeHtml.includes("RUNNING"));
    assert.ok(activeHtml.includes("Request stop"));
    assert.ok(activeHtml.includes("1 warnings"));
    assert.ok(activeHtml.includes("3 / 10"));
    assert.ok(activeHtml.includes("About 1m 10s remaining"));
    assert.ok(activeHtml.includes("Check residual"));
    assert.ok(activeHtml.includes("CUDA field plugin SHA-256"));
    assert.ok(activeHtml.includes("GPU surface plugin SHA-256"));
    assert.ok(activeHtml.includes("cuDSS plugin SHA-256"));

    const okQc = makeQueryClient();
    okQc.setQueryData(["engine", "p1", "r2"], {
      run_id: "r2",
      attempt_id: "a2",
      operation: "run",
      command: "run",
      status: "SUCCEEDED",
      binary_sha256: "b".repeat(64),
      products: {},
      result: { last_stage: "flatten" },
    });
    okQc.setQueryData(["engine-report", "p1", "r2", "a2"], {
      terminal: true,
      elapsed_s: 45,
      stages: ["mesh", "flatten"],
      warnings: [],
      errors: [],
    });
    const okHtml = renderWithQuery(<NativeRunMonitor projectId="p1" runId="r2" title="Flattening job" />, okQc);
    assert.ok(okHtml.includes("SUCCEEDED"));
    assert.ok(okHtml.includes("Verified result JSON"));
    assert.ok(okHtml.includes("flatten"));
    assert.ok(!okHtml.includes("Request stop"));
  } finally {
    env.restore();
  }
});

test("ui.tsx components, ProjectProvider, useProject, and Shell render across modes", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  try {
    const primitives = renderToStaticMarkup(
      <div>
        <Badge tone="good" title="ok">
          Ready
        </Badge>
        <Badge tone="bad">Err</Badge>
        <Button variant="primary" size="sm">
          Run
        </Button>
        <Button variant="danger" size="md">
          Stop
        </Button>
        <Input placeholder="name" />
        <Select defaultValue="1">
          <option value="1">One</option>
        </Select>
        <Textarea rows={2} />
        <Field label="Field A" hint="Helpful" error="Required">
          <Input />
        </Field>
        <Panel title="Panel Title" icon={<span>*</span>} actions={<Button>Act</Button>}>
          Panel body
        </Panel>
        <Panel>Headerless panel</Panel>
        <PageHeader eyebrow="Eyebrow" title="Page" description="Desc" actions={<Button>New</Button>} />
        <Stat label="Good" value={10} detail="ok" tone="good" icon={<span>!</span>} />
        <Stat label="Warn" value={2} tone="warn" />
        <Stat label="Bad" value={1} tone="bad" />
        <Stat label="Neutral" value={0} />
        <Empty title="Nothing here">Try adding an item.</Empty>
        <Loading label="Fetching" />
        <ErrorNotice error={new ApiError(400, "BAD_REQ", "Bad request", { a: 1 })} onRetry={() => {}} />
        <ErrorNotice error={new Error("Plain failure")} />
        <ErrorNotice error="String failure" />
        <KeyValue rows={[["Key", "Value"]]} />
      </div>,
    );
    assert.ok(primitives.includes("Panel Title"));
    assert.ok(primitives.includes("BAD_REQ"));
    assert.ok(primitives.includes("Plain failure"));
    assert.ok(primitives.includes("String failure"));
    assert.ok(primitives.includes("Retry"));

    // useProject throws outside ProjectProvider
    function BadConsumer() {
      useProject();
      return null;
    }
    assert.throws(() => renderToStaticMarkup(<BadConsumer />), /inside ProjectProvider/);

    // ProjectProvider states: pending, error, empty, selected, fallback
    const pendingHtml = renderWithQuery(<ProjectProvider>child</ProjectProvider>);
    assert.ok(pendingHtml.includes("Opening project"));

    const errQc = makeQueryClient();
    await errQc
      .fetchQuery({ queryKey: ["projects", "dev"], queryFn: () => Promise.reject(new Error("API down")) })
      .catch(() => {});
    assert.ok(renderWithQuery(<ProjectProvider>child</ProjectProvider>, errQc).includes("API down"));

    const emptyQc = makeQueryClient();
    emptyQc.setQueryData(["projects", "dev"], { projects: [] });
    assert.ok(renderWithQuery(<ProjectProvider>child</ProjectProvider>, emptyQc).includes("No project is available"));

    const projects: Project[] = [
      {
        id: "p1",
        slug: "p1",
        name: "First",
        description: null,
        created_by: "u",
        created_at: "2026-01-01",
        role: "viewer",
      },
      {
        id: "p2",
        slug: "p2",
        name: "Second",
        description: null,
        created_by: "u",
        created_at: "2026-01-01",
        role: "admin",
      },
    ];
    const okQc = makeQueryClient();
    okQc.setQueryData(["projects", "dev"], { projects });
    function Consumer() {
      const { project, role } = useProject();
      return (
        <p>
          {project.name}:{role}
        </p>
      );
    }
    env.localStorage.setItem("studio.project", "p2");
    assert.ok(
      renderWithQuery(
        <ProjectProvider>
          <Consumer />
        </ProjectProvider>,
        okQc,
      ).includes("Second:admin"),
    );

    env.localStorage.setItem("studio.project", "nonexistent");
    assert.ok(
      renderWithQuery(
        <ProjectProvider>
          <Consumer />
        </ProjectProvider>,
        okQc,
      ).includes("First:viewer"),
    );

    // Shell across simple/expert views, VITE_NATIVE_ENGINE 0/1, and various routes
    env.env.VITE_NATIVE_ENGINE = "1";
    env.setUrl("http://localhost:5173/");
    setStudioView("simple");
    const nativeSimple = renderToStaticMarkup(<Shell>content</Shell>);
    assert.ok(nativeSimple.includes("C++ engine"));
    assert.ok(nativeSimple.includes("Mesh extractor"));
    assert.ok(nativeSimple.includes("Mesh flattener"));
    assert.ok(!nativeSimple.includes("WF Builder"));

    env.env.VITE_NATIVE_ENGINE = "0";
    env.setUrl("http://localhost:5173/");
    const legacySimple = renderToStaticMarkup(<Shell>content</Shell>);
    assert.ok(legacySimple.includes("WF Builder"));
    assert.ok(!legacySimple.includes("C++ engine"));

    setStudioView("expert");
    env.setUrl("http://localhost:5173/runs/run-123");
    const runDetail = renderToStaticMarkup(<Shell>content</Shell>);
    assert.ok(runDetail.includes("Run detail"));
    assert.ok(runDetail.includes("Catalog"));

    env.setUrl("http://localhost:5173/unlisted");
    assert.ok(renderToStaticMarkup(<Shell>content</Shell>).includes(">Studio<"));
  } finally {
    env.restore();
  }
});

/* ----------------------------------------------------- NativeRunMonitor.tsx */

test("NativeRunMonitor renders loading, active progress, stop action, and succeeded details", () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  try {
    const loadingHtml = renderWithQuery(
      <NativeRunMonitor projectId="p1" runId="r1" title="Native job" />,
      makeQueryClient(),
    );
    assert.ok(loadingHtml.includes("Loading native run status"));

    const activeQc = makeQueryClient();
    activeQc.setQueryData(["engine", "p1", "r1"], {
      run_id: "r1",
      attempt_id: "a1",
      operation: "run",
      command: "run",
      status: "RUNNING",
      binary_sha256: "b".repeat(64),
      cuda_sha256: "c".repeat(64),
      surface_cuda_sha256: "d".repeat(64),
      cudss_sha256: "e".repeat(64),
      products: {},
      diagnostic: { field: "solver", hint: "Check residual" },
    });
    activeQc.setQueryData(["engine-runtime"], {
      operations: [{ invocation: "run", resume: true }],
    });
    activeQc.setQueryData(["engine-report", "p1", "r1", "a1"], {
      terminal: false,
      elapsed_s: 120,
      stages: ["field", "mesh"],
      warnings: ["slow"],
      errors: [],
    });
    activeQc.setQueryData(["engine-events-monitor", "p1", "r1", "a1"], {
      terminal: false,
      events: [{ event: "progress", seq: 1, stage: "mesh", done: 3, total: 10, elapsed_s: 30 }],
    });
    const activeHtml = renderWithQuery(<NativeRunMonitor projectId="p1" runId="r1" title="Extraction job" />, activeQc);
    assert.ok(activeHtml.includes("Extraction job"));
    assert.ok(activeHtml.includes("RUNNING"));
    assert.ok(activeHtml.includes("Request stop"));
    assert.ok(activeHtml.includes("1 warnings"));
    assert.ok(activeHtml.includes("3 / 10"));
    assert.ok(activeHtml.includes("About 1m 10s remaining"));
    assert.ok(activeHtml.includes("Check residual"));
    assert.ok(activeHtml.includes("CUDA field plugin SHA-256"));
    assert.ok(activeHtml.includes("GPU surface plugin SHA-256"));
    assert.ok(activeHtml.includes("cuDSS plugin SHA-256"));

    const okQc = makeQueryClient();
    okQc.setQueryData(["engine", "p1", "r2"], {
      run_id: "r2",
      attempt_id: "a2",
      operation: "run",
      command: "run",
      status: "SUCCEEDED",
      binary_sha256: "b".repeat(64),
      products: {},
      result: { last_stage: "flatten" },
    });
    okQc.setQueryData(["engine-report", "p1", "r2", "a2"], {
      terminal: true,
      elapsed_s: 45,
      stages: ["mesh", "flatten"],
      warnings: [],
      errors: [],
    });
    const okHtml = renderWithQuery(<NativeRunMonitor projectId="p1" runId="r2" title="Flattening job" />, okQc);
    assert.ok(okHtml.includes("SUCCEEDED"));
    assert.ok(okHtml.includes("Verified result JSON"));
    assert.ok(okHtml.includes("flatten"));
    assert.ok(!okHtml.includes("Request stop"));
  } finally {
    env.restore();
  }
});

/* ----------------------------------------------------- Progress components */

test("RuntimeProgress renders null when missing and covers known, zero, and indeterminate totals", () => {
  const baseStage: RunMonitoring["stages"][number] = {
    id: "prepare",
    label: "Prepare",
    state: "running",
    mode: "normal",
    seconds: 120,
    detail: "",
    counters: {},
  };
  assert.equal(renderToStaticMarkup(<RuntimeProgress stage={baseStage} />), "");

  const known = renderToStaticMarkup(
    <RuntimeProgress
      stage={{
        ...baseStage,
        progress: {
          phase: "tiles",
          completed: 25,
          total: 100,
          unit: "tiles",
          elapsed_seconds: 185,
          rate_per_second: 1.5,
          eta_seconds: 50,
          counters: { inherited: 5, rechecked: 4, new: 16, in_flight: 2 },
        },
      }}
    />,
  );
  assert.ok(known.includes("25%"));
  assert.ok(known.includes("75 remaining"));
  assert.ok(known.includes("Retained: 5"));
  assert.ok(known.includes("Uncommitted: 2"));
  assert.ok(known.includes("3 min"));

  const zero = renderToStaticMarkup(
    <RuntimeProgress
      stage={{
        ...baseStage,
        progress: {
          phase: "verify",
          completed: 0,
          total: 0,
          unit: null,
          elapsed_seconds: 0,
          rate_per_second: null,
          eta_seconds: null,
          counters: {},
        },
      }}
    />,
  );
  assert.ok(zero.includes("No work in this phase"));
  assert.ok(zero.includes("work units"));

  const unknown = renderToStaticMarkup(
    <RuntimeProgress
      stage={{
        ...baseStage,
        progress: {
          phase: "scan",
          completed: 3,
          total: null,
          unit: "blocks",
          elapsed_seconds: 60,
          rate_per_second: null,
          eta_seconds: null,
          counters: {},
        },
      }}
    />,
  );
  assert.ok(unknown.includes("Indeterminate"));
  assert.ok(unknown.includes("unknown"));
});

test("LasagnaProgress parses batch logs, resets across batches, computes ETA, and renders stage states", () => {
  assert.equal(renderToStaticMarkup(<LasagnaProgress text="" running={false} />), "");

  const logText = [
    "[prepare] Lasagna grad_mag: chunks 5/10, reading 1; elapsed=4.0s",
    "[prepare] Lasagna grad_mag: completed 10 chunk reads in 8.0s",
    // Batch reset when same channel restarts after done
    "[prepare] Lasagna grad_mag: chunks 2/20, reading 1; elapsed=2.0s",
    "[prepare] Lasagna grad_mag: completed 18 chunk reads in 12.0s",
    // Invalid total/processed ignored
    "[prepare] Lasagna nx: chunks 25/20, reading 1; elapsed=1.0s",
    "[prepare] Lasagna nx: chunks 10/20, reading 1; elapsed=10.0s",
    // Channel order restart triggers batch reset if ny goes back to grad_mag; keep nx active to test ETA
    "irrelevant line",
  ].join("\n");

  const activeHtml = renderToStaticMarkup(
    <LasagnaProgress
      text={logText}
      running
      preparation={{
        id: "prepare",
        label: "Prepare",
        state: "running",
        mode: "normal",
        seconds: 30,
        detail: "",
        progress_inherited: true,
        counters: {
          calibration_cycles_completed: 1,
          calibration_complete: 0,
          exact_calibration: 1,
          preparation_cycles_min: 3,
          preparation_cycles_max: 6,
          preparation_cycles_completed: 1,
          coarse_tiles_total: 4,
        },
      }}
    />,
  );
  assert.ok(activeHtml.includes("Exact calibration"));
  assert.ok(activeHtml.includes("Cycle 2"));
  assert.ok(activeHtml.includes("Previous checkpoint"));
  assert.ok(activeHtml.includes("50%"));
  assert.ok(activeHtml.includes("18 reads · 2 skipped"));
  assert.ok(activeHtml.includes("Channel ETA"));
  assert.ok(activeHtml.includes("Pending"));
  assert.ok(activeHtml.includes("2–5 cycles remaining"));

  const completeHtml = renderToStaticMarkup(
    <LasagnaProgress
      text="[prepare] Lasagna cos: completed 5 chunk reads in 2.0s"
      running={false}
      preparation={{
        id: "prepare",
        label: "Prepare",
        state: "complete",
        mode: "normal",
        seconds: 60,
        detail: "",
        counters: {
          calibration_cycles_completed: 2,
          calibration_complete: 1,
          preparation_cycles_min: 5,
          preparation_cycles_max: 5,
          preparation_cycles_completed: 5,
        },
      }}
    />,
  );
  assert.ok(completeHtml.includes("Preparation complete"));
  assert.ok(completeHtml.includes("Cycle complete"));
  assert.ok(completeHtml.includes("5 / 5 cycles"));
  assert.ok(completeHtml.includes("Complete"));

  // Coarse mapping & no channel activity
  const coarseHtml = renderToStaticMarkup(
    <LasagnaProgress
      text=""
      running
      preparation={{
        id: "prepare",
        label: "Prepare",
        state: "running",
        mode: "normal",
        seconds: 10,
        detail: "",
        counters: { calibration_cycles_completed: 2, calibration_complete: 1 },
      }}
    />,
  );
  assert.ok(coarseHtml.includes("Coarse mapping"));
  assert.ok(coarseHtml.includes("No channel activity reported"));
});

test("FibreProgress renders generated mode and all imported AFV validation phases", () => {
  const generated = renderToStaticMarkup(
    <FibreProgress
      stage={{
        id: "fibres",
        label: "Fibres",
        state: "running",
        mode: "generated",
        seconds: 5,
        detail: "Tracing fibres",
        counters: {},
      }}
    />,
  );
  assert.ok(generated.includes("Tracing fibres"));

  const midCheck = renderToStaticMarkup(
    <FibreProgress
      stage={{
        id: "fibres",
        label: "Fibres",
        state: "running",
        mode: "imported",
        phase: "Checking support",
        seconds: 15,
        detail: "",
        progress_inherited: true,
        counters: {
          input_validation_complete: 0,
          source_blocks_completed: 25,
          source_blocks_total: 100,
          retained_pieces: 420,
          final_validation_complete: 0,
        },
      }}
    />,
  );
  assert.ok(midCheck.includes("Awaiting validation confirmation"));
  assert.ok(midCheck.includes("25 / 100 blocks"));
  assert.ok(midCheck.includes("25.00%"));
  assert.ok(midCheck.includes("420 supported fragments retained"));
  assert.ok(midCheck.includes("Retained checkpoints"));

  const finalDone = renderToStaticMarkup(
    <FibreProgress
      stage={{
        id: "fibres",
        label: "Fibres",
        state: "complete",
        mode: "imported",
        seconds: 40,
        detail: "",
        counters: {
          input_validation_complete: 1,
          source_blocks_completed: 10,
          source_blocks_total: 10,
          final_validation_complete: 1,
        },
      }}
    />,
  );
  assert.ok(finalDone.includes("100.00%"));
  assert.ok(finalDone.includes("Complete"));

  const unmeasured = renderToStaticMarkup(
    <FibreProgress
      stage={{
        id: "fibres",
        label: "Fibres",
        state: "failed",
        mode: "imported",
        seconds: 4,
        detail: "",
        counters: {},
      }}
    />,
  );
  assert.ok(unmeasured.includes("Counters unavailable"));
  assert.ok(unmeasured.includes("Not confirmed"));

  const finalActiveRunning = renderToStaticMarkup(
    <FibreProgress
      stage={{
        id: "fibres",
        label: "Fibres",
        state: "running",
        mode: "imported",
        seconds: 20,
        detail: "",
        counters: {
          input_validation_complete: 1,
          source_blocks_completed: 10,
          source_blocks_total: 10,
          final_validation_complete: 0,
        },
      }}
    />,
  );
  assert.ok(finalActiveRunning.includes("In progress"));

  const finalActiveStopped = renderToStaticMarkup(
    <FibreProgress
      stage={{
        id: "fibres",
        label: "Fibres",
        state: "interrupted",
        mode: "imported",
        seconds: 20,
        detail: "",
        counters: {
          input_validation_complete: 1,
          source_blocks_completed: 10,
          source_blocks_total: 10,
          final_validation_complete: 0,
        },
      }}
    />,
  );
  assert.ok(finalActiveStopped.includes("Not completed"));
});

test("MeshProgress renders live ETA/rates, level ranges, sheet steps, and finished per-mesh table", () => {
  const liveMesh: MeshMonitor = {
    phase: "Extracting tiles",
    unit: "tiles",
    completed: 3,
    total: 10,
    rate_per_second: 0.5,
    eta_seconds: 125,
    last_progress_at: 1000,
    finished: false,
    sheet_step: 2,
    requested: [
      { phi: 2, w: 1 },
      { phi: 4, w: 2 },
    ],
    levels: null,
  };
  const liveHtml = renderToStaticMarkup(<MeshProgress mesh={liveMesh} live />);
  assert.ok(liveHtml.includes("3 / 10 · 30%"));
  assert.ok(liveHtml.includes("2m 5s remaining"));
  assert.ok(liveHtml.includes("30.0 tiles/min"));
  assert.ok(liveHtml.includes("W 1 … W 2"));
  assert.ok(liveHtml.includes("sheet step 2"));

  const finishedMesh: MeshMonitor = {
    phase: "Complete",
    unit: "tiles",
    completed: 10,
    total: 10,
    rate_per_second: null,
    eta_seconds: 3700,
    last_progress_at: 1000,
    finished: true,
    sheet_step: 1,
    requested: [{ phi: 1.5, w: null }],
    levels: [
      { level: 1.5, faces: 1200, vertices: 650, components: 2, empty: false },
      { level: 2.5, faces: null, vertices: null, components: null, empty: true },
    ],
  };
  const finHtml = renderToStaticMarkup(<MeshProgress mesh={finishedMesh} live={false} />);
  assert.ok(finHtml.includes("1 layer surface"));
  assert.ok(finHtml.includes("φ 1.5"));
  assert.ok(finHtml.includes("Result per mesh · 1 empty"));
  assert.ok(finHtml.includes("1,200"));
  assert.ok(finHtml.includes("Empty"));

  const estimating = renderToStaticMarkup(
    <MeshProgress
      mesh={{ ...liveMesh, completed: null, total: null, eta_seconds: null, rate_per_second: null, requested: [] }}
      live
    />,
  );
  assert.ok(estimating.includes("estimating remaining time"));

  const secondsEta = renderToStaticMarkup(<MeshProgress mesh={{ ...liveMesh, eta_seconds: 42 }} live />);
  assert.ok(secondsEta.includes("42s remaining"));

  const hoursEta = renderToStaticMarkup(<MeshProgress mesh={{ ...liveMesh, eta_seconds: 3720 }} live />);
  assert.ok(hoursEta.includes("1h 2m remaining"));
});

test("ResumeActivity renders fresh, stale, and missing resource/heartbeat telemetry", () => {
  const now = Date.now() / 1000;
  const freshMonitoring: RunMonitoring = {
    generated_at: now - 2,
    attempt_id: "a1",
    activity: "Waiting for resumed runtime",
    inputs: { lasagna: "local", fibres: "local" },
    timing: { elapsed_seconds: 120, attempt_seconds: 65, queue_seconds: 0 },
    heartbeat: { age_seconds: 3, stale: false },
    last_progress_at: null,
    resources: { sampled_at: now - 4, cpu_percent: 125.4, rss_bytes: 2048, read_bytes: 4096, write_bytes: 1024 },
    warnings: [],
    diagnostics: [],
    stages: [],
  };
  const freshHtml = renderToStaticMarkup(<ResumeActivity monitoring={freshMonitoring} />);
  assert.ok(freshHtml.includes("Starting the saved run"));
  assert.ok(freshHtml.includes("125.4%"));
  assert.ok(freshHtml.includes("2.00 KiB"));

  const staleHtml = renderToStaticMarkup(
    <ResumeActivity
      monitoring={{
        ...freshMonitoring,
        generated_at: now - 25,
        timing: { elapsed_seconds: 10, attempt_seconds: null, queue_seconds: null },
        heartbeat: { age_seconds: null, stale: true },
        resources_stale: true,
        resources: {},
      }}
    />,
  );
  assert.ok(staleHtml.includes("Not received"));
  assert.ok(staleHtml.includes("Resource telemetry unavailable"));
  assert.ok(staleHtml.includes("Monitoring update overdue"));
});

/* -------------------------------------------------------- FieldProgress.tsx */

function makeFieldMonitor(overrides: Partial<FieldMonitor> = {}): FieldMonitor {
  return {
    phase: "solve",
    phases: [
      { id: "catalog", label: "Catalog", state: "complete", completed: 10, total: 10, unit: "blocks" },
      { id: "initialization", label: "Init", state: "not_required", completed: 0, total: 0, unit: "blocks" },
      { id: "solve", label: "Solve", state: "running", completed: 15, total: 30, unit: "solves" },
      { id: "verification", label: "Verify", state: "pending", completed: null, total: null, unit: "blocks" },
    ],
    last_pair_id: 42,
    sweep: 2,
    sweeps: 3,
    blocks_per_sweep: 10,
    active_block: 5,
    latest_solver: { iterations: 250, relative_residual: 1e-6 },
    verification: { global_converged: null, residual_l2: 2e-5, rhs_l2: 10 },
    rate_per_second: 0.5,
    eta_seconds: 30,
    last_progress_at: 998,
    updated_at: 999,
    ...overrides,
  };
}

test("FieldResources, SchwarzProgress, FieldSweepHistory, FieldProgress, and FieldActivity cover all phases", () => {
  const base = makeFieldMonitor();
  assert.equal(renderToStaticMarkup(<FieldResources field={base} />), "");
  assert.equal(renderToStaticMarkup(<SchwarzProgress field={base} />), "");

  // FieldResources: disk tier alert + sweep checkpoint pending warning
  const diskRes = renderToStaticMarkup(
    <FieldResources
      field={makeFieldMonitor({
        memory: {
          tier: "disk",
          requested: "auto",
          source: "cgroup",
          checkpoint: "sweep",
          warning: "Field exceeds RAM",
          note: "Using mmap",
          available_bytes: 16e9,
          reserve_bytes: 2e9,
          usable_bytes: 14e9,
          field_bytes: 20e9,
          observation_bytes: 1e9,
          field_cache_bytes: 0,
          observation_cache_bytes: 0,
          observations_cached_fraction: 0.5,
        },
        checkpoint_policy: {
          policy: "sweep",
          running: true,
          pending_chunks: 4,
          flushes: 2,
          chunks: 10,
          bytes: 4096,
          seconds: 5,
          last_s: 1.2,
        },
      })}
    />,
  );
  assert.ok(diskRes.includes("Warning · Field exceeds RAM"));
  assert.ok(diskRes.includes("50%"));
  assert.ok(diskRes.includes("lost on a crash"));
  assert.ok(diskRes.includes("writing now"));

  const ramRes = renderToStaticMarkup(
    <FieldResources
      field={makeFieldMonitor({
        memory: {
          tier: "all",
          requested: null,
          source: null,
          checkpoint: "block",
          warning: "Tight memory",
          note: null,
          available_bytes: null,
          reserve_bytes: null,
          usable_bytes: null,
          field_bytes: null,
          observation_bytes: null,
          field_cache_bytes: null,
          observation_cache_bytes: null,
          observations_cached_fraction: null,
        },
        checkpoint_policy: {
          policy: "block",
          running: false,
          pending_chunks: null,
          flushes: null,
          chunks: null,
          bytes: null,
          seconds: null,
          last_s: null,
        },
      })}
    />,
  );
  assert.ok(ramRes.includes("Field and observations in RAM"));
  assert.ok(ramRes.includes("Tight memory"));
  assert.ok(ramRes.includes("Checkpoint every tile"));

  // SchwarzProgress: with history & coarse-apply mapped to tiles, plus empty history
  const schwarzField = makeFieldMonitor({
    schwarz: {
      coarse_factor: 4,
      step: "coarse-apply",
      coarse: { size: 4096, method: "cg", setup_s: 1.5, solve_s: 0.8, relative_residual: 1e-4 },
      residual_history: [
        { sweep: 1, relative_residual: 1e-2, coarse_s: 0.9 },
        { sweep: 2, relative_residual: 1e-4, coarse_s: 0.8 },
      ],
    },
  });
  const schwarzHtml = renderToStaticMarkup(<SchwarzProgress field={schwarzField} />);
  assert.ok(schwarzHtml.includes("coarse factor 4"));
  assert.ok(schwarzHtml.includes("4,096"));
  assert.ok(schwarzHtml.includes("sweeps 1–2"));

  const schwarzEmpty = renderToStaticMarkup(
    <SchwarzProgress
      field={makeFieldMonitor({
        schwarz: { coarse_factor: 2, step: null, coarse: {}, residual_history: [] },
      })}
    />,
  );
  assert.ok(schwarzEmpty.includes("No per-sweep global residual reported yet"));

  // FieldSweepHistory: unavailable, empty rows, populated rows with schwarz & omitted_sweeps
  assert.ok(renderToStaticMarkup(<FieldSweepHistory field={base} stale={false} />).includes("History unavailable"));
  assert.ok(
    renderToStaticMarkup(
      <FieldSweepHistory
        field={makeFieldMonitor({
          sweep_history: {
            checkpoint_sha256: "abc",
            sweep_budget: 3,
            blocks_per_sweep: 10,
            completed_sweeps: 0,
            omitted_sweeps: 0,
            rows: [],
          },
        })}
        stale={false}
      />,
    ).includes("No completed sweeps recorded"),
  );
  const fullHistory = renderToStaticMarkup(
    <FieldSweepHistory
      field={{
        ...schwarzField,
        history_retained_at: 990,
        sweep_history: {
          checkpoint_sha256: "abc",
          sweep_budget: 5,
          blocks_per_sweep: 10,
          completed_sweeps: 4,
          omitted_sweeps: 2,
          rows: [
            {
              sweep: 1,
              cores: 10,
              max_core_update: 0.1,
              verification: {
                relative_residual: 1e-3,
                residual_l2: 1e-2,
                rhs_l2: 10,
                rtol: 1e-5,
                global_converged: true,
                checkpoint_sha256: "abc",
                sweep_budget: 5,
                attempt_id: "a1",
                attempt_no: 1,
                observed_at: 1700000000,
              },
            },
            { sweep: 2, cores: 10, max_core_update: null, verification: null },
          ],
        },
      }}
      stale
    />,
  );
  assert.ok(fullHistory.includes("Last measured sweep history"));
  assert.ok(fullHistory.includes("Residual at sweep start"));
  assert.ok(fullHistory.includes("2 earlier sweeps omitted"));
  assert.ok(fullHistory.includes("No global verification recorded"));

  // FieldProgress: solve phase (live + fresh + rate)
  const solveHtml = renderToStaticMarkup(
    <FieldProgress field={schwarzField} observedAt={1000} now={1002} live complete={false} />,
  );
  assert.ok(solveHtml.includes("Solve field"));
  assert.ok(solveHtml.includes("50.0%"));
  assert.ok(solveHtml.includes("30 blocks/min"));
  assert.ok(solveHtml.includes("Last pair ID: 42"));
  assert.ok(solveHtml.includes("Active block: 5"));

  // FieldProgress: verification phase (unmeasured counters, live & not-live & interrupted & failed & complete)
  const verifyingField = makeFieldMonitor({
    phase: "verification",
    sweep: 3,
    phases: [
      { id: "catalog", label: "Catalog", state: "complete", completed: 10, total: 10, unit: "blocks" },
      { id: "solve", label: "Solve", state: "complete", completed: 30, total: 30, unit: "solves" },
      { id: "verification", label: "Verify", state: "running", completed: null, total: null, unit: "blocks" },
    ],
    verification: { global_converged: false, residual_l2: 0.05, rhs_l2: 10 },
  });
  const verLive = renderToStaticMarkup(
    <FieldProgress
      field={verifyingField}
      observedAt={1000}
      now={1005}
      live
      complete={false}
      sweepMaxUpdate={0.002}
      sinceSweepSeconds={75}
    />,
  );
  assert.ok(verLive.includes("Verification in progress"));
  assert.ok(verLive.includes("1m 15s"));
  assert.ok(verLive.includes("0.002"));
  assert.ok(verLive.includes("Not ready · global tolerance not reached"));

  const verStale = renderToStaticMarkup(
    <FieldProgress field={verifyingField} observedAt={1000} now={1005} live={false} complete={false} />,
  );
  assert.ok(verStale.includes("Last reported state"));
  assert.ok(verStale.includes("Last reported verification state"));

  for (const state of ["interrupted", "failed", "complete", "pending"] as const) {
    const html = renderToStaticMarkup(
      <FieldProgress
        field={{
          ...verifyingField,
          phases: verifyingField.phases.map((p) => (p.id === "verification" ? { ...p, state } : p)),
        }}
        observedAt={1000}
        now={1005}
        live={false}
        complete={false}
      />,
    );
    assert.ok(html.includes("Check global convergence"));
  }

  // FieldProgress: finished outcome with primary and additional specifications (converged + not converged)
  const outcomeField = makeFieldMonitor({
    phase: "verification",
    verification: { global_converged: true, residual_l2: 1e-8, rhs_l2: 10 },
    result: {
      execution_finished: true,
      global_converged: true,
      ready: true,
      completed_sweeps: 3,
      sweep_budget: 3,
      completed_solves: 30,
      blocks_per_sweep: 10,
      specs: [
        { label: "Execution", value: "Completed" },
        { label: "Grid shape (ZYX)", value: [64, 64, 64] },
        { label: "Stored field payload (bytes)", value: 4096 },
        { label: "Relative residual", value: null },
        { label: "Custom technical metric", value: "extra-1" },
      ],
    },
  });
  const outcomeHtml = renderToStaticMarkup(
    <FieldProgress field={outcomeField} observedAt={1000} now={1005} live={false} complete />,
  );
  assert.ok(outcomeHtml.includes("Completed · converged"));
  assert.ok(outcomeHtml.includes("64 × 64 × 64"));
  assert.ok(outcomeHtml.includes("4.00 KiB · 4,096 bytes"));
  assert.ok(outcomeHtml.includes("Not recorded"));
  assert.ok(outcomeHtml.includes("Additional specifications · 1"));

  // FieldProgress: catalog phase (normal, zero total, indeterminate running) and unknown phase -> null
  const catHtml = renderToStaticMarkup(
    <FieldProgress
      field={makeFieldMonitor({
        phase: "catalog",
        rate_per_second: 0.001,
        phases: [{ id: "catalog", label: "Catalog", state: "running", completed: 4, total: 10, unit: "blocks" }],
      })}
      observedAt={1000}
      now={1002}
      live
      complete={false}
    />,
  );
  assert.ok(catHtml.includes("40.0%"));
  assert.ok(catHtml.includes("1h 40m"));

  const catZero = renderToStaticMarkup(
    <FieldProgress
      field={makeFieldMonitor({
        phase: "catalog",
        rate_per_second: null,
        phases: [{ id: "catalog", label: "Catalog", state: "running", completed: 0, total: 0, unit: "blocks" }],
      })}
      observedAt={1000}
      now={1002}
      live
      complete={false}
    />,
  );
  assert.ok(catZero.includes("No work in this phase"));

  // Indeterminate running catalog + <1 min ETA + unmeasured solve + non-converged outcome + verified-waiting
  const catIndeterminate = renderToStaticMarkup(
    <FieldProgress
      field={makeFieldMonitor({
        phase: "catalog",
        rate_per_second: null,
        verification: { global_converged: true, residual_l2: null, rhs_l2: null },
        phases: [{ id: "catalog", label: "Catalog", state: "running", completed: null, total: null, unit: "blocks" }],
      })}
      observedAt={1000}
      now={1002}
      live
      complete={false}
    />,
  );
  assert.ok(catIndeterminate.includes("No measured total"));
  assert.ok(catIndeterminate.includes("Verified · waiting for field completion"));

  const solveZeroRemaining = renderToStaticMarkup(
    <FieldProgress
      field={makeFieldMonitor({
        phase: "solve",
        sweep: 1,
        sweeps: 1,
        blocks_per_sweep: 10,
        rate_per_second: 1,
        phases: [{ id: "solve", label: "Solve", state: "running", completed: 10, total: 10, unit: "solves" }],
      })}
      observedAt={1000}
      now={1002}
      live
      complete={false}
    />,
  );
  assert.ok(solveZeroRemaining.includes("&lt; 1 min"));

  const solveUnmeasured = renderToStaticMarkup(
    <FieldProgress
      field={makeFieldMonitor({
        phase: "solve",
        sweep: null,
        sweeps: null,
        blocks_per_sweep: null,
        rate_per_second: null,
        phases: [{ id: "solve", label: "Solve", state: "running", completed: null, total: null, unit: "solves" }],
      })}
      observedAt={1000}
      now={1002}
      live
      complete={false}
    />,
  );
  assert.ok(solveUnmeasured.includes("Unmeasured"));
  assert.ok(solveUnmeasured.includes("Measuring speed"));

  const notConvergedOutcome = renderToStaticMarkup(
    <FieldProgress
      field={makeFieldMonitor({
        phase: "verification",
        result: {
          execution_finished: true,
          global_converged: false,
          ready: false,
          completed_sweeps: 2,
          sweep_budget: 2,
          completed_solves: 20,
          blocks_per_sweep: 10,
          specs: [{ label: "Execution", value: "Completed" }],
        },
      })}
      observedAt={1000}
      now={1005}
      live={false}
      complete
    />,
  );
  assert.ok(notConvergedOutcome.includes("Completed · not converged"));
  assert.ok(notConvergedOutcome.includes("not qualified for publication"));

  assert.equal(
    renderToStaticMarkup(
      <FieldProgress
        field={makeFieldMonitor({ phase: "missing" })}
        observedAt={1000}
        now={1002}
        live={false}
        complete={false}
      />,
    ),
    "",
  );

  // FieldActivity
  const actHtml = renderToStaticMarkup(<FieldActivity field={base} observedAt={1700000000} historical />);
  assert.ok(actHtml.includes("Observed field activity · historical"));
  assert.ok(
    renderToStaticMarkup(<FieldActivity field={verifyingField} observedAt={1700000000} />).includes(
      "Observed field activity",
    ),
  );
  assert.ok(
    renderToStaticMarkup(
      <FieldActivity
        field={makeFieldMonitor({ phase: "missing", latest_solver: { iterations: 10 } })}
        observedAt={1700000000}
      />,
    ).includes("Observed field activity"),
  );
});

/* ----------------------------------------------------------- RunMonitor.tsx */

test("RunMonitor renders pending, error, empty, resuming, mesh, runtime, field, and counter stages", async () => {
  const env = installBrowserEnv("http://localhost:5173/");
  const now = Date.now() / 1000;
  const attempts: Attempt[] = [
    {
      id: "a1",
      attempt_no: 1,
      action: "run",
      state: "RUNNING",
      worker_id: "w1",
      runtime_profile_id: null,
      compiled: {
        argv: [],
        env: {},
        output_path: "/out",
        writes: [],
        effective_parameters: {},
        parameter_digest: "d1",
        stable_namespace: "ns",
        notes: [],
      },
      process_identity: {},
      reason: null,
      exit_code: null,
      observation: null,
    },
  ];
  try {
    // Pending
    assert.ok(
      renderWithQuery(
        <RunMonitor projectId="p1" runId="r1" attempts={attempts} attemptId="" onAttempt={() => {}} />,
      ).includes("Loading run monitoring"),
    );

    // Error
    const errQc = makeQueryClient();
    await errQc
      .fetchQuery({
        queryKey: ["run-monitoring", "p1", "r1", ""],
        queryFn: () => Promise.reject(new Error("mon fail")),
      })
      .catch(() => {});
    assert.ok(
      renderWithQuery(
        <RunMonitor projectId="p1" runId="r1" attempts={attempts} attemptId="" onAttempt={() => {}} />,
        errQc,
      ).includes("Refresh monitor"),
    );

    // Empty telemetry (null response)
    const emptyQc = makeQueryClient();
    emptyQc.setQueryData(["run-monitoring", "p1", "r1", ""], null);
    assert.ok(
      renderWithQuery(
        <RunMonitor projectId="p1" runId="r1" attempts={attempts} attemptId="" onAttempt={() => {}} />,
        emptyQc,
      ).includes("Stage telemetry unavailable"),
    );

    // Resuming + quiet + warnings + resources + diagnostics
    const resumingQc = makeQueryClient();
    resumingQc.setQueryData<RunMonitoring>(["run-monitoring", "p1", "r1", ""], {
      generated_at: now - 2,
      attempt_id: "a1",
      activity: "Waiting for resumed runtime",
      inputs: { lasagna: "imported", fibres: "local" },
      timing: { elapsed_seconds: 600, attempt_seconds: 400, queue_seconds: 5, started_at: now - 400 },
      heartbeat: { age_seconds: 2, stale: false },
      last_progress_at: now - 400,
      resources: { sampled_at: now - 5, cpu_percent: 50, rss_bytes: 1024 * 1024, disk_free_bytes: 10e9 },
      warnings: ["No progress metadata update for 6m", "disk cache entry outside its root: /bad"],
      diagnostics: ["GPU telemetry unavailable on host"],
      stages: [
        {
          id: "prepare",
          label: "Prepare",
          state: "complete",
          mode: "reused",
          seconds: 10,
          detail: "reused",
          counters: {},
        },
      ],
    });
    const resumingHtml = renderWithQuery(
      <RunMonitor projectId="p1" runId="r1" attempts={attempts} attemptId="" onAttempt={() => {}} />,
      resumingQc,
    );
    assert.ok(resumingHtml.includes("Resume startup"));
    assert.ok(resumingHtml.includes("No progress update for"));
    assert.ok(resumingHtml.includes("disk cache entry outside its root"));
    assert.ok(resumingHtml.includes("Dismiss saved cache error"));
    assert.ok(resumingHtml.includes("Monitoring limitations · 1"));
    assert.ok(resumingHtml.includes("Lasagna reused from imported input"));

    // Field stage with field_monitor + nonconverged_solves + checkpoint + inherited
    const fieldQc = makeQueryClient();
    fieldQc.setQueryData<RunMonitoring>(["run-monitoring", "p1", "r1", ""], {
      generated_at: now - 1,
      attempt_id: "a1",
      activity: "Field solve",
      inputs: { lasagna: "local", fibres: "imported" },
      timing: { elapsed_seconds: 80, attempt_seconds: 80, queue_seconds: 2, started_at: now - 80 },
      heartbeat: { age_seconds: 1, stale: false },
      last_progress_at: now - 2,
      resources: { sampled_at: now - 45, cpu_percent: 80 },
      warnings: [],
      diagnostics: [],
      stages: [
        {
          id: "field",
          label: "Field",
          state: "running",
          mode: "normal",
          seconds: 80,
          detail: "Solving blocks",
          progress_inherited: true,
          counters: { nonconverged_solves: 3, blocks_in_sweep: 5, blocks_per_sweep: 10 },
          checkpoint: { file: "/run/ckpt.bin", updated_at: now - 10, verified: true, note: "Verified" },
          field_monitor: makeFieldMonitor({
            result_retained: true,
            result: {
              execution_finished: true,
              global_converged: false,
              ready: false,
              completed_sweeps: 3,
              sweep_budget: 3,
              completed_solves: 30,
              blocks_per_sweep: 10,
              specs: [],
            },
          }),
        },
      ],
    });
    const fieldHtml = renderWithQuery(
      <RunMonitor projectId="p1" runId="r1" attempts={attempts} attemptId="" onAttempt={() => {}} />,
      fieldQc,
    );
    assert.ok(fieldHtml.includes("Completed · not converged"));
    assert.ok(fieldHtml.includes("Last measured field result"));
    assert.ok(fieldHtml.includes("Local tolerance not reached in 3 committed solves"));
    assert.ok(fieldHtml.includes("Saved checkpoint · retained work"));
    assert.ok(fieldHtml.includes("/run/ckpt.bin"));
    assert.ok(fieldHtml.includes("stale"));

    // Counter progress bar (complete counter but unconfirmed stage), mesh_monitor, runtime progress, unmeasured stage
    for (const stage of [
      {
        id: "prepare",
        label: "Prepare",
        state: "running",
        mode: "imported",
        seconds: 10,
        detail: "prep",
        counters: { preparation_cycles_completed: 4, preparation_cycles_min: 2, preparation_cycles_max: 4 },
      },
      {
        id: "mesh",
        label: "Mesh",
        state: "running",
        mode: "normal",
        seconds: 5,
        detail: "mesh",
        counters: {},
        mesh_monitor: {
          phase: "Extracting tiles",
          unit: "tiles" as const,
          completed: 2,
          total: 8,
          rate_per_second: 1,
          eta_seconds: 6,
          last_progress_at: now - 1,
          finished: false,
          sheet_step: 1,
          requested: [{ phi: 1, w: 1 }],
          levels: null,
        },
      },
      {
        id: "rt",
        label: "Runtime",
        state: "running",
        mode: "normal",
        seconds: 5,
        detail: "rt",
        counters: {},
        progress: {
          phase: "pack",
          completed: 1,
          total: 2,
          unit: "chunks",
          elapsed_seconds: 5,
          rate_per_second: 0.2,
          eta_seconds: 5,
          counters: {},
        },
      },
      {
        id: "idle",
        label: "Idle",
        state: "pending",
        mode: "normal",
        seconds: null,
        detail: "waiting",
        counters: {},
      },
    ]) {
      const qc = makeQueryClient();
      qc.setQueryData<RunMonitoring>(["run-monitoring", "p1", "r1", ""], {
        generated_at: now - 1,
        historical: stage.id === "idle",
        attempt_id: "a1",
        activity: stage.label,
        inputs: { lasagna: "local", fibres: "local" },
        timing: { elapsed_seconds: 20, attempt_seconds: 20, queue_seconds: 1 },
        heartbeat: { age_seconds: 1, stale: false },
        last_progress_at: now - 1,
        resources: {},
        warnings: [],
        diagnostics: [],
        stages: [stage],
      });
      const html = renderWithQuery(
        <RunMonitor projectId="p1" runId="r1" attempts={attempts} attemptId="" onAttempt={() => {}} />,
        qc,
      );
      assert.ok(html.includes(stage.label));
    }
  } finally {
    env.restore();
  }
});

/* ----------------------------------------------------- NativeRunMonitor.tsx */

test("NativeRunMonitor renders loading, active progress, stop action, and succeeded details", () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  try {
    const loadingHtml = renderWithQuery(
      <NativeRunMonitor projectId="p1" runId="r1" title="Native job" />,
      makeQueryClient(),
    );
    assert.ok(loadingHtml.includes("Loading native run status"));

    const activeQc = makeQueryClient();
    activeQc.setQueryData(["engine", "p1", "r1"], {
      run_id: "r1",
      attempt_id: "a1",
      operation: "run",
      command: "run",
      status: "RUNNING",
      binary_sha256: "b".repeat(64),
      cuda_sha256: "c".repeat(64),
      surface_cuda_sha256: "d".repeat(64),
      cudss_sha256: "e".repeat(64),
      products: {},
      diagnostic: { field: "solver", hint: "Check residual" },
    });
    activeQc.setQueryData(["engine-runtime"], {
      operations: [{ invocation: "run", resume: true }],
    });
    activeQc.setQueryData(["engine-report", "p1", "r1", "a1"], {
      terminal: false,
      elapsed_s: 120,
      stages: ["field", "mesh"],
      warnings: ["slow"],
      errors: [],
    });
    activeQc.setQueryData(["engine-events-monitor", "p1", "r1", "a1"], {
      terminal: false,
      events: [{ event: "progress", seq: 1, stage: "mesh", done: 3, total: 10, elapsed_s: 30 }],
    });
    const activeHtml = renderWithQuery(<NativeRunMonitor projectId="p1" runId="r1" title="Extraction job" />, activeQc);
    assert.ok(activeHtml.includes("Extraction job"));
    assert.ok(activeHtml.includes("RUNNING"));
    assert.ok(activeHtml.includes("Request stop"));
    assert.ok(activeHtml.includes("1 warnings"));
    assert.ok(activeHtml.includes("3 / 10"));
    assert.ok(activeHtml.includes("About 1m 10s remaining"));
    assert.ok(activeHtml.includes("Check residual"));
    assert.ok(activeHtml.includes("CUDA field plugin SHA-256"));
    assert.ok(activeHtml.includes("GPU surface plugin SHA-256"));
    assert.ok(activeHtml.includes("cuDSS plugin SHA-256"));

    const okQc = makeQueryClient();
    okQc.setQueryData(["engine", "p1", "r2"], {
      run_id: "r2",
      attempt_id: "a2",
      operation: "run",
      command: "run",
      status: "SUCCEEDED",
      binary_sha256: "b".repeat(64),
      products: {},
      result: { last_stage: "flatten" },
    });
    okQc.setQueryData(["engine-report", "p1", "r2", "a2"], {
      terminal: true,
      elapsed_s: 45,
      stages: ["mesh", "flatten"],
      warnings: [],
      errors: [],
    });
    const okHtml = renderWithQuery(<NativeRunMonitor projectId="p1" runId="r2" title="Flattening job" />, okQc);
    assert.ok(okHtml.includes("SUCCEEDED"));
    assert.ok(okHtml.includes("Verified result JSON"));
    assert.ok(okHtml.includes("flatten"));
    assert.ok(!okHtml.includes("Request stop"));
  } finally {
    env.restore();
  }
});
