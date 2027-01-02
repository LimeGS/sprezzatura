import test from "node:test";
import assert from "node:assert/strict";
import { Profiler, act } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient } from "@tanstack/react-query";
import { ApiError } from "../src/api/client";
import type { Attempt, FieldMonitor, MeshMonitor, Project, RunMonitoring } from "../src/api/types";
import { Badge as ShadcnBadge } from "../src/components/ui/badge";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "../src/components/ui/alert-dialog";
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
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "../src/components/ui/dropdown-menu";
import { Input as ShadcnInput } from "../src/components/ui/input";
import { NativeSelect, NativeSelectOptGroup, NativeSelectOption } from "../src/components/ui/native-select";
import { ProgressBar } from "../src/components/ui/progress";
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
  ConfirmContext,
  ConfirmDialogProvider,
  Disclosure,
  Empty,
  ErrorNotice,
  Field,
  formatBytes,
  formatDate,
  INSET_FOCUS_RING,
  Input,
  KeyValue,
  Loading,
  PageHeader,
  Panel,
  pretty,
  ProjectProvider,
  RuntimeVerificationDisclosure,
  Select,
  setStudioView,
  Shell,
  slugifyProjectName,
  SplitLayout,
  Stat,
  stateTone,
  StudioViewToggle,
  Textarea,
  useConfirm,
  useFieldControl,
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
import { ActivityInspector } from "../src/components/ActivityInspector";
import { LifecycleActionBar } from "../src/components/LifecycleActionBar";
import { DownloadActionButton } from "../src/components/DownloadActionButton";
import { RunScreen } from "../src/screens/Run";
import { ActiveRuns, RunsRail, RunsScreen, isTerminalRunState } from "../src/screens/Runs";
import { MeshExtractorScreen } from "../src/screens/MeshExtractor";
import { MeshFlattenerScreen } from "../src/screens/MeshFlattener";
import { ObservationRow } from "../src/screens/Simple";
import { App } from "../src/App";
import { navigate } from "../src/router";
import { installBrowserEnv, makeQueryClient, mountWithQuery, renderWithQuery, stubFetch } from "./test_env";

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
      <DropdownMenu open>
        <DropdownMenuTrigger>More</DropdownMenuTrigger>
        <DropdownMenuContent>
          <DropdownMenuItem>Action one</DropdownMenuItem>
          <DropdownMenuItem variant="destructive">Delete item</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <ShadcnInput type="text" defaultValue="abc" />
      <ShadcnTextarea defaultValue="notes" />
      <NativeSelect defaultValue="a">
        <NativeSelectOptGroup label="Group">
          <NativeSelectOption value="a">Alpha</NativeSelectOption>
        </NativeSelectOptGroup>
      </NativeSelect>
      <ProgressBar aria-label="Halfway" value={50} />
      <ProgressBar aria-label="Clamped" value={150} indicatorClassName="bg-emerald-400" />
      <ProgressBar aria-label="Unknown" value={null} />
      <ProgressBar aria-label="Segmented">
        <span>seg</span>
      </ProgressBar>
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
  assert.ok(html.includes('data-slot="dropdown-menu-trigger"'));
  assert.ok(html.includes('data-slot="native-select-optgroup"'));
  assert.ok(html.includes('data-slot="progress"'));
  assert.ok(html.includes('data-slot="progress-indicator"'));
  assert.ok(html.includes("border-input bg-ink-900"));
  assert.ok(html.includes("width:50%"));
  assert.ok(html.includes("width:100%"));
  assert.ok(html.includes('data-slot="radio-group-item"'));
  assert.ok(html.includes('data-slot="table-caption"'));
  assert.ok(html.includes('data-slot="table-head" scope="col"'));
  assert.ok(html.includes('data-slot="toggle-group-item"'));
  assert.ok(html.includes('data-slot="sheet-trigger"'));
  assert.ok(!html.includes("outline-none"));
  assert.ok(!html.includes("outline-hidden"));
  assert.ok(!html.includes("focus-visible:ring-ring/50"));
  assert.ok(!html.includes("dark:focus-visible:ring-destructive/40"));
  assert.ok(!html.includes("dark:bg-input/30"));
  assert.ok(!html.includes("opacity-50 select-none"));
});

test("TableHead defaults to scope='col' and preserves explicit caller overrides", () => {
  const html = renderToStaticMarkup(
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Default Col</TableHead>
          <TableHead scope="row">Row Header</TableHead>
          <TableHead scope="colgroup">Col Group</TableHead>
        </TableRow>
      </TableHeader>
    </Table>,
  );
  assert.ok(html.includes('<th data-slot="table-head" scope="col"'));
  assert.ok(html.includes('<th data-slot="table-head" scope="row"'));
  assert.ok(html.includes('<th data-slot="table-head" scope="colgroup"'));
});

test("Field binds label htmlFor, hint/error aria-describedby, role=alert, aria-invalid, and preserves caller props", () => {
  const withHintAndError = renderToStaticMarkup(
    <Field label="Field A" hint="Helpful hint" error="Required value">
      <Input />
    </Field>,
  );
  // Container is a <div>, never a wrapping <label>
  assert.ok(withHintAndError.startsWith('<div class="block space-y-1.5">'));
  const labelForMatch = withHintAndError.match(/<label for="([^"]+)"[^>]*>Field A<\/label>/);
  assert.ok(labelForMatch, `Expected <label for="...">Field A</label> in ${withHintAndError}`);
  const controlId = labelForMatch[1];
  const hintId = `${controlId}-hint`;
  const errorId = `${controlId}-error`;
  assert.ok(withHintAndError.includes(`id="${controlId}"`));
  assert.ok(withHintAndError.includes(`aria-describedby="${hintId} ${errorId}"`));
  assert.ok(withHintAndError.includes('aria-invalid="true"'));
  assert.ok(withHintAndError.includes(`<span id="${hintId}"`));
  assert.ok(withHintAndError.includes(`<span id="${errorId}" role="alert"`));

  // Valid field with hint only: no aria-invalid, no role="alert", only hintId in aria-describedby
  const validSelect = renderToStaticMarkup(
    <Field label="Choice" hint="Pick one">
      <Select defaultValue="a">
        <option value="a">A</option>
      </Select>
    </Field>,
  );
  const selectForMatch = validSelect.match(/<label for="([^"]+)"[^>]*>Choice<\/label>/);
  assert.ok(selectForMatch);
  const selectId = selectForMatch[1];
  assert.ok(validSelect.includes(`<select data-slot="native-select" data-size="default"`));
  assert.ok(validSelect.includes(`id="${selectId}"`));
  assert.ok(validSelect.includes(`aria-describedby="${selectId}-hint"`));
  assert.ok(!validSelect.includes("aria-invalid="));
  assert.ok(!validSelect.includes('role="alert"'));

  // Textarea with error only: aria-describedby has errorId and aria-invalid="true"
  const invalidTextarea = renderToStaticMarkup(
    <Field label="Notes" error="Too short">
      <Textarea />
    </Field>,
  );
  const textareaForMatch = invalidTextarea.match(/<label for="([^"]+)"[^>]*>Notes<\/label>/);
  assert.ok(textareaForMatch);
  const textareaId = textareaForMatch[1];
  assert.ok(invalidTextarea.includes(`id="${textareaId}"`));
  assert.ok(invalidTextarea.includes(`aria-describedby="${textareaId}-error"`));
  assert.ok(invalidTextarea.includes('aria-invalid="true"'));

  // Preserves caller-supplied id, merges caller aria-describedby, and preserves caller aria-invalid
  const callerOverrides = renderToStaticMarkup(
    <Field label="Custom" htmlFor="custom-input" hint="Hint text" error="Err text">
      <Input id="custom-input" aria-describedby="extra-help" aria-invalid={false} />
    </Field>,
  );
  assert.ok(callerOverrides.includes('<label for="custom-input"'));
  assert.ok(callerOverrides.includes('id="custom-input"'));
  assert.ok(callerOverrides.includes('aria-describedby="extra-help custom-input-hint custom-input-error"'));
  assert.ok(callerOverrides.includes('aria-invalid="false"'));

  // useFieldControl binds raw native controls such as <input type="file">
  function RawFileInput() {
    const fieldProps = useFieldControl();
    return <input type="file" {...fieldProps} />;
  }
  const rawFileHtml = renderToStaticMarkup(
    <Field label="File" hint="chunked at 8 MiB">
      <RawFileInput />
    </Field>,
  );
  const fileForMatch = rawFileHtml.match(/<label for="([^"]+)"[^>]*>File<\/label>/);
  assert.ok(fileForMatch);
  const fileId = fileForMatch[1];
  assert.ok(rawFileHtml.includes(`<input type="file" id="${fileId}" aria-describedby="${fileId}-hint"/>`));

  // Standalone controls outside Field do not receive injected Field attributes
  const standalone = renderToStaticMarkup(<Input placeholder="solo" />);
  assert.ok(!standalone.includes("aria-describedby="));
  assert.ok(!standalone.includes("aria-invalid="));
  assert.ok(!standalone.includes("id="));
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
        <Empty title="Nothing here" action={<Button variant="primary">Add item</Button>}>
          Try adding an item.
        </Empty>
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
    assert.ok(primitives.includes("Add item"));

    assert.equal(slugifyProjectName("Scroll 1"), "scroll-1");
    assert.equal(slugifyProjectName("  PHerc 0483B / Scan #2  "), "pherc-0483b-scan-2");
    assert.equal(slugifyProjectName("!!!"), "");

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
    const emptyProjectHtml = renderWithQuery(<ProjectProvider>child</ProjectProvider>, emptyQc);
    assert.ok(emptyProjectHtml.includes("Create your first project"));
    assert.equal(emptyProjectHtml.split("Create your first project").length - 1, 1);
    assert.equal(emptyProjectHtml.split("min-h-screen").length - 1, 1);
    assert.ok(emptyProjectHtml.includes("No project is available"));
    assert.ok(emptyProjectHtml.includes("Create project"));
    assert.ok(!emptyProjectHtml.includes("font-mono"));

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

    const shellWithProject = renderWithQuery(
      <ProjectProvider>
        <Shell>content</Shell>
      </ProjectProvider>,
      okQc,
    );
    assert.ok(shellWithProject.includes('aria-label="Active project"'));
    assert.ok(shellWithProject.includes("First"));
    assert.ok(shellWithProject.includes("Second"));
    assert.ok(shellWithProject.includes('aria-label="New project"'));
    assert.ok(!shellWithProject.includes("outline-amber-300"));
    assert.ok(!shellWithProject.includes("overflow-hidden rounded-md border border-border bg-card"));

    // Textarea defaults to body font and opts into monospace
    const proseTextarea = renderToStaticMarkup(<Textarea placeholder="Notes" />);
    assert.ok(!proseTextarea.includes("font-mono"));
    const monoTextarea = renderToStaticMarkup(<Textarea monospace placeholder="{}" />);
    assert.ok(monoTextarea.includes("font-mono"));

    // RuntimeVerificationDisclosure uses shared Disclosure primitive
    const runtimeDisclosure = renderToStaticMarkup(
      <RuntimeVerificationDisclosure entries={[{ label: "CLI", value: "abc123" }]} />,
    );
    assert.ok(!runtimeDisclosure.includes("<details"));
    assert.ok(runtimeDisclosure.includes('data-slot="collapsible"'));
    assert.ok(runtimeDisclosure.includes("Runtime verification"));

    // SplitLayout ratios at lg breakpoint
    assert.ok(renderToStaticMarkup(<SplitLayout ratio="equal">a</SplitLayout>).includes("lg:grid-cols-2"));
    assert.ok(
      renderToStaticMarkup(<SplitLayout ratio="balanced">a</SplitLayout>).includes(
        "lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]",
      ),
    );
    assert.ok(
      renderToStaticMarkup(<SplitLayout ratio="sidebar-right">a</SplitLayout>).includes(
        "lg:grid-cols-[minmax(0,1fr)_minmax(240px,17rem)]",
      ),
    );

    // Shell across simple/expert views, VITE_NATIVE_ENGINE 0/1, and various routes
    env.env.VITE_NATIVE_ENGINE = "1";
    env.setUrl("http://localhost:5173/");
    setStudioView("simple");
    const nativeSimple = renderToStaticMarkup(<Shell>content</Shell>);
    assert.ok(nativeSimple.includes(">Engine<"));
    assert.ok(nativeSimple.includes("Runs"));
    assert.ok(nativeSimple.includes("Mesh extractor"));
    assert.ok(nativeSimple.includes("Mesh flattener"));
    assert.ok(nativeSimple.includes(">Assets<"));
    assert.ok(nativeSimple.includes("System"));
    assert.ok(nativeSimple.includes("Explorer"));
    assert.ok(nativeSimple.includes("Admin &amp; library"));
    assert.ok(nativeSimple.includes('href="/engine"'));
    assert.ok(!nativeSimple.includes("C++ engine"));
    assert.ok(!nativeSimple.includes("WF Builder"));
    assert.ok(!nativeSimple.includes('aria-label="Studio view"'));

    env.setUrl("http://localhost:5173/runs");
    const nativeRuns = renderToStaticMarkup(<Shell>content</Shell>);
    assert.ok(nativeRuns.includes('href="/runs" aria-current="page"'));
    assert.ok(nativeRuns.includes(">Runs<"));

    env.setUrl("http://localhost:5173/explorer");
    const nativeExplorer = renderToStaticMarkup(<Shell>content</Shell>);
    assert.ok(nativeExplorer.includes('href="/explorer" aria-current="page"'));
    assert.ok(nativeExplorer.includes(">Explorer<"));

    env.setUrl("http://localhost:5173/admin");
    const nativeAdmin = renderToStaticMarkup(<Shell>content</Shell>);
    assert.ok(nativeAdmin.includes('href="/admin" aria-current="page"'));
    assert.ok(nativeAdmin.includes(">Admin &amp; library<"));

    env.env.VITE_NATIVE_ENGINE = "0";
    env.setUrl("http://localhost:5173/");
    const legacySimple = renderToStaticMarkup(<Shell>content</Shell>);
    assert.ok(legacySimple.includes("Workflow builder"));
    assert.ok(legacySimple.includes('aria-label="Studio view"'));
    assert.ok(!legacySimple.includes("WF Builder"));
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

test("Shell, Empty, ProjectProvider, and App satisfy skip link, title, focus, sidebar ARIA, and fallback landmarks", async () => {
  const env = installBrowserEnv("http://localhost:5173/engine");
  try {
    env.env.VITE_NATIVE_ENGINE = "1";

    // Empty defaults to <p> and supports headingAs="h1"
    const emptyDefault = renderToStaticMarkup(<Empty title="Default empty" />);
    assert.ok(emptyDefault.includes("<p "));
    assert.ok(!emptyDefault.includes("<h1"));
    const emptyH1 = renderToStaticMarkup(<Empty headingAs="h1" title="Not found" />);
    assert.ok(emptyH1.includes("<h1 "));
    assert.ok(emptyH1.includes("Not found</h1>"));

    // Shell static markup: skip link, main landmark target, and desktop sidebar disclosure ARIA
    const shellHtml = renderToStaticMarkup(<Shell>content</Shell>);
    assert.ok(shellHtml.includes('href="#main-content"'));
    assert.ok(shellHtml.includes("Skip to main content</a>"));
    assert.ok(shellHtml.includes('<aside id="studio-sidebar"'));
    assert.ok(shellHtml.includes('aria-expanded="true"'));
    assert.ok(shellHtml.includes('aria-controls="studio-sidebar"'));
    assert.ok(shellHtml.includes('<main id="main-content" tabindex="-1"'));

    // Mounted Shell: document.title sync and pathname-only focus management
    const mountedShell = await mountWithQuery(<Shell>content</Shell>);
    try {
      const findByTag = (node: typeof mountedShell.container, tag: string): typeof mountedShell.container | null => {
        if (node.tagName === tag) return node;
        for (const child of node.childNodes) {
          const found = findByTag(child, tag);
          if (found) return found;
        }
        return null;
      };

      const mainEl = findByTag(mountedShell.container, "MAIN");
      assert.ok(mainEl, "expected <main> element");
      assert.equal(document.title, "Engine - Winding Field Studio");
      // Initial mount must not move focus to <main>
      assert.notEqual(document.activeElement, mainEl);

      // Query-only update on same pathname must preserve focus
      const sentinel = document.createElement("button");
      sentinel.focus();
      assert.equal(document.activeElement, sentinel);
      await act(async () => {
        navigate("/engine?run=run-42");
      });
      assert.equal(document.activeElement, sentinel);
      assert.equal(document.title, "Engine - Winding Field Studio");

      // Pathname navigation moves focus to <main> and updates document.title
      await act(async () => {
        navigate("/resources");
      });
      assert.equal(document.activeElement, mainEl);
      assert.equal(document.title, "Assets - Winding Field Studio");

      // Unknown route sets "Page not found - Winding Field Studio"
      sentinel.focus();
      await act(async () => {
        navigate("/does-not-exist");
      });
      assert.equal(document.activeElement, mainEl);
      assert.equal(document.title, "Page not found - Winding Field Studio");

      // Browser popstate to a different pathname moves focus and updates title
      sentinel.focus();
      env.setUrl("http://localhost:5173/runs/run-99");
      await act(async () => {
        env.dispatchWindowEvent("popstate");
      });
      assert.equal(document.activeElement, mainEl);
      assert.equal(document.title, "Run detail - Winding Field Studio");
    } finally {
      await mountedShell.unmount();
    }

    // ProjectProvider fallback landmarks: pending, error, and empty states
    const pendingHtml = renderWithQuery(<ProjectProvider>child</ProjectProvider>);
    assert.ok(pendingHtml.includes('<main id="main-content" tabindex="-1"'));
    assert.ok(pendingHtml.includes("<h1 "));
    assert.ok(pendingHtml.includes("Opening project</h1>"));

    let releaseFetch!: () => void;
    const pendingFetch = stubFetch(
      () =>
        new Promise<Response>((resolve) => {
          releaseFetch = () => resolve(new Response(JSON.stringify({ projects: [] }), { status: 200 }));
        }),
    );
    const mountedPending = await mountWithQuery(<ProjectProvider>child</ProjectProvider>);
    try {
      assert.equal(document.title, "Opening project - Winding Field Studio");
    } finally {
      await mountedPending.unmount();
      releaseFetch?.();
      pendingFetch.restore();
    }

    const errQc = makeQueryClient();
    await errQc
      .fetchQuery({ queryKey: ["projects", "dev"], queryFn: () => Promise.reject(new Error("API offline")) })
      .catch(() => {});
    const errHtml = renderWithQuery(<ProjectProvider>child</ProjectProvider>, errQc);
    assert.ok(errHtml.includes('<main id="main-content" tabindex="-1"'));
    assert.ok(errHtml.includes("Unable to open project</h1>"));
    const mountedErr = await mountWithQuery(<ProjectProvider>child</ProjectProvider>, errQc);
    try {
      assert.equal(document.title, "Unable to open project - Winding Field Studio");
    } finally {
      await mountedErr.unmount();
    }

    const emptyQc = makeQueryClient();
    emptyQc.setQueryData(["projects", "dev"], { projects: [] });
    const emptyHtml = renderWithQuery(<ProjectProvider>child</ProjectProvider>, emptyQc);
    assert.ok(emptyHtml.includes('<main id="main-content" tabindex="-1"'));
    assert.ok(emptyHtml.includes("Create your first project</h1>"));
    const mountedEmpty = await mountWithQuery(<ProjectProvider>child</ProjectProvider>, emptyQc);
    try {
      assert.equal(document.title, "Create your first project - Winding Field Studio");
    } finally {
      await mountedEmpty.unmount();
    }

    // App 404 fallback renders h1 inside main and updates document.title
    const okQc = makeQueryClient();
    okQc.setQueryData(["projects", "dev"], {
      projects: [
        {
          id: "p1",
          slug: "p1",
          name: "First",
          description: null,
          created_by: "u",
          created_at: "2026-01-01",
          role: "admin",
        },
      ],
    });
    env.setUrl("http://localhost:5173/not-a-route");
    const notFoundHtml = renderWithQuery(<App />, okQc);
    assert.ok(notFoundHtml.includes('<main id="main-content" tabindex="-1"'));
    assert.ok(notFoundHtml.includes("This screen does not exist</h1>"));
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

test("NativeRunMonitor renders loading, active progress, role-gated stop action, and succeeded details", () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  const makeProjects = (role: "operator" | "viewer") => [
    {
      id: "p1",
      slug: "p1",
      name: "P1",
      description: null,
      created_by: "u",
      created_at: "2026-01-01",
      role,
    },
  ];
  try {
    const loadingQc = makeQueryClient();
    loadingQc.setQueryData(["projects", "dev"], { projects: makeProjects("operator") });
    const loadingHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId="p1" runId="r1" title="Native job" />
      </ProjectProvider>,
      loadingQc,
    );
    assert.ok(loadingHtml.includes("Loading run status"));

    for (const role of ["operator", "viewer"] as const) {
      const activeQc = makeQueryClient();
      activeQc.setQueryData(["projects", "dev"], { projects: makeProjects(role) });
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
      activeQc.setQueryData(["engine-events-monitor", "p1", "r1", "a1", 0], {
        terminal: false,
        events: [{ event: "progress", seq: 1, stage: "mesh", done: 3, total: 10, elapsed_s: 30 }],
      });
      const activeHtml = renderWithQuery(
        <ProjectProvider>
          <NativeRunMonitor projectId="p1" runId="r1" title="Extraction job" />
        </ProjectProvider>,
        activeQc,
      );
      assert.ok(activeHtml.includes("Extraction job"));
      assert.ok(activeHtml.includes("RUNNING"));
      assert.equal(activeHtml.includes("Request stop"), role === "operator");
      if (role === "operator") {
        assert.ok(activeHtml.includes("border-red-500/70"));
        assert.ok(activeHtml.includes("text-red-400"));
      }
      assert.ok(activeHtml.includes("1 warnings"));
      assert.ok(activeHtml.includes("3 / 10"));
      assert.ok(activeHtml.includes("About 1m 10s remaining"));
      assert.ok(activeHtml.includes("Check residual"));
      assert.ok(activeHtml.includes("CUDA field plugin SHA-256"));
      assert.ok(activeHtml.includes("GPU surface plugin SHA-256"));
      assert.ok(activeHtml.includes("cuDSS plugin SHA-256"));
    }

    const okQc = makeQueryClient();
    okQc.setQueryData(["projects", "dev"], { projects: makeProjects("operator") });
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
    const okHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId="p1" runId="r2" title="Flattening job" />
      </ProjectProvider>,
      okQc,
    );
    assert.ok(okHtml.includes("SUCCEEDED"));
    assert.ok(okHtml.includes("Verified result JSON"));
    assert.ok(okHtml.includes("flatten"));
    assert.ok(!okHtml.includes("Request stop"));
  } finally {
    env.restore();
  }
});

/* ------------------------------------------- Active-state polling regression */

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

function makePollingFixtures(runState: string, attemptState: string, stageState: string, historical = false) {
  const attempt: Attempt = {
    id: "a1",
    attempt_no: 1,
    action: "run",
    state: attemptState,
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
    exit_code: attemptState === "COMPLETED" ? 0 : null,
    observation: null,
  };
  const runDetail = {
    id: "r1",
    project_id: "p1",
    name: "Test Run",
    operation_id: "wf.field",
    requested_goal: "field",
    state: runState,
    execution_state: runState,
    numerical_state: runState === "COMPLETED" ? "MEASURED" : "UNMEASURED",
    publication_state: runState === "COMPLETED" ? "PUBLISHED" : "UNPUBLISHED",
    physical_review: "UNREVIEWED",
    stop_requested: false,
    revision: 3,
    attempt_count: 1,
    recipe_revision_id: "rev-123456789012",
    plan_id: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:05:00Z",
    allowed_actions: runState === "RUNNING" ? ["stop"] : ["retry"],
    frozen_request: {},
    latest_attempt: attempt,
    attempts: [attempt],
    actions: [],
  };
  const monitoring: RunMonitoring = {
    generated_at: 1_700_000_000,
    historical,
    attempt_id: "a1",
    activity: runState === "RUNNING" ? "Solving field" : "Completed",
    inputs: { lasagna: "local", fibres: "local" },
    timing: { elapsed_seconds: 120, attempt_seconds: 120, queue_seconds: 1 },
    heartbeat: { age_seconds: 1, stale: false },
    last_progress_at: 1_700_000_000,
    resources: { sampled_at: 1_699_999_998, cpu_percent: 25 },
    warnings: [],
    diagnostics: [],
    stages: [
      {
        id: "prepare",
        label: "Prepare",
        state: stageState,
        mode: "normal",
        seconds: 120,
        detail: "stage detail",
        counters: {},
      },
    ],
  };
  return { attempt, runDetail, monitoring };
}

async function flushMicrotasks(rounds = 8): Promise<void> {
  for (let i = 0; i < rounds; i++) {
    await act(async () => {
      await Promise.resolve();
    });
  }
}

async function advanceTimers(tick: (ms: number) => void, totalMs: number, stepMs = 500): Promise<void> {
  const steps = Math.floor(totalMs / stepMs);
  for (let i = 0; i < steps; i++) {
    await act(async () => {
      tick(stepMs);
      await Promise.resolve();
      await Promise.resolve();
    });
  }
}

test("isTerminalRunState identifies terminal vs active and loading run states", () => {
  for (const state of ["COMPLETED", "FAILED", "CANCELLED", "EXITED_NO_RECEIPT"]) {
    assert.equal(isTerminalRunState(state), true);
  }
  for (const state of ["RUNNING", "QUEUED", "DISPATCHED", "STOP_REQUESTED", "PAUSED", "RECONCILIATION_REQUIRED"]) {
    assert.equal(isTerminalRunState(state), false);
  }
  assert.equal(isTerminalRunState(null), false);
  assert.equal(isTerminalRunState(undefined), false);
});

test("terminal runs trigger zero background fetches and zero RunMonitor clock ticks after initial load", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval", "Date"], now: 1_700_000_000_000 });
  const env = installBrowserEnv("http://localhost:5173/runs/r1");
  setStudioView("simple");

  const project: Project = {
    id: "p1",
    slug: "p1",
    name: "P1",
    description: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    role: "operator",
  };
  const { attempt, runDetail, monitoring } = makePollingFixtures("COMPLETED", "COMPLETED", "complete");

  const fetchStub = stubFetch((input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const headers = init?.headers as Record<string, string> | undefined;
    if (headers?.Accept === "text/event-stream") {
      return new Response('event: terminal\ndata: {"state":"COMPLETED"}\n\n', {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    }
    if (url.includes("/monitoring")) {
      return jsonResponse(url.includes("attempt_id=a0") ? { ...monitoring, historical: true } : monitoring);
    }
    if (url.includes("/state")) {
      return jsonResponse({
        state: "COMPLETED",
        execution_state: "COMPLETED",
        numerical_state: "MEASURED",
        publication_state: "PUBLISHED",
        physical_review: "UNREVIEWED",
        revision: 3,
        allowed_actions: ["retry"],
      });
    }
    if (url.includes("/logs")) {
      return jsonResponse({ stream: "both", data: "finished\n", offset: 0, next_offset: 9, updated_at: 1_700_000_000 });
    }
    if (url.includes("/events")) return jsonResponse({ run_id: "r1", events: [] });
    if (url.includes("/artifacts")) return jsonResponse({ artifacts: [] });
    if (url.includes("/runs/r1")) return jsonResponse(runDetail);
    if (url.includes("/runs")) return jsonResponse({ runs: [runDetail], total: 1, next_cursor: null });
    if (url.includes("/projects")) return jsonResponse({ projects: [project] });
    return jsonResponse({});
  });

  try {
    // 1. Full RunScreen (with RunsRail + RunMonitor) on a terminal run
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    qc.setQueryData(["projects", "dev"], { projects: [project] });
    const mounted = await mountWithQuery(
      <ProjectProvider>
        <RunScreen runId="r1" />
      </ProjectProvider>,
      qc,
    );
    await flushMicrotasks(12);
    // Allow RunsRail and RunMonitor (mounted once run.data resolves) to complete initial fetches
    await advanceTimers((ms) => t.mock.timers.tick(ms), 500, 500);
    await flushMicrotasks(6);

    assert.ok(mounted.container.textContent.includes("Run finished"));
    assert.ok(!mounted.container.textContent.includes("Following every 2.5s"));

    const callsAfterInitial = fetchStub.calls.length;
    await advanceTimers((ms) => t.mock.timers.tick(ms), 60_000, 500);
    assert.equal(fetchStub.calls.length - callsAfterInitial, 0);
    await mounted.unmount();

    // 2. Standalone RunMonitor on terminal run: zero fetches and zero idle re-renders over 60s
    let renders = 0;
    const monQc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const mountedMon = await mountWithQuery(
      <Profiler
        id="terminal-monitor"
        onRender={() => {
          renders += 1;
        }}
      >
        <RunMonitor projectId="p1" runId="r1" attempts={[attempt]} attemptId="" onAttempt={() => {}} active={false} />
      </Profiler>,
      monQc,
    );
    await flushMicrotasks(10);
    await advanceTimers((ms) => t.mock.timers.tick(ms), 10, 10);
    const monCallsAfterInitial = fetchStub.calls.length;
    const rendersAfterInitial = renders;
    await advanceTimers((ms) => t.mock.timers.tick(ms), 60_000, 1_000);
    assert.equal(fetchStub.calls.length - monCallsAfterInitial, 0);
    assert.equal(renders - rendersAfterInitial, 0);
    await mountedMon.unmount();

    // 3. Historical snapshot in RunMonitor stops polling and clock ticks even if active=true
    const histFixtures = makePollingFixtures("RUNNING", "COMPLETED", "complete", true);
    let histRenders = 0;
    const histQc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    histQc.setQueryData(["run-monitoring", "p1", "r1", "a0"], histFixtures.monitoring);
    const mountedHist = await mountWithQuery(
      <Profiler
        id="historical-monitor"
        onRender={() => {
          histRenders += 1;
        }}
      >
        <RunMonitor
          projectId="p1"
          runId="r1"
          attempts={[histFixtures.attempt]}
          attemptId="a0"
          onAttempt={() => {}}
          active
        />
      </Profiler>,
      histQc,
    );
    await flushMicrotasks(10);
    await advanceTimers((ms) => t.mock.timers.tick(ms), 10, 10);
    const histCallsAfterInitial = fetchStub.calls.length;
    const histRendersAfterInitial = histRenders;
    await advanceTimers((ms) => t.mock.timers.tick(ms), 15_000, 1_000);
    assert.equal(fetchStub.calls.length - histCallsAfterInitial, 0);
    assert.equal(histRenders - histRendersAfterInitial, 0);
    await mountedHist.unmount();

    // 4. ActiveRuns stops polling when all loaded runs are terminal
    const activeRunsQc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    activeRunsQc.setQueryData(["projects", "dev"], { projects: [project] });
    const mountedActiveRuns = await mountWithQuery(
      <ProjectProvider>
        <ActiveRuns />
      </ProjectProvider>,
      activeRunsQc,
    );
    await flushMicrotasks(10);
    await advanceTimers((ms) => t.mock.timers.tick(ms), 10, 10);
    const activeRunsCallsAfterInitial = fetchStub.calls.length;
    await advanceTimers((ms) => t.mock.timers.tick(ms), 20_000, 1_000);
    assert.equal(fetchStub.calls.length - activeRunsCallsAfterInitial, 0);
    await mountedActiveRuns.unmount();
  } finally {
    fetchStub.restore();
    env.restore();
    t.mock.timers.reset();
  }
});

test("active runs poll on schedule and terminal runs resume polling after operator invalidation", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval", "Date"], now: 1_700_000_000_000 });
  const env = installBrowserEnv("http://localhost:5173/runs/r1");
  setStudioView("simple");

  const project: Project = {
    id: "p1",
    slug: "p1",
    name: "P1",
    description: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    role: "operator",
  };

  let currentRunState = "RUNNING";
  let currentAttemptState = "RUNNING";
  let currentStageState = "running";
  let generatedAt = 1_700_000_000;

  const fetchStub = stubFetch((input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const headers = init?.headers as Record<string, string> | undefined;
    if (headers?.Accept === "text/event-stream") {
      return new Response("", { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    const { runDetail, monitoring } = makePollingFixtures(currentRunState, currentAttemptState, currentStageState);
    monitoring.generated_at = generatedAt;
    if (url.includes("/monitoring")) return jsonResponse(monitoring);
    if (url.includes("/state")) {
      return jsonResponse({
        state: currentRunState,
        execution_state: currentRunState,
        numerical_state: "UNMEASURED",
        publication_state: "UNPUBLISHED",
        physical_review: "UNREVIEWED",
        revision: 4,
        allowed_actions: currentRunState === "RUNNING" ? ["stop"] : ["retry"],
      });
    }
    if (url.includes("/logs")) {
      return jsonResponse({
        stream: "both",
        data: "working...\n",
        offset: 0,
        next_offset: 11,
        updated_at: generatedAt,
      });
    }
    if (url.includes("/events")) return jsonResponse({ run_id: "r1", events: [] });
    if (url.includes("/artifacts")) return jsonResponse({ artifacts: [] });
    if (url.includes("/runs/r1")) return jsonResponse(runDetail);
    if (url.includes("/runs")) return jsonResponse({ runs: [runDetail], total: 1, next_cursor: null });
    if (url.includes("/projects")) return jsonResponse({ projects: [project] });
    return jsonResponse({});
  });

  try {
    // 1. Active run polls all 6 queries on schedule
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    qc.setQueryData(["projects", "dev"], { projects: [project] });
    const mounted = await mountWithQuery(
      <ProjectProvider>
        <RunScreen runId="r1" />
      </ProjectProvider>,
      qc,
    );
    await flushMicrotasks(12);
    await advanceTimers((ms) => t.mock.timers.tick(ms), 500, 500);
    await flushMicrotasks(6);

    assert.ok(mounted.container.textContent.includes("Following every 2.5s"));

    const callsBeforeActiveWindow = fetchStub.calls.length;
    await advanceTimers((ms) => t.mock.timers.tick(ms), 12_000, 500);
    const activeCalls = fetchStub.calls.slice(callsBeforeActiveWindow).map((c) => c.url);
    assert.ok(activeCalls.some((u) => u.includes("/runs/r1/state")));
    assert.ok(activeCalls.some((u) => u.includes("/runs/r1/logs")));
    assert.ok(activeCalls.some((u) => u.includes("/runs/r1/monitoring")));
    assert.ok(activeCalls.some((u) => u.includes("/artifacts")));
    assert.ok(activeCalls.some((u) => /\/runs\/r1(\?|$)/.test(u)));
    assert.ok(activeCalls.some((u) => /\/runs(\?|$)/.test(u)));
    await mounted.unmount();

    // 2. Active RunMonitor ticks 1 Hz clock, then stops ticking and syncs clock when becoming terminal
    let monitorRenders = 0;
    const { attempt } = makePollingFixtures("RUNNING", "RUNNING", "running");
    const monQc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const mountedMon = await mountWithQuery(
      <Profiler
        id="active-monitor"
        onRender={() => {
          monitorRenders += 1;
        }}
      >
        <RunMonitor projectId="p1" runId="r1" attempts={[attempt]} attemptId="" onAttempt={() => {}} active />
      </Profiler>,
      monQc,
    );
    await flushMicrotasks(10);
    const rendersBeforeTicks = monitorRenders;
    await advanceTimers((ms) => t.mock.timers.tick(ms), 5_000, 1_000);
    assert.ok(monitorRenders - rendersBeforeTicks >= 5);

    // Transition to terminal and update generated_at
    currentRunState = "COMPLETED";
    currentAttemptState = "COMPLETED";
    currentStageState = "complete";
    generatedAt = 1_700_000_020;
    const { attempt: doneAttempt } = makePollingFixtures("COMPLETED", "COMPLETED", "complete");
    await mountedMon.rerender(
      <Profiler
        id="active-monitor"
        onRender={() => {
          monitorRenders += 1;
        }}
      >
        <RunMonitor
          projectId="p1"
          runId="r1"
          attempts={[doneAttempt]}
          attemptId=""
          onAttempt={() => {}}
          active={false}
        />
      </Profiler>,
    );
    await flushMicrotasks(6);
    const rendersAfterStop = monitorRenders;
    await advanceTimers((ms) => t.mock.timers.tick(ms), 10_000, 1_000);
    assert.equal(monitorRenders - rendersAfterStop, 0);
    await mountedMon.unmount();

    // 3. Terminal run resumes polling after operator action invalidates run and run-state
    currentRunState = "FAILED";
    currentAttemptState = "FAILED";
    currentStageState = "failed";
    const resumeQc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    resumeQc.setQueryData(["projects", "dev"], { projects: [project] });
    const mountedResume = await mountWithQuery(
      <ProjectProvider>
        <RunScreen runId="r1" />
      </ProjectProvider>,
      resumeQc,
    );
    await flushMicrotasks(12);
    await advanceTimers((ms) => t.mock.timers.tick(ms), 500, 500);
    await flushMicrotasks(6);

    const callsWhileFailed = fetchStub.calls.length;
    await advanceTimers((ms) => t.mock.timers.tick(ms), 10_000, 500);
    assert.equal(fetchStub.calls.length - callsWhileFailed, 0);

    // Simulate operator retry transitioning backend state to RUNNING and invalidating run + run-state
    currentRunState = "RUNNING";
    currentAttemptState = "RUNNING";
    currentStageState = "running";
    await act(async () => {
      await Promise.all([
        resumeQc.invalidateQueries({ queryKey: ["run", "p1", "r1"] }),
        resumeQc.invalidateQueries({ queryKey: ["run-state", "p1", "r1"] }),
      ]);
    });
    await flushMicrotasks(10);

    const callsAfterResume = fetchStub.calls.length;
    await advanceTimers((ms) => t.mock.timers.tick(ms), 10_000, 500);
    const resumedCalls = fetchStub.calls.slice(callsAfterResume).map((c) => c.url);
    assert.ok(resumedCalls.some((u) => u.includes("/runs/r1/state")));
    assert.ok(resumedCalls.some((u) => u.includes("/runs/r1/logs")));
    assert.ok(resumedCalls.some((u) => u.includes("/runs/r1/monitoring")));
    assert.ok(resumedCalls.some((u) => u.includes("/artifacts")));
    assert.ok(resumedCalls.some((u) => /\/runs\/r1(\?|$)/.test(u)));
    await mountedResume.unmount();
  } finally {
    fetchStub.restore();
    env.restore();
    t.mock.timers.reset();
  }
});

test("RunsScreen and RunScreen render populated, failed, artifacts, and operator-action states", () => {
  const env = installBrowserEnv("http://localhost:5173/runs");
  setStudioView("expert");
  const project: Project = {
    id: "p1",
    slug: "p1",
    name: "P1",
    description: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    role: "operator",
  };
  try {
    const { runDetail, monitoring } = makePollingFixtures("COMPLETED", "COMPLETED", "complete");
    const failedDetail = {
      ...runDetail,
      id: "r2",
      name: "Failed Run",
      state: "FAILED",
      execution_state: "FAILED",
      numerical_state: "UNMEASURED",
      publication_state: "UNPUBLISHED",
      allowed_actions: ["retry", "resume", "stage", "cancel"],
      resume_parameters: { sweeps: { type: "integer", description: "Sweeps" } },
      stage_operations: ["wf.field"],
      stage_parameters: { "wf.field": { sweeps: { type: "integer", description: "Sweeps" } } },
      actions: [
        {
          id: "act1",
          action: "retry",
          state: "ACCEPTED",
          result: null,
          created_by: "dev",
          created_at: "2026-01-01T00:01:00Z",
        },
      ],
    };

    const runsQc = makeQueryClient();
    runsQc.setQueryData(["projects", "dev"], { projects: [project] });
    runsQc.setQueryData(["runs", "p1", "", ""], {
      runs: [runDetail, failedDetail],
      total: 2,
      next_cursor: null,
    });
    const runsHtml = renderWithQuery(
      <ProjectProvider>
        <RunsScreen />
      </ProjectProvider>,
      runsQc,
    );
    assert.ok(runsHtml.includes("Test Run"));
    assert.ok(runsHtml.includes("Failed Run"));
    assert.ok(runsHtml.includes("Auto-refresh · paused"));

    const emptyRunsQc = makeQueryClient();
    emptyRunsQc.setQueryData(["projects", "dev"], { projects: [project] });
    emptyRunsQc.setQueryData(["runs", "p1", "", ""], { runs: [], total: 0, next_cursor: null });
    assert.ok(
      renderWithQuery(
        <ProjectProvider>
          <RunsScreen embedded />
        </ProjectProvider>,
        emptyRunsQc,
      ).includes("No runs match this filter"),
    );

    const runQc = makeQueryClient();
    runQc.setQueryData(["projects", "dev"], { projects: [project] });
    runQc.setQueryData(["run", "p1", "r2"], failedDetail);
    runQc.setQueryData(["run-state", "p1", "r2"], {
      state: "FAILED",
      execution_state: "FAILED",
      numerical_state: "UNMEASURED",
      publication_state: "UNPUBLISHED",
      physical_review: "UNREVIEWED",
      revision: 3,
      allowed_actions: ["retry", "resume", "stage", "cancel"],
    });
    runQc.setQueryData(["run-events", "p1", "r2"], {
      run_id: "r2",
      events: [{ id: 1, type: "run.failed", payload: { reason: "oom" }, created_at: "2026-01-01T00:02:00Z" }],
    });
    runQc.setQueryData(["run-logs", "p1", "r2", "both", ""], {
      stream: "both",
      data: "[prepare] Lasagna grad_mag: chunks 1/2\n",
      offset: 0,
      next_offset: 39,
      updated_at: 1_700_000_000,
    });
    runQc.setQueryData(["run-artifacts", "p1", "r2"], {
      artifacts: [
        {
          id: "art1",
          kind: "field_zarr",
          relative_path: "out/field.zarr",
          bytes: 4096,
          verified: true,
          raw_preserved: true,
        },
      ],
    });
    runQc.setQueryData(["run-monitoring", "p1", "r2", ""], monitoring);
    const failedRunHtml = renderWithQuery(
      <ProjectProvider>
        <RunScreen runId="r2" />
      </ProjectProvider>,
      runQc,
    );
    assert.ok(failedRunHtml.includes("Execution failed"));
    assert.ok(failedRunHtml.includes("field.zarr"));
    assert.ok(failedRunHtml.includes("Continue or change this run"));
    assert.ok(failedRunHtml.includes("Run finished"));

    const continueQc = makeQueryClient();
    continueQc.setQueryData(["projects", "dev"], { projects: [project] });
    continueQc.setQueryData(["run", "p1", "r3"], {
      ...runDetail,
      id: "r3",
      name: "Paused Field Run",
      state: "PAUSED",
      allowed_actions: ["resume"],
    });
    continueQc.setQueryData(["run-state", "p1", "r3"], {
      state: "PAUSED",
      execution_state: "PAUSED",
      numerical_state: "MEASURED",
      publication_state: "UNPUBLISHED",
      physical_review: "UNREVIEWED",
      revision: 4,
      allowed_actions: ["resume"],
    });
    continueQc.setQueryData(["run-monitoring", "p1", "r3", ""], {
      ...monitoring,
      generated_at: Date.now() / 1000,
      stages: [
        {
          id: "field",
          label: "Field",
          state: "complete",
          mode: "normal",
          seconds: 50,
          detail: "done",
          counters: {},
          field_monitor: makeFieldMonitor({
            result: {
              execution_finished: true,
              global_converged: false,
              ready: false,
              completed_sweeps: 2,
              sweep_budget: 2,
              completed_solves: 20,
              blocks_per_sweep: 10,
              continuation: { available: true, max_total: 100, reason: null },
              specs: [],
            },
          }),
        },
      ],
    });
    const continueHtml = renderWithQuery(
      <ProjectProvider>
        <RunScreen runId="r3" />
      </ProjectProvider>,
      continueQc,
    );
    assert.ok(continueHtml.includes("Continue from the saved field checkpoint"));
    assert.ok(continueHtml.includes("Run additional sweeps"));
    assert.ok(continueHtml.includes("Will run 4 additional sweeps (6 total) with unchanged inputs"));
  } finally {
    env.restore();
  }
});

/* ------------------------------------------- AlertDialog & ConfirmDialogProvider */

test("AlertDialog primitives render trigger and closed root cleanly", () => {
  const html = renderToStaticMarkup(
    <AlertDialog>
      <AlertDialogTrigger>Open confirm</AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Delete item?</AlertDialogTitle>
          <AlertDialogDescription>This cannot be undone.</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction>Delete</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>,
  );
  assert.ok(html.includes("Open confirm"));
  assert.ok(html.includes('data-slot="alert-dialog-trigger"'));
});

test("ConfirmDialogProvider renders children and resolves useConfirm fallback safely when unmounted", async () => {
  const env = installBrowserEnv("http://localhost:5173/admin");
  try {
    let capturedConfirm: ReturnType<typeof useConfirm> | null = null;
    function Probe() {
      capturedConfirm = useConfirm();
      return <span>Probe ready</span>;
    }

    const html = renderWithQuery(
      <ConfirmDialogProvider>
        <Probe />
      </ConfirmDialogProvider>,
    );
    assert.ok(html.includes("Probe ready"));
    assert.equal(typeof capturedConfirm, "function");

    // Outside provider, useConfirm falls back safely without throwing and resolves to false
    let fallbackFn: ReturnType<typeof useConfirm> | null = null;
    function OutsideProbe() {
      fallbackFn = useConfirm();
      return <span>Outside</span>;
    }
    const outsideHtml = renderWithQuery(<OutsideProbe />);
    assert.ok(outsideHtml.includes("Outside"));
    assert.equal(await fallbackFn!({ title: "Test", description: "Desc" }), false);
  } finally {
    env.restore();
  }
});

test("accessibility: SheetContent close button, ObservationRow radios, and MeshExtractor winding labels meet WCAG 2.2 AA rules", () => {
  const env = installBrowserEnv("http://localhost:5173/");
  try {
    // 1. SheetContent close button meets 24x24 CSS px minimum target size (32x32 via min-h-8 min-w-8)
    const sheetTree = SheetContent({ children: <SheetTitle>Workspace</SheetTitle> }) as {
      props: { children: Array<{ props?: { children?: unknown[] } }> };
    };
    const contentNode = sheetTree.props.children[1];
    const closeNode = contentNode?.props?.children?.[1] as Parameters<typeof renderToStaticMarkup>[0];
    assert.ok(closeNode, "Expected SheetContent to render a Close button");
    const closeHtml = renderToStaticMarkup(<Sheet open>{closeNode}</Sheet>);
    assert.ok(closeHtml.includes("Close"));
    assert.ok(closeHtml.includes("min-h-8"));
    assert.ok(closeHtml.includes("min-w-8"));
    assert.ok(closeHtml.includes("inline-flex"));
    assert.ok(closeHtml.includes("p-1.5"));
    assert.ok(closeHtml.includes("top-2.5"));
    assert.ok(closeHtml.includes("right-2.5"));

    // 2. ObservationRow exposes matching accessible names and focus-visible styling on wrapping labels
    const observationHtml = renderToStaticMarkup(
      <ObservationRow label="Fibres (AFV)" detail="Optional fibre observations" mode="infer" onMode={() => {}}>
        <span>Reuse controls</span>
      </ObservationRow>,
    );
    assert.ok(observationHtml.includes('aria-label="Infer from CT"'));
    assert.ok(observationHtml.includes('aria-label="Reuse imported"'));
    assert.ok(!observationHtml.includes('aria-label="Infer"'));
    assert.ok(!observationHtml.includes('aria-label="Reuse"'));
    assert.ok(observationHtml.includes("has-[:focus-visible]:border-ring"));
    assert.ok(observationHtml.includes("has-[:focus-visible]:ring-[3px]"));
    assert.ok(observationHtml.includes("has-[:focus-visible]:ring-ring/50"));

    // 3. MeshExtractor winding-level checkbox labels meet 24x24 CSS px minimum target size
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], {
      projects: [
        {
          id: "p1",
          slug: "p1",
          name: "Scroll Project",
          description: null,
          created_by: "u",
          created_at: "2026-01-01",
          role: "operator",
        },
      ],
    });
    const meshHtml = renderWithQuery(
      <ProjectProvider>
        <MeshExtractorScreen />
      </ProjectProvider>,
      qc,
    );
    const windingListMatch = meshHtml.match(/<ul[^>]*aria-label="Winding levels"[^>]*>([\s\S]*?)<\/ul>/);
    assert.ok(windingListMatch, "Expected MeshExtractorScreen to render Winding levels list");
    const windingLabelMatch = windingListMatch[1].match(/<label[^>]*class="([^"]*)"[^>]*>/);
    assert.ok(windingLabelMatch, "Expected Winding levels list to render checkbox labels");
    assert.ok(windingLabelMatch[1].includes("min-h-6"));
    assert.ok(windingLabelMatch[1].includes("min-w-6"));
    assert.ok(windingLabelMatch[1].includes("cursor-pointer"));
    assert.ok(windingLabelMatch[1].includes("gap-1.5"));
  } finally {
    env.restore();
  }
});

/* ---------------- Unified Run Monitoring Components & Screen Requirements */

test("ActivityInspector renders flat tabs, active selection, headerExtra/subHeader, and handles keyboard navigation", async () => {
  const env = installBrowserEnv("http://localhost:5173/runs/r1");
  try {
    const selected: string[] = [];
    const tabs = [
      { value: "logs", label: "Logs", content: <div>Log body</div> },
      { value: "events", label: "Events", content: <div>Event body</div> },
      { value: "attempts", label: "Attempts", content: <div>Attempt body</div> },
    ];
    const html = renderToStaticMarkup(
      <ActivityInspector
        tabs={tabs}
        value="logs"
        onValueChange={(v) => selected.push(v)}
        headerExtra={<span>Auto-follow</span>}
        subHeader={<div>Attempt picker</div>}
      />,
    );
    assert.ok(html.includes('role="tablist"'));
    assert.ok(html.includes('role="tabpanel"'));
    assert.ok(html.includes('aria-selected="true"'));
    assert.ok(html.includes("Auto-follow"));
    assert.ok(html.includes("Attempt picker"));
    assert.ok(html.includes("Log body"));
    assert.ok(!html.includes("<details"));

    // Interactive mount verifies keyboard navigation (ArrowRight, ArrowLeft, Home, End)
    const mounted = await mountWithQuery(
      <ActivityInspector tabs={tabs} value="logs" onValueChange={(v) => selected.push(v)} />,
    );
    const findButtons = (node: typeof mounted.container): Array<typeof mounted.container> => {
      const out: Array<typeof mounted.container> = [];
      if (node.tagName === "BUTTON") out.push(node);
      for (const child of node.childNodes) out.push(...findButtons(child));
      return out;
    };
    const buttons = findButtons(mounted.container);
    assert.equal(buttons.length, 3);
    const dispatchKey = async (btn: typeof mounted.container, key: string) => {
      const propKey = Object.keys(btn).find((k) => k.startsWith("__reactProps$"));
      const props = propKey ? (btn as unknown as Record<string, Record<string, unknown>>)[propKey] : null;
      const onKeyDown = props?.onKeyDown as ((e: { key: string; preventDefault: () => void }) => void) | undefined;
      await act(async () => {
        onKeyDown?.({ key, preventDefault() {} });
      });
    };
    await dispatchKey(buttons[0], "ArrowRight");
    await dispatchKey(buttons[0], "ArrowLeft");
    await dispatchKey(buttons[1], "Home");
    await dispatchKey(buttons[0], "End");
    await dispatchKey(buttons[0], "Enter");
    assert.deepEqual(selected, ["events", "attempts", "logs", "attempts"]);
    await mounted.unmount();
  } finally {
    env.restore();
  }
});

test("LifecycleActionBar renders primary buttons and Radix DropdownMenu overflow with confirm gating", async () => {
  const env = installBrowserEnv("http://localhost:5173/runs/r1");
  try {
    const called: string[] = [];
    const html = renderToStaticMarkup(
      <LifecycleActionBar
        leading={<span>Status pill</span>}
        primaryActions={[
          { id: "stop", label: "Request stop", variant: "danger", onSelect: () => called.push("stop") },
          { id: "resume", label: "Resume", onSelect: () => called.push("resume") },
        ]}
        overflowActions={[
          { id: "retry", label: "Retry", confirm: "Retry this run?", onSelect: () => called.push("retry") },
        ]}
      />,
    );
    assert.ok(html.includes("Status pill"));
    assert.ok(html.includes("Request stop"));
    assert.ok(html.includes("Resume"));
    assert.ok(html.includes("More actions"));
    assert.ok(html.includes('data-slot="dropdown-menu-trigger"'));
    assert.ok(!html.includes("<details"));

    // Confirm returning false suppresses action; returning true invokes it
    (globalThis.window as unknown as { confirm: () => boolean }).confirm = () => false;
    const mounted = await mountWithQuery(
      <LifecycleActionBar
        primaryActions={[
          { id: "stop", label: "Request stop", confirm: "Stop now?", onSelect: () => called.push("stop") },
        ]}
      />,
    );
    const findButtons = (node: typeof mounted.container): Array<typeof mounted.container> => {
      const out: Array<typeof mounted.container> = [];
      if (node.tagName === "BUTTON") out.push(node);
      for (const child of node.childNodes) out.push(...findButtons(child));
      return out;
    };
    const clickButton = async (btn: typeof mounted.container) => {
      const propKey = Object.keys(btn).find((k) => k.startsWith("__reactProps$"));
      const props = propKey ? (btn as unknown as Record<string, Record<string, unknown>>)[propKey] : null;
      const onClick = props?.onClick as (() => void) | undefined;
      await act(async () => {
        onClick?.();
      });
    };
    const [stopBtn] = findButtons(mounted.container);
    await clickButton(stopBtn);
    assert.deepEqual(called, []);
    (globalThis.window as unknown as { confirm: () => boolean }).confirm = () => true;
    await clickButton(stopBtn);
    assert.deepEqual(called, ["stop"]);
    await mounted.unmount();
  } finally {
    env.restore();
  }
});

test("DownloadActionButton shows loading state, catches errors inline with Retry, and recovers on retry", async () => {
  const env = installBrowserEnv("http://localhost:5173/runs/r1");
  try {
    let attempts = 0;
    let resolvePending: (() => void) | null = null;
    const onDownload = () => {
      attempts += 1;
      if (attempts === 1) {
        return Promise.reject(new Error("Download timed out"));
      }
      return new Promise<void>((resolve) => {
        resolvePending = resolve;
      });
    };
    const mounted = await mountWithQuery(<DownloadActionButton onDownload={onDownload} />);
    const findButtons = (node: typeof mounted.container): Array<typeof mounted.container> => {
      const out: Array<typeof mounted.container> = [];
      if (node.tagName === "BUTTON") out.push(node);
      for (const child of node.childNodes) out.push(...findButtons(child));
      return out;
    };
    const clickButton = async (btn: typeof mounted.container) => {
      const propKey = Object.keys(btn).find((k) => k.startsWith("__reactProps$"));
      const props = propKey ? (btn as unknown as Record<string, Record<string, unknown>>)[propKey] : null;
      const onClick = props?.onClick as (() => void) | undefined;
      await act(async () => {
        onClick?.();
        await Promise.resolve();
        await Promise.resolve();
      });
    };

    // First click fails -> inline alert with Retry
    await clickButton(findButtons(mounted.container)[0]);
    assert.ok(mounted.container.textContent.includes("Download timed out"));
    assert.ok(mounted.container.textContent.includes("Retry"));

    // Second click enters loading state ("Downloading…"), then resolves cleanly
    const retryBtn = findButtons(mounted.container).find((b) => b.textContent.includes("Retry"))!;
    await clickButton(retryBtn);
    assert.ok(mounted.container.textContent.includes("Downloading…"));
    assert.ok(!mounted.container.textContent.includes("Download timed out"));
    await act(async () => {
      resolvePending?.();
      await Promise.resolve();
    });
    assert.ok(mounted.container.textContent.includes("Download"));
    assert.ok(!mounted.container.textContent.includes("Downloading…"));
    await mounted.unmount();
  } finally {
    env.restore();
  }
});

test("RunsScreen and RunsRail support cursor-backed Load more pagination without losing page 1", async () => {
  const env = installBrowserEnv("http://localhost:5173/runs");
  const project: Project = {
    id: "p1",
    slug: "p1",
    name: "P1",
    description: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    role: "operator",
  };
  const page1Run = {
    ...makePollingFixtures("COMPLETED", "COMPLETED", "complete").runDetail,
    id: "r-page-1",
    name: "Page One Run",
  };
  const page2Run = {
    ...makePollingFixtures("FAILED", "FAILED", "failed").runDetail,
    id: "r-page-2",
    name: "Page Two Run",
  };

  let failCursor = false;
  const fetchStub = stubFetch((input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes("cursor=cur-2")) {
      if (failCursor) return new Response(JSON.stringify({ detail: "Cursor expired" }), { status: 500 });
      return jsonResponse({ runs: [page2Run], total: 2, next_cursor: null });
    }
    if (url.includes("/runs")) {
      return jsonResponse({ runs: [page1Run], total: 2, next_cursor: "cur-2" });
    }
    if (url.includes("/projects")) return jsonResponse({ projects: [project] });
    return jsonResponse({});
  });

  try {
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [project] });
    qc.setQueryData(["runs", "p1", "", ""], { runs: [page1Run], total: 2, next_cursor: "cur-2" });
    const mounted = await mountWithQuery(
      <ProjectProvider>
        <RunsScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(mounted.container.textContent.includes("Page One Run"));
    assert.ok(mounted.container.textContent.includes("Load more"));

    const findButtons = (node: typeof mounted.container): Array<typeof mounted.container> => {
      const out: Array<typeof mounted.container> = [];
      if (node.tagName === "BUTTON") out.push(node);
      for (const child of node.childNodes) out.push(...findButtons(child));
      return out;
    };
    const clickButton = async (btn: typeof mounted.container) => {
      const propKey = Object.keys(btn).find((k) => k.startsWith("__reactProps$"));
      const props = propKey ? (btn as unknown as Record<string, Record<string, unknown>>)[propKey] : null;
      const onClick = props?.onClick as (() => void) | undefined;
      await act(async () => {
        onClick?.();
        await Promise.resolve();
        await Promise.resolve();
        await Promise.resolve();
      });
    };

    // Error on Load more surfaces inline error while keeping page 1 intact
    failCursor = true;
    const loadMoreBtn = findButtons(mounted.container).find((b) => b.textContent.includes("Load more"))!;
    await clickButton(loadMoreBtn);
    assert.ok(mounted.container.textContent.includes("Page One Run"));
    assert.ok(mounted.container.textContent.includes("Load more"));

    // Retry succeeds -> appends page 2 and hides Load more
    failCursor = false;
    const retryLoadMore = findButtons(mounted.container).find((b) => b.textContent.includes("Load more"))!;
    await clickButton(retryLoadMore);
    assert.ok(mounted.container.textContent.includes("Page One Run"));
    assert.ok(mounted.container.textContent.includes("Page Two Run"));
    assert.ok(!mounted.container.textContent.includes("Load more"));
    await mounted.unmount();

    // RunsRail also renders Load more when next_cursor is present
    const railQc = makeQueryClient();
    railQc.setQueryData(["projects", "dev"], { projects: [project] });
    railQc.setQueryData(["runs", "p1", "", ""], { runs: [page1Run], total: 2, next_cursor: "cur-2" });
    const railHtml = renderWithQuery(
      <ProjectProvider>
        <RunsRail currentId="r-page-1" />
      </ProjectProvider>,
      railQc,
    );
    assert.ok(railHtml.includes("Page One Run"));
    assert.ok(railHtml.includes("Load more"));
  } finally {
    fetchStub.restore();
    env.restore();
  }
});

test("RunScreen opens Logs immediately on RUNNING job without outer details and uses flat ActivityInspector", () => {
  const env = installBrowserEnv("http://localhost:5173/runs/r-live");
  const project: Project = {
    id: "p1",
    slug: "p1",
    name: "P1",
    description: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    role: "operator",
  };
  const { runDetail, monitoring } = makePollingFixtures("RUNNING", "RUNNING", "running");
  const qc = makeQueryClient();
  qc.setQueryData(["projects", "dev"], { projects: [project] });
  qc.setQueryData(["run", "p1", "r-live"], { ...runDetail, id: "r-live", allowed_actions: ["stop", "cancel"] });
  qc.setQueryData(["run-state", "p1", "r-live"], {
    state: "RUNNING",
    execution_state: "RUNNING",
    numerical_state: "UNMEASURED",
    publication_state: "UNPUBLISHED",
    physical_review: "UNREVIEWED",
    revision: 1,
    allowed_actions: ["stop", "cancel"],
  });
  qc.setQueryData(["run-logs", "p1", "r-live", "both", ""], {
    stream: "both",
    data: "",
    offset: 0,
    next_offset: 0,
    updated_at: 1_700_000_000,
  });
  qc.setQueryData(["run-monitoring", "p1", "r-live", ""], monitoring);
  try {
    const html = renderWithQuery(
      <ProjectProvider>
        <RunScreen runId="r-live" />
      </ProjectProvider>,
      qc,
    );
    assert.ok(html.includes('role="tablist"'));
    assert.ok(html.includes('role="tabpanel"'));
    assert.ok(html.includes('aria-selected="true"'));
    assert.ok(html.includes("Logs"));
    assert.ok(html.includes("Events"));
    assert.ok(html.includes("More actions"));
    assert.ok(!html.includes("Activity ·"));
  } finally {
    env.restore();
  }
});

test("NativeRunMonitor exposes Resume and Verify gated by role and metadata, sending Idempotency-Key headers", async () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-extractor");
  const project: Project = {
    id: "p1",
    slug: "p1",
    name: "P1",
    description: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    role: "operator",
  };
  const fetchStub = stubFetch((input) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes("/report")) {
      return jsonResponse({ terminal: true, elapsed_s: 30, stages: ["field"], warnings: [], errors: [] });
    }
    if (url.includes("/events")) {
      return jsonResponse({ terminal: true, events: [] });
    }
    if (url.includes("/attempts")) {
      return jsonResponse({ attempts: [], next_cursor: null });
    }
    if (url.includes("/r1")) {
      return jsonResponse({
        run_id: "r1",
        attempt_id: "a2",
        operation: "run",
        command: "run",
        status: "PAUSED",
        binary_sha256: "b".repeat(64),
        manifest_sha256: "m".repeat(64),
        products: {},
      });
    }
    return jsonResponse({});
  });

  try {
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [project] });
    qc.setQueryData(["engine", "p1", "r1"], {
      run_id: "r1",
      attempt_id: "a1",
      operation: "run",
      command: "run",
      status: "PAUSED",
      binary_sha256: "b".repeat(64),
      manifest_sha256: "m".repeat(64),
      products: {},
    });
    qc.setQueryData(["engine-runtime"], {
      operations: [{ invocation: "run", resume: true, verify: true }],
    });
    qc.setQueryData(["engine-report", "p1", "r1", "a1"], {
      terminal: false,
      elapsed_s: 30,
      stages: ["field"],
      warnings: [],
      errors: [],
    });
    qc.setQueryData(["engine-events-monitor", "p1", "r1", "a1", 0], { terminal: false, events: [] });

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId="p1" runId="r1" title="Native job" />
      </ProjectProvider>,
      qc,
    );
    try {
      assert.ok(mounted.container.textContent.includes("Resume"));
      assert.ok(mounted.container.textContent.includes("Verify"));

      const findButtons = (node: typeof mounted.container): Array<typeof mounted.container> => {
        const out: Array<typeof mounted.container> = [];
        if (node.tagName === "BUTTON") out.push(node);
        for (const child of node.childNodes) out.push(...findButtons(child));
        return out;
      };
      const clickButton = async (btn: typeof mounted.container) => {
        const propKey = Object.keys(btn).find((k) => k.startsWith("__reactProps$"));
        const props = propKey ? (btn as unknown as Record<string, Record<string, unknown>>)[propKey] : null;
        const onClick = props?.onClick as (() => void) | undefined;
        await act(async () => {
          onClick?.();
          await Promise.resolve();
          await Promise.resolve();
        });
      };

      const resumeBtn = findButtons(mounted.container).find((b) => b.textContent.includes("Resume"))!;
      await clickButton(resumeBtn);
      const verifyBtn = findButtons(mounted.container).find((b) => b.textContent.includes("Verify"))!;
      await clickButton(verifyBtn);

      const postCalls = fetchStub.calls.filter((c) => c.init?.method === "POST");
      const resumeCall = postCalls.find((c) => String(c.init?.body ?? "").includes('"resume"'));
      const verifyCall = postCalls.find((c) => String(c.init?.body ?? "").includes('"verify"'));
      assert.ok(resumeCall);
      assert.ok(verifyCall);
      assert.ok(new Headers(resumeCall.init?.headers).get("Idempotency-Key"));
      assert.ok(new Headers(verifyCall.init?.headers).get("Idempotency-Key"));
    } finally {
      await mounted.unmount();
    }

    // Viewer role hides Resume and Verify
    const viewerQc = makeQueryClient();
    viewerQc.setQueryData(["projects", "dev"], { projects: [{ ...project, role: "viewer" }] });
    viewerQc.setQueryData(["engine", "p1", "r1"], {
      run_id: "r1",
      attempt_id: "a1",
      operation: "run",
      command: "run",
      status: "PAUSED",
      binary_sha256: "b".repeat(64),
      manifest_sha256: "m".repeat(64),
      products: {},
    });
    viewerQc.setQueryData(["engine-runtime"], {
      operations: [{ invocation: "run", resume: true, verify: true }],
    });
    const viewerHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId="p1" runId="r1" title="Native job" />
      </ProjectProvider>,
      viewerQc,
    );
    assert.ok(!viewerHtml.includes(">Resume<"));
    assert.ok(!viewerHtml.includes(">Verify<"));
    assert.ok(!viewerHtml.includes("Resume and verify options"));

    // showContinueOptions={false} hides the options disclosure while keeping header Resume/Verify
    const noOptsQc = makeQueryClient();
    noOptsQc.setQueryData(["projects", "dev"], { projects: [project] });
    noOptsQc.setQueryData(["engine", "p1", "r1"], {
      run_id: "r1",
      attempt_id: "a1",
      operation: "run",
      command: "run",
      status: "PAUSED",
      binary_sha256: "b".repeat(64),
      manifest_sha256: "m".repeat(64),
      products: {},
    });
    noOptsQc.setQueryData(["engine-runtime"], {
      operations: [{ invocation: "run", budget: "iterations", resume: true, resume_stages: true, verify: true }],
    });
    const noOptsHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId="p1" runId="r1" title="Native job" showContinueOptions={false} />
      </ProjectProvider>,
      noOptsQc,
    );
    assert.ok(noOptsHtml.includes(">Resume<"));
    assert.ok(noOptsHtml.includes(">Verify<"));
    assert.ok(!noOptsHtml.includes("Resume and verify options"));
  } finally {
    fetchStub.restore();
    env.restore();
  }
});

test("NativeRunMonitor submits continuation options, resets fields on success, scopes idempotency keys to options, and displays stop-requested feedback", async () => {
  const env = installBrowserEnv("http://localhost:5173/engine?run=r1");
  const prevConfirm = globalThis.window.confirm;
  globalThis.window.confirm = () => true;
  const project: Project = {
    id: "p1",
    slug: "p1",
    name: "P1",
    description: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    role: "operator",
  };
  const runOperation = {
    invocation: "run",
    budget: "iterations",
    stages: true,
    resume: true,
    resume_stages: true,
    keep_sweeps: true,
    verify: true,
  };

  let failResumeCount = 2;
  let currentRunStatus: "PAUSED" | "RUNNING" | "STOP_REQUESTED" = "PAUSED";
  const fetchStub = stubFetch((input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (url.includes("/operations")) {
      return jsonResponse({ operations: [runOperation], native_operations: [runOperation] });
    }
    if (url.includes("/projects") && !url.includes("/engine")) {
      return jsonResponse({ projects: [project] });
    }
    if (url.includes("/report")) {
      return jsonResponse({ terminal: true, elapsed_s: 30, stages: ["prepare", "field"], warnings: [], errors: [] });
    }
    if (url.includes("/events")) {
      return jsonResponse({ terminal: true, events: [] });
    }
    if (url.includes("/attempts")) {
      return jsonResponse({ attempts: [], next_cursor: null });
    }
    if ((url.includes("/r1") || url.includes("/r-err-1")) && init?.method === "POST") {
      const parsed = JSON.parse(String(init.body ?? "{}")) as { action?: string };
      if (parsed.action === "resume" && (url.includes("/r-err-1") || failResumeCount > 0)) {
        if (url.includes("/r1")) failResumeCount -= 1;
        return new Response(JSON.stringify({ code: "TEMP_ERROR", message: "try again" }), {
          status: 503,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (parsed.action === "stop") {
        return jsonResponse({
          run_id: "r1",
          attempt_id: "a1",
          operation: "run",
          command: "sprezzatura run",
          status: "STOP_REQUESTED",
          binary_sha256: "b".repeat(64),
          manifest_sha256: "m".repeat(64),
          products: {},
        });
      }
      return jsonResponse({
        run_id: "r1",
        attempt_id: "a1",
        operation: "run",
        command: "sprezzatura run",
        status: currentRunStatus,
        binary_sha256: "b".repeat(64),
        manifest_sha256: "m".repeat(64),
        products: {},
      });
    }
    if (url.includes("/r1")) {
      return jsonResponse({
        run_id: "r1",
        attempt_id: "a1",
        operation: "run",
        command: "sprezzatura run",
        status: currentRunStatus,
        binary_sha256: "b".repeat(64),
        manifest_sha256: "m".repeat(64),
        products: {},
      });
    }
    return jsonResponse({});
  });

  const findByTag = (
    node: { tagName?: string; childNodes: Array<{ tagName?: string; childNodes: unknown[] }> },
    tag: string,
  ): Array<typeof node> => {
    const out: Array<typeof node> = [];
    if (node.tagName === tag) out.push(node);
    for (const child of node.childNodes) {
      out.push(...findByTag(child as typeof node, tag));
    }
    return out;
  };
  const getReactProps = (node: unknown): Record<string, unknown> | null => {
    if (!node || typeof node !== "object") return null;
    const key = Object.keys(node).find((k) => k.startsWith("__reactProps$"));
    return key ? ((node as Record<string, Record<string, unknown>>)[key] ?? null) : null;
  };

  try {
    const qc = makeQueryClient();
    qc.setQueryData(["projects", "dev"], { projects: [project] });
    qc.setQueryData(["engine", "p1", "r1"], {
      run_id: "r1",
      attempt_id: "a1",
      operation: "run",
      command: "sprezzatura run",
      status: "PAUSED",
      binary_sha256: "b".repeat(64),
      manifest_sha256: "m".repeat(64),
      products: {},
    });
    qc.setQueryData(["engine-runtime"], {
      operations: [runOperation],
      native_operations: [runOperation],
    });
    qc.setQueryData(["engine-report", "p1", "r1", "a1"], {
      terminal: true,
      elapsed_s: 30,
      stages: ["prepare", "field"],
      warnings: [],
      errors: [],
    });
    qc.setQueryData(["engine-events-monitor", "p1", "r1", "a1", 0], { terminal: true, events: [] });

    const mounted = await mountWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId="p1" runId="r1" title="Engine run" />
      </ProjectProvider>,
      qc,
    );
    try {
      const inputs = findByTag(mounted.container, "INPUT");
      const selects = findByTag(mounted.container, "SELECT");
      assert.equal(selects.length, 1);
      assert.equal(inputs.length, 3);

      const triggerChange = async (el: unknown, value: string) => {
        const onChange = getReactProps(el)?.onChange as ((e: { target: { value: string } }) => void) | undefined;
        await act(async () => {
          onChange?.({ target: { value } });
          await Promise.resolve();
        });
      };
      const clickButton = async (label: string) => {
        const btn = findByTag(mounted.container, "BUTTON").find(
          (b) => (b as unknown as { textContent: string }).textContent.trim() === label,
        )!;
        const onClick = getReactProps(btn)?.onClick as (() => void) | undefined;
        await act(async () => {
          onClick?.();
          await Promise.resolve();
          await Promise.resolve();
          await Promise.resolve();
        });
      };

      // Populate options: until="field", budget="1500", keep="3"
      await triggerChange(selects[0], "field");
      await triggerChange(inputs[0], "1500");
      await triggerChange(inputs[1], "3");

      // First Resume attempt fails (503) -> second identical retry reuses Idempotency-Key
      await clickButton("Resume");
      await clickButton("Resume");
      // Change budget -> fresh Idempotency-Key and succeeds (failResumeCount is now 0)
      await triggerChange(inputs[0], "2000");
      await clickButton("Resume");

      const resumePosts = fetchStub.calls.filter(
        (c) => c.init?.method === "POST" && String(c.init?.body ?? "").includes('"resume"'),
      );
      assert.equal(resumePosts.length, 3);
      const key1 = new Headers(resumePosts[0].init?.headers).get("Idempotency-Key");
      const key2 = new Headers(resumePosts[1].init?.headers).get("Idempotency-Key");
      const key3 = new Headers(resumePosts[2].init?.headers).get("Idempotency-Key");
      assert.ok(key1 && key2 && key3);
      assert.equal(key1, key2);
      assert.notEqual(key2, key3);
      assert.deepEqual(JSON.parse(String(resumePosts[2].init?.body)), {
        action: "resume",
        iterations: 2000,
        keep_sweeps: 3,
        until: "field",
      });

      // Fields reset on success
      assert.equal((getReactProps(selects[0])?.value as string) ?? "", "");
      assert.equal((getReactProps(inputs[0])?.value as string) ?? "", "");
      assert.equal((getReactProps(inputs[1])?.value as string) ?? "", "");

      // Enter verification chunk and click Verify
      await triggerChange(inputs[2], "32");
      await clickButton("Verify");
      const verifyPosts = fetchStub.calls.filter(
        (c) => c.init?.method === "POST" && String(c.init?.body ?? "").includes('"verify"'),
      );
      assert.equal(verifyPosts.length, 1);
      assert.deepEqual(JSON.parse(String(verifyPosts[0].init?.body)), { action: "verify", chunk: 32 });
      assert.equal((getReactProps(inputs[2])?.value as string) ?? "", "");
    } finally {
      await mounted.unmount();
    }

    // Stop-requested feedback renders for STOP_REQUESTED status and hides Resume/Verify
    const stopQc = makeQueryClient();
    stopQc.setQueryData(["projects", "dev"], { projects: [project] });
    stopQc.setQueryData(["engine-runtime"], {
      operations: [runOperation],
      native_operations: [runOperation],
    });
    stopQc.setQueryData(["engine", "p1", "r1"], {
      run_id: "r1",
      attempt_id: "a1",
      operation: "run",
      command: "sprezzatura run",
      status: "STOP_REQUESTED",
      binary_sha256: "b".repeat(64),
      manifest_sha256: "m".repeat(64),
      products: {},
    });
    const stopReqHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId="p1" runId="r1" title="Engine run" />
      </ProjectProvider>,
      stopQc,
    );
    assert.ok(stopReqHtml.includes("Stop requested. Waiting for the worker."));
    assert.ok(!stopReqHtml.includes("Request stop"));
    assert.ok(!stopReqHtml.includes(">Resume<"));
    assert.ok(!stopReqHtml.includes(">Verify<"));

    // Confirming Request stop on RUNNING run displays live stop-requested banner until run leaves active status
    currentRunStatus = "RUNNING";
    const liveStopQc = makeQueryClient();
    liveStopQc.setQueryData(["projects", "dev"], { projects: [project] });
    liveStopQc.setQueryData(["engine-runtime"], {
      operations: [runOperation],
      native_operations: [runOperation],
    });
    liveStopQc.setQueryData(["engine", "p1", "r1"], {
      run_id: "r1",
      attempt_id: "a1",
      operation: "run",
      command: "sprezzatura run",
      status: "RUNNING",
      binary_sha256: "b".repeat(64),
      manifest_sha256: "m".repeat(64),
      products: {},
    });
    liveStopQc.setQueryData(["engine-report", "p1", "r1", "a1"], {
      terminal: false,
      elapsed_s: 10,
      stages: ["field"],
      warnings: [],
      errors: [],
    });
    liveStopQc.setQueryData(["engine-events-monitor", "p1", "r1", "a1", 0], { terminal: false, events: [] });

    const liveMounted = await mountWithQuery(
      <ConfirmContext.Provider value={async () => true}>
        <ProjectProvider>
          <NativeRunMonitor projectId="p1" runId="r1" title="Engine run" />
        </ProjectProvider>
      </ConfirmContext.Provider>,
      liveStopQc,
    );
    try {
      assert.ok(!liveMounted.container.textContent.includes("Stop requested. Waiting for the worker."));
      const stopBtn = findByTag(liveMounted.container, "BUTTON").find((b) =>
        (b as unknown as { textContent: string }).textContent.includes("Request stop"),
      )!;
      await act(async () => {
        (getReactProps(stopBtn)?.onClick as (() => void) | undefined)?.();
        await new Promise((resolve) => setTimeout(resolve, 25));
      });
      assert.ok(liveMounted.container.textContent.includes("Stop requested. Waiting for the worker."));

      // Once run transitions to PAUSED, the stop-requested banner disappears
      currentRunStatus = "PAUSED";
      await act(async () => {
        liveStopQc.setQueryData(["engine", "p1", "r1"], {
          run_id: "r1",
          attempt_id: "a1",
          operation: "run",
          command: "sprezzatura run",
          status: "PAUSED",
          binary_sha256: "b".repeat(64),
          manifest_sha256: "m".repeat(64),
          products: {},
        });
        await new Promise((resolve) => setTimeout(resolve, 25));
      });
      assert.ok(!liveMounted.container.textContent.includes("Stop requested. Waiting for the worker."));
      assert.ok(liveMounted.container.textContent.includes("Resume"));
    } finally {
      await liveMounted.unmount();
    }

    // Backend stop_requested: true hides Request stop and shows banner after reload
    const persistedStopQc = makeQueryClient();
    persistedStopQc.setQueryData(["projects", "dev"], { projects: [project] });
    persistedStopQc.setQueryData(["engine-runtime"], {
      operations: [runOperation],
      native_operations: [runOperation],
    });
    persistedStopQc.setQueryData(["engine", "p1", "r-stop"], {
      run_id: "r-stop",
      attempt_id: "a1",
      operation: "run",
      command: "sprezzatura run",
      status: "RUNNING",
      stop_requested: true,
      binary_sha256: "b".repeat(64),
      manifest_sha256: "m".repeat(64),
      products: {},
    });
    const persistedStopHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId="p1" runId="r-stop" title="Engine run" />
      </ProjectProvider>,
      persistedStopQc,
    );
    assert.ok(persistedStopHtml.includes("Stop requested. Waiting for the worker."));
    assert.ok(!persistedStopHtml.includes("Request stop"));

    // AUDIT_FAILED remains resumable and verifiable when manifest_sha256 is present
    const auditQc = makeQueryClient();
    auditQc.setQueryData(["projects", "dev"], { projects: [project] });
    auditQc.setQueryData(["engine-runtime"], {
      operations: [runOperation],
      native_operations: [runOperation],
    });
    auditQc.setQueryData(["engine", "p1", "r-audit"], {
      run_id: "r-audit",
      attempt_id: "a1",
      operation: "run",
      command: "sprezzatura run",
      status: "AUDIT_FAILED",
      binary_sha256: "b".repeat(64),
      manifest_sha256: "m".repeat(64),
      products: {},
    });
    const auditHtml = renderWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId="p1" runId="r-audit" title="Engine run" />
      </ProjectProvider>,
      auditQc,
    );
    assert.ok(auditHtml.includes(">Resume<"));
    assert.ok(auditHtml.includes(">Verify<"));

    // Switching runId clears a prior continueRun error
    const switchQc = makeQueryClient();
    switchQc.setQueryData(["projects", "dev"], { projects: [project] });
    switchQc.setQueryData(["engine-runtime"], {
      operations: [runOperation],
      native_operations: [runOperation],
    });
    for (const rid of ["r-err-1", "r-err-2"]) {
      switchQc.setQueryData(["engine", "p1", rid], {
        run_id: rid,
        attempt_id: "a1",
        operation: "run",
        command: "sprezzatura run",
        status: "PAUSED",
        binary_sha256: "b".repeat(64),
        manifest_sha256: "m".repeat(64),
        products: {},
      });
      switchQc.setQueryData(["engine-report", "p1", rid, "a1"], {
        terminal: true,
        elapsed_s: 5,
        stages: ["field"],
        warnings: [],
        errors: [],
      });
      switchQc.setQueryData(["engine-events-monitor", "p1", rid, "a1", 0], { terminal: true, events: [] });
    }
    const switchMounted = await mountWithQuery(
      <ProjectProvider>
        <NativeRunMonitor projectId="p1" runId="r-err-1" title="Engine run" />
      </ProjectProvider>,
      switchQc,
    );
    try {
      const resumeErrBtn = findByTag(switchMounted.container, "BUTTON").find(
        (b) => (b as unknown as { textContent: string }).textContent.trim() === "Resume",
      )!;
      await act(async () => {
        (getReactProps(resumeErrBtn)?.onClick as (() => void) | undefined)?.();
        await new Promise((resolve) => setTimeout(resolve, 25));
      });
      assert.ok(switchMounted.container.textContent.includes("Studio service is temporarily unavailable"));
      await switchMounted.rerender(
        <ProjectProvider>
          <NativeRunMonitor projectId="p1" runId="r-err-2" title="Engine run" />
        </ProjectProvider>,
      );
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 10));
      });
      assert.ok(!switchMounted.container.textContent.includes("Studio service is temporarily unavailable"));
    } finally {
      await switchMounted.unmount();
    }
  } finally {
    globalThis.window.confirm = prevConfirm;
    fetchStub.restore();
    env.restore();
  }
});

test("MeshFlattenerScreen maps FAILED and STOPPED recent C++ runs via nativeStatusTone", () => {
  const env = installBrowserEnv("http://localhost:5173/mesh-flattener");
  const project: Project = {
    id: "p1",
    slug: "p1",
    name: "P1",
    description: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    role: "operator",
  };
  const qc = makeQueryClient();
  qc.setQueryData(["projects", "dev"], { projects: [project] });
  qc.setQueryData(["mesh-flattener-engine-runs", "p1"], {
    runs: [
      {
        run_id: "eng-failed-1",
        attempt_id: "a1",
        operation: "flatten",
        command: "flatten",
        status: "FAILED",
        binary_sha256: "b".repeat(64),
        products: {},
      },
      {
        run_id: "eng-stopped-2",
        attempt_id: "a2",
        operation: "flatten",
        command: "flatten",
        status: "STOPPED",
        binary_sha256: "b".repeat(64),
        products: {},
      },
    ],
    next_cursor: null,
  });
  qc.setQueryData(["mesh-flattener-resources", "p1"], { resources: [] });
  qc.setQueryData(["engine-capabilities"], { engine: { cudss_authorized: true } });

  try {
    const html = renderWithQuery(
      <ProjectProvider>
        <MeshFlattenerScreen />
      </ProjectProvider>,
      qc,
    );
    assert.ok(html.includes("eng-failed-1"));
    assert.ok(html.includes("eng-stopped-2"));
    // FAILED uses bad (rose) tone, STOPPED uses warn (amber) tone rather than neutral
    assert.match(html, /rose[^>]*>FAILED</);
    assert.match(html, /amber[^>]*>STOPPED</);
  } finally {
    env.restore();
  }
});

test("interactive header controls and ObservationRow standardize borders on border-input", () => {
  const env = installBrowserEnv("http://localhost:5173/resources");
  const project: Project = {
    id: "p1",
    slug: "p1",
    name: "Default project",
    description: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    role: "operator",
  };
  const qc = makeQueryClient();
  qc.setQueryData(["projects", "dev"], { projects: [project] });

  try {
    const toggleHtml = renderToStaticMarkup(<StudioViewToggle />);
    assert.match(toggleHtml, /aria-label="Studio view"/);
    assert.ok(toggleHtml.includes("border-input"), "StudioViewToggle uses border-input");
    assert.ok(!toggleHtml.includes("border-border"), "StudioViewToggle does not use border-border");

    const shellHtml = renderWithQuery(
      <ProjectProvider>
        <Shell>
          <div>body</div>
        </Shell>
      </ProjectProvider>,
      qc,
    );
    assert.match(shellHtml, /inline-flex items-center rounded-md border border-input bg-card/);
    assert.match(shellHtml, /h-3\.5 w-px bg-input/);

    const obsHtml = renderToStaticMarkup(
      <ObservationRow label="Lasagna" detail="Sheet predictions" mode="infer" onMode={() => {}}>
        <span>reuse</span>
      </ObservationRow>,
    );
    assert.ok(obsHtml.includes("border-white bg-secondary"), "Selected radio card keeps border-white");
    assert.ok(obsHtml.includes("border-input hover:border-stone-400"), "Unselected radio card uses border-input");
  } finally {
    env.restore();
  }
});

test("shared inset focus ring utility covers clipped Disclosure triggers and Shell project switcher", () => {
  const cardHtml = renderToStaticMarkup(
    <Disclosure summary="Mesh details and diagnostics" variant="card">
      <p>Details</p>
    </Disclosure>,
  );
  assert.ok(cardHtml.includes("overflow-hidden"));
  assert.ok(cardHtml.includes(INSET_FOCUS_RING));

  const borderedHtml = renderToStaticMarkup(
    <Disclosure summary="Register Zarr stream" variant="bordered">
      <p>Stream</p>
    </Disclosure>,
  );
  assert.ok(borderedHtml.includes("overflow-hidden"));
  assert.ok(borderedHtml.includes(INSET_FOCUS_RING));

  const subtleHtml = renderToStaticMarkup(
    <Disclosure summary="Event details" variant="subtle">
      <p>Event</p>
    </Disclosure>,
  );
  assert.ok(!subtleHtml.includes("overflow-hidden"));
  assert.ok(!subtleHtml.includes(INSET_FOCUS_RING));

  const env = installBrowserEnv("http://localhost:5173/viewer");
  const project: Project = {
    id: "p1",
    slug: "p1",
    name: "Scroll 1",
    description: null,
    created_by: "dev",
    created_at: "2026-01-01T00:00:00Z",
    role: "admin",
  };
  const qc = makeQueryClient();
  qc.setQueryData(["projects", "dev"], { projects: [project] });
  try {
    const shellHtml = renderWithQuery(
      <ProjectProvider>
        <Shell>
          <div>Content</div>
        </Shell>
      </ProjectProvider>,
      qc,
    );
    const selectMatch = shellHtml.match(/<select[^>]*aria-label="Active project"[^>]*>/);
    const newButtonMatch = shellHtml.match(/<button[^>]*aria-label="New project"[^>]*>/);
    assert.ok(selectMatch?.[0].includes(INSET_FOCUS_RING), "Active project select must use inset focus ring");
    assert.ok(
      !selectMatch?.[0].includes("focus-visible:outline-amber-300"),
      "Active project select must not use outset amber outline",
    );
    assert.ok(newButtonMatch?.[0].includes(INSET_FOCUS_RING), "New project button must use inset focus ring");
    assert.ok(
      !newButtonMatch?.[0].includes("focus-visible:outline-amber-300"),
      "New project button must not use outset amber outline",
    );
  } finally {
    env.restore();
  }
});
