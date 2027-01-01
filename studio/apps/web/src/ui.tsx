import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ButtonHTMLAttributes,
  type InputHTMLAttributes,
  type ReactNode,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
} from "react";
import { useQuery } from "@tanstack/react-query";
import { api, studioUser } from "./api/client";
import type { Project } from "./api/types";
import { describeError } from "./errorRecovery";
import { isNativeEngine, Link, navigate, NATIVE_REDIRECT_SCREENS, matchRoute, routeTitle, useLocation } from "./router";
import { Button as ShadcnButton } from "./components/ui/button";
import { Input as ShadcnInput } from "./components/ui/input";
import { Textarea as ShadcnTextarea } from "./components/ui/textarea";
import { NativeSelect } from "./components/ui/native-select";
import { Card, CardContent, CardHeader, CardTitle } from "./components/ui/card";
import { Badge as ShadcnBadge } from "./components/ui/badge";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "./components/ui/alert-dialog";
import { Sheet, SheetContent, SheetTitle, SheetTrigger } from "./components/ui/sheet";
import { ToggleGroup, ToggleGroupItem } from "./components/ui/toggle-group";
import {
  Play,
  Layers,
  Eye,
  Box,
  BookOpen,
  SlidersHorizontal,
  Compass,
  FlaskConical,
  Settings,
  PanelLeft,
  ChevronRight,
  FoldHorizontal,
  TriangleAlert,
} from "lucide-react";

export type Tone = "good" | "warn" | "bad" | "info" | "neutral";

const TONES: Record<Tone, string> = {
  good: "border-teal-400/30 bg-teal-400/10 text-teal-200",
  warn: "border-amber-400/30 bg-amber-400/10 text-amber-200",
  bad: "border-rose-400/30 bg-rose-400/10 text-rose-200",
  info: "border-sky-400/30 bg-sky-400/10 text-sky-200",
  neutral: "border-white/10 bg-white/5 text-stone-300",
};

export function Badge({ children, tone = "neutral", title }: { children: ReactNode; tone?: Tone; title?: string }) {
  return (
    <ShadcnBadge
      title={title}
      variant="outline"
      className={`rounded-md px-2 py-0.5 text-xs font-medium ${TONES[tone]}`}
    >
      {children}
    </ShadcnBadge>
  );
}

const GOOD = new Set([
  "COMPLETED",
  "COMPLETE",
  "READY",
  "AVAILABLE",
  "PUBLISHED",
  "VERIFIED",
  "ONLINE",
  "QUALIFIED",
  "SUCCEEDED",
  "OK",
]);
const WARN = new Set([
  "PENDING",
  "QUEUED",
  "RUNNING",
  "DISPATCHED",
  "STOP_REQUESTED",
  "IMPORTING",
  "PLANNING",
  "UNMEASURED",
  "UNVALIDATED",
  "UNQUALIFIED",
  "STALE",
  "CLAIMED",
  "LAUNCHING",
  "RECONCILING",
  "FROZEN",
]);
const BAD = new Set([
  "FAILED",
  "INVALID",
  "ERROR",
  "QUARANTINED",
  "EXPIRED",
  "EXITED_NO_RECEIPT",
  "RECONCILIATION_REQUIRED",
  "CANCELLED",
  "STOPPED",
  "MISSING",
  "OFFLINE",
  "BLOCKED",
  "UNKNOWN",
]);

export function stateTone(state?: string | null): Tone {
  if (!state) return "neutral";
  const key = state.toUpperCase();
  if (GOOD.has(key)) return "good";
  if (WARN.has(key)) return "warn";
  if (BAD.has(key)) return "bad";
  return "neutral";
}

type ButtonVariant = "primary" | "subtle" | "ghost" | "danger";

const BUTTONS = {
  primary: "default",
  subtle: "outline",
  ghost: "ghost",
  danger: "destructive",
} as const;

export function Button({
  variant = "subtle",
  size = "md",
  className = "",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: ButtonVariant; size?: "sm" | "md"; asChild?: boolean }) {
  return (
    <ShadcnButton
      type="button"
      {...props}
      variant={BUTTONS[variant]}
      size={size === "sm" ? "sm" : "lg"}
      className={className}
    />
  );
}

export function Input({ className = "", ...props }: InputHTMLAttributes<HTMLInputElement>) {
  return <ShadcnInput {...props} className={`h-10 bg-black/20 dark:bg-black/20 ${className}`} />;
}

export function Select({ className = "", children, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <NativeSelect {...props} className={`h-10 bg-black/20 dark:bg-black/20 ${className}`}>
      {children}
    </NativeSelect>
  );
}

export function Textarea({ className = "", ...props }: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return <ShadcnTextarea {...props} className={`bg-black/20 font-mono text-xs ${className}`} />;
}

export function Field({
  label,
  hint,
  error,
  children,
}: {
  label: string;
  hint?: string;
  error?: string;
  children: ReactNode;
}) {
  return (
    <label className="block space-y-1.5">
      <span className="flex items-baseline justify-between gap-3">
        <span className="text-sm font-medium text-stone-200">{label}</span>
      </span>
      {children}
      {hint ? <span className="block text-xs leading-5 text-muted-foreground">{hint}</span> : null}
      {error ? <span className="block text-xs text-rose-300">{error}</span> : null}
    </label>
  );
}

export function Panel({
  title,
  actions,
  children,
  className = "",
  icon,
}: {
  title?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  icon?: ReactNode;
}) {
  return (
    <Card className={`min-w-0 gap-0 py-0 ${className}`}>
      {title || actions ? (
        <CardHeader className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-5 py-4">
          <CardTitle
            role="heading"
            aria-level={2}
            className="flex min-w-0 items-center gap-3 text-xl font-semibold tracking-tight"
          >
            {icon ? (
              <span className="shrink-0 text-muted-foreground" aria-hidden="true">
                {icon}
              </span>
            ) : null}
            <div className="min-w-0">{title}</div>
          </CardTitle>
          <div className="flex items-center gap-2">{actions}</div>
        </CardHeader>
      ) : null}
      <CardContent className="p-5">{children}</CardContent>
    </Card>
  );
}

export function PageHeader({
  title,
  eyebrow,
  description,
  actions,
}: {
  title: ReactNode;
  eyebrow?: string;
  description?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className="mb-4 flex flex-wrap items-end justify-between gap-4">
      <div>
        {eyebrow ? <p className="mb-1 text-xs text-muted-foreground">{eyebrow}</p> : null}
        <h1 className="text-[32px] leading-tight font-semibold tracking-tight">{title}</h1>
        {description ? <p className="mt-1 max-w-3xl text-sm leading-6 text-muted-foreground">{description}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </div>
  );
}

export function Stat({
  label,
  value,
  detail,
  tone,
  icon,
}: {
  label: string;
  value: ReactNode;
  detail?: ReactNode;
  tone?: Tone;
  icon?: ReactNode;
}) {
  return (
    <div className="panel relative px-6 py-5">
      <p className="pr-8 text-base font-medium text-stone-200">{label}</p>
      {icon ? (
        <span className="absolute top-5 right-6 text-stone-300" aria-hidden="true">
          {icon}
        </span>
      ) : null}
      <div
        className={`mt-2 text-3xl font-semibold ${tone === "bad" ? "text-rose-200" : tone === "warn" ? "text-amber-200" : tone === "good" ? "text-teal-200" : "text-stone-100"}`}
      >
        {value}
      </div>
      {detail ? <p className="mt-2 text-sm text-muted-foreground">{detail}</p> : null}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-white/10 px-6 py-10 text-center">
      <p className="text-sm font-medium text-stone-300">{title}</p>
      {children ? <div className="mt-2 text-xs text-muted-foreground">{children}</div> : null}
    </div>
  );
}

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 py-6 text-sm text-stone-400">
      <span className="h-2 w-2 animate-pulse rounded-full bg-amber-300/80" />
      {label}…
    </div>
  );
}

export interface ErrorNoticeAction {
  label: string;
  onClick: () => void;
}

export function ErrorNotice({
  error,
  onRetry,
  retryLabel = "Retry",
  guidance,
  secondaryAction,
}: {
  error: unknown;
  onRetry?: () => void;
  retryLabel?: string;
  guidance?: string;
  secondaryAction?: ErrorNoticeAction;
}) {
  const presentation = describeError(error);
  const body = guidance ?? presentation.guidance;
  const hasRichLayout = Boolean(body || secondaryAction);
  return (
    <div role="alert" className="rounded-lg border border-rose-500/30 bg-rose-950/20 px-4 py-3 text-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          {presentation.code ? (
            <span className="font-mono text-[11px] uppercase tracking-wide text-rose-300/80">{presentation.code}</span>
          ) : null}
          <p className="font-semibold text-rose-200">{presentation.title}</p>
        </div>
        {!hasRichLayout && onRetry ? (
          <Button size="sm" variant="ghost" onClick={onRetry}>
            {retryLabel}
          </Button>
        ) : null}
      </div>
      {body ? <p className="mt-1.5 text-xs leading-relaxed text-stone-300">{body}</p> : null}
      {hasRichLayout && (onRetry || secondaryAction) ? (
        <div className="mt-3 flex flex-wrap items-center gap-2">
          {onRetry ? (
            <Button
              size="sm"
              variant="subtle"
              className="border-rose-500/30 bg-transparent text-rose-200 hover:bg-rose-500/10 hover:text-rose-100"
              onClick={onRetry}
            >
              {retryLabel}
            </Button>
          ) : null}
          {secondaryAction ? (
            <Button size="sm" variant="subtle" onClick={secondaryAction.onClick}>
              {secondaryAction.label}
            </Button>
          ) : null}
        </div>
      ) : null}
      {presentation.technicalDetails ? (
        <details className="mt-2.5 text-xs">
          <summary className="cursor-pointer text-rose-200/75 hover:text-rose-200">Technical details</summary>
          <pre className="mt-1.5 max-h-48 overflow-auto rounded bg-black/30 p-2 font-mono text-[11px] text-rose-100/70">
            {presentation.technicalDetails}
          </pre>
        </details>
      ) : null}
    </div>
  );
}

export function KeyValue({ rows }: { rows: Array<[string, ReactNode]> }) {
  return (
    <dl className="grid gap-x-6 gap-y-2 text-sm sm:grid-cols-2">
      {rows.map(([key, value]) => (
        <div key={key} className="min-w-0">
          <dt className="text-xs font-medium text-muted-foreground">{key}</dt>
          <dd className="break-words text-stone-200">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KiB", "MiB", "GiB", "TiB"];
  let value = bytes;
  let unit = -1;
  do {
    value /= 1024;
    unit += 1;
  } while (value >= 1024 && unit < units.length - 1);
  return `${value.toFixed(value >= 10 ? 1 : 2)} ${units[unit]}`;
}

export function formatDate(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value.endsWith("Z") || value.includes("+") ? value : `${value}Z`);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("en-US", { dateStyle: "medium", timeStyle: "short" });
}

export function pretty(value: unknown): string {
  return JSON.stringify(value, null, 2);
}

/* ------------------------------------------------------------------ confirm */

export type ConfirmTone = "danger" | "default";

export interface ConfirmOptions {
  title: string;
  description: ReactNode;
  details?: ReactNode;
  confirmLabel?: string;
  cancelLabel?: string;
  tone?: ConfirmTone;
}

type ConfirmFn = (options: ConfirmOptions) => Promise<boolean>;

interface PendingConfirm {
  options: ConfirmOptions;
  resolve: (confirmed: boolean) => void;
}

const ConfirmContext = createContext<ConfirmFn | null>(null);

const fallbackConfirm: ConfirmFn = async () => false;

export function ConfirmDialogProvider({ children }: { children: ReactNode }) {
  const [active, setActive] = useState<PendingConfirm | null>(null);
  const activeRef = useRef<PendingConfirm | null>(null);
  const queueRef = useRef<PendingConfirm[]>([]);
  const cancelRef = useRef<HTMLButtonElement | null>(null);

  const advance = useCallback(() => {
    const next = queueRef.current.shift() ?? null;
    activeRef.current = next;
    setActive(next);
  }, []);

  const settle = useCallback(
    (confirmed: boolean) => {
      const current = activeRef.current;
      if (!current) return;
      activeRef.current = null;
      current.resolve(confirmed);
      advance();
    },
    [advance],
  );

  const confirm = useCallback<ConfirmFn>((options) => {
    return new Promise<boolean>((resolve) => {
      const entry: PendingConfirm = { options, resolve };
      if (!activeRef.current) {
        activeRef.current = entry;
        setActive(entry);
      } else {
        queueRef.current.push(entry);
      }
    });
  }, []);

  useEffect(() => {
    return () => {
      if (activeRef.current) {
        activeRef.current.resolve(false);
        activeRef.current = null;
      }
      while (queueRef.current.length) {
        queueRef.current.shift()?.resolve(false);
      }
    };
  }, []);

  const tone = active?.options.tone ?? "default";

  return (
    <ConfirmContext.Provider value={confirm}>
      {children}
      <AlertDialog
        open={Boolean(active)}
        onOpenChange={(open) => {
          if (!open) settle(false);
        }}
      >
        {active ? (
          <AlertDialogContent
            onOpenAutoFocus={(event) => {
              event.preventDefault();
              cancelRef.current?.focus();
            }}
          >
            <AlertDialogHeader>
              <div className="flex items-center gap-2.5">
                {tone === "danger" ? (
                  <TriangleAlert className="size-5 shrink-0 text-amber-400" aria-hidden="true" />
                ) : null}
                <AlertDialogTitle>{active.options.title}</AlertDialogTitle>
              </div>
              <AlertDialogDescription>{active.options.description}</AlertDialogDescription>
            </AlertDialogHeader>
            {active.options.details ? <div>{active.options.details}</div> : null}
            <AlertDialogFooter>
              <AlertDialogCancel
                ref={cancelRef}
                className="border-[#343636] bg-transparent text-stone-200 hover:bg-secondary/70"
                onClick={() => settle(false)}
              >
                {active.options.cancelLabel ?? "Cancel"}
              </AlertDialogCancel>
              <AlertDialogAction
                className={
                  tone === "danger"
                    ? "bg-red-600 text-white hover:bg-red-500 focus-visible:ring-red-500/60"
                    : "bg-primary text-primary-foreground hover:bg-primary/90"
                }
                onClick={() => settle(true)}
              >
                {active.options.confirmLabel ?? "Confirm"}
              </AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        ) : null}
      </AlertDialog>
    </ConfirmContext.Provider>
  );
}

export function useConfirm(): ConfirmFn {
  return useContext(ConfirmContext) ?? fallbackConfirm;
}

/* ------------------------------------------------------------------ project */

interface ProjectState {
  project: Project;
  role: string;
}

const ProjectContext = createContext<ProjectState | null>(null);

const PROJECT_KEY = "studio.project";

export function ProjectProvider({ children }: { children: ReactNode }) {
  const query = useQuery({
    queryKey: ["projects", studioUser()],
    queryFn: () => api<{ projects: Project[] }>("list_projects_v1_projects_get"),
  });
  const [selected, setSelected] = useState(() => localStorage.getItem(PROJECT_KEY) ?? "");

  useEffect(() => {
    if (!query.data) return;
    if (query.data.projects.some((project) => project.id === selected)) return;
    const first = query.data.projects[0];
    if (!first) return;
    localStorage.setItem(PROJECT_KEY, first.id);
    setSelected(first.id);
  }, [query.data, selected]);

  if (query.isPending) return <Loading label="Opening project" />;
  if (query.error) return <ErrorNotice error={query.error} onRetry={() => void query.refetch()} />;
  const project = query.data.projects.find((item) => item.id === selected) ?? query.data.projects[0];
  if (!project) {
    return <Empty title="No project is available">Create one through the API, then reload.</Empty>;
  }
  const value: ProjectState = {
    project,
    role: project.role,
  };
  return <ProjectContext.Provider value={value}>{children}</ProjectContext.Provider>;
}

export function useProject(): ProjectState {
  const value = useContext(ProjectContext);
  if (!value) throw new Error("useProject must be used inside ProjectProvider");
  return value;
}

/* --------------------------------------------------------------------- view */

export type StudioView = "simple" | "expert";

const VIEW_KEY = "studio.view";
const viewListeners = new Set<() => void>();

export function setStudioView(view: StudioView): void {
  localStorage.setItem(VIEW_KEY, view);
  for (const listener of viewListeners) listener();
}

function viewSnapshot(): StudioView {
  return localStorage.getItem(VIEW_KEY) === "expert" ? "expert" : "simple";
}

export function useStudioView(): StudioView {
  return useSyncExternalStore(
    (listener) => {
      viewListeners.add(listener);
      return () => viewListeners.delete(listener);
    },
    viewSnapshot,
    viewSnapshot,
  );
}

/* --------------------------------------------------------------------- nav */

export function StudioViewToggle({
  navigateOnChange = false,
  className = "",
}: {
  navigateOnChange?: boolean;
  className?: string;
}) {
  const view = useStudioView();
  return (
    <ToggleGroup
      type="single"
      value={view}
      aria-label="Studio view"
      className={`rounded-md border border-border p-0.5 ${className}`}
      onValueChange={(mode) => {
        if (mode !== "simple" && mode !== "expert") return;
        setStudioView(mode);
        if (navigateOnChange && mode !== view) navigate(mode === "simple" ? "/simple" : "/");
      }}
    >
      <ToggleGroupItem
        value="simple"
        className="h-8 px-4 text-xs data-[state=on]:bg-primary data-[state=on]:text-primary-foreground"
      >
        Simple
      </ToggleGroupItem>
      <ToggleGroupItem
        value="expert"
        className="h-8 px-4 text-xs data-[state=on]:bg-primary data-[state=on]:text-primary-foreground"
      >
        Expert
      </ToggleGroupItem>
    </ToggleGroup>
  );
}

const NATIVE_WORKSPACE_NAV = [
  ["/engine", "C++ engine", Play],
  ["/runs", "Runs", Layers],
  ["/mesh-extractor", "Mesh extractor", Box],
  ["/mesh-flattener", "Mesh flattener", FoldHorizontal],
  ["/viewer", "Mesh viewer", Eye],
  ["/resources", "Resources", Box],
] as const;

const NATIVE_SYSTEM_NAV = [
  ["/explorer", "Explorer", Compass],
  ["/admin", "Admin & library", Settings],
] as const;

const EXPERT_NAV = [
  ["/", "Catalog", BookOpen],
  ["/resources", "Resources", Box],
  ["/plan", "Plan a run", SlidersHorizontal],
  ["/engine", "C++ engine", Play],
  ["/runs", "Runs", Layers],
  ["/mesh-extractor", "Mesh extractor", Box],
  ["/mesh-flattener", "Mesh flattener", FoldHorizontal],
  ["/viewer", "Mesh viewer", Eye],
  ["/explorer", "Explorer", Compass],
  ["/experiments", "Experiments", FlaskConical],
  ["/admin", "Admin & library", Settings],
] as const;

const SIMPLE_NAV = [
  ["/simple", "WF Builder", Play],
  ["/engine", "C++ engine", Play],
  ["/runs", "Runs", Layers],
  ["/mesh-extractor", "Mesh extractor", Box],
  ["/mesh-flattener", "Mesh flattener", FoldHorizontal],
  ["/viewer", "Mesh viewer", Eye],
  ["/resources", "Assets", Box],
] as const;

export function Shell({ children }: { children: ReactNode }) {
  const location = useLocation();
  const view = useStudioView();
  const native = isNativeEngine();
  const legacyNav = (view === "simple" ? SIMPLE_NAV : EXPERT_NAV).filter(([url]) => url !== "/engine");
  const navGroups = native
    ? [
        { label: "Workspace", items: NATIVE_WORKSPACE_NAV },
        { label: "System", items: NATIVE_SYSTEM_NAV },
      ]
    : [{ label: "Workspace", items: legacyNav }];
  const [mobileOpen, setMobileOpen] = useState(false);
  const [desktopOpen, setDesktopOpen] = useState(true);
  useEffect(() => {
    const desktop = window.matchMedia("(min-width: 1024px)");
    const closeMobile = () => {
      if (desktop.matches) setMobileOpen(false);
    };
    closeMobile();
    desktop.addEventListener("change", closeMobile);
    return () => desktop.removeEventListener("change", closeMobile);
  }, []);
  const pathname = location.split("?")[0];
  const matchedScreen = matchRoute(pathname)?.screen;
  // Simple view: the root opens the WF Builder; run pages belong to Runs.
  const activePath = (to: string) => {
    if (native) {
      if (to === "/engine") {
        return pathname === "/engine" || Boolean(matchedScreen && NATIVE_REDIRECT_SCREENS.has(matchedScreen));
      }
      return pathname === to || pathname.startsWith(`${to}/`);
    }
    if (to === "/") return pathname === "/";
    return (to === "/simple" && pathname === "/") || pathname === to || pathname.startsWith(`${to}/`);
  };
  const current = routeTitle(pathname, { native, view });
  const sidebar = (
    <>
      <Link
        to={native ? "/engine" : view === "simple" ? "/simple" : "/"}
        className="flex items-center gap-3 px-3 py-4"
        onClick={() => setMobileOpen(false)}
      >
        <img src="/brand/winding-field-mark.svg" alt="" className="size-10" />
        <span>
          <span className="block text-base font-semibold tracking-tight">Winding Field</span>
          <span className="text-xs text-muted-foreground">Studio</span>
        </span>
      </Link>
      <nav aria-label="Workspace" className="space-y-4">
        {navGroups.map((group, index) => (
          <div key={group.label} className={index > 0 ? "space-y-1 border-t border-border/60 pt-4" : "space-y-1"}>
            <p className="px-3 py-1.5 text-xs text-muted-foreground">{group.label}</p>
            {group.items.map(([to, label, Icon]) => (
              <Link
                key={to}
                to={to}
                aria-current={activePath(to) ? "page" : undefined}
                onClick={() => setMobileOpen(false)}
                className={`flex items-center gap-4 rounded-md px-4 py-2 text-sm ${activePath(to) ? "bg-secondary text-white" : "text-stone-300 hover:bg-secondary/60"}`}
              >
                <Icon className="size-5" strokeWidth={1.5} aria-hidden="true" />
                {label}
              </Link>
            ))}
          </div>
        ))}
      </nav>
      <div className="mt-auto space-y-3 border-t border-border/60 px-3 pt-4 pb-6 text-xs text-muted-foreground">
        <p>v1</p>
      </div>
    </>
  );
  return (
    <div className="flex min-h-screen">
      {desktopOpen ? (
        <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col overflow-y-auto border-r border-border/60 bg-[#101212] px-3 lg:flex">
          {sidebar}
        </aside>
      ) : null}
      <div className="min-w-0 flex-1">
        <header className="sticky top-0 z-20 flex h-[var(--shell-header-height)] items-center gap-4 border-b border-border/60 bg-background px-4 lg:px-6">
          <Button
            variant="ghost"
            size="sm"
            aria-label="Toggle sidebar"
            className="hidden lg:inline-flex"
            onClick={() => setDesktopOpen(!desktopOpen)}
          >
            <PanelLeft />
          </Button>
          <Sheet open={mobileOpen} onOpenChange={setMobileOpen}>
            <SheetTrigger asChild>
              <Button variant="ghost" size="sm" aria-label="Toggle sidebar" className="lg:hidden">
                <PanelLeft />
              </Button>
            </SheetTrigger>
            <SheetContent
              side="left"
              aria-describedby={undefined}
              className="flex w-60 flex-col gap-0 overflow-y-auto bg-[#101212] px-3 lg:hidden"
            >
              <SheetTitle className="sr-only">Workspace</SheetTitle>
              {sidebar}
            </SheetContent>
          </Sheet>
          <div className="flex min-w-0 items-center gap-2 text-sm">
            <span className="hidden text-muted-foreground sm:inline">Studio</span>
            <ChevronRight className="hidden size-3 text-muted-foreground sm:block" />
            <span className="truncate font-medium">{current}</span>
          </div>
          {!native ? <StudioViewToggle navigateOnChange className="ml-auto" /> : null}
        </header>
        <main className="px-4 py-6 sm:px-6 lg:px-10 lg:py-3">{children}</main>
      </div>
    </div>
  );
}
