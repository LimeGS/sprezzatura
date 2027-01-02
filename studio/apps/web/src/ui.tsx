import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useRef,
  useState,
  useSyncExternalStore,
  type ButtonHTMLAttributes,
  type ComponentProps,
  type FormEvent,
  type ReactNode,
  type SelectHTMLAttributes,
  type TextareaHTMLAttributes,
} from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, ApiError, studioUser } from "./api/client";
import type { Project } from "./api/types";
import { DISCLOSURE_LABELS, NAV_LABELS } from "./copy";
import { describeError, type ErrorRecoveryAction } from "./errorRecovery";
import { cn } from "./lib/utils";
import {
  isNativeEngine,
  Link,
  navigate,
  NATIVE_REDIRECT_SCREENS,
  matchRoute,
  replaceRoute,
  routeTitle,
  sanitizeRouteForProjectChange,
  useLocation,
} from "./router";
import { Button as ShadcnButton } from "./components/ui/button";
import { Input as ShadcnInput } from "./components/ui/input";
import { Textarea as ShadcnTextarea } from "./components/ui/textarea";
import { NativeSelect } from "./components/ui/native-select";
import { Card, CardContent, CardHeader, CardTitle } from "./components/ui/card";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "./components/ui/collapsible";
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
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle, SheetTrigger } from "./components/ui/sheet";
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
  ChevronDown,
  ChevronRight,
  FoldHorizontal,
  Plus,
  AlertCircle,
  Copy,
  Check,
  TriangleAlert,
} from "lucide-react";

export { Card };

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
      size={size === "sm" ? "sm" : "default"}
      className={className}
    />
  );
}

interface FieldContextValue {
  controlId: string;
  hintId?: string;
  errorId?: string;
  invalid: boolean;
}

const FieldContext = createContext<FieldContextValue | null>(null);

export interface FieldControlBindingProps {
  id?: string;
  "aria-describedby"?: string;
  "aria-invalid"?: boolean | "true" | "false" | "grammar" | "spelling";
}

export function useFieldControl<T extends FieldControlBindingProps>(props: T = {} as T): FieldControlBindingProps {
  const field = useContext(FieldContext);
  if (!field) {
    return {
      id: props.id,
      "aria-describedby": props["aria-describedby"],
      "aria-invalid": props["aria-invalid"],
    };
  }
  const id = props.id ?? field.controlId;
  const tokens = [
    ...(props["aria-describedby"] ? props["aria-describedby"].trim().split(/\s+/) : []),
    field.hintId,
    field.errorId,
  ].filter((token): token is string => Boolean(token));
  const uniqueTokens = [...new Set(tokens)];
  const ariaDescribedBy = uniqueTokens.length > 0 ? uniqueTokens.join(" ") : undefined;
  const ariaInvalid = props["aria-invalid"] !== undefined ? props["aria-invalid"] : field.invalid ? true : undefined;

  return {
    id,
    "aria-describedby": ariaDescribedBy,
    "aria-invalid": ariaInvalid,
  };
}

export function Input({ className = "", ...props }: ComponentProps<"input">) {
  const fieldProps = useFieldControl(props);
  return <ShadcnInput {...props} {...fieldProps} className={`h-10 bg-black/20 dark:bg-black/20 ${className}`} />;
}

export function Select({ className = "", children, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  const fieldProps = useFieldControl(props);
  return (
    <NativeSelect {...props} {...fieldProps} className={`h-10 bg-black/20 dark:bg-black/20 ${className}`}>
      {children}
    </NativeSelect>
  );
}

export function Textarea({
  className = "",
  monospace = false,
  ...props
}: TextareaHTMLAttributes<HTMLTextAreaElement> & { monospace?: boolean }) {
  const fieldProps = useFieldControl(props);
  return (
    <ShadcnTextarea
      {...props}
      {...fieldProps}
      className={cn("bg-black/20", monospace ? "font-mono text-xs" : "text-sm", className)}
    />
  );
}

export function Field({
  label,
  hint,
  error,
  htmlFor,
  children,
}: {
  label: string;
  hint?: string;
  error?: string;
  htmlFor?: string;
  children: ReactNode;
}) {
  const generatedId = useId();
  const controlId = htmlFor ?? generatedId;
  const hintId = hint ? `${controlId}-hint` : undefined;
  const errorId = error ? `${controlId}-error` : undefined;
  const invalid = Boolean(error);

  return (
    <FieldContext.Provider value={{ controlId, hintId, errorId, invalid }}>
      <div className="block space-y-1.5">
        <span className="flex items-baseline justify-between gap-3">
          <label htmlFor={controlId} className="text-sm font-medium text-stone-200">
            {label}
          </label>
        </span>
        {children}
        {hint ? (
          <span id={hintId} className="block text-xs leading-5 text-muted-foreground">
            {hint}
          </span>
        ) : null}
        {error ? (
          <span id={errorId} role="alert" className="block text-xs text-rose-300">
            {error}
          </span>
        ) : null}
      </div>
    </FieldContext.Provider>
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
          {actions ? <div className="flex items-center gap-2">{actions}</div> : null}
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

export const INSET_FOCUS_RING = "focus-ring-inset";

export function Disclosure({
  summary,
  children,
  defaultOpen,
  open,
  onOpenChange,
  variant = "bordered",
  forceMount = true,
  className = "",
  triggerClassName = "",
  contentClassName = "",
}: {
  summary: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  variant?: "card" | "bordered" | "subtle";
  forceMount?: boolean;
  className?: string;
  triggerClassName?: string;
  contentClassName?: string;
}) {
  const containerStyles =
    variant === "card"
      ? "overflow-hidden rounded-xl border border-border bg-card text-card-foreground shadow-sm"
      : variant === "bordered"
        ? "overflow-hidden rounded-lg border border-border bg-black/20"
        : "";
  const triggerStyles =
    variant === "card"
      ? `min-h-12 rounded-xl px-5 py-3 text-sm font-semibold hover:bg-white/[0.03] data-[state=open]:rounded-b-none ${INSET_FOCUS_RING}`
      : variant === "bordered"
        ? `min-h-10 rounded-lg px-4 py-2.5 text-sm font-medium text-stone-200 hover:bg-white/[0.03] data-[state=open]:rounded-b-none ${INSET_FOCUS_RING}`
        : "min-h-8 py-1 text-xs text-muted-foreground hover:text-stone-200";
  const contentStyles =
    variant === "card" ? "border-t border-border p-5" : variant === "bordered" ? "border-t border-border p-4" : "pt-2";
  return (
    <Collapsible
      defaultOpen={defaultOpen}
      open={open}
      onOpenChange={onOpenChange}
      className={cn(containerStyles, className)}
    >
      <CollapsibleTrigger
        className={cn(
          "group/disclosure flex w-full items-center justify-between gap-2 text-left transition-colors",
          triggerStyles,
          triggerClassName,
        )}
      >
        <span className="flex min-w-0 flex-1 flex-wrap items-center gap-2">{summary}</span>
        <ChevronDown
          className="size-4 shrink-0 text-muted-foreground transition-transform duration-150 group-data-[state=open]/disclosure:rotate-180"
          aria-hidden="true"
        />
      </CollapsibleTrigger>
      <CollapsibleContent
        forceMount={forceMount ? true : undefined}
        className={cn(forceMount && "data-[state=closed]:hidden", contentStyles, contentClassName)}
      >
        {children}
      </CollapsibleContent>
    </Collapsible>
  );
}

export type SplitLayoutRatio = "preview-left" | "sidebar-left" | "sidebar-right" | "equal" | "balanced";

const SPLIT_LAYOUT_RATIOS: Record<SplitLayoutRatio, string> = {
  "preview-left": "lg:grid-cols-[minmax(0,1.85fr)_minmax(0,1fr)]",
  "sidebar-left": "items-start lg:grid-cols-[minmax(260px,320px)_minmax(0,1fr)] xl:grid-cols-[360px_minmax(0,1fr)]",
  "sidebar-right": "items-start lg:grid-cols-[minmax(0,1fr)_minmax(240px,17rem)]",
  equal: "lg:grid-cols-2",
  balanced: "lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]",
};

export function SplitLayout({
  ratio = "preview-left",
  singleColumn = false,
  className = "",
  children,
}: {
  ratio?: SplitLayoutRatio;
  singleColumn?: boolean;
  className?: string;
  children: ReactNode;
}) {
  const columns = singleColumn ? "" : SPLIT_LAYOUT_RATIOS[ratio];
  return <div className={cn("grid gap-6", columns, className)}>{children}</div>;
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
    <Card className="relative gap-0 px-6 py-5">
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
    </Card>
  );
}

export function Empty({
  title,
  children,
  action,
  headingAs = "p",
}: {
  title: string;
  children?: ReactNode;
  action?: ReactNode;
  headingAs?: "h1" | "p";
}) {
  const Heading = headingAs;
  return (
    <div className="rounded-lg border border-dashed border-white/10 px-6 py-10 text-center">
      <Heading
        className={headingAs === "h1" ? "text-lg font-semibold text-stone-100" : "text-sm font-medium text-stone-300"}
      >
        {title}
      </Heading>
      {children ? <div className="mt-2 text-xs text-muted-foreground">{children}</div> : null}
      {action ? <div className="mt-4 flex flex-wrap items-center justify-center gap-2">{action}</div> : null}
    </div>
  );
}

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-atomic="true"
      className="flex items-center gap-2 py-6 text-sm text-stone-400"
    >
      <span aria-hidden="true" className="h-2 w-2 animate-pulse rounded-full bg-amber-300/80" />
      {label}…
    </div>
  );
}

export function CopyButton({
  text,
  label = DISCLOSURE_LABELS.copyDetails,
  className = "",
}: {
  text: string;
  label?: string;
  className?: string;
}) {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      void navigator.clipboard.writeText(text).then(() => {
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1800);
      });
    }
  };

  return (
    <Button
      size="sm"
      variant="ghost"
      className={`h-7 gap-1.5 px-2 text-xs text-stone-300 hover:text-white ${className}`}
      onClick={handleCopy}
    >
      {copied ? (
        <Check className="size-3.5 text-teal-300" aria-hidden="true" />
      ) : (
        <Copy className="size-3.5" aria-hidden="true" />
      )}
      {copied ? DISCLOSURE_LABELS.copied : label}
    </Button>
  );
}

export function RuntimeVerificationDisclosure({
  entries,
  className = "",
}: {
  entries: Array<{ label: string; value?: string | null }>;
  className?: string;
}) {
  const items = entries.filter((entry): entry is { label: string; value: string } => Boolean(entry.value));
  if (!items.length) return null;
  const copyText = items.map((item) => `${item.label}: ${item.value}`).join("\n");
  return (
    <Disclosure
      summary={DISCLOSURE_LABELS.runtimeVerification}
      variant="bordered"
      className={cn("text-xs", className)}
      triggerClassName="min-h-9 px-3.5 py-2 text-xs font-medium text-muted-foreground hover:text-stone-200"
      contentClassName="space-y-2 p-3"
    >
      <div className="flex justify-end">
        <CopyButton text={copyText} label={DISCLOSURE_LABELS.copyHashes} />
      </div>
      <div className="space-y-1 break-all font-mono text-[11px] text-muted-foreground">
        {items.map((item) => (
          <p key={item.label}>
            {item.label} · {item.value}
          </p>
        ))}
      </div>
    </Disclosure>
  );
}

export type InlineNoticeTone = "status" | "warning" | "error";

const INLINE_NOTICE_TONES: Record<InlineNoticeTone, string> = {
  status: "text-sm text-muted-foreground",
  warning: "text-sm text-amber-200",
  error: "text-sm text-rose-300",
};

export function InlineNotice({
  tone = "status",
  id,
  actions,
  className,
  as = "div",
  children,
}: {
  tone?: InlineNoticeTone;
  id?: string;
  actions?: ReactNode;
  className?: string;
  as?: "div" | "p" | "span";
  children?: ReactNode;
}) {
  const role = tone === "error" ? "alert" : "status";
  const ariaLive = tone === "error" ? "assertive" : "polite";
  const Tag = as;
  return (
    <Tag
      id={id}
      role={role}
      aria-live={ariaLive}
      aria-atomic="true"
      className={cn(INLINE_NOTICE_TONES[tone], className)}
    >
      {children}
      {actions}
    </Tag>
  );
}

export interface ErrorNoticeAction {
  label: string;
  onClick: () => void;
}

function runRecommendedAction(action: ErrorRecoveryAction): void {
  if (action.kind === "reload" && typeof window !== "undefined") {
    window.location.reload?.();
  }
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
  const recommended = presentation.recommendedAction;
  const effectiveOnRetry = onRetry ?? (recommended ? () => runRecommendedAction(recommended) : undefined);
  const effectiveRetryLabel = onRetry ? retryLabel : (recommended?.label ?? retryLabel);
  const effectiveSecondaryAction =
    secondaryAction ??
    (onRetry && recommended
      ? { label: recommended.label, onClick: () => runRecommendedAction(recommended) }
      : undefined);
  const hasRichLayout = Boolean(body || effectiveSecondaryAction);
  const detailsText = presentation.technicalDetails ?? (presentation.code ? `Code: ${presentation.code}` : undefined);
  return (
    <div
      role="alert"
      aria-atomic="true"
      className="rounded-lg border border-rose-500/30 bg-rose-950/20 px-4 py-3 text-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-start gap-2.5">
          <AlertCircle className="mt-0.5 size-4 shrink-0 text-rose-400" aria-hidden="true" />
          <p className="font-semibold text-rose-200">{presentation.title}</p>
        </div>
        {!hasRichLayout && effectiveOnRetry ? (
          <Button
            size="sm"
            variant="subtle"
            className="border-rose-500/30 bg-rose-500/10 text-rose-100 hover:bg-rose-500/20"
            onClick={effectiveOnRetry}
          >
            {effectiveRetryLabel}
          </Button>
        ) : null}
      </div>
      {body ? <p className="mt-1.5 pl-6 text-xs leading-relaxed text-stone-300">{body}</p> : null}
      {hasRichLayout && (effectiveOnRetry || effectiveSecondaryAction) ? (
        <div className="mt-3 flex flex-wrap items-center gap-2 pl-6">
          {effectiveOnRetry ? (
            <Button
              size="sm"
              variant="subtle"
              className="border-rose-500/30 bg-rose-500/10 text-rose-100 hover:bg-rose-500/20"
              onClick={effectiveOnRetry}
            >
              {effectiveRetryLabel}
            </Button>
          ) : null}
          {effectiveSecondaryAction ? (
            <Button size="sm" variant="subtle" onClick={effectiveSecondaryAction.onClick}>
              {effectiveSecondaryAction.label}
            </Button>
          ) : null}
        </div>
      ) : null}
      {detailsText ? (
        <Disclosure
          summary={DISCLOSURE_LABELS.technicalDetails}
          variant="subtle"
          className="mt-2.5 pl-6 text-xs"
          triggerClassName="w-auto justify-start gap-1.5 font-medium text-rose-200/75 hover:text-rose-200"
          contentClassName="pt-1.5"
        >
          <div className="rounded border border-rose-500/20 bg-black/30 p-2">
            <div className="mb-1.5 flex justify-end">
              <CopyButton text={detailsText} label={DISCLOSURE_LABELS.copyDetails} />
            </div>
            <pre className="max-h-48 overflow-auto font-mono text-[11px] text-rose-100/70">{detailsText}</pre>
          </div>
        </Disclosure>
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

export const ConfirmContext = createContext<ConfirmFn | null>(null);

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
                className="border-border bg-transparent text-foreground hover:bg-secondary/70"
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

export interface CreateProjectInput {
  name: string;
  slug: string;
  description?: string | null;
}

export function slugifyProjectName(name: string): string {
  return name
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 120);
}

interface ProjectState {
  project: Project;
  projects: Project[];
  role: string;
  selectProject: (projectId: string) => void;
  createProject: (input: CreateProjectInput) => Promise<Project>;
}

const ProjectContext = createContext<ProjectState | null>(null);

const PROJECT_KEY = "studio.project";
const SLUG_PATTERN = /^[a-z0-9][a-z0-9-]*$/;

function ProjectCreateForm({
  onSubmit,
  onCancel,
  submitLabel = "Create project",
}: {
  onSubmit: (input: CreateProjectInput) => Promise<Project>;
  onCancel?: () => void;
  submitLabel?: string;
}) {
  const [name, setName] = useState("");
  const [slug, setSlug] = useState("");
  const [slugTouched, setSlugTouched] = useState(false);
  const [description, setDescription] = useState("");
  const [slugError, setSlugError] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<unknown>(null);
  const [pending, setPending] = useState(false);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const trimmedName = name.trim();
    const trimmedSlug = slug.trim();
    if (!trimmedName) return;
    if (!SLUG_PATTERN.test(trimmedSlug)) {
      setSlugError("Use lowercase letters, numbers, and hyphens, starting with a letter or number.");
      return;
    }
    setSlugError(null);
    setSubmitError(null);
    setPending(true);
    try {
      await onSubmit({
        name: trimmedName,
        slug: trimmedSlug,
        description: description.trim() || null,
      });
    } catch (error) {
      if (error instanceof ApiError && (error.status === 409 || error.code === "PROJECT_SLUG_TAKEN")) {
        setSlugError("This project slug is already taken. Choose another slug.");
      } else {
        setSubmitError(error);
      }
    } finally {
      setPending(false);
    }
  };

  return (
    <form className="space-y-4" onSubmit={(event) => void handleSubmit(event)}>
      <Field label="Project name">
        <Input
          required
          maxLength={200}
          placeholder="Scroll 1"
          value={name}
          onChange={(event) => {
            const nextName = event.target.value;
            setName(nextName);
            if (!slugTouched) {
              setSlug(slugifyProjectName(nextName));
              setSlugError(null);
            }
          }}
        />
      </Field>
      <Field label="Project slug" hint="Lowercase letters, numbers, and hyphens." error={slugError ?? undefined}>
        <Input
          required
          maxLength={120}
          pattern="^[a-z0-9][a-z0-9-]*$"
          placeholder="scroll-1"
          aria-invalid={Boolean(slugError)}
          value={slug}
          onChange={(event) => {
            setSlugTouched(true);
            setSlug(event.target.value);
            setSlugError(null);
          }}
        />
      </Field>
      <Field label="Description" hint="Optional">
        <Textarea
          rows={3}
          placeholder="Notes on this scroll or workspace"
          value={description}
          onChange={(event) => setDescription(event.target.value)}
        />
      </Field>
      {submitError ? <ErrorNotice error={submitError} /> : null}
      <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
        {onCancel ? (
          <Button variant="ghost" size="sm" onClick={onCancel} disabled={pending}>
            Cancel
          </Button>
        ) : null}
        <Button type="submit" variant="primary" size="sm" disabled={pending || !name.trim() || !slug.trim()}>
          {pending ? "Creating…" : submitLabel}
        </Button>
      </div>
    </form>
  );
}

function FallbackLandmark({
  title,
  heading = title,
  className = "mx-auto max-w-2xl space-y-4 px-6 py-10",
  children,
}: {
  title: string;
  heading?: string | null;
  className?: string;
  children: ReactNode;
}) {
  useEffect(() => {
    document.title = `${title} - Winding Field Studio`;
  }, [title]);

  return (
    <main id="main-content" tabIndex={-1} className={className}>
      {heading ? <h1 className="text-xl font-semibold tracking-tight text-stone-100">{heading}</h1> : null}
      {children}
    </main>
  );
}

export function ProjectProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const user = studioUser();
  const query = useQuery({
    queryKey: ["projects", user],
    queryFn: () => api<{ projects: Project[] }>("list_projects_v1_projects_get"),
  });
  const [selected, setSelected] = useState(() => localStorage.getItem(PROJECT_KEY) ?? "");

  const selectProject = useCallback(
    (projectId: string) => {
      const currentProjectId = selected || query.data?.projects[0]?.id;
      if (projectId === currentProjectId) return;
      localStorage.setItem(PROJECT_KEY, projectId);
      replaceRoute(
        sanitizeRouteForProjectChange(window.location.pathname + window.location.search + (window.location.hash ?? "")),
      );
      setSelected(projectId);
      void queryClient.invalidateQueries({
        predicate: (q) => q.queryKey[0] !== "projects",
      });
    },
    [query.data?.projects, queryClient, selected],
  );

  const createProject = useCallback(
    async (input: CreateProjectInput): Promise<Project> => {
      const created = await api<Project>("create_project_v1_projects_post", {
        body: {
          name: input.name.trim(),
          slug: input.slug.trim(),
          description: input.description?.trim() ? input.description.trim() : null,
        },
      });
      queryClient.setQueryData<{ projects: Project[] }>(["projects", user], (prev) => {
        const existing = prev?.projects ?? [];
        const next = existing.some((item) => item.id === created.id) ? existing : [...existing, created];
        return { projects: next };
      });
      localStorage.setItem(PROJECT_KEY, created.id);
      replaceRoute(
        sanitizeRouteForProjectChange(window.location.pathname + window.location.search + (window.location.hash ?? "")),
      );
      setSelected(created.id);
      void queryClient.invalidateQueries({ queryKey: ["projects", user] });
      void queryClient.invalidateQueries({
        predicate: (q) => q.queryKey[0] !== "projects",
      });
      return created;
    },
    [queryClient, user],
  );

  useEffect(() => {
    if (!query.data) return;
    if (query.data.projects.some((project) => project.id === selected)) return;
    const first = query.data.projects[0];
    if (!first) return;
    localStorage.setItem(PROJECT_KEY, first.id);
    setSelected(first.id);
  }, [query.data, selected]);

  if (query.isPending) {
    return (
      <FallbackLandmark title="Opening project">
        <Loading label="Opening project" />
      </FallbackLandmark>
    );
  }
  if (query.error) {
    return (
      <FallbackLandmark title="Unable to open project">
        <ErrorNotice error={query.error} onRetry={() => void query.refetch()} />
      </FallbackLandmark>
    );
  }
  const projects = query.data.projects;
  const project = projects.find((item) => item.id === selected) ?? projects[0];
  if (!project) {
    return (
      <FallbackLandmark
        title="Create your first project"
        heading={null}
        className="mx-auto flex min-h-screen max-w-lg flex-col justify-center px-4 py-8"
      >
        <div className="mb-5 flex items-center gap-3">
          <img src="/brand/winding-field-mark.svg" alt="" className="size-10" />
          <div>
            <p className="text-base font-semibold tracking-tight text-white">Winding Field</p>
            <p className="text-xs text-muted-foreground">Studio</p>
          </div>
        </div>
        <Panel>
          <h1 className="mb-2 text-xl font-semibold tracking-tight text-stone-100">Create your first project</h1>
          <p className="mb-4 text-sm text-muted-foreground">
            No project is available in this workspace yet. Create one to start importing data and running workflows.
          </p>
          <ProjectCreateForm onSubmit={createProject} />
        </Panel>
      </FallbackLandmark>
    );
  }
  const value: ProjectState = {
    project,
    projects,
    role: project.role,
    selectProject,
    createProject,
  };
  return <ProjectContext.Provider value={value}>{children}</ProjectContext.Provider>;
}

function useOptionalProject(): ProjectState | null {
  return useContext(ProjectContext);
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
      className={`rounded-md border border-input p-0.5 ${className}`}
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
  ["/engine", NAV_LABELS.engine, Play],
  ["/runs", NAV_LABELS.runs, Layers],
  ["/mesh-extractor", NAV_LABELS.meshExtractor, Box],
  ["/mesh-flattener", NAV_LABELS.meshFlattener, FoldHorizontal],
  ["/viewer", NAV_LABELS.meshViewer, Eye],
  ["/resources", NAV_LABELS.assets, Box],
] as const;

const NATIVE_SYSTEM_NAV = [
  ["/explorer", NAV_LABELS.explorer, Compass],
  ["/admin", NAV_LABELS.admin, Settings],
] as const;

const EXPERT_NAV = [
  ["/", NAV_LABELS.catalog, BookOpen],
  ["/resources", NAV_LABELS.assets, Box],
  ["/plan", NAV_LABELS.plan, SlidersHorizontal],
  ["/engine", NAV_LABELS.engine, Play],
  ["/runs", NAV_LABELS.runs, Layers],
  ["/mesh-extractor", NAV_LABELS.meshExtractor, Box],
  ["/mesh-flattener", NAV_LABELS.meshFlattener, FoldHorizontal],
  ["/viewer", NAV_LABELS.meshViewer, Eye],
  ["/explorer", NAV_LABELS.explorer, Compass],
  ["/experiments", NAV_LABELS.experiments, FlaskConical],
  ["/admin", NAV_LABELS.admin, Settings],
] as const;

const SIMPLE_NAV = [
  ["/simple", NAV_LABELS.workflowBuilder, Play],
  ["/engine", NAV_LABELS.engine, Play],
  ["/runs", NAV_LABELS.runs, Layers],
  ["/mesh-extractor", NAV_LABELS.meshExtractor, Box],
  ["/mesh-flattener", NAV_LABELS.meshFlattener, FoldHorizontal],
  ["/viewer", NAV_LABELS.meshViewer, Eye],
  ["/resources", NAV_LABELS.assets, Box],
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
  const projectState = useOptionalProject();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [desktopOpen, setDesktopOpen] = useState(true);
  const [newProjectOpen, setNewProjectOpen] = useState(false);
  const mainRef = useRef<HTMLElement>(null);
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
  const previousPathname = useRef(pathname);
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
  const pageTitle = matchedScreen ? current : "Page not found";

  useEffect(() => {
    document.title = `${pageTitle} - Winding Field Studio`;
  }, [pageTitle]);

  useEffect(() => {
    if (previousPathname.current === pathname) return;
    previousPathname.current = pathname;
    window.scrollTo({ top: 0 });
    mainRef.current?.focus({ preventScroll: true });
  }, [pathname]);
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
                className={`flex items-center gap-4 rounded-md px-4 py-2 text-sm ${activePath(to) ? "bg-accent font-medium text-accent-foreground" : "text-[#c6d0e1] hover:bg-secondary/60"}`}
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
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-primary focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-primary-foreground focus:shadow-lg focus:outline-2 focus:outline-offset-2 focus:outline-ring"
      >
        Skip to main content
      </a>
      {desktopOpen ? (
        <aside
          id="studio-sidebar"
          className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col overflow-y-auto border-r border-border/60 bg-ink-900 px-3 lg:flex"
        >
          {sidebar}
        </aside>
      ) : null}
      <div className="min-w-0 flex-1">
        <header className="sticky top-0 z-20 flex h-[var(--shell-header-height)] items-center gap-4 border-b border-border/60 bg-background px-4 lg:px-6">
          <Button
            variant="ghost"
            size="sm"
            aria-label="Toggle sidebar"
            aria-expanded={desktopOpen}
            aria-controls="studio-sidebar"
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
              className="flex w-60 flex-col gap-0 overflow-y-auto bg-ink-900 px-3 lg:hidden"
            >
              <SheetTitle className="sr-only">Workspace</SheetTitle>
              {sidebar}
            </SheetContent>
          </Sheet>
          <div className="flex min-w-0 items-center gap-2 text-sm">
            <span className="hidden text-muted-foreground sm:inline">Studio</span>
            <ChevronRight className="hidden size-3 text-muted-foreground sm:block" aria-hidden="true" />
            {projectState ? (
              <>
                <div className="inline-flex items-center rounded-md border border-input bg-card">
                  <div className="relative flex items-center">
                    <select
                      aria-label="Active project"
                      value={projectState.project.id}
                      onChange={(event) => projectState.selectProject(event.target.value)}
                      className={`h-7 max-w-44 cursor-pointer appearance-none truncate rounded-l-md bg-transparent py-1 pr-7 pl-2.5 text-xs font-medium text-stone-200 transition-colors hover:bg-white/5 ${INSET_FOCUS_RING}`}
                    >
                      {projectState.projects.map((item) => (
                        <option key={item.id} value={item.id} className="bg-card text-stone-100">
                          {item.name}
                        </option>
                      ))}
                    </select>
                    <ChevronDown
                      className="pointer-events-none absolute right-2 size-3.5 text-muted-foreground"
                      aria-hidden="true"
                    />
                  </div>
                  <span className="h-3.5 w-px bg-input" aria-hidden="true" />
                  <Sheet open={newProjectOpen} onOpenChange={setNewProjectOpen}>
                    <SheetTrigger asChild>
                      <button
                        type="button"
                        aria-label="New project"
                        title="Create new project"
                        className={`inline-flex h-7 items-center gap-1 rounded-r-md px-2 text-[11px] font-medium text-muted-foreground transition-colors hover:bg-white/5 hover:text-white ${INSET_FOCUS_RING}`}
                      >
                        <Plus className="size-3" aria-hidden="true" />
                        <span>New</span>
                      </button>
                    </SheetTrigger>
                    <SheetContent side="right" className="w-full max-w-md overflow-y-auto bg-ink-900 p-6">
                      <SheetHeader className="p-0 pb-4">
                        <SheetTitle>Create project</SheetTitle>
                        <SheetDescription>
                          Start a new workspace project to organize inputs, runs, and published outputs.
                        </SheetDescription>
                      </SheetHeader>
                      <ProjectCreateForm
                        onSubmit={async (input) => {
                          const created = await projectState.createProject(input);
                          setNewProjectOpen(false);
                          return created;
                        }}
                        onCancel={() => setNewProjectOpen(false)}
                      />
                    </SheetContent>
                  </Sheet>
                </div>
                <ChevronRight className="size-3 shrink-0 text-muted-foreground" aria-hidden="true" />
              </>
            ) : null}
            <span className="truncate font-medium">{pageTitle}</span>
          </div>
          {!native ? <StudioViewToggle navigateOnChange className="ml-auto" /> : null}
        </header>
        <main ref={mainRef} id="main-content" tabIndex={-1} className="px-4 py-6 sm:px-6 lg:px-10 lg:py-3">
          {children}
        </main>
      </div>
    </div>
  );
}
