import { useSyncExternalStore } from "react";
import { NAV_LABELS } from "./copy";

const listeners = new Set<() => void>();

export function subscribe(callback: () => void): () => void {
  listeners.add(callback);
  window.addEventListener("popstate", callback);
  return () => {
    listeners.delete(callback);
    window.removeEventListener("popstate", callback);
  };
}

function snapshot(): string {
  return window.location.pathname + window.location.search;
}

export function useLocation(): string {
  return useSyncExternalStore(subscribe, snapshot, snapshot);
}

export function isNativeEngine(): boolean {
  return import.meta.env.VITE_NATIVE_ENGINE !== "0";
}

export function navigate(to: string): void {
  window.history.pushState(null, "", to);
  for (const listener of listeners) listener();
  window.scrollTo({ top: 0 });
}

export function replaceRoute(to: string): void {
  const current = window.location.pathname + window.location.search + (window.location.hash ?? "");
  if (current === to) return;
  window.history.replaceState(null, "", to);
  for (const listener of listeners) listener();
}

export function Link({ to, onClick, children, ...props }: Omit<React.ComponentProps<"a">, "href"> & { to: string }) {
  return (
    <a
      href={to}
      {...props}
      onClick={(event) => {
        onClick?.(event);
        if (event.defaultPrevented) return;
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return;
        event.preventDefault();
        navigate(to);
      }}
    >
      {children}
    </a>
  );
}

export function useSearchParam(name: string): string | null {
  const location = useLocation();
  return new URLSearchParams(location.split("?")[1] ?? "").get(name);
}

export type ScreenName =
  | "simple"
  | "catalog"
  | "resources"
  | "mesh-extractor"
  | "mesh-flattener"
  | "plan"
  | "engine"
  | "runs"
  | "run"
  | "viewer"
  | "explorer"
  | "experiments"
  | "admin";

const ROUTES: Array<{ pattern: string[]; screen: ScreenName }> = [
  { pattern: ["simple"], screen: "simple" },
  { pattern: [], screen: "catalog" },
  { pattern: ["resources"], screen: "resources" },
  { pattern: ["mesh-extractor"], screen: "mesh-extractor" },
  { pattern: ["mesh-flattener"], screen: "mesh-flattener" },
  { pattern: ["plan"], screen: "plan" },
  { pattern: ["engine"], screen: "engine" },
  { pattern: ["runs"], screen: "runs" },
  { pattern: ["runs", ":runId"], screen: "run" },
  { pattern: ["viewer"], screen: "viewer" },
  { pattern: ["explorer"], screen: "explorer" },
  { pattern: ["experiments"], screen: "experiments" },
  { pattern: ["admin"], screen: "admin" },
];

export interface Match {
  screen: ScreenName;
  params: Record<string, string>;
}

export function matchRoute(pathname: string): Match | null {
  const parts = pathname.split("/").filter(Boolean);
  for (const route of ROUTES) {
    if (route.pattern.length !== parts.length) continue;
    const params: Record<string, string> = {};
    let matched = true;
    for (let index = 0; index < parts.length; index += 1) {
      const pattern = route.pattern[index];
      if (pattern.startsWith(":")) params[pattern.slice(1)] = decodeURIComponent(parts[index]);
      else if (pattern !== parts[index]) {
        matched = false;
        break;
      }
    }
    if (matched) return { screen: route.screen, params };
  }
  return null;
}

const PROJECT_SCOPED_QUERY_KEYS = ["run", "resource", "artifact", "mesh"] as const;

export function sanitizeRouteForProjectChange(location: string): string {
  const hashIndex = location.indexOf("#");
  const withoutHash = hashIndex >= 0 ? location.slice(0, hashIndex) : location;
  const hash = hashIndex >= 0 ? location.slice(hashIndex) : "";
  const queryIndex = withoutHash.indexOf("?");
  const rawPathname = queryIndex >= 0 ? withoutHash.slice(0, queryIndex) : withoutHash;
  const rawSearch = queryIndex >= 0 ? withoutHash.slice(queryIndex + 1) : "";

  const match = matchRoute(rawPathname);
  const nextPathname = match?.screen === "run" ? "/runs" : rawPathname;
  const params = new URLSearchParams(rawSearch);
  for (const key of PROJECT_SCOPED_QUERY_KEYS) {
    params.delete(key);
  }
  const nextSearch = params.toString();
  return `${nextPathname}${nextSearch ? `?${nextSearch}` : ""}${hash}`;
}

export const NATIVE_REDIRECT_SCREENS = new Set<ScreenName>(["catalog", "simple", "plan", "experiments"]);

const ROUTE_TITLES: Record<ScreenName, string> = {
  simple: NAV_LABELS.workflowBuilder,
  catalog: NAV_LABELS.catalog,
  resources: NAV_LABELS.assets,
  "mesh-extractor": NAV_LABELS.meshExtractor,
  "mesh-flattener": NAV_LABELS.meshFlattener,
  plan: NAV_LABELS.plan,
  engine: NAV_LABELS.engine,
  runs: NAV_LABELS.runs,
  run: NAV_LABELS.runDetail,
  viewer: NAV_LABELS.meshViewer,
  explorer: NAV_LABELS.explorer,
  experiments: NAV_LABELS.experiments,
  admin: NAV_LABELS.admin,
};

export function routeTitle(
  pathname: string,
  { native = isNativeEngine(), view = "simple" }: { native?: boolean; view?: "simple" | "expert" } = {},
): string {
  const match = matchRoute(pathname);
  if (!match) return "Studio";
  if (native) {
    if (NATIVE_REDIRECT_SCREENS.has(match.screen)) return NAV_LABELS.engine;
    return ROUTE_TITLES[match.screen];
  }
  if (view === "simple" && match.screen === "catalog") return NAV_LABELS.workflowBuilder;
  if (view === "simple" && match.screen === "resources") return NAV_LABELS.assets;
  return ROUTE_TITLES[match.screen];
}
