import { useSyncExternalStore } from "react";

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

export function navigate(to: string): void {
  window.history.pushState(null, "", to);
  for (const listener of listeners) listener();
  window.scrollTo({ top: 0 });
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
