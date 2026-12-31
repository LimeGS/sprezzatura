import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { createElement, type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

export class MemoryStorage implements Storage {
  private readonly store = new Map<string, string>();
  get length(): number {
    return this.store.size;
  }
  clear(): void {
    this.store.clear();
  }
  getItem(key: string): string | null {
    return this.store.has(key) ? this.store.get(key)! : null;
  }
  key(index: number): string | null {
    return Array.from(this.store.keys())[index] ?? null;
  }
  removeItem(key: string): void {
    this.store.delete(key);
  }
  setItem(key: string, value: string): void {
    this.store.set(key, String(value));
  }
}

export interface BrowserEnvHandle {
  localStorage: MemoryStorage;
  sessionStorage: MemoryStorage;
  env: Record<string, string | undefined>;
  historyCalls: Array<{ state: unknown; title: string; url?: string | URL | null }>;
  scrollCalls: Array<unknown>;
  createdAnchors: Array<{ href: string; download: string; clicked: boolean }>;
  objectUrls: string[];
  revokedUrls: string[];
  listeners: Map<string, Set<EventListenerOrEventListenerObject>>;
  setUrl: (raw: string) => void;
  dispatchWindowEvent: (type: string) => void;
  restore: () => void;
}

declare global {
  var __STUDIO_TEST_ENV__: Record<string, string | undefined> | undefined;
}

export function installBrowserEnv(initialUrl = "http://localhost:5173/"): BrowserEnvHandle {
  const prev = {
    window: globalThis.window,
    location: globalThis.location,
    localStorage: globalThis.localStorage,
    sessionStorage: globalThis.sessionStorage,
    document: globalThis.document,
    env: globalThis.__STUDIO_TEST_ENV__,
    createObjectURL: URL.createObjectURL,
    revokeObjectURL: URL.revokeObjectURL,
  };

  const localStorage = new MemoryStorage();
  const sessionStorage = new MemoryStorage();
  const env: Record<string, string | undefined> = {};
  const historyCalls: BrowserEnvHandle["historyCalls"] = [];
  const scrollCalls: unknown[] = [];
  const createdAnchors: BrowserEnvHandle["createdAnchors"] = [];
  const objectUrls: string[] = [];
  const revokedUrls: string[] = [];
  const listeners = new Map<string, Set<EventListenerOrEventListenerObject>>();

  const locationObj = {
    protocol: "http:",
    pathname: "/",
    search: "",
    href: initialUrl,
  };

  const setUrl = (raw: string) => {
    const parsed = new URL(raw, "http://localhost:5173");
    locationObj.protocol = parsed.protocol;
    locationObj.pathname = parsed.pathname;
    locationObj.search = parsed.search;
    locationObj.href = parsed.href;
  };
  setUrl(initialUrl);

  const windowObj = {
    location: locationObj,
    localStorage,
    sessionStorage,
    history: {
      pushState(state: unknown, title: string, url?: string | URL | null) {
        historyCalls.push({ state, title, url });
        if (url != null) setUrl(String(url));
      },
      replaceState(state: unknown, title: string, url?: string | URL | null) {
        historyCalls.push({ state, title, url });
        if (url != null) setUrl(String(url));
      },
    },
    scrollTo(options?: unknown) {
      scrollCalls.push(options);
    },
    addEventListener(type: string, listener: EventListenerOrEventListenerObject) {
      let set = listeners.get(type);
      if (!set) {
        set = new Set();
        listeners.set(type, set);
      }
      set.add(listener);
    },
    removeEventListener(type: string, listener: EventListenerOrEventListenerObject) {
      listeners.get(type)?.delete(listener);
    },
    matchMedia() {
      return {
        matches: true,
        addEventListener() {},
        removeEventListener() {},
      };
    },
    setInterval: globalThis.setInterval.bind(globalThis),
    clearInterval: globalThis.clearInterval.bind(globalThis),
    confirm: () => true,
  };

  const documentObj = {
    createElement(tag: string) {
      const anchor = {
        tagName: tag.toUpperCase(),
        href: "",
        download: "",
        clicked: false,
        click() {
          this.clicked = true;
        },
      };
      if (tag === "a") createdAnchors.push(anchor);
      return anchor;
    },
  };

  globalThis.__STUDIO_TEST_ENV__ = env;
  Object.defineProperty(globalThis, "window", { value: windowObj, configurable: true, writable: true });
  Object.defineProperty(globalThis, "location", { value: locationObj, configurable: true, writable: true });
  Object.defineProperty(globalThis, "localStorage", { value: localStorage, configurable: true, writable: true });
  Object.defineProperty(globalThis, "sessionStorage", { value: sessionStorage, configurable: true, writable: true });
  Object.defineProperty(globalThis, "document", { value: documentObj, configurable: true, writable: true });

  URL.createObjectURL = () => {
    const url = `blob:mock-${objectUrls.length + 1}`;
    objectUrls.push(url);
    return url;
  };
  URL.revokeObjectURL = (url: string) => {
    revokedUrls.push(url);
  };

  return {
    localStorage,
    sessionStorage,
    env,
    historyCalls,
    scrollCalls,
    createdAnchors,
    objectUrls,
    revokedUrls,
    listeners,
    setUrl,
    dispatchWindowEvent(type: string) {
      for (const listener of listeners.get(type) ?? []) {
        if (typeof listener === "function") listener(new Event(type));
        else listener.handleEvent(new Event(type));
      }
    },
    restore() {
      globalThis.__STUDIO_TEST_ENV__ = prev.env;
      Object.defineProperty(globalThis, "window", { value: prev.window, configurable: true, writable: true });
      Object.defineProperty(globalThis, "location", { value: prev.location, configurable: true, writable: true });
      Object.defineProperty(globalThis, "localStorage", {
        value: prev.localStorage,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(globalThis, "sessionStorage", {
        value: prev.sessionStorage,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(globalThis, "document", { value: prev.document, configurable: true, writable: true });
      URL.createObjectURL = prev.createObjectURL;
      URL.revokeObjectURL = prev.revokeObjectURL;
    },
  };
}

export function stubFetch(
  handler: (input: string | URL | Request, init?: RequestInit) => Response | Promise<Response>,
): { calls: Array<{ url: string; init?: RequestInit }>; restore: () => void } {
  const original = globalThis.fetch;
  const calls: Array<{ url: string; init?: RequestInit }> = [];
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    calls.push({ url, init });
    return await handler(input, init);
  }) as typeof fetch;
  return {
    calls,
    restore() {
      globalThis.fetch = original;
    },
  };
}

export function makeQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        retryOnMount: false,
        refetchOnMount: false,
        gcTime: Infinity,
        staleTime: Infinity,
      },
    },
  });
}

export function renderWithQuery(element: ReactElement, client: QueryClient = makeQueryClient()): string {
  return renderToStaticMarkup(createElement(QueryClientProvider, { client }, element));
}
