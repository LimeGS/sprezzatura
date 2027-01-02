import { QueryClient, QueryClientProvider, environmentManager } from "@tanstack/react-query";
import { act, createElement, type ReactElement } from "react";
import { createRoot } from "react-dom/client";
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
  reloadCalls: number;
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
  let reloadCalls = 0;
  const createdAnchors: BrowserEnvHandle["createdAnchors"] = [];
  const objectUrls: string[] = [];
  const revokedUrls: string[] = [];
  const listeners = new Map<string, Set<EventListenerOrEventListenerObject>>();

  const locationObj = {
    protocol: "http:",
    pathname: "/",
    search: "",
    hash: "",
    href: initialUrl,
    reload() {
      reloadCalls += 1;
    },
  };

  const setUrl = (raw: string) => {
    const parsed = new URL(raw, "http://localhost:5173");
    locationObj.protocol = parsed.protocol;
    locationObj.pathname = parsed.pathname;
    locationObj.search = parsed.search;
    locationObj.hash = parsed.hash;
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
    setInterval: (...args: Parameters<typeof globalThis.setInterval>) => globalThis.setInterval(...args),
    clearInterval: (...args: Parameters<typeof globalThis.clearInterval>) => globalThis.clearInterval(...args),
    setTimeout: (...args: Parameters<typeof globalThis.setTimeout>) => globalThis.setTimeout(...args),
    clearTimeout: (...args: Parameters<typeof globalThis.clearTimeout>) => globalThis.clearTimeout(...args),
    requestAnimationFrame: (cb: FrameRequestCallback) => globalThis.setTimeout(() => cb(Date.now()), 0),
    cancelAnimationFrame: (id: number) => globalThis.clearTimeout(id),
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
    get reloadCalls() {
      return reloadCalls;
    },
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

interface FakeNode {
  nodeType: number;
  nodeName: string;
  tagName?: string;
  nodeValue: string | null;
  parentNode: FakeNode | null;
  childNodes: FakeNode[];
  ownerDocument: FakeDocument;
  attributes?: Map<string, string>;
  style?: Record<string, string>;
  namespaceURI?: string;
  textContent: string;
  innerHTML?: string;
  className?: string;
  scrollTop?: number;
  scrollHeight?: number;
  options?: FakeNode[];
  selected?: boolean;
  defaultSelected?: boolean;
  value?: string;
  defaultValue?: string;
  checked?: boolean;
  disabled?: boolean;
  open?: boolean;
  tabIndex?: number;
  href?: string;
  download?: string;
  clicked?: boolean;
  dataset?: Record<string, string>;
  firstChild: FakeNode | null;
  lastChild: FakeNode | null;
  nextSibling: FakeNode | null;
  previousSibling: FakeNode | null;
  appendChild: (child: FakeNode) => FakeNode;
  insertBefore: (child: FakeNode, ref: FakeNode | null) => FakeNode;
  removeChild: (child: FakeNode) => FakeNode;
  setAttribute?: (name: string, value: string) => void;
  getAttribute?: (name: string) => string | null;
  removeAttribute?: (name: string) => void;
  hasAttribute?: (name: string) => boolean;
  addEventListener?: (type: string, listener: EventListenerOrEventListenerObject) => void;
  removeEventListener?: (type: string, listener: EventListenerOrEventListenerObject) => void;
  dispatchEvent?: (event: Event) => boolean;
  contains?: (other: FakeNode | null) => boolean;
  focus?: () => void;
  blur?: () => void;
  click?: () => void;
  querySelector?: () => null;
  querySelectorAll?: () => FakeNode[];
}

interface FakeDocument {
  nodeType: number;
  nodeName: string;
  defaultView: unknown;
  documentElement: FakeNode;
  body: FakeNode;
  activeElement: FakeNode | null;
  hidden: boolean;
  visibilityState: string;
  createElement: (tag: string) => FakeNode;
  createElementNS: (ns: string, tag: string) => FakeNode;
  createTextNode: (text: string) => FakeNode;
  createComment: (text: string) => FakeNode;
  createDocumentFragment: () => FakeNode;
  addEventListener: (type: string, listener: EventListenerOrEventListenerObject) => void;
  removeEventListener: (type: string, listener: EventListenerOrEventListenerObject) => void;
  getElementById: () => null;
  querySelector: () => null;
  querySelectorAll: () => FakeNode[];
}

function createFakeDocument(defaultView: unknown): FakeDocument {
  const docListeners = new Map<string, Set<EventListenerOrEventListenerObject>>();

  const makeNode = (nodeType: number, nodeName: string, ownerDocument: FakeDocument, initialText = ""): FakeNode => {
    const listeners = new Map<string, Set<EventListenerOrEventListenerObject>>();
    const attributes = new Map<string, string>();
    const node: FakeNode = {
      nodeType,
      nodeName,
      tagName: nodeType === 1 ? nodeName : undefined,
      nodeValue: nodeType === 3 || nodeType === 8 ? initialText : null,
      parentNode: null,
      childNodes: [],
      ownerDocument,
      attributes: nodeType === 1 ? attributes : undefined,
      style:
        nodeType === 1
          ? ({
              setProperty(k: string, v: string) {
                (this as unknown as Record<string, string>)[k] = v;
              },
              getPropertyValue(k: string) {
                return (this as unknown as Record<string, string>)[k] ?? "";
              },
              removeProperty(k: string) {
                delete (this as unknown as Record<string, string>)[k];
              },
            } as unknown as Record<string, string>)
          : undefined,
      namespaceURI: nodeType === 1 ? "http://www.w3.org/1999/xhtml" : undefined,
      dataset: nodeType === 1 ? {} : undefined,
      scrollTop: 0,
      scrollHeight: 0,
      get options() {
        return this.childNodes.filter((c) => c.tagName === "OPTION");
      },
      get firstChild() {
        return this.childNodes[0] ?? null;
      },
      get lastChild() {
        return this.childNodes[this.childNodes.length - 1] ?? null;
      },
      get nextSibling() {
        if (!this.parentNode) return null;
        const idx = this.parentNode.childNodes.indexOf(this);
        return idx >= 0 ? (this.parentNode.childNodes[idx + 1] ?? null) : null;
      },
      get previousSibling() {
        if (!this.parentNode) return null;
        const idx = this.parentNode.childNodes.indexOf(this);
        return idx > 0 ? (this.parentNode.childNodes[idx - 1] ?? null) : null;
      },
      get textContent(): string {
        if (this.nodeType === 3 || this.nodeType === 8) return this.nodeValue ?? "";
        return this.childNodes.map((c) => c.textContent).join("");
      },
      set textContent(val: string) {
        if (this.nodeType === 3 || this.nodeType === 8) {
          this.nodeValue = String(val);
        } else {
          for (const child of this.childNodes) child.parentNode = null;
          this.childNodes.length = 0;
          if (val !== "") {
            this.appendChild(ownerDocument.createTextNode(String(val)));
          }
        }
      },
      appendChild(child: FakeNode) {
        if (child.parentNode) child.parentNode.removeChild(child);
        if (child.nodeType === 11) {
          for (const item of [...child.childNodes]) this.appendChild(item);
          return child;
        }
        child.parentNode = this;
        this.childNodes.push(child);
        return child;
      },
      insertBefore(child: FakeNode, ref: FakeNode | null) {
        if (!ref) return this.appendChild(child);
        if (child.parentNode) child.parentNode.removeChild(child);
        if (child.nodeType === 11) {
          for (const item of [...child.childNodes]) this.insertBefore(item, ref);
          return child;
        }
        const idx = this.childNodes.indexOf(ref);
        if (idx < 0) return this.appendChild(child);
        child.parentNode = this;
        this.childNodes.splice(idx, 0, child);
        return child;
      },
      removeChild(child: FakeNode) {
        const idx = this.childNodes.indexOf(child);
        if (idx >= 0) {
          this.childNodes.splice(idx, 1);
          child.parentNode = null;
        }
        return child;
      },
      setAttribute(name: string, value: string) {
        attributes.set(name, String(value));
      },
      getAttribute(name: string) {
        return attributes.has(name) ? attributes.get(name)! : null;
      },
      removeAttribute(name: string) {
        attributes.delete(name);
      },
      hasAttribute(name: string) {
        return attributes.has(name);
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
      dispatchEvent(event: Event) {
        for (const listener of listeners.get(event.type) ?? []) {
          if (typeof listener === "function") listener(event);
          else listener.handleEvent(event);
        }
        return true;
      },
      contains(other: FakeNode | null) {
        let cur = other;
        while (cur) {
          if (cur === this) return true;
          cur = cur.parentNode;
        }
        return false;
      },
      focus() {
        ownerDocument.activeElement = this;
      },
      blur() {
        if (ownerDocument.activeElement === this) ownerDocument.activeElement = null;
      },
      click() {
        this.clicked = true;
      },
      getBoundingClientRect() {
        return { width: 0, height: 0, top: 0, left: 0, bottom: 0, right: 0, x: 0, y: 0, toJSON() {} };
      },
      querySelector: () => null,
      querySelectorAll: () => [],
    };
    return node;
  };

  const doc: FakeDocument = {
    nodeType: 9,
    nodeName: "#document",
    defaultView,
    documentElement: null as unknown as FakeNode,
    body: null as unknown as FakeNode,
    activeElement: null,
    hidden: false,
    visibilityState: "visible",
    createElement(tag: string) {
      return makeNode(1, tag.toUpperCase(), doc);
    },
    createElementNS(ns: string, tag: string) {
      const el = makeNode(1, tag, doc);
      el.namespaceURI = ns;
      return el;
    },
    createTextNode(text: string) {
      return makeNode(3, "#text", doc, text);
    },
    createComment(text: string) {
      return makeNode(8, "#comment", doc, text);
    },
    createDocumentFragment() {
      return makeNode(11, "#document-fragment", doc);
    },
    addEventListener(type: string, listener: EventListenerOrEventListenerObject) {
      let set = docListeners.get(type);
      if (!set) {
        set = new Set();
        docListeners.set(type, set);
      }
      set.add(listener);
    },
    removeEventListener(type: string, listener: EventListenerOrEventListenerObject) {
      docListeners.get(type)?.delete(listener);
    },
    getElementById: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
  };
  doc.documentElement = doc.createElement("html");
  doc.body = doc.createElement("body");
  doc.documentElement.appendChild(doc.body);
  return doc;
}

export async function mountWithQuery(
  element: ReactElement,
  client: QueryClient = makeQueryClient(),
): Promise<{
  container: FakeNode;
  rerender: (next: ReactElement) => Promise<void>;
  unmount: () => Promise<void>;
}> {
  const prevDoc = globalThis.document;
  const prevActEnv = (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT;
  const prevHTMLElement = globalThis.HTMLElement;
  const prevElement = globalThis.Element;
  const prevHTMLIFrameElement = globalThis.HTMLIFrameElement;
  const prevNode = globalThis.Node;
  const prevRAF = globalThis.requestAnimationFrame;
  const prevCancelRAF = globalThis.cancelAnimationFrame;
  const prevGetComputedStyle = globalThis.getComputedStyle;
  const prevIsServer = environmentManager.isServer();
  environmentManager.setIsServer(() => false);
  const winRecord = globalThis.window as unknown as Record<string, unknown> | undefined;
  const prevWindowProps = winRecord
    ? {
        document: winRecord.document,
        HTMLElement: winRecord.HTMLElement,
        Element: winRecord.Element,
        HTMLIFrameElement: winRecord.HTMLIFrameElement,
        Node: winRecord.Node,
        getComputedStyle: winRecord.getComputedStyle,
      }
    : null;

  const doc = createFakeDocument(globalThis.window);
  const container = doc.createElement("div");
  doc.body.appendChild(container);

  class FakeNodeClass {}
  class FakeElementClass extends FakeNodeClass {}
  class FakeHTMLElementClass extends FakeElementClass {}
  class FakeHTMLIFrameElementClass extends FakeHTMLElementClass {}

  (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;
  Object.defineProperty(globalThis, "document", { value: doc, configurable: true, writable: true });
  if (!globalThis.Node) {
    Object.defineProperty(globalThis, "Node", { value: FakeNodeClass, configurable: true, writable: true });
  }
  if (!globalThis.Element) {
    Object.defineProperty(globalThis, "Element", { value: FakeElementClass, configurable: true, writable: true });
  }
  if (!globalThis.HTMLElement) {
    Object.defineProperty(globalThis, "HTMLElement", {
      value: FakeHTMLElementClass,
      configurable: true,
      writable: true,
    });
  }
  if (!globalThis.HTMLIFrameElement) {
    Object.defineProperty(globalThis, "HTMLIFrameElement", {
      value: FakeHTMLIFrameElementClass,
      configurable: true,
      writable: true,
    });
  }
  if (!globalThis.requestAnimationFrame) {
    Object.defineProperty(globalThis, "requestAnimationFrame", {
      value: (cb: FrameRequestCallback) => globalThis.setTimeout(() => cb(Date.now()), 0),
      configurable: true,
      writable: true,
    });
  }
  if (!globalThis.cancelAnimationFrame) {
    Object.defineProperty(globalThis, "cancelAnimationFrame", {
      value: (id: number) => globalThis.clearTimeout(id),
      configurable: true,
      writable: true,
    });
  }
  if (!globalThis.getComputedStyle) {
    Object.defineProperty(globalThis, "getComputedStyle", {
      value: () => ({ animationName: "none", transitionDuration: "0s", getPropertyValue: () => "" }),
      configurable: true,
      writable: true,
    });
  }
  if (winRecord) {
    winRecord.document = doc;
    winRecord.Node = globalThis.Node;
    winRecord.Element = globalThis.Element;
    winRecord.HTMLElement = globalThis.HTMLElement;
    winRecord.HTMLIFrameElement = globalThis.HTMLIFrameElement;
    winRecord.getComputedStyle = globalThis.getComputedStyle;
  }

  const root = createRoot(container as unknown as Element);
  await act(async () => {
    root.render(createElement(QueryClientProvider, { client }, element));
  });

  return {
    container,
    async rerender(next: ReactElement) {
      await act(async () => {
        root.render(createElement(QueryClientProvider, { client }, next));
      });
    },
    async unmount() {
      await act(async () => {
        root.unmount();
      });
      client.clear();
      (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = prevActEnv;
      Object.defineProperty(globalThis, "document", { value: prevDoc, configurable: true, writable: true });
      if (winRecord && prevWindowProps) {
        winRecord.document = prevWindowProps.document;
        winRecord.Node = prevWindowProps.Node;
        winRecord.Element = prevWindowProps.Element;
        winRecord.HTMLElement = prevWindowProps.HTMLElement;
        winRecord.HTMLIFrameElement = prevWindowProps.HTMLIFrameElement;
        winRecord.getComputedStyle = prevWindowProps.getComputedStyle;
      }
      Object.defineProperty(globalThis, "HTMLElement", { value: prevHTMLElement, configurable: true, writable: true });
      Object.defineProperty(globalThis, "Element", { value: prevElement, configurable: true, writable: true });
      Object.defineProperty(globalThis, "HTMLIFrameElement", {
        value: prevHTMLIFrameElement,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(globalThis, "Node", { value: prevNode, configurable: true, writable: true });
      Object.defineProperty(globalThis, "requestAnimationFrame", {
        value: prevRAF,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(globalThis, "cancelAnimationFrame", {
        value: prevCancelRAF,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(globalThis, "getComputedStyle", {
        value: prevGetComputedStyle,
        configurable: true,
        writable: true,
      });
      environmentManager.setIsServer(() => prevIsServer);
    },
  };
}
