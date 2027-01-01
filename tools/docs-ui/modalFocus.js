const FOCUSABLE = [
  "a[href]",
  "area[href]",
  "button:not([disabled])",
  'input:not([disabled]):not([type="hidden"])',
  "select:not([disabled])",
  "textarea:not([disabled])",
  "summary",
  "iframe",
  '[tabindex]:not([tabindex="-1"])',
  '[contenteditable]:not([contenteditable="false"])',
].join(",");

function isVisible(el) {
  if (el.closest("[hidden], [inert]")) return false;
  const closed = el.closest("details:not([open])");
  if (closed && el.closest("summary") !== closed.querySelector(":scope > summary")) return false;
  if (el.getClientRects().length === 0) return false;
  return getComputedStyle(el).visibility !== "hidden";
}

export function getFocusable(container) {
  return Array.from(container.querySelectorAll(FOCUSABLE)).filter(isVisible);
}

function collectBackgroundSiblings(container, exclude = []) {
  const skip = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE"]);
  const targets = [];
  let node = container;
  while (node && node !== document.body) {
    const parent = node.parentElement;
    if (!parent) break;
    for (const child of parent.children) {
      if (child === node || skip.has(child.tagName)) continue;
      if (exclude.some((selector) => child.matches(selector))) continue;
      targets.push(child);
    }
    node = parent;
  }
  return targets;
}

export function trapModalFocus(container, { onClose, returnFocusTo, exclude = [] } = {}) {
  if (!container) return () => {};
  const trigger = returnFocusTo ?? document.activeElement;
  const saved = collectBackgroundSiblings(container, exclude).map((el) => {
    const entry = {
      el,
      inert: el.inert,
      ariaHidden: el.getAttribute("aria-hidden"),
    };
    el.inert = true;
    el.setAttribute("aria-hidden", "true");
    return entry;
  });

  let addedTabIndex = false;
  function focusInside() {
    if (container.contains(document.activeElement)) return;
    const items = getFocusable(container);
    if (items.length) {
      items[0].focus();
      return;
    }
    if (!container.hasAttribute("tabindex")) {
      container.setAttribute("tabindex", "-1");
      addedTabIndex = true;
    }
    container.focus();
  }

  // Force layout so newly shown overlays (e.g. .sidebar.open) have client rects before focusing.
  void container.offsetHeight;
  focusInside();
  const frame = requestAnimationFrame(focusInside);

  function onKeyDown(e) {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      onClose?.();
      return;
    }
    if (e.key !== "Tab") return;
    const items = getFocusable(container);
    if (!items.length) {
      e.preventDefault();
      focusInside();
      return;
    }
    const first = items[0];
    const last = items[items.length - 1];
    const active = document.activeElement;
    if (e.shiftKey) {
      if (active === first || !container.contains(active)) {
        e.preventDefault();
        last.focus();
      }
    } else if (active === last || !container.contains(active)) {
      e.preventDefault();
      first.focus();
    }
  }

  document.addEventListener("keydown", onKeyDown);

  let released = false;
  return function release({ restoreFocus = true } = {}) {
    if (released) return;
    released = true;
    cancelAnimationFrame(frame);
    document.removeEventListener("keydown", onKeyDown);
    if (addedTabIndex) container.removeAttribute("tabindex");
    for (const { el, inert, ariaHidden } of saved) {
      el.inert = inert;
      if (ariaHidden === null) el.removeAttribute("aria-hidden");
      else el.setAttribute("aria-hidden", ariaHidden);
    }
    if (
      restoreFocus &&
      trigger &&
      trigger.isConnected &&
      typeof trigger.focus === "function" &&
      trigger.getClientRects().length > 0
    ) {
      trigger.focus();
    }
  };
}
