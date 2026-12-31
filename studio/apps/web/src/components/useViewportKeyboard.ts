import { useCallback, useRef, type KeyboardEvent as ReactKeyboardEvent } from "react";

export interface ViewportActions {
  rotate?: (dx: number, dy: number) => void;
  pan?: (dx: number, dy: number) => void;
  zoom: (direction: 1 | -1) => void;
  reset: () => void;
}

export interface UseViewportKeyboardOptions {
  actions: ViewportActions;
  canRotate?: boolean;
}

export interface ViewportKeyEvent {
  key: string;
  shiftKey: boolean;
  ctrlKey: boolean;
  metaKey: boolean;
  altKey: boolean;
  preventDefault: () => void;
}

const ARROW_DELTAS: Record<string, readonly [number, number]> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, 1],
  ArrowDown: [0, -1],
};

export function createViewportKeyDownHandler({
  actions,
  canRotate = true,
}: UseViewportKeyboardOptions): (event: ViewportKeyEvent) => void {
  return (event: ViewportKeyEvent) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;

    const arrow = ARROW_DELTAS[event.key];
    if (arrow) {
      const [dx, dy] = arrow;
      if ((event.shiftKey || !canRotate) && actions.pan) {
        event.preventDefault();
        actions.pan(dx, dy);
      } else if (!event.shiftKey && canRotate && actions.rotate) {
        event.preventDefault();
        actions.rotate(dx, dy);
      }
      return;
    }

    if (event.key === "+" || event.key === "=") {
      event.preventDefault();
      actions.zoom(1);
      return;
    }

    if (event.key === "-") {
      event.preventDefault();
      actions.zoom(-1);
      return;
    }

    if (event.key === "0" || event.key === "Home") {
      event.preventDefault();
      actions.reset();
    }
  };
}

export function useViewportKeyboard(
  options: UseViewportKeyboardOptions,
): (event: ReactKeyboardEvent<HTMLElement>) => void {
  const latest = useRef(options);
  latest.current = options;

  return useCallback((event: ReactKeyboardEvent<HTMLElement>) => {
    createViewportKeyDownHandler(latest.current)(event);
  }, []);
}
