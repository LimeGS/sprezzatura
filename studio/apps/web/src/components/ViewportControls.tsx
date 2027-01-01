import type { ReactNode } from "react";
import {
  ArrowDown,
  ArrowUp,
  Home,
  MoveDown,
  MoveLeft,
  MoveRight,
  MoveUp,
  RotateCcw,
  RotateCw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { Button } from "./ui/button";

export interface ViewportControlsProps {
  label?: string;
  canRotate?: boolean;
  onRotate?: (dx: number, dy: number) => void;
  onPan?: (dx: number, dy: number) => void;
  onZoom: (direction: 1 | -1) => void;
  onReset: () => void;
  trailing?: ReactNode;
}

export function ViewportControls({
  label = "Viewport controls",
  canRotate = true,
  onRotate,
  onPan,
  onZoom,
  onReset,
  trailing,
}: ViewportControlsProps) {
  return (
    <div role="toolbar" aria-label={label} className="flex flex-wrap items-center gap-x-3 gap-y-2">
      {onRotate ? (
        <div role="group" aria-label="Rotate view" className="flex items-center gap-1">
          <span aria-hidden="true" className="mr-0.5 text-xs text-muted-foreground">
            Rotate
          </span>
          <Button
            type="button"
            variant="outline"
            size="icon-sm"
            aria-label="Rotate left"
            title="Rotate left"
            disabled={!canRotate}
            onClick={() => onRotate(-1, 0)}
          >
            <RotateCcw aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="icon-sm"
            aria-label="Rotate right"
            title="Rotate right"
            disabled={!canRotate}
            onClick={() => onRotate(1, 0)}
          >
            <RotateCw aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="icon-sm"
            aria-label="Rotate up"
            title="Rotate up"
            disabled={!canRotate}
            onClick={() => onRotate(0, 1)}
          >
            <ArrowUp aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="icon-sm"
            aria-label="Rotate down"
            title="Rotate down"
            disabled={!canRotate}
            onClick={() => onRotate(0, -1)}
          >
            <ArrowDown aria-hidden="true" />
          </Button>
        </div>
      ) : null}

      {onPan ? (
        <div role="group" aria-label="Pan view" className="flex items-center gap-1">
          <span aria-hidden="true" className="mr-0.5 text-xs text-muted-foreground">
            Pan
          </span>
          <Button
            type="button"
            variant="outline"
            size="icon-sm"
            aria-label="Pan left"
            title="Pan left"
            onClick={() => onPan(-1, 0)}
          >
            <MoveLeft aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="icon-sm"
            aria-label="Pan right"
            title="Pan right"
            onClick={() => onPan(1, 0)}
          >
            <MoveRight aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="icon-sm"
            aria-label="Pan up"
            title="Pan up"
            onClick={() => onPan(0, 1)}
          >
            <MoveUp aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="outline"
            size="icon-sm"
            aria-label="Pan down"
            title="Pan down"
            onClick={() => onPan(0, -1)}
          >
            <MoveDown aria-hidden="true" />
          </Button>
        </div>
      ) : null}

      <div role="group" aria-label="Zoom view" className="flex items-center gap-1">
        <span aria-hidden="true" className="mr-0.5 text-xs text-muted-foreground">
          Zoom
        </span>
        <Button
          type="button"
          variant="outline"
          size="icon-sm"
          aria-label="Zoom in"
          title="Zoom in"
          onClick={() => onZoom(1)}
        >
          <ZoomIn aria-hidden="true" />
        </Button>
        <Button
          type="button"
          variant="outline"
          size="icon-sm"
          aria-label="Zoom out"
          title="Zoom out"
          onClick={() => onZoom(-1)}
        >
          <ZoomOut aria-hidden="true" />
        </Button>
      </div>

      <Button type="button" variant="outline" size="sm" onClick={onReset}>
        <Home aria-hidden="true" />
        Reset view
      </Button>

      {trailing ? <div className="flex items-center gap-1">{trailing}</div> : null}
    </div>
  );
}
