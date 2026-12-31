import * as React from "react";
import { cn } from "@/lib/utils";

type ProgressBarProps = React.ComponentProps<"div"> & {
  value?: number | null;
  indicatorClassName?: string;
};

function ProgressBar({ className, value, indicatorClassName, children, ...props }: ProgressBarProps) {
  const percent = value == null || !Number.isFinite(value) ? null : Math.max(0, Math.min(100, value));

  return (
    <div
      role="progressbar"
      data-slot="progress"
      className={cn("h-2.5 w-full overflow-hidden rounded-full border border-input bg-ink-900", className)}
      {...props}
    >
      {children ??
        (percent !== null ? (
          <div
            data-slot="progress-indicator"
            className={cn("h-full rounded-full bg-blue-400", indicatorClassName)}
            style={{ width: `${percent}%` }}
          />
        ) : null)}
    </div>
  );
}

export { ProgressBar };
