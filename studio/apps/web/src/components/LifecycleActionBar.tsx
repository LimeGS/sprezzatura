import type { ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { Button } from "../ui";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "./ui/dropdown-menu";

export interface LifecycleAction {
  id: string;
  label: string;
  variant?: "primary" | "subtle" | "ghost" | "danger";
  className?: string;
  icon?: ReactNode;
  disabled?: boolean;
  confirm?: string;
  destructive?: boolean;
  onSelect: () => void;
}

export function LifecycleActionBar({
  leading,
  primaryActions,
  overflowActions = [],
  overflowLabel = "More actions",
  className = "",
}: {
  leading?: ReactNode;
  primaryActions: LifecycleAction[];
  overflowActions?: LifecycleAction[];
  overflowLabel?: string;
  className?: string;
}) {
  const triggerAction = (action: LifecycleAction) => {
    if (action.confirm && !window.confirm(action.confirm)) return;
    action.onSelect();
  };

  return (
    <div className={`flex flex-wrap items-center gap-2 ${className}`}>
      {leading}
      {primaryActions.map((action) => (
        <Button
          key={action.id}
          size="sm"
          variant={action.variant ?? "subtle"}
          disabled={action.disabled}
          className={action.className}
          onClick={() => triggerAction(action)}
        >
          {action.icon}
          {action.label}
        </Button>
      ))}
      {overflowActions.length > 0 ? (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button size="sm" variant="subtle">
              {overflowLabel}
              <ChevronDown className="size-3.5" aria-hidden="true" />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            {overflowActions.map((action) => (
              <DropdownMenuItem
                key={action.id}
                variant={action.destructive || action.variant === "danger" ? "destructive" : "default"}
                disabled={action.disabled}
                onSelect={() => triggerAction(action)}
              >
                {action.icon}
                {action.label}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      ) : null}
    </div>
  );
}
