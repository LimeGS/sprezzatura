import { Component, type ErrorInfo, type ReactNode } from "react";
import { Button } from "./ui/button";
import { Disclosure } from "../ui";

export interface ErrorBoundaryProps {
  children: ReactNode;
  variant?: "root" | "route";
  resetKey?: string;
  onReload?: () => void;
}

interface ErrorBoundaryState {
  error: Error | null;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: unknown): ErrorBoundaryState {
    return { error: error instanceof Error ? error : new Error(String(error)) };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("Studio error boundary caught render exception:", error, info.componentStack);
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.error && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ error: null });
    }
  }

  private handleReset = (): void => {
    this.setState({ error: null });
  };

  private handleReload = (): void => {
    if (this.props.onReload) {
      this.props.onReload();
    } else {
      window.location.reload();
    }
  };

  render(): ReactNode {
    const { error } = this.state;
    if (!error) return this.props.children;

    const isRoot = this.props.variant === "root";
    const technical = [error.message, error.stack].filter(Boolean).join("\n\n");

    const card = (
      <section
        role="alert"
        className="w-full max-w-xl rounded-xl border border-rose-500/30 bg-rose-950/20 p-6 text-sm text-stone-200 shadow-sm"
      >
        <p className="font-mono text-[11px] uppercase tracking-wide text-rose-300/80">
          {isRoot ? "APPLICATION ERROR" : "SCREEN ERROR"}
        </p>
        <h2 className="mt-1 text-lg font-semibold text-rose-100">
          {isRoot ? "Something went wrong while loading Studio" : "This screen ran into an unexpected error"}
        </h2>
        <p className="mt-2 leading-relaxed text-stone-300">
          {isRoot
            ? "An unexpected error interrupted the workspace. Reload the application to restore your session."
            : "Your workspace navigation is still available. Try loading this screen again, reload the app, or switch to another tool in the sidebar."}
        </p>
        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          {!isRoot ? (
            <Button type="button" size="sm" variant="default" onClick={this.handleReset}>
              Try again
            </Button>
          ) : null}
          <Button type="button" size="sm" variant={isRoot ? "default" : "outline"} onClick={this.handleReload}>
            Reload app
          </Button>
        </div>
        {technical ? (
          <Disclosure
            summary="Technical details"
            variant="subtle"
            forceMount
            className="mt-4 text-xs"
            triggerClassName="text-rose-200/75 hover:text-rose-200"
          >
            <pre className="max-h-56 overflow-auto rounded bg-black/30 p-3 font-mono text-[11px] text-rose-100/75">
              {technical}
            </pre>
          </Disclosure>
        ) : null}
      </section>
    );

    if (isRoot) {
      return (
        <div className="flex min-h-screen items-center justify-center bg-background p-6 text-foreground">{card}</div>
      );
    }

    return <div className="py-8">{card}</div>;
  }
}
