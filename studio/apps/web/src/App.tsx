import { useEffect } from "react";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { EngineScreen } from "./screens/Engine";
import { NativeRunsScreen } from "./screens/NativeRuns";
import { Button, ConfirmDialogProvider, ProjectProvider, Shell, ErrorNotice, useStudioView, useProject } from "./ui";
import { isNativeEngine, Link, matchRoute, NATIVE_REDIRECT_SCREENS, replaceRoute, useLocation } from "./router";
import { SimpleScreen } from "./screens/Simple";
import { CatalogScreen } from "./screens/Catalog";
import { ResourcesScreen } from "./screens/Resources";
import { PlanScreen } from "./screens/Plan";
import { RunsScreen } from "./screens/Runs";
import { RunScreen } from "./screens/Run";
import { ViewerScreen } from "./screens/Viewer";
import { ExplorerScreen } from "./screens/Explorer";
import { ExperimentsScreen } from "./screens/Experiments";
import { AdminScreen } from "./screens/Admin";
import { MeshExtractorScreen } from "./screens/MeshExtractor";
import { MeshFlattenerScreen } from "./screens/MeshFlattener";

export function App() {
  return (
    <ConfirmDialogProvider>
      <ProjectProvider>
        <Shell>
          <ScreenBoundary />
        </Shell>
      </ProjectProvider>
    </ConfirmDialogProvider>
  );
}

function ScreenBoundary() {
  const { project } = useProject();
  const location = useLocation();
  return (
    <ErrorBoundary variant="route" resetKey={`${project.id}:${location}`}>
      <Screen />
    </ErrorBoundary>
  );
}

function Screen() {
  const { project } = useProject();
  const location = useLocation();
  const view = useStudioView();
  const native = isNativeEngine();
  const pathname = location.split("?")[0];
  const match = matchRoute(pathname);
  const shouldRedirectToEngine = Boolean(native && match && NATIVE_REDIRECT_SCREENS.has(match.screen));

  useEffect(() => {
    if (shouldRedirectToEngine) {
      replaceRoute("/engine");
    }
  }, [shouldRedirectToEngine, location]);

  if (!match) {
    const homeRoute = native ? "/engine" : "/";
    const homeLabel = native ? "Return to Engine" : "Return to Studio";
    return (
      <div className="flex justify-center py-6 md:py-10">
        <section className="w-full max-w-3xl rounded-xl border border-border bg-card px-8 py-12 text-center shadow-sm">
          <h1 className="text-base font-semibold tracking-tight text-stone-100">This screen does not exist</h1>
          <p className="mt-2 text-sm text-muted-foreground">
            The address <span className="text-stone-300">{pathname}</span> is not part of the Studio.
          </p>
          <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
            <Button variant="primary" asChild>
              <Link to={homeRoute}>{homeLabel}</Link>
            </Button>
            <Button variant="subtle" asChild>
              <Link to="/runs">Open Runs</Link>
            </Button>
          </div>
          <p className="mt-5 text-xs text-muted-foreground">
            Switching projects clears stale run and asset links while keeping your current tool.
          </p>
        </section>
      </div>
    );
  }
  if (shouldRedirectToEngine) {
    return <EngineScreen key={project.id} />;
  }
  if (!native && view === "simple" && ["catalog", "simple"].includes(match.screen)) {
    return <SimpleScreen key={project.id} />;
  }
  switch (match.screen) {
    case "simple":
      return <SimpleScreen key={project.id} />;
    case "catalog":
      return <CatalogScreen />;
    case "resources":
      return <ResourcesScreen key={project.id} />;
    case "mesh-extractor":
      return <MeshExtractorScreen key={project.id} />;
    case "mesh-flattener":
      return <MeshFlattenerScreen key={project.id} />;
    case "engine":
      return <EngineScreen key={project.id} />;
    case "plan":
      return <PlanScreen key={project.id} />;
    case "runs":
      return native ? <NativeRunsScreen key={project.id} /> : <RunsScreen key={project.id} />;
    case "run":
      return <RunScreen key={project.id} runId={match.params.runId} />;
    case "viewer":
      return <ViewerScreen key={project.id} />;
    case "explorer":
      return <ExplorerScreen key={project.id} />;
    case "experiments":
      return <ExperimentsScreen key={project.id} />;
    case "admin":
      return <AdminScreen key={project.id} />;
    default:
      return <ErrorNotice error={new Error("unreachable screen")} />;
  }
}
