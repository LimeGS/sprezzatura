import { useEffect } from "react";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { EngineScreen } from "./screens/Engine";
import { NativeRunsScreen } from "./screens/NativeRuns";
import { ConfirmDialogProvider, ProjectProvider, Shell, Empty, ErrorNotice, useStudioView, useProject } from "./ui";
import { isNativeEngine, matchRoute, NATIVE_REDIRECT_SCREENS, replaceRoute, useLocation } from "./router";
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
  const pathname = location.split("?")[0];
  return (
    <ErrorBoundary variant="route" resetKey={`${project.id}:${pathname}`}>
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
    return (
      <Empty headingAs="h1" title="This screen does not exist">
        The address {pathname} is not part of the Studio.
      </Empty>
    );
  }
  if (shouldRedirectToEngine) {
    return <EngineScreen key={project.id} />;
  }
  if (!native && view === "simple" && ["catalog", "simple"].includes(match.screen)) {
    return <SimpleScreen />;
  }
  switch (match.screen) {
    case "simple":
      return <SimpleScreen />;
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
      return <ViewerScreen />;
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
