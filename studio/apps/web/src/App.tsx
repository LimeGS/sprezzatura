import { ErrorBoundary } from "./components/ErrorBoundary";
import { EngineScreen } from "./screens/Engine";
import { ProjectProvider, Shell, Empty, ErrorNotice, useStudioView, useProject } from "./ui";
import { matchRoute, useLocation } from "./router";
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
    <ProjectProvider>
      <Shell>
        <ScreenBoundary />
      </Shell>
    </ProjectProvider>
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
  const pathname = location.split("?")[0];
  const match = matchRoute(pathname);
  if (!match) {
    return <Empty title="This screen does not exist">The address {pathname} is not part of the Studio.</Empty>;
  }
  if (
    import.meta.env.VITE_NATIVE_ENGINE !== "0" &&
    (["catalog", "simple", "plan", "runs"].includes(match.screen) || ["/experiments"].includes(pathname))
  ) {
    return <EngineScreen key={project.id} />;
  }
  if (view === "simple" && ["catalog", "simple"].includes(match.screen)) {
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
      return <PlanScreen />;
    case "runs":
      return <RunsScreen />;
    case "run":
      return <RunScreen runId={match.params.runId} />;
    case "viewer":
      return <ViewerScreen />;
    case "explorer":
      return <ExplorerScreen />;
    case "experiments":
      return <ExperimentsScreen />;
    case "admin":
      return <AdminScreen />;
    default:
      return <ErrorNotice error={new Error("unreachable screen")} />;
  }
}
