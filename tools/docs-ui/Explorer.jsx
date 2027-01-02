import React, { useState, useEffect, lazy, Suspense } from "react";
import { Tabs, TabsContent, TabsTrigger, TabsList } from "fumadocs-ui/components/ui/tabs";
import { Box, ScanLine, TriangleAlert, NotebookText, ArrowUpRight } from "lucide-react";
import { Lab } from "./Labs.jsx";
const Viewer = lazy(() => import("./Viewer.jsx"));
const modes = [
  ["synthetic", Box, "Synthetic"],
  ["ct", ScanLine, "Real CT"],
  ["fail", TriangleAlert, "Failure case"],
];
const query = () => new URLSearchParams(location.search).get("view");
function Section({ mode, stage, base, privateSite }) {
  const [data, update] = useState(null);
  const [error, fail] = useState(false);
  const measured = privateSite && mode !== "synthetic";
  const mesh = stage === "flattening";
  useEffect(() => {
    if (!measured || mesh) return;
    const abort = new AbortController();
    fetch(base + "assets/ct/data.json", { signal: abort.signal })
      .then((r) => {
        if (!r.ok) throw Error("CT data unavailable");
        return r.json();
      })
      .then((result) => {
        if (result.schema !== 1) throw Error("Unexpected CT schema");
        update(result);
      })
      .catch(() => {
        if (!abort.signal.aborted) fail(true);
      });
    return () => abort.abort();
  }, [base, measured, mesh]);
  if (!measured && mode === "ct")
    return (
      <div className="ct-help">
        <h3>Replay PHerc0139 in private</h3>
        <p>
          The public guide contains the measured results and the code. Run the notebook to add the interactive CT views
          to a local copy of all nine guides.
        </p>
        <div className="links">
          <a className="primary" href={base + "notebooks/#replay-a-real-crop"}>
            Build the private guide <ArrowUpRight size={15} />
          </a>
          <a href={base + "notebooks/real-ct/#" + stage}>
            Read the code <NotebookText size={15} />
          </a>
          <a href="#real-ct-example">Measured results</a>
        </div>
      </div>
    );
  if (error) return <p role="alert">Cannot read the private CT data. Rebuild the private copy.</p>;
  if (measured && !mesh && !data) return <p role="status">Loading the measured CT samples…</p>;
  if (!mesh) return <Lab stage={stage} mode={mode} data={data} />;
  return (
    <Suspense fallback={<p role="status">Loading the 3D mesh…</p>}>
      <Viewer mode={mode} measured={measured} />
      <p className="figtext">
        {mode === "synthetic"
          ? "Move the slider to see how the curved surface unfolds into a UV chart."
          : mode === "ct"
            ? "PHerc0139 · 21,845 vertices · 42,774 faces · Median edge ratio 1.0001."
            : measured
              ? "Control on PHerc0139. Doubling U increases the median edge ratio to 1.5695."
              : "This control doubles U. The synthetic notebook also tests a fold."}
      </p>
      <details className="legend">
        <summary>About this view</summary>
        <p>
          The slider interpolates between shapes. It does not show solver iterations. Color helps you follow the
          surface. It does not measure distortion. Drag the canvas, click the rotation buttons, or press arrow keys to
          rotate, and scroll or use + and − to zoom.
        </p>
      </details>
    </Suspense>
  );
}
export function Explorer(props) {
  const [mode, setMode] = useState(modes.some(([id]) => id === query()) ? query() : "synthetic");
  const [syntheticError, selectError] = useState(new URLSearchParams(location.search).get("control") === "synthetic");
  const measured = props.privateSite && mode !== "synthetic" && !(mode === "fail" && syntheticError);
  useEffect(() => {
    const book = measured || mode === "ct" ? "real-ct" : "patch";
    for (const link of document.querySelectorAll("[data-notebook]")) {
      link.href = props.base + "notebooks/" + book + "/#" + props.stage;
      link.title = book === "patch" ? "Synthetic notebook" : "Real CT notebook";
    }
  }, [measured, mode, props.base, props.stage]);
  function control(synthetic) {
    const next = new URL(location.href);
    if (synthetic) next.searchParams.set("control", "synthetic");
    else next.searchParams.delete("control");
    history.replaceState(null, "", next);
    selectError(synthetic);
  }
  function change(view) {
    const next = new URL(location.href);
    if (view === "synthetic") next.searchParams.delete("view");
    else next.searchParams.set("view", view);
    history.replaceState(null, "", next);
    setMode(view);
  }
  return (
    <Tabs value={mode} onValueChange={change}>
      <TabsList className="tabs" aria-label="Select example">
        {modes.map(([id, Icon, title]) => (
          <TabsTrigger key={id} value={id}>
            <Icon size={16} />
            {title}
          </TabsTrigger>
        ))}
      </TabsList>
      {modes.map(([id]) => (
        <TabsContent key={id} value={id}>
          {id === "fail" && props.privateSite && (
            <label className="data-choice">
              Failure input
              <select
                value={syntheticError ? "synthetic" : "ct"}
                onChange={(e) => control(e.target.value === "synthetic")}
              >
                <option value="ct">PHerc0139</option>
                <option value="synthetic">Synthetic</option>
              </select>
            </label>
          )}
          <Section key={String(measured)} mode={id} {...props} privateSite={measured} />
        </TabsContent>
      ))}
    </Tabs>
  );
}
