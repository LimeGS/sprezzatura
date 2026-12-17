import { useMemo, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api, apiUrl, downloadBlob, studioFetch } from "../api/client";
import { newIdempotencyKey } from "../api/idempotency";
import { listResources } from "../api/resources";
import { navigate, useSearchParam, Link } from "../router";
import { Button, ErrorNotice, Input, PageHeader, useProject } from "../ui";

import { ModelView } from "./Viewer";
import type { MeshModel } from "../mesh/geometry";
const productEndpoint = "download_engine_product_v1_projects__project_id__engine_runs__run_id__products__name__get";

type Operation = { invocation: string; summary: string; budget: string | null; stages: boolean; verify: boolean };
const sample = {
  schema: "sprezzatura-native-v1",
  frame: "synthetic/planar",
  calibration: "Two bright and two dark samples per period",
  sheet_step: 1,
  grid: { shape_zyx: [6, 8, 32], spacing_xyz: [1.5, 2.75, 3.75] },
  ct: "ct.npy",
  solver: { mode: "session", maxiter: 1000 },
  surface: { level: 2.15, pitch_um: 1, offsets_um: [-1.5, 0, 1.5] },
};

const gpuSample = {
  ...sample,
  solver: {
    device: "cuda:0",
    mode: "resident",
    dtype: "float64",
    method: "pcg",
    preconditioner: "jacobi",
    rtol: 1e-10,
    maxiter: 4000,
  },
};

interface EngineRun {
  run_id: string;
  operation: string;
  command: string;
  status: string;
  result?: Record<string, unknown>;
  manifest_sha256?: string;
  products?: Record<string, string>;
  binary_sha256: string;
  cuda_sha256?: string;
}

function EngineProducts({ project, run }: { project: string; run: EngineRun }) {
  const [error, setError] = useState<unknown>(null);
  const [expanded, setExpanded] = useState(false);
  const binding = run.products?.["mesh.obj"];
  const model = useMemo<MeshModel | undefined>(() => {
    if (!binding) return;
    const disabled = { available: false, reason: null };
    return {
      id: "native",
      binding,
      name: "Native mesh",
      path: "mesh.obj",
      format: "obj",
      bytes: 0,
      modes: { "3d": { available: true, reason: null }, flat: disabled, "3d-ct": disabled, "flat-ct": disabled },
    };
  }, [binding]);
  const url = (name: string) => apiUrl(productEndpoint, { path: { project_id: project, run_id: run.run_id, name } });
  const download = async (name: string) => {
    try {
      const response = await studioFetch(url(name));
      if (!response.ok || response.headers.get("etag") !== '"' + run.products?.[name] + '"')
        throw new Error("Product no longer matches the completion receipt.");
      downloadBlob(await response.blob(), name);
    } catch (reason) {
      setError(reason);
    }
  };
  if (!run.products || !Object.keys(run.products).length) return null;
  return (
    <section className="space-y-3">
      <h2 className="text-xl">Products</h2>
      {error ? <ErrorNotice error={error} /> : null}
      <div className="flex flex-wrap gap-2">
        {Object.entries(run.products).map(([name, sha]) => (
          <Button key={name} title={sha} variant="subtle" onClick={() => void download(name)}>
            {name}
          </Button>
        ))}
      </div>
      {model && (
        <details
          onToggle={(e) => {
            setExpanded(e.currentTarget.open);
          }}
        >
          <summary className="cursor-pointer py-3">Mesh viewer</summary>
          {expanded && (
            <ModelView
              key={binding}
              projectId={project}
              runId={run.run_id}
              model={model}
              initiallyFlat={false}
              nativeUrl={url("mesh.obj")}
            />
          )}
        </details>
      )}
    </section>
  );
}

function EngineHistory({ project }: { project: string }) {
  const [cursor, setCursor] = useState<string | null>(null);
  const history = useQuery({
    queryKey: ["engine-history", project, cursor],
    queryFn: () =>
      api<{ runs: EngineRun[]; next_cursor: string | null }>(
        "list_engine_runs_v1_projects__project_id__engine_runs_get",
        { path: { project_id: project }, query: { cursor } },
      ),
    refetchInterval: (q) => (q.state.data?.runs.some((r) => ["QUEUED", "RUNNING"].includes(r.status)) ? 2500 : false),
    retry: false,
  });
  if (history.error) return <ErrorNotice error={history.error} />;
  if (!history.data?.runs.length) return null;
  return (
    <section className="space-y-3">
      <h2 className="text-xl">Project runs</h2>
      {history.data.runs.map((r) => (
        <div key={r.run_id} className="flex flex-wrap gap-3">
          <Link className="underline" to={"/engine?run=" + r.run_id}>
            {r.command} · {r.run_id}
          </Link>
          <span>{r.status}</span>
        </div>
      ))}
      {cursor && <Button onClick={() => setCursor(null)}>First page</Button>}
      {history.data.next_cursor && <Button onClick={() => setCursor(history.data.next_cursor)}>Next page</Button>}
    </section>
  );
}

export function EngineScreen() {
  const { project } = useProject();
  const path = { project_id: project.id };
  const runId = useSearchParam("run");
  const [operation, setOperation] = useState("run");
  const retry = useRef<{ fingerprint: string; key: string } | null>(null);
  const [until, setUntil] = useState("");
  const [recipe, setRecipe] = useState("");
  const [source, setSource] = useState("");
  const [budget, setBudget] = useState("");
  const [inputs, setInputs] = useState([{ name: "ct.npy", id: "" }]);
  const runtime = useQuery({
    queryKey: ["engine-runtime"],
    queryFn: () =>
      api<{ operations: Operation[]; native_operations?: Operation[]; runtime_identity?: { cuda_sha256?: string } }>(
        "operations_v1_operations_get",
      ),
    retry: false,
  });
  const resources = useQuery({
    queryKey: ["engine-inputs", project.id],
    queryFn: () => listResources(project.id),
    enabled: !runId,
  });
  const run = useQuery({
    queryKey: ["engine", project.id, runId],
    enabled: !!runId,
    retry: false,
    queryFn: () =>
      api<EngineRun>("get_engine_run_v1_projects__project_id__engine_runs__run_id__get", {
        path: { ...path, run_id: runId! },
      }),
    refetchInterval: (q) => (["QUEUED", "RUNNING"].includes(q.state.data?.status ?? "") ? 1200 : false),
  });
  const submit = useMutation({
    mutationFn: async (action: "start" | "verify" | "resume") => {
      const options = budget !== "" && action !== "verify" ? { iterations: Number(budget) } : {};
      const fingerprint = JSON.stringify([project.id, runId, action, operation, recipe, inputs, source, budget, until]);
      if (retry.current?.fingerprint !== fingerprint) retry.current = { fingerprint, key: newIdempotencyKey() };
      const headers = { "Idempotency-Key": retry.current.key };
      if (action !== "start")
        return api<EngineRun>("continue_engine_run_v1_projects__project_id__engine_runs__run_id__post", {
          path: { ...path, run_id: runId! },
          headers,
          body: { action, ...options, ...(action === "verify" && run.data?.operation === "run" ? { chunk: 32 } : {}) },
        });
      const bindings = Object.fromEntries(inputs.map(({ name, id }) => [name, id]));
      if (Object.keys(bindings).length !== inputs.length) throw new Error("Use a distinct filename for every input.");
      return api<EngineRun>("start_engine_run_v1_projects__project_id__engine_runs_post", {
        path,
        headers,
        body: {
          operation,
          ...(operation === "run" && until ? { until } : {}),
          recipe: JSON.parse(recipe),
          inputs: bindings,
          ...options,
          ...(operation === "scroll run" ? { source: JSON.parse(source) } : {}),
        },
      });
    },
    onSuccess: async (result) => {
      retry.current = null;
      setBudget("");
      if (!runId) navigate("/engine?run=" + result.run_id);
      else await run.refetch();
    },
  });
  const data = run.data;
  const operations = runtime.data?.native_operations ?? runtime.data?.operations ?? [];
  const selected = operations.find((op) => op.invocation === (data?.operation ?? operation));
  const iterations = (
    <label className="block max-w-xs text-sm">
      Absolute iteration or sweep budget (optional)
      <Input type="number" min={0} max={1000000} value={budget} onChange={(e) => setBudget(e.target.value)} />
    </label>
  );
  const style = "min-w-0 w-full rounded border bg-background p-3 font-mono text-sm";
  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Sprezzatura · C++"
        title={runId ? "Native run" : "Run a C++ workflow"}
        description="The C++ worker reads a private copy of each selected project revision. Use local filenames in the recipe."
      />
      {resources.error && <ErrorNotice error={resources.error} />}
      {runtime.error && <ErrorNotice error={runtime.error} />}
      {submit.error && <ErrorNotice error={submit.error} />}
      {run.error && <ErrorNotice error={run.error} />}
      {runId ? (
        <section className="space-y-4">
          <Link className="underline" to="/engine">
            New native run
          </Link>
          {data && (
            <>
              <h2 className="text-xl">
                {data.command} · <span role="status">{data.status}</span>
              </h2>
              <p className="break-all font-mono text-xs">Engine SHA-256 · {data.binary_sha256}</p>
              {data.cuda_sha256 && (
                <p className="break-all font-mono text-xs">CUDA field plugin SHA-256 · {data.cuda_sha256}</p>
              )}
              {data.result && (
                <pre className="overflow-auto rounded border p-4">{JSON.stringify(data.result, null, 2)}</pre>
              )}
              <EngineProducts project={project.id} run={data} />
              {["FAILED", "REJECTED", "RECONCILIATION_REQUIRED"].includes(data.status) && (
                <p>Check the input revisions and recipe. The worker log contains the diagnostic.</p>
              )}
              {data.manifest_sha256 && (
                <>
                  {selected?.budget && iterations}
                  <div className="flex gap-3">
                    <Button disabled={submit.isPending} onClick={() => submit.mutate("resume")}>
                      Resume
                    </Button>
                    {selected?.verify && (
                      <Button disabled={submit.isPending} onClick={() => submit.mutate("verify")}>
                        Verify
                      </Button>
                    )}
                  </div>
                </>
              )}
            </>
          )}
        </section>
      ) : (
        <form
          className="space-y-5"
          onSubmit={(e) => {
            e.preventDefault();
            submit.mutate("start");
          }}
        >
          <label className="block text-sm">
            Operation
            <select
              className={style}
              aria-label="Operation"
              value={operation}
              onChange={(e) => {
                setUntil("");
                setOperation(e.target.value);
                setRecipe("");
                setSource("");
                setInputs([{ name: "ct.npy", id: "" }]);
                setBudget("");
              }}
            >
              {operations.map((op) => (
                <option key={op.invocation}>{op.invocation}</option>
              ))}
            </select>
          </label>
          <p role="status">{runtime.isLoading ? "Loading operations…" : selected?.summary}</p>
          <div className="flex items-center justify-between">
            <h2>Project inputs</h2>
            <Link className="underline" to="/resources">
              Import a resource
            </Link>
          </div>
          {inputs.map((input, index) => (
            <div key={index} className="flex flex-col items-stretch gap-2 sm:flex-row sm:items-center">
              <Input
                required
                aria-label={"Filename " + (index + 1)}
                value={input.name}
                onChange={(e) =>
                  setInputs(inputs.map((item, i) => (i === index ? { ...item, name: e.target.value } : item)))
                }
              />
              <select
                className={style}
                required
                aria-label={"Revision " + (index + 1)}
                value={input.id}
                onChange={(e) =>
                  setInputs(inputs.map((item, i) => (i === index ? { ...item, id: e.target.value } : item)))
                }
              >
                <option value="">Select a revision</option>
                {resources.data?.resources
                  .filter((r) => r.status === "AVAILABLE" && r.latest_revision_id)
                  .map((r) => (
                    <option key={r.id} value={r.latest_revision_id!}>
                      {r.name} · v{r.latest_revision_no}
                    </option>
                  ))}
              </select>
              {inputs.length > 1 && (
                <Button type="button" variant="subtle" onClick={() => setInputs(inputs.filter((_, i) => i !== index))}>
                  Remove
                </Button>
              )}
            </div>
          ))}
          <Button type="button" variant="subtle" onClick={() => setInputs([...inputs, { name: "", id: "" }])}>
            Add input
          </Button>
          <label className="block text-sm">
            Recipe JSON
            <textarea required className={style} rows={12} value={recipe} onChange={(e) => setRecipe(e.target.value)} />
          </label>
          {operation === "run" && (
            <Button type="button" variant="subtle" onClick={() => setRecipe(JSON.stringify(sample, null, 2))}>
              Load synthetic CT example
            </Button>
          )}
          {operation === "run" && runtime.data?.runtime_identity?.cuda_sha256 && (
            <Button type="button" variant="subtle" onClick={() => setRecipe(JSON.stringify(gpuSample, null, 2))}>
              Load CUDA field example
            </Button>
          )}
          {operation === "scroll run" && (
            <label className="block">
              source.json
              <textarea
                required
                rows={8}
                className={style}
                value={source}
                onChange={(e) => setSource(e.target.value)}
              />
            </label>
          )}
          {selected?.stages && (
            <label className="block text-sm">
              Stop after stage
              <select className={style} value={until} onChange={(e) => setUntil(e.target.value)}>
                <option value="">Full workflow</option>
                {["prepare", "field", "mesh", "flatten", "render"].map((stage) => (
                  <option key={stage}>{stage}</option>
                ))}
              </select>
            </label>
          )}
          {selected?.budget && iterations}
          <Button type="submit" disabled={submit.isPending || !selected}>
            Queue native run
          </Button>
        </form>
      )}
      {!runId && <EngineHistory key={project.id} project={project.id} />}
    </div>
  );
}
