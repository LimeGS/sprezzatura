import { useMemo, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api, apiJson, apiUrl, downloadBoundFile } from "../api/client";
import type { EngineAttempts, EngineEvents, EngineProducts as ProductPage } from "../api/schema";
import { newIdempotencyKey } from "../api/idempotency";
import { listResources } from "../api/resources";
import { navigate, useSearchParam, Link } from "../router";
import { Button, ErrorNotice, Input, PageHeader, useProject } from "../ui";

import { ModelView } from "./Viewer";
import type { MeshModel } from "../mesh/geometry";
const productEndpoint = "download_engine_product_v1_projects__project_id__engine_runs__run_id__products__name__get";

function documentText(text: string) {
  // Check the syntax, then let the server validate duplicate keys and exact numbers.
  const value = JSON.parse(text);
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Expected a JSON object.");
  return text;
}

type Operation = {
  invocation: string;
  summary: string;
  budget: string | null;
  stages: boolean;
  resume: boolean;
  resume_stages: boolean;
  keep_sweeps: boolean;
  verify: boolean;
  requires_provider?: boolean;
  inline_options?: Record<string, string> | null;
  input_fields?: string[] | null;
};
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
  attempt_id: string;
  publication_attempt_id?: string;
  operation: string;
  command: string;
  status: string;
  result?: Record<string, unknown>;
  manifest_sha256?: string;
  products?: Record<string, string>;
  partial?: boolean;
  diagnostic?: { category: string; field: string; hint: string };
  binary_sha256: string;
  cuda_sha256?: string;
}

function EngineProducts({ project, run }: { project: string; run: EngineRun }) {
  const [error, setError] = useState<unknown>(null);
  const [expanded, setExpanded] = useState(false);
  const [cursor, setCursor] = useState<string | null>(null);
  const products = useQuery({
    queryKey: ["engine-products", project, run.run_id, run.attempt_id, cursor],
    enabled: !!run.products && Object.keys(run.products).length > 0,
    queryFn: () =>
      api<ProductPage>("list_engine_products_v1_projects__project_id__engine_runs__run_id__products_get", {
        path: { project_id: project, run_id: run.run_id },
        query: { cursor, limit: 100 },
      }),
    retry: false,
  });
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
  const download = async (name: string, sha256: string, bytes: number) => {
    try {
      setError(null);
      const attempt = run.publication_attempt_id ?? run.attempt_id;
      if (sha256 !== run.products?.[name] || products.data?.attempt_id !== attempt)
        throw new Error("Product no longer matches the completion receipt.");
      await downloadBoundFile(url(name), name, sha256, true, bytes);
    } catch (reason) {
      setError(reason);
    }
  };
  if (!run.products || !Object.keys(run.products).length) return null;
  return (
    <section className="space-y-3">
      <h2 className="text-xl">Products</h2>
      {run.partial && <p>Partial results from committed stages. The workflow is paused.</p>}
      {error ? <ErrorNotice error={error} /> : null}
      {products.error && <ErrorNotice error={products.error} />}
      <div className="flex flex-wrap gap-2">
        {products.data?.items.map(({ name, sha256, bytes }) => (
          <Button key={name} title={sha256} variant="subtle" onClick={() => void download(name, sha256, bytes)}>
            {name}
          </Button>
        ))}
      </div>
      {cursor && <Button onClick={() => setCursor(null)}>First products</Button>}
      {products.data?.next_cursor && (
        <Button onClick={() => setCursor(products.data.next_cursor)}>Next products</Button>
      )}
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

function AttemptHistory({ project, run }: { project: string; run: EngineRun }) {
  const [cursor, setCursor] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(run.attempt_id);
  const [offset, setOffset] = useState(0);
  const path = { project_id: project, run_id: run.run_id };
  const history = useQuery({
    queryKey: ["engine-attempts", project, run.run_id, run.attempt_id, cursor],
    queryFn: () =>
      api<EngineAttempts>("list_engine_attempts_v1_projects__project_id__engine_runs__run_id__attempts_get", {
        path,
        query: { cursor },
      }),
    retry: false,
  });
  const events = useQuery({
    queryKey: ["engine-events", project, run.run_id, attempt, offset],
    queryFn: () =>
      api<EngineEvents>(
        "engine_attempt_events_v1_projects__project_id__engine_runs__run_id__attempts__attempt_id__events_get",
        { path: { ...path, attempt_id: attempt }, query: { cursor: offset } },
      ),
    refetchInterval: (q) => (q.state.data?.terminal === false ? 2500 : false),
    retry: false,
  });
  const page = events.data;
  return (
    <details className="space-y-2">
      <summary className="cursor-pointer">Attempt history</summary>
      {history.error && <ErrorNotice error={history.error} />}
      {history.data?.attempts.map((item) => (
        <Button
          key={item.attempt_id}
          variant="subtle"
          aria-pressed={attempt === item.attempt_id}
          onClick={() => {
            setAttempt(item.attempt_id);
            setOffset(0);
          }}
        >
          {item.command} · {item.submitted_at} · {item.attempt_id}
        </Button>
      ))}
      {cursor && <Button onClick={() => setCursor(null)}>Newest attempts</Button>}
      {history.data?.next_cursor && <Button onClick={() => setCursor(history.data.next_cursor)}>Older attempts</Button>}
      {events.error && <ErrorNotice error={events.error} />}
      {page && (
        <>
          <p className="break-all">
            {attempt} · {page.status}
          </p>
          {page.diagnostic && (
            <p>
              {page.diagnostic.field}: {page.diagnostic.hint}
            </p>
          )}
          <ol className="overflow-auto font-mono text-xs">
            {page.events.map((item, index) => (
              <li key={item.seq ?? index}>{JSON.stringify(item)}</li>
            ))}
          </ol>
          {offset > 0 && <Button onClick={() => setOffset(0)}>First events</Button>}
          {page.next_cursor !== null && page.next_cursor > offset && (
            <Button onClick={() => setOffset(page.next_cursor!)}>Next events</Button>
          )}
        </>
      )}
    </details>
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
  const [keep, setKeep] = useState("");
  const [chunk, setChunk] = useState("");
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
  const capabilities = useQuery({
    queryKey: ["engine-capabilities"],
    enabled:
      !runId &&
      (!!runtime.data?.runtime_identity?.cuda_sha256 ||
        operation === "fetch-zarr" ||
        !!runtime.data?.operations.find((item) => item.invocation === operation)?.requires_provider),
    queryFn: () =>
      api<{
        engine?: {
          cuda_probe_matches?: boolean;
          worker_status: string;
          inference_authorized?: boolean;
          inference_cuda_authorized?: boolean;
          online_fetch_authorized?: boolean;
        };
      }>("capabilities_v1_capabilities_get"),
    retry: false,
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
    mutationFn: async (action: "start" | "verify" | "resume" | "stop") => {
      const options = {
        ...(selected?.budget && budget !== "" ? { iterations: Number(budget) } : {}),
        ...(selected?.keep_sweeps && keep !== "" ? { keep_sweeps: Number(keep) } : {}),
        ...((runId ? selected?.resume_stages : selected?.stages) && until ? { until } : {}),
      };
      const fingerprint = JSON.stringify([
        project.id,
        runId,
        run.data?.attempt_id,
        action,
        operation,
        recipe,
        inputs,
        source,
        options,
        chunk,
      ]);
      if (retry.current?.fingerprint !== fingerprint) retry.current = { fingerprint, key: newIdempotencyKey() };
      const headers = { "Idempotency-Key": retry.current.key };
      if (action !== "start")
        return api<EngineRun>("continue_engine_run_v1_projects__project_id__engine_runs__run_id__post", {
          path: { ...path, run_id: runId! },
          headers,
          body:
            action === "stop"
              ? { action, expected_attempt_id: run.data?.attempt_id }
              : action === "verify"
                ? { action, ...(canChunk && chunk ? { chunk: Number(chunk) } : {}) }
                : { action, ...options },
        });
      const bindings = Object.fromEntries(inputs.map(({ name, id }) => [name, id]));
      if (Object.keys(bindings).length !== inputs.length) throw new Error("Use a distinct filename for every input.");
      const fields = JSON.stringify({ operation, inputs: bindings, ...options }).slice(0, -1);
      const volume = operation === "scroll run" ? `,"source":${documentText(source)}` : "";
      return apiJson<EngineRun>(
        "start_engine_run_v1_projects__project_id__engine_runs_post",
        { path, headers },
        `${fields},"recipe":${documentText(recipe)}${volume}}`,
      );
    },
    onSuccess: async (result) => {
      retry.current = null;
      setBudget("");
      setKeep("");
      setUntil("");
      setChunk("");
      if (!runId) navigate("/engine?run=" + result.run_id);
      else await run.refetch();
    },
  });
  const data = run.data;
  const operations = runtime.data?.native_operations ?? runtime.data?.operations ?? [];
  const selected = operations.find((op) => op.invocation === (data?.operation ?? operation));
  const unavailable = selected?.requires_provider && !capabilities.data?.engine?.inference_authorized;
  const canChunk = ["run", "prepared build", "scroll tiles"].includes(data?.operation ?? "");
  const style = "min-w-0 w-full rounded border bg-background p-3 font-mono text-sm";
  const stages = (
    <label className="block text-sm">
      Stop after stage
      <select className={style} value={until} onChange={(e) => setUntil(e.target.value)}>
        <option value="">Full workflow</option>
        {["prepare", "field", "mesh", "flatten", "render"].map((stage) => (
          <option key={stage}>{stage}</option>
        ))}
      </select>
    </label>
  );
  const iterations = (
    <label className="block max-w-xs text-sm">
      Absolute iteration or sweep budget (optional)
      <Input type="number" min={0} max={1000000} value={budget} onChange={(e) => setBudget(e.target.value)} />
    </label>
  );
  const retention = selected?.keep_sweeps && (
    <label className="block max-w-xs text-sm">
      Latest sweep fields to keep (blank keeps all)
      <Input type="number" min={1} value={keep} onChange={(e) => setKeep(e.target.value)} />
    </label>
  );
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
              <EngineProducts key={data.attempt_id} project={project.id} run={data} />
              <AttemptHistory key={data.attempt_id} project={project.id} run={data} />
              {selected?.resume && ["RUNNING", "QUEUED"].includes(data.status) && !data.command.endsWith("verify") && (
                <Button disabled={submit.isPending} onClick={() => submit.mutate("stop")}>
                  Request stop
                </Button>
              )}
              {submit.data?.status === "STOP_REQUESTED" &&
                submit.data.attempt_id === data.attempt_id &&
                ["RUNNING", "QUEUED"].includes(data.status) && (
                  <p role="status">Stop requested. Waiting for the worker.</p>
                )}
              {data.diagnostic ? (
                <p role="alert">
                  {data.diagnostic.field}: {data.diagnostic.hint} Attempt: {data.attempt_id}
                </p>
              ) : (
                ["FAILED", "REJECTED", "RECONCILIATION_REQUIRED"].includes(data.status) && (
                  <p>Check the input revisions and recipe. The worker log contains the diagnostic.</p>
                )
              )}
              {data.manifest_sha256 && selected?.resume && (
                <>
                  {selected?.budget && iterations}
                  {retention}
                  {selected?.resume_stages && stages}
                  {canChunk && (
                    <label className="block max-w-xs text-sm">
                      Verification chunk (optional)
                      <Input
                        type="number"
                        min={1}
                        max={65536}
                        value={chunk}
                        onChange={(e) => setChunk(e.target.value)}
                      />
                    </label>
                  )}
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
                setKeep("");
                const fields = operations.find((op) => op.invocation === e.target.value)?.input_fields;
                setRecipe(["demo", "doctor"].includes(e.target.value) ? "{}" : "");
                setSource("");
                setInputs(fields?.length === 0 ? [] : [{ name: fields ? "" : "ct.npy", id: "" }]);
                setBudget("");
              }}
            >
              {operations.map((op) => (
                <option key={op.invocation}>{op.invocation}</option>
              ))}
            </select>
          </label>
          <p role="status">{runtime.isLoading ? "Loading operations…" : selected?.summary}</p>
          {selected?.input_fields && (
            <p>
              {selected.input_fields.length
                ? `Input fields: ${selected.input_fields.join(", ")}`
                : "No input revisions required."}
            </p>
          )}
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
              {(inputs.length > 1 ||
                operation === "scroll plan" ||
                operation === "fetch-zarr" ||
                selected?.input_fields?.length === 0) && (
                <Button type="button" variant="subtle" onClick={() => setInputs(inputs.filter((_, i) => i !== index))}>
                  Remove
                </Button>
              )}
            </div>
          ))}
          <Button
            type="button"
            variant="subtle"
            disabled={selected?.input_fields?.length === 0}
            onClick={() => setInputs([...inputs, { name: "", id: "" }])}
          >
            Add input
          </Button>
          {selected?.requires_provider && (
            <p>
              {unavailable
                ? "This queue has no matching authorized provider and checkpoint."
                : `Bind a checkpoint and put the native recipe in config. ${capabilities.data?.engine?.inference_cuda_authorized ? "CPU and CUDA requests are authorized." : "CPU only."}`}
            </p>
          )}
          {operation === "fetch-zarr" && (
            <p>
              Put the pinned manifest in config. Bind a complete cache directory
              {capabilities.data?.engine?.online_fetch_authorized
                ? " or set online to true and remove the cache input."
                : ". Online fetch is disabled."}
            </p>
          )}
          <label className="block text-sm">
            Recipe JSON
            <textarea required className={style} rows={12} value={recipe} onChange={(e) => setRecipe(e.target.value)} />
          </label>
          <p className="break-words text-sm">
            The compact request can contain up to 1 MiB of UTF-8. To use a verified project JSON file up to 1 MiB for
            the recipe or source, enter <code>{'{"schema":"sprezzatura-revision-v1","revision_id":"…"}'}</code>.
          </p>
          {operation === "run" && (
            <Button type="button" variant="subtle" onClick={() => setRecipe(JSON.stringify(sample, null, 2))}>
              Load synthetic CT example
            </Button>
          )}
          {selected?.inline_options && (
            <details>
              <summary>Inline CT options</summary>
              <p>Use the input filenames above. The worker reads the grid shape from the CT.</p>
              <Button
                type="button"
                variant="subtle"
                onClick={() =>
                  setRecipe(
                    JSON.stringify(
                      {
                        schema: "sprezzatura-inline-v1",
                        source: inputs[0]?.name,
                        "voxel-um": 1,
                        "sheet-step": sample.sheet_step,
                        frame: sample.frame,
                        calibration: sample.calibration,
                        mode: "session",
                      },
                      null,
                      2,
                    ),
                  )
                }
              >
                Load inline CT example
              </Button>
              <dl className="grid grid-cols-2 text-sm">
                {Object.entries(selected.inline_options).map(([name, type]) => (
                  <div key={name}>
                    <dt className="font-mono">{name}</dt>
                    <dd>{type}</dd>
                  </div>
                ))}
              </dl>
            </details>
          )}
          {operation === "run" &&
            capabilities.data?.engine?.cuda_probe_matches &&
            capabilities.data.engine.worker_status === "ONLINE" && (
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
          {selected?.stages && stages}
          {selected?.budget && iterations}
          {retention}
          <Button type="submit" disabled={submit.isPending || !selected || unavailable}>
            Queue native run
          </Button>
        </form>
      )}
      {!runId && <EngineHistory key={project.id} project={project.id} />}
    </div>
  );
}
