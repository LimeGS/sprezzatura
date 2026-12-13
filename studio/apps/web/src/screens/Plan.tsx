import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { listResources } from "../api/resources";
import { newIdempotencyKey } from "../api/idempotency";
import type { JsonSchema, Operation, Plan, Recipe, Run } from "../api/types";
import {
  Badge,
  Button,
  Empty,
  ErrorNotice,
  Field,
  Input,
  KeyValue,
  Loading,
  PageHeader,
  Panel,
  Select,
  Textarea,
  formatBytes,
  formatDate,
  pretty,
  stateTone,
  useProject,
} from "../ui";
import { Link, navigate, useSearchParam } from "../router";
import { ArrowLeft, FileCheck2, Play, SlidersHorizontal } from "lucide-react";

const PREPARED_ARRAYS = ["target", "weights", "observed"];
const SERVER_OWNED = new Set(["output", "run", "field_run"]);
// Refused by the API: they name files or programs the CLI would load.
const FORBIDDEN = new Set(["_cli_config", "executable"]);
// Inputs that take an uploaded resource or a file inside a completed run's output.
const RESOURCE_OR_RUN = new Set(["lasagna_input"]);
// String flags that name a file the CLI loads: only an uploaded resource, never a typed path.
const RESOURCE_ONLY = new Set(["flatten_cli_config"]);
// Default file inside the producer's output, per producer operation.
const REFERENCE_FILES: Record<string, string> = { "wf.scroll_counted_density": "counted.lasagna.json" };
export type FormValue = string | boolean;

/** Form values -> typed CLI parameters for the given schema entries; empty fields are left unset. */
export function coerceParameters(
  entries: Array<[string, JsonSchema]>,
  values: Record<string, FormValue | undefined>,
): Record<string, unknown> {
  const parameters: Record<string, unknown> = {};
  for (const [name, schema] of entries) {
    const raw = values[name];
    if (raw === undefined || raw === "") continue;
    if (schema.type === "boolean") parameters[name] = Boolean(raw);
    else if (schema.enum) {
      parameters[name] = schema.enum.find((item) => String(item) === String(raw)) ?? String(raw);
    } else if (schema.type === "integer") {
      const parsed = Number.parseInt(String(raw), 10);
      if (Number.isNaN(parsed)) throw new Error(`${name} must be an integer`);
      parameters[name] = parsed;
    } else if (schema.type === "number") {
      const parsed = Number(String(raw));
      if (Number.isNaN(parsed)) throw new Error(`${name} must be a number`);
      parameters[name] = parsed;
    } else if (schema.type === "object" || schema.type === "array") {
      try {
        parameters[name] = JSON.parse(String(raw));
      } catch {
        throw new Error(`${name} is not valid JSON`);
      }
    } else {
      parameters[name] = String(raw);
    }
  }
  return parameters;
}

function initialValues(recipe: Recipe): Record<string, FormValue> {
  const values: Record<string, FormValue> = {};
  for (const [name, schema] of Object.entries(recipe.parameters.properties ?? {})) {
    if (SERVER_OWNED.has(name) || schema.readOnly) continue;
    const value = name in recipe.defaults ? recipe.defaults[name] : schema.default;
    if (value === undefined || value === null) continue;
    values[name] =
      typeof value === "boolean" ? value : typeof value === "object" ? JSON.stringify(value) : String(value);
  }
  return values;
}

export function PlanScreen() {
  const { project, role } = useProject();
  const requested = useSearchParam("recipe");
  const recipes = useQuery({
    queryKey: ["recipes"],
    queryFn: () => api<{ recipes: Recipe[] }>("recipes_v1_recipes_get"),
  });
  const operations = useQuery({
    queryKey: ["operations"],
    queryFn: () => api<{ operations: Operation[] }>("operations_v1_operations_get"),
  });
  const resources = useQuery({
    queryKey: ["resources", project.id],
    queryFn: () => listResources(project.id),
  });

  const [recipeId, setRecipeId] = useState<string>(requested ?? "");
  const [values, setValues] = useState<Record<string, FormValue>>({});
  const [revisions, setRevisions] = useState<Record<string, string>>({});
  const [plan, setPlan] = useState<Plan | null>(null);
  const [runName, setRunName] = useState("");
  const [idempotencyKey, setIdempotencyKey] = useState(newIdempotencyKey);
  const [localError, setLocalError] = useState<string | null>(null);

  const recipe = recipes.data?.recipes.find((item) => item.id === recipeId) ?? recipes.data?.recipes[0] ?? null;
  const operation = operations.data?.operations.find((item) => item.operation_id === recipe?.operation_id) ?? null;

  useEffect(() => {
    if (recipeId || !recipes.data?.recipes.length) return;
    setRecipeId(
      requested && recipes.data.recipes.some((item) => item.id === requested) ? requested : recipes.data.recipes[0].id,
    );
  }, [recipes.data, recipeId, requested]);

  useEffect(() => {
    if (!recipe) return;
    setValues(initialValues(recipe));
    setRevisions({});
    setPlan(null);
    setLocalError(null);
    setRunName(recipe.title);
    setIdempotencyKey(newIdempotencyKey());
  }, [recipe?.id]);

  const preparedNpy = recipe?.id === "prepared.build.npy";
  const nativeNpy = preparedNpy && values.engine === "native";
  const pathParameters = useMemo(() => {
    if (nativeNpy) {
      return [
        ...["config", ...PREPARED_ARRAYS].map((name) => ({ name, required: true })),
        ...["fixed", "constraints"].map((name) => ({ name, required: false })),
      ];
    }
    const result = new Set<string>();
    if (operation) {
      for (const [name, spec] of Object.entries(operation.parameters)) {
        if (recipe?.parameters.properties?.[name]?.readOnly) continue;
        // The historical CLI classified the input checksum as a file path.
        if (operation.operation_id === "wf.patch_continue" && name === "source_identity_sha256") continue;
        if (spec.value_kind === "path" || RESOURCE_ONLY.has(name)) result.add(name);
      }
    }
    const required = new Set(recipe?.parameters.required ?? []);
    return [...result]
      .filter(
        (name) => !SERVER_OWNED.has(name) && (RESOURCE_OR_RUN.has(name) || !(name in (recipe?.run_references ?? {}))),
      )
      .map((name) => ({ name, required: required.has(name) }));
  }, [operation, recipe, nativeNpy]);
  const runReferences = Object.entries(recipe?.run_references ?? {}).map(([name, producers]) => ({
    name,
    producers,
    required: (recipe?.parameters.required ?? []).includes(name),
  }));
  const producerRuns = useQuery({
    queryKey: ["runs", project.id, "references"],
    enabled: runReferences.length > 0,
    queryFn: () =>
      api<{ runs: Run[] }>("list_runs_v1_projects__project_id__runs_get", {
        path: { project_id: project.id },
        query: { limit: 100 },
      }),
  });
  const setReference = (name: string, runId: string, sub: string) => {
    setRevisions((current) => {
      const next = { ...current };
      if (runId) next[name] = `run:${runId}${sub.trim() ? "/" + sub.trim().replace(/^\/+/, "") : ""}`;
      else delete next[name];
      return next;
    });
    setPlan(null);
  };

  const selectableRevisions = (resources.data?.resources ?? [])
    .filter((resource) => resource.status === "AVAILABLE" && resource.latest_revision_id)
    .map((resource) => ({
      id: resource.latest_revision_id!,
      label: `${resource.name} · ${resource.kind} · rev ${resource.latest_revision_no}`,
    }));

  const requiredInputs = pathParameters.filter((item) => item.required);
  const missingInputs = [
    ...new Set([...requiredInputs, ...runReferences.filter((item) => item.required)].map((item) => item.name)),
  ].filter((name) => !revisions[name]);

  const canOperate = role === "operator" || role === "admin";
  const schemaProperties = Object.entries(recipe?.parameters.properties ?? {}).filter(
    ([name, schema]) =>
      !schema.readOnly &&
      // The native JSON recipe owns device, precision and all scientific controls.
      (!preparedNpy || name === "engine" || name.startsWith("native_") === nativeNpy) &&
      !SERVER_OWNED.has(name) &&
      !FORBIDDEN.has(name) &&
      !(name in (recipe?.run_references ?? {})) &&
      !pathParameters.some((item) => item.name === name),
  );

  const buildParameters = (): Record<string, unknown> => coerceParameters(schemaProperties, values);

  const createPlan = useMutation({
    mutationFn: () => {
      if (!recipe) throw new Error("no recipe selected");
      return api<Plan>("create_plan_v1_projects__project_id__plans_post", {
        path: { project_id: project.id },
        body: { recipe_id: recipe.id, parameters: buildParameters(), input_revisions: revisions },
      });
    },
    onSuccess: (result) => {
      setPlan(result);
      setLocalError(null);
      setIdempotencyKey(newIdempotencyKey());
    },
  });

  const createRun = useMutation({
    mutationFn: () => {
      const selected = recipe;
      if (!selected) throw new Error("no recipe selected");
      return api<Run>("create_run_v1_projects__project_id__runs_post", {
        path: { project_id: project.id },
        headers: { "Idempotency-Key": idempotencyKey },
        body: {
          name: runName.trim() || selected.title,
          recipe_id: selected.id,
          parameters: buildParameters(),
          input_revisions: revisions,
          plan_id: plan?.id,
        },
      });
    },
    onSuccess: (run) => navigate(`/runs/${run.id}`),
  });

  if (recipes.isPending || operations.isPending) return <Loading label="Loading recipes" />;
  if (recipes.error) return <ErrorNotice error={recipes.error} onRetry={() => void recipes.refetch()} />;
  if (operations.error) return <ErrorNotice error={operations.error} onRetry={() => void operations.refetch()} />;
  if (!recipe) return <Empty title="No recipes are registered" />;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Plan · preflight"
        title="Build a durable execution plan"
        description="Studio owns the workspace and output path. Inputs are immutable revisions; choice parameters come from the frozen parser, not free-form flags."
        actions={
          <Button variant="ghost" asChild>
            <Link to="/runs">
              <ArrowLeft aria-hidden="true" />
              All runs
            </Link>
          </Button>
        }
      />

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1.05fr)_minmax(0,0.95fr)]">
        <div className="min-w-0 space-y-6">
          <Panel title="Recipe">
            <Field label="Recipe" hint={`${recipes.data?.recipes.length ?? 0} curated recipes`}>
              <Select
                value={recipe.id}
                onChange={(event) => {
                  setRecipeId(event.target.value);
                  const next = new URLSearchParams(window.location.search);
                  next.set("recipe", event.target.value);
                  window.history.replaceState(null, "", `/plan?${next.toString()}`);
                }}
              >
                {Object.entries(
                  (recipes.data?.recipes ?? []).reduce<Record<string, Recipe[]>>((groups, item) => {
                    (groups[item.category] ??= []).push(item);
                    return groups;
                  }, {}),
                )
                  .sort(([a], [b]) => a.localeCompare(b))
                  .map(([category, items]) => (
                    <optgroup key={category} label={category}>
                      {items.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.title}
                        </option>
                      ))}
                    </optgroup>
                  ))}
              </Select>
            </Field>
            <div className="mt-3 flex flex-wrap items-center gap-1.5">
              <Badge tone="info">{recipe.operation_id}</Badge>
              <Badge tone="neutral">{recipe.category}</Badge>
              <Badge tone="neutral">{recipe.terminal}</Badge>
              <Badge tone={stateTone(recipe.runtime_requirements.runtime_profile?.toUpperCase())}>
                {recipe.runtime_requirements.runtime_profile ?? "runtime n/a"}
              </Badge>
            </div>
            <p className="mt-3 text-sm text-stone-400">{recipe.description}</p>
            {recipe.notes.length ? (
              <ul className="mt-4 list-disc space-y-2 pl-5 text-sm leading-6 text-muted-foreground">
                {recipe.notes.map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            ) : null}
          </Panel>

          <Panel
            title="Inputs"
            actions={
              <Badge tone={missingInputs.length ? "warn" : "good"}>
                {missingInputs.length ? `${missingInputs.length} missing` : "ready"}
              </Badge>
            }
          >
            {runReferences.length ? (
              <div className="mb-5 space-y-5">
                {runReferences.map((reference) => {
                  const current = revisions[reference.name] ?? "";
                  const [selected, ...rest] = current.startsWith("run:") ? current.slice(4).split("/") : [""];
                  const sub = rest.join("/");
                  const candidates = (producerRuns.data?.runs ?? []).filter(
                    (item) =>
                      reference.producers.includes(item.operation_id) && ["COMPLETED", "PARTIAL"].includes(item.state),
                  );
                  return (
                    <Field
                      key={reference.name}
                      label={`${reference.name}${reference.required ? " *" : ""}`}
                      hint={`output of a completed ${reference.producers.join(" or ")} run`}
                    >
                      <Select
                        value={selected ?? ""}
                        onChange={(event) =>
                          setReference(
                            reference.name,
                            event.target.value,
                            sub || reference.producers.map((producer) => REFERENCE_FILES[producer]).find(Boolean) || "",
                          )
                        }
                      >
                        <option value="">{reference.required ? "select a run…" : "not supplied"}</option>
                        {candidates.map((item) => (
                          <option key={item.id} value={item.id}>
                            {item.name} · {item.state}
                          </option>
                        ))}
                      </Select>
                      {reference.producers.some(
                        (producer) => producer === "wf.prepared_mesh" || producer in REFERENCE_FILES,
                      ) ? (
                        <Input
                          className="mt-2"
                          placeholder={
                            reference.producers.includes("wf.prepared_mesh")
                              ? "level folder, e.g. level-0000"
                              : "file in the run output, e.g. counted.lasagna.json"
                          }
                          value={sub}
                          onChange={(event) => setReference(reference.name, selected ?? "", event.target.value)}
                          disabled={!selected}
                        />
                      ) : null}
                      {producerRuns.isSuccess && !candidates.length ? (
                        <p className="mt-2 text-sm text-amber-200">
                          No completed {reference.producers.join(" or ")} run in this project yet.
                        </p>
                      ) : null}
                    </Field>
                  );
                })}
              </div>
            ) : null}
            {pathParameters.length ? (
              <div className="space-y-5">
                {pathParameters.map((parameter) => (
                  <Field
                    key={parameter.name}
                    label={`${parameter.name}${parameter.required ? " *" : ""}`}
                    hint="resource revision"
                  >
                    <Select
                      value={revisions[parameter.name] ?? ""}
                      onChange={(event) => {
                        const value = event.target.value;
                        setRevisions((current) => {
                          const next = { ...current };
                          if (value) next[parameter.name] = value;
                          else delete next[parameter.name];
                          return next;
                        });
                        setPlan(null);
                      }}
                    >
                      <option value="">{parameter.required ? "select a revision…" : "not supplied"}</option>
                      {selectableRevisions.map((revision) => (
                        <option key={revision.id} value={revision.id}>
                          {revision.label}
                        </option>
                      ))}
                    </Select>
                  </Field>
                ))}
                {!selectableRevisions.length ? (
                  <p className="text-sm leading-6 text-amber-200">
                    No available revisions.{" "}
                    <Link to="/resources" className="underline">
                      Ingest a resource
                    </Link>{" "}
                    first.
                  </p>
                ) : null}
              </div>
            ) : (
              <p className="text-sm leading-6 text-muted-foreground">
                This recipe takes no path inputs; the server owns its output directory.
              </p>
            )}
          </Panel>

          <Panel
            title={
              <span className="flex items-center gap-2">
                <SlidersHorizontal className="size-5 text-muted-foreground" aria-hidden="true" />
                Parameters
              </span>
            }
          >
            {schemaProperties.length ? (
              <div className="grid gap-5 sm:grid-cols-2">
                {schemaProperties.map(([name, schema]) => (
                  <ParameterField
                    key={name}
                    name={name}
                    schema={schema}
                    required={
                      (nativeNpy && name === "native_iterations") || (recipe.parameters.required ?? []).includes(name)
                    }
                    value={values[name]}
                    onChange={(value) => {
                      if (preparedNpy && name === "engine") {
                        setRevisions((current) =>
                          current.config ? { config: current.config } : ({} as Record<string, string>),
                        );
                      }
                      setValues((current) => ({ ...current, [name]: value }));
                      setPlan(null);
                    }}
                  />
                ))}
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">No options for the selected recipe.</p>
            )}
            {localError ? <p className="mt-3 text-sm text-rose-300">{localError}</p> : null}
            <div className="mt-6 flex flex-wrap items-center gap-3 border-t border-border pt-5">
              <Button
                variant="primary"
                disabled={!canOperate || missingInputs.length > 0 || createPlan.isPending}
                onClick={() => {
                  try {
                    setLocalError(null);
                    createPlan.mutate();
                  } catch (error) {
                    setLocalError(error instanceof Error ? error.message : String(error));
                  }
                }}
              >
                <FileCheck2 aria-hidden="true" />
                {createPlan.isPending ? "Preflighting…" : "Preflight plan"}
              </Button>
              {!canOperate ? <span className="text-sm text-muted-foreground">Requires operator role.</span> : null}
            </div>
            {createPlan.error ? (
              <div className="mt-3">
                <ErrorNotice error={createPlan.error} />
              </div>
            ) : null}
          </Panel>
        </div>

        <div className="min-w-0 space-y-6">
          <Panel title="Plan result" actions={plan ? <Badge tone={stateTone(plan.state)}>{plan.state}</Badge> : null}>
            {!plan ? (
              <Empty title="No plan yet">Preflight freezes the recipe, contract digest and resolved inputs.</Empty>
            ) : (
              <div className="space-y-4">
                <KeyValue
                  rows={[
                    ["Plan", <span className="font-mono text-xs">{plan.id}</span>],
                    ["Operation", plan.operation_id],
                    ["Recipe revision", plan.recipe_revision ?? "—"],
                    [
                      "Contract digest",
                      <span className="font-mono text-xs">{plan.contract_digest.slice(0, 16)}…</span>,
                    ],
                    ["Expires", formatDate(plan.expires_at)],
                    ["Request digest", <span className="font-mono text-xs">{plan.request_digest.slice(0, 16)}…</span>],
                    ["Workspace policy", plan.workspace_policy],
                    [
                      "Reservation",
                      plan.reservation_estimate_bytes ? formatBytes(plan.reservation_estimate_bytes) : "none",
                    ],
                  ]}
                />

                {plan.preflight.errors.length ? (
                  <div>
                    <p className="mb-3 text-sm font-medium text-rose-300">Blocking errors</p>
                    <ul className="space-y-1">
                      {plan.preflight.errors.map((issue, index) => (
                        <li
                          key={`${issue.code}-${index}`}
                          className="rounded-lg border border-rose-400/20 bg-rose-400/5 p-3 text-sm leading-6"
                        >
                          <span className="font-mono text-xs text-rose-300">{issue.code}</span>{" "}
                          <span className="text-rose-100/80">{issue.message}</span>
                          {issue.field_path ? <span className="text-rose-300/60"> · {issue.field_path}</span> : null}
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : null}
                {plan.preflight.warnings.length ? (
                  <div>
                    <p className="mb-3 text-sm font-medium text-amber-300">Warnings</p>
                    <ul className="space-y-1">
                      {plan.preflight.warnings.map((issue, index) => (
                        <li
                          key={`${issue.code}-${index}`}
                          className="rounded-lg border border-amber-400/20 bg-amber-400/5 p-3 text-sm leading-6 text-amber-100/80"
                        >
                          <span className="font-mono text-xs text-amber-300">{issue.code}</span> {issue.message}
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : null}

                {plan.preview ? (
                  <div>
                    <p className="mb-3 text-sm font-medium text-stone-200">Compiled argv</p>
                    <pre className="max-h-52 overflow-auto rounded-lg border border-border bg-background p-4 font-mono text-sm text-stone-300">
                      {plan.preview.argv.map((item) => JSON.stringify(item)).join(" ")}
                    </pre>
                  </div>
                ) : null}

                {plan.state === "READY" ? (
                  <form
                    className="space-y-4 rounded-lg border border-border bg-background/40 p-4"
                    onSubmit={(event) => {
                      event.preventDefault();
                      createRun.mutate();
                    }}
                  >
                    <Field label="Run name">
                      <Input value={runName} maxLength={200} onChange={(event) => setRunName(event.target.value)} />
                    </Field>
                    <Button type="submit" variant="primary" disabled={createRun.isPending || !runName.trim()}>
                      <Play aria-hidden="true" />
                      {createRun.isPending ? "Queuing…" : "Start run"}
                    </Button>
                    {createRun.error ? <ErrorNotice error={createRun.error} /> : null}
                  </form>
                ) : (
                  <p className="text-sm leading-6 text-muted-foreground">
                    Fix the blocking errors and preflight again to start a run.
                  </p>
                )}
              </div>
            )}
          </Panel>

          {plan?.preview ? (
            <details className="panel p-5">
              <summary className="cursor-pointer text-sm font-medium text-stone-200">
                Effective parameters and environment
              </summary>
              <pre className="mt-4 max-h-72 overflow-auto font-mono text-sm text-muted-foreground">
                {pretty({ parameters: plan.preview.effective_parameters, notes: plan.preview.notes })}
              </pre>
            </details>
          ) : null}
        </div>
      </div>
    </div>
  );
}

export function ParameterField({
  name,
  schema,
  required,
  value,
  onChange,
}: {
  name: string;
  schema: JsonSchema;
  required: boolean;
  value: FormValue | undefined;
  onChange: (value: FormValue) => void;
}) {
  const label = `${name}${required ? " *" : ""}`;
  const hint = schema.description;
  if (schema.type === "boolean") {
    return (
      <label className="flex items-start gap-3 rounded-lg border border-border bg-background/40 p-4">
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(event) => onChange(event.target.checked)}
          className="mt-1 size-4 shrink-0 accent-stone-100"
        />
        <span className="min-w-0">
          <span className="block text-sm font-medium text-stone-200">{label}</span>
          {hint ? <span className="mt-1 block text-sm leading-6 text-muted-foreground">{hint}</span> : null}
        </span>
      </label>
    );
  }
  if (schema.enum) {
    return (
      <Field label={label} hint={hint}>
        <Select value={String(value ?? "")} onChange={(event) => onChange(event.target.value)}>
          {!required ? <option value="">default</option> : null}
          {schema.enum.map((item) => (
            <option key={String(item)} value={String(item)}>
              {String(item)}
            </option>
          ))}
        </Select>
      </Field>
    );
  }
  if (schema.type === "object" || schema.type === "array") {
    return (
      <Field label={label} hint={hint}>
        <Textarea
          rows={4}
          value={String(value ?? "")}
          onChange={(event) => onChange(event.target.value)}
          placeholder={schema.type === "array" ? "[]" : "{}"}
        />
      </Field>
    );
  }
  const numeric = schema.type === "integer" || schema.type === "number";
  return (
    <Field label={label} hint={hint}>
      <Input
        type={numeric ? "number" : "text"}
        pattern={schema.pattern}
        step={schema.type === "integer" ? 1 : numeric ? "any" : undefined}
        min={schema.minimum}
        max={schema.maximum}
        required={required && schema.default === undefined}
        value={String(value ?? "")}
        onChange={(event) => onChange(event.target.value)}
      />
    </Field>
  );
}
