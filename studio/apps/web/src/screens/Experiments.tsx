import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { Comparison, Experiment, ExperimentTrial, Recipe } from "../api/types";
import {
  Badge,
  Button,
  Disclosure,
  Empty,
  ErrorNotice,
  Field,
  InlineNotice,
  Input,
  KeyValue,
  Loading,
  PageHeader,
  Panel,
  Select,
  Stat,
  Textarea,
  formatDate,
  pretty,
  stateTone,
  useProject,
} from "../ui";
import { Link } from "../router";
import { FlaskConical, Play, RefreshCw, Snowflake } from "lucide-react";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "../components/ui/table";
import { experimentDetailRefetchInterval, experimentsRefetchInterval, parseObject } from "./screenHelpers";

export function ExperimentsScreen() {
  const { project, role } = useProject();
  const client = useQueryClient();
  const canOperate = role === "operator" || role === "admin";

  const [selected, setSelected] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [recipeId, setRecipeId] = useState("");
  const [baseParameters, setBaseParameters] = useState("{}");
  const [sweep, setSweep] = useState("{}");
  const [frozenInputs, setFrozenInputs] = useState("{}");
  const [evaluation, setEvaluation] = useState('{"metric": "unspecified"}');
  const [maxTrials, setMaxTrials] = useState(8);
  const [localError, setLocalError] = useState<string | null>(null);
  const [evalTrial, setEvalTrial] = useState<string | null>(null);
  const [evalMethod, setEvalMethod] = useState("");
  const [evalResult, setEvalResult] = useState("{}");

  const recipes = useQuery({
    queryKey: ["recipes"],
    queryFn: () => api<{ recipes: Recipe[] }>("recipes_v1_recipes_get"),
  });
  const experiments = useQuery({
    queryKey: ["experiments", project.id],
    queryFn: () =>
      api<{ experiments: Experiment[] }>("list_experiments_v1_projects__project_id__experiments_get", {
        path: { project_id: project.id },
      }),
    refetchInterval: (query) => experimentsRefetchInterval(query.state.data?.experiments),
  });
  const detail = useQuery({
    queryKey: ["experiment", project.id, selected],
    queryFn: () =>
      api<Experiment>("get_experiment_v1_projects__project_id__experiments__experiment_id__get", {
        path: { project_id: project.id, experiment_id: selected ?? "" },
      }),
    enabled: Boolean(selected),
    refetchInterval: (query) => experimentDetailRefetchInterval(query.state.data),
  });
  const comparison = useQuery({
    queryKey: ["comparison", project.id, selected],
    queryFn: () =>
      api<Comparison>("comparison_v1_projects__project_id__experiments__experiment_id__comparison_get", {
        path: { project_id: project.id, experiment_id: selected ?? "" },
      }),
    enabled: Boolean(selected),
  });

  const invalidate = () => {
    void client.invalidateQueries({ queryKey: ["experiments", project.id] });
    void client.invalidateQueries({ queryKey: ["experiment", project.id] });
    void client.invalidateQueries({ queryKey: ["comparison", project.id] });
  };

  const create = useMutation({
    mutationFn: async () => {
      if (!recipeId) throw new Error("choose a recipe");
      return api<Experiment>("create_experiment_v1_projects__project_id__experiments_post", {
        path: { project_id: project.id },
        body: {
          name: name.trim() || "experiment",
          recipe_id: recipeId,
          base_parameters: parseObject(baseParameters, "base parameters"),
          sweep: parseObject(sweep, "sweep") as Record<string, unknown[]>,
          frozen_inputs: parseObject(frozenInputs, "frozen inputs") as Record<string, string>,
          max_trials: maxTrials,
          evaluation: parseObject(evaluation, "evaluation protocol"),
        },
      });
    },
    onSuccess: (experiment) => {
      setLocalError(null);
      setSelected(experiment.id);
      setName("");
      invalidate();
    },
    onError: (error) => setLocalError(error instanceof Error ? error.message : String(error)),
  });

  const launch = useMutation({
    mutationFn: (experimentId: string) =>
      api<{ created: Array<{ trial: number; run_id: string }>; count: number }>(
        "launch_experiment_v1_projects__project_id__experiments__experiment_id__launch_post",
        { path: { project_id: project.id, experiment_id: experimentId } },
      ),
    onSuccess: invalidate,
  });

  const addEvaluation = useMutation({
    mutationFn: async (trialId: string) =>
      api("add_evaluation_v1_projects__project_id__experiments__experiment_id__trials__trial_id__evaluations_post", {
        path: { project_id: project.id, experiment_id: selected ?? "", trial_id: trialId },
        body: { method: evalMethod.trim(), result: parseObject(evalResult, "evaluation result") },
      }),
    onSuccess: () => {
      setEvalTrial(null);
      setEvalMethod("");
      setEvalResult("{}");
      invalidate();
    },
  });

  const rows = experiments.data?.experiments ?? [];
  const experiment = detail.data ?? rows.find((item) => item.id === selected) ?? null;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Experiments · frozen comparisons"
        title="Sweep with the denominator intact"
        description="Sweeps freeze inputs and base parameters at creation. Failed, blocked and empty trials stay in the comparison denominator; evaluation is a separate recorded fact."
        actions={
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              void experiments.refetch();
              if (selected) {
                void detail.refetch();
                void comparison.refetch();
              }
            }}
          >
            <RefreshCw aria-hidden="true" />
            Refresh
          </Button>
        }
      />

      <div className="grid gap-3 sm:grid-cols-3">
        <Stat label="Experiments" value={rows.length} detail="newest first" />
        <Stat
          label="Running"
          value={rows.filter((item) => item.state === "RUNNING").length}
          tone={rows.some((item) => item.state === "RUNNING") ? "warn" : undefined}
        />
        <Stat label="Trials planned" value={rows.reduce((sum, item) => sum + item.plan.trials, 0)} />
      </div>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <div className="min-w-0 space-y-6">
          <Panel
            title={
              <span className="flex items-center gap-2">
                <FlaskConical className="size-5 text-muted-foreground" aria-hidden="true" />
                New experiment
              </span>
            }
          >
            {canOperate ? (
              <form
                className="space-y-5"
                onSubmit={(event) => {
                  event.preventDefault();
                  create.mutate();
                }}
              >
                <Field label="Name">
                  <Input
                    value={name}
                    onChange={(event) => setName(event.target.value)}
                    placeholder="Flattening sweep"
                  />
                </Field>
                <Field label="Recipe">
                  <Select value={recipeId} onChange={(event) => setRecipeId(event.target.value)}>
                    <option value="">select a recipe…</option>
                    {(recipes.data?.recipes ?? []).map((recipe) => (
                      <option key={recipe.id} value={recipe.id}>
                        {recipe.id} · {recipe.title}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Base parameters" hint="JSON object">
                  <Textarea
                    monospace
                    rows={3}
                    value={baseParameters}
                    onChange={(event) => setBaseParameters(event.target.value)}
                  />
                </Field>
                <Field label="Sweep" hint='JSON object of arrays, e.g. {"level": [0, 1]}'>
                  <Textarea monospace rows={3} value={sweep} onChange={(event) => setSweep(event.target.value)} />
                </Field>
                <Field label="Frozen inputs" hint="JSON object of parameter → revision id">
                  <Textarea
                    monospace
                    rows={3}
                    value={frozenInputs}
                    onChange={(event) => setFrozenInputs(event.target.value)}
                  />
                </Field>
                <div className="grid gap-5 sm:grid-cols-2">
                  <Field label="Max trials">
                    <Input
                      type="number"
                      min={1}
                      max={64}
                      value={maxTrials}
                      onChange={(event) => setMaxTrials(Number(event.target.value))}
                    />
                  </Field>
                  <Field label="Evaluation protocol" hint="frozen at creation">
                    <Input
                      className="font-mono"
                      value={evaluation}
                      onChange={(event) => setEvaluation(event.target.value)}
                    />
                  </Field>
                </div>
                <Button type="submit" variant="primary" disabled={create.isPending || !recipeId}>
                  <Snowflake aria-hidden="true" />
                  {create.isPending ? "Freezing…" : "Freeze experiment"}
                </Button>
                {localError ? (
                  <InlineNotice as="p" tone="error" className="text-sm text-rose-300">
                    {localError}
                  </InlineNotice>
                ) : null}
                {create.error ? <ErrorNotice error={create.error} /> : null}
              </form>
            ) : (
              <Empty title="Read-only role">Only operators and admins can create experiments.</Empty>
            )}
          </Panel>

          <Panel title={`Experiments · ${rows.length}`}>
            {experiments.isPending ? <Loading /> : null}
            {experiments.error ? <ErrorNotice error={experiments.error} /> : null}
            {rows.length ? (
              <ul className="space-y-2">
                {rows.map((item) => (
                  <li key={item.id}>
                    <button
                      onClick={() => {
                        setSelected(item.id);
                        setEvalTrial(null);
                      }}
                      aria-pressed={selected === item.id}
                      className={`w-full rounded-lg border p-4 text-left transition-colors ${
                        selected === item.id ? "border-white bg-secondary" : "border-input hover:bg-secondary/50"
                      }`}
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-medium text-stone-100">{item.name}</span>
                        <Badge tone={stateTone(item.state)}>{item.state}</Badge>
                        <span className="ml-auto text-sm text-muted-foreground">{item.plan.trials} trials</span>
                      </div>
                      <p className="mt-2 break-words text-sm leading-6 text-muted-foreground">
                        <span className="font-mono">{item.plan.recipe_id}</span> · {item.coverage.queued} queued ·{" "}
                        {item.coverage.blocked} blocked
                      </p>
                    </button>
                  </li>
                ))}
              </ul>
            ) : !experiments.isPending ? (
              <Empty title="No experiments yet" />
            ) : null}
          </Panel>
        </div>

        <div className="min-w-0 space-y-6">
          <Panel
            title={experiment ? experiment.name : "Experiment detail"}
            actions={
              experiment ? (
                <>
                  <Badge tone={stateTone(experiment.state)}>{experiment.state}</Badge>
                  {canOperate && experiment.state === "FROZEN" ? (
                    <Button
                      size="sm"
                      variant="primary"
                      disabled={launch.isPending}
                      onClick={() => launch.mutate(experiment.id)}
                    >
                      <Play aria-hidden="true" />
                      {launch.isPending ? "Launching…" : "Launch trials"}
                    </Button>
                  ) : null}
                </>
              ) : null
            }
          >
            {!selected ? (
              <Empty title="Select an experiment">Frozen inputs and the evaluation protocol are shown here.</Empty>
            ) : null}
            {detail.isPending && selected ? <Loading /> : null}
            {detail.error ? <ErrorNotice error={detail.error} /> : null}
            {launch.error ? <ErrorNotice error={launch.error} /> : null}
            {experiment ? (
              <div className="space-y-4">
                <KeyValue
                  rows={[
                    ["Experiment", <span className="font-mono text-xs">{experiment.id}</span>],
                    ["Recipe", experiment.plan.recipe_id],
                    ["Created", `${formatDate(experiment.created_at)} · ${experiment.created_by}`],
                    ["Sweep", <span className="font-mono text-sm">{JSON.stringify(experiment.plan.sweep)}</span>],
                    [
                      "Frozen inputs",
                      <span className="font-mono text-sm">
                        {JSON.stringify(experiment.frozen_inputs.input_revisions)}
                      </span>,
                    ],
                    ["Evaluation", <span className="font-mono text-sm">{JSON.stringify(experiment.evaluation)}</span>],
                    [
                      "Coverage",
                      `${experiment.coverage.queued} queued · ${experiment.coverage.blocked} blocked of ${experiment.coverage.planned}`,
                    ],
                  ]}
                />

                {comparison.data ? (
                  <div className="rounded-lg border border-border bg-background/40 p-4">
                    <p className="mb-3 text-sm font-medium text-stone-200">Denominators</p>
                    <div className="flex flex-wrap gap-2">
                      {Object.entries(comparison.data.denominators).map(([key, value]) => (
                        <Badge key={key} tone="neutral">
                          {key} {value}
                        </Badge>
                      ))}
                    </div>
                    {comparison.data.notice ? (
                      <p className="mt-3 text-sm leading-6 text-muted-foreground">{comparison.data.notice}</p>
                    ) : null}
                  </div>
                ) : null}

                <div className="overflow-x-auto">
                  <Table aria-label="Experiment trials">
                    <TableHeader>
                      <TableRow>
                        <TableHead>#</TableHead>
                        <TableHead>State</TableHead>
                        <TableHead>Parameters</TableHead>
                        <TableHead>Run</TableHead>
                        <TableHead>Numerical</TableHead>
                        <TableHead>Evaluations</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {experiment.trials.map((trial) => (
                        <TrialRow
                          key={trial.id}
                          trial={trial}
                          canOperate={canOperate}
                          onEvaluate={() => {
                            setEvalTrial(trial.id);
                            setEvalMethod("");
                            setEvalResult("{}");
                          }}
                        />
                      ))}
                    </TableBody>
                  </Table>
                </div>

                {evalTrial ? (
                  <form
                    className="space-y-4 rounded-lg border border-border bg-background/40 p-4"
                    onSubmit={(event) => {
                      event.preventDefault();
                      addEvaluation.mutate(evalTrial);
                    }}
                  >
                    <div className="grid gap-3 sm:grid-cols-2">
                      <Field label="Evaluation method">
                        <Input
                          value={evalMethod}
                          onChange={(event) => setEvalMethod(event.target.value)}
                          placeholder="surface-distance"
                          required
                        />
                      </Field>
                      <Field label="Result" hint="JSON object">
                        <Input value={evalResult} onChange={(event) => setEvalResult(event.target.value)} />
                      </Field>
                    </div>
                    <div className="flex gap-2">
                      <Button
                        type="submit"
                        size="sm"
                        variant="primary"
                        disabled={!evalMethod.trim() || addEvaluation.isPending}
                      >
                        Record evaluation
                      </Button>
                      <Button type="button" size="sm" variant="ghost" onClick={() => setEvalTrial(null)}>
                        Cancel
                      </Button>
                    </div>
                    {addEvaluation.error ? <ErrorNotice error={addEvaluation.error} /> : null}
                  </form>
                ) : null}

                <Disclosure summary="Base parameters and evaluation protocol (raw)" variant="bordered">
                  <pre className="max-h-64 overflow-auto rounded-lg border border-border bg-background p-4 font-mono text-sm text-muted-foreground">
                    {pretty({
                      base_parameters: experiment.frozen_inputs.base_parameters,
                      evaluation: experiment.evaluation,
                    })}
                  </pre>
                </Disclosure>
              </div>
            ) : null}
          </Panel>
        </div>
      </div>
    </div>
  );
}

function TrialRow({
  trial,
  canOperate,
  onEvaluate,
}: {
  trial: ExperimentTrial;
  canOperate: boolean;
  onEvaluate: () => void;
}) {
  return (
    <TableRow className="align-top">
      <TableCell className="text-muted-foreground">{trial.index}</TableCell>
      <TableCell>
        <Badge tone={stateTone(trial.state)}>{trial.state}</Badge>
        {trial.run_state && trial.run_state !== trial.state ? (
          <div className="mt-1">
            <Badge tone={stateTone(trial.run_state)}>{trial.run_state}</Badge>
          </div>
        ) : null}
      </TableCell>
      <TableCell className="min-w-40 max-w-64 whitespace-normal font-mono text-sm text-muted-foreground">
        <span className="line-clamp-3 break-all">{JSON.stringify(trial.parameters)}</span>
      </TableCell>
      <TableCell>
        {trial.run_id ? (
          <Link to={`/runs/${trial.run_id}`} className="text-stone-100 hover:underline">
            open run
          </Link>
        ) : (
          "—"
        )}
      </TableCell>
      <TableCell>
        <Badge tone={trial.numerical_state === "MEASURED" ? "good" : "warn"}>
          {trial.numerical_state ?? "UNMEASURED"}
        </Badge>
      </TableCell>
      <TableCell>
        <div className="flex flex-wrap items-center gap-1">
          {trial.evaluations.map((evaluation) => (
            <Badge key={evaluation.id} tone="info" title={JSON.stringify(evaluation.result)}>
              {evaluation.method}
            </Badge>
          ))}
          {canOperate ? (
            <Button size="sm" variant="ghost" onClick={onEvaluate}>
              + evaluate
            </Button>
          ) : null}
        </div>
      </TableCell>
    </TableRow>
  );
}
