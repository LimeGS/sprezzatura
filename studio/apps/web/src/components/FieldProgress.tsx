import { useEffect, useState } from "react";
import { Check, Layers3 } from "lucide-react";
import type { FieldMonitor } from "../api/types";
import { formatBytes } from "../ui";

const number = (value: number) => value.toLocaleString("en-US", { maximumSignificantDigits: 7 });
const convergence = (value: boolean | null) =>
  value === true ? "Reached (reported)" : value === false ? "Not reached" : "Not reported";
const phaseLabels: Record<string, string> = {
  catalog: "Build fibre constraints",
  initialization: "Prepare field blocks",
  solve: "Solve field",
  verification: "Check global convergence",
};
const etaTime = (seconds: number) => {
  const minutes = Math.ceil(seconds / 60);
  return minutes < 1 ? "< 1 min" : minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)}h ${minutes % 60}m`;
};

const primarySpecifications = new Set([
  "Execution",
  "Global convergence",
  "Field readiness",
  "Relative residual",
  "Relative target (rtol)",
  "Completed / target sweeps",
  "Grid shape (ZYX)",
  "Stored field payload (bytes)",
  "Solver elapsed (s)",
  "Attempt duration (s)",
  "Total elapsed including pauses (s)",
]);

function FieldSpecificationTable({
  rows,
  secondary = false,
}: {
  rows: NonNullable<FieldMonitor["result"]>["specs"];
  secondary?: boolean;
}) {
  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table
        aria-label={secondary ? "Additional field specifications" : "Field results and specifications"}
        className="w-full text-left text-sm"
      >
        <caption className="border-b border-border p-3 text-left font-semibold">
          {secondary ? "Technical specifications" : "Field results & specifications"}
        </caption>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label} className="border-b border-border last:border-0">
              <th scope="row" className="w-1/2 px-3 py-2 align-top font-medium text-muted-foreground">
                {row.label}
              </th>
              <td className="break-all px-3 py-2 tabular-nums">
                {row.value === null
                  ? "Not recorded"
                  : Array.isArray(row.value)
                    ? row.value.join(" × ")
                    : row.label === "Stored field payload (bytes)" && typeof row.value === "number"
                      ? `${formatBytes(row.value)} · ${row.value.toLocaleString("en-US")} bytes`
                      : String(row.value)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const coarseSteps: Record<string, string> = {
  "coarse-residual": "Coarse residual",
  "coarse-solve": "Coarse solve",
  tiles: "Tiles + coarse correction",
};
const tierLabels: Record<string, string> = {
  all: "Field and observations in RAM",
  field: "Field in RAM · observations from disk",
  disk: "Field streamed from disk",
};

export function FieldResources({ field }: { field: FieldMonitor }) {
  const memory = field.memory,
    checkpoint = field.checkpoint_policy;
  if (!memory && !checkpoint) return null;
  const bytes = (value: number | null | undefined) => (value == null ? "—" : formatBytes(value));
  return (
    <section aria-label="Field memory and checkpoints" className="space-y-3 rounded-lg border border-border p-4">
      {memory?.tier === "disk" && memory.warning ? (
        <p
          role="alert"
          className="rounded-md border border-amber-400/40 bg-amber-400/10 px-3 py-2 text-sm text-amber-100"
        >
          Warning · {memory.warning}
        </p>
      ) : null}
      {memory ? (
        <div className="space-y-2">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h4 className="text-sm font-semibold">Memory · {tierLabels[memory.tier]}</h4>
            <p className="text-xs text-muted-foreground">
              Requested {memory.requested ?? "—"} · RAM from {memory.source ?? "—"}
            </p>
          </div>
          <dl className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
            <div>
              <dt className="text-muted-foreground">Available RAM</dt>
              <dd className="mt-1 tabular-nums">{bytes(memory.available_bytes)}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Usable after reserve</dt>
              <dd className="mt-1 tabular-nums">{bytes(memory.usable_bytes)}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Field size</dt>
              <dd className="mt-1 tabular-nums">{bytes(memory.field_bytes)}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Observations cached</dt>
              <dd className="mt-1 tabular-nums">
                {memory.observations_cached_fraction != null
                  ? `${(100 * memory.observations_cached_fraction).toFixed(0)}%`
                  : "—"}
              </dd>
            </div>
          </dl>
          {memory.warning && memory.tier !== "disk" ? <p className="text-xs text-amber-200">{memory.warning}</p> : null}
          {memory.note ? <p className="text-xs text-muted-foreground">{memory.note}</p> : null}
        </div>
      ) : null}
      {checkpoint ? (
        <p className="text-xs text-muted-foreground">
          Checkpoint every {checkpoint.policy === "sweep" ? "sweep" : "tile"}
          {checkpoint.pending_chunks != null
            ? ` · ${number(checkpoint.pending_chunks)} tiles not yet on disk${checkpoint.policy === "sweep" && checkpoint.pending_chunks > 0 ? " (lost on a crash, redone on resume)" : ""}`
            : ""}
          {checkpoint.flushes != null ? ` · ${number(checkpoint.flushes)} flushes` : ""}
          {checkpoint.last_s != null ? ` · last ${checkpoint.last_s.toFixed(1)} s` : ""}
          {checkpoint.running ? " · writing now" : ""}
        </p>
      ) : null}
    </section>
  );
}
const scientific = (value: number | null | undefined) => (value == null ? "Not reported" : value.toExponential(3));

export function SchwarzProgress({ field }: { field: FieldMonitor }) {
  const schwarz = field.schwarz;
  if (!schwarz) return null;
  const steps = ["coarse-residual", "coarse-solve", "tiles"];
  // The coarse correction is applied while the tiles are read, so a 'coarse-apply' step shows as 'tiles'.
  const current = schwarz.step ? steps.indexOf(schwarz.step === "coarse-apply" ? "tiles" : schwarz.step) : -1;
  const history = schwarz.residual_history.filter((row) => row.relative_residual !== null);
  const latest = history.at(-1)?.relative_residual ?? null;
  const max = Math.max(...history.map((row) => Math.log10(row.relative_residual!)), 0),
    min = Math.min(...history.map((row) => Math.log10(row.relative_residual!)), -1);
  return (
    <section aria-label="Two-level Schwarz" className="space-y-3 rounded-lg border border-border p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h4 className="text-sm font-semibold">Two-level Schwarz · coarse factor {schwarz.coarse_factor}</h4>
        <p className="text-sm tabular-nums">
          Global residual at sweep start: <span className="font-semibold">{scientific(latest)}</span>
        </p>
      </div>
      <ol aria-label="Schwarz sweep steps" className="grid grid-cols-1 gap-2 text-xs sm:grid-cols-3">
        {steps.map((step, index) => (
          <li
            key={step}
            aria-current={index === current ? "step" : undefined}
            className={`rounded-md border px-2 py-1.5 ${index === current ? "border-blue-400/40 bg-blue-400/10 text-blue-100" : index < current ? "border-border text-stone-300" : "border-border text-muted-foreground"}`}
          >
            {index < current ? <Check aria-hidden="true" className="mr-1 inline size-3 text-emerald-300" /> : null}
            {coarseSteps[step]}
          </li>
        ))}
      </ol>
      <dl className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
        <div>
          <dt className="text-muted-foreground">Coarse unknowns</dt>
          <dd className="mt-1 tabular-nums">{schwarz.coarse.size != null ? number(schwarz.coarse.size) : "—"}</dd>
        </div>
        <div>
          <dt className="text-muted-foreground">Coarse method</dt>
          <dd className="mt-1">{schwarz.coarse.method ?? "—"}</dd>
        </div>
        <div>
          <dt className="text-muted-foreground">Coarse setup</dt>
          <dd className="mt-1 tabular-nums">
            {schwarz.coarse.setup_s != null ? `${schwarz.coarse.setup_s.toFixed(1)} s` : "—"}
          </dd>
        </div>
        <div>
          <dt className="text-muted-foreground">Last coarse solve</dt>
          <dd className="mt-1 tabular-nums">
            {schwarz.coarse.solve_s != null ? `${schwarz.coarse.solve_s.toFixed(1)} s` : "—"}
            {schwarz.coarse.relative_residual != null ? ` · ${scientific(schwarz.coarse.relative_residual)}` : ""}
          </dd>
        </div>
      </dl>
      {history.length ? (
        <figure aria-label="Global residual per sweep" className="space-y-1">
          <div className="flex h-16 items-end gap-1" aria-hidden="true">
            {history.map((row) => (
              <span
                key={row.sweep}
                title={`Sweep ${row.sweep}: ${scientific(row.relative_residual)}`}
                className="flex-1 rounded-sm bg-blue-400/70"
                style={{
                  height: `${Math.max(4, (100 * (Math.log10(row.relative_residual!) - min)) / (max - min || 1))}%`,
                }}
              />
            ))}
          </div>
          <figcaption className="text-xs text-muted-foreground">
            Global relative residual at the start of each sweep (log scale) · sweeps {history[0].sweep}–
            {history.at(-1)!.sweep}
          </figcaption>
        </figure>
      ) : (
        <p className="text-xs text-muted-foreground">No per-sweep global residual reported yet.</p>
      )}
      <p className="text-xs text-muted-foreground">
        Each sweep computes the coarse residual and solves the coarse level, then adds the correction as each tile is
        read and solved. Resume continues from the last saved sweep with the same coarse factor.
      </p>
    </section>
  );
}

export function FieldSweepHistory({ field, stale }: { field: FieldMonitor; stale: boolean }) {
  const history = field.sweep_history;
  return (
    <section aria-label="Completed sweep history" className="min-w-0 space-y-3 rounded-lg border border-border p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h4 className="text-sm font-semibold">Completed sweep history</h4>
        {history ? (
          <p className="text-sm tabular-nums">
            {history.completed_sweeps} / {history.sweep_budget} sweeps
          </p>
        ) : null}
      </div>
      <p className="text-xs text-muted-foreground">
        Maximum change is not a global residual. Global residuals appear only at measured verification boundaries; no
        extra calculations are started.
      </p>
      {history && (stale || field.history_retained_at != null) ? (
        <p className="text-xs text-amber-200">Last measured sweep history · current observation unavailable.</p>
      ) : null}
      {!history ? (
        <p className="text-sm text-muted-foreground">
          History unavailable · no saved sweep observations for this attempt.
        </p>
      ) : history.rows.length === 0 ? (
        <p className="text-sm text-muted-foreground">No completed sweeps recorded.</p>
      ) : (
        <div
          role="region"
          aria-label="Sweep measurements table"
          tabIndex={0}
          className="overflow-x-auto rounded-md focus-visible:ring-2 focus-visible:ring-ring"
        >
          <table aria-label="Completed sweep measurements" className="w-full min-w-[650px] text-left text-xs">
            <thead>
              <tr className="border-b border-border text-muted-foreground">
                {[
                  "Sweep",
                  "Maximum saved change",
                  ...(field.schwarz ? ["Residual at sweep start"] : []),
                  "Global relative residual",
                  "Target (rtol)",
                  "Measurement source",
                ].map((label) => (
                  <th key={label} scope="col" className="px-2 py-2 font-medium">
                    {label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {history.rows.map((row) => (
                <tr key={row.sweep} className="border-b border-border align-top last:border-0">
                  <th scope="row" className="px-2 py-2 font-medium tabular-nums">
                    {row.sweep}
                    <span className="mt-1 block whitespace-nowrap text-muted-foreground">{row.cores} blocks</span>
                  </th>
                  <td className="px-2 py-2 tabular-nums">{row.max_core_update ?? "Not recorded"}</td>
                  {field.schwarz ? (
                    <td className="px-2 py-2 tabular-nums">
                      {scientific(
                        field.schwarz.residual_history.find((item) => item.sweep === row.sweep)?.relative_residual,
                      )}
                    </td>
                  ) : null}
                  <td className="px-2 py-2 tabular-nums">{row.verification?.relative_residual ?? "Not measured"}</td>
                  <td className="px-2 py-2 tabular-nums">{row.verification?.rtol ?? "—"}</td>
                  <td className="px-2 py-2">
                    {row.verification ? (
                      <>
                        <p className="whitespace-nowrap">
                          Attempt #{row.verification.attempt_no} · budget {row.verification.sweep_budget}
                        </p>
                        <time
                          className="mt-1 block text-muted-foreground"
                          dateTime={new Date(row.verification.observed_at * 1000).toISOString()}
                        >
                          Observed {new Date(row.verification.observed_at * 1000).toLocaleString()}
                        </time>
                        <details className="mt-1 text-muted-foreground">
                          <summary className="cursor-pointer">Measurement details</summary>
                          <div className="space-y-1 pt-1">
                            <p>Residual L2: {row.verification.residual_l2}</p>
                            <p>RHS L2: {row.verification.rhs_l2}</p>
                            <p>Global convergence: {row.verification.global_converged ? "Reached" : "Not reached"}</p>
                            <p className="max-w-64 break-all">
                              Checkpoint SHA-256: {row.verification.checkpoint_sha256}
                            </p>
                          </div>
                        </details>
                      </>
                    ) : (
                      "No global verification recorded"
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {history && history.omitted_sweeps > 0 ? (
        <p className="text-xs text-muted-foreground">
          Showing the latest {history.rows.length} sweeps · {history.omitted_sweeps} earlier sweeps omitted from this
          bounded view.
        </p>
      ) : null}
    </section>
  );
}

export function FieldProgress({
  field: reported,
  observedAt,
  now,
  live,
  complete,
  sweepMaxUpdate,
  sinceSweepSeconds,
}: {
  field: FieldMonitor;
  observedAt: number;
  now: number;
  live: boolean;
  complete: boolean;
  sweepMaxUpdate?: number;
  sinceSweepSeconds?: number | null;
}) {
  const raw = reported.phases.find((p) => p.id === reported.phase);
  const [measured, setMeasured] = useState<{ field: FieldMonitor; at: number } | null>(null);
  const previous = measured?.field.phases.find((p) => p.id === reported.phase);
  const compatible =
    !!measured &&
    measured.field.phase === reported.phase &&
    (raw?.total == null || previous?.total === raw.total) &&
    (["sweep", "sweeps", "blocks_per_sweep"] as const).every(
      (k) => reported[k] === null || reported[k] === measured.field[k],
    );
  const retained = compatible && (raw?.completed == null || raw?.total == null);
  const field: FieldMonitor =
    retained && measured
      ? {
          ...reported,
          sweep: reported.sweep ?? measured.field.sweep,
          sweeps: reported.sweeps ?? measured.field.sweeps,
          blocks_per_sweep: reported.blocks_per_sweep ?? measured.field.blocks_per_sweep,
          phases: reported.phases.map((p) => ({
            ...p,
            completed: p.completed ?? measured.field.phases.find((old) => old.id === p.id)?.completed ?? null,
            total: p.total ?? measured.field.phases.find((old) => old.id === p.id)?.total ?? null,
          })),
        }
      : reported;
  useEffect(() => {
    if (raw?.completed != null && raw.total != null) setMeasured({ field: reported, at: observedAt });
    else if (!compatible) setMeasured(null);
  }, [reported, observedAt]);
  const active = field.phases.find((p) => p.id === field.phase);
  const [lastUpdate, setLastUpdate] = useState<{ sweep: number; value: number; at: number } | null>(null);
  const updateKnown =
    sweepMaxUpdate != null &&
    Number.isFinite(sweepMaxUpdate) &&
    sweepMaxUpdate >= 0 &&
    field.sweep != null &&
    field.sweep > 0;
  useEffect(() => {
    if (updateKnown) setLastUpdate({ sweep: field.sweep!, value: sweepMaxUpdate!, at: observedAt });
  }, [updateKnown, sweepMaxUpdate, field.sweep, observedAt]);
  const retainedUpdate = !updateKnown && lastUpdate?.sweep === field.sweep ? lastUpdate : null;
  const savedUpdate = updateKnown ? sweepMaxUpdate : retainedUpdate?.value;
  // shortcut: browser samples reset on reload; persist server-side if cross-session estimates are needed.
  const [samples, setSamples] = useState<Array<{ completed: number; at: number }>>([]);
  const [lastEstimate, setLastEstimate] = useState<{
    eta: number;
    rate: number;
    at: number;
    completed: number;
    total: number;
    sweep: number | null;
    sweepEta: number | null;
  } | null>(null);
  const completed = active?.completed ?? null,
    total = active?.total ?? null;
  const known = completed !== null && total !== null && total > 0 && completed <= total;
  const fresh = live && active?.state === "running" && now >= observedAt && now - observedAt <= 10;
  useEffect(() => {
    if (!live || active?.state !== "running" || !known || retained) {
      setSamples([]);
      return;
    }
    setSamples((old) => {
      const last = old.at(-1),
        sample = { completed, at: observedAt };
      if (last && observedAt <= last.at) return old;
      if (!last || completed < last.completed || observedAt - last.at > 60 || total !== previous?.total)
        return [sample];
      return [...old.filter((s) => observedAt - s.at <= 300).slice(-99), sample];
    });
  }, [live, active?.state, known, completed, total, observedAt, retained]);
  const first = samples[0],
    last = samples.at(-1);
  const observedRate =
    fresh &&
    !retained &&
    total === previous?.total &&
    first &&
    last &&
    last.completed === completed &&
    last.at - first.at >= 10 &&
    last.completed > first.completed
      ? (last.completed - first.completed) / (last.at - first.at)
      : null;
  const reportedRate =
    fresh && !retained && reported.rate_per_second !== null && reported.rate_per_second > 0
      ? reported.rate_per_second
      : null;
  const rate = observedRate ?? reportedRate;
  const eta = known && !retained && rate !== null ? (total - completed) / rate : null;
  const percent = known ? (100 * completed) / total : null;
  const solves = field.phase === "solve";
  const blocks = field.blocks_per_sweep,
    visits = field.phases.find((p) => p.id === "solve")?.completed ?? null;
  const finished =
    blocks !== null && blocks > 0 && field.sweeps !== null && visits !== null && visits <= blocks * field.sweeps
      ? Math.floor(visits / blocks)
      : null;
  const inSweep =
    finished !== null &&
    field.sweep !== null &&
    blocks !== null &&
    visits !== null &&
    field.sweep >= 1 &&
    field.sweep <= (field.sweeps ?? 0) &&
    visits >= (field.sweep - 1) * blocks &&
    visits <= field.sweep * blocks
      ? visits - (field.sweep - 1) * blocks
      : null;
  const blockPercent = inSweep !== null && blocks !== null ? (100 * inSweep) / blocks : null;
  const sweepEta = !retained && inSweep !== null && blocks !== null && rate !== null ? (blocks - inSweep) / rate : null;
  const savedEstimate =
    live && lastEstimate && total === lastEstimate.total && completed !== null && completed >= lastEstimate.completed
      ? lastEstimate
      : null;
  const shownEta = eta ?? savedEstimate?.eta ?? null;
  const shownSweepEta = sweepEta ?? (savedEstimate?.sweep === field.sweep ? savedEstimate?.sweepEta : null) ?? null;
  const shownRate = rate ?? savedEstimate?.rate ?? null;
  useEffect(() => {
    if (eta !== null && rate !== null && completed !== null && total !== null) {
      setLastEstimate({ eta, rate, at: observedAt, completed, total, sweep: field.sweep, sweepEta });
    } else if (!savedEstimate) setLastEstimate(null);
  }, [eta, rate, completed, total, observedAt, field.sweep, sweepEta, live]);
  if (!active) return null;
  const outcome = field.result?.execution_finished ? field.result : null;
  const primarySpecs = outcome?.specs.filter((row) => primarySpecifications.has(row.label)) ?? [];
  const additionalSpecs = outcome?.specs.filter((row) => !primarySpecifications.has(row.label)) ?? [];
  const ready = complete && field.verification.global_converged === true;
  const readiness = ready
    ? "Ready · globally verified"
    : field.verification.global_converged === false
      ? "Not ready · global tolerance not reached"
      : field.verification.global_converged === true
        ? "Verified · waiting for field completion"
        : "Not ready · final verification pending";
  const running = !outcome && active.state === "running";
  const verifying = field.phase === "verification";
  const status = outcome
    ? outcome.global_converged
      ? "Completed · converged"
      : "Completed · not converged"
    : verifying && running && !live
      ? "Last reported state"
      : ((
          {
            running: "In progress",
            pending: "Pending",
            complete: "Complete",
            interrupted: "Interrupted",
            failed: "Failed",
            not_required: "Not required",
          } as Record<string, string>
        )[active.state] ?? active.state);
  return (
    <section
      aria-label="Field phase progress"
      className="overflow-hidden rounded-xl border border-border bg-white/[0.02]"
    >
      <div className="space-y-5 p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="flex size-10 shrink-0 items-center justify-center rounded-xl border border-blue-400/20 bg-blue-400/10 text-blue-200">
              <Layers3 aria-hidden="true" className="size-5" />
            </span>
            <div>
              <p className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                Field construction
              </p>
              <h3 className="mt-0.5 text-lg font-semibold tracking-tight">{phaseLabels[active.id] ?? active.label}</h3>
            </div>
          </div>
          <span
            className={`inline-flex items-center gap-2 rounded-full border px-2.5 py-1 text-xs ${running ? "border-blue-400/20 bg-blue-400/10 text-blue-200" : active.state === "failed" || active.state === "interrupted" ? "border-amber-400/30 text-amber-200" : "border-border text-stone-300"}`}
          >
            <span aria-hidden="true" className={`size-1.5 rounded-full ${running ? "bg-blue-300" : "bg-current"}`} />
            {status}
          </span>
        </div>
        {retained ? (
          <p className="text-xs text-amber-200">
            Last measured counts · {Math.max(0, Math.floor(now - (measured?.at ?? now)))}s ago · waiting for update.
          </p>
        ) : null}
        <section aria-label="Field readiness milestones" className="space-y-3">
          <h4 className="text-sm font-semibold">
            {outcome ? "1 · Requested field work completed" : "1 · Field readiness"}
          </h4>
          <p className={`text-sm ${ready ? "text-emerald-300" : "text-stone-300"}`}>
            {outcome
              ? `Execution completed successfully. ${outcome.global_converged ? "Global tolerance was reached; publication qualification is reported separately." : "Global tolerance was not reached; the field is not qualified for publication."}`
              : readiness}
          </p>
          <div
            role="progressbar"
            aria-label="Field readiness"
            aria-valuetext={outcome ? "Requested work finished; numerical qualification is separate" : readiness}
            className="flex h-3 gap-1 overflow-hidden rounded-full"
          >
            {field.phases.map((p) => {
              const done =
                !!outcome || (p.id === "verification" ? ready : p.state === "complete" || p.state === "not_required");
              return (
                <span
                  key={p.id}
                  className={`flex-1 ${done ? "bg-emerald-400" : p.id === field.phase ? `bg-blue-400/40 ${fresh ? "progress-active" : ""}` : "bg-white/10"}`}
                />
              );
            })}
          </div>
          <ol aria-label="Field readiness steps" className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
            {field.phases.map((p) => (
              <li key={p.id} className="flex items-center gap-1.5">
                {outcome || (p.id === "verification" ? ready : p.state === "complete" || p.state === "not_required") ? (
                  <Check aria-hidden="true" className="size-3 shrink-0 text-emerald-300" />
                ) : (
                  <span
                    aria-hidden="true"
                    className={`size-1.5 shrink-0 rounded-full ${p.id === field.phase ? "bg-blue-300" : "bg-stone-500"}`}
                  />
                )}
                {phaseLabels[p.id] ?? p.label}
              </li>
            ))}
          </ol>
        </section>
        <FieldResources field={field} />
        {verifying ? (
          <section
            aria-label="Field convergence measurements"
            className="grid gap-4 rounded-lg border border-border p-4 sm:grid-cols-3"
          >
            <div>
              <p className="text-xs text-muted-foreground">Completed sweeps</p>
              <p className="mt-1 text-xl font-semibold tabular-nums">
                {finished ?? "—"} / {field.sweeps ?? "—"}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                {visits != null ? `${number(visits)} committed block solves` : "Saved solve count unavailable"}
              </p>
            </div>
            <div>
              <p className="text-xs text-muted-foreground">Maximum saved field change</p>
              <p aria-label="Maximum saved field change" className="mt-1 text-xl font-semibold tabular-nums">
                {savedUpdate != null ? number(savedUpdate) : "Not recorded"}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                Saved sweep {field.sweep ?? "—"} · not a global residual
              </p>
              {retainedUpdate ? (
                <p className="mt-1 text-xs text-amber-200">
                  Last measured update · {Math.max(0, Math.floor(now - retainedUpdate.at))}s ago
                </p>
              ) : null}
            </div>
            <div>
              <p className="text-xs text-muted-foreground">Since last sweep ended</p>
              <p className="mt-1 text-xl font-semibold tabular-nums">
                {sinceSweepSeconds != null && finished === field.sweeps
                  ? `${Math.floor(sinceSweepSeconds / 60)}m ${Math.floor(sinceSweepSeconds % 60)}s`
                  : "Not recorded for this attempt"}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                Checkpoint boundary · Not the recorded verifier start.
              </p>
            </div>
          </section>
        ) : null}
        {outcome ? (
          <section aria-label="Finished verification" className="space-y-3">
            <p className="text-sm font-semibold">Global verification finished</p>
            <div
              role="progressbar"
              aria-label="Check global convergence"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={100}
              aria-valuetext="Verification finished; convergence is reported separately"
              className="h-2.5 overflow-hidden rounded-full bg-white/10"
            >
              <div className="h-full w-full rounded-full bg-emerald-400" />
            </div>
          </section>
        ) : solves ? (
          <div className="space-y-5 border-t border-border pt-5">
            <section aria-label="Sweep progress" className="space-y-3">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h4 className="text-sm font-semibold">2 · Sweeps</h4>
                <p className="text-sm tabular-nums">
                  <span className="font-semibold">
                    {finished ?? "—"} / {field.sweeps ?? "—"}
                  </span>{" "}
                  finished
                </p>
              </div>
              <div
                role="progressbar"
                aria-label="Completed sweeps"
                aria-valuemin={0}
                aria-valuemax={field.sweeps ?? 1}
                aria-valuenow={finished ?? undefined}
                aria-valuetext={
                  finished !== null ? `${finished} of ${field.sweeps} sweeps finished` : "Completed sweeps unavailable"
                }
                className={`h-3 overflow-hidden rounded-full bg-white/10 ${fresh ? "progress-active" : ""}`}
              >
                {finished !== null && field.sweeps ? (
                  <div
                    className="h-full rounded-full bg-emerald-400"
                    style={{ width: `${(100 * finished) / field.sweeps}%` }}
                  />
                ) : null}
              </div>
              <p className="text-sm text-blue-200">
                Sweep {field.sweep ?? "—"} of {field.sweeps ?? "—"} · {status}
              </p>
            </section>
            <SchwarzProgress field={field} />
            <section aria-label="Current sweep blocks" className="space-y-3">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h4 className="text-sm font-semibold">3 · Blocks in sweep {field.sweep ?? "—"}</h4>
                <p className="text-sm font-semibold tabular-nums text-blue-200">
                  {blockPercent !== null ? `${blockPercent.toFixed(1)}%` : "Unmeasured"}
                </p>
              </div>
              <p className="text-2xl font-semibold tabular-nums">
                {inSweep !== null ? number(inSweep) : "—"} / {blocks !== null ? number(blocks) : "—"} blocks
              </p>
              <div
                role="progressbar"
                aria-label={`Blocks in sweep ${field.sweep ?? "unknown"}`}
                aria-valuemin={0}
                aria-valuemax={blocks ?? 1}
                aria-valuenow={inSweep ?? undefined}
                aria-valuetext={
                  inSweep !== null
                    ? `${inSweep} of ${blocks} blocks finished in this sweep`
                    : "Measured block count unavailable"
                }
                className="h-3 overflow-hidden rounded-full bg-white/10"
              >
                {blockPercent !== null ? (
                  <div
                    className="h-full rounded-full bg-blue-400 transition-[width] duration-500 motion-reduce:transition-none"
                    style={{ width: `${blockPercent}%` }}
                  />
                ) : null}
              </div>
              <div className="flex flex-wrap justify-between gap-2 text-xs text-muted-foreground">
                <span>
                  {inSweep !== null && blocks !== null
                    ? `${number(blocks - inSweep)} blocks remaining in this sweep`
                    : "Waiting for measured blocks"}
                </span>
                {shownRate !== null ? (
                  <span>{(shownRate * 60).toLocaleString("en-US", { maximumFractionDigits: 1 })} blocks/min</span>
                ) : null}
              </div>
            </section>
          </div>
        ) : verifying && !known ? (
          <section
            aria-label="Global verification status"
            className="space-y-2 rounded-lg border border-blue-400/20 bg-blue-400/5 p-4"
          >
            <p className="font-semibold">
              {running
                ? live
                  ? "Verification in progress"
                  : "Last reported verification state · not live"
                : active.state === "interrupted"
                  ? "Verification interrupted"
                  : active.state === "failed"
                    ? "Verification failed"
                    : active.state === "complete"
                      ? "Verification result reported"
                      : "Waiting for verification"}
            </p>
            <p className="text-sm">Percentage not measured · this runtime does not emit verified-block counters.</p>
            <p className="text-xs text-muted-foreground">
              No live global residual is reported. Completed sweeps and their maximum update do not establish global
              convergence.
            </p>
          </section>
        ) : (
          <div>
            <div className="mb-4 grid grid-cols-3 gap-3">
              <div>
                <p className="text-xs text-muted-foreground">Completed</p>
                <p className="mt-1 text-2xl font-semibold tabular-nums tracking-tight text-white sm:text-4xl">
                  {completed !== null ? number(completed) : "—"}
                </p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">Remaining</p>
                <p className="mt-1 text-2xl font-semibold tabular-nums tracking-tight sm:text-4xl">
                  {known ? number(total - completed) : "—"}
                </p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">This step</p>
                <p className="mt-1 text-2xl font-semibold tabular-nums tracking-tight text-blue-200 sm:text-4xl">
                  {percent !== null ? `${percent.toFixed(1)}%` : "—"}
                </p>
              </div>
            </div>
            <p className="sr-only">
              {completed !== null
                ? `${number(completed)} / ${total !== null ? number(total) : "unknown"} ${active.unit}`
                : `Waiting for measured ${active.unit}`}
            </p>
            <div
              role="progressbar"
              aria-label={phaseLabels[active.id] ?? active.label}
              aria-valuemin={0}
              aria-valuemax={known ? total : 1}
              aria-valuenow={known ? completed : undefined}
              aria-valuetext={
                percent !== null ? `${percent.toFixed(1)}% of scheduled ${active.unit}` : "Measured total unavailable"
              }
              className={`h-2.5 overflow-hidden rounded-full bg-white/10 ${fresh ? "progress-active" : ""}`}
            >
              {percent !== null ? (
                <div
                  className="h-full rounded-full bg-blue-400 transition-[width] duration-500 motion-reduce:transition-none"
                  style={{ width: `${percent}%` }}
                />
              ) : running ? (
                <div className="h-full w-1/3 rounded-full bg-blue-400/40 motion-safe:animate-pulse" />
              ) : null}
            </div>
            <div className="mt-2 flex flex-wrap justify-between gap-2 text-xs text-muted-foreground">
              <span>
                {total === 0
                  ? "No work in this phase"
                  : total !== null
                    ? `${number(total)} ${solves ? "solves scheduled" : active.unit + " total"}`
                    : "No measured total · percentage unavailable"}
              </span>
              {shownRate !== null ? (
                <span>
                  {number(shownRate)} {active.unit}/s
                </span>
              ) : null}
            </div>
          </div>
        )}
        <section aria-label="Extrapolated phase ETA" className="rounded-lg border border-blue-400/20 bg-blue-400/5 p-4">
          <div className={solves ? "grid gap-4 sm:grid-cols-2" : ""}>
            {solves ? (
              <section aria-label="Current sweep ETA">
                <p className="text-xs font-medium text-blue-200">ETA · current sweep {field.sweep ?? "—"}</p>
                <p className="mt-1 text-2xl font-semibold tabular-nums">
                  {shownSweepEta !== null ? `≈ ${etaTime(shownSweepEta)}` : fresh ? "Measuring speed…" : "Unavailable"}
                </p>
              </section>
            ) : null}
            <section aria-label={solves ? "All sweeps ETA" : "Current phase ETA"}>
              <p className="text-xs font-medium text-blue-200">
                {solves ? `ETA · all ${field.sweeps ?? "scheduled"} sweeps` : "Extrapolated ETA · this step"}
              </p>
              <p className="mt-1 text-2xl font-semibold tabular-nums">
                {outcome
                  ? "Finished"
                  : verifying && !known
                    ? "Unavailable · no verifier counters"
                    : shownEta !== null
                      ? `≈ ${etaTime(shownEta)}`
                      : !fresh
                        ? "Unavailable"
                        : !known
                          ? "No measured total"
                          : "Measuring speed…"}
              </p>
            </section>
          </div>
          {eta === null && savedEstimate ? (
            <p className="mt-2 text-xs text-amber-200">
              Last estimate · {Math.max(0, Math.floor(now - savedEstimate.at))}s ago · waiting for update.
            </p>
          ) : null}
          <p className="mt-2 text-xs text-muted-foreground">
            {outcome ? (
              "No work remaining in the requested budget. Additional sweeps require an explicit submission."
            ) : verifying && !known ? (
              "A timer since the last sweep is not measured verification progress or an ETA."
            ) : (
              <>
                {solves ? "Scheduled solves only; global verification follows. " : "Current phase only. "}
                {shownEta !== null
                  ? "Extrapolated from observed speed; block times vary."
                  : "Needs fresh, advancing work samples."}
              </>
            )}
          </p>
        </section>
        {outcome ? (
          <div className="space-y-3">
            <FieldSpecificationTable rows={primarySpecs} />
            {additionalSpecs.length ? (
              <details className="rounded-lg border border-border">
                <summary className="cursor-pointer rounded-lg p-3 text-sm font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                  Additional specifications · {additionalSpecs.length}
                </summary>
                <div className="px-3 pb-3">
                  <FieldSpecificationTable rows={additionalSpecs} secondary />
                </div>
              </details>
            ) : null}
          </div>
        ) : (
          <>
            {field.phase === "verification" ? (
              <p className="text-sm">Global convergence · {convergence(field.verification.global_converged)}</p>
            ) : null}
            <p className="text-[11px] text-muted-foreground">Committed work · includes saved checkpoints.</p>
          </>
        )}
        <details className="border-t border-border pt-3 text-xs text-muted-foreground">
          <summary className="w-fit cursor-pointer py-1">Field step history</summary>
          <ol aria-label="Field phases" className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {field.phases.map((phase, index) => (
              <li key={phase.id} className="flex min-w-0 gap-2">
                <span className="flex size-5 shrink-0 items-center justify-center rounded-full border border-border">
                  {phase.state === "complete" ? <Check aria-hidden="true" className="size-3" /> : index + 1}
                </span>
                <div>
                  <p>{phaseLabels[phase.id] ?? phase.label}</p>
                  <p className="mt-1 capitalize">{phase.state.replaceAll("_", " ")}</p>
                  {phase.completed !== null && phase.total !== null ? (
                    <p className="mt-1 tabular-nums">
                      {number(phase.completed)} / {number(phase.total)} {phase.unit} ·{" "}
                      {number(Math.max(0, phase.total - phase.completed))} remaining
                    </p>
                  ) : null}
                </div>
              </li>
            ))}
          </ol>
        </details>
        <details className="border-t border-border pt-3 text-xs text-muted-foreground">
          <summary className="w-fit cursor-pointer rounded-sm py-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
            Technical details
          </summary>
          <div className="mt-3 space-y-2">
            {solves ? (
              <p>
                Across all sweeps: {visits !== null ? number(visits) : "—"} / {total !== null ? number(total) : "—"}{" "}
                block solves.
              </p>
            ) : null}
            {field.last_pair_id !== null ? (
              <p>Last pair ID: {number(field.last_pair_id)} · IDs are not a row count.</p>
            ) : null}
            {field.active_block != null ? <p>Active block: {field.active_block} (zero-based)</p> : null}
            {field.latest_solver.iterations !== undefined ? (
              <p>
                Latest committed local solve: {number(field.latest_solver.iterations)} iterations
                {field.latest_solver.relative_residual !== undefined
                  ? ` · relative residual ${field.latest_solver.relative_residual.toExponential(6)}`
                  : ""}
              </p>
            ) : null}
            <p>Inner PCG progress is not reported; the latest solve is not a live iteration counter.</p>
            <p>Completing scheduled work does not establish global convergence.</p>
            <p>
              Global convergence: {convergence(field.verification.global_converged)}
              {field.verification.residual_l2 !== null
                ? ` · residual L2 ${field.verification.residual_l2.toExponential(6)}`
                : ""}
            </p>
            <p>
              Rates and ETA, when available, describe only the current phase from advancing observations. Overall run
              progress is unknown.
            </p>
          </div>
        </details>
      </div>
    </section>
  );
}

export function FieldActivity({
  field,
  observedAt,
  historical,
}: {
  field: FieldMonitor;
  observedAt: number;
  historical?: boolean;
}) {
  const phase = field.phases.find((p) => p.id === field.phase);
  const text = [
    phase
      ? `${phaseLabels[phase.id] ?? phase.label}: ${phase.completed === null ? "unreported" : number(phase.completed)} / ${phase.total === null ? "unknown" : number(phase.total)} ${phase.unit}${phase.completed !== null && phase.total !== null ? ` · ${number(Math.max(0, phase.total - phase.completed))} remaining` : ""}`
      : "",
    field.phase === "solve" && field.latest_solver.iterations !== undefined
      ? `Latest committed solve: ${number(field.latest_solver.iterations)} iterations; relative residual ${field.latest_solver.relative_residual ?? "unavailable"}`
      : "",
    field.phase === "verification" ? `Global convergence: ${convergence(field.verification.global_converged)}` : "",
  ]
    .filter(Boolean)
    .join(" · ");
  const [entries, setEntries] = useState<Array<{ text: string; at: number }>>([]);
  useEffect(() => {
    setEntries((old) => (old.at(-1)?.text === text ? old : [...old.slice(-39), { text, at: observedAt }]));
  }, [text, observedAt]);
  return (
    <section aria-label="Field observations" className="mb-3 rounded-lg border border-border p-3 text-xs">
      <h3 className="font-semibold">Observed field activity{historical ? " · historical" : ""}</h3>
      <p className="my-2 text-muted-foreground">
        Observed checkpoints for this step · raw output below. Observation time is not proof of advancement.
      </p>
      <ol
        role="log"
        aria-label="Observed field activity"
        aria-live="off"
        className="max-h-48 space-y-2 overflow-y-auto break-words font-mono"
      >
        {entries.map((entry, i) => (
          <li key={i}>
            <time>{new Date(entry.at * 1000).toLocaleTimeString()}</time> · {entry.text}
          </li>
        ))}
      </ol>
    </section>
  );
}
