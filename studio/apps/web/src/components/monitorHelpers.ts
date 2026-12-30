import type { RunMonitoring } from "../api/types";

export function duration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "Unavailable";
  const value = Math.max(0, Math.floor(seconds));
  if (value < 60) return `${value}s`;
  if (value < 3600) return `${Math.floor(value / 60)}m ${value % 60}s`;
  return `${Math.floor(value / 3600)}h ${Math.floor(value / 60) % 60}m`;
}

export function metricLabel(name: string): string {
  return (
    {
      blocks_in_sweep: "Blocks in current sweep",
      blocks_per_sweep: "Blocks per sweep",
      completed_sweeps: "Completed sweeps",
      tiles_completed: "Completed tiles",
      tiles_total: "Total tiles",
      count: "Fibre count",
      relative_residual: "Relative residual",
      sweep: "Sweep",
      nonconverged_solves: "Nonconverged committed solves · across sweeps",
      failed_block: "Failed block · zero-based",
      failed_sweep: "Failed sweep",
      failed_iterations: "Failed solve · iterations",
      failed_relative_residual: "Failed solve · relative residual",
      local_solver_iterations: "Latest local solve · iterations",
      local_relative_residual: "Latest local solve · relative residual",
      local_residual_norm: "Latest local solve · residual norm",
      core_max_update: "Core max update",
      sweep_max_update: "Sweep max update",
    }[name] ?? name.replaceAll("_", " ")
  );
}

export function preparationLabel(stage: RunMonitoring["stages"][number] | undefined): string {
  if (stage?.counters.preparation_cycles_completed != null)
    return "Confirmed preparation cycles · calibration + coarse maps";
  if (stage?.id === "field") return "Latest reported block count · current sweep";
  if (stage?.id === "fibres") return "Committed AFV source blocks";
  return "Latest reported tile count";
}

export function mergeRunMonitoring(previous: RunMonitoring | undefined, next: RunMonitoring): RunMonitoring {
  if (previous?.attempt_id === next.attempt_id && !!previous?.historical === !!next.historical) {
    for (const stage of next.stages ?? []) {
      const old = previous?.stages.find((s) => s.id === stage.id)?.field_monitor;
      if (stage.field_monitor && !stage.field_monitor.result && old?.result?.execution_finished) {
        stage.field_monitor = { ...stage.field_monitor, result: old.result, result_retained: true };
      }
      if (
        stage.field_monitor &&
        !stage.field_monitor.sweep_history &&
        old?.sweep_history &&
        (stage.field_monitor.sweeps == null || stage.field_monitor.sweeps === old.sweep_history.sweep_budget) &&
        (stage.field_monitor.blocks_per_sweep == null ||
          stage.field_monitor.blocks_per_sweep === old.sweep_history.blocks_per_sweep)
      ) {
        stage.field_monitor = {
          ...stage.field_monitor,
          sweep_history: old.sweep_history,
          history_retained_at: old.history_retained_at ?? previous.generated_at,
        };
      } else if (stage.field_monitor?.sweep_history && old?.sweep_history) {
        const history = stage.field_monitor.sweep_history,
          saved = old.sweep_history;
        if (
          history.checkpoint_sha256 === saved.checkpoint_sha256 &&
          history.sweep_budget === saved.sweep_budget &&
          history.blocks_per_sweep === saved.blocks_per_sweep &&
          history.completed_sweeps === saved.completed_sweeps
        ) {
          const rows = history.rows.map((row) => {
            const prior = saved.rows.find((p) => p.sweep === row.sweep && p.cores === row.cores);
            if (
              !prior ||
              !(
                (row.max_core_update == null && prior.max_core_update != null) ||
                (!row.verification && prior.verification)
              )
            )
              return row;
            stage.field_monitor!.history_retained_at = old.history_retained_at ?? previous.generated_at;
            return {
              ...row,
              max_core_update: row.max_core_update ?? prior.max_core_update,
              verification: row.verification ?? prior.verification,
            };
          });
          stage.field_monitor = { ...stage.field_monitor, sweep_history: { ...history, rows } };
        }
      }
    }
  }
  return next;
}

export function selectActiveStage(
  stages: RunMonitoring["stages"] | undefined,
  stageChoice: string,
): RunMonitoring["stages"][number] | undefined {
  return (
    stages?.find((s) => s.id === stageChoice) ??
    stages?.find((s) => s.state === "running") ??
    stages?.find((s) => s.state !== "complete") ??
    stages?.at(-1)
  );
}

export function computeSinceSweepSeconds(
  data: RunMonitoring | undefined,
  stage: RunMonitoring["stages"][number] | undefined,
  running: boolean,
  clock: number,
): number | null {
  const boundary = stage?.checkpoint?.updated_at;
  const started = data?.timing.started_at;
  const boundaryEnd = running && stage?.state === "running" ? clock : data?.timing.ended_at;
  return boundary != null &&
    Number.isFinite(boundary) &&
    started != null &&
    boundary >= started &&
    boundary <= (data?.generated_at ?? 0) &&
    boundaryEnd != null &&
    boundaryEnd >= boundary &&
    !stage?.progress_inherited &&
    !stage?.field_monitor?.result_retained
    ? boundaryEnd - boundary
    : null;
}
