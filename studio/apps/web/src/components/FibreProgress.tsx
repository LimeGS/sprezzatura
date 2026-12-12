import type { RunMonitoring } from "../api/types";

export function FibreProgress({ stage }: { stage: RunMonitoring["stages"][number] }) {
  if (stage.mode !== "imported")
    return (
      <section aria-label="Fibre activity" className="mb-3 rounded-lg border border-border p-3 text-xs">
        <h3 className="font-semibold">Fibres · {stage.phase ?? stage.state}</h3>
        <p className="mt-1 text-muted-foreground">{stage.detail ?? "Fibre generation and support checks"}</p>
      </section>
    );
  const c = stage.counters;
  const done = c.source_blocks_completed,
    total = c.source_blocks_total;
  const measured = done !== undefined && total !== undefined && total > 0 && done >= 0 && done <= total;
  const inputDone = c.input_validation_complete === 1;
  const finalDone = c.final_validation_complete === 1;
  const checking = measured && done < total;
  const finalActive = measured && done === total && !finalDone;
  const running = stage.state === "running";
  const number = (value: number) => value.toLocaleString("en-US");
  return (
    <section aria-label="Fibre activity" className="mb-3 rounded-lg border border-border p-3 text-xs">
      <h3 className="font-semibold">Fibres · {stage.phase ?? (running ? "Processing" : stage.state)}</h3>
      <p className="mt-1 text-muted-foreground">
        {stage.mode === "imported"
          ? "Checking imported AFV against Lasagna support"
          : "Fibre generation and support checks"}
      </p>
      {stage.progress_inherited ? (
        <p className="mt-1 text-amber-200">Retained checkpoints · this attempt has not confirmed new blocks yet.</p>
      ) : null}
      <div className="mt-3 grid gap-5 sm:grid-cols-3">
        <div className="space-y-1">
          <div className="font-semibold">1 · Validate input</div>
          <div>{inputDone ? "Complete" : running ? "Awaiting validation confirmation" : "Not confirmed"}</div>
          <progress
            aria-label="AFV input validation"
            className="h-2.5 w-full accent-teal-400"
            max={1}
            value={inputDone ? 1 : running ? undefined : 0}
          />
          <p className="text-muted-foreground">AFV identity, geometry and retained data checks.</p>
        </div>
        <div className="space-y-1">
          <div className="font-semibold">2 · Check support &amp; prepare</div>
          <div className="flex justify-between gap-2">
            <span>{measured ? `${number(done)} / ${number(total)} blocks` : "Counters unavailable"}</span>
            <span>{measured ? `${((100 * done) / total).toFixed(2)}%` : ""}</span>
          </div>
          <progress
            aria-label="AFV support checks"
            className="h-2.5 w-full accent-blue-400"
            max={measured ? total : 1}
            value={measured ? done : undefined}
          />
          <p className="text-muted-foreground">
            {measured ? `${number(total - done)} remaining` : "Waiting for committed block counts"}
          </p>
          <p className="text-muted-foreground">
            {c.retained_pieces !== undefined
              ? `${number(c.retained_pieces)} supported fragments retained`
              : "Retained fragment count unavailable"}
          </p>
        </div>
        <div className="space-y-1">
          <div className="font-semibold">3 · Validate &amp; publish</div>
          <div>{finalDone ? "Complete" : finalActive ? (running ? "In progress" : "Not completed") : "Pending"}</div>
          <progress
            aria-label="Final fibre validation"
            className="h-2.5 w-full accent-teal-400"
            max={1}
            value={finalDone ? 1 : finalActive && running ? undefined : 0}
          />
          <p className="text-muted-foreground">Recheck source integrity and publish the fibre receipt.</p>
        </div>
      </div>
      <p className="mt-3 text-muted-foreground">
        {checking ? "Processing AFV blocks; each confirmed block includes support checks and stored fragments. " : ""}
        Blocks vary in cost; this is work progress, not a time percentage. ETA unavailable. Field calculation follows
        final validation.
      </p>
    </section>
  );
}
