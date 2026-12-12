import type { RunMonitoring } from "../api/types";

export function RuntimeProgress({ stage }: { stage: RunMonitoring["stages"][number] }) {
  const p = stage.progress;
  if (!p) return null;
  const total = p.total,
    known = total !== null && total > 0,
    done = p.completed;
  const number = (n: number) => n.toLocaleString("en-US", { maximumFractionDigits: 2 });
  return (
    <section aria-label="Runtime phase progress" className="mb-3 rounded-lg border border-border p-3 text-xs">
      <h3 className="font-semibold">
        {stage.label} · {p.phase}
      </h3>
      <div className="mt-3 flex justify-between gap-3">
        <span>
          {number(done)} / {total === null ? "unknown" : number(total)} {p.unit ?? "work units"}
        </span>
        <span>
          {known ? `${number((100 * done) / total)}%` : total === 0 ? "No work in this phase" : "Indeterminate"}
        </span>
      </div>
      <progress
        aria-label={`${p.phase} progress`}
        className="mt-1 h-2.5 w-full accent-blue-400"
        max={known ? total : 1}
        value={total !== null ? done : undefined}
      />
      <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-muted-foreground">
        {known ? <span>{number(Math.max(0, total - done))} remaining</span> : null}
        {(["inherited", "rechecked", "new", "in_flight"] as const).map((k) =>
          p.counters[k] !== undefined ? (
            <span key={k}>
              {{ inherited: "Retained", rechecked: "Rechecked", new: "New", in_flight: "Uncommitted" }[k]}:{" "}
              {number(p.counters[k])}
            </span>
          ) : null,
        )}
        <span>Reported phase elapsed: {number(Math.floor(p.elapsed_seconds / 60))} min</span>
      </div>
      <p className="mt-3 text-muted-foreground">
        Measured work in this phase, not overall run completion. Validation and publication are reported separately.
      </p>
    </section>
  );
}
