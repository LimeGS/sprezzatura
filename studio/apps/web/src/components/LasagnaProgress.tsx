const channels = ["grad_mag", "nx", "ny", "cos"];
import type { RunMonitoring } from "../api/types";
import { Disclosure } from "../ui";
type Progress = { total?: number; processed?: number; reads?: number; elapsed: number; done: boolean };

export function LasagnaProgress({
  text,
  running,
  preparation,
}: {
  text: string;
  running: boolean;
  preparation?: RunMonitoring["stages"][number];
}) {
  let rows: Record<string, Progress> = {};
  let last = -1;
  for (const line of text.split("\n")) {
    const progress = line.match(
      /^\[prepare\] Lasagna (grad_mag|nx|ny|cos): chunks (\d+)\/(\d+), reading \d+; elapsed=([\d.]+)s$/,
    );
    const complete = line.match(/^\[prepare\] Lasagna (grad_mag|nx|ny|cos): completed (\d+) chunk reads in ([\d.]+)s$/);
    const match = progress ?? complete;
    if (!match) continue;
    const name = match[1],
      index = channels.indexOf(name);
    // Channel order restarts for every sampling call; never mix totals across batches.
    if (
      index < last ||
      (progress && index === last && (rows[name]?.done || Number(match[2]) < (rows[name]?.processed ?? 0)))
    )
      rows = {};
    last = index;
    if (progress) {
      const processed = Number(match[2]),
        total = Number(match[3]);
      if (processed > total || total === 0) continue;
      rows[name] = { processed, total, elapsed: Number(match[4]), done: false };
    } else {
      const total = rows[name]?.total;
      const reads = Number(match[2]);
      rows[name] = {
        total: total !== undefined && reads <= total ? total : undefined,
        processed: total,
        reads,
        elapsed: Number(match[3]),
        done: true,
      };
    }
  }
  const c = preparation?.counters ?? {};
  const cycles = c.calibration_cycles_completed;
  const calibrated = c.calibration_complete === 1;
  const complete = preparation?.state === "complete";
  const total = c.preparation_cycles_max;
  const minimum = c.preparation_cycles_min;
  const confirmed = c.preparation_cycles_completed;
  const totalLabel = total === undefined ? "?" : minimum === total ? String(total) : `${minimum}–${total}`;
  if (!Object.keys(rows).length && cycles === undefined) return null;
  return (
    <section aria-label="Lasagna channel progress" className="mb-3 rounded-lg border border-border p-3 text-xs">
      <h3 className="font-semibold">
        Lasagna ·{" "}
        {complete
          ? "Preparation complete"
          : calibrated
            ? "Coarse mapping"
            : c.exact_calibration
              ? "Exact calibration"
              : "Calibration"}
        {confirmed !== undefined && !complete && last >= 0 ? ` · Cycle ${confirmed + 1}` : ""}
      </h3>
      {preparation?.progress_inherited ? (
        <p className="mt-1 text-amber-200">
          Previous checkpoint · {confirmed ?? "?"} confirmed cycles. This attempt has not confirmed another cycle yet.
        </p>
      ) : null}
      <div className="mt-3 grid gap-5 sm:grid-cols-2 xl:grid-cols-4">
        {channels.map((name, index) => {
          const row = rows[name];
          const remaining =
            row?.total !== undefined && row.processed !== undefined ? row.total - row.processed : undefined;
          const eta =
            running &&
            index === last &&
            row &&
            !row.done &&
            row.processed &&
            row.elapsed >= 5 &&
            remaining !== undefined
              ? Math.ceil((remaining * row.elapsed) / row.processed / 60)
              : undefined;
          return (
            <div key={name} className="min-w-0 space-y-1">
              <div className="font-mono font-semibold">{name}</div>
              <div className="flex justify-between gap-2">
                <span>Current cycle</span>
                <span>
                  {row?.done
                    ? "100%"
                    : row?.total
                      ? `${Math.floor((100 * (row.processed ?? 0)) / row.total)}%`
                      : last >= 0 && index > last
                        ? "Pending"
                        : "Unavailable"}
                </span>
              </div>
              <progress
                aria-label={`${name} · Current cycle`}
                className="h-2.5 w-full accent-blue-400"
                max={row?.total || 1}
                value={row?.done ? row.total || 1 : (row?.processed ?? (index > last ? 0 : undefined))}
              />
              <div className="text-muted-foreground">
                {row?.total !== undefined
                  ? `${row.processed} / ${row.total} chunks`
                  : row?.done
                    ? "Cycle complete"
                    : last < 0
                      ? "No channel activity reported"
                      : "Waiting for this channel"}
              </div>
              <div className="flex justify-between gap-2 pt-3">
                <span>Stage total</span>
                <span>
                  {confirmed !== undefined
                    ? `${complete ? (total ?? confirmed) : confirmed} / ${totalLabel} cycles`
                    : "Unavailable"}
                </span>
              </div>
              <progress
                aria-label={`${name} · Stage total`}
                className="h-2.5 w-full accent-teal-400"
                max={total || 1}
                value={complete ? total || 1 : confirmed}
              />
              <div className="text-muted-foreground">
                {total !== undefined && confirmed !== undefined
                  ? complete
                    ? "Complete"
                    : `${minimum !== total ? `${Math.max(0, minimum - confirmed)}–` : ""}${Math.max(0, total - confirmed)} cycles remaining`
                  : "Total not yet known"}
              </div>
              {row ? (
                <Disclosure summary="Cycle details" variant="subtle" className="pt-1 text-muted-foreground">
                  <div>
                    {row.total === undefined ? "Candidate total unknown · " : ""}
                    {remaining !== undefined ? `${remaining} remaining` : "Remaining unknown"} ·{" "}
                    {Math.round(row.elapsed)}s elapsed
                  </div>
                  <div>
                    {row.reads !== undefined
                      ? `${row.reads} reads${row.total !== undefined ? ` · ${row.total - row.reads} skipped` : " · skips unknown"}`
                      : "Reads / skips pending"}
                  </div>
                  {eta !== undefined ? <div>Channel ETA ≈ {eta} min</div> : null}
                </Disclosure>
              ) : null}
            </div>
          );
        })}
      </div>
      <p className="mt-3 text-muted-foreground">
        Each channel total includes calibration + {c.coarse_tiles_total ?? "all"} coarse tiles. Progress is confirmed
        after each complete cycle; it is not a time percentage. {complete ? "" : "Final stage validation follows."}
      </p>
    </section>
  );
}
