import type { MeshMonitor } from "../api/types";

function span(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "Unavailable";
  const value = Math.max(0, Math.floor(seconds));
  if (value < 60) return `${value}s`;
  if (value < 3600) return `${Math.floor(value / 60)}m ${value % 60}s`;
  return `${Math.floor(value / 3600)}h ${Math.floor(value / 60) % 60}m`;
}

function level(value: number): string {
  return String(Number(value.toFixed(6)));
}

export function MeshProgress({ mesh, live }: { mesh: MeshMonitor; live: boolean }) {
  const { completed, total } = mesh;
  const percent =
    total != null && completed != null && total > 0 ? Math.min(100, Math.round((100 * completed) / total)) : null;
  const eta = live ? mesh.eta_seconds : null;
  const requested = mesh.requested;
  const chip = (item: { phi: number; w: number | null }) =>
    item.w != null ? `W ${level(item.w)}` : `φ ${level(item.phi)}`;
  const range =
    requested.length > 1
      ? `${chip(requested[0])} … ${chip(requested[requested.length - 1])}`
      : requested.length === 1
        ? chip(requested[0])
        : null;
  return (
    <div className="space-y-4">
      <div>
        <div className="mb-2 flex flex-wrap justify-between gap-2 text-sm">
          <span className="text-stone-300">Field blocks processed</span>
          <span className="font-medium tabular-nums">
            {completed ?? "—"} / {total ?? "—"}
            {percent == null ? "" : ` · ${percent}%`}
          </span>
        </div>
        <div
          role="progressbar"
          aria-label="Field blocks processed"
          aria-valuemin={0}
          aria-valuemax={total ?? undefined}
          aria-valuenow={completed ?? undefined}
          className="h-2.5 overflow-hidden rounded-full bg-white/10"
        >
          <div className="h-full rounded-full bg-blue-400" style={{ width: `${percent ?? 0}%` }} />
        </div>
        <p className="mt-1 text-xs text-muted-foreground">
          A tile is a bounded block of the 3D field volume, not a sheet; every requested layer is extracted inside each
          block.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">
          {mesh.phase}
          {eta != null
            ? ` · about ${span(eta)} remaining`
            : live && mesh.phase === "Extracting tiles"
              ? " · estimating remaining time"
              : ""}
          {live && mesh.rate_per_second != null ? ` · ${(mesh.rate_per_second * 60).toFixed(1)} tiles/min` : ""}
        </p>
      </div>
      <div className="space-y-2">
        <p className="text-sm">
          Requested · {requested.length} layer {requested.length === 1 ? "surface" : "surfaces"}
          {range ? ` · ${range}` : ""}
          {mesh.sheet_step != null && mesh.sheet_step !== 1 ? (
            <span className="text-muted-foreground"> · φ = W × sheet step {level(mesh.sheet_step)}</span>
          ) : null}
        </p>
        {requested.length > 0 ? (
          <details className="text-xs text-muted-foreground" open={requested.length <= 12}>
            <summary className="cursor-pointer py-1">Requested levels</summary>
            <ul className="mt-2 flex flex-wrap gap-2">
              {requested.map((item, index) => (
                <li key={index} className="rounded border border-stone-700 px-2 py-0.5 font-mono">
                  {chip(item)}
                  <span className="ml-2 text-muted-foreground">φ {level(item.phi)}</span>
                </li>
              ))}
            </ul>
          </details>
        ) : null}
      </div>
      {mesh.finished && mesh.levels ? (
        <details className="text-xs text-muted-foreground">
          <summary className="cursor-pointer py-1">
            Result per mesh · {mesh.levels.filter((row) => row.empty).length} empty
          </summary>
          <div className="mt-2 max-h-64 overflow-auto">
            <table className="w-full text-left">
              <thead>
                <tr>
                  <th className="py-1 pr-3">Level</th>
                  <th className="py-1 pr-3">Faces</th>
                  <th className="py-1 pr-3">Vertices</th>
                  <th className="py-1 pr-3">Components</th>
                </tr>
              </thead>
              <tbody>
                {mesh.levels.map((row) => (
                  <tr key={row.level} className="border-t border-stone-800">
                    <td className="py-1 pr-3 font-mono">{level(row.level)}</td>
                    <td className="py-1 pr-3 tabular-nums">{row.faces?.toLocaleString() ?? "Unavailable"}</td>
                    <td className="py-1 pr-3 tabular-nums">{row.vertices?.toLocaleString() ?? "Unavailable"}</td>
                    <td className="py-1 pr-3 tabular-nums">
                      {row.empty ? "Empty" : (row.components?.toLocaleString() ?? "Unavailable")}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      ) : null}
      <p className="text-xs text-muted-foreground">
        Extraction advances tile by tile: every tile adds to all requested levels. Per-mesh counts are final only when
        the receipt is published.
      </p>
    </div>
  );
}
