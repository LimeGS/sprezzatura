import { useEffect, useState } from "react";
import type { RunMonitoring } from "../api/types";
import { Disclosure, formatBytes } from "../ui";

export function ResumeActivity({ monitoring }: { monitoring: RunMonitoring }) {
  const [now, setNow] = useState(Date.now() / 1000);
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => window.clearInterval(timer);
  }, []);
  const age = Math.max(0, now - monitoring.generated_at);
  const elapsed = monitoring.timing.attempt_seconds;
  const seconds = elapsed == null ? null : Math.floor(elapsed + age);
  const resources = monitoring.resources;
  const sampleAge = typeof resources.sampled_at === "number" ? Math.max(0, now - resources.sampled_at) : null;
  const fresh = !monitoring.resources_stale && sampleAge !== null && sampleAge <= 30 && age <= 10;
  const metric = (name: string, bytes = false) => {
    const value = resources[name];
    return fresh && typeof value === "number" && Number.isFinite(value)
      ? bytes
        ? formatBytes(value)
        : `${value.toFixed(1)}%`
      : "Unavailable";
  };
  return (
    <section aria-label="Resume startup activity" className="space-y-3 rounded-lg border border-border p-4 text-sm">
      <h4 className="font-semibold">Starting the saved run</h4>
      <p className="text-muted-foreground">
        The runtime has not reported a current validation step yet. Completed preparation is retained, not being shown
        as new progress.
      </p>
      <p>
        <span className="text-muted-foreground">Startup elapsed · this attempt</span> ·{" "}
        {seconds === null ? "Unavailable" : `${Math.floor(seconds / 60)}m ${seconds % 60}s`}
      </p>
      <p className="text-xs text-muted-foreground">
        Validation counts and ETA are not reported by this runtime. No completion percentage is inferred.
      </p>
      <Disclosure
        summary="Startup diagnostics"
        variant="subtle"
        className="border-t border-border pt-2 text-xs text-muted-foreground"
      >
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div>
            <p className="text-muted-foreground">Worker heartbeat</p>
            <p>
              {monitoring.heartbeat.age_seconds == null
                ? "Not received"
                : `${Math.floor(monitoring.heartbeat.age_seconds + age)}s ago`}
              {monitoring.heartbeat.stale ? " · overdue" : ""}
            </p>
          </div>
          <div>
            <p className="text-muted-foreground">Process-group CPU</p>
            <p>{metric("cpu_percent")}</p>
          </div>
          <div>
            <p className="text-muted-foreground">Process-group RAM</p>
            <p>{metric("rss_bytes", true)}</p>
          </div>
          <div>
            <p className="text-muted-foreground">Process I/O read · this attempt</p>
            <p>{metric("read_bytes", true)}</p>
          </div>
          <div>
            <p className="text-muted-foreground">Process I/O written · this attempt</p>
            <p>{metric("write_bytes", true)}</p>
          </div>
        </div>
        <p className="mt-3">
          {sampleAge === null
            ? "Resource telemetry unavailable"
            : `Resource sample ${Math.floor(sampleAge)}s ago${fresh ? "" : " · stale; live metrics unavailable"}`}
          {age > 10 ? " · Monitoring update overdue" : ""}.
        </p>
        <p className="mt-2">
          I/O is process activity, not validated bytes or confirmed scientific advancement. A heartbeat confirms worker
          contact, not validation completion.
        </p>
        <p className="mt-2">Previous checkpoints are retained work, not checks completed in this attempt.</p>
      </Disclosure>
    </section>
  );
}
