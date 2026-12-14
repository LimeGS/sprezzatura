# Local event log and watchdog

The standalone command records each working invocation in a local JSON Lines file.
Monitoring reads this file on the same host. No network service is involved.
The [operational contract](specs/operations.md#c-ops-015-local-event-log-and-watchdog) holds the obligations.
The [schema](../schemas/events.json) defines each record.

## Find the log

A command that takes `--output DIR` and can change it writes `DIR.events.jsonl` beside that path.
The file stays outside the workflow directory. Receipts, hashes and `verify` exclude it.
`status`, `verify`, `plan`, `doctor`, `hash`, `inspect`, `verify-tifxyz`, `worker` and `mcp` write no log.

| Variable | Effect | Default |
| --- | --- | --- |
| `SPREZZATURA_EVENTS` | Select another file. `off` disables the log. | `DIR.events.jsonl` |
| `SPREZZATURA_WATCHDOG` | `warn` records warnings. `stop` also requests a pause. `off` disables the watchdog. | `warn` |
| `SPREZZATURA_HEARTBEAT_SECONDS` | Interval between heartbeats | 30 |
| `SPREZZATURA_STALL_SECONDS` | Longest accepted time without progress. Zero disables the check. | 900 |
| `SPREZZATURA_DISK_FREE_MIN` | Smallest accepted free fraction of the output filesystem. Zero disables the check. | 0.10 |
| `SPREZZATURA_MEMORY_USED_MAX` | Largest accepted used fraction of host memory. Zero disables the check. | 0.90 |
| `SPREZZATURA_RESIDUAL_RISING` | Consecutive residual increases that trigger a warning. Zero disables the check. | 5 |

The command rejects an invalid value before it starts work.
The log file has mode 0600. It contains host names and absolute paths. Keep it private.

## Read a record

Each line is one JSON object. The writer appends each record with one `write` call.
A killed process therefore leaves complete lines. A full disk can cut the last line.
A reader MUST skip a line that is not a complete JSON object.

Every record has `v`, `run_id`, `attempt` and `event`. All records except `crash` also have `seq`, `time` and `elapsed_s`.
`run_id` identifies the log file history. `attempt` counts invocations on that file, starting at 1.
`seq` restarts at zero in each attempt. `time` is UTC. `elapsed_s` uses a monotonic clock.
A stage record names its `stage`.

| Event | Additional members | Meaning |
| --- | --- | --- |
| `run.start` | `schema`, `command`, `host`, `pid`, `binary_sha256`, `output` and the active limits | The invocation opened the log. |
| `stage.start` | `stage` | A pipeline stage started. |
| `stage.end` | `stage`, `status` | The stage ended as `ok`, `paused` or `failed`. |
| `progress` | `stage`, `done`, `total`, optional `residual` | Work advanced. A zero `total` means unknown. A nonfinite residual is `null`. |
| `heartbeat` | `progress_age_s`, memory and disk counters when available | The process is alive. The age measures time since the last progress or stage change. |
| `warning` | `kind`, `message`, `action` | The watchdog found a condition. `action` is `none` or `stop`. |
| `error` | `message` | The command failed. The message is complete. |
| `crash` | `signal` | A fatal signal arrived. The stack trace goes to standard error. |
| `run.end` | `status`, `result`, `exit_code`, `seconds` | The invocation ended. |

`run.end` reports `ok`, `incomplete`, `signal` or `error`. `result` repeats the status that the command printed, such as `COMPLETE` or `PAUSED`.
An attempt without `run.end` or `crash` was killed or lost power.

Current progress stages are `field` for prepared session iterations, `windows` for windows of one global sweep and `sweeps` for completed global sweeps.
The `sweeps` record carries the global relative residual. Other stages report start and end only.

## Interpret the watchdog

A heartbeat with a growing `progress_age_s` means that the process is alive without advancing.
The watchdog records one warning per episode. A later progress record ends a `stall` episode.

| Kind | Condition |
| --- | --- |
| `stall` | `progress_age_s` exceeds the stall limit. |
| `residual_nonfinite` | A reported residual is NaN or infinite. |
| `residual_rising` | The residual of one stage rose for the configured number of consecutive reports. |
| `disk_low` | The free fraction of the output filesystem is below the limit. |
| `memory_high` | The used fraction of host memory is above the limit. |

With `SPREZZATURA_WATCHDOG=stop`, a warning requests the same cooperative pause as a `STOP` file.
The run then pauses at its next supported boundary and keeps its committed work.
A process that never reaches a boundary cannot pause itself. Use the heartbeat age to detect this case.

## Limits

Memory counters use `/proc` and exist on Linux only. The log has no GPU counters.
The C interface still limits solver error text to 255 bytes before it reaches the command.
The imported Python command, Studio and the worker do not write this format.
A log that cannot open is reported on standard error. The work continues without a log.
