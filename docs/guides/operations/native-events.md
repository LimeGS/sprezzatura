# Local event log and watchdog

The standalone command records each working invocation in a local JSON Lines file.
Monitoring reads this file on the same host. No network service is involved.
The [operational contract](../../specs/operations.md#c-ops-015-local-event-log-and-watchdog) holds the obligations.
The [schema](../../../schemas/events.json) defines each record.

## Find the log

A command that takes `--output DIR` and can change it writes `DIR.events.jsonl` beside that path.
The file stays outside the workflow directory. Receipts, hashes and `verify` exclude it.
`status`, `verify`, `plan`, `doctor`, `hash`, `inspect`, `verify-tifxyz`, `monitor`, `report`, `logs` and `mcp` write no log.

A [worker](../../ref/native-worker.md) attempt that starts work writes `OUTPUT.events.jsonl` beside the job output inside its workspace.
Its `command` member has the prefix `worker`. A refused assignment, `cancel` and the verification jobs write no log.

| Variable | Effect | Default |
| --- | --- | --- |
| `SPREZZATURA_EVENTS` | Select another file. `off` disables the log. | `DIR.events.jsonl` |
| `SPREZZATURA_WATCHDOG` | `warn` records warnings. `stop` also requests a pause. `off` disables the watchdog. | `warn` |
| `SPREZZATURA_HEARTBEAT_SECONDS` | Interval between heartbeats | 30 |
| `SPREZZATURA_STALL_SECONDS` | Longest accepted time without progress. Zero disables the check. | 900 |
| `SPREZZATURA_DISK_FREE_MIN` | Smallest accepted free fraction of the output filesystem. Zero disables the check. | 0.10 |
| `SPREZZATURA_MEMORY_USED_MAX` | Largest accepted used fraction of host memory. Zero disables the check. | 0.90 |
| `SPREZZATURA_RESIDUAL_RISING` | Consecutive residual increases that trigger a warning. Zero disables the check. | 5 |
| `SPREZZATURA_GPU_IDLE_SECONDS` | Maximum time with all GPUs below 5 % utilization. Zero disables the check. | 600 |
| `SPREZZATURA_NVML` | Path of the NVIDIA management library | `libnvidia-ml.so.1` |
| `SPREZZATURA_LOG_LEVEL` | Minimum severity for structured `log` records (`DEBUG`, `INFO`, `WARN`, `ERROR`, `CRITICAL`, `OFF`) | `INFO` |
| `SPREZZATURA_LOG_STDERR` | Minimum severity mirrored to standard error in formatted text (`OFF`, `DEBUG`, `INFO`, `WARN`, `ERROR`, `CRITICAL`) | `OFF` |
| `SPREZZATURA_LOG_FILE` | Optional human-readable text mirror file (`off`, `auto` for `DIR.log`, or an explicit path) | `off` |

The command rejects an invalid value before it starts work.
Keep the log in place while a process uses it. If you keep only the end
of a stopped log, numbering continues after the highest retained start.
Concurrent processes share a short file lock while they assign the next
attempt and append its start record. Other records can interleave.
Group records by `run_id` and `attempt` before you check sequence numbers.

The monitor shows the highest attempt number. The report keeps the
first error in file order even when several attempts are active.
If the lock stays busy for two seconds, the command reports a warning and
continues without an event log. Use a local file system that supports `flock`.

The log file has mode 0600. It contains host names and absolute paths. Keep it private.

## Read a record

Each complete line contains one JSON object. The writer retries short writes.
An interruption or a full disk can leave a partial line. A write failure can disable logging.
A reader MUST skip a line that is not a complete JSON object.

Every record has `v`, `run_id`, `attempt`, `event` and standard severity `level` (`DEBUG`, `INFO`, `WARN`, `ERROR` or `CRITICAL`). Each record includes `time` in UTC milliseconds. All records except `crash` also include `seq` and monotonic `elapsed_s`.

`run_id` identifies the log file history. `attempt` counts invocations on that file, starting at 1.
`seq` restarts at zero in each attempt. `time` is UTC. `elapsed_s` uses a monotonic clock.
A stage record names its `stage`.

| Event | Additional members | Meaning |
| --- | --- | --- |
| `run.start` | `schema`, `command`, `host`, `pid`, `binary_sha256`, `output`, `log_level`, optional `argv`, `text_log` and the active limits | The invocation opened the log. |
| `stage.start` | `stage` | A pipeline stage started. |
| `stage.end` | `stage`, `status` | The stage ended as `ok`, `paused` or `failed`. |
| `progress` | `stage`, `done`, `total`, optional `residual` | Work advanced. A zero `total` means unknown. A nonfinite residual is `null`. |
| `heartbeat` | `progress_age_s`, memory, disk and `gpus` counters when available | The process is alive. The age measures time since the last progress or stage change. |
| `warning` | `kind`, `message`, `action` | The watchdog found a condition. `action` is `none` or `stop`. |
| `recovered` | `kind` | The condition of an earlier warning ended. |
| `log` | `component`, `message`, optional `fields` | Structured diagnostic entry from a pipeline stage or captured child worker (`sprezzatura-nn`, inference providers, CUDA benchmarks). |
| `error` | `message`, optional `class` | The command failed. The message is complete. |
| `crash` | `signal`, `time`, `level` | A fatal signal arrived. The stack trace goes to standard error. |
| `run.end` | `status`, `result`, `exit_code`, `seconds` | The invocation ended. |

`run.end` reports `ok`, `incomplete`, `signal` or `error`. `result` repeats the status that the command printed, such as `COMPLETE` or `PAUSED`.
If both `run.end` and `crash` are absent, check the host and process ID before you restart.
The process can still be active. Logging can also fail before the process ends.

The `field` stage can report prepared session or resident iterations.
The `windows` stage counts windows in a global sweep. The `sweeps` stage reports completed sweeps and the global relative residual.
Other progress stages include `prepare.blocks`, `scroll.tiles`, `sheets`, `fibres`, `fetch`, `winding` and `infer_tiles`.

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
| `stale_staging` | A resumed command removed a staging copy that a killed attempt left. |
| `gpu_idle` | Every visible GPU stayed below 5 % utilization for the idle limit. |

A `recovered` record ends the episode of `stall`, `residual_rising`, `disk_low`, `memory_high` or `gpu_idle`.
`residual_nonfinite` stays active until the attempt ends.

The watchdog loads the NVIDIA management library when the driver provides it. A host without it reports no `gpus` member.
Each `gpus` entry has `index`, `utilization` from 0 to 1, `memory_used_bytes` and `memory_total_bytes`.
The counters cover each visible device, including devices that this run does not use.
`gpu_idle` reports a cost. Its `action` is always `none`.

With `SPREZZATURA_WATCHDOG=stop`, each other warning requests the same cooperative pause as a `STOP` file.
The run then pauses at its next supported boundary and keeps its committed work.
A process that never reaches a boundary cannot pause itself. Use the heartbeat age to detect this case.

## Monitor a run

Three read-only commands use the log alone. Select it with `--output DIR` or `--log FILE`.

```sh
sprezzatura monitor --output DIR                 # follow until the attempt ends
sprezzatura monitor --output DIR --once          # one JSON snapshot
sprezzatura report --output DIR                  # history of all attempts
sprezzatura logs --output DIR --level INFO       # render timestamped log lines
```

`logs` renders filtered records from the event log as timestamped lines (`YYYY-MM-DDTHH:MM:SS.mmmZ [LEVEL] [aN] [component] message`) or raw filtered JSONL with `--json`. Filter by `--level`, `--attempt` (`N` or `all`), `--stage`, `--component`, and include heartbeat telemetry with `--heartbeats`.

`monitor` prints one text line per interval. `--interval SECONDS` accepts 0.05 to 3600 and defaults to 5.
The line shows the state, elapsed time, stage, progress, estimated time left, residual, idle time and resources.
`monitor --once` prints a `sprezzatura-monitor-v1` object for the latest attempt.
`report` prints a `sprezzatura-report-v1` object with stage durations, warning counts, resource extremes and the first error of each attempt.
Both readers count each skipped line in `skipped_lines`.

| State | Meaning | Exit code |
| --- | --- | --- |
| `running` | The attempt is open without an active warning. | 0 |
| `ok` | The attempt ended and the command succeeded. | 0 |
| `unknown` | The attempt is open on another host with the watchdog disabled. | 0 |
| `paused` | The attempt ended with the result `PAUSED`. | 3 |
| `warning` | The attempt is open with an active warning. | 5 |
| `error`, `incomplete`, `interrupted` | The attempt ended with a failure, a nonzero exit or a signal. | 6 |
| `crashed` | A fatal signal ended the attempt. | 6 |
| `lost` | The attempt has no end record and its process is gone. | 6 |

In follow mode, `monitor` returns the code of the final state.
On the host of the run, `lost` means that the recorded process identifier no longer exists.
On another host, `lost` means that the last record is older than three heartbeats and 120 s.
The estimate divides the remaining count by the observed rate of the current progress stage.

### Inspect attempts in Studio

Studio reads `<output>.events.jsonl` when a native run fails to extract the error message, failure class and crash signal.
For queued worker attempts, Studio reads the worker attempt `.events-*.jsonl` log and strips private host paths before serving records.

Studio exposes three read-only endpoints (also available as MCP tools) over worker attempt event logs:

- `engine_attempt_events` (`GET /v1/projects/{project_id}/engine/runs/{run_id}/attempts/{attempt_id}/events`) pages public progress events.
- `engine_attempt_logs` (`GET /v1/projects/{project_id}/engine/runs/{run_id}/attempts/{attempt_id}/logs`) filters structured logs by severity level, stage, component and heartbeats.
- `engine_attempt_report` (`GET /v1/projects/{project_id}/engine/runs/{run_id}/attempts/{attempt_id}/report`) summarizes stage progression, severity counts, warnings and errors.

The Studio Web UI Engine screen polls `engine_attempt_events`, `engine_attempt_logs` and `engine_attempt_report` for live runs across its Events, Logs and Report views.

## Complete error text

`wf_last_error_v1` in `wf/error.h` returns the complete text of the last failure of a `wf_*` call on the calling thread.
The 256-byte buffer of each entry point keeps the first 255 bytes of the same text.
The standalone command reports the complete text in its `error` record and on standard error.

## Limits

Memory counters use `/proc` and exist on Linux only. GPU counters need the NVIDIA management library.
The CUDA plugin and the cuDSS library still limit their own error text to their buffer size.

The imported Python command does not write or read this format.
Studio reads this format for failure diagnosis and worker attempt inspection, stripping private host paths from served logs.
A reused process identifier on the same host can hide a `lost` attempt.
A log that cannot open is reported on standard error. The work continues without a log.

## Classify a failure

The `error` record and standard error name the class of a failure.
Standard error reads `sprezzatura: CLASS error: MESSAGE`. The exit code stays 1.

| Class | Meaning | Action |
| --- | --- | --- |
| `resource` | Out of memory, disk space, quota or file descriptors | Free the resource, then resume. |
| `io` | Another system or file error, with errno text and the path when known | Examine the path and the device. |
| `input` | A rejected argument, recipe or input | Correct the input. |
| `failure` | Any other failure | Read the message. |

`monitor` and `report` repeat the class as `error_class`.

## Interrupt a command

The first SIGINT or SIGTERM asks a command with checkpoints to pause at the next one.
A second signal ends the process at once. Staged work is never published, so committed checkpoints stay valid.
Commands without checkpoints, such as `extract-range`, `export-uvw` and `calibrate-spiral`, end at the first signal.
A CUDA solve cannot pause inside one window. Use the second signal to end it.
