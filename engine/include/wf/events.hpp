#pragma once
/// @file
/// @brief Local event log, structured logging and watchdog of a process.
///
/// Guide: docs/guides/operations/native-events.md

#include "wf/workflow.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/// One append-only JSON Lines record per process event or log entry. The log is local.
/// Readers must skip a line that is not a complete JSON object.
namespace wf::flow::events {

/// Schema name of each event record.
inline constexpr std::string_view schema = "sprezzatura-events-v1";

/// Standard log severity levels in ascending order.
enum class Level : int {
    debug = 10,     ///< Detailed diagnostic information for troubleshooting.
    info = 20,      ///< Normal pipeline lifecycle and operational progress.
    warn = 30,      ///< Recoverable anomalies, retries, fallbacks or watchdog alerts.
    error = 40,     ///< Stage or command failures.
    critical = 50,  ///< Fatal crashes and unrecoverable process termination.
    off = 100       ///< Disables log emission for the configured sink.
};

/// Canonical uppercase name for a log level ("DEBUG", "INFO", "WARN", "ERROR", "CRITICAL", "OFF").
std::string_view level_name(Level level) noexcept;

/// Parse a case-insensitive log level name ("debug", "info", "warn", "warning",
/// "error", "critical", "fatal", "off"). Throws std::invalid_argument on unknown text.
Level parse_level(std::string_view text);

/// Current UTC timestamp in ISO-8601 millisecond format ("YYYY-MM-DDTHH:MM:SS.mmmZ").
std::string format_timestamp_utc();

/// Format one single-line human-readable log message with UTC timestamp, standard level and component.
std::string format_log_line(Level level, std::string_view component, std::string_view message);

/// Watchdog response to a violated limit.
enum class Policy { warn, stop };

/// Zero disables the corresponding check. Fractions use the range 0..1.
struct Limits {
    double heartbeat_seconds = 30;      ///< Seconds between heartbeat records.
    double stall_seconds = 900;         ///< Seconds without progress before a stall warning.
    double disk_free_min = 0.10;        ///< Smallest free fraction of the output disk.
    double memory_used_max = 0.90;      ///< Largest used fraction of memory.
    double gpu_idle_seconds = 600;      ///< All visible GPUs below gpu_idle_max.
    double gpu_idle_max = 0.05;         ///< GPU utilization fraction that counts as idle.
    std::size_t residual_rising = 5;    ///< Rising residual records in a row before a warning.
    Policy policy = Policy::warn;       ///< Warn or stop on a violation.
    bool watchdog = true;               ///< Run the watchdog thread.
    bool install_crash_handler = true;  ///< Install fatal signal handlers for crash records.
    Level log_level = Level::info;      ///< Minimum severity for structured `log` records saved to the log file.
    Level stderr_level = Level::off;    ///< Minimum severity mirrored to standard error automatically.
    Path text_log;                      ///< Optional human-readable mirror log file path.
    bool auto_text_log = false;         ///< True when SPREZZATURA_LOG_FILE=auto selects "<output>.log".
    std::vector<std::string> argv;      ///< Optional invocation arguments recorded in `run.start`.
};

/// Read SPREZZATURA_WATCHDOG, SPREZZATURA_HEARTBEAT_SECONDS,
/// SPREZZATURA_STALL_SECONDS, SPREZZATURA_DISK_FREE_MIN,
/// SPREZZATURA_MEMORY_USED_MAX, SPREZZATURA_RESIDUAL_RISING,
/// SPREZZATURA_GPU_IDLE_SECONDS, SPREZZATURA_LOG_LEVEL,
/// SPREZZATURA_LOG_STDERR and SPREZZATURA_LOG_FILE.
/// An invalid value throws std::invalid_argument.
Limits limits_from_environment();

/// The default log is the sibling "<output>.events.jsonl". SPREZZATURA_EVENTS
/// selects another file. The value "off" returns an empty path.
Path log_path(const Path& output);

/// Open the process log and start the watchdog. A second open throws.
/// An existing file keeps its run_id. Each open increments the attempt.
void open(const Path& file, std::string_view command, std::string_view binary_sha256,
          const Path& output, const Limits& limits = {});
/// True while a log is open.
bool active();
/// Current minimum log level for structured `log` records (Level::off when closed).
Level current_log_level() noexcept;

/// These calls return immediately when no log is open. A write failure
/// disables the log and reports once on stderr. It never stops the work.
void stage_start(std::string_view stage);
/// Record the end of a stage with its status.
void stage_end(std::string_view stage, std::string_view status);
/// Record progress of a stage, with an optional residual.
void progress(std::string_view stage, std::uint64_t done, std::uint64_t total,
              std::optional<double> residual = std::nullopt);
/// Record a warning of the given kind.
void warning(std::string_view kind, std::string_view message);
/// kind classifies the failure: resource, io, input or failure.
void error(std::string_view message, std::string_view kind = {});

/// Record a structured log message with standard severity, component name and optional JSON object fields.
void log(Level level, std::string_view component, std::string_view message,
         std::string_view fields_json = {});
/// Record a DEBUG-level structured log message.
void log_debug(std::string_view component, std::string_view message, std::string_view fields_json = {});
/// Record an INFO-level structured log message.
void log_info(std::string_view component, std::string_view message, std::string_view fields_json = {});
/// Record a WARN-level structured log message.
void log_warn(std::string_view component, std::string_view message, std::string_view fields_json = {});
/// Record an ERROR-level structured log message.
void log_error(std::string_view component, std::string_view message, std::string_view fields_json = {});
/// Record a CRITICAL-level structured log message.
void log_critical(std::string_view component, std::string_view message, std::string_view fields_json = {});

/// Write a formatted timestamped+leveled diagnostic line to stderr AND record it to the active output log.
void emit_diagnostic(Level level, std::string_view component, std::string_view message,
                     std::string_view fields_json = {});

/// Parse and record one line captured from a child process (e.g., sprezzatura-nn or CUDA solver).
/// Preserves existing timestamp/level metadata when present and optionally forwards to stderr.
void log_subprocess_line(std::string_view component, std::string_view line, bool forward_to_stderr = true);

/// True after the watchdog requested a stop under Policy::stop.
bool stop_requested();

/// Write run.end, stop the watchdog and close the file. The result is the
/// status that the command published, or empty.
void close(std::string_view status, int exit_code, std::string_view result = {});

/// Filter options for reading and rendering a local event log with format_logs().
struct LogFilter {
    Level min_level = Level::debug;         ///< Minimum severity level to include.
    std::optional<std::uint64_t> attempt;   ///< Specific attempt number, 0 for all attempts, or nullopt for latest.
    std::string stage;                      ///< Optional exact stage name filter.
    std::string component;                  ///< Optional component name prefix filter.
    bool json = false;                      ///< Emit raw filtered JSONL lines instead of formatted text.
    bool include_heartbeats = false;        ///< Include periodic heartbeat telemetry lines in text output.
};

/// Readers. They never modify the log. They skip a line that is not a
/// complete JSON object and count it in "skipped_lines".
/// snapshot returns the current state of the latest attempt as
/// sprezzatura-monitor-v1 JSON. report returns the history of all attempts
/// as sprezzatura-report-v1 JSON.
std::string snapshot(const Path& log);
/// History of all attempts as sprezzatura-report-v1 JSON.
std::string report(const Path& log);
/// Render filtered records from the event log as timestamped text lines or raw JSONL.
std::string format_logs(const Path& log, const LogFilter& filter = {});
/// Exit code for a snapshot: 0 running or finished, 3 paused, 5 active
/// warning, 6 failed, crashed, interrupted or lost.
int exit_code(const std::string& snapshot_json);
/// One text line for an operator terminal.
std::string describe(const std::string& snapshot_json);

/// RAII helper for one stage. The destructor reports "failed" unless
/// done() was called.
class Stage {
public:
    /// Record the start of stage name.
    explicit Stage(std::string_view name);
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;
    /// Record the end of the stage with status.
    void done(std::string_view status = "ok");
    ~Stage();

private:
    std::string name_;
    bool open_ = true;
};

}  // namespace wf::flow::events
