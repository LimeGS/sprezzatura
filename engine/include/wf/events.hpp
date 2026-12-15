#pragma once

#include "wf/workflow.hpp"

#include <cstdint>
#include <optional>
#include <string_view>

// One append-only JSON Lines record per process event. The log is local.
// Readers must skip a line that is not a complete JSON object.
namespace wf::flow::events {

inline constexpr std::string_view schema = "sprezzatura-events-v1";

enum class Policy { warn, stop };

// Zero disables the corresponding check. Fractions use the range 0..1.
struct Limits {
    double heartbeat_seconds = 30;
    double stall_seconds = 900;
    double disk_free_min = 0.10;
    double memory_used_max = 0.90;
    double gpu_idle_seconds = 600;      // all visible GPUs below gpu_idle_max
    double gpu_idle_max = 0.05;
    std::size_t residual_rising = 5;
    Policy policy = Policy::warn;
    bool watchdog = true;
};

// Read SPREZZATURA_WATCHDOG, SPREZZATURA_HEARTBEAT_SECONDS,
// SPREZZATURA_STALL_SECONDS, SPREZZATURA_DISK_FREE_MIN,
// SPREZZATURA_MEMORY_USED_MAX, SPREZZATURA_RESIDUAL_RISING and
// SPREZZATURA_GPU_IDLE_SECONDS.
// An invalid value throws std::invalid_argument.
Limits limits_from_environment();

// The default log is the sibling "<output>.events.jsonl". SPREZZATURA_EVENTS
// selects another file. The value "off" returns an empty path.
Path log_path(const Path& output);

// Open the process log and start the watchdog. A second open throws.
// An existing file keeps its run_id. Each open increments the attempt.
void open(const Path& file, std::string_view command, std::string_view binary_sha256,
          const Path& output, const Limits& limits = {});
bool active();

// These calls return immediately when no log is open. A write failure
// disables the log and reports once on stderr. It never stops the work.
void stage_start(std::string_view stage);
void stage_end(std::string_view stage, std::string_view status);
void progress(std::string_view stage, std::uint64_t done, std::uint64_t total,
              std::optional<double> residual = std::nullopt);
void warning(std::string_view kind, std::string_view message);
// kind classifies the failure: resource, io, input or failure.
void error(std::string_view message, std::string_view kind = {});

// True after the watchdog requested a stop under Policy::stop.
bool stop_requested();

// Write run.end, stop the watchdog and close the file. The result is the
// status that the command published, or empty.
void close(std::string_view status, int exit_code, std::string_view result = {});

// Readers. They never modify the log. They skip a line that is not a
// complete JSON object and count it in "skipped_lines".
// snapshot returns the current state of the latest attempt as
// sprezzatura-monitor-v1 JSON. report returns the history of all attempts
// as sprezzatura-report-v1 JSON.
std::string snapshot(const Path& log);
std::string report(const Path& log);
// Exit code for a snapshot: 0 running or finished, 3 paused, 5 active
// warning, 6 failed, crashed, interrupted or lost.
int exit_code(const std::string& snapshot_json);
// One text line for an operator terminal.
std::string describe(const std::string& snapshot_json);

// RAII helper for one stage. The destructor reports "failed" unless
// done() was called.
class Stage {
public:
    explicit Stage(std::string_view name);
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;
    void done(std::string_view status = "ok");
    ~Stage();

private:
    std::string name_;
    bool open_ = true;
};

}  // namespace wf::flow::events
