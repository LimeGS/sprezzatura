#include "wf/events.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <ctime>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

#include <unistd.h>

namespace wf::flow::events {
namespace {
using Object = Json::Object;

Json text(std::string_view v) { return Json(std::string(v)); }
Json real(double v) {
    if (!std::isfinite(v)) return Json{};
    std::ostringstream s;
    s.precision(17);
    s << v;
    return Json(Json::Number{s.str()});
}
// Durations come from millisecond stamps.
Json secs(double v) {
    char out[40];
    std::snprintf(out, sizeof out, "%.3f", v);
    return Json(Json::Number{out});
}
Json whole(std::uint64_t v) { return Json(Json::Number{std::to_string(v)}); }

// Seconds since the epoch for the fixed UTC format of the writer.
double epoch(const std::string& stamp) {
    std::tm utc{};
    int ms = 0;
    if (stamp.size() != 24 ||
        std::sscanf(stamp.c_str(), "%4d-%2d-%2dT%2d:%2d:%2d.%3dZ", &utc.tm_year, &utc.tm_mon, &utc.tm_mday,
                    &utc.tm_hour, &utc.tm_min, &utc.tm_sec, &ms) != 7)
        throw std::invalid_argument("invalid event time");
    utc.tm_year -= 1900;
    utc.tm_mon -= 1;
    return static_cast<double>(timegm(&utc)) + ms / 1000.0;
}

double now() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

Level record_level(const Json& r) {
    if (r.has("level") && r.at("level").is_string()) {
        try { return parse_level(r.at("level").str()); }
        catch (const std::invalid_argument&) {}
    }
    const auto& ev = r.at("event").str();
    if (ev == "crash") return Level::critical;
    if (ev == "error") return Level::error;
    if (ev == "warning") return Level::warn;
    if (ev == "heartbeat") return Level::debug;
    if (ev == "stage.end" && r.has("status") && r.at("status").is_string()) {
        const auto& st = r.at("status").str();
        if (st == "failed") return Level::error;
        if (st == "paused") return Level::warn;
    }
    if (ev == "run.end" && r.has("status") && r.at("status").is_string()) {
        const auto& st = r.at("status").str();
        if (st == "error") return Level::error;
        if (st != "ok") return Level::warn;
    }
    return Level::info;
}

struct StageRun {
    std::string name, status;
    double start = 0, seconds = -1;
};

struct Attempt {
    std::uint64_t number = 0, pid = 0;
    std::string command, host, start_time, last_time, watchdog, log_level;
    double start = 0, last = 0, heartbeat_seconds = 30, stall_seconds = 0;
    bool ended = false, crashed = false;
    std::string status, result, error, error_class;
    std::int64_t exit_code = -1, signal = 0;
    double seconds = -1;
    std::vector<StageRun> stages;
    std::string stage;
    // Latest progress and the first sample of the same stage.
    std::string progress_stage;
    std::uint64_t done = 0, total = 0, first_done = 0;
    double progress_time = 0, first_progress_time = 0;
    bool has_progress = false, has_residual = false;
    double residual = 0;
    double activity = 0;
    Json heartbeat;
    std::map<std::string, std::uint64_t> warnings;
    std::map<std::string, std::uint64_t> log_counts;
    std::set<std::string> active;
    Object last_warning;
    std::uint64_t peak_rss = 0, min_disk = UINT64_MAX, min_memory = UINT64_MAX;
    double peak_gpu = -1;
};

struct History {
    std::string run_id;
    std::map<std::uint64_t, Attempt> attempts;
    Json first_error;
    std::uint64_t skipped = 0;
};

std::uint64_t member(const Json& r, const char* key, std::uint64_t fallback) {
    return r.has(key) && r.at(key).is_number() ? r.at(key).size_value() : fallback;
}

void feed(History& h, const Json& r) {
    const auto& event = r.at("event").str();
    const auto number = r.at("attempt").size_value();
    const auto& id = r.at("run_id").str();
    if (number == 0 || id.empty() || (!h.run_id.empty() && h.run_id != id))
        throw std::invalid_argument("invalid event identity");
    // Concurrent processes share one log. Only a complete start can create
    // an attempt. Later lines can belong to any previously started writer.
    if (event == "run.start") {
        Attempt a;
        a.number = number;
        a.start_time = a.last_time = r.at("time").str();
        a.start = a.activity = a.last = epoch(a.last_time);
        a.command = r.at("command").str();
        a.host = r.at("host").str();
        a.pid = r.at("pid").size_value();
        a.watchdog = r.at("watchdog").str();
        if (r.has("log_level") && r.at("log_level").is_string()) a.log_level = r.at("log_level").str();
        a.heartbeat_seconds = r.at("heartbeat_seconds").number();
        a.stall_seconds = r.at("stall_seconds").number();
        if (!h.attempts.emplace(number, std::move(a)).second)
            throw std::invalid_argument("duplicate event attempt");
        if (h.run_id.empty()) h.run_id = id;
        return;
    }
    auto& a = h.attempts.at(number);
    if (event == "crash") {
        a.signal = r.at("signal").integer();
        a.crashed = true;
        if (r.has("time") && r.at("time").is_string()) {
            try {
                a.last_time = r.at("time").str();
                a.last = epoch(a.last_time);
            } catch (const std::exception&) {}
        }
        return;
    }
    a.last_time = r.at("time").str();
    a.last = epoch(a.last_time);
    if (event == "stage.start") {
        a.stage = r.at("stage").str();
        a.activity = a.last;
        a.stages.push_back({a.stage, "running", a.last, -1});
    } else if (event == "stage.end") {
        const auto& name = r.at("stage").str();
        a.activity = a.last;
        for (auto it = a.stages.rbegin(); it != a.stages.rend(); ++it)
            if (it->name == name && it->seconds < 0) {
                it->seconds = a.last - it->start;
                it->status = r.at("status").str();
                break;
            }
        if (a.stage == name) a.stage.clear();
    } else if (event == "progress") {
        const auto& name = r.at("stage").str();
        const auto done = r.at("done").size_value();
        if (!a.has_progress || a.progress_stage != name || done < a.done) {
            a.first_done = done;
            a.first_progress_time = a.last;
        }
        a.has_progress = true;
        a.progress_stage = name;
        a.done = done;
        a.total = r.at("total").size_value();
        a.progress_time = a.activity = a.last;
        if (r.has("residual")) {
            a.has_residual = true;
            a.residual = r.at("residual").is_null() ? std::nan("") : r.at("residual").number();
        }
        a.active.erase("stall");
    } else if (event == "heartbeat") {
        a.heartbeat = r;
        a.peak_rss = std::max(a.peak_rss, member(r, "rss_bytes", 0));
        a.min_disk = std::min(a.min_disk, member(r, "disk_free_bytes", UINT64_MAX));
        a.min_memory = std::min(a.min_memory, member(r, "memory_available_bytes", UINT64_MAX));
        if (r.has("gpus"))
            for (const auto& g : r.at("gpus").array()) a.peak_gpu = std::max(a.peak_gpu, g.at("utilization").number());
    } else if (event == "warning") {
        const auto& kind = r.at("kind").str();
        ++a.warnings[kind];
        a.active.insert(kind);
        a.last_warning = Object{{"kind", text(kind)}, {"message", r.at("message")}, {"time", r.at("time")}};
    } else if (event == "recovered") {
        a.active.erase(r.at("kind").str());
    } else if (event == "log") {
        const auto lvl = std::string(level_name(record_level(r)));
        ++a.log_counts[lvl];
    } else if (event == "error") {
        if (a.error.empty()) {
            a.error = r.at("message").str();
            if (r.has("class") && r.at("class").is_string()) a.error_class = r.at("class").str();
        }
        if (h.first_error.is_null())
            h.first_error = Json(Object{{"attempt", whole(number)}, {"message", text(a.error)}});
    } else if (event == "run.end") {
        a.ended = true;
        a.status = r.at("status").str();
        a.result = r.at("result").str();
        a.exit_code = r.at("exit_code").integer();
        a.seconds = r.at("seconds").number();
    }
}

History read(const Path& log) {
    std::ifstream in(log);
    if (!in) throw std::runtime_error("cannot read event log " + log.string());
    History h;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        try {
            if (in.eof()) throw std::invalid_argument("unterminated");
            const auto record = parse_json(line);
            if (record.at("v").integer() != 1) throw std::invalid_argument("version");
            feed(h, record);
        } catch (const std::exception&) {
            ++h.skipped;
        }
    }
    if (h.attempts.empty()) throw std::runtime_error("event log has no complete record: " + log.string());
    return h;
}

// The process identity is checked on its own host only. Elsewhere the
// age of the last record decides.
std::string state(const Attempt& a, double at) {
    if (a.crashed) return "crashed";
    if (a.ended) {
        if (a.status == "ok") return a.result == "PAUSED" ? "paused" : "ok";
        if (a.status == "incomplete" && a.exit_code == 3 && a.result == "PAUSED") return "paused";
        return a.status == "signal" ? "interrupted" : a.status == "error" ? "error" : "incomplete";
    }
    char host[256]{};
    const bool local = gethostname(host, sizeof host - 1) == 0 && a.host == host && a.pid;
    if (local) {
        if (::kill(static_cast<pid_t>(a.pid), 0) != 0 && errno == ESRCH) return "lost";
    } else if (a.watchdog == "off") {
        return "unknown";
    } else if (at - a.last > std::max(3 * a.heartbeat_seconds, 120.0)) {
        return "lost";
    }
    return a.active.empty() ? "running" : "warning";
}

Json stages(const Attempt& a, double at, bool open) {
    Json::List list;
    for (const auto& s : a.stages)
        list.emplace_back(Object{{"stage", text(s.name)},
                                 {"status", text(s.seconds < 0 && !open ? "interrupted" : s.status)},
                                 {"seconds", secs(s.seconds < 0 ? (open ? at : a.last) - s.start : s.seconds)}});
    return Json(std::move(list));
}

Object progress(const Attempt& a) {
    Object p{{"stage", text(a.progress_stage)}, {"done", whole(a.done)}, {"total", whole(a.total)}};
    if (a.has_residual) p["residual"] = real(a.residual);
    return p;
}

std::string clock(double seconds) {
    const auto s = static_cast<std::uint64_t>(std::max(0.0, seconds));
    char out[32];
    std::snprintf(out, sizeof out, "%02llu:%02llu:%02llu", static_cast<unsigned long long>(s / 3600),
                  static_cast<unsigned long long>(s / 60 % 60), static_cast<unsigned long long>(s % 60));
    return out;
}

std::string bytes(double n) {
    const char* units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    int u = 0;
    for (; n >= 1024 && u < 4; ++u) n /= 1024;
    char out[32];
    std::snprintf(out, sizeof out, "%.1f %s", n, units[u]);
    return out;
}

std::string render_record_text(const Json& r) {
    const std::string ts = r.has("time") && r.at("time").is_string() ? r.at("time").str() : "0000-00-00T00:00:00.000Z";
    const Level lvl = record_level(r);
    const std::string& ev = r.at("event").str();
    std::string comp = ev;
    if (r.has("component") && r.at("component").is_string() && !r.at("component").str().empty())
        comp = r.at("component").str();
    else if (r.has("stage") && r.at("stage").is_string() && !r.at("stage").str().empty())
        comp = r.at("stage").str();

    std::ostringstream out;
    out << ts << " [" << level_name(lvl) << "] [a" << r.at("attempt").size_value() << "] [" << comp << "] ";
    if (ev == "log") {
        out << (r.has("message") && r.at("message").is_string() ? r.at("message").str() : "");
        if (r.has("fields") && r.at("fields").is_object()) out << ' ' << r.at("fields").dump();
    } else if (ev == "run.start") {
        out << "run.start command=" << r.at("command").str() << " pid=" << r.at("pid").size_value()
            << " host=" << r.at("host").str() << " output=" << r.at("output").str();
        if (r.has("log_level") && r.at("log_level").is_string()) out << " log_level=" << r.at("log_level").str();
        if (r.has("argv") && r.at("argv").is_array()) out << " argv=" << r.at("argv").dump();
    } else if (ev == "run.end") {
        out << "run.end status=" << r.at("status").str() << " exit_code=" << r.at("exit_code").integer();
        if (r.has("result") && r.at("result").is_string() && !r.at("result").str().empty())
            out << " result=" << r.at("result").str();
        if (r.has("seconds") && r.at("seconds").is_number()) out << " seconds=" << r.at("seconds").dump();
    } else if (ev == "stage.start") {
        out << "stage.start stage=" << r.at("stage").str();
    } else if (ev == "stage.end") {
        out << "stage.end stage=" << r.at("stage").str() << " status=" << r.at("status").str();
    } else if (ev == "progress") {
        out << "progress " << r.at("done").size_value();
        if (r.at("total").size_value()) out << '/' << r.at("total").size_value();
        if (r.has("residual")) {
            out << " residual=" << (r.at("residual").is_null() ? std::string("nonfinite") : r.at("residual").dump());
        }
    } else if (ev == "warning") {
        out << "warning[" << r.at("kind").str() << "] " << r.at("message").str()
            << " action=" << r.at("action").str();
    } else if (ev == "recovered") {
        out << "recovered[" << r.at("kind").str() << "]";
    } else if (ev == "error") {
        if (r.has("class") && r.at("class").is_string()) out << r.at("class").str() << " error: ";
        else out << "error: ";
        out << r.at("message").str();
    } else if (ev == "crash") {
        out << "crash signal=" << r.at("signal").integer();
    } else if (ev == "heartbeat") {
        out << "heartbeat progress_age_s=" << r.at("progress_age_s").dump();
        if (r.has("rss_bytes") && r.at("rss_bytes").is_number())
            out << " rss=" << bytes(r.at("rss_bytes").number());
        if (r.has("disk_free_bytes") && r.at("disk_free_bytes").is_number())
            out << " disk_free=" << bytes(r.at("disk_free_bytes").number());
    } else {
        out << ev;
    }
    return out.str();
}
}  // namespace

std::string snapshot(const Path& log) {
    const auto h = read(log);
    const auto& a = h.attempts.rbegin()->second;
    const double at = now();
    const auto current = state(a, at);
    const bool open = current == "running" || current == "warning" || current == "unknown";
    Object o{{"schema", text("sprezzatura-monitor-v1")},
             {"log", text(log.string())},
             {"state", text(current)},
             {"run_id", text(h.run_id)},
             {"attempt", whole(a.number)},
             {"command", text(a.command)},
             {"host", text(a.host)},
             {"pid", whole(a.pid)},
             {"started", text(a.start_time)},
             {"last_record", text(a.last_time)},
             {"elapsed_s", secs((open ? at : a.last) - a.start)},
             {"stage", a.stage.empty() ? Json{} : text(a.stage)},
             {"stages", stages(a, at, open)},
             {"warnings", whole([&] {
                  std::uint64_t n = 0;
                  for (const auto& [kind, count] : a.warnings) n += count;
                  return n;
              }())},
             {"skipped_lines", whole(h.skipped)}};
    Json::List active;
    for (const auto& kind : a.active) active.push_back(text(kind));
    o["active_warnings"] = Json(std::move(active));
    if (!a.last_warning.empty()) o["last_warning"] = Json(a.last_warning);
    if (open) o["progress_age_s"] = secs(at - a.activity);
    if (a.has_progress) {
        auto p = progress(a);
        if (a.total) p["fraction"] = real(static_cast<double>(a.done) / static_cast<double>(a.total));
        if (open && a.total > a.done && a.done > a.first_done && a.progress_time > a.first_progress_time)
            p["eta_s"] = secs(static_cast<double>(a.total - a.done) * (a.progress_time - a.first_progress_time) /
                              static_cast<double>(a.done - a.first_done));
        o["progress"] = Json(std::move(p));
    }
    if (a.heartbeat.is_object()) {
        Object r;
        for (const char* key : {"rss_bytes", "memory_total_bytes", "memory_available_bytes", "disk_total_bytes",
                                "disk_free_bytes", "gpus"})
            if (a.heartbeat.has(key)) r[key] = a.heartbeat.at(key);
        o["resources"] = Json(std::move(r));
    }
    if (!a.error.empty()) o["error"] = text(a.error);
    if (!a.error_class.empty()) o["error_class"] = text(a.error_class);
    if (a.crashed) o["signal"] = whole(static_cast<std::uint64_t>(a.signal));
    if (a.ended) {
        o["exit_code"] = whole(static_cast<std::uint64_t>(a.exit_code));
        o["result"] = text(a.result);
    }
    return Json(std::move(o)).dump();
}

int exit_code(const std::string& snapshot_json) {
    const auto s = parse_json(snapshot_json).at("state").str();
    if (s == "ok" || s == "running" || s == "unknown") return 0;
    if (s == "paused") return 3;
    return s == "warning" ? 5 : 6;
}

std::string describe(const std::string& snapshot_json) {
    const auto s = parse_json(snapshot_json);
    std::ostringstream out;
    out << s.at("last_record").str().substr(11, 8) << "Z " << s.at("state").str() << " attempt "
        << s.at("attempt").size_value() << " elapsed " << clock(s.at("elapsed_s").number());
    if (!s.at("stage").is_null()) out << " stage " << s.at("stage").str();
    if (s.has("progress")) {
        const auto& p = s.at("progress");
        out << ' ' << p.at("stage").str() << ' ' << p.at("done").size_value();
        if (p.at("total").size_value()) out << '/' << p.at("total").size_value();
        if (p.has("fraction")) {
            char pct[16];
            std::snprintf(pct, sizeof pct, " %.1f%%", 100 * p.at("fraction").number());
            out << pct;
        }
        if (p.has("eta_s")) out << " eta " << clock(p.at("eta_s").number());
        if (p.has("residual")) {
            if (p.at("residual").is_null()) out << " residual nonfinite";
            else {
                char r[32];
                std::snprintf(r, sizeof r, " residual %.3e", p.at("residual").number());
                out << r;
            }
        }
    }
    if (s.has("progress_age_s")) out << " idle " << clock(s.at("progress_age_s").number());
    if (s.has("resources")) {
        const auto& r = s.at("resources");
        if (r.has("rss_bytes")) out << " rss " << bytes(r.at("rss_bytes").number());
        if (r.has("disk_free_bytes")) out << " disk free " << bytes(r.at("disk_free_bytes").number());
        if (r.has("gpus"))
            for (const auto& g : r.at("gpus").array()) {
                char u[32];
                std::snprintf(u, sizeof u, " gpu%llu %.0f%%", static_cast<unsigned long long>(g.at("index").size_value()),
                              100 * g.at("utilization").number());
                out << u;
            }
    }
    for (const auto& kind : s.at("active_warnings").array()) out << " WARNING " << kind.str();
    if (s.has("signal")) out << " SIGNAL " << s.at("signal").size_value();
    if (s.has("error_class")) out << " ERROR[" << s.at("error_class").str() << "]";
    if (s.has("error")) out << (s.has("error_class") ? " " : " ERROR ") << s.at("error").str();
    return out.str();
}

std::string report(const Path& log) {
    const auto h = read(log);
    const double at = now();
    Json::List attempts;
    double total = 0;
    std::map<std::string, std::uint64_t> warnings;
    std::map<std::string, std::uint64_t> total_logs;
    for (const auto& [number, a] : h.attempts) {
        const auto current = state(a, at);
        const bool open = current == "running" || current == "warning" || current == "unknown";
        const double seconds = (open ? at : a.last) - a.start;
        total += seconds;
        Object kinds;
        for (const auto& [kind, count] : a.warnings) {
            kinds[kind] = whole(count);
            warnings[kind] += count;
        }
        Object o{{"attempt", whole(number)}, {"command", text(a.command)}, {"host", text(a.host)},
                 {"started", text(a.start_time)}, {"last_record", text(a.last_time)},
                 {"seconds", secs(seconds)}, {"state", text(current)},
                 {"stages", stages(a, at, open)}, {"warnings", Json(std::move(kinds))}};
        if (!a.log_counts.empty()) {
            Object lc;
            for (const auto& [lvl, count] : a.log_counts) {
                lc[lvl] = whole(count);
                total_logs[lvl] += count;
            }
            o["log_counts"] = Json(std::move(lc));
        }
        if (a.ended) {
            o["exit_code"] = whole(static_cast<std::uint64_t>(a.exit_code));
            o["result"] = text(a.result);
        }
        if (!a.error.empty()) o["error"] = text(a.error);
        if (!a.error_class.empty()) o["error_class"] = text(a.error_class);
        if (a.crashed) o["signal"] = whole(static_cast<std::uint64_t>(a.signal));
        if (a.has_progress) o["last_progress"] = Json(progress(a));
        if (a.peak_rss) o["peak_rss_bytes"] = whole(a.peak_rss);
        if (a.min_disk != UINT64_MAX) o["min_disk_free_bytes"] = whole(a.min_disk);
        if (a.min_memory != UINT64_MAX) o["min_memory_available_bytes"] = whole(a.min_memory);
        if (a.peak_gpu >= 0) o["peak_gpu_utilization"] = real(a.peak_gpu);
        attempts.emplace_back(std::move(o));
    }
    Object totals;
    for (const auto& [kind, count] : warnings) totals[kind] = whole(count);
    Object o{{"schema", text("sprezzatura-report-v1")}, {"log", text(log.string())}, {"run_id", text(h.run_id)},
             {"state", attempts.back().at("state")}, {"attempts", Json(std::move(attempts))},
             {"total_seconds", secs(total)}, {"warnings", Json(std::move(totals))},
             {"first_error", h.first_error}, {"skipped_lines", whole(h.skipped)}};
    if (!total_logs.empty()) {
        Object lc;
        for (const auto& [lvl, count] : total_logs) lc[lvl] = whole(count);
        o["log_counts"] = Json(std::move(lc));
    }
    return Json(std::move(o)).dump();
}

std::string format_logs(const Path& log, const LogFilter& filter) {
    const auto h = read(log);
    const std::uint64_t target_attempt = filter.attempt.has_value()
                                             ? *filter.attempt
                                             : h.attempts.rbegin()->first;
    std::ifstream in(log);
    if (!in) throw std::runtime_error("cannot read event log " + log.string());
    std::ostringstream out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || in.eof()) continue;
        Json r;
        try {
            r = parse_json(line);
            if (r.at("v").integer() != 1) continue;
        } catch (const std::exception&) {
            continue;
        }
        const auto attempt = r.at("attempt").size_value();
        if (target_attempt != 0 && attempt != target_attempt) continue;
        const auto& ev = r.at("event").str();
        if (!filter.json && !filter.include_heartbeats && ev == "heartbeat") continue;
        const Level lvl = record_level(r);
        if (static_cast<int>(lvl) < static_cast<int>(filter.min_level)) continue;
        if (!filter.stage.empty()) {
            const std::string st = r.has("stage") && r.at("stage").is_string() ? r.at("stage").str() : std::string();
            if (st != filter.stage) continue;
        }
        if (!filter.component.empty()) {
            std::string comp = ev;
            if (r.has("component") && r.at("component").is_string() && !r.at("component").str().empty())
                comp = r.at("component").str();
            else if (r.has("stage") && r.at("stage").is_string() && !r.at("stage").str().empty())
                comp = r.at("stage").str();
            if (!comp.starts_with(filter.component)) continue;
        }
        if (filter.json) out << line << '\n';
        else out << render_record_text(r) << '\n';
    }
    return out.str();
}

}  // namespace wf::flow::events
