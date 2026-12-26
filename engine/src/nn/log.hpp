#pragma once
// Standardized UTC-timestamped, leveled logging for the standalone model worker (sprezzatura-nn).
// Format: "YYYY-MM-DDTHH:MM:SS.mmmZ [LEVEL] [component] message\n"
// Parsed automatically by the parent workflow's subprocess log bridge into <output>.events.jsonl.

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <string>
#include <string_view>
#include <unistd.h>

namespace wf::nn {

enum class LogLevel : int {
    debug = 10,
    info = 20,
    warn = 30,
    error = 40,
    critical = 50,
    off = 100
};

inline std::string_view log_level_name(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::debug: return "DEBUG";
        case LogLevel::info: return "INFO";
        case LogLevel::warn: return "WARN";
        case LogLevel::error: return "ERROR";
        case LogLevel::critical: return "CRITICAL";
        case LogLevel::off: return "OFF";
    }
    return "INFO";
}

inline LogLevel configured_log_level() noexcept {
    static const LogLevel cached = []() noexcept {
        const char* env = std::getenv("SPREZZATURA_LOG_LEVEL");
        if (!env || !*env) return LogLevel::info;
        std::string upper;
        for (const char* p = env; *p; ++p)
            upper += static_cast<char>(std::toupper(static_cast<unsigned char>(*p)));
        if (upper == "DEBUG") return LogLevel::debug;
        if (upper == "INFO") return LogLevel::info;
        if (upper == "WARN" || upper == "WARNING") return LogLevel::warn;
        if (upper == "ERROR") return LogLevel::error;
        if (upper == "CRITICAL" || upper == "FATAL") return LogLevel::critical;
        if (upper == "OFF" || upper == "NONE") return LogLevel::off;
        return LogLevel::info;
    }();
    return cached;
}

inline void log_msg(LogLevel level, std::string_view component, std::string_view message) noexcept {
    if (level == LogLevel::off) return;
    if (static_cast<int>(level) < static_cast<int>(configured_log_level())) return;
    try {
        const auto now = std::chrono::system_clock::now();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
        const std::time_t whole = static_cast<std::time_t>(ms / 1000);
        int frac = static_cast<int>(ms % 1000);
        if (frac < 0) frac += 1000;
        std::tm utc{};
        gmtime_r(&whole, &utc);
        char ts[96];
        std::snprintf(ts, sizeof ts, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                      utc.tm_year + 1900, utc.tm_mon + 1, utc.tm_mday,
                      utc.tm_hour, utc.tm_min, utc.tm_sec, frac);
        std::string line;
        line.reserve(96 + component.size() + message.size() + 16);
        line += ts;
        line += " [";
        line += log_level_name(level);
        line += "] [";
        line += component;
        line += "] ";
        for (char c : message) {
            if (c == '\r') continue;
            if (c == '\n') line += "\\n";
            else line += c;
        }
        line.push_back('\n');
        static std::mutex mu;
        std::lock_guard lock(mu);
        std::size_t off = 0;
        while (off < line.size()) {
            const ssize_t n = ::write(STDERR_FILENO, line.data() + off, line.size() - off);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            off += static_cast<std::size_t>(n);
        }
    } catch (...) {
    }
}

}  // namespace wf::nn
