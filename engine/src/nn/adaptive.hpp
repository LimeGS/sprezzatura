#pragma once
#include "log.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>

namespace wf::nn {
// Precision capability probes catch runtime_error. An allocation failure must
// instead reach the batch controller so the retry retains the same arithmetic.
struct DeviceExhausted : std::bad_alloc {
    const char* what() const noexcept override { return "CUDA device memory exhausted"; }
};

struct MemorySample {
    std::size_t available, total, cached = 0, peak_growth = 0;
    std::size_t usable() const { return available + std::min(cached,total-available); }
};
#ifdef WF_NN_CUDA
MemorySample device_memory();
#else
inline MemorySample device_memory() { throw std::runtime_error("CUDA telemetry unavailable"); }
#endif

inline bool adaptive(const std::string& device) {
    const char* mode = std::getenv("SPREZZATURA_NN_ADAPTIVE");
    if (!mode || std::string(mode) == "0") return false;
    if (std::string(mode) != "1") throw std::invalid_argument("SPREZZATURA_NN_ADAPTIVE expects 0 or 1");
    return device.starts_with("cuda:");
}

// One controller per resident worker and padded geometry. Ignore short
// tails and the first sample after a resize (algorithm selection).
struct BatchControl {
    std::size_t target = 1, best = 1, samples = 0, cooldown = 0, unit = 0;
    double seconds = 0, best_rate = 0;
    void resize(std::size_t next) {
        target = next;
        samples = 0;
        seconds = 0;
    }
    void backoff(std::size_t next) {
        resize(next);
        best = next;
        best_rate = 0;
        cooldown = 12;
    }
    std::size_t admit(MemorySample m, std::size_t remaining) {
        const auto reserve = m.total/10;
        if (unit && target > 1 && (m.usable() <= reserve || (m.usable()-reserve)/unit < target))
            backoff(std::max<std::size_t>(1, (m.usable() > reserve ? m.usable()-reserve : 0)/unit));
        return std::min(target,remaining);
    }
    void observe(std::size_t n, double elapsed, std::size_t limit, MemorySample before, MemorySample after) {
        if (after.peak_growth)
            unit = std::max(unit,after.peak_growth/n);
        else if (before.available > after.available)
            unit = std::max(unit, (before.available-after.available)/n);
        if (n != target || elapsed <= 0 || ++samples == 1) return;
        seconds += elapsed;
        if (samples < 4) return;
        const double rate = 3.0*static_cast<double>(n)/seconds;
        samples = 1;
        seconds = 0;
        if (cooldown) { --cooldown; return; }
        if (n != best && rate < best_rate*1.02) {
            resize(best);
            cooldown = 12;
            return;
        }
        best = n;
        best_rate = rate;
        const auto next = std::min(limit,2*n);
        if (next > n && after.usable() > after.total/10 && unit &&
            (after.usable()-after.total/10)/unit >= next) resize(next);
    }
    template<class Run, class Probe>
    void process(std::size_t count, std::size_t limit, Run run, Probe probe) {
        for (std::size_t offset = 0; offset < count;) {
            const auto before = probe();
            const auto n = admit(before,count-offset);
            const auto start = std::chrono::steady_clock::now();
            try {
                run(offset,n);
            } catch (const DeviceExhausted&) {
                if (n == 1) throw;
                backoff(n/2);
                log_msg(LogLevel::warn, "nn.adaptive",
                        "sprezzatura-nn: VRAM exhausted, retry batch " + std::to_string(target));
                continue;
            }
            const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            observe(n,elapsed,limit,before,probe());
            if (target != n && n == count-offset && n > 1)
                log_msg(LogLevel::info, "nn.adaptive",
                        "sprezzatura-nn: batch " + std::to_string(n) + ", next target " + std::to_string(target) +
                        ", available " + std::to_string(before.available) + " bytes");
            offset += n;
        }
    }
};
} // namespace wf::nn
