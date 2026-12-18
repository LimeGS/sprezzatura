#pragma once

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <exception>
#include <string_view>
#include <thread>
#include <vector>

namespace wf::detail {
// One bounded team per active solve or CT tile. No background pool survives
// a call into the shared library. The caller participates as lane zero.
class FieldTeam {
    struct alignas(64) Lane {
        std::atomic<unsigned> done{0};
        std::exception_ptr error;
    };
    static constexpr unsigned limit = 16;
    Lane lanes[limit];
    std::atomic<unsigned> epoch{0};
    unsigned width = 1;
    bool stopping = false;
    void* context = nullptr;
    void (*work)(void*, unsigned) = nullptr;
    std::vector<std::jthread> threads;

    static unsigned wait_change(std::atomic<unsigned>& value, unsigned old) {
        for (unsigned k = 0; k < 4096; ++k) {
            const auto now = value.load(std::memory_order_acquire);
            if (now != old) return now;
        }
        value.wait(old);
        return value.load();
    }
    void execute(unsigned id) noexcept {
        try { work(context, id); }
        catch (...) { lanes[id].error = std::current_exception(); }
    }
    void stop() {
        stopping = true;
        ++epoch;
        epoch.notify_all();
        threads.clear();
    }
public:
    explicit FieldTeam(std::size_t nodes) {
        unsigned cap = std::min(4u, std::thread::hardware_concurrency());
        if (const auto* raw = std::getenv("WF_FIELD_THREADS")) {
            const auto end = raw + std::string_view(raw).size();
            unsigned requested{};
            const auto [p, ec] = std::from_chars(raw, end, requested);
            if (ec == std::errc{} && p == end && requested && requested <= limit) cap = requested;
        }
        width = std::max(1u, std::min(cap, static_cast<unsigned>(std::min<std::size_t>(limit,nodes/12000))));
        try {
            for (unsigned i=1; i<width; ++i) threads.emplace_back([this,i] {
                unsigned seen = 0;
                while (true) {
                    seen = wait_change(epoch, seen);
                    if (stopping) return;
                    execute(i);
                    lanes[i].done.store(seen, std::memory_order_release);
                    lanes[i].done.notify_one();
                }
            });
        } catch (...) { stop(); throw; }
    }
    ~FieldTeam() { stop(); }

    template<class F> void run(std::size_t count, F fn) {
        if (width == 1 || count < width) { fn(0,count); return; }
        auto task = [&](unsigned i) { fn(count*i/width, count*(i+1)/width); };
        context = &task;
        work = [](void* ptr, unsigned i) { (*static_cast<decltype(task)*>(ptr))(i); };
        const unsigned previous = epoch.fetch_add(1);
        epoch.notify_all();
        execute(0);
        for (unsigned i=1; i<width; ++i) wait_change(lanes[i].done, previous);
        for (unsigned i=0; i<width; ++i)
            if (lanes[i].error) std::rethrow_exception(lanes[i].error);
    }
};
} // namespace wf::detail
