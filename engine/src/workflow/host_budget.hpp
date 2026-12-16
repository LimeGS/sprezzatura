#pragma once
// Advisory stream budgets. Keep explicit recipe choices and numerical profiles intact.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

namespace wf::flow::host {
struct Budget {
    std::size_t threads = std::max(1u, std::thread::hardware_concurrency());
    std::uint64_t available = std::numeric_limits<std::uint64_t>::max();

    void limit(const std::filesystem::path& dir) {
        std::uint64_t quota = 0, period = 0, bytes = 0, current = 0;
        if (std::ifstream(dir/"cpu.max") >> quota >> period && period)
            threads = std::min<std::uint64_t>(threads, std::max<std::uint64_t>(1,quota/period));
        for (const char* name : {"memory.max", "memory.high"}) {
            if (std::ifstream(dir/name) >> bytes && std::ifstream(dir/"memory.current") >> current)
                available = std::min(available, bytes > current ? bytes-current : 0);
        }
    }
    // Bound speculative CT buffers to an eighth of current headroom.
    // The active numerical batch is never split to fit this allowance.
    std::size_t depth(std::size_t bytes, std::size_t workers) const {
        if (!bytes || available == std::numeric_limits<std::uint64_t>::max()) return 1;
        return std::clamp<std::uint64_t>(available/8/bytes,1,2*workers+1);
    }
};

// A pressure signal cuts speculation immediately. Require two consecutive
// samples with headroom before adding one batch. Never resize model batches.
struct Lookahead {
    std::size_t depth;
    std::size_t peak;
    unsigned growth = 0;
    std::size_t changes = 0;
    explicit Lookahead(std::size_t initial):depth(initial),peak(initial) {}
    void sample(std::size_t ceiling) {
        const auto before=depth;
        if (ceiling<=depth) {
            depth=std::max<std::size_t>(1,ceiling);
            growth=0;
        } else if (++growth==2) {
            ++depth;
            growth=0;
        }
        peak=std::max(peak,depth);
        if (before!=depth) ++changes;
    }
};

inline Budget inspect() {
    Budget b;
#ifdef __linux__
    cpu_set_t mask;
    if (sched_getaffinity(0,sizeof mask,&mask)==0)
        b.threads = static_cast<std::size_t>(std::max(1, CPU_COUNT(&mask)));
    std::ifstream info("/proc/meminfo");
    std::string line;
    while (std::getline(info,line)) {
        std::istringstream row(line);
        std::string key;
        std::uint64_t kib = 0;
        if (row >> key >> kib && key=="MemAvailable:") b.available = kib*1024;
    }
    const std::filesystem::path root("/sys/fs/cgroup");
    b.limit(root);
    std::ifstream groups("/proc/self/cgroup");
    while (std::getline(groups,line)) {
        if (!line.starts_with("0::/")) continue;
        auto relative = std::filesystem::path(line.substr(3)).lexically_normal().relative_path();
        for (; !relative.empty(); relative=relative.parent_path()) b.limit(root/relative);
    }
#endif
    return b;
}
} // namespace wf::flow::host
