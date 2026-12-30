#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace wf::flow::detail {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline bool surface_address_constrained() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    struct rlimit limit{};
    return getrlimit(RLIMIT_AS, &limit) != 0 ||
           (limit.rlim_cur != RLIM_INFINITY && limit.rlim_cur <= static_cast<rlim_t>(512ULL << 20));
#else
    return false;
#endif
}

inline std::size_t surface_thread_cap() noexcept {
    if (surface_address_constrained()) return 1;
    if (const char* env = std::getenv("WF_SURFACE_THREADS")) {
        if (std::isdigit(static_cast<unsigned char>(*env))) {
            errno = 0;
            char* end_p = nullptr;
            const unsigned long long v = std::strtoull(env, &end_p, 10);
            if (errno == 0 && end_p && *end_p == '\0' && v >= 1ULL) {
                return static_cast<std::size_t>(std::min<unsigned long long>(v, 128ULL));
            }
        }
    }
    return std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 64);
}

inline std::size_t surface_max_threads(std::size_t cap = 0) noexcept {
    const std::size_t base = surface_thread_cap();
    return (cap == 0) ? base : std::min<std::size_t>(base, std::max<std::size_t>(1, cap));
}

inline std::size_t surface_threads(std::size_t work_items, std::size_t min_grain) {
    if (min_grain == 0 || work_items < 2 * min_grain) return 1;
    const std::size_t hw = surface_max_threads();
    return std::clamp<std::size_t>(work_items / min_grain, 1, hw);
}

inline thread_local bool g_in_parallel_chunks = false;

struct ScopedParallelGuard {
    bool prev;
    ScopedParallelGuard() noexcept : prev(g_in_parallel_chunks) { g_in_parallel_chunks = true; }
    ~ScopedParallelGuard() noexcept { g_in_parallel_chunks = prev; }
    ScopedParallelGuard(const ScopedParallelGuard&) = delete;
    ScopedParallelGuard& operator=(const ScopedParallelGuard&) = delete;
};

template <class Fn>
void parallel_chunks(std::size_t count, std::size_t min_grain, Fn&& fn) {
    if (g_in_parallel_chunks) {
        if (count > 0) fn(std::size_t{0}, std::size_t{1}, std::size_t{0}, count);
        return;
    }
    const std::size_t nt = surface_threads(count, min_grain);
    if (nt <= 1) {
        if (count > 0) fn(std::size_t{0}, std::size_t{1}, std::size_t{0}, count);
        return;
    }
    std::vector<std::exception_ptr> errors(nt);
    std::vector<std::thread> workers;
    workers.reserve(nt - 1);
    struct ThreadJoinGuard {
        std::vector<std::thread>& ws;
        explicit ThreadJoinGuard(std::vector<std::thread>& v) noexcept : ws(v) {}
        ThreadJoinGuard(const ThreadJoinGuard&) = delete;
        ThreadJoinGuard& operator=(const ThreadJoinGuard&) = delete;
        ~ThreadJoinGuard() {
            for (auto& w : ws) {
                if (w.joinable()) w.join();
            }
        }
    } join_guard(workers);
    for (std::size_t tid = 1; tid < nt; ++tid) {
        const std::size_t begin = (count * tid) / nt;
        const std::size_t end = (count * (tid + 1)) / nt;
        workers.emplace_back([&, tid, begin, end]() {
            ScopedParallelGuard guard;
            try {
                if (begin < end) fn(tid, nt, begin, end);
            } catch (...) {
                errors[tid] = std::current_exception();
            }
        });
    }
    {
        ScopedParallelGuard guard;
        try {
            const std::size_t end0 = count / nt;
            if (end0 > 0) fn(std::size_t{0}, nt, std::size_t{0}, end0);
        } catch (...) {
            errors[0] = std::current_exception();
        }
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    for (const auto& ep : errors) {
        if (ep) std::rethrow_exception(ep);
    }
}

// Scoped worker pool with zero global/static background threads (fork/dlclose safe).
// Uses low-latency atomic generation + bounded spin-then-sleep barrier.
class ScopedPool {
public:
    explicit ScopedPool(std::size_t max_threads = 0)
        : nt_(surface_max_threads(max_threads)),
          errors_(nt_) {
        if (nt_ <= 1) return;
        workers_.reserve(nt_ - 1);
        try {
            for (std::size_t tid = 1; tid < nt_; ++tid) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        } catch (...) {
            quit_.store(true, std::memory_order_release);
            epoch_.fetch_add(1, std::memory_order_acq_rel);
            {
                std::lock_guard<std::mutex> lock(mtx_);
            }
            cv_task_.notify_all();
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
            throw;
        }
    }

    ScopedPool(const ScopedPool&) = delete;
    ScopedPool& operator=(const ScopedPool&) = delete;
    ScopedPool(ScopedPool&&) = delete;
    ScopedPool& operator=(ScopedPool&&) = delete;

    ~ScopedPool() {
        if (workers_.empty()) return;
        quit_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        {
            std::lock_guard<std::mutex> lock(mtx_);
        }
        cv_task_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    std::size_t size() const noexcept { return nt_; }

    template <class Fn>
    void run(std::size_t active_threads, Fn&& fn) {
        const std::size_t active = std::clamp<std::size_t>(active_threads, 1, nt_);
        if (active <= 1 || nt_ <= 1 || g_in_parallel_chunks) {
            fn(std::size_t{0}, std::size_t{1});
            return;
        }
        for (auto& ep : errors_) ep = nullptr;
        using FnType = std::remove_reference_t<Fn>;
        fn_ptr_ = const_cast<void*>(static_cast<const void*>(&fn));
        invoke_ = [](void* ptr, std::size_t tid, std::size_t ac) {
            (*static_cast<FnType*>(ptr))(tid, ac);
        };
        active_.store(active, std::memory_order_relaxed);
        remaining_.store(nt_ - 1, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lock(mtx_);
            cv_task_.notify_all();
        }
        {
            ScopedParallelGuard guard;
            try {
                fn(std::size_t{0}, active);
            } catch (...) {
                errors_[0] = std::current_exception();
            }
        }
        // Bounded spin wait for workers, then fall back to condvar if needed (lock-free fast path).
        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) > 0) {
            if (spins < 800) {
                cpu_relax();
                ++spins;
            } else {
                main_sleeping_.store(true, std::memory_order_seq_cst);
                if (remaining_.load(std::memory_order_seq_cst) > 0) {
                    std::unique_lock<std::mutex> lock(mtx_);
                    cv_done_.wait(lock, [this]() { return remaining_.load(std::memory_order_seq_cst) == 0; });
                }
                main_sleeping_.store(false, std::memory_order_relaxed);
                break;
            }
        }
        invoke_ = nullptr;
        fn_ptr_ = nullptr;
        for (const auto& ep : errors_) {
            if (ep) std::rethrow_exception(ep);
        }
    }

    template <class Fn>
    void parallel_chunks(std::size_t count, std::size_t min_grain, Fn&& fn) {
        if (count == 0) return;
        const std::size_t active =
            (min_grain == 0 || count < 2 * min_grain)
                ? 1
                : std::clamp<std::size_t>(count / min_grain, 1, nt_);
        if (active <= 1) {
            fn(std::size_t{0}, std::size_t{1}, std::size_t{0}, count);
            return;
        }
        run(active, [&](std::size_t tid, std::size_t ac) {
            const std::size_t beg = (count * tid) / ac;
            const std::size_t end = (count * (tid + 1)) / ac;
            if (beg < end) fn(tid, ac, beg, end);
        });
    }

private:
    void worker_loop(std::size_t tid) {
        std::size_t seen_epoch = 0;
        while (true) {
            int spins = 0;
            while (epoch_.load(std::memory_order_acquire) == seen_epoch) {
                if (spins < 800) {
                    cpu_relax();
                    ++spins;
                } else {
                    std::unique_lock<std::mutex> lock(mtx_);
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    cv_task_.wait(lock, [&]() {
                        return quit_.load(std::memory_order_seq_cst) ||
                               epoch_.load(std::memory_order_seq_cst) != seen_epoch;
                    });
                    sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                    break;
                }
            }
            if (quit_.load(std::memory_order_acquire)) return;
            seen_epoch = epoch_.load(std::memory_order_acquire);
            const std::size_t ac = active_.load(std::memory_order_relaxed);
            auto inv = invoke_;
            void* ptr = fn_ptr_;
            if (inv && tid < ac) {
                ScopedParallelGuard guard;
                try {
                    inv(ptr, tid, ac);
                } catch (...) {
                    errors_[tid] = std::current_exception();
                }
            }
            if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                if (main_sleeping_.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lock(mtx_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::size_t nt_ = 1;
    std::vector<std::exception_ptr> errors_;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_task_;
    std::condition_variable cv_done_;
    void (*invoke_)(void*, std::size_t, std::size_t) = nullptr;
    void* fn_ptr_ = nullptr;
    alignas(64) std::atomic<std::size_t> epoch_{0};
    alignas(64) std::atomic<std::size_t> active_{1};
    alignas(64) std::atomic<std::size_t> remaining_{0};
    alignas(64) std::atomic<std::size_t> sleeping_{0};
    alignas(64) std::atomic<bool> main_sleeping_{false};
    alignas(64) std::atomic<bool> quit_{false};
};

} // namespace wf::flow::detail
