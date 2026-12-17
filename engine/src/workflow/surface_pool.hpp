#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace wf::flow::detail {

inline bool surface_address_constrained() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    struct rlimit limit{};
    return getrlimit(RLIMIT_AS, &limit) != 0 ||
           (limit.rlim_cur != RLIM_INFINITY && limit.rlim_cur <= static_cast<rlim_t>(512ULL << 20));
#else
    return false;
#endif
}

inline std::size_t surface_max_threads(std::size_t cap = 16) noexcept {
    if (surface_address_constrained()) return 1;
    return std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, std::max<std::size_t>(1, cap));
}

inline std::size_t surface_threads(std::size_t work_items, std::size_t min_grain) {
    if (min_grain == 0 || work_items < 2 * min_grain) return 1;
    const std::size_t hw = surface_max_threads(16);
    return std::clamp<std::size_t>(work_items / min_grain, 1, hw);
}

template <class Fn>
void parallel_chunks(std::size_t count, std::size_t min_grain, Fn&& fn) {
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
            try {
                if (begin < end) fn(tid, nt, begin, end);
            } catch (...) {
                errors[tid] = std::current_exception();
            }
        });
    }
    try {
        const std::size_t end0 = count / nt;
        if (end0 > 0) fn(std::size_t{0}, nt, std::size_t{0}, end0);
    } catch (...) {
        errors[0] = std::current_exception();
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    for (const auto& ep : errors) {
        if (ep) std::rethrow_exception(ep);
    }
}

// Scoped worker pool with zero global/static background threads (fork/dlclose safe).
class ScopedPool {
public:
    explicit ScopedPool(std::size_t max_threads = 16)
        : nt_(surface_max_threads(max_threads)),
          errors_(nt_) {
        if (nt_ <= 1) return;
        workers_.reserve(nt_ - 1);
        try {
            for (std::size_t tid = 1; tid < nt_; ++tid) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(mtx_);
                quit_ = true;
                ++epoch_;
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
        {
            std::lock_guard<std::mutex> lock(mtx_);
            quit_ = true;
            ++epoch_;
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
        if (active <= 1 || nt_ <= 1) {
            fn(std::size_t{0}, std::size_t{1});
            return;
        }
        std::fill(errors_.begin(), errors_.end(), nullptr);
        {
            std::lock_guard<std::mutex> lock(mtx_);
            active_ = active;
            remaining_ = nt_ - 1;
            task_ = [&](std::size_t tid, std::size_t ac) {
                if (tid < ac) fn(tid, ac);
            };
            ++epoch_;
        }
        cv_task_.notify_all();
        try {
            fn(std::size_t{0}, active);
        } catch (...) {
            errors_[0] = std::current_exception();
        }
        {
            std::unique_lock<std::mutex> lock(mtx_);
            cv_done_.wait(lock, [this]() { return remaining_ == 0; });
            task_ = {};
        }
        for (const auto& ep : errors_) {
            if (ep) std::rethrow_exception(ep);
        }
    }

private:
    void worker_loop(std::size_t tid) {
        std::size_t seen_epoch = 0;
        while (true) {
            std::function<void(std::size_t, std::size_t)> fn;
            std::size_t active = 1;
            {
                std::unique_lock<std::mutex> lock(mtx_);
                cv_task_.wait(lock, [&]() { return quit_ || epoch_ != seen_epoch; });
                if (quit_) return;
                seen_epoch = epoch_;
                fn = task_;
                active = active_;
            }
            if (fn && tid < active) {
                try {
                    fn(tid, active);
                } catch (...) {
                    errors_[tid] = std::current_exception();
                }
            }
            std::lock_guard<std::mutex> lock(mtx_);
            if (--remaining_ == 0) cv_done_.notify_one();
        }
    }

    std::size_t nt_ = 1;
    std::vector<std::exception_ptr> errors_;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_task_;
    std::condition_variable cv_done_;
    std::function<void(std::size_t, std::size_t)> task_;
    std::size_t epoch_ = 0;
    std::size_t active_ = 1;
    std::size_t remaining_ = 0;
    bool quit_ = false;
};

} // namespace wf::flow::detail
