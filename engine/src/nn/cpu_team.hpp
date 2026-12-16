#pragma once
// Synchronous, static partitioning. One team per calling thread keeps independent
// CPU sessions independent and does not hold on to tensors between operations.
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace wf::nn {

class CpuTeam {
    using Size = std::size_t;
    std::mutex mutex;
    std::condition_variable start, done;
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors;
    std::function<void(Size)> task;
    Size generation = 0, parts = 0, remaining = 0;
    bool stop = false;

    void invoke(Size i) noexcept {
        try { task(i); }
        catch (...) { errors[i] = std::current_exception(); }
    }
    void work(Size i) {
        std::unique_lock lock(mutex);
        Size seen = 0;
        for (;;) {
            start.wait(lock, [&] { return stop || generation != seen; });
            if (stop) return;
            seen = generation;
            if (i >= parts) continue;
            lock.unlock();
            invoke(i);
            lock.lock();
            if (--remaining == 0) done.notify_one();
        }
    }
    void join() noexcept {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        start.notify_all();
        for (auto& thread : threads) thread.join();
    }

public:
    explicit CpuTeam(Size count) {
        errors.resize(count);
        threads.reserve(count-1);
        try {
            for (Size i = 1; i < count; ++i) threads.emplace_back([this, i] { work(i); });
        } catch (...) {
            join();
            throw;
        }
    }
    ~CpuTeam() { join(); }
    CpuTeam(const CpuTeam&) = delete;
    CpuTeam& operator=(const CpuTeam&) = delete;

    void run(Size count, Size n, const std::function<void(Size, Size)>& f) {
        std::unique_lock lock(mutex);
        std::fill(errors.begin(), errors.end(), nullptr);
        task = [&](Size i) { f(count*i/n, count*(i+1)/n); };
        parts = n;
        remaining = n-1;
        ++generation;
        lock.unlock();
        start.notify_all();
        invoke(0);
        lock.lock();
        done.wait(lock, [&] { return remaining == 0; });
        task = {};
        for (const auto& error : errors) if (error) std::rethrow_exception(error);
    }
};
} // namespace wf::nn
