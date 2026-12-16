#pragma once
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace wf::flow::stream {
// The caller holds at most depth batches of futures. A worker never waits for
// output capacity, including when an earlier read stalls or a consumer fails.
template<class Result> class ReadPool {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::packaged_task<Result()>> tasks;
    bool closing = false;
    std::vector<std::thread> threads;

    void work() {
        for (;;) {
            std::unique_lock lock(mutex);
            changed.wait(lock,[&]{return closing || !tasks.empty();});
            if (closing) return;
            auto job = std::move(tasks.front());
            tasks.pop_front();
            lock.unlock();
            job();
        }
    }
    void finish() {
        {
            std::lock_guard lock(mutex);
            closing = true;
        }
        changed.notify_all();
        for (auto& thread : threads) thread.join();
    }
public:
    explicit ReadPool(std::size_t count) {
        if (!count) throw std::invalid_argument("empty read pool");
        threads.reserve(count);
        try {
            for (std::size_t i=0;i<count;++i) threads.emplace_back([this]{work();});
        } catch (...) { finish(); throw; }
    }
    ~ReadPool() { finish(); }

    template<class F> std::future<Result> submit(F f) {
        std::packaged_task<Result()> job(std::move(f));
        auto result = job.get_future();
        {
            std::lock_guard lock(mutex);
            tasks.push_back(std::move(job));
        }
        changed.notify_one();
        return result;
    }
};
} // namespace wf::flow::stream
