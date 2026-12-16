#pragma once
#include "stream_devices.hpp"
#include <charconv>
#include <exception>
#include <mutex>
#include <thread>

namespace wf::flow::host {
// The plugin uses the calling thread's current CUDA device. Bind a primary
// context only on a dedicated worker, leaving the caller's context intact.
class SheetDevice {
    struct Driver {
        void* handle = nullptr;
        Driver() = default;
        Driver(const Driver&) = delete;
        Driver& operator=(const Driver&) = delete;
        ~Driver() { if (handle) dlclose(handle); }
        template<class T> T symbol(const char* key) {
            auto fn = reinterpret_cast<T>(dlsym(handle,key));
            if (!fn) throw std::runtime_error(std::string("missing CUDA function ")+key);
            return fn;
        }
    } driver;
    int device = 0;
    int (*pop)(void**) = nullptr;
    int (*release)(int) = nullptr;
public:
    SheetDevice(bool enabled, std::size_t index) {
        if (!enabled) return;
        driver.handle = dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
        if (!driver.handle) throw std::runtime_error("CUDA driver unavailable for sheets");
        auto init = driver.symbol<int(*)(unsigned)>("cuInit");
        auto get = driver.symbol<int(*)(int*,int)>("cuDeviceGet");
        auto retain = driver.symbol<int(*)(void**,int)>("cuDevicePrimaryCtxRetain");
        auto push = driver.symbol<int(*)(void*)>("cuCtxPushCurrent_v2");
        pop = driver.symbol<decltype(pop)>("cuCtxPopCurrent_v2");
        release = driver.symbol<decltype(release)>("cuDevicePrimaryCtxRelease_v2");
        void* context = nullptr;
        if (init(0) || get(&device,static_cast<int>(index)) || retain(&context,device))
            throw std::runtime_error("cannot acquire CUDA device for sheets");
        if (push(context)) {
            release(device);
            throw std::runtime_error("cannot select CUDA device for sheets");
        }
    }
    SheetDevice(const SheetDevice&) = delete;
    SheetDevice& operator=(const SheetDevice&) = delete;
    ~SheetDevice() {
        if (pop) {
            void* context = nullptr;
            pop(&context);
            release(device);
        }
    }
};

inline std::size_t sheet_workers(std::string_view mode, Budget host, std::size_t levels,
                                 std::size_t bytes, std::size_t devices) {
    std::size_t limit = levels;
    if (mode != "auto") {
        const auto end = mode.data()+mode.size();
        auto [ptr,ec] = std::from_chars(mode.data(),end,limit);
        if (ec != std::errc{} || ptr != end || !limit)
            throw std::invalid_argument("SPREZZATURA_SHEET_WORKERS expects auto or a positive count");
    }
    if (!devices) throw std::runtime_error("no visible device for CUDA SLIM");
    auto count = std::min({limit,levels,host.threads,devices});
    if (host.available == std::numeric_limits<std::uint64_t>::max()) return 1;
    return std::max<std::size_t>(1,std::min<std::size_t>(count,host.available/2/bytes));
}

// Publish child identities in order, then compute independently. On pause
// or failure drain all issued work before the parent can release its lease.
template<class Prepare, class Execute>
void sheet_pool(std::size_t count, std::size_t workers, bool cuda, Prepare prepare, Execute execute) {
    std::mutex mutex;
    std::exception_ptr failure;
    std::size_t next = 0;
    bool halted = false;
    auto consume = [&](std::size_t slot) {
        try {
            SheetDevice device(cuda,slot);
            for (;;) {
                std::unique_lock lock(mutex);
                if (halted || next == count) return;
                const auto i = next;
                prepare(i);
                ++next;
                lock.unlock();
                if (!execute(i)) {
                    std::lock_guard guard(mutex);
                    halted = true;
                    return;
                }
            }
        } catch (...) {
            std::lock_guard guard(mutex);
            halted = true;
            if (!failure) failure = std::current_exception();
        }
    };
    if (workers == 1 && !cuda) consume(0);
    else {
        std::vector<std::jthread> pool;
        try {
            for (std::size_t i=0;i<workers;++i) pool.emplace_back(consume,i);
        } catch (...) {
            std::lock_guard guard(mutex);
            halted = true;
            throw;
        }
    }
    if (failure) std::rethrow_exception(failure);
}
} // namespace wf::flow::host
