#pragma once
#include "host_budget.hpp"
#include "wf/json.hpp"

#include <dlfcn.h>
#include <vector>
#include <stdexcept>

namespace wf::flow::host {
struct Device {
    int major, minor;
    std::size_t total;
};
struct Inventory {
    std::string state;
    std::vector<Device> devices;
};

// Use driver ordinals, including CUDA_VISIBLE_DEVICES remapping. Do not
// create contexts in the parent or interpret capacity as available VRAM.
inline Inventory discover() {
#ifdef __linux__
    struct Driver {
        void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        Driver() = default;
        Driver(const Driver&) = delete;
        Driver& operator=(const Driver&) = delete;
        ~Driver() { if (handle) dlclose(handle); }
    } driver;
    if (!driver.handle) return {"driver_unavailable",{}};
    using Init = int (*)(unsigned);
    using Count = int (*)(int*);
    using Get = int (*)(int*,int);
    using Attribute = int (*)(int*,int,int);
    using Total = int (*)(std::size_t*,int);
    const auto init = reinterpret_cast<Init>(dlsym(driver.handle,"cuInit"));
    const auto count = reinterpret_cast<Count>(dlsym(driver.handle,"cuDeviceGetCount"));
    const auto get = reinterpret_cast<Get>(dlsym(driver.handle,"cuDeviceGet"));
    const auto attribute = reinterpret_cast<Attribute>(dlsym(driver.handle,"cuDeviceGetAttribute"));
    const auto total = reinterpret_cast<Total>(dlsym(driver.handle,"cuDeviceTotalMem_v2"));
    int n = 0;
    if (!init || !count || !get || !attribute || !total || init(0) || count(&n) || n<0)
        return {"driver_error",{}};
    Inventory result{"ok",{}};
    constexpr int major = 75, minor = 76; // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_*
    for (int i=0;i<n;++i) {
        int handle = 0;
        Device d{};
        if (get(&handle,i) || attribute(&d.major,major,handle) ||
            attribute(&d.minor,minor,handle) || total(&d.total,handle))
            return {"device_error",{}};
        result.devices.push_back(d);
    }
    return result;
#else
    return {"unsupported_platform",{}};
#endif
}

inline std::string automatic(const Inventory& host, bool inference = false) {
    if (host.state!="ok" || host.devices.empty())
        throw std::invalid_argument("auto requires visible CUDA devices: "+host.state);
    if (host.devices.size()>16) throw std::invalid_argument("select at most 16 CUDA workers explicitly");
    const auto& first = host.devices.front();
    std::string result;
    for (std::size_t i=0;i<host.devices.size();++i) {
        const auto& d = host.devices[i];
        if (!inference && (d.major!=first.major || d.minor!=first.minor || d.total!=first.total))
            throw std::invalid_argument("mixed CUDA profiles require explicit --device selection");
        if (i) result+=',';
        result+="cuda:"+std::to_string(i);
    }
    return result;
}

inline std::string describe(const Budget& budget,const Inventory& inventory) {
    auto number=[](auto n) { return Json(Json::Number{std::to_string(n)}); };
    Json::List devices;
    for (const auto& d : inventory.devices)
        devices.emplace_back(Json::Object{{"ordinal",number(devices.size())},
            {"major",number(d.major)},{"minor",number(d.minor)},{"total_bytes",number(d.total)}});
    return Json(Json::Object{{"schema",Json(std::string("sprezzatura-resources-v1"))},
        {"cpu_threads",number(budget.threads)},
        {"available_host_bytes",budget.available==std::numeric_limits<std::uint64_t>::max()
            ? Json() : number(budget.available)},
        {"cuda_probe",Json(inventory.state)},{"devices",Json(std::move(devices))}}).dump();
}
} // namespace wf::flow::host
