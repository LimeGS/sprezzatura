#pragma once

#include "wf/field.h"
#include "stream_devices.hpp"
#include "wf/field_cells.h"
#include "wf/json.hpp"
#include "../solvers/arithmetic.hpp"
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#ifdef __linux__
#include <cinttypes>
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#endif

namespace wf::flow::device {
using arithmetic::require;

inline int device_ordinal(std::string_view device) {
    if (device == "cpu") return -1;
    if (device == "cuda") return 0;
    require(device.starts_with("cuda:"), "expected cpu or cuda:N");
    device.remove_prefix(5);
    int ordinal = -1;
    const auto end = device.data() + device.size();
    const auto result = std::from_chars(device.data(), end, ordinal);
    require(!device.empty() && device.front() != '-' && (device.size() == 1 || device.front() != '0') &&
            result.ec == std::errc{} &&
            result.ptr == end && ordinal >= 0, "invalid CUDA device ordinal");
    return ordinal;
}

inline std::vector<int> sweep_devices(const Json& s) {
    std::vector<int> devices{-1};
    if (s.has("device") && (!s.at("device").is_string() || s.at("device").str()!="cpu")) {
        const auto& choice=s.at("device");
        devices.clear();
        auto add=[&](const Json& entry) {
            require(entry.str().starts_with("cuda:"),"expected explicit cuda:N");
            int id=device_ordinal(entry.str());
            require(devices.size()<8 && std::find(devices.begin(),devices.end(),id)==devices.end(),
                    "expected at most eight distinct CUDA devices");
            devices.push_back(id);
        };
        if (choice.is_string() && choice.str()=="auto") {
            const auto inventory=host::discover();
            (void)host::automatic(inventory);
            require(inventory.devices.size()<=8,"select at most eight sweep devices explicitly");
            for (std::size_t i=0;i<inventory.devices.size();++i)
                devices.push_back(static_cast<int>(i));
        } else if (choice.is_string()) add(choice);
        else for (const auto& item:choice.array()) add(item);
        require(!devices.empty(),"empty device list");
    }
    if (s.has("workers")) {
        const auto n=s.at("workers").size_value();
        require(n && n<=8 && devices.front()<0,"workers selects one through eight CPU lanes");
        devices.assign(n,-1);
    }
    return devices;
}

using Solver = decltype(&wf_field_solve_v1);

struct CloseLibrary {
    void operator()(void* handle) const { dlclose(handle); }
};

#ifdef __linux__
// dlopen can reuse a live mapping after its pathname has been replaced.
// Compare the symbol's backing (dev, inode) in /proc/self/maps against a fresh
// read-only mmap of path (O_NOFOLLOW) so stacked filesystems such as Linux
// overlayfs (Docker/Colab) match their real backing inode while still rejecting
// any unlinked, replaced, or copied-up library file.
inline void verify_mapping(const std::filesystem::path& path, const void* symbol) {
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } file_fd{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)};
    require(file_fd.fd >= 0, "cannot stat CUDA library");
    struct stat file{};
    require(::fstat(file_fd.fd, &file) == 0 && S_ISREG(file.st_mode) && file.st_size > 0,
            "cannot stat CUDA library");

    struct MapGuard {
        void* ptr = MAP_FAILED;
        ~MapGuard() { if (ptr != MAP_FAILED) ::munmap(ptr, 1); }
    } probe{::mmap(nullptr, 1, PROT_READ, MAP_PRIVATE, file_fd.fd, 0)};
    require(probe.ptr != MAP_FAILED, "cannot verify CUDA library mapping");

    const auto sym_addr = reinterpret_cast<std::uintptr_t>(symbol);
    const auto probe_addr = reinterpret_cast<std::uintptr_t>(probe.ptr);
    bool found_sym = false, found_probe = false;
    std::tuple<unsigned, unsigned, std::uintmax_t> sym_id{}, probe_id{};

    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);) {
        std::uintptr_t begin{}, end{};
        unsigned maj{}, min{};
        std::uintmax_t inode{};
        if (std::sscanf(line.c_str(), "%" SCNxPTR "-%" SCNxPTR " %*s %*s %x:%x %" SCNuMAX,
                        &begin, &end, &maj, &min, &inode) != 5)
            continue;
        if (begin <= sym_addr && sym_addr < end) {
            sym_id = {maj, min, inode};
            found_sym = true;
        }
        if (begin <= probe_addr && probe_addr < end) {
            probe_id = {maj, min, inode};
            found_probe = true;
        }
        if (found_sym && found_probe) break;
    }
    require(found_sym && found_probe && std::get<2>(probe_id) != 0, "cannot verify CUDA library mapping");
    require(sym_id == probe_id, "loaded CUDA library differs from WF_CUDA_LIBRARY");
}
#endif

inline Solver cuda_solver(bool fp32, int device, std::unique_ptr<void, CloseLibrary>& library) {
    const char* path = std::getenv("WF_CUDA_LIBRARY");
    require(path && *path, "CUDA requires an absolute WF_CUDA_LIBRARY path to a regular file");
    const std::filesystem::path chosen(path);
    std::error_code ec;
    require(chosen.is_absolute() &&
                std::filesystem::is_regular_file(std::filesystem::symlink_status(chosen, ec)) && !ec,
            "CUDA requires an absolute WF_CUDA_LIBRARY path to a regular file");
    const auto resolved = std::filesystem::canonical(chosen, ec);
    require(!ec, "cannot resolve WF_CUDA_LIBRARY");
    library.reset(dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL));
    if (!library) {
        const char* message = dlerror();
        throw std::runtime_error(message ? message : "cannot load WF_CUDA_LIBRARY");
    }
    const auto symbol = dlsym(library.get(), fp32 ? "wf_field_solve_fp32_v1" : "wf_field_solve_v1");
    if (!symbol) throw std::runtime_error("missing CUDA field solver entry point");
#ifdef __linux__
    verify_mapping(resolved,symbol);
#endif
    const auto run = reinterpret_cast<Solver>(symbol);
    // CPU and CUDA expose the same ABI. Exercise one free equation on
    // the requested ordinal and precision before accepting the library.
    const double gradients[]{1,0,0, 1,0,0}, weights[]{1,1};
    const double fixed[]{7, std::numeric_limits<double>::quiet_NaN()};
    wf_field_input_v1 probe{};
    probe.shape_zyx[0] = probe.shape_zyx[1] = 1;
    probe.shape_zyx[2] = probe.nodes = 2;
    std::fill_n(probe.spacing_xyz, 3, 1);
    probe.target_xyz = gradients;
    probe.weights = weights;
    probe.fixed = fixed;
    probe.device = device;
    probe.rtol = 1e-12;
    probe.maxiter = 1;
    wf_field_report_v1 report{};
    char error[256]{};
    double output[2]{};
    if (run(&probe, output, 2, &report, error))
        throw std::runtime_error(std::string("CUDA field probe failed: ") + error);
    require(report.converged && output[0] == 7 && output[1] == 8, "CUDA field probe failed");
    return run;
}

inline auto cuda_preconditioned(const std::unique_ptr<void,CloseLibrary>& library) {
    const auto symbol=dlsym(library.get(),"wf_field_solve_preconditioned_v1");
    if (!symbol) throw std::runtime_error("CUDA library lacks geometric field solver");
    return reinterpret_cast<decltype(&wf_field_solve_preconditioned_v1)>(symbol);
}

// The probe in cuda_solver has already accepted this library and device.
// An explicit cell row request never falls back to the CSR entry point.
// Without `required`, a library that lacks the entry point returns null.
inline decltype(&wf_field_solve_cells_v1) cuda_cells_solver(
        bool fp32, const std::unique_ptr<void, CloseLibrary>& library, bool required = true) {
    const auto symbol = dlsym(library.get(), fp32 ? "wf_field_solve_cells_fp32_v1" : "wf_field_solve_cells_v1");
    if (!symbol && !required) return nullptr;
    if (!symbol) throw std::runtime_error("CUDA library lacks the cell row entry point");
    return reinterpret_cast<decltype(&wf_field_solve_cells_v1)>(symbol);
}

} // namespace wf::flow::device
