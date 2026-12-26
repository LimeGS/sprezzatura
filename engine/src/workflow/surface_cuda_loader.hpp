#pragma once
/// @file
/// @brief Internal dlopen loader for optional GPU surface & cuDSS plugins.
///
/// Zero compile-time or link-time CUDA/cuDSS dependency. Caches loaded plugin
/// handles by canonical path to avoid repeated CUDA module load/unload
/// overhead across turns, Z-bands, and stages; closes handles cleanly on
/// unload with zero persistent background threads (fork/dlclose safe).

#include "wf/surface_cuda.h"
#include "wf/workflow.hpp"

#include <dlfcn.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace wf::flow::detail {

inline int parse_surface_precision(const std::string& mode) {
    if (mode.empty() || mode == "auto") return WF_SURFACE_PREC_AUTO;
    if (mode == "fp64") return WF_SURFACE_PREC_FP64;
    if (mode == "mixed" || mode == "mixed-fp32-fp64") return WF_SURFACE_PREC_MIXED_FP32_FP64;
    throw std::invalid_argument("surface precision must be auto, fp64, or mixed");
}

inline Path resolve_env_library(const char* env_name) {
    const char* raw = std::getenv(env_name);
    if (!raw || !*raw) return {};
    namespace fs = std::filesystem;
    std::error_code ec;
    const Path can = fs::canonical(raw, ec);
    if (ec || !fs::is_regular_file(can, ec)) {
        throw std::runtime_error(std::string(env_name) + " points to missing library: " + raw);
    }
    return can;
}

class SurfaceCudaPlugin {
public:
    using InfoFn = int (*)(int, wf_surface_cuda_info_v1*, char*, size_t);
    using FreeFn = void (*)(void*);
    using SnFn = int (*)(const wf_cuda_surface_nets_in_v1*, wf_cuda_surface_nets_out_v1*, char*, size_t);
    using LockFn = int (*)(const wf_cuda_sheet_lock_in_v1*, wf_cuda_sheet_lock_out_v1*, char*, size_t);
    using RastFn = int (*)(const wf_cuda_rasterize_in_v1*, wf_cuda_rasterize_out_v1*, char*, size_t);
    using OverlapFn = int (*)(const wf_cuda_overlap_in_v1*, wf_cuda_overlap_out_v1*, char*, size_t);
    using LscmFn = int (*)(const wf_cuda_lscm_in_v1*, wf_cuda_lscm_out_v1*, char*, size_t);
    using FibreSlimFn = int (*)(const wf_cuda_fibre_slim_in_v1*, wf_cuda_fibre_slim_out_v1*, char*, size_t);
    using SlimV2Fn = int (*)(const wf_cuda_slim_in_v2*, wf_cuda_slim_out_v2*, char*, size_t);

    explicit SurfaceCudaPlugin(const Path& library_path) {
        if (library_path.empty()) throw std::invalid_argument("empty GPU surface library path");
        namespace fs = std::filesystem;
        std::error_code ec;
        const Path canonical = fs::canonical(library_path, ec);
        if (ec || !fs::is_regular_file(canonical, ec)) {
            throw std::runtime_error("GPU surface library not found: " + library_path.string());
        }
        const Entry& entry = cache().get_or_open(canonical);
        info = entry.info;
        free_buf = entry.free_buf;
        surface_nets = entry.surface_nets;
        sheet_lock = entry.sheet_lock;
        rasterize = entry.rasterize;
        overlap_check = entry.overlap_check;
        lscm = entry.lscm;
        fibre_slim = entry.fibre_slim;
        slim_v2 = entry.slim_v2;
    }

    InfoFn info = nullptr;
    FreeFn free_buf = nullptr;
    SnFn surface_nets = nullptr;
    LockFn sheet_lock = nullptr;
    RastFn rasterize = nullptr;
    OverlapFn overlap_check = nullptr;
    LscmFn lscm = nullptr;
    FibreSlimFn fibre_slim = nullptr;
    SlimV2Fn slim_v2 = nullptr;

private:
    struct Entry {
        void* handle = nullptr;
        InfoFn info = nullptr;
        FreeFn free_buf = nullptr;
        SnFn surface_nets = nullptr;
        LockFn sheet_lock = nullptr;
        RastFn rasterize = nullptr;
        OverlapFn overlap_check = nullptr;
        LscmFn lscm = nullptr;
        FibreSlimFn fibre_slim = nullptr;
        SlimV2Fn slim_v2 = nullptr;
    };

    struct Cache {
        std::mutex mu;
        std::map<std::string, Entry> entries;

        ~Cache() {
            for (auto& [k, e] : entries) {
                if (e.handle) ::dlclose(e.handle);
            }
        }

        const Entry& get_or_open(const Path& canonical) {
            std::lock_guard<std::mutex> lk(mu);
            const std::string key = canonical.string();
            auto it = entries.find(key);
            if (it != entries.end()) return it->second;
            void* h = ::dlopen(canonical.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!h) {
                const char* err = ::dlerror();
                throw std::runtime_error(std::string("dlopen failed for ") + key +
                                         ": " + (err ? err : "unknown error"));
            }
            Entry e{};
            e.handle = h;
            e.info = reinterpret_cast<InfoFn>(::dlsym(h, "wf_surface_cuda_info"));
            e.free_buf = reinterpret_cast<FreeFn>(::dlsym(h, "wf_surface_cuda_free"));
            e.surface_nets = reinterpret_cast<SnFn>(::dlsym(h, "wf_cuda_surface_nets_v1"));
            e.sheet_lock = reinterpret_cast<LockFn>(::dlsym(h, "wf_cuda_sheet_lock_v1"));
            e.rasterize = reinterpret_cast<RastFn>(::dlsym(h, "wf_cuda_rasterize_v1"));
            e.overlap_check = reinterpret_cast<OverlapFn>(::dlsym(h, "wf_cuda_overlap_check_v1"));
            e.lscm = reinterpret_cast<LscmFn>(::dlsym(h, "wf_cuda_lscm_v1"));
            e.fibre_slim = reinterpret_cast<FibreSlimFn>(::dlsym(h, "wf_cuda_fibre_slim_v1"));
            e.slim_v2 = reinterpret_cast<SlimV2Fn>(::dlsym(h, "wf_cuda_slim_v2"));
            return entries.emplace(key, e).first->second;
        }
    };

    static Cache& cache() {
        static Cache c;
        return c;
    }
};

}  // namespace wf::flow::detail
