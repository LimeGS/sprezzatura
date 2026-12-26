#pragma once
/// @file
/// @brief Internal dlopen loader for optional GPU surface & cuDSS plugins.
///
/// Zero compile-time or link-time CUDA/cuDSS dependency. Fork/dlclose safe
/// (no persistent background threads; RAII handle lifetime).

#include "wf/surface_cuda.h"
#include "wf/workflow.hpp"

#include <dlfcn.h>

#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace wf::flow::detail {

inline int parse_surface_precision(const std::string& mode) {
    if (mode.empty() || mode == "auto") return WF_SURFACE_PREC_AUTO;
    if (mode == "fp64") return WF_SURFACE_PREC_FP64;
    if (mode == "mixed" || mode == "mixed-fp32-fp64") return WF_SURFACE_PREC_MIXED_FP32_FP64;
    throw std::invalid_argument("surface precision must be auto, fp64, or mixed");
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
        handle_ = ::dlopen(canonical.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle_) {
            const char* err = ::dlerror();
            throw std::runtime_error(std::string("dlopen failed for ") + canonical.string() +
                                     ": " + (err ? err : "unknown error"));
        }
        info = load_optional<InfoFn>("wf_surface_cuda_info");
        free_buf = load_optional<FreeFn>("wf_surface_cuda_free");
        surface_nets = load_optional<SnFn>("wf_cuda_surface_nets_v1");
        sheet_lock = load_optional<LockFn>("wf_cuda_sheet_lock_v1");
        rasterize = load_optional<RastFn>("wf_cuda_rasterize_v1");
        overlap_check = load_optional<OverlapFn>("wf_cuda_overlap_check_v1");
        lscm = load_optional<LscmFn>("wf_cuda_lscm_v1");
        fibre_slim = load_optional<FibreSlimFn>("wf_cuda_fibre_slim_v1");
        slim_v2 = load_optional<SlimV2Fn>("wf_cuda_slim_v2");
    }

    ~SurfaceCudaPlugin() {
        if (handle_) ::dlclose(handle_);
    }

    SurfaceCudaPlugin(const SurfaceCudaPlugin&) = delete;
    SurfaceCudaPlugin& operator=(const SurfaceCudaPlugin&) = delete;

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
    template <class Fn>
    Fn load_optional(const char* name) noexcept {
        return reinterpret_cast<Fn>(::dlsym(handle_, name));
    }

    void* handle_ = nullptr;
};

}  // namespace wf::flow::detail
