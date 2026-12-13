// Isolated one-step comparison. Compile the same pinned kernels with NVRTC,
// launch without CuPy and solve through the installed cuDSS C++ headers.
#include "factor.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nvrtc.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void check(CUresult code) {
    if (code != CUDA_SUCCESS) throw std::runtime_error("CUDA driver failure " + std::to_string(int(code)));
}
void check(nvrtcResult code) {
    if (code != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(code));
}

template<class T> struct Buffer {
    T* ptr = nullptr;
    const size_t bytes;
    explicit Buffer(size_t n) : bytes(n * sizeof(T)) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr), bytes));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
    void upload(const T* src) { check(cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice)); }
    void download(T* dst) { check(cudaMemcpy(dst, ptr, bytes, cudaMemcpyDeviceToHost)); }
};

struct Module {
    nvrtcProgram program = nullptr;
    CUmodule code = nullptr;
    Module() = default;
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    ~Module() {
        if (code) cuModuleUnload(code);
        if (program) nvrtcDestroyProgram(&program);
    }

    void compile(const char* source) {
        int device = 0;
        cudaDeviceProp props{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&props, device));
        const auto arch = "--gpu-architecture=sm_" + std::to_string(10 * props.major + props.minor);
        const char* options[] = {"--std=c++11", "--fmad=false", arch.c_str()};
        check(nvrtcCreateProgram(&program, source, "slim_cuda.cu", 0, nullptr, nullptr));
        if (nvrtcCompileProgram(program, 3, options) != NVRTC_SUCCESS) {
            size_t size = 0;
            check(nvrtcGetProgramLogSize(program, &size));
            std::vector<char> log(size + 1);
            check(nvrtcGetProgramLog(program, log.data()));
            throw std::runtime_error(std::string("NVRTC compile failed ") + log.data());
        }
        size_t size = 0;
        check(nvrtcGetCUBINSize(program, &size));
        std::vector<char> blob(size);
        check(nvrtcGetCUBIN(program, blob.data()));
        check(cuModuleLoadData(&code, blob.data()));
    }

    template<class... Args> void call(const char* name, int count, Args... args) {
        CUfunction kernel;
        check(cuModuleGetFunction(&kernel, code, name));
        void* parameters[] = {&count, &args...};
        // Even the largest launch in this fixed chart uses at most 32 lanes.
        check(cuLaunchKernel(kernel, 1, 1, 1, 256, 1, 1, 0, nullptr, parameters, nullptr));
    }
};

// This private probe is restricted to the fixed two-triangle test chart.
// The driver validates every array shape, range and CSR entry before use.
constexpr int vertices = 4, faces = 2, nodes = 2 * vertices, nnz = 32;
static_assert(sizeof(int) == 4 && sizeof(double) == 8);

struct Chart {
    const int* indices;
    const double *uv, *grad, *area;
    const int *offsets, *refs, *rows, *cols, *ptr, *rhs_offsets, *rhs_refs;
    double *values, *rhs, *solution, *trial, *energies;
};

void step(const char* source, const Chart& chart) {
    Buffer<int> indices(3 * faces), offsets(nnz + 1), refs(21 * faces + nodes);
    Buffer<int> rows(nnz), cols(nnz), ptr(nodes + 1), rhs_offsets(vertices + 1), rhs_refs(3 * faces);
    Buffer<double> uv(nodes), grad(6 * faces), area(faces), terms(7 * faces);
    Buffer<double> values(nnz), rhs(nodes), solution(nodes), steps(faces), trial(nodes), energies(faces);
    indices.upload(chart.indices);
    uv.upload(chart.uv);
    grad.upload(chart.grad);
    area.upload(chart.area);
    offsets.upload(chart.offsets);
    refs.upload(chart.refs);
    rows.upload(chart.rows);
    cols.upload(chart.cols);
    ptr.upload(chart.ptr);
    rhs_offsets.upload(chart.rhs_offsets);
    rhs_refs.upload(chart.rhs_refs);
    Module module;
    module.compile(source);
    module.call("local_step", faces, indices.ptr, grad.ptr, uv.ptr, terms.ptr);
    module.call("assemble_matrix", nnz, offsets.ptr, refs.ptr, rows.ptr, cols.ptr, grad.ptr,
                area.ptr, terms.ptr, values.ptr);
    module.call("assemble_rhs", vertices, rhs_offsets.ptr, rhs_refs.ptr, grad.ptr,
                area.ptr, terms.ptr, uv.ptr, rhs.ptr);
    values.download(chart.values);
    rhs.download(chart.rhs);
    wf::slim_probe::solve(nodes, nnz, ptr.ptr, cols.ptr, values.ptr, rhs.ptr, solution.ptr);
    solution.download(chart.solution);
    module.call("flip_step", faces, indices.ptr, uv.ptr, solution.ptr, steps.ptr);
    std::array<double, faces> bounds;
    steps.download(bounds.data());
    for (double limit : bounds)
        if (!(limit > 0 && limit <= 1)) throw std::runtime_error("invalid SLIM step");
    // This fixture must accept the first trial. The driver checks the
    // independent objective, orientation and agreement with the reference.
    const double fraction = *std::min_element(bounds.begin(), bounds.end());
    module.call("trial_uv", vertices, uv.ptr, solution.ptr, fraction, trial.ptr);
    module.call("energy_faces", faces, indices.ptr, grad.ptr, area.ptr, trial.ptr, energies.ptr);
    trial.download(chart.trial);
    energies.download(chart.energies);
}
}  // namespace

extern "C" int wf_slim_step(const char* source, const Chart* input, char error[512]) {
    if (!error) return 1;
    error[0] = '\0';
    try {
        if (!source || !input) throw std::invalid_argument("missing direct cuDSS input");
        step(source, *input);
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error, 512, "%s", e.what());
    } catch (...) {
        std::snprintf(error, 512, "unknown direct cuDSS failure");
    }
    return 1;
}
