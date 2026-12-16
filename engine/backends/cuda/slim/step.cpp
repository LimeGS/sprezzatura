// Isolated GPU implementation. The driver embeds the verified kernels
// before compiling this library. It passes only typed numerical buffers.
#include "factor.hpp"
#include "solver.hpp"
#include "wf_slim_kernels.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nvrtc.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wf::slim_probe {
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

unsigned blocks(unsigned size) { return (size + 255u) / 256u; }

struct Memory {
    wf_slim_output_v1& result;
    size_t initial, total;
    explicit Memory(wf_slim_output_v1& result) : result(result) {
        check(cudaMemGetInfo(&initial, &total));
    }
    void sample() {
        size_t free = 0;
        check(cudaMemGetInfo(&free, &total));
        if (free < initial)
            result.sampled_device_delta_bytes =
                std::max<uint64_t>(result.sampled_device_delta_bytes, initial - free);
    }
};

template<class T> struct Buffer {
    Memory& memory;
    T* ptr = nullptr;
    const size_t bytes;
    Buffer(Memory& memory, size_t n) : memory(memory), bytes(n * sizeof(T)) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr), bytes));
        memory.result.array_bytes += bytes;
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
    void upload(const T* src) {
        check(cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice));
        memory.result.upload_bytes += bytes;
    }
    void download(T* dst) {
        check(cudaMemcpy(dst, ptr, bytes, cudaMemcpyDeviceToHost));
        memory.result.download_bytes += bytes;
    }
};

struct Module {
    nvrtcProgram program = nullptr;
    CUmodule code = nullptr;
    CUfunction local{}, matrix{}, rhs{}, flip{}, trial{}, energy{}, reduction{};
    Module() = default;
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    ~Module() {
        if (code) cuModuleUnload(code);
        if (program) nvrtcDestroyProgram(&program);
    }

    std::vector<char> compile(int sm) {
        const auto arch = "--gpu-architecture=sm_" + std::to_string(sm);
        const char* options[] = {"--std=c++11", "--fmad=false", arch.c_str()};
        check(nvrtcCreateProgram(&program, wf_slim_kernels, "slim_cuda.cu", 0, nullptr, nullptr));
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
        return blob;
    }

    void load() {
        int device = 0;
        cudaDeviceProp props{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&props, device));
        const int sm = 10 * props.major + props.minor;
        // This library embeds one immutable source and one set of FP64 flags.
        // Keep only compiled bytes across calls. Modules and functions must
        // belong to the current CUDA context, including after a device reset.
        static std::mutex mutex;
        static std::map<int, std::shared_ptr<const std::vector<char>>> binaries;
        std::shared_ptr<const std::vector<char>> image;
        {
            std::lock_guard lock(mutex);
            auto& slot = binaries[sm];
            if (!slot) slot = std::make_shared<const std::vector<char>>(compile(sm));
            image = slot;
        }
        check(cuModuleLoadData(&code, image->data()));
        check(cuModuleGetFunction(&local, code, "local_step"));
        check(cuModuleGetFunction(&matrix, code, "assemble_matrix"));
        check(cuModuleGetFunction(&rhs, code, "assemble_rhs"));
        check(cuModuleGetFunction(&flip, code, "flip_step"));
        check(cuModuleGetFunction(&trial, code, "trial_uv"));
        check(cuModuleGetFunction(&energy, code, "energy_faces"));
        check(cuModuleGetFunction(&reduction, code, "wf_reduce"));
    }

    template<class... Args> void call(CUfunction kernel, int count, Args... args) {
        void* parameters[] = {&count, &args...};
        check(cuLaunchKernel(kernel, blocks(count), 1, 1, 256, 1, 1, 0, nullptr, parameters, nullptr));
    }

    // Each vertex has two scalar threads but the kernel expects the vertex count.
    template<class... Args> void pairs(CUfunction kernel, int n, Args... args) {
        void* parameters[] = {&n, &args...};
        check(cuLaunchKernel(kernel, blocks(2 * n), 1, 1, 256, 1, 1, 0, nullptr, parameters, nullptr));
    }
};

class Device {
    const int n, nf, nnz;
    Memory memory;
    Module module;
    Buffer<int> indices, offsets, refs, rows, cols, ptr, rhs_offsets, rhs_refs;
    Buffer<double> uv, grad, area, terms, values, rhs, solution, steps, candidate, energies;
    Buffer<double> first, second;
    std::unique_ptr<Factor> factor;

    double reduce(double* input, int minimum) {
        double *output = first.ptr;
        int count = nf;
        while (count > 1) {
            module.call(module.reduction, count, input, output, minimum);
            count = static_cast<int>(blocks(count));
            input = output;
            output = (input == first.ptr) ? second.ptr : first.ptr;
        }
        double scalar = 0;
        check(cudaMemcpy(&scalar, input, sizeof(scalar), cudaMemcpyDeviceToHost));
        memory.result.download_bytes += sizeof(scalar);
        return scalar;
    }

    double energy(double* current) {
        module.call(module.energy, nf, indices.ptr, grad.ptr, area.ptr, current, energies.ptr);
        return reduce(energies.ptr, 0);
    }

public:
    Device(const wf_slim_input_v1& input, const Mesh& mesh, wf_slim_output_v1& result)
        : n(mesh.n), nf(mesh.nf), nnz(result.nnz), memory(result),
          indices(memory, 3 * nf), offsets(memory, nnz + 1), refs(memory, mesh.refs.size()),
          rows(memory, nnz), cols(memory, nnz), ptr(memory, 2 * n + 1),
          rhs_offsets(memory, n + 1), rhs_refs(memory, 3 * nf),
          uv(memory, 2 * n), grad(memory, 6 * nf), area(memory, nf), terms(memory, 7 * nf),
          values(memory, nnz), rhs(memory, 2 * n), solution(memory, 2 * n), steps(memory, nf),
          candidate(memory, 2 * n), energies(memory, nf),
          first(memory, blocks(nf)), second(memory, blocks(nf)) {
        indices.upload(input.faces);
        uv.upload(input.seed);
        grad.upload(mesh.grad.data());
        area.upload(mesh.area.data());
        offsets.upload(mesh.offsets.data());
        refs.upload(mesh.refs.data());
        rows.upload(mesh.rows.data());
        cols.upload(mesh.cols.data());
        ptr.upload(mesh.csr.data());
        rhs_offsets.upload(mesh.rhs_offsets.data());
        rhs_refs.upload(mesh.rhs_refs.data());
        const auto start = Clock::now();
        module.load();
        result.compile_s = elapsed(start);
        memory.sample();
    }

    double initial_energy() { return energy(uv.ptr); }

    void assemble() {
        module.call(module.local, nf, indices.ptr, grad.ptr, uv.ptr, terms.ptr);
        module.call(module.matrix, nnz, offsets.ptr, refs.ptr, rows.ptr, cols.ptr, grad.ptr,
                    area.ptr, terms.ptr, values.ptr);
        module.pairs(module.rhs, n, rhs_offsets.ptr, rhs_refs.ptr, grad.ptr,
                     area.ptr, terms.ptr, uv.ptr, rhs.ptr);
        if (auto* trace = memory.result.trace) {
            values.download(trace);
            rhs.download(trace + nnz);
        }
        check(cudaStreamSynchronize(nullptr));
    }

    void analyze() {
        factor = std::make_unique<Factor>(2 * n, nnz, ptr.ptr, cols.ptr, values.ptr, rhs.ptr, solution.ptr);
        memory.sample();
    }

    void solve() {
        factor->solve();
        memory.sample();
        if (auto* trace = memory.result.trace) solution.download(trace + nnz + 2 * n);
    }

    double bound() {
        module.call(module.flip, nf, indices.ptr, uv.ptr, solution.ptr, steps.ptr);
        return reduce(steps.ptr, 1);
    }

    double trial(double step) {
        module.pairs(module.trial, n, uv.ptr, solution.ptr, step, candidate.ptr);
        const double total = energy(candidate.ptr);
        if (auto* trace = memory.result.trace) {
            candidate.download(trace + nnz + 4ULL * n);
            energies.download(trace + nnz + 6ULL * n);
        }
        return total;
    }

    void accept() { std::swap(uv.ptr, candidate.ptr); }
    void finish() { uv.download(memory.result.uv); }
};
}  // namespace

void solve_device(const wf_slim_input_v1& input, const Mesh& mesh, wf_slim_output_v1& result,
                  Clock::time_point start) {
    Device device(input, mesh, result);
    iterate(input, mesh, result, start, device);
}
}  // namespace wf::slim_probe
