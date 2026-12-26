#pragma once

#include <memory>

namespace wf::slim_probe {

enum class FactorPrecision {
    Auto = 0,          // FP64 on 1/2-FP64 datacenter GPUs (A100/H100); FP32-factor + FP64-IR on 1/32 & 1/64 GPUs (RTX 5090 / PRO 6000)
    FP64 = 1,          // Pure FP64 cuDSS factorization and solve
    MixedFP32FP64 = 2  // Diagonal-scaled FP32 cuDSS factorization + FP64 iterative refinement (automatic FP64 fallback)
};

// Own a single symbolic analysis for the lifetime of one chart. Descriptors
// reference caller-owned device buffers whose addresses stay fixed.
class Factor {
    struct State;
    std::unique_ptr<State> state;
public:
    Factor(int n, int nnz, int* ptr, int* cols, double* values, double* rhs, double* solution,
           FactorPrecision precision = FactorPrecision::Auto);
    ~Factor();
    void solve();
    bool used_mixed_precision() const noexcept;
};
}  // namespace wf::slim_probe
