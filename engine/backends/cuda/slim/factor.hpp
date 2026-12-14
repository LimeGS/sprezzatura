#pragma once

#include <memory>

namespace wf::slim_probe {
// Own a single symbolic analysis for the lifetime of one chart. Descriptors
// reference caller-owned device buffers whose addresses stay fixed.
class Factor {
    struct State;
    std::unique_ptr<State> state;
public:
    Factor(int n, int nnz, int* ptr, int* cols, double* values, double* rhs, double* solution);
    ~Factor();
    void solve();
};
}  // namespace wf::slim_probe
