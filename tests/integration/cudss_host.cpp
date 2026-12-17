// Test translation unit only. Compile the scalar per-thread numerical kernels
// as host functions and run the real topology, line search and ABI. The
// harness injects a CPU sparse solve. No test callback enters the GPU build.
#include "solver.hpp"

#include <algorithm>
#include <bit>
#include <map>
#include <numeric>

namespace {
#undef INFINITY
#define __device__
#define __global__
struct { int x; } threadIdx{}, blockIdx{}, blockDim{256};
double __longlong_as_double(long long value) { return std::bit_cast<double>(value); }
#include "slim_cuda.cu"
#undef __global__
#undef __device__
#undef INFINITY

template<class Fn, class... Args>
void launch(int threads, Fn kernel, int count, Args... args) {
    for (int i = 0; i < threads; ++i) {
        blockIdx.x = i / blockDim.x;
        threadIdx.x = i % blockDim.x;
        kernel(count, args...);
    }
}

using Sparse = void (*)(int, int, const int*, const int*, const double*, const double*, double*, int*);
thread_local Sparse solve_sparse = nullptr;
using Inspect = void (*)(const void*, std::size_t);
thread_local Inspect inspect_mesh = nullptr;
}  // namespace

extern "C" void wf_slim_set_test_inspector(Inspect inspect) { inspect_mesh = inspect; }
extern "C" void wf_slim_set_test_solver(Sparse solver) { solve_sparse = solver; }

namespace wf::slim_probe {
namespace {
struct Host {
    const Mesh& m;
    wf_slim_output_v1& out;
    const int* faces;
    const int nodes;
    std::vector<double> uv, candidate, values, rhs, x, terms, weights;

    Host(const Mesh& mesh, const wf_slim_input_v1& in, wf_slim_output_v1& result)
        : m(mesh), out(result), faces(in.faces), nodes(2 * m.n),
          uv(in.seed, in.seed + nodes), candidate(nodes), values(out.nnz), rhs(nodes),
          x(nodes), terms(7 * m.nf), weights(m.nf) {}

    double energy(const double* current) {
        launch(m.nf, energy_faces, m.nf, faces, m.grad.data(), m.area.data(), current, weights.data());
        return std::accumulate(weights.begin(), weights.end(), 0.);
    }
    double initial_energy() { return energy(uv.data()); }
    void assemble() {
        launch(m.nf, local_step, m.nf, faces, m.grad.data(), uv.data(), terms.data());
        launch(out.nnz, assemble_matrix, out.nnz, m.offsets.data(), m.refs.data(), m.rows.data(),
               m.cols.data(), m.grad.data(), m.area.data(), terms.data(), values.data());
        launch(nodes, assemble_rhs, m.n, m.rhs_offsets.data(), m.rhs_refs.data(), m.grad.data(),
               m.area.data(), terms.data(), uv.data(), rhs.data());
    }
    void analyze() {
        // Independent scalar construction in the resident kernel's original
        // (local row, local column, face) order, including the proximal term.
        std::map<std::pair<int,int>, std::vector<int>> expected;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                for (int f = 0; f < m.nf; ++f) {
                    const int row = 2 * faces[3*f + i/2] + i%2;
                    const int col = 2 * faces[3*f + j/2] + j%2;
                    if (row <= col) expected[{row,col}].push_back(9*f + 3*(i/2) + j/2);
                }
        for (int i = 0; i < nodes; ++i) expected[{i,i}].push_back(-1);
        if (expected.size() != m.cols.size() || m.offsets.size() != expected.size()+1 ||
            m.offsets.front() != 0 || m.offsets.back() != static_cast<int>(m.refs.size()))
            throw std::runtime_error("wrong SLIM contribution count");
        std::size_t k = 0;
        for (const auto& [index, refs] : expected) {
            if (m.rows.at(k) != index.first || m.cols.at(k) != index.second ||
                m.offsets[k+1] - m.offsets[k] != static_cast<int>(refs.size()) ||
                !std::equal(refs.begin(), refs.end(), m.refs.begin()+m.offsets[k]))
                throw std::runtime_error("SLIM contribution order changed");
            ++k;
        }
        for (int row = 0; row < nodes; ++row) {
            int begin = m.csr[row], end = m.csr[row + 1];
            if (end <= begin || m.cols[begin] != row || m.rows[begin] != row ||
                m.rows[end - 1] != row || !std::is_sorted(m.cols.begin() + begin, m.cols.begin() + end))
                throw std::runtime_error("invalid CSR pattern");
        }
    }
    void solve() {
        // Unhandled ctypes exceptions cannot signal success via an undefined return value.
        int completed = 0;
        if (solve_sparse)
            solve_sparse(nodes, out.nnz, m.csr.data(), m.cols.data(), values.data(), rhs.data(),
                         x.data(), &completed);
        if (!completed) throw std::runtime_error("host sparse solve failed");
    }
    double bound() {
        launch(m.nf, flip_step, m.nf, faces, uv.data(), x.data(), weights.data());
        return *std::min_element(weights.begin(), weights.end());
    }
    double trial(double step) {
        launch(nodes, trial_uv, m.n, uv.data(), x.data(), step, candidate.data());
        double cost = energy(candidate.data());
        if (auto* ptr = out.trace) {
            for (const auto* array : {&values, &rhs, &x, &candidate, &weights})
                ptr = std::copy(array->begin(), array->end(), ptr);
        }
        return cost;
    }
    void accept() { uv.swap(candidate); }
    void finish() { std::copy(uv.begin(), uv.end(), out.uv); }
};
}  // namespace

void solve_device(const wf_slim_input_v1& in, const Mesh& mesh, wf_slim_output_v1& result,
                  Clock::time_point start) {
    if (inspect_mesh) {
        inspect_mesh(mesh.grad.data(), mesh.grad.size());
        inspect_mesh(mesh.area.data(), mesh.area.size());
        for (const auto* buffer : {&mesh.offsets, &mesh.refs, &mesh.rows, &mesh.cols, &mesh.csr,
                                    &mesh.rhs_offsets, &mesh.rhs_refs})
            inspect_mesh(buffer->data(), buffer->size());
    }
    Host host(mesh, in, result);
    iterate(in, mesh, result, start, host);
}
}  // namespace wf::slim_probe
