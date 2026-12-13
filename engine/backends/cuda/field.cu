#include "wf/field.hpp"

#include "../../src/solvers/arithmetic.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <map>
#include <numeric>

namespace {
using wf::arithmetic::require;
using Indices = std::vector<size_t>;

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    // Consume this failure so an invalid ordinal does not poison a later solve.
    cudaGetLastError();
    throw std::runtime_error(std::string("CUDA field: ") + cudaGetErrorString(status));
}

struct Device {
    int previous;
    explicit Device(int ordinal) {
        check(cudaGetDevice(&previous));
        check(cudaSetDevice(ordinal));
    }
    ~Device() { cudaSetDevice(previous); }
};

template<class T> class Buffer {
    T* data_ = nullptr;

public:
    explicit Buffer(size_t count, const T* source = nullptr) {
        if (!count) return;
        require(count <= SIZE_MAX / sizeof(T), "CUDA allocation size overflow");
        const auto bytes = count * sizeof(T);
        check(cudaMalloc(&data_, bytes));
        if (source) {
            const auto status = cudaMemcpy(data_, source, bytes, cudaMemcpyHostToDevice);
            if (status != cudaSuccess) {
                cudaFree(data_);
                check(status);
            }
        }
    }
    explicit Buffer(const std::vector<T>& host) : Buffer(host.size(), host.data()) {}
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (data_) cudaFree(data_); }
    T* get() const { return data_; }
};

// Convert every transpose/scatter into stable gathers once on the host.
// Keeping both orientations of each pair preserves duplicate multiplicity.
struct Sparse {
    Indices pair_ptr, neighbor, col_ptr, row, group_ptr, member;
    wf::Vector coefficient, mass;

    explicit Sparse(const wf_field_input_v1& a) {
        if (a.pair_count && a.pair_weight) {
            pair_ptr.resize(a.nodes + 1);
            for (size_t i = 0; i < a.pair_count; ++i) {
                const auto u = a.pairs[2 * i], v = a.pairs[2 * i + 1];
                if (u == v) continue;
                ++pair_ptr[u + 1];
                ++pair_ptr[v + 1];
            }
            std::partial_sum(pair_ptr.begin(), pair_ptr.end(), pair_ptr.begin());
            neighbor.resize(pair_ptr.back());
            auto cursor = pair_ptr;
            for (unsigned side : {0u, 1u})
                for (size_t i = 0; i < a.pair_count; ++i) {
                    const auto u = a.pairs[2 * i + side], v = a.pairs[2 * i + 1 - side];
                    if (u != v) neighbor[cursor[u]++] = v;
                }
        }
        if (!a.rows) return;
        col_ptr.resize(a.nodes + 1);
        for (size_t j = 0; j < a.nnz; ++j) ++col_ptr[a.indices[j] + 1];
        std::partial_sum(col_ptr.begin(), col_ptr.end(), col_ptr.begin());
        row.resize(a.nnz);
        coefficient.resize(a.nnz);
        auto cursor = col_ptr;
        std::map<int64_t, Indices> groups;
        for (size_t i = 0; i < a.rows; ++i) {
            if (a.groups[i] >= 0) groups[a.groups[i]].push_back(i);
            for (auto j = a.indptr[i]; j < a.indptr[i + 1]; ++j) {
                const auto k = cursor[a.indices[j]]++;
                row[k] = i;
                coefficient[k] = a.data[j];
            }
        }
        group_ptr.push_back(0);
        for (const auto& [id, rows] : groups) {
            double total = 0;
            for (auto i : rows) {
                member.push_back(i);
                total += a.row_weights[i];  // already checked by ConsensusOperator
            }
            mass.push_back(total);
            group_ptr.push_back(member.size());
        }
    }
};

constexpr unsigned threads = 256;
unsigned blocks(size_t n) {
    return static_cast<unsigned>(std::min<size_t>(4096, 1 + (n - 1) / threads));
}

__device__ size_t first() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ size_t step() { return blockDim.x * gridDim.x; }

// Propagate a sticky invalid value into the next reduction. In particular,
// a product rounded to zero must never masquerade as a satisfied equation.
__device__ double valid(double x) {
    return isfinite(x) && (x == 0 || fabs(x) >= DBL_MIN) ? x : CUDART_NAN;
}

__device__ double product(double x, double y) {
    const double z = valid(x * y);
    return z == 0 && x != 0 && y != 0 ? CUDART_NAN : z;
}

__global__ void project(size_t rows, const size_t* ptr, const size_t* cols,
                        const double* data, const double* weights,
                        const double* x, double* values) {
    for (auto i = first(); i < rows; i += step()) {
        double total = 0;
        for (auto j = ptr[i]; j < ptr[i + 1]; ++j)
            total = valid(total + product(data[j], x[cols[j]]));
        values[i] = product(weights[i], total);
    }
}

__global__ void center(size_t groups, const size_t* ptr, const size_t* member,
                       const double* mass, const double* weights, double* values) {
    // Groups are disjoint. Walk each in input order, including exterior-only rows.
    for (auto i = first(); i < groups; i += step()) {
        if (!mass[i]) continue;
        double total = 0;
        for (auto j = ptr[i]; j < ptr[i + 1]; ++j)
            total = valid(total + values[member[j]]);
        double mean = valid(total / mass[i]);
        if (mean == 0 && total != 0) mean = CUDART_NAN;
        bool invalid = false;
        for (auto j = ptr[i]; j < ptr[i + 1]; ++j) {
            const auto r = member[j];
            values[r] = valid(values[r] - product(weights[r], mean));
            invalid |= !isfinite(values[r]);
        }
        // An empty row has no transpose entries to propagate its own error.
        if (invalid)
            for (auto j = ptr[i]; j < ptr[i + 1]; ++j) values[member[j]] = CUDART_NAN;
    }
}

struct Operator {
    size_t n, shape[3];
    const double *weights, *reference;
    const uint8_t* fixed;
    const size_t *pair_ptr, *neighbor, *col_ptr, *row;
    const double *coefficient, *values;
    double lambda;
};

__global__ void apply(Operator a, const double* x, double* out) {
    for (auto i = first(); i < a.n; i += step()) {
        double sum = 0;
        auto stride = a.n;
        for (int d = 0; d < 3; ++d) {
            stride /= a.shape[d];
            const auto position = (i / stride) % a.shape[d];
            for (int side = 0; side < 2; ++side) {
                if (side ? !position : position + 1 == a.shape[d]) continue;
                const auto j = side ? i - stride : i + stride;
                const auto w = 0.5 * a.weights[i] + 0.5 * a.weights[j];
                sum = valid(sum + product(w, valid(x[i] - x[j])));
            }
        }
        if (a.pair_ptr)
            for (auto k = a.pair_ptr[i]; k < a.pair_ptr[i + 1]; ++k)
                sum = valid(sum + product(a.lambda, valid(x[i] - x[a.neighbor[k]])));
        if (a.col_ptr) {
            double contribution = 0;
            for (auto k = a.col_ptr[i]; k < a.col_ptr[i + 1]; ++k)
                contribution = valid(contribution + product(a.coefficient[k], a.values[a.row[k]]));
            sum = valid(sum + contribution);
        }
        if (a.reference) sum = valid(sum + product(a.reference[i], x[i]));
        out[i] = a.fixed[i] && isfinite(sum) ? 0 : sum;
    }
}

__global__ void direction(size_t n, const double* inverse, const double* r,
                          double beta, double* p) {
    for (auto i = first(); i < n; i += step()) {
        const auto z = product(inverse[i], r[i]);
        p[i] = beta ? valid(z + product(beta, p[i])) : z;
    }
}

// A fixed two-stage reduction. Each block writes a distinct partial sum.
// No floating-point atomics or per-iteration transfers of grid-sized arrays.
struct Sums { double dot, square; };

__device__ Sums add(Sums a, Sums b) {
    return {valid(a.dot + b.dot), valid(a.square + b.square)};
}

__device__ void reduce(Sums value, Sums* partials) {
    __shared__ Sums shared[threads];
    const auto t = threadIdx.x;
    shared[t] = value;
    __syncthreads();
    for (unsigned width = threads / 2; width; width /= 2) {
        if (t < width) shared[t] = add(shared[t], shared[t + width]);
        __syncthreads();
    }
    if (!t) partials[blockIdx.x] = shared[0];
}

__global__ void finish(unsigned count, const Sums* partials, Sums* total) {
    Sums value{};
    for (auto i = threadIdx.x; i < count; i += threads) value = add(value, partials[i]);
    reduce(value, total);
}

__global__ void dot(size_t n, const double* x, const double* y, Sums* partials) {
    Sums value{};
    for (auto i = first(); i < n; i += step())
        value.dot = valid(value.dot + product(x[i], y[i]));
    reduce(value, partials);
}

__global__ void residual(size_t n, const double* rhs, const double* inverse,
                         const double* ap, const double* p, double alpha,
                         double* x, double* r, Sums* partials) {
    Sums value{};
    for (auto i = first(); i < n; i += step()) {
        if (p) {
            x[i] = valid(x[i] + product(alpha, p[i]));
            r[i] = valid(r[i] - product(alpha, ap[i]));
        } else {
            r[i] = valid(rhs[i] - ap[i]);
        }
        const auto z = product(inverse[i], r[i]);
        value = add(value, {product(r[i], z), product(r[i], r[i])});
    }
    reduce(value, partials);
}

wf_field_report_v1 solve(const wf_field_input_v1& a, const wf::FieldSystem& host, double* out) {
    using wf::arithmetic::checked;
    using wf::arithmetic::divide;
    const Sparse sparse(a);
    const auto n = a.nodes;
    const auto count = blocks(n);
    Buffer<uint8_t> fixed(host.fixed);
    Buffer<size_t> pair_ptr(sparse.pair_ptr), neighbor(sparse.neighbor);
    Buffer<size_t> ptr(a.rows ? a.rows + 1 : 0, a.indptr), cols(a.nnz, a.indices);
    Buffer<size_t> col_ptr(sparse.col_ptr), row(sparse.row);
    Buffer<size_t> group_ptr(sparse.group_ptr), member(sparse.member);
    Buffer<double> data(a.nnz, a.data), weights(a.rows, a.row_weights), values(a.rows);
    Buffer<double> mass(sparse.mass), coefficient(sparse.coefficient);
    Buffer<double> grid(n, a.weights), reference(host.reference_weight);
    Buffer<double> rhs(host.rhs), inverse(host.inverse), x(host.initial), r(n), p(n), ap(n);
    Buffer<Sums> partials(count), total(1);
    const Operator op{n, {a.shape_zyx[0], a.shape_zyx[1], a.shape_zyx[2]},
                      grid.get(), reference.get(), fixed.get(), pair_ptr.get(), neighbor.get(),
                      col_ptr.get(), row.get(), coefficient.get(), values.get(), a.pair_weight};

    auto matvec = [&](const double* input) {
        if (a.rows) {
            project<<<blocks(a.rows), threads>>>(a.rows, ptr.get(), cols.get(), data.get(),
                                                weights.get(), input, values.get());
            check(cudaGetLastError());
        }
        const auto groups = sparse.mass.size();
        if (groups) {
            center<<<blocks(groups), threads>>>(groups, group_ptr.get(), member.get(), mass.get(),
                                                weights.get(), values.get());
            check(cudaGetLastError());
        }
        apply<<<count, threads>>>(op, input, ap.get());
        check(cudaGetLastError());
    };
    auto collect = [&]() {
        check(cudaGetLastError());
        finish<<<1, threads>>>(count, partials.get(), total.get());
        check(cudaGetLastError());
        Sums value;
        check(cudaMemcpy(&value, total.get(), sizeof(value), cudaMemcpyDeviceToHost));
        checked(value.dot);
        checked(value.square);
        return value;
    };
    auto update = [&](double alpha) {
        // A zero alpha requests the true residual, never a recurrence step.
        if (!alpha) matvec(x.get());
        residual<<<count, threads>>>(n, rhs.get(), inverse.get(), ap.get(), alpha ? p.get() : nullptr,
                                     alpha, x.get(), r.get(), partials.get());
        return collect();
    };

    dot<<<count, threads>>>(n, rhs.get(), rhs.get(), partials.get());
    const double norm = checked(std::sqrt(collect().dot));
    const double scale = norm ? norm : 1;
    const double tolerance = wf::arithmetic::multiply(a.rtol, scale);
    auto state = update(0);
    size_t iterations = 0;
    double beta = 0;
    while (std::sqrt(state.square) > tolerance && iterations < a.maxiter) {
        require(state.dot > 0, "nonpositive CUDA preconditioned residual");
        direction<<<count, threads>>>(n, inverse.get(), r.get(), beta, p.get());
        check(cudaGetLastError());
        matvec(p.get());
        dot<<<count, threads>>>(n, p.get(), ap.get(), partials.get());
        const auto curvature = collect().dot;
        require(curvature > 0, "nonpositive CUDA PCG curvature");
        const auto next = update(divide(state.dot, curvature));
        ++iterations;
        if (std::sqrt(next.square) <= tolerance || iterations == a.maxiter) {
            state = update(0);
            beta = 0;  // restart if recurrence drift gave a false positive
        } else {
            beta = divide(next.dot, state.dot);
            state = next;
        }
    }
    const auto residual_norm = checked(std::sqrt(state.square));
    check(cudaMemcpy(out, x.get(), n * sizeof(double), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
        checked(out[i]);
        if (host.fixed[i]) out[i] = host.fixed_values[i];
    }
    return {iterations, residual_norm, scale, residual_norm <= tolerance};
}
}  // namespace

extern "C" int wf_field_solve_v1(const wf_field_input_v1* input, double* output,
                                 size_t capacity, wf_field_report_v1* report, char error[256]) {
    if (error) error[0] = '\0';
    try {
        require(input && output && report && capacity >= input->nodes, "invalid CUDA field buffers");
        require(input->device >= 0, "CUDA field requires an explicit device ordinal");
        Device selected(input->device);
        *report = solve(*input, wf::FieldSystem(*input), output);
        return 0;
    } catch (const std::exception& e) {
        if (error) std::snprintf(error, 256, "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error, 256, "unknown CUDA field failure");
    }
    return 1;
}
