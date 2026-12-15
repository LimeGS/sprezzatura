#include "wf/field.hpp"
#include "wf/field_cells.h"

#include "../../src/solvers/arithmetic.hpp"
#include "../../src/solvers/field_cells.hpp"
#include "../../src/solvers/gauge.hpp"
#include "../../src/solvers/field_replay_cuda.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <map>
#include <numeric>
#include <optional>
#include <type_traits>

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
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&) = delete;
    Device& operator=(Device&&) = delete;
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

// The v1 host ABI carries doubles. Narrow only the Krylov state, never the
// fixed values, reduced right hand side or the original operator used for
// the stopping decision. Reject a nonzero scalar rounded to zero.
template<class Real> Real scalar(double x) {
    if constexpr (std::is_same_v<Real, float>) {
        require(x == 0 || (std::abs(x) >= FLT_MIN && std::abs(x) <= FLT_MAX),
                "CUDA operand outside normal float32 range");
    }
    return static_cast<Real>(x);
}

template<class Real> Buffer<Real> upload(const wf::Vector& host) {
    if constexpr (std::is_same_v<Real, double>) {
        return Buffer<double>(host);
    } else {
        std::vector<Real> values(host.size());
        std::transform(host.begin(), host.end(), values.begin(), scalar<Real>);
        return Buffer<Real>(values);
    }
}

template<class Real> void download(const Buffer<Real>& x, double* out, size_t n) {
    if constexpr (std::is_same_v<Real, double>) {
        check(cudaMemcpy(out, x.get(), n * sizeof(double), cudaMemcpyDeviceToHost));
    } else {
        std::vector<Real> values(n);
        check(cudaMemcpy(values.data(), x.get(), n * sizeof(Real), cudaMemcpyDeviceToHost));
        std::copy(values.begin(), values.end(), out);
    }
}

// Reject unrepresentable coefficients even on a zero-step solve. A row
// such as [1, -1 + 2^-30] can lose the only anchor on the constant mode.
// If that gauge relies on the CSR, also test its response on the device.
bool validate_fp32(const wf_field_input_v1& a, const wf::FieldSystem& host) {
    wf::require_constraint_arithmetic();
    if (a.pair_count) scalar<float>(a.pair_weight);
    for (auto w : host.grid.edge_weights()) scalar<float>(w);
    for (auto w : host.reference_weight) scalar<float>(w);
    for (size_t i = 0; i < a.rows; ++i) scalar<float>(a.row_weights[i]);
    for (size_t j = 0; j < a.nnz; ++j) scalar<float>(a.data[j]);
    if (std::any_of(host.fixed.begin(), host.fixed.end(), [](auto f) { return f != 0; }) ||
        std::any_of(host.reference_weight.begin(), host.reference_weight.end(), [](auto w) { return w > 0; }))
        return false;
    const auto row = [&](size_t i) {
        return std::span(a.data, a.nnz).subspan(a.indptr[i], a.indptr[i + 1] - a.indptr[i]);
    };
    require(wf::absolute_witness<float>(a.rows, a.row_weights, a.groups, row), "lost FP32 constraint gauge");
    return true;
}

// Convert every transpose/scatter into stable gathers once on the host.
// Keeping both orientations of each pair preserves duplicate multiplicity.
struct Sparse {
    Indices pair_ptr, neighbor, col_ptr, row, group_ptr, member;
    wf::Vector coefficient, mass;
    std::vector<float> mass32;

    Sparse(const wf_field_input_v1& a, bool fp32) {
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
            float rounded = 0;
            for (auto i : rows) {
                member.push_back(i);
                total += a.row_weights[i];  // already checked by ConsensusOperator
                if (fp32) rounded += scalar<float>(a.row_weights[i]);
            }
            if (fp32) {
                require(std::isfinite(rounded), "nonfinite FP32 group mass");
                mass32.push_back(rounded);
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

__device__ float valid(float x) {
    return isfinite(x) && (x == 0 || fabsf(x) >= FLT_MIN) ? x : CUDART_NAN_F;
}

template<class Real> __device__ Real operand(double x) {
    if constexpr (std::is_same_v<Real, float>) {
        if (x != 0 && !(fabs(x) >= FLT_MIN && fabs(x) <= FLT_MAX)) return CUDART_NAN_F;
    }
    return static_cast<Real>(x);
}

template<class Real> __device__ Real product(Real x, Real y) {
    const Real z = valid(x * y);
    return z == 0 && x != 0 && y != 0 ? static_cast<Real>(CUDART_NAN) : z;
}

// The scratch arrays are shared between rounded search products and the
// full precision residual. Widening a rounded product to double is exact.
template<class Math, class Real>
__global__ void project(size_t rows, const size_t* ptr, const size_t* cols,
                        const double* data, const double* weights,
                        const Real* x, double* values) {
    for (auto i = first(); i < rows; i += step()) {
        Math total = 0;
        for (auto j = ptr[i]; j < ptr[i + 1]; ++j)
            total = valid(total + product(operand<Math>(data[j]), Math(x[cols[j]])));
        values[i] = product(operand<Math>(weights[i]), total);
    }
}

template<class Math>
__global__ void center(size_t groups, const size_t* ptr, const size_t* member,
                       const Math* mass, const double* weights, double* values) {
    // Groups are disjoint. Walk each in input order, including exterior-only rows.
    for (auto i = first(); i < groups; i += step()) {
        if (!mass[i]) continue;
        Math total = 0;
        for (auto j = ptr[i]; j < ptr[i + 1]; ++j)
            total = valid(total + Math(values[member[j]]));
        Math mean = valid(total / mass[i]);
        if (mean == 0 && total != 0) mean = static_cast<Math>(CUDART_NAN);
        bool invalid = false;
        for (auto j = ptr[i]; j < ptr[i + 1]; ++j) {
            const auto r = member[j];
            values[r] = valid(Math(values[r]) - product(operand<Math>(weights[r]), mean));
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
    const double *coefficient, *values, *replayed;
    double lambda;
};

// Weighted products of the cell rows. The transpose gathers them in apply.
template<class Real>
__global__ void project_cells(size_t rows, wf::cells::View<Real> a, const Real* x) {
    for (auto i = first(); i < rows; i += step()) a.values[i] = wf::cells::row_value(a, i, x);
}

template<class Math, class Real>
__global__ void apply(Operator a, wf::cells::View<Real> cells, const Real* x, double* out) {
    for (auto i = first(); i < a.n; i += step()) {
        Math sum = 0;
        const Math xi = x[i];
        auto stride = a.n;
        bool low[3];
        for (int d = 0; d < 3; ++d) {
            stride /= a.shape[d];
            const auto position = (i / stride) % a.shape[d];
            low[d] = position != 0;
            for (int side = 0; side < 2; ++side) {
                if (side ? !position : position + 1 == a.shape[d]) continue;
                const auto j = side ? i - stride : i + stride;
                const Math w = operand<Math>(0.5 * a.weights[i] + 0.5 * a.weights[j]);
                sum = valid(sum + product(w, valid(xi - Math(x[j]))));
            }
        }
        if (a.pair_ptr)
            for (auto k = a.pair_ptr[i]; k < a.pair_ptr[i + 1]; ++k)
                sum = valid(sum + product(operand<Math>(a.lambda), valid(xi - Math(x[a.neighbor[k]]))));
        if (a.col_ptr) {
            Math contribution = 0;
            for (auto k = a.col_ptr[i]; k < a.col_ptr[i + 1]; ++k)
                contribution = valid(contribution + product(operand<Math>(a.coefficient[k]),
                                                            Math(a.values[a.row[k]])));
            sum = valid(sum + contribution);
        }
        if (a.replayed) sum = valid(sum + Math(a.replayed[i]));
        if (cells.cell_ptr)
            sum = valid(sum + Math(wf::cells::gather(cells, i, low[0], low[1], low[2])));
        if (a.reference) sum = valid(sum + product(operand<Math>(a.reference[i]), xi));
        out[i] = a.fixed[i] && isfinite(sum) ? 0 : sum;
    }
}

template<class Real>
__global__ void direction(size_t n, const Real* inverse, const Real* r,
                          Real beta, Real* p) {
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

template<class Real>
__global__ void dot(size_t n, const Real* x, const double* y, Sums* partials) {
    Sums value{};
    for (auto i = first(); i < n; i += step())
        value.dot = valid(value.dot + product(double(x[i]), y[i]));
    reduce(value, partials);
}

template<class Real>
__global__ void residual(size_t n, const double* rhs, const Real* inverse,
                         const double* ap, const Real* p, Real alpha,
                         Real* x, Real* r, Sums* partials) {
    Sums value{};
    for (auto i = first(); i < n; i += step()) {
        double error;
        if (p) {
            x[i] = valid(x[i] + product(alpha, p[i]));
            r[i] = valid(r[i] - product(alpha, Real(ap[i])));
            error = r[i];
        } else {
            error = valid(rhs[i] - ap[i]);
            r[i] = operand<Real>(error);
        }
        const auto z = product(inverse[i], r[i]);
        value = add(value, {product(double(r[i]), double(z)), product(error, error)});
    }
    reduce(value, partials);
}

// With cell rows, a holds only the rows kept in CSR form. The host system
// keeps every original row for the right-hand side and the fresh residual.
template<class Real>
wf_field_report_v1 solve(const wf_field_input_v1& original, const wf_field_cells_v1* described,
                         const wf::FieldSystem& host, double* out,
                         const wf::detail::FieldReplay* replay = nullptr) {
    using wf::arithmetic::checked;
    using wf::arithmetic::divide;
    const bool check_gauge = std::is_same_v<Real, float> && validate_fp32(original, host);
    std::optional<wf::cells::Packed<Real>> packed;
    if (described) packed.emplace(original, *described);
    const auto& a = packed ? packed->remainder : original;
    const Sparse sparse(a, std::is_same_v<Real, float>);
    const auto n = a.nodes;
    const auto count = blocks(n);
    Buffer<uint8_t> fixed(host.fixed);
    Buffer<size_t> pair_ptr(sparse.pair_ptr), neighbor(sparse.neighbor);
    Buffer<size_t> ptr(a.rows ? a.rows + 1 : 0, a.indptr), cols(a.nnz, a.indices);
    Buffer<size_t> col_ptr(sparse.col_ptr), row(sparse.row);
    Buffer<size_t> group_ptr(sparse.group_ptr), member(sparse.member);
    Buffer<double> data(a.nnz, a.data), weights(a.rows, a.row_weights), values(a.rows);
    Buffer<double> mass(sparse.mass), coefficient(sparse.coefficient);
    Buffer<float> mass32(sparse.mass32);
    Buffer<double> grid(n, a.weights), reference(host.reference_weight);
    Buffer<double> rhs(host.rhs), ap(n), replayed(replay ? n : 0);
    wf::Vector replay_input(replay ? n : 0);
    auto inverse = upload<Real>(host.inverse);
    auto x = upload<Real>(host.initial);
    Buffer<Real> r(n), p(n);
    Buffer<Sums> partials(count), total(1);
    const size_t cell_rows = packed ? packed->rows() : 0;
    // Upload from the host layout without another host copy, then release it.
    using Layout = wf::cells::Packed<Real>;
    auto count_of = [&](auto member) { return packed ? ((*packed).*member).size() : size_t{0}; };
    auto data_of = [&](auto member) { return packed ? ((*packed).*member).data() : nullptr; };
    Buffer<uint32_t> cell_ptr(count_of(&Layout::cell_ptr), data_of(&Layout::cell_ptr));
    Buffer<uint32_t> cell_base(count_of(&Layout::base), data_of(&Layout::base));
    Buffer<uint32_t> as_first(count_of(&Layout::as_first), data_of(&Layout::as_first));
    Buffer<uint32_t> as_second(count_of(&Layout::as_second), data_of(&Layout::as_second));
    Buffer<uint32_t> cell_first(count_of(&Layout::first), data_of(&Layout::first));
    Buffer<uint32_t> cell_second(count_of(&Layout::second), data_of(&Layout::second));
    Buffer<Real> cell_weights(count_of(&Layout::weights), data_of(&Layout::weights));
    Buffer<Real> cell_row_weights(count_of(&Layout::row_weights), data_of(&Layout::row_weights));
    if (packed) {
        for (auto* v : {&packed->cell_ptr, &packed->base, &packed->as_first, &packed->as_second,
                        &packed->first, &packed->second}) std::vector<uint32_t>().swap(*v);
        std::vector<Real>().swap(packed->weights);
        std::vector<Real>().swap(packed->row_weights);
    }
    Buffer<Real> cell_values(cell_rows);
    const wf::cells::View<Real> cells{a.shape_zyx[1] * a.shape_zyx[2], a.shape_zyx[2], cell_ptr.get(),
                                      cell_base.get(), as_first.get(), as_second.get(), cell_weights.get(),
                                      cell_first.get(), cell_second.get(), cell_row_weights.get(),
                                      cell_values.get()};
    const Operator op{n, {a.shape_zyx[0], a.shape_zyx[1], a.shape_zyx[2]},
                      grid.get(), reference.get(), fixed.get(), pair_ptr.get(), neighbor.get(),
                      col_ptr.get(), row.get(), coefficient.get(), values.get(), replayed.get(), a.pair_weight};

    auto matvec = [&](const Real* input, auto group_mass) {
        using Math = std::remove_pointer_t<decltype(group_mass)>;
        if (a.rows) {
            project<Math><<<blocks(a.rows), threads>>>(a.rows, ptr.get(), cols.get(), data.get(),
                                                       weights.get(), input, values.get());
            check(cudaGetLastError());
        }
        const auto groups = sparse.mass.size();
        if (groups) {
            center<Math><<<blocks(groups), threads>>>(groups, group_ptr.get(), member.get(), group_mass,
                                                      weights.get(), values.get());
            check(cudaGetLastError());
        }
        if (cell_rows) {
            // Cell rows use the iteration precision. The fresh residual never takes this path.
            project_cells<<<blocks(cell_rows), threads>>>(cell_rows, cells, input);
            check(cudaGetLastError());
        }
        // The grid, reduction and Krylov vectors stay on device. Transfer
        // one crop and its centered row product, independent of row count.
        if constexpr (std::is_same_v<Real, double>) {
            if (replay) {
                check(cudaMemcpy(replay_input.data(), input, n * sizeof(double), cudaMemcpyDeviceToHost));
                const auto result = replay->matvec(replay_input);
                check(cudaMemcpy(replayed.get(), result.data(), n * sizeof(double), cudaMemcpyHostToDevice));
            }
        }
        apply<Math><<<count, threads>>>(op, cells, input, ap.get());
        check(cudaGetLastError());
    };
    // Fresh product of the original binary64 rows on the host.
    auto host_product = [&]() {
        wf::Vector iterate(n);
        download(x, iterate.data(), n);
        const auto product = host.matvec(iterate);
        check(cudaMemcpy(ap.get(), product.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    };
    auto search_product = [&]() {
        if constexpr (std::is_same_v<Real, float>) matvec(p.get(), mass32.get());
        else matvec(p.get(), mass.get());
    };
    auto collect = [&](bool defer_dot = false) {
        check(cudaGetLastError());
        finish<<<1, threads>>>(count, partials.get(), total.get());
        check(cudaGetLastError());
        Sums value;
        check(cudaMemcpy(&value, total.get(), sizeof(value), cudaMemcpyDeviceToHost));
        // The FP64 true norm decides success independently of whether its
        // residual fits a subsequent FP32 step. Check that dot on restart.
        if (!defer_dot) checked(value.dot);
        checked(value.square);
        return value;
    };
    auto update = [&](double alpha) {
        // A zero alpha requests the true residual, never a recurrence step.
        if (!alpha) {
            if (cell_rows) host_product();
            else matvec(x.get(), mass.get());
        }
        residual<<<count, threads>>>(n, rhs.get(), inverse.get(), ap.get(), alpha ? p.get() : nullptr,
                                     scalar<Real>(alpha), x.get(), r.get(), partials.get());
        return collect(std::is_same_v<Real, float>);
    };

    if (check_gauge) {
        std::vector<Real> ones(n, 1);
        check(cudaMemcpy(p.get(), ones.data(), n * sizeof(Real), cudaMemcpyHostToDevice));
        search_product();
        dot<<<count, threads>>>(n, ap.get(), ap.get(), partials.get());
        require(collect().dot > 0, "lost FP32 normal-equation gauge");
    }
    dot<<<count, threads>>>(n, rhs.get(), rhs.get(), partials.get());
    const double norm = checked(std::sqrt(collect().dot));
    const double scale = norm ? norm : 1;
    const double tolerance = wf::arithmetic::multiply(a.rtol, scale);
    auto state = update(0);
    size_t iterations = 0;
    double beta = 0;
    while (std::sqrt(state.square) > tolerance && iterations < a.maxiter) {
        require(checked(state.dot) > 0, "nonpositive CUDA preconditioned residual");
        direction<<<count, threads>>>(n, inverse.get(), r.get(), scalar<Real>(beta), p.get());
        check(cudaGetLastError());
        search_product();
        dot<<<count, threads>>>(n, p.get(), ap.get(), partials.get());
        const auto curvature = collect().dot;
        require(curvature > 0, "nonpositive CUDA PCG curvature");
        const auto next = update(divide(state.dot, curvature));
        ++iterations;
        if (std::sqrt(next.square) <= tolerance || iterations == a.maxiter) {
            state = update(0);
            beta = 0;  // restart if recurrence drift gave a false positive
        } else {
            beta = divide(checked(next.dot), state.dot);
            state = next;
        }
    }
    const auto residual_norm = checked(std::sqrt(state.square));
    download(x, out, n);
    for (size_t i = 0; i < n; ++i) {
        checked(out[i]);
        if (host.fixed[i]) out[i] = host.fixed_values[i];
    }
    return {iterations, residual_norm, scale, residual_norm <= tolerance};
}

template<class Real>
int dispatch(const wf_field_input_v1* input, double* output, size_t capacity,
             wf_field_report_v1* report, char error[256], const wf_field_cells_v1* cells = nullptr,
             bool described = false) {
    if (error) error[0] = '\0';
    try {
        require(input && output && report && capacity >= input->nodes, "invalid CUDA field buffers");
        require(input->device >= 0, "CUDA field requires an explicit device ordinal");
        require(!described || cells, "missing cell row description");
        Device selected(input->device);
        *report = solve<Real>(*input, cells, wf::FieldSystem(*input), output);
        return 0;
    } catch (const std::exception& e) {
        if (error) std::snprintf(error, 256, "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error, 256, "unknown CUDA field failure");
    }
    return 1;
}
}  // namespace

extern "C" int wf_cuda_get_identity_v1(int ordinal, wf_cuda_identity_v1* result, char error[256]) {
    if (error) error[0] = '\0';
    try {
        require(ordinal >= 0 && result, "invalid CUDA identity request");
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, ordinal));
        wf_cuda_identity_v1 info{};
        static_assert(sizeof(info.uuid) == sizeof(properties.uuid.bytes));
        std::copy_n(properties.uuid.bytes, sizeof(info.uuid), info.uuid);
        info.major = properties.major;
        info.minor = properties.minor;
        check(cudaRuntimeGetVersion(&info.runtime_version));
        check(cudaDriverGetVersion(&info.driver_version));
        *result = info;
        return 0;
    } catch (const std::exception& e) {
        if (error) std::snprintf(error, 256, "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error, 256, "unknown CUDA identity failure");
    }
    return 1;
}

extern "C" int wf_field_solve_v1(const wf_field_input_v1* input, double* output,
                                 size_t capacity, wf_field_report_v1* report, char error[256]) {
    return dispatch<double>(input, output, capacity, report, error);
}

extern "C" int wf_field_solve_fp32_v1(const wf_field_input_v1* input, double* output,
                                      size_t capacity, wf_field_report_v1* report, char error[256]) {
    return dispatch<float>(input, output, capacity, report, error);
}

extern "C" int wf_field_solve_cells_v1(const wf_field_input_v1* input, const wf_field_cells_v1* cells,
                                       double* output, size_t capacity, wf_field_report_v1* report,
                                       char error[256]) {
    return dispatch<double>(input, output, capacity, report, error, cells, true);
}

extern "C" int wf_field_solve_cells_fp32_v1(const wf_field_input_v1* input, const wf_field_cells_v1* cells,
                                            double* output, size_t capacity, wf_field_report_v1* report,
                                            char error[256]) {
    return dispatch<float>(input, output, capacity, report, error, cells, true);
}

extern "C" int wf_field_solve_replay_v1(const wf_field_input_v1* input, const void* source,
                                        wf_replay_visit_v1 visit, double* output, size_t capacity,
                                        wf_field_report_v1* report, char error[256]) {
    if (error) error[0] = 0;
    try {
        require(input && output && report && capacity >= input->nodes, "invalid CUDA replay buffers");
        require(input->device >= 0 && !input->rows && !input->nnz, "expected CUDA with external rows");
        const wf::detail::PluginReplay replay(source, visit, input->nodes);
        Device selected(input->device);
        *report = solve<double>(*input, nullptr, replay.prepare(*input), output, &replay);
        return 0;
    } catch (const std::exception& e) {
        if (error) std::snprintf(error, 256, "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error, 256, "unknown CUDA replay failure");
    }
    return 1;
}
