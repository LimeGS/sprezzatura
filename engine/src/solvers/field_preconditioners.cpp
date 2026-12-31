#include "field_preconditioners.hpp"

#include "arithmetic.hpp"

#include <algorithm>
#include <bit>
#include <complex>
#include <map>
#include <numbers>
#include <utility>

namespace wf::detail {
namespace {
using namespace arithmetic;
using Complex = std::complex<double>;
using Spectrum = std::vector<Complex>;
using Indices = std::vector<std::size_t>;
constexpr double pi = std::numbers::pi;

// Real orthonormal DCT-II / transpose (point gauge) or DST-I (fixed faces).
// A zero-padded complex DFT handles both transforms. Bluestein's convolution
// handles non-power-of-two lengths without a dense axis matrix or FFT library.
class Axis {
    std::size_t n;
    bool cosine;
    Spectrum work, roots, phase, chirp, kernel;

    void fft(Spectrum& x, bool inverse = false) const {
        const auto size = x.size();
        for (std::size_t i = 1, j = 0; i < size; ++i) {
            auto bit = size >> 1;
            while (j & bit) {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if (i < j) std::swap(x[i], x[j]);
        }
        for (std::size_t half = 1; half < size; half *= 2) {
            const auto stride = size / (2 * half);
            for (std::size_t start = 0; start < size; start += 2 * half) {
                for (std::size_t k = 0; k < half; ++k) {
                    const auto w = roots[k * stride];
                    auto& a = x[start + k];
                    auto& b = x[start + k + half];
                    const auto product = b * (inverse ? std::conj(w) : w);
                    b = a - product;
                    a += product;
                }
            }
        }
        if (inverse)
            for (auto& value : x) value /= static_cast<double>(size);
    }

    void transform() {
        if (chirp.empty()) {
            fft(work);
            return;
        }
        for (std::size_t i = 0; i < chirp.size(); ++i) work[i] *= chirp[i];
        fft(work);
        for (std::size_t i = 0; i < work.size(); ++i) work[i] *= kernel[i];
        fft(work, true);
        for (std::size_t i = 0; i < chirp.size(); ++i) work[i] *= chirp[i];
    }

public:
    Axis(std::size_t extent, bool point) : n(extent), cosine(point) {
        if (n == 1) return;
        require(n && n <= Spectrum().max_size() / 8 - 1, "oversized spectral axis");
        const auto length = 2 * (cosine ? n : n + 1);
        const auto size = std::has_single_bit(length) ? length : std::bit_ceil(2 * length - 1);
        work.resize(size);
        roots.resize(size / 2);
        for (std::size_t k = 0; k < roots.size(); ++k)
            roots[k] = std::polar(1.0, -2 * pi * static_cast<double>(k) / static_cast<double>(size));
        if (size != length) {
            chirp.resize(length);
            kernel.resize(size);
            // Track k^2 modulo 2*length to avoid large angles and overflow.
            for (std::size_t k = 0, square = 0; k < length; ++k) {
                chirp[k] = std::polar(1.0, -pi * static_cast<double>(square) / static_cast<double>(length));
                kernel[k] = std::conj(chirp[k]);
                if (k) kernel[size - k] = kernel[k];
                square = (square + 2 * k + 1) % (2 * length);
            }
            fft(kernel);
        }
        if (cosine) {
            phase.resize(n);
            for (std::size_t k = 0; k < n; ++k)
                phase[k] = std::polar(std::sqrt((k == 0 ? 1.0 : 2.0) / static_cast<double>(n)),
                                      -pi * static_cast<double>(k) / static_cast<double>(length));
        }
    }

    void apply(Vector& x, std::size_t stride, bool transpose) {
        if (n == 1) return;
        const double normalization = std::sqrt(2.0 / static_cast<double>(n + 1));
        for (std::size_t start = 0; start < x.size(); start += stride * n) {
            for (std::size_t offset = start; offset < start + stride; ++offset) {
                std::fill(work.begin(), work.end(), Complex{});
                for (std::size_t k = 0; k < n; ++k) {
                    const double v = x[offset + k * stride];
                    if (cosine) work[k] = transpose ? phase[k] * v : Complex(v);
                    else work[k + 1] = v;
                }
                transform();
                for (std::size_t k = 0; k < n; ++k) {
                    const auto y = cosine ? (transpose ? work[k] : work[k] * phase[k]).real()
                                          : -work[k + 1].imag() * normalization;
                    x[offset + k * stride] = checked(y);
                }
            }
        }
    }
};

class Spectral {
    bool point;
    std::size_t anchor;
    Indices interior;
    Vector inverse;
    std::array<std::size_t, 3> stride{};
    std::vector<Axis> axes;

public:
    Spectral(const wf_field_input_v1& input, const FieldSystem& system,
             wf_field_preconditioner_v1& metadata) {
        const auto& fixed = system.fixed;
        const auto count = static_cast<std::size_t>(std::count(fixed.begin(), fixed.end(), 1));
        point = count == 1;
        anchor = 0;
        double sum = 0;
        for (std::size_t i = 0; i < input.nodes; ++i) sum = checked(sum + input.weights[i]);
        metadata.alpha = divide(sum, static_cast<double>(input.nodes));
        require(metadata.alpha > 0, "nonpositive spectral mean weight");
        if (count == input.nodes) {
            metadata.spectral_kind = WF_SPECTRAL_ALL_FIXED;
            return;
        }
        ShapeZYX shape{input.shape_zyx[0], input.shape_zyx[1], input.shape_zyx[2]};
        if (point) {
            metadata.spectral_kind = WF_SPECTRAL_POINT;
            anchor = static_cast<std::size_t>(std::find(fixed.begin(), fixed.end(), 1) - fixed.begin());
        } else {
            metadata.spectral_kind = WF_SPECTRAL_FACES;
            constexpr auto mask_error = "spectral requires one fixed node, all six faces or all fixed";
            for (auto n : shape) require(n > 2, mask_error);
            for (std::size_t i = 0; i < input.nodes; ++i) {
                const auto z = i / shape[2] / shape[1], y = i / shape[2] % shape[1], x = i % shape[2];
                const bool face = !z || !y || !x || z + 1 == shape[0] ||
                                  y + 1 == shape[1] || x + 1 == shape[2];
                require(static_cast<bool>(fixed[i]) == face, mask_error);
                if (!face) interior.push_back(i);
            }
            for (auto& n : shape) n -= 2;
        }
        inverse.resize(input.nodes - (point ? 0 : count));
        std::size_t step = inverse.size();
        for (std::size_t d = 0; d < 3; ++d) {
            const auto n = shape[d];
            axes.emplace_back(n, point);
            step /= n;
            stride[d] = step;
            Vector eigenvalues(n);
            for (std::size_t k = 0; k < n; ++k) {
                const double angle = pi * static_cast<double>(point ? k : k + 1) /
                                     (2.0 * static_cast<double>(point ? n : n + 1));
                const double sine = std::sin(angle);
                eigenvalues[k] = 4 * sine * sine;
            }
            for (std::size_t i = 0; i < inverse.size(); ++i)
                inverse[i] += eigenvalues[i / step % n];
        }
        // A point gauge removes the constant mode.
        for (std::size_t i = point ? 1 : 0; i < inverse.size(); ++i)
            inverse[i] = divide(1, multiply(metadata.alpha, inverse[i]));
    }

    Vector apply(const Vector& r) {
        if (inverse.empty()) return Vector(r.size());
        Vector x(inverse.size());
        if (point) {
            x = r;
            x[anchor] = 0;
            double sum = 0;
            for (double value : x) sum = checked(sum + value);
            x[anchor] = -sum;
        } else {
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = r[interior[i]];
        }
        for (std::size_t d = 0; d < 3; ++d) axes[d].apply(x, stride[d], false);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = multiply(x[i], inverse[i]);
        for (std::size_t d = 3; d-- > 0;) axes[d].apply(x, stride[d], true);
        if (point) {
            const double offset = x[anchor];
            for (auto& value : x) value = checked(value - offset);
            return x;
        }
        Vector out(r.size());
        for (std::size_t i = 0; i < x.size(); ++i) out[interior[i]] = x[i];
        return out;
    }
};

using SparseRow = std::map<std::size_t, double>;

struct Group {
    double mass = 0;
    SparseRow mean;
};

void accumulate(double& entry, double value) {
    entry = checked(entry + value);
}

// Enforce numerical symmetry by evaluating both triangular entries once.
void outer(Matrix& a, const SparseRow& terms, double weight) {
    for (auto left = terms.begin(); left != terms.end(); ++left) {
        const auto [i, ci] = *left;
        const double factor = multiply(weight, ci);
        for (auto right = left; right != terms.end(); ++right) {
            const auto [j, cj] = *right;
            const auto value = multiply(factor, cj);
            accumulate(a[i][j], value);
            if (i != j) accumulate(a[j][i], value);
        }
    }
}

}  // namespace

Matrix field_matrix(const wf_field_input_v1& input, const FieldSystem& system,
                    Indices& free, wf_field_preconditioner_v1& metadata, const ScanRows& replay) {
    Indices position(input.nodes);
    for (std::size_t i = 0; i < input.nodes; ++i) {
        if (!system.fixed[i]) {
            position[i] = free.size();
            free.push_back(i);
        }
    }
    if (free.empty()) return {};
    Matrix a(free.size());
    const auto diagonal = system.grid.diagonal();
    for (std::size_t i = 0; i < free.size(); ++i) {
        const auto node = free[i];
        const double ref = input.reference_weight ? input.reference_weight[node] : 0;
        a[i][i] = checked(diagonal[node] + ref);
    }
    auto connect = [&](std::size_t i, std::size_t j, double w) {
        if (i == j || system.fixed[i] || system.fixed[j] || !w) return;
        accumulate(a[position[i]][position[j]], -w);
        accumulate(a[position[j]][position[i]], -w);
    };
    const auto weights = system.grid.edge_weights();
    std::size_t step = input.nodes, edge = 0;
    for (auto n : input.shape_zyx) {
        step /= n;
        for (std::size_t i = 0; i < input.nodes; ++i)
            if ((i / step) % n != n - 1) connect(i, i + step, weights[edge++]);
    }
    for (std::size_t k = 0; k < input.pair_count; ++k)
        connect(input.pairs[2 * k], input.pairs[2 * k + 1], input.pair_weight);

    // The prepared hierarchy limits its work separately. Bound fill from
    // arbitrary-width user rows before forming each local normal product.
    constexpr std::size_t dense_limit = 50'000'000;
    std::size_t budget = dense_limit;
    std::map<std::int64_t, Group> groups;
    const auto add_row = [&](double w, std::int64_t label, std::span<const std::size_t> columns,
                             std::span<const double> values) {
        if (!w) return;
        Group* group = label < 0 ? nullptr : &groups[label];
        if (group) accumulate(group->mass, w);  // also counts exterior-only rows
        SparseRow terms;
        for (std::size_t k = 0; k < columns.size(); ++k) {
            const auto node = columns[k];
            if (system.fixed[node] || !values[k]) continue;
            const auto i = position[node];
            terms[i] = values[k];
            if (group) accumulate(group->mean[i], multiply(w, values[k]));
        }
        const auto n = terms.size();
        require(!n || n <= budget / n, "AMG constraint setup work limit");
        budget -= n * n;
        outer(a, terms, w);
    };
    if (replay) {
        require(!input.rows && !input.nnz, "conflicting AMG row sources");
        replay(add_row);
    } else {
        for (std::size_t row = 0; row < input.rows; ++row) {
            const auto start = input.indptr[row], count = input.indptr[row + 1] - start;
            add_row(input.row_weights[row], input.groups[row],
                    std::span(input.indices, input.nnz).subspan(start, count),
                    std::span(input.data, input.nnz).subspan(start, count));
        }
    }
    // Match the reference's limit on dense group projections. This affects
    // only the preconditioner. PCG always applies the original centered rows.
    budget = dense_limit;
    bool projected = true;
    for (const auto& [id, group] : groups) {
        const auto n = group.mean.size();
        if (n && n > budget / n) {
            projected = false;
            break;
        }
        budget -= n * n;
    }
    if (projected)
        for (const auto& [id, group] : groups)
            if (!group.mean.empty()) outer(a, group.mean, divide(-1, group.mass));
    metadata.projected_groups = projected;
    for (auto& row : a) std::erase_if(row, [](const auto& entry) { return entry.second == 0; });
    return a;
}

namespace {
struct PackedMultigrid {
    Indices free;
    CycleInto cycle;
    Vector b;
    Vector correction;

    PackedMultigrid(Indices nodes, CycleInto fn)
        : free(std::move(nodes)), cycle(std::move(fn)), b(free.size()), correction(free.size()) {}
};

Cycle multigrid(bool geometric, const wf_field_input_v1& input, const FieldSystem& system,
                wf_field_preconditioner_v1& metadata, const ScanRows& replay) {
    Indices free;
    auto a = field_matrix(input, system, free, metadata, replay);
    if (free.empty()) return [](const Vector& r) { return Vector(r.size()); };
    const ShapeZYX shape{input.shape_zyx[0],input.shape_zyx[1],input.shape_zyx[2]};
    auto cycle = geometric ? geometric_cycle_into(std::move(a),shape,free)
                           : make_cycle_into(std::move(a));
    auto state = std::make_shared<PackedMultigrid>(std::move(free), std::move(cycle));
    return [state = std::move(state)](const Vector& r) {
        const auto count = state->free.size();
        for (std::size_t i = 0; i < count; ++i) state->b[i] = r[state->free[i]];
        state->cycle(state->b, state->correction);
        Vector out(r.size());
        for (std::size_t i = 0; i < count; ++i) out[state->free[i]] = state->correction[i];
        return out;
    };
}
}  // namespace

Cycle field_preconditioner(const wf_field_input_v1& input, const FieldSystem& system,
                           int policy, wf_field_preconditioner_v1& metadata, const ScanRows& replay) {
    if (policy == WF_FIELD_AUTO) {
        const auto weights = system.grid.edge_weights();
        const bool uniform = !weights.empty() && std::all_of(weights.begin(),weights.end(),
            [&](double w) { return w == weights.front(); });
        policy = uniform && !input.pair_count && !input.reference && !system.constraints && !replay &&
                 std::count(system.fixed.begin(),system.fixed.end(),1)==1 &&
                 std::all_of(input.weights,input.weights+input.nodes,
                             [&](double w) { return w==input.weights[0]; })
                     ? WF_FIELD_SPECTRAL : WF_FIELD_JACOBI;
    }
    if (policy == WF_FIELD_JACOBI) return {};
    if (policy == WF_FIELD_AMG || policy == WF_FIELD_GEOMETRIC)
        return multigrid(policy == WF_FIELD_GEOMETRIC,input,system,metadata,replay);
    require(policy == WF_FIELD_SPECTRAL, "unknown CPU field preconditioner");
    auto spectral = std::make_shared<Spectral>(input, system, metadata);
    return [spectral](const Vector& r) { return spectral->apply(r); };
}
}  // namespace wf::detail
