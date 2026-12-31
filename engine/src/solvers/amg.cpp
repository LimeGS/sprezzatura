#include "amg.hpp"

#include "arithmetic.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <utility>

namespace wf {
namespace {
using namespace arithmetic;
using Indices = std::vector<std::size_t>;
// Ordered sparse rows give stable matching ties and summation order. Count
// entries over the whole build, even when an intermediate matrix is freed.
using detail::CsrMatrix;
using detail::Matrix;
constexpr std::size_t coarse_limit = 64;

CsrMatrix to_csr(const Matrix& a, std::size_t cols = 0) {
    CsrMatrix csr;
    csr.cols = cols ? cols : a.size();
    csr.row_ptr.reserve(a.size() + 1);
    std::size_t total = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        total += a[i].size();
        csr.row_ptr.push_back(total);
    }
    csr.col_idx.reserve(total);
    csr.values.reserve(total);
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (const auto& [j, v] : a[i]) {
            csr.col_idx.push_back(j);
            csr.values.push_back(v);
        }
    }
    return csr;
}

Matrix to_matrix(const CsrMatrix& csr) {
    Matrix out(csr.rows());
    for (std::size_t i = 0; i < csr.rows(); ++i) {
        auto& row = out[i];
        for (std::size_t e = csr.row_ptr[i]; e < csr.row_ptr[i + 1]; ++e) {
            row.emplace_hint(row.end(), csr.col_idx[e], csr.values[e]);
        }
    }
    return out;
}

struct SparseAccumulator {
    Vector values;
    Indices marks;
    Indices cols;
    std::size_t stamp = 0;

    void prepare(std::size_t width) {
        if (values.size() < width) {
            values.resize(width, 0.0);
            marks.resize(width, 0);
        }
    }

    void reset() {
        cols.clear();
        if (++stamp == 0) {
            std::fill(marks.begin(), marks.end(), 0);
            stamp = 1;
        }
    }
};

struct Setup {
    std::size_t entries = 1 << 20;
    std::size_t additions = 1 << 24;
    SparseAccumulator scratch;

    void add(Matrix& a, std::size_t i, std::size_t j, double value) {
        require(additions != 0, "AMG setup work limit");
        --additions;
        auto [it, fresh] = a[i].try_emplace(j, 0.0);
        if (fresh) {
            require(entries != 0, "AMG hierarchy fill limit");
            --entries;
        }
        it->second = checked(it->second + value);
    }

    void accumulate(std::size_t col, double value) {
        require(additions != 0, "AMG setup work limit");
        --additions;
        if (scratch.marks[col] != scratch.stamp) {
            require(entries != 0, "AMG hierarchy fill limit");
            --entries;
            scratch.marks[col] = scratch.stamp;
            scratch.values[col] = checked(0.0 + value);
            scratch.cols.push_back(col);
        } else {
            scratch.values[col] = checked(scratch.values[col] + value);
        }
    }

    CsrMatrix assemble(const std::vector<Row>& rows, const std::vector<bool>& fixed, Indices& free) {
        Indices index(fixed.size());
        for (std::size_t i = 0; i < fixed.size(); ++i) {
            if (!fixed[i]) {
                index[i] = free.size();
                free.push_back(i);
            }
        }
        Matrix a(free.size());
        std::vector<bool> grounded(free.size());
        for (const auto& row : rows) {
            const auto c = row.terms.front().coefficient;
            require(row.terms.size() == 1 ||
                    (row.terms.size() == 2 && row.terms.back().coefficient == -c),
                    "AMG requires scalar rows or differences");
            const double g = multiply(multiply(row.weight, c), c);
            for (std::size_t k = 0; k < row.terms.size(); ++k) {
                const auto node = row.terms[k].index;
                if (fixed[node]) continue;
                const auto i = index[node];
                add(a, i, i, g);
                if (row.terms.size() == 1) {
                    grounded[i] = true;
                } else {
                    const auto j = row.terms[1 - k].index;
                    if (fixed[j]) grounded[i] = true;
                    else add(a, i, index[j], -g);
                }
            }
        }
        // A positive diagonal alone cannot exclude floating connected components.
        Indices queue;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (grounded[i]) queue.push_back(i);
        for (std::size_t k = 0; k < queue.size(); ++k) {
            for (auto [j, value] : a[queue[k]]) {
                if (value < 0 && !grounded[j]) {
                    grounded[j] = true;
                    queue.push_back(j);
                }
            }
        }
        require(queue.size() == a.size(), "AMG requires a ground in every free component");
        return to_csr(a, a.size());
    }

    CsrMatrix galerkin(const CsrMatrix& a, const CsrMatrix& p, std::size_t size) {
        scratch.prepare(size);
        std::vector<std::vector<std::pair<std::size_t, double>>> buckets(size);
        // Contract P^T (A P) a fine row at a time. Bound even a dense product.
        const auto n = a.rows();
        for (std::size_t i = 0; i < n; ++i) {
            scratch.reset();
            for (std::size_t ea = a.row_ptr[i]; ea < a.row_ptr[i + 1]; ++ea) {
                const auto j = a.col_idx[ea];
                const double v = a.values[ea];
                for (std::size_t ep = p.row_ptr[j]; ep < p.row_ptr[j + 1]; ++ep) {
                    accumulate(p.col_idx[ep], multiply(v, p.values[ep]));
                }
            }
            std::sort(scratch.cols.begin(), scratch.cols.end());
            for (std::size_t ep = p.row_ptr[i]; ep < p.row_ptr[i + 1]; ++ep) {
                const auto j = p.col_idx[ep];
                const double v = p.values[ep];
                auto& bucket = buckets[j];
                for (const auto k : scratch.cols) {
                    require(additions != 0, "AMG setup work limit");
                    --additions;
                    bucket.emplace_back(k, multiply(v, scratch.values[k]));
                }
            }
        }
        CsrMatrix coarse;
        coarse.cols = size;
        coarse.row_ptr.reserve(size + 1);
        for (std::size_t i = 0; i < size; ++i) {
            scratch.reset();
            for (const auto& [k, val] : buckets[i]) {
                if (scratch.marks[k] != scratch.stamp) {
                    require(entries != 0, "AMG hierarchy fill limit");
                    --entries;
                    scratch.marks[k] = scratch.stamp;
                    scratch.values[k] = checked(0.0 + val);
                    scratch.cols.push_back(k);
                } else {
                    scratch.values[k] = checked(scratch.values[k] + val);
                }
            }
            buckets[i].clear();
            buckets[i].shrink_to_fit();
            std::sort(scratch.cols.begin(), scratch.cols.end());
            for (const auto k : scratch.cols) {
                coarse.col_idx.push_back(k);
                coarse.values.push_back(scratch.values[k]);
            }
            coarse.row_ptr.push_back(coarse.col_idx.size());
        }
        for (std::size_t i = 0; i < size; ++i) {
            for (std::size_t e = coarse.row_ptr[i]; e < coarse.row_ptr[i + 1]; ++e) {
                const auto j = coarse.col_idx[e];
                if (j <= i) continue;
                const auto begin = coarse.col_idx.begin() + static_cast<std::ptrdiff_t>(coarse.row_ptr[j]);
                const auto end = coarse.col_idx.begin() + static_cast<std::ptrdiff_t>(coarse.row_ptr[j + 1]);
                const auto it = std::lower_bound(begin, end, i);
                require(it != end && *it == i, "asymmetric AMG Galerkin sparsity");
                const auto other = static_cast<std::size_t>(it - coarse.col_idx.begin());
                const double avg = multiply(0.5, checked(coarse.values[e] + coarse.values[other]));
                coarse.values[e] = coarse.values[other] = avg;
            }
        }
        return coarse;
    }
};

Vector diagonal(const CsrMatrix& a) {
    const auto n = a.rows();
    Vector d(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto begin = a.col_idx.begin() + static_cast<std::ptrdiff_t>(a.row_ptr[i]);
        const auto end = a.col_idx.begin() + static_cast<std::ptrdiff_t>(a.row_ptr[i + 1]);
        const auto it = std::lower_bound(begin, end, i);
        require(it != end && *it == i, "nonpositive AMG diagonal");
        const auto val = a.values[static_cast<std::size_t>(it - a.col_idx.begin())];
        require(val > 0, "nonpositive AMG diagonal");
        d[i] = val;
    }
    return d;
}

void product_into(const CsrMatrix& a, const Vector& x, Vector& out) {
    const auto n = a.rows();
    const auto* row_ptr = a.row_ptr.data();
    const auto* col_idx = a.col_idx.data();
    const auto* values = a.values.data();
    const auto* xp = x.data();
    auto* yp = out.data();
    for (std::size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        const auto end = row_ptr[i + 1];
        for (std::size_t e = row_ptr[i]; e < end; ++e) {
            sum = checked(sum + multiply(values[e], xp[col_idx[e]]));
        }
        yp[i] = sum;
    }
}

struct Aggregates {
    Indices ids;
    std::size_t size;
};

// Match the strong graph in parallel rounds, then attach remaining nodes
// to their strongest matched neighbour. A tie goes to the last column.
Aggregates pairwise(const CsrMatrix& a, std::size_t seed) {
    const auto n = a.rows();
    const auto d = diagonal(a);
    Vector threshold(n);
    auto strength = [&](std::size_t i, std::size_t j, double value) {
        // Preserve the ordinary operation order, but avoid squaring the
        // global weight scale if that intermediate could leave FP64 range.
        const auto exponent = std::ilogb(d[i]) + std::ilogb(d[j]);
        const bool safe = exponent >= std::numeric_limits<double>::min_exponent - 1
                       && exponent < std::numeric_limits<double>::max_exponent - 1;
        const auto divisor = safe ? std::sqrt(multiply(d[i], d[j]))
                                  : multiply(std::sqrt(d[i]), std::sqrt(d[j]));
        return divide(-value, divisor);
    };
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t e = a.row_ptr[i]; e < a.row_ptr[i + 1]; ++e) {
            const double v = a.values[e];
            if (v < 0) threshold[i] = std::max(threshold[i], strength(i, a.col_idx[e], v));
        }
        threshold[i] = multiply(0.25, threshold[i]);
    }
    Indices partner(n, n);
    auto best = [&](std::size_t i, bool join) {
        std::size_t choice = n;
        double top = 0;
        for (std::size_t e = a.row_ptr[i]; e < a.row_ptr[i + 1]; ++e) {
            const auto j = a.col_idx[e];
            const double v = a.values[e];
            if (v >= 0 || (partner[j] != n) != join) continue;
            double score = strength(i, j, v);
            if (score < threshold[i]) continue;
            if (!join) {
                const auto hash = std::min(i, j) * 2654435761ULL + std::max(i, j) * 97531ULL + seed * 7919;
                score = multiply(score, 1 + static_cast<double>(hash % 1000003) * (0.1 / 1000003.0));
            }
            if (score >= top) {
                choice = j;
                top = score;
            }
        }
        return choice;
    };
    for (int round = 0; round < 6; ++round) {
        Indices choice(n, n);
        for (std::size_t i = 0; i < n; ++i)
            if (partner[i] == n) choice[i] = best(i, false);
        bool paired = false;
        for (std::size_t i = 0; i < n; ++i) {
            if (choice[i] < n && choice[choice[i]] == i) {
                partner[i] = choice[i];
                paired = true;
            }
        }
        if (!paired) break;
    }
    Indices ids(n), compressed(n, n);
    std::size_t size = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto j = partner[i] == n ? best(i, true) : i;
        ids[i] = j == n ? i : std::min(j, partner[j]);
        compressed[ids[i]] = 0;
    }
    for (auto& id : compressed) if (id != n) id = size++;
    for (auto& id : ids) id = compressed[id];
    return {std::move(ids), size};
}

Aggregates aggregate(const CsrMatrix& a, std::size_t depth, Setup& setup) {
    Indices ids(a.rows());
    std::iota(ids.begin(), ids.end(), 0);
    CsrMatrix reduced;
    const CsrMatrix* current = &a;
    std::size_t size = 0;
    for (std::size_t k = 0; k < 3; ++k) {
        auto step = pairwise(*current, 10 * depth + k);
        for (auto& id : ids) id = step.ids[id];
        size = step.size;
        if (k == 2) break;
        setup.scratch.prepare(size);
        std::vector<std::vector<std::pair<std::size_t, double>>> buckets(size);
        for (std::size_t i = 0; i < current->rows(); ++i) {
            auto& bucket = buckets[step.ids[i]];
            for (std::size_t e = current->row_ptr[i]; e < current->row_ptr[i + 1]; ++e) {
                require(setup.additions != 0, "AMG setup work limit");
                --setup.additions;
                bucket.emplace_back(step.ids[current->col_idx[e]], current->values[e]);
            }
        }
        CsrMatrix next;
        next.cols = size;
        next.row_ptr.reserve(size + 1);
        for (std::size_t i = 0; i < size; ++i) {
            setup.scratch.reset();
            for (const auto& [col, v] : buckets[i]) {
                if (setup.scratch.marks[col] != setup.scratch.stamp) {
                    require(setup.entries != 0, "AMG hierarchy fill limit");
                    --setup.entries;
                    setup.scratch.marks[col] = setup.scratch.stamp;
                    setup.scratch.values[col] = checked(0.0 + v);
                    setup.scratch.cols.push_back(col);
                } else {
                    setup.scratch.values[col] = checked(setup.scratch.values[col] + v);
                }
            }
            buckets[i].clear();
            buckets[i].shrink_to_fit();
            std::sort(setup.scratch.cols.begin(), setup.scratch.cols.end());
            for (const auto col : setup.scratch.cols) {
                next.col_idx.push_back(col);
                next.values.push_back(setup.scratch.values[col]);
            }
            next.row_ptr.push_back(next.col_idx.size());
        }
        reduced = std::move(next);
        current = &reduced;
    }
    return {std::move(ids), size};
}

// An exact solve on a small SPD coarsest operator. Reject a small pivot
// instead of silently solving a numerical nullspace with a pseudoinverse.
struct Cholesky {
    std::vector<Vector> lower;

    // With an upper bound, factor upper * D - A to test positivity.
    void factor(const CsrMatrix& a, double upper = 0) {
        const auto n = a.rows();
        lower.assign(n, Vector(n));
        double largest = 0;
        for (auto v : diagonal(a)) largest = std::max(largest, v);
        const auto floor = multiply(largest, static_cast<double>(n) * std::numeric_limits<double>::epsilon());
        for (std::size_t i = 0; i < n; ++i) {
            const auto row_begin = a.col_idx.begin() + static_cast<std::ptrdiff_t>(a.row_ptr[i]);
            const auto row_end = a.col_idx.begin() + static_cast<std::ptrdiff_t>(a.row_ptr[i + 1]);
            for (std::size_t j = 0; j <= i; ++j) {
                const auto it = std::lower_bound(row_begin, row_end, j);
                double value = (it != row_end && *it == j)
                                   ? a.values[static_cast<std::size_t>(it - a.col_idx.begin())]
                                   : 0.0;
                if (upper) value = i == j ? multiply(upper - 1, value) : -value;
                for (std::size_t k = 0; k < j; ++k) {
                    if (lower[i][k] && lower[j][k])
                        value = checked(value - multiply(lower[i][k], lower[j][k]));
                }
                if (i == j) {
                    require(value > floor, upper ? "unverified AMG spectral bound"
                                                 : "singular or ill-conditioned AMG coarse operator");
                    lower[i][i] = checked(std::sqrt(value));
                } else lower[i][j] = divide(value, lower[j][j]);
            }
        }
    }

    void solve_into(const Vector& b, Vector& x) const {
        const auto n = b.size();
        for (std::size_t i = 0; i < n; ++i) x[i] = b[i];
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < i; ++j) x[i] = checked(x[i] - multiply(lower[i][j], x[j]));
            x[i] = divide(x[i], lower[i][i]);
        }
        for (std::size_t i = n; i-- > 0;) {
            for (std::size_t j = i + 1; j < n; ++j)
                x[i] = checked(x[i] - multiply(lower[j][i], x[j]));
            x[i] = divide(x[i], lower[i][i]);
        }
    }
};

// Use the same seed and 53 low bits of each MT19937 word pair as the
// reference CPU float64 setup. The first 20 steps also serve the transfer.
struct Bounds {
    double transfer;
    double smoother;
};

Bounds spectral(const CsrMatrix& a, const Vector& scale, bool assembled) {
    const auto n = a.rows();
    std::mt19937 rng(0);  // NOLINT(cert-msc32-c,cert-msc51-cpp) deterministic CPU parity seed
    Vector x(n);
    double row_bound = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t high = rng();
        const auto bits = (high << 32) | rng();
        x[i] = 0.5 + static_cast<double>(bits & ((1ULL << 53) - 1)) * 0x1p-53;
        double sum = 0;
        for (std::size_t e = a.row_ptr[i]; e < a.row_ptr[i + 1]; ++e) {
            sum = checked(sum + std::abs(a.values[e]));
        }
        row_bound = std::max(row_bound, multiply(scale[i], sum));
    }
    double estimate = 0, transfer = 0;
    Vector y(n);
    for (int step = 1; step <= 40; ++step) {
        product_into(a, x, y);
        for (std::size_t i = 0; i < n; ++i) y[i] = multiply(y[i], scale[i]);
        const auto length = norm(y);
        require(length > 0, "degenerate AMG power iteration");
        estimate = divide(length, norm(x));
        if (step == 20) transfer = divide(4.0 / 3.0, estimate);
        for (std::size_t i = 0; i < n; ++i) x[i] = divide(y[i], length);
    }
    const double upper = std::min(row_bound, multiply(1.3, estimate));
    // A power estimate alone cannot guarantee a safe Chebyshev interval.
    // Certify it with the infinity norm after a positive diagonal scaling.
    if (upper < row_bound) {
        Vector weights(n, 1), next(n);
        bool safe = false;
        for (int k = 0; k < 20 && !safe; ++k) {
            double bound = 0;
            for (std::size_t i = 0; i < n; ++i) {
                double sum = 0.0;
                for (std::size_t e = a.row_ptr[i]; e < a.row_ptr[i + 1]; ++e) {
                    sum = checked(sum + multiply(std::abs(a.values[e]), weights[a.col_idx[e]]));
                }
                next[i] = multiply(sum, scale[i]);
                bound = std::max(bound, divide(next[i], weights[i]));
            }
            safe = bound <= upper;
            weights.swap(next);
        }
        if (!safe) {
            // Absolute row sums can be loose on signed Galerkin operators.
            // Verify the proposed interval directly with bounded dense work.
            // Use the certified row bound for large signed Galerkin levels.
            // The prepared graph path keeps its original acceptance criteria.
            if (assembled && n > 1024) return {divide(4.0 / 3.0, row_bound), row_bound};
            require(n <= 1024, "unverified AMG spectral bound");
            Cholesky{}.factor(a, upper);
        }
    }
    return {transfer, upper};
}

CsrMatrix prolongator(const CsrMatrix& a, const Aggregates& aggregates, const Vector& scale,
                      double omega, Setup& setup) {
    const auto n = a.rows();
    setup.scratch.prepare(aggregates.size);
    CsrMatrix p;
    p.cols = aggregates.size;
    p.row_ptr.reserve(n + 1);
    for (std::size_t i = 0; i < n; ++i) {
        setup.scratch.reset();
        const auto own = aggregates.ids[i];
        for (std::size_t e = a.row_ptr[i]; e < a.row_ptr[i + 1]; ++e) {
            setup.accumulate(aggregates.ids[a.col_idx[e]], a.values[e]);
        }
        std::sort(setup.scratch.cols.begin(), setup.scratch.cols.end());
        double largest = 0, before = 0, after = 0;
        for (const auto j : setup.scratch.cols) {
            auto& v = setup.scratch.values[j];
            v = checked((j == own ? 1.0 : 0.0) - multiply(v, multiply(omega, scale[i])));
            largest = std::max(largest, std::abs(v));
            before = checked(before + v);
        }
        const auto threshold = multiply(0.2, largest);
        std::erase_if(setup.scratch.cols, [&](std::size_t j) {
            return std::abs(setup.scratch.values[j]) < threshold;
        });
        for (const auto j : setup.scratch.cols) after = checked(after + setup.scratch.values[j]);
        const auto ratio = after ? divide(before, after) : 1.0;
        for (const auto j : setup.scratch.cols) {
            p.col_idx.push_back(j);
            p.values.push_back(multiply(setup.scratch.values[j], ratio));
        }
        p.row_ptr.push_back(p.col_idx.size());
    }
    return p;
}

struct Level {
    CsrMatrix a, p;
    Vector scale;
    double upper;
    std::size_t size;
    // Per-level scratch buffers owned by each Multigrid instance so steady-state
    // V-cycle iterations perform zero dynamic heap allocations.
    mutable Vector x;
    mutable Vector r;
    mutable Vector step;
    mutable Vector applied;
    mutable Vector restricted;

    Level(CsrMatrix a_in, CsrMatrix p_in, Vector scale_in, double upper_in, std::size_t size_in)
        : a(std::move(a_in)),
          p(std::move(p_in)),
          scale(std::move(scale_in)),
          upper(upper_in),
          size(size_in),
          x(a.rows()),
          r(a.rows()),
          step(a.rows()),
          applied(a.rows()),
          restricted(size_in) {}

    void residual(const Vector& b, const Vector& x_in, Vector& r_out) const {
        const auto n = a.rows();
        const auto* row_ptr = a.row_ptr.data();
        const auto* col_idx = a.col_idx.data();
        const auto* values = a.values.data();
        const auto* bp = b.data();
        const auto* xp = x_in.data();
        auto* rp = r_out.data();
        for (std::size_t i = 0; i < n; ++i) {
            double sum = 0.0;
            const auto end = row_ptr[i + 1];
            for (std::size_t e = row_ptr[i]; e < end; ++e) {
                sum = checked(sum + multiply(values[e], xp[col_idx[e]]));
            }
            rp[i] = checked(bp[i] - sum);
        }
    }

    // Two steps of Chebyshev-Jacobi on [upper / 30, upper]. Apply the
    // same polynomial before and after the Galerkin correction.
    void smooth(const Vector& b, Vector& x_io, bool zero_initial = false) const {
        const double theta = (upper + upper / 30) * 0.5;
        const double delta = (upper - upper / 30) * 0.5;
        const double sigma = divide(theta, delta), rho = divide(1, sigma);
        const double next = divide(1, 2 * sigma - rho);
        const double two_next_over_delta = divide(2 * next, delta);
        const double next_rho = next * rho;
        const auto n = r.size();
        const auto* sp = scale.data();
        auto* rp = r.data();
        auto* step_p = step.data();
        auto* xp = x_io.data();
        if (zero_initial) {
            const auto* bp = b.data();
            for (std::size_t i = 0; i < n; ++i) {
                const double ri = checked(bp[i]);
                rp[i] = ri;
                const double si = divide(multiply(sp[i], ri), theta);
                step_p[i] = si;
                xp[i] = checked(0.0 + si);
            }
        } else {
            residual(b, x_io, r);
            for (std::size_t i = 0; i < n; ++i) {
                step_p[i] = divide(multiply(sp[i], rp[i]), theta);
                xp[i] = checked(xp[i] + step_p[i]);
            }
        }
        product_into(a, step, applied);
        const auto* ap = applied.data();
        for (std::size_t i = 0; i < n; ++i) {
            const auto weight = multiply(two_next_over_delta, sp[i]);
            const auto update = checked(multiply(next_rho, step_p[i])
                                        + multiply(weight, checked(rp[i] - ap[i])));
            xp[i] = checked(xp[i] + update);
        }
    }
};

struct Multigrid {
    std::vector<Level> levels;
    Cholesky coarse;
    Vector terminal;
    mutable Vector coarse_x;

    void build(CsrMatrix a, Setup& setup, bool assembled) {
        while (a.rows() > coarse_limit) {
            arithmetic::require(levels.size() < 11, "AMG level limit");
            auto groups = aggregate(a, levels.size(), setup);
            if (assembled && 10 * groups.size > 9 * a.rows()) {
                // A signed Galerkin level need not have negative neighbours.
                // Keep a fixed SPD terminal map without dense factorization.
                // PCG still checks the residual of the complete operator.
                terminal = diagonal(a);
                coarse_x.resize(a.rows());
                return;
            }
            arithmetic::require(10 * groups.size <= 9 * a.rows(), "AMG coarsening stalled");
            auto scale = diagonal(a);
            for (auto& x : scale) x = arithmetic::divide(1, x);
            const auto bounds = spectral(a, scale, assembled);
            auto p = prolongator(a, groups, scale, bounds.transfer, setup);
            auto next = setup.galerkin(a, p, groups.size);
            levels.emplace_back(std::move(a), std::move(p), std::move(scale), bounds.smoother, groups.size);
            a = std::move(next);
        }
        coarse.factor(a);
        coarse_x.resize(a.rows());
    }

    void cycle(std::size_t k, const Vector& b, Vector& out) const {
        if (k == levels.size()) {
            if (terminal.empty()) {
                coarse.solve_into(b, out);
            } else {
                for (std::size_t i = 0; i < b.size(); ++i) out[i] = arithmetic::divide(b[i], terminal[i]);
            }
            return;
        }
        const auto& level = levels[k];
        level.smooth(b, out, /*zero_initial=*/true);
        level.residual(b, out, level.r);
        std::fill(level.restricted.begin(), level.restricted.end(), 0.0);
        const auto fine_n = b.size();
        const auto* p_row_ptr = level.p.row_ptr.data();
        const auto* p_col_idx = level.p.col_idx.data();
        const auto* p_values = level.p.values.data();
        const auto* rp = level.r.data();
        auto* res_p = level.restricted.data();
        for (std::size_t i = 0; i < fine_n; ++i) {
            const double ri = rp[i];
            const auto end = p_row_ptr[i + 1];
            for (std::size_t e = p_row_ptr[i]; e < end; ++e) {
                const auto j = p_col_idx[e];
                res_p[j] = arithmetic::checked(res_p[j] + arithmetic::multiply(p_values[e], ri));
            }
        }
        Vector& coarse_sol = (k + 1 < levels.size()) ? levels[k + 1].x : coarse_x;
        cycle(k + 1, level.restricted, coarse_sol);
        product_into(level.p, coarse_sol, level.step);
        auto* out_p = out.data();
        const auto* step_p = level.step.data();
        for (std::size_t i = 0; i < fine_n; ++i) {
            out_p[i] = arithmetic::checked(out_p[i] + step_p[i]);
        }
        level.smooth(b, out, /*zero_initial=*/false);
    }
};

}  // namespace

struct Problem::Hierarchy : Multigrid {
    Indices free;
    mutable Vector packed_b;
    mutable Vector packed_out;

    Hierarchy(const std::vector<Row>& rows, const std::vector<bool>& fixed) {
        Setup setup;
        build(setup.assemble(rows, fixed, free), setup, false);
        packed_b.resize(free.size());
        packed_out.resize(free.size());
    }
};

namespace {
Setup scientific_setup(const Matrix& matrix) {
    // The prepared pilot has fixed limits. Scientific solves scale the
    // hierarchy allowance with the already admitted operator, never its square.
    Setup setup;
    for (const auto& row : matrix) {
        arithmetic::require(row.size() <= (std::numeric_limits<std::size_t>::max() - setup.additions) / 64,
                            "AMG budget overflow");
        setup.entries += 8 * row.size();
        setup.additions += 64 * row.size();
    }
    return setup;
}
}  // namespace

std::vector<detail::CsrMatrix> detail::aggregate_space(Matrix& matrix, std::size_t target) {
    auto setup = scientific_setup(matrix);
    CsrMatrix csr = to_csr(matrix, matrix.size());
    std::vector<CsrMatrix> transfers;
    while (csr.rows() > target && transfers.size() < 31) {
        const auto groups = aggregate(csr, transfers.size(), setup);
        if (10 * groups.size > 9 * csr.rows()) break;
        auto scale = diagonal(csr);
        for (auto& x : scale) x = arithmetic::divide(1, x);
        const auto bounds = spectral(csr, scale, true);
        auto p = prolongator(csr, groups, scale, bounds.transfer, setup);
        csr = setup.galerkin(csr, p, groups.size);
        transfers.push_back(std::move(p));
    }
    matrix = to_matrix(csr);
    return transfers;
}

detail::CycleInto detail::make_cycle_into(Matrix matrix) {
    auto setup = scientific_setup(matrix);
    auto hierarchy = std::make_shared<Multigrid>();
    hierarchy->build(to_csr(matrix, matrix.size()), setup, true);
    return [hierarchy = std::move(hierarchy)](const Vector& x, Vector& out) {
        hierarchy->cycle(0, x, out);
    };
}

detail::Cycle detail::make_cycle(Matrix matrix) {
    auto fn = make_cycle_into(std::move(matrix));
    return [fn = std::move(fn)](const Vector& x) {
        Vector out(x.size());
        fn(x, out);
        return out;
    };
}

// Retain only free even-grid knots. Each surviving column has a distinct
// injection row, so the Galerkin product preserves positive definiteness.
// At a final unpaired sample the extension is constant.
detail::CycleInto detail::geometric_cycle_into(Matrix matrix, std::array<size_t,3> shape, Indices nodes, GeometricSink* sink) {
    auto setup = scientific_setup(matrix);
    auto hierarchy = std::make_shared<Multigrid>();
    CsrMatrix csr = to_csr(matrix, matrix.size());
    while (csr.rows() > coarse_limit) {
        std::array<size_t,3> coarse{};
        for (size_t d=0;d<3;++d) coarse[d]=(shape[d]+1)/2;
        const auto total=coarse[0]*coarse[1]*coarse[2];
        Indices position(total,nodes.size()), next;
        auto location=[&](size_t i) {
            return std::array<size_t,3>{i/shape[2]/shape[1],i/shape[2]%shape[1],i%shape[2]};
        };
        auto flat=[&](size_t z,size_t y,size_t x) { return (z*coarse[1]+y)*coarse[2]+x; };
        for (auto node:nodes) {
            const auto [z,y,x]=location(node);
            if ((z|y|x)&1) continue;
            const auto index=flat(z/2,y/2,x/2);
            position[index]=next.size();
            next.push_back(index);
        }
        if (next.empty() || next.size()==nodes.size()) {
            hierarchy->terminal=diagonal(csr);
            break;
        }
        CsrMatrix p;
        p.cols = next.size();
        p.row_ptr.reserve(nodes.size() + 1);
        setup.scratch.prepare(next.size());
        for (size_t i=0;i<nodes.size();++i) {
            setup.scratch.reset();
            const auto at=location(nodes[i]);
            std::array<size_t,3> hi{};
            double weight=1;
            for (size_t d=0;d<3;++d) {
                hi[d]=std::min((at[d]+1)/2,coarse[d]-1);
                if (hi[d]!=at[d]/2) weight*=0.5;
            }
            for (auto z=at[0]/2;z<=hi[0];++z)
                for (auto y=at[1]/2;y<=hi[1];++y)
                    for (auto x=at[2]/2;x<=hi[2];++x) {
                        const auto j=position[flat(z,y,x)];
                        if (j!=nodes.size()) setup.accumulate(j, weight);
                    }
            std::sort(setup.scratch.cols.begin(), setup.scratch.cols.end());
            for (const auto col : setup.scratch.cols) {
                p.col_idx.push_back(col);
                p.values.push_back(setup.scratch.values[col]);
            }
            p.row_ptr.push_back(p.col_idx.size());
        }
        auto scale=diagonal(csr);
        for (auto& v:scale) v=arithmetic::divide(1,v);
        const auto bounds=spectral(csr,scale,true);
        auto projected=setup.galerkin(csr,p,next.size());
        if (sink) sink->level(csr,p,scale,bounds.smoother,next.size());
        else hierarchy->levels.emplace_back(std::move(csr),std::move(p),std::move(scale),bounds.smoother,next.size());
        csr=std::move(projected);
        nodes=std::move(next);
        shape=coarse;
    }
    if (hierarchy->terminal.empty()) hierarchy->coarse.factor(csr);
    hierarchy->coarse_x.resize(csr.rows());
    if (sink) {
        sink->terminal(hierarchy->coarse.lower,hierarchy->terminal);
        return {};
    }
    return [hierarchy = std::move(hierarchy)](const Vector& x, Vector& out) {
        hierarchy->cycle(0, x, out);
    };
}

detail::Cycle detail::geometric_cycle(Matrix matrix, std::array<size_t,3> shape, Indices nodes, GeometricSink* sink) {
    auto fn = geometric_cycle_into(std::move(matrix), shape, std::move(nodes), sink);
    if (!fn) return {};
    return [fn = std::move(fn)](const Vector& x) {
        Vector out(x.size());
        fn(x, out);
        return out;
    };
}

void Problem::use_amg() {
    arithmetic::require(!block_size_ && !file_, "AMG requires resident PCG");
    arithmetic::require(nodes() <= 8192 && rows() <= 32768, "AMG input limit");
    amg_ = std::make_shared<Hierarchy>(rows_, fixed_);
}

std::size_t Problem::amg_levels() const {
    return amg_ ? amg_->levels.size() + 1 : 0;
}

Vector Problem::apply_amg(const Vector& residual) const {
    const auto count = amg_->free.size();
    for (std::size_t i = 0; i < count; ++i) amg_->packed_b[i] = residual[amg_->free[i]];
    amg_->cycle(0, amg_->packed_b, amg_->packed_out);
    Vector out(nodes());
    for (std::size_t i = 0; i < count; ++i) out[amg_->free[i]] = amg_->packed_out[i];
    return out;
}
}  // namespace wf
