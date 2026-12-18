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
using detail::Matrix;
constexpr std::size_t coarse_limit = 64;

struct Setup {
    std::size_t entries = 1 << 20;
    std::size_t additions = 1 << 24;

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

    Matrix assemble(const std::vector<Row>& rows, const std::vector<bool>& fixed, Indices& free) {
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
        return a;
    }

    Matrix galerkin(const Matrix& a, const Matrix& p, std::size_t size) {
        Matrix coarse(size);
        // Contract P^T (A P) a fine row at a time. Bound even a dense product.
        for (std::size_t i = 0; i < a.size(); ++i) {
            Matrix ap(1);
            for (auto [j, v] : a[i])
                for (auto [k, w] : p[j]) add(ap, 0, k, multiply(v, w));
            for (auto [j, v] : p[i])
                for (auto [k, w] : ap[0]) add(coarse, j, k, multiply(v, w));
        }
        for (std::size_t i = 0; i < size; ++i) {
            for (auto& [j, value] : coarse[i]) {
                if (j <= i) continue;
                auto& other = coarse[j].at(i);
                value = other = multiply(0.5, checked(value + other));
            }
        }
        return coarse;
    }
};

Vector diagonal(const Matrix& a) {
    Vector d(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto it = a[i].find(i);
        require(it != a[i].end() && it->second > 0, "nonpositive AMG diagonal");
        d[i] = it->second;
    }
    return d;
}

Vector product(const Matrix& a, const Vector& x) {
    Vector result(a.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        for (auto [j, v] : a[i]) result[i] = checked(result[i] + multiply(v, x[j]));
    return result;
}

struct Aggregates {
    Indices ids;
    std::size_t size;
};

// Match the strong graph in parallel rounds, then attach remaining nodes
// to their strongest matched neighbour. A tie goes to the last column.
Aggregates pairwise(const Matrix& a, std::size_t seed) {
    const auto n = a.size();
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
        for (auto [j, v] : a[i])
            if (v < 0) threshold[i] = std::max(threshold[i], strength(i, j, v));
        threshold[i] = multiply(0.25, threshold[i]);
    }
    Indices partner(n, n);
    auto best = [&](std::size_t i, bool join) {
        std::size_t choice = n;
        double top = 0;
        for (auto [j, v] : a[i]) {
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

Aggregates aggregate(const Matrix& a, std::size_t depth, Setup& setup) {
    Indices ids(a.size());
    std::iota(ids.begin(), ids.end(), 0);
    Matrix reduced;
    const Matrix* current = &a;
    std::size_t size = 0;
    for (std::size_t k = 0; k < 3; ++k) {
        auto step = pairwise(*current, 10 * depth + k);
        for (auto& id : ids) id = step.ids[id];
        size = step.size;
        if (k == 2) break;
        Matrix next(size);
        for (std::size_t i = 0; i < current->size(); ++i)
            for (auto [j, v] : (*current)[i]) setup.add(next, step.ids[i], step.ids[j], v);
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
    void factor(const Matrix& a, double upper = 0) {
        lower.assign(a.size(), Vector(a.size()));
        double largest = 0;
        for (auto v : diagonal(a)) largest = std::max(largest, v);
        const auto floor = multiply(largest, static_cast<double>(a.size()) * std::numeric_limits<double>::epsilon());
        for (std::size_t i = 0; i < a.size(); ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                const auto it = a[i].find(j);
                double value = it == a[i].end() ? 0 : it->second;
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

    Vector solve(Vector x) const {
        for (std::size_t i = 0; i < x.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j) x[i] = checked(x[i] - multiply(lower[i][j], x[j]));
            x[i] = divide(x[i], lower[i][i]);
        }
        for (std::size_t i = x.size(); i-- > 0;) {
            for (std::size_t j = i + 1; j < x.size(); ++j)
                x[i] = checked(x[i] - multiply(lower[j][i], x[j]));
            x[i] = divide(x[i], lower[i][i]);
        }
        return x;
    }
};

// Use the same seed and 53 low bits of each MT19937 word pair as the
// reference CPU float64 setup. The first 20 steps also serve the transfer.
struct Bounds {
    double transfer;
    double smoother;
};

Bounds spectral(const Matrix& a, const Vector& scale, bool assembled) {
    std::mt19937 rng(0);  // NOLINT(cert-msc32-c,cert-msc51-cpp) deterministic CPU parity seed
    Vector x(a.size());
    double row_bound = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const std::uint64_t high = rng();
        const auto bits = (high << 32) | rng();
        x[i] = 0.5 + static_cast<double>(bits & ((1ULL << 53) - 1)) * 0x1p-53;
        double sum = 0;
        for (auto [j, v] : a[i]) sum = checked(sum + std::abs(v));
        row_bound = std::max(row_bound, multiply(scale[i], sum));
    }
    double estimate = 0, transfer = 0;
    for (int step = 1; step <= 40; ++step) {
        Vector y = product(a, x);
        for (std::size_t i = 0; i < x.size(); ++i) y[i] = multiply(y[i], scale[i]);
        const auto length = norm(y);
        require(length > 0, "degenerate AMG power iteration");
        estimate = divide(length, norm(x));
        if (step == 20) transfer = divide(4.0 / 3.0, estimate);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = divide(y[i], length);
    }
    const double upper = std::min(row_bound, multiply(1.3, estimate));
    // A power estimate alone cannot guarantee a safe Chebyshev interval.
    // Certify it with the infinity norm after a positive diagonal scaling.
    if (upper < row_bound) {
        Vector weights(a.size(), 1);
        bool safe = false;
        for (int k = 0; k < 20 && !safe; ++k) {
            Vector next(a.size());
            double bound = 0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                for (auto [j, v] : a[i])
                    next[i] = checked(next[i] + multiply(std::abs(v), weights[j]));
                next[i] = multiply(next[i], scale[i]);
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
            if (assembled && a.size() > 1024) return {divide(4.0 / 3.0, row_bound), row_bound};
            require(a.size() <= 1024, "unverified AMG spectral bound");
            Cholesky{}.factor(a, upper);
        }
    }
    return {transfer, upper};
}

Matrix prolongator(const Matrix& a, const Aggregates& aggregates, const Vector& scale,
                   double omega, Setup& setup) {
    Matrix p(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto own = aggregates.ids[i];
        for (auto [j, v] : a[i]) setup.add(p, i, aggregates.ids[j], v);
        double largest = 0, before = 0, after = 0;
        for (auto& [j, v] : p[i]) {
            v = checked((j == own ? 1.0 : 0.0) - multiply(v, multiply(omega, scale[i])));
            largest = std::max(largest, std::abs(v));
            before = checked(before + v);
        }
        const auto threshold = multiply(0.2, largest);
        std::erase_if(p[i], [&](const auto& term) { return std::abs(term.second) < threshold; });
        for (const auto& [j, v] : p[i]) after = checked(after + v);
        const auto ratio = after ? divide(before, after) : 1.0;
        for (auto& [j, v] : p[i]) v = multiply(v, ratio);
    }
    return p;
}

struct Level {
    Matrix a, p;
    Vector scale;
    double upper;
    std::size_t size;

    Vector residual(const Vector& b, const Vector& x) const {
        Vector r = product(a, x);
        for (std::size_t i = 0; i < r.size(); ++i) r[i] = checked(b[i] - r[i]);
        return r;
    }

    // Two steps of Chebyshev-Jacobi on [upper / 30, upper]. Apply the
    // same polynomial before and after the Galerkin correction.
    void smooth(const Vector& b, Vector& x) const {
        const double theta = (upper + upper / 30) * 0.5;
        const double delta = (upper - upper / 30) * 0.5;
        const double sigma = divide(theta, delta), rho = divide(1, sigma);
        const double next = divide(1, 2 * sigma - rho);
        Vector r = residual(b, x);
        Vector step(r.size());
        for (std::size_t i = 0; i < r.size(); ++i) {
            step[i] = divide(multiply(scale[i], r[i]), theta);
            x[i] = checked(x[i] + step[i]);
        }
        const auto applied = product(a, step);
        for (std::size_t i = 0; i < r.size(); ++i) {
            const auto weight = multiply(divide(2 * next, delta), scale[i]);
            const auto update = checked(multiply(next * rho, step[i])
                                        + multiply(weight, checked(r[i] - applied[i])));
            x[i] = checked(x[i] + update);
        }
    }
};

struct Multigrid {
    std::vector<Level> levels;
    Cholesky coarse;
    Vector terminal;

    void build(Matrix a, Setup& setup, bool assembled) {
        while (a.size() > coarse_limit) {
            arithmetic::require(levels.size() < 11, "AMG level limit");
            auto groups = aggregate(a, levels.size(), setup);
            if (assembled && 10 * groups.size > 9 * a.size()) {
                // A signed Galerkin level need not have negative neighbours.
                // Keep a fixed SPD terminal map without dense factorization.
                // PCG still checks the residual of the complete operator.
                terminal = diagonal(a);
                return;
            }
            arithmetic::require(10 * groups.size <= 9 * a.size(), "AMG coarsening stalled");
            auto scale = diagonal(a);
            for (auto& x : scale) x = arithmetic::divide(1, x);
            const auto bounds = spectral(a, scale, assembled);
            auto p = prolongator(a, groups, scale, bounds.transfer, setup);
            auto next = setup.galerkin(a, p, groups.size);
            levels.push_back({std::move(a), std::move(p), std::move(scale), bounds.smoother, groups.size});
            a = std::move(next);
        }
        coarse.factor(a);
    }

    Vector cycle(std::size_t k, const Vector& b) const {
        if (k == levels.size()) {
            if (terminal.empty()) return coarse.solve(b);
            Vector x(b.size());
            for (size_t i = 0; i < b.size(); ++i) x[i] = arithmetic::divide(b[i], terminal[i]);
            return x;
        }
        const auto& level = levels[k];
        Vector x(b.size());
        level.smooth(b, x);
        const auto r = level.residual(b, x);
        Vector restricted(level.size);
        for (std::size_t i = 0; i < b.size(); ++i) {
            for (auto [j, v] : level.p[i])
                restricted[j] = arithmetic::checked(restricted[j] + arithmetic::multiply(v, r[i]));
        }
        const auto step = product(level.p, cycle(k + 1, restricted));
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = arithmetic::checked(x[i] + step[i]);
        level.smooth(b, x);
        return x;
    }
};

}  // namespace

struct Problem::Hierarchy : Multigrid {
    Indices free;

    Hierarchy(const std::vector<Row>& rows, const std::vector<bool>& fixed) {
        Setup setup;
        build(setup.assemble(rows, fixed, free), setup, false);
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

std::vector<detail::Matrix> detail::aggregate_space(Matrix& matrix, std::size_t target) {
    auto setup = scientific_setup(matrix);
    std::vector<Matrix> transfers;
    while (matrix.size() > target && transfers.size() < 31) {
        const auto groups = aggregate(matrix, transfers.size(), setup);
        if (10 * groups.size > 9 * matrix.size()) break;
        auto scale = diagonal(matrix);
        for (auto& x : scale) x = arithmetic::divide(1, x);
        const auto bounds = spectral(matrix, scale, true);
        auto p = prolongator(matrix, groups, scale, bounds.transfer, setup);
        matrix = setup.galerkin(matrix, p, groups.size);
        transfers.push_back(std::move(p));
    }
    return transfers;
}

detail::Cycle detail::make_cycle(Matrix matrix) {
    auto setup = scientific_setup(matrix);
    auto hierarchy = std::make_shared<Multigrid>();
    hierarchy->build(std::move(matrix), setup, true);
    return [hierarchy](const Vector& x) { return hierarchy->cycle(0, x); };
}

// Retain only free even-grid knots. Each surviving column has a distinct
// injection row, so the Galerkin product preserves positive definiteness.
// At a final unpaired sample the extension is constant.
detail::Cycle detail::geometric_cycle(Matrix matrix, std::array<size_t,3> shape, Indices nodes, GeometricSink* sink) {
    auto setup = scientific_setup(matrix);
    auto hierarchy = std::make_shared<Multigrid>();
    while (matrix.size()>coarse_limit) {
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
            hierarchy->terminal=diagonal(matrix);
            break;
        }
        Matrix p(nodes.size());
        for (size_t i=0;i<nodes.size();++i) {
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
                        if (j!=nodes.size()) setup.add(p,i,j,weight);
                    }
        }
        auto scale=diagonal(matrix);
        for (auto& v:scale) v=arithmetic::divide(1,v);
        const auto bounds=spectral(matrix,scale,true);
        auto projected=setup.galerkin(matrix,p,next.size());
        if (sink) sink->level(matrix,p,scale,bounds.smoother,next.size());
        else hierarchy->levels.push_back({std::move(matrix),std::move(p),std::move(scale),bounds.smoother,next.size()});
        matrix=std::move(projected);
        nodes=std::move(next);
        shape=coarse;
    }
    if (hierarchy->terminal.empty()) hierarchy->coarse.factor(matrix);
    if (sink) {
        sink->terminal(hierarchy->coarse.lower,hierarchy->terminal);
        return {};
    }
    return [hierarchy](const Vector& x) { return hierarchy->cycle(0,x); };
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
    Vector b;
    b.reserve(amg_->free.size());
    for (auto i : amg_->free) b.push_back(residual[i]);
    auto correction = amg_->cycle(0, b);
    Vector out(nodes());
    for (std::size_t i = 0; i < correction.size(); ++i) out[amg_->free[i]] = correction[i];
    return out;
}
}  // namespace wf
