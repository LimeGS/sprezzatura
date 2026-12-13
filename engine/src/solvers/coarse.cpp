#include "wf/coarse.h"
#include "wf/field.hpp"

#include "amg.hpp"
#include "arithmetic.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <limits>
#include <numeric>

namespace {
using namespace wf::arithmetic;
using wf::Term;
using wf::Vector;
using wf::detail::Matrix;
using Index = std::array<size_t, 3>;
using Box = wf_coarse_box_v1;
using Sparse = Matrix::value_type;
using Rows = std::vector<std::vector<Term>>;
using Stencil = std::array<double, 27>;

template<class F> int guarded(char* error, F operation) {
    if (error) *error = 0;
    try {
        operation();
        return 0;
    } catch (const std::exception& e) {
        if (error) std::snprintf(error, 256, "%s", e.what());
    } catch (...) {
        if (error) std::snprintf(error, 256, "unknown coarse solver failure");
    }
    return 1;
}

Index triple(const size_t* data) {
    require(data, "missing ZYX coordinates");
    return {data[0], data[1], data[2]};
}

size_t volume(Index shape) {
    size_t n = 1;
    for (auto d : shape) {
        require(d && d <= std::numeric_limits<size_t>::max() / n, "invalid coarse grid dimensions");
        n *= d;
    }
    return n;
}

size_t flat(Index shape, Index p) {
    return (p[0] * shape[1] + p[1]) * shape[2] + p[2];
}

Index point(Index shape, size_t i) {
    return {i / shape[2] / shape[1], i / shape[2] % shape[1], i % shape[2]};
}

struct Region {
    Index lo, extent;
    size_t size;
    Region(const Box* box, Index shape) {
        require(box, "missing coarse box");
        lo = triple(box->lo);
        for (size_t d = 0; d < 3; ++d) {
            require(lo[d] < box->hi[d] && box->hi[d] <= shape[d], "invalid coarse box");
            extent[d] = box->hi[d] - lo[d];
        }
        size = volume(extent);
    }

    bool contains(Index p) const {
        for (size_t d = 0; d < 3; ++d)
            if (p[d] < lo[d] || p[d] - lo[d] >= extent[d]) return false;
        return true;
    }

    size_t local(Index p) const {
        for (size_t d = 0; d < 3; ++d) p[d] -= lo[d];
        return flat(extent, p);
    }

    template<class F> void each(F visit) const {
        size_t i = 0;
        for (size_t z = 0; z < extent[0]; ++z)
            for (size_t y = 0; y < extent[1]; ++y)
                for (size_t x = 0; x < extent[2]; ++x)
                    visit(Index{lo[0] + z, lo[1] + y, lo[2] + x}, i++);
    }
};

struct Corner {
    Index p;
    size_t index;
    double weight;
    // Differences of these labels identify one of the 27 neighbouring
    // columns even if a singleton axis makes several flat offsets coincide.
    size_t label() const { return 9 * p[0] + 3 * p[1] + p[2]; }
};

struct Basis {
    std::array<Corner, 8> corner{};
    size_t count = 0;
    const Corner* begin() const { return corner.data(); }
    const Corner* end() const { return begin() + count; }
};

struct Grid {
    Index fine, shape;
    size_t factor, nodes, size;

    Grid(Index input, size_t stride) : fine(input), factor(stride), nodes(volume(input)) {
        require(factor >= 2, "coarse factor must be at least two");
        for (size_t d = 0; d < 3; ++d) {
            const auto n = fine[d] - 1;
            shape[d] = 1 + n / factor + (n % factor != 0);
        }
        size = volume(shape);
        require(size <= std::vector<Stencil>().max_size(), "coarse operator size overflow");
    }

    size_t first(size_t d, size_t i) const {
        return shape[d] == 1 ? 0 : std::min(i / factor, shape[d] - 2);
    }

    Region window(const Region& core) const {
        Box box{};
        for (size_t d = 0; d < 3; ++d) {
            box.lo[d] = first(d, core.lo[d]);
            box.hi[d] = first(d, core.lo[d] + core.extent[d] - 1) + (shape[d] > 1 ? 2 : 1);
        }
        return {&box, shape};
    }

    Basis basis(Index p) const {
        Index base;
        std::array<double, 3> t{};
        for (size_t d = 0; d < 3; ++d) {
            require(p[d] < fine[d], "coarse point outside grid");
            base[d] = first(d, p[d]);
            const auto a = base[d] * factor;
            const auto span = std::min(factor, fine[d] - 1 - a);
            if (span) t[d] = double(p[d] - a) / double(span);
        }
        Basis result;
        for (size_t i = 0; i < 8; ++i) {
            Index q = base;
            double w = 1.0;
            for (size_t d = 0; d < 3; ++d) {
                const auto right = (i >> (2 - d)) & 1;
                q[d] += right;
                w *= right ? t[d] : 1.0 - t[d];
            }
            if (w) result.corner[result.count++] = {q, flat(shape, q), w};
        }
        return result;
    }
};

void restrict_core(const Grid& grid, const Region& region, const Region& crop,
                   const double* residual, const uint8_t* free_nodes, const double* reference,
                   double* part, double* norms) {
    const auto window = grid.window(region);
    std::fill_n(part, window.size, 0.0);
    norms[0] = norms[1] = 0;
    region.each([&](Index p, size_t) {
        const auto i = crop.local(p);
        require(free_nodes[i] <= 1, "invalid free mask");
        if (!free_nodes[i]) return;
        const auto r = checked(residual[i]);
        norms[0] = std::hypot(norms[0], r);
        if (reference) norms[1] = std::hypot(norms[1], checked(reference[i]));
        for (const auto& a : grid.basis(p)) {
            auto& v = part[window.local(a.p)];
            v = checked(v + multiply(r, a.weight));
        }
    });
    checked(norms[0]);
    checked(norms[1]);
}

// Grid rows require only a 27-point stencil. Visit an internal face once and
// assemble (P_i - P_j)^T w (P_i - P_j). Across an ownership boundary the
// left factor includes only the owned endpoint. A fixed endpoint has P=0.
void face(std::vector<Stencil>& stencil, const Basis& left, const Basis& right,
          bool both_owned, double weight) {
    auto i = left.begin(), j = right.begin();
    Basis delta;
    while (i != left.end() || j != right.end()) {
        Corner term;
        if (j == right.end() || (i != left.end() && i->index < j->index)) term = *i++;
        else if (i == left.end() || j->index < i->index) {
            term = *j++;
            term.weight = -term.weight;
        } else {
            term = *i++;
            term.weight -= (j++)->weight;
        }
        if (term.weight) {
            require(delta.count < 8, "invalid trilinear neighbour support");
            delta.corner[delta.count++] = term;
        }
    }
    for (const auto& a : both_owned ? delta : left) {
        auto& row = stencil[a.index];
        const auto scale = a.weight * weight;
        for (const auto& b : delta) {
            const auto slot = 13 + b.label() - a.label();
            require(slot < 27, "nonlocal trilinear stencil");
            row[slot] += scale * b.weight;
        }
    }
}

void add_grid(const Grid& grid, const Region& core, const Region& crop, const double* w,
              const uint8_t* free, std::vector<Stencil>& stencil) {
    for (size_t i = 0; i < crop.size; ++i)
        require(std::isfinite(w[i]) && w[i] >= 0 && free[i] <= 1, "invalid coarse weights or mask");
    if (stencil.empty()) stencil.resize(grid.size);
    core.each([&](Index p, size_t) {
        const auto i = crop.local(p);
        if (!free[i]) return;
        const auto left = grid.basis(p);
        for (size_t d = 0; d < 3; ++d) {
            for (int sign : {-1, 1}) {
                if (sign < 0 ? p[d] == 0 : p[d] == grid.fine[d] - 1) continue;
                Index q = p;
                if (sign < 0) --q[d]; else ++q[d];
                require(crop.contains(q), "missing coarse halo");
                const auto j = crop.local(q);
                const bool both = core.contains(q) && free[j];
                if (both && sign < 0) continue;
                const double weight = 0.5 * w[i] + 0.5 * w[j];
                if (weight) face(stencil, left, free[j] ? grid.basis(q) : Basis{}, both, weight);
            }
        }
    });
}

void add(Sparse& row, size_t index, double value) {
    if (value) {
        auto& cell = row[index];
        cell = checked(cell + value);
    }
}

void outer(Matrix& matrix, const Sparse& owned, const Sparse& full, double scale) {
    if (!scale) return;
    for (auto [i, a] : owned) {
        const auto scaled = multiply(a, scale);
        for (auto [j, b] : full) add(matrix[i], j, multiply(scaled, b));
    }
}

struct Group {
    Sparse owned, full;
    double mass = 0;
};

void add_constraints(const Grid& grid, const Region& core, const Region& crop,
                     const wf_field_input_v1& field, const uint8_t* free,
                     const wf_coarse_exterior_v1& ext, Matrix& matrix) {
    require(field.rows < std::vector<size_t>().max_size() && field.nnz <= Vector().max_size()
            && ext.count <= Vector().max_size(), "oversized coarse constraints");
    if (ext.count)
        require(ext.rows && ext.nodes && ext.coefficients && ext.free_nodes, "missing exterior terms");
    if (field.nnz) require(field.indices && field.data, "missing coarse coefficients");
    if (!field.rows) {
        require(!field.nnz && !ext.count, "coarse terms without rows");
        return;
    }
    require(field.indptr && field.row_weights && field.groups && !field.indptr[0]
            && field.indptr[field.rows] == field.nnz, "invalid coarse constraints");
    // Stable counting sort also admits providers returning exterior terms
    // in arbitrary row order, without changing summation order inside a row.
    std::vector<size_t> ends(field.rows + 1), order(ext.count);
    for (size_t k = 0; k < ext.count; ++k) {
        require(ext.rows[k] < field.rows && ext.nodes[k] < grid.nodes &&
                ext.free_nodes[k] <= 1 && std::isfinite(ext.coefficients[k]), "invalid exterior term");
        ++ends[ext.rows[k] + 1];
    }
    std::partial_sum(ends.begin(), ends.end(), ends.begin());
    for (size_t k = ext.count; k-- > 0;) order[--ends[ext.rows[k] + 1]] = k;
    std::map<size_t, Group> groups;
    for (size_t r = 0; r < field.rows; ++r) {
        const auto weight = field.row_weights[r];
        require(weight >= 0 && std::isfinite(weight) && field.groups[r] >= -1
                && field.indptr[r] <= field.indptr[r + 1] && field.indptr[r + 1] <= field.nnz,
                "invalid coarse constraint row");
        Sparse owned, full;
        for (size_t k = field.indptr[r]; k < field.indptr[r + 1]; ++k) {
            const auto i = field.indices[k];
            require(i < crop.size && std::isfinite(field.data[k]), "invalid local constraint term");
            if (!free[i]) continue;
            auto p = point(crop.extent, i);
            for (size_t d = 0; d < 3; ++d) p[d] += crop.lo[d];
            const bool local = core.contains(p);
            for (const auto& a : grid.basis(p)) {
                const auto v = multiply(a.weight, field.data[k]);
                add(full, a.index, v);
                if (local) add(owned, a.index, v);
            }
        }
        const auto end = r + 1 == field.rows ? ext.count : ends[r + 2];
        for (size_t k = ends[r + 1]; k < end; ++k) {
            const auto i = order[k];
            if (!ext.free_nodes[i]) continue;
            for (const auto& a : grid.basis(point(grid.fine, ext.nodes[i])))
                add(full, a.index, multiply(a.weight, ext.coefficients[i]));
        }
        outer(matrix, owned, full, weight);
        if (field.groups[r] >= 0 && weight > 0) {
            auto& g = groups[field.groups[r]];
            g.mass = checked(g.mass + weight);
            for (auto [i, v] : owned) add(g.owned, i, multiply(v, weight));
            for (auto [i, v] : full) add(g.full, i, multiply(v, weight));
        }
    }
    // Eliminate group offsets once, including members entirely outside the
    // crop. Divide before multiplying to avoid forming the inverse mass.
    for (auto& [_, group] : groups) {
        for (auto& [i, v] : group.full) v = divide(v, group.mass);
        outer(matrix, group.owned, group.full, -1.0);
    }
}

// Geometric nested dissection: split the active grid along its longest
// dimension, eliminate the two interiors first, then their separator.
void order_grid(Index shape, std::span<size_t> ids) {
    if (ids.size() <= 16) return;
    Index lo = shape, hi{};
    for (auto i : ids) {
        auto p = point(shape, i);
        for (size_t d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], p[d]);
            hi[d] = std::max(hi[d], p[d]);
        }
    }
    size_t axis = 0;
    for (size_t d = 1; d < 3; ++d)
        if (hi[d] - lo[d] > hi[axis] - lo[axis]) axis = d;
    const auto mid = std::midpoint(lo[axis], hi[axis]);
    const auto a = std::stable_partition(ids.begin(), ids.end(), [&](size_t i) {
        return point(shape, i)[axis] < mid;
    });
    const auto b = std::stable_partition(a, ids.end(), [&](size_t i) {
        return point(shape, i)[axis] > mid;
    });
    order_grid(shape, {ids.begin(), a});
    order_grid(shape, {a, b});
    order_grid(shape, {b, ids.end()});
}

struct Direct {
    Rows lower;
    Vector diagonal;

    // Left-looking sparse LDL^T. Each row only visits columns reachable
    // from its original nonzeros through the elimination tree.
    void factor(const Matrix& matrix) {
        const size_t n = matrix.size();
        lower.resize(n);
        diagonal.resize(n);
        Vector work(n);
        std::vector<size_t> parent(n, n), seen(n, n), path, order;
        size_t fill = 0;
        for (size_t k = 0; k < n; ++k) {
            order.clear();
            double pivot = matrix[k].at(k);
            for (auto [j, value] : matrix[k]) {
                if (j >= k) break;
                work[j] = value;
                path.clear();
                for (size_t i = j; i < k && seen[i] != k; i = parent[i]) {
                    seen[i] = k;
                    path.push_back(i);
                    if (parent[i] == n) parent[i] = k;
                }
                order.insert(order.end(), path.rbegin(), path.rend());
            }
            // Bound pathological fill from long constraints. A caller can
            // request iterative CG explicitly by lowering the direct limit.
            require(order.size() <= (size_t{1} << 24) - fill,
                    "coarse factor fill limit, lower coarse_direct_limit");
            fill += order.size();
            for (auto it = order.rbegin(); it != order.rend(); ++it) {
                const auto i = *it;
                const auto yi = work[i];
                work[i] = 0;
                if (!yi) continue;
                for (auto [row, l] : lower[i]) work[row] = checked(work[row] - l * yi);
                const auto l = divide(yi, diagonal[i]);
                pivot = checked(pivot - multiply(l, yi));
                lower[i].push_back({k, l});
            }
            require(pivot > 0, "coarse operator is not positive definite");
            diagonal[k] = pivot;
        }
    }

    Vector solve(Vector b) const {
        for (size_t i = 0; i < b.size(); ++i)
            for (auto [j, v] : lower[i]) b[j] = checked(b[j] - multiply(b[i], v));
        for (size_t i = 0; i < b.size(); ++i) b[i] = divide(b[i], diagonal[i]);
        for (size_t i = b.size(); i-- > 0;)
            for (auto [j, v] : lower[i]) b[i] = checked(b[i] - multiply(b[j], v));
        return b;
    }
};

struct Solver {
    std::vector<size_t> active;
    Rows rows;
    Direct direct;
    wf::detail::Cycle cycle;

    Solver(Index shape, const Matrix& matrix, size_t limit, double floor, wf_coarse_setup_v1& report) {
        require(floor >= 0 && floor < 1, "invalid coarse diagonal floor");
        Vector positive;
        const auto n = matrix.size();
        Vector diagonal(n);
        for (size_t i = 0; i < n; ++i) {
            if (auto it = matrix[i].find(i); it != matrix[i].end() && it->second > 0) {
                diagonal[i] = it->second;
                positive.push_back(it->second);
            }
        }
        double cut = 0;
        if (floor && !positive.empty()) {
            std::sort(positive.begin(), positive.end());
            cut = multiply(floor, std::midpoint(positive[(positive.size() - 1) / 2], positive[positive.size() / 2]));
        }
        for (size_t i = 0; i < n; ++i)
            if (diagonal[i] > cut) active.push_back(i);
        const auto count = active.size();
        if (count <= limit) order_grid(shape, active);
        std::vector<size_t> index(n, n);
        for (size_t i = 0; i < count; ++i) index[active[i]] = i;
        Matrix reduced(count);
        for (size_t i = 0; i < count; ++i) {
            for (auto [col, value] : matrix[active[i]]) {
                const auto j = index[col];
                if (j == n) continue;
                // Operators from providers without exterior coefficients may
                // be asymmetric. Restrict the symmetric part to supported rows.
                if (i == j) reduced[i][i] = value;
                else {
                    const auto half = multiply(0.5, value);
                    add(reduced[i], j, half);
                    add(reduced[j], i, half);
                }
            }
        }
        rows.resize(count);
        report = {count, 0, positive.size() - count, count > limit};
        for (size_t i = 0; i < count; ++i) {
            std::erase_if(reduced[i], [](const auto& term) { return !term.second; });
            rows[i].reserve(reduced[i].size());
            for (auto [j, v] : reduced[i]) rows[i].push_back({j, v});
            report.nnz += rows[i].size();
        }
        if (report.iterative) cycle = wf::detail::make_cycle(std::move(reduced));
        else direct.factor(reduced);
    }

    Vector apply(const Vector& x) const {
        Vector y(x.size());
        for (size_t i = 0; i < x.size(); ++i)
            for (auto [j, v] : rows[i]) y[i] = checked(y[i] + multiply(x[j], v));
        return y;
    }

    Vector iterative(const Vector& b, wf_coarse_result_v1& result) const {
        Vector x(b.size()), r = b;
        const double tolerance = multiply(1e-8, norm(b));
        if (!tolerance) return x;
        double rho = 0;
        Vector p;
        for (size_t step = 1; step <= 500; ++step) {
            Vector z = cycle(r);
            const auto next = dot(r, z);
            require(next > 0, "coarse preconditioner breakdown");
            if (rho) {
                const auto beta = divide(next, rho);
                for (size_t i = 0; i < p.size(); ++i) p[i] = checked(z[i] + multiply(beta, p[i]));
            } else p = std::move(z);
            rho = next;
            const auto ap = apply(p);
            const auto curvature = dot(p, ap);
            require(curvature > 0, "nonpositive coarse PCG curvature");
            const auto alpha = divide(rho, curvature);
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = checked(x[i] + multiply(alpha, p[i]));
                r[i] = checked(r[i] - multiply(alpha, ap[i]));
            }
            if (step == 500 || norm(r) <= tolerance) {
                r = apply(x);
                for (size_t i = 0; i < r.size(); ++i) r[i] = checked(b[i] - r[i]);
                result.iterations = step;
                result.converged = norm(r) <= tolerance;
                if (result.converged) break;
                rho = 0;  // Restart after a false recursive-residual convergence.
            }
        }
        return x;
    }

    void solve(const double* rhs, double* out, bool energy, wf_coarse_result_v1& result) const {
        Vector b;
        b.reserve(active.size());
        for (const auto i : active) b.push_back(checked(rhs[i]));
        result = {0, 1, 1.0};
        const auto x = cycle ? iterative(b, result) : direct.solve(b);
        if (energy) {
            const auto slope = dot(x, b), curvature = dot(x, apply(x));
            result.step = slope <= 0 || curvature <= 0 ? 0.0 :
                          slope >= curvature ? 1.0 : divide(slope, curvature);
        }
        for (size_t i = 0; i < active.size(); ++i) out[active[i]] = multiply(result.step, x[i]);
    }
};
}  // namespace

wf::detail::Cycle wf::detail::factor_space(const Matrix& matrix, size_t direct_limit, size_t& nnz) {
    const auto n = matrix.size();
    wf_coarse_setup_v1 report{};
    auto solver = std::make_shared<Solver>(Index{n, 1, 1}, matrix, direct_limit, 0, report);
    require(report.active == n, "nonpositive aggregation diagonal");
    nnz = report.nnz;
    return [solver, n](const Vector& rhs) {
        require(rhs.size() == n, "invalid aggregate right-hand side");
        Vector out(n);
        wf_coarse_result_v1 result{};
        solver->solve(rhs.data(), out.data(), false, result);
        return out;
    };
}

struct wf_coarse_v1 {
    Grid grid;
    Matrix matrix;
    std::vector<Stencil> stencil;
    std::unique_ptr<Solver> solver;
    size_t entries = 0;
    bool sealed = false;

    wf_coarse_v1(Index shape, size_t factor) : grid(shape, factor) {}

    void seal() {
        if (sealed) return;
        require(!stencil.empty(), "coarse operator has no blocks");
        const auto [nz, ny, nx] = grid.shape;
        for (size_t i = 0; i < grid.size; ++i) {
            const auto p = point(grid.shape, i);
            for (size_t j = 0; j < 27; ++j) {
                const auto value = checked(stencil[i][j]);
                if (!value) continue;
                Index q{p[0] + j / 9 - 1, p[1] + j / 3 % 3 - 1, p[2] + j % 3 - 1};
                require(q[0] < nz && q[1] < ny && q[2] < nx, "coarse stencil outside grid");
                add(matrix[i], flat(grid.shape, q), value);
            }
            std::erase_if(matrix[i], [](const auto& term) { return !term.second; });
            entries += matrix[i].size();
        }
        std::vector<Stencil>().swap(stencil);
        sealed = true;
    }
};

extern "C" int wf_coarse_create_v1(const size_t shape[3], size_t factor, wf_coarse_v1** out,
                                    size_t coarse_shape[3], char error[256]) {
    if (out) *out = nullptr;
    return guarded(error, [&] {
        require(out && coarse_shape, "missing coarse outputs");
        auto space = std::make_unique<wf_coarse_v1>(triple(shape), factor);
        std::copy_n(space->grid.shape.data(), 3, coarse_shape);
        *out = space.release();
    });
}

extern "C" void wf_coarse_destroy_v1(wf_coarse_v1* space) { delete space; }

extern "C" int wf_coarse_prolong_v1(const wf_coarse_v1* space, const Box* box, const size_t* zyx,
                                     const double* correction, size_t size, double* output,
                                     size_t count, char error[256]) {
    return guarded(error, [&] {
        require(space && correction && size == space->grid.size && (!count || output) &&
                (box ? !zyx : (zyx && count <= std::numeric_limits<size_t>::max() / 3)),
                "invalid prolongation buffers");
        const auto evaluate = [&](Index p, size_t i) {
            double value = 0;
            for (const auto& a : space->grid.basis(p))
                value = checked(value + multiply(a.weight, correction[a.index]));
            output[i] = value;
        };
        // Interior and exterior samples must use exactly the same evaluation
        // order. A one-ulp discrepancy can affect the decoded energy guard.
        if (box) {
            Region region(box, space->grid.fine);
            require(region.size == count, "incorrect prolongation extent");
            region.each(evaluate);
        } else {
            for (size_t i = 0; i < count; ++i) evaluate(triple(zyx + 3 * i), i);
        }
    });
}

extern "C" int wf_coarse_window_v1(const wf_coarse_v1* space, const Box* core,
                                    size_t* count, char error[256]) {
    return guarded(error, [&] {
        require(space && count, "missing coarse window output");
        *count = space->grid.window({core, space->grid.fine}).size;
    });
}

extern "C" int wf_coarse_restrict_v1(const wf_coarse_v1* space, const Box* core, size_t nodes,
                                      const double* residual, const uint8_t* free_nodes,
                                      const double* reference, double* part, size_t count,
                                      double norms[2], char error[256]) {
    return guarded(error, [&] {
        require(space && residual && free_nodes && part && norms, "missing restriction buffers");
        Region region(core, space->grid.fine);
        auto window = space->grid.window(region);
        require(region.size == nodes && window.size == count, "incorrect restriction extent");
        restrict_core(space->grid, region, region, residual, free_nodes, reference, part, norms);
    });
}

extern "C" int wf_coarse_reduce_v1(const wf_coarse_v1* space, const Box* core,
                                    const double* part, size_t count, const double norms[2],
                                    double* rhs, size_t size, double totals[2], char error[256]) {
    return guarded(error, [&] {
        require(space && rhs && size == space->grid.size && part && norms && totals, "invalid coarse reduction");
        auto window = space->grid.window({core, space->grid.fine});
        require(window.size == count, "incorrect coarse window size");
        window.each([&](Index p, size_t i) {
            auto& v = rhs[flat(space->grid.shape, p)];
            v = checked(v + part[i]);
        });
        for (size_t i = 0; i < 2; ++i) totals[i] = checked(std::hypot(totals[i], norms[i]));
    });
}

extern "C" int wf_coarse_add_v1(wf_coarse_v1* space, const size_t origin[3], const Box* core,
                                 const wf_field_input_v1* field, const uint8_t* free_nodes,
                                 const wf_coarse_exterior_v1* exterior, char error[256]) {
    return guarded(error, [&] {
        require(space && !space->sealed && origin && field && field->weights && free_nodes,
                "invalid coarse assembly");
        const auto& grid = space->grid;
        Box box{};
        for (size_t d = 0; d < 3; ++d) {
            require(origin[d] < grid.fine[d] && field->shape_zyx[d] <= grid.fine[d] - origin[d],
                    "invalid coarse crop");
            box.lo[d] = origin[d];
            box.hi[d] = origin[d] + field->shape_zyx[d];
        }
        Region owned(core, grid.fine), crop(&box, grid.fine);
        require(crop.size == field->nodes && crop.contains(owned.lo), "invalid coarse crop size");
        for (size_t d = 0; d < 3; ++d)
            require(core->hi[d] <= box.hi[d], "coarse core extends outside crop");
        if (space->matrix.empty()) space->matrix.resize(grid.size);
        add_grid(grid, owned, crop, field->weights, free_nodes, space->stencil);
        add_constraints(grid, owned, crop, *field, free_nodes,
                        exterior ? *exterior : wf_coarse_exterior_v1{}, space->matrix);
    });
}

extern "C" int wf_coarse_seal_v1(wf_coarse_v1* space, size_t* nnz, char error[256]) {
    return guarded(error, [&] {
        require(space && nnz, "missing coarse size");
        space->seal();
        *nnz = space->entries;
    });
}

extern "C" int wf_coarse_export_v1(const wf_coarse_v1* space, size_t size, size_t nnz,
                                    size_t* offsets, size_t* columns, double* values, char error[256]) {
    return guarded(error, [&] {
        require(space && space->sealed && size == space->grid.size && nnz == space->entries
                && offsets && (!nnz || (columns && values)), "invalid coarse CSR output");
        size_t i = 0, k = 0;
        offsets[0] = 0;
        for (const auto& row : space->matrix) {
            for (auto [j, v] : row) {
                columns[k] = j;
                values[k++] = v;
            }
            offsets[++i] = k;
        }
    });
}

extern "C" int wf_coarse_import_v1(wf_coarse_v1* space, size_t size, size_t nnz,
                                    const size_t* offsets, const size_t* columns,
                                    const double* values, char error[256]) {
    return guarded(error, [&] {
        require(space && space->matrix.empty() && size == space->grid.size && offsets &&
                (!nnz || (columns && values)) && !offsets[0] && offsets[size] == nnz,
                "invalid coarse CSR input");
        Matrix matrix(size);
        for (size_t i = 0; i < size; ++i) {
            require(offsets[i] <= offsets[i + 1] && offsets[i + 1] <= nnz, "invalid coarse CSR offsets");
            for (size_t k = offsets[i]; k < offsets[i + 1]; ++k) {
                require(columns[k] < size && (k == offsets[i] || columns[k] > columns[k - 1]),
                        "invalid coarse CSR indices");
                matrix[i].emplace_hint(matrix[i].end(), columns[k], checked(values[k]));
            }
        }
        space->matrix = std::move(matrix);
        space->entries = nnz;
        space->sealed = true;
    });
}

extern "C" int wf_coarse_factor_v1(wf_coarse_v1* space, size_t direct_limit, double floor,
                                    wf_coarse_setup_v1* report, char error[256]) {
    return guarded(error, [&] {
        require(space && report, "invalid coarse setup");
        space->seal();
        space->solver = std::make_unique<Solver>(space->grid.shape, space->matrix, direct_limit, floor, *report);
    });
}

extern "C" int wf_coarse_solve_v1(const wf_coarse_v1* space, const double* rhs, size_t size,
                                  int energy_step, double* correction, wf_coarse_result_v1* report,
                                  char error[256]) {
    return guarded(error, [&] {
        require(space && space->solver && size == space->grid.size && rhs && report && correction
                && (energy_step == 0 || energy_step == 1), "invalid coarse solve");
        std::fill_n(correction, size, 0.0);
        space->solver->solve(rhs, correction, energy_step, *report);
    });
}

extern "C" int wf_coarse_guard_v1(double norm, double reference, const double* history,
                                  const uint8_t* active, size_t sweeps, size_t divergence_sweeps,
                                  double rtol, int local_mode, size_t halo, double* relative,
                                  int* guard, char error[256]) {
    return guarded(error, [&] {
        require(relative && guard && (!sweeps || (history && active)) && std::isfinite(norm) && norm >= 0
                && std::isfinite(reference) && reference >= 0 && std::isfinite(rtol) && rtol > 0
                && local_mode >= 0 && local_mode <= 2, "invalid coarse guard input");
        *relative = reference ? divide(norm, reference) : std::numeric_limits<double>::quiet_NaN();
        bool guarded_before = false;
        for (size_t i = 0; i < sweeps; ++i) {
            require(std::isnan(history[i]) || (std::isfinite(history[i]) && history[i] >= 0),
                    "invalid coarse residual history");
            guarded_before |= active[i] != 0;
        }
        const bool rising = sweeps && *relative > history[sweeps - 1];
        *guard = local_mode == 1 || (local_mode == 2 && halo > 1 && (guarded_before || rising));
        if (divergence_sweeps && sweeps >= divergence_sweeps && *relative > 100.0 * rtol) {
            double last = *relative;
            for (size_t k = 1; k <= divergence_sweeps; ++k) {
                if (!(last > history[sweeps - k])) return;
                last = history[sweeps - k];
            }
            throw std::runtime_error("coarse Schwarz diverging: relative residual rose "
                                     + std::to_string(divergence_sweeps) + " sweeps in a row");
        }
    });
}

namespace {
// A provider may reuse its arrays on the next read. Take ownership before
// the next callback, including sparse payloads and any exterior row slots.
struct Work {
    wf_coarse_job_v1 source{};
    wf_field_input_v1 field{}, reference{};
    wf_coarse_exterior_v1 exterior{};
    std::deque<Vector> scalars;
    std::deque<std::vector<size_t>> indices;
    std::deque<std::vector<int64_t>> groups;
    std::vector<uint8_t> flags, free;
    Vector part;
    double norms[2]{};

    template<class T> static void own(const T*& ptr, size_t n, std::deque<std::vector<T>>& storage) {
        require(ptr && n <= std::vector<T>().max_size(), "missing or oversized coarse buffer");
        ptr = storage.emplace_back(ptr, ptr + n).data();
    }

    void copy_rows(wf_field_input_v1& input) {
        if (!input.rows) return;
        require(input.rows < std::vector<size_t>().max_size(), "oversized coarse rows");
        own(input.indptr, input.rows + 1, indices);
        if (input.nnz) {
            own(input.indices, input.nnz, indices);
            own(input.data, input.nnz, scalars);
        }
        own(input.row_weights, input.rows, scalars);
        own(input.targets, input.rows, scalars);
        own(input.groups, input.rows, groups);
    }

    void snapshot(const Grid& grid) {
        require(source.field, "missing coarse field");
        field = *source.field;
        const auto n = field.nodes;
        require(n == volume(triple(field.shape_zyx)) && n <= Vector().max_size() / 3,
                "invalid coarse field size");
        for (size_t d = 0; d < 3; ++d) {
            require(source.origin[d] < grid.fine[d] && field.shape_zyx[d] <= grid.fine[d] - source.origin[d]
                    && source.core.lo[d] >= source.origin[d]
                    && source.core.hi[d] <= source.origin[d] + field.shape_zyx[d]
                    && source.core.lo[d] < source.core.hi[d], "invalid coarse job geometry");
        }
        own(field.target_xyz, 3 * n, scalars);
        own(field.weights, n, scalars);
        own(field.fixed, n, scalars);
        if (field.initial) own(field.initial, n, scalars);
        copy_rows(field);
        if (source.reference && source.reference != source.field) {
            // Only the independently restricted row data may differ.
            reference = field;
            const auto& r = *source.reference;
            reference.rows = r.rows;
            reference.nnz = r.nnz;
            reference.indptr = r.indptr;
            reference.indices = r.indices;
            reference.data = r.data;
            reference.row_weights = r.row_weights;
            reference.targets = r.targets;
            reference.groups = r.groups;
            copy_rows(reference);
            source.reference = &reference;
        } else if (source.reference) source.reference = &field;
        source.field = &field;
        if (source.exterior) {
            exterior = *source.exterior;
            if (exterior.count) {
                own(exterior.rows, exterior.count, indices);
                own(exterior.nodes, exterior.count, indices);
                own(exterior.coefficients, exterior.count, scalars);
                require(exterior.free_nodes, "missing exterior mask");
                flags.assign(exterior.free_nodes, exterior.free_nodes + exterior.count);
                exterior.free_nodes = flags.data();
            }
            source.exterior = &exterior;
        }
    }

    void run(const Grid& grid) {
        Box box{};
        for (size_t d = 0; d < 3; ++d) {
            box.lo[d] = source.origin[d];
            box.hi[d] = box.lo[d] + field.shape_zyx[d];
        }
        const Region crop(&box, grid.fine), core(&source.core, grid.fine);
        Vector values(field.nodes);
        free.resize(field.nodes);
        for (size_t i = 0; i < field.nodes; ++i) {
            free[i] = std::isnan(field.fixed[i]);
            values[i] = free[i] ? (field.initial ? checked(field.initial[i]) : 0.0) : checked(field.fixed[i]);
        }
        const auto residual = wf::field_residual(field, values);
        const double* ref = nullptr;
        Vector anchored;
        if (source.reference == &field) ref = residual.data();
        else if (source.reference) {
            for (size_t i = 0; i < field.nodes; ++i)
                if (free[i]) values[i] = 0;
            anchored = wf::field_residual(reference, values);
            ref = anchored.data();
        }
        part.resize(grid.window(core).size);
        restrict_core(grid, core, crop, residual.data(), free.data(), ref, part.data(), norms);
    }

    void retire(wf_coarse_v1* space, bool assemble, double* rhs, double* totals) const {
        char detail[256];
        if (wf_coarse_reduce_v1(space, &source.core, part.data(), part.size(), norms, rhs,
                                space->grid.size, totals, detail)) throw std::runtime_error(detail);
        if (assemble && wf_coarse_add_v1(space, source.origin, &source.core, &field, free.data(),
                                         source.exterior, detail)) throw std::runtime_error(detail);
    }
};

using Job = std::unique_ptr<Work>;
using Task = std::packaged_task<Job()>;

// Fixed worker count. A future owns the complete immutable block and its
// restriction until the coordinator retires it in original traversal order.
class Workers {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<Task> waiting;
    std::vector<std::thread> threads;
    bool stopping = false;

    void worker() {
        for (;;) {
            Task task;
            {
                std::unique_lock lock(mutex);
                ready.wait(lock, [&] { return stopping || !waiting.empty(); });
                if (stopping) return;
                task = std::move(waiting.front());
                waiting.pop_front();
            }
            task();  // std::packaged_task forwards exceptions to future::get.
        }
    }

public:
    void start(size_t count) {
        if (count > 1)
            for (size_t i = 0; i < count; ++i) threads.emplace_back([this] { worker(); });
    }

    std::future<Job> submit(const Grid& grid, Job job) {
        Task task([&grid, work = std::move(job)]() mutable {
            work->run(grid);
            return std::move(work);
        });
        auto result = task.get_future();
        if (threads.empty()) task();
        else {
            {
                std::lock_guard lock(mutex);
                waiting.push_back(std::move(task));
            }
            ready.notify_one();
        }
        return result;
    }

    ~Workers() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto& thread : threads) thread.join();
    }
};
}  // namespace

extern "C" int wf_coarse_pass_v1(wf_coarse_v1* space, size_t blocks, size_t workers, int assemble,
                                  wf_coarse_provider_v1 provider, void* context, double* rhs,
                                  size_t size, double norms[2], char error[256]) {
    bool stopped = false;
    const auto status = guarded(error, [&] {
        require(space && blocks && workers && provider && rhs && size == space->grid.size && norms
                && (assemble == 0 || assemble == 1) && (assemble ? !space->sealed : space->sealed),
                "invalid coarse pass");
        std::fill_n(rhs, size, 0.0);
        norms[0] = norms[1] = 0;
        workers = std::min(workers, blocks);
        std::deque<std::future<Job>> pending;
        Workers pool;
        pool.start(workers);
        const auto retire = [&] {
            pending.front().get()->retire(space, assemble, rhs, norms);
            pending.pop_front();
        };
        for (size_t block = 0; block < blocks; ++block) {
            if (pending.size() == workers) retire();
            auto job = std::make_unique<Work>();
            const int response = provider(context, block, &job->source);
            if (response == 1) {
                stopped = true;
                return;
            }
            require(!response, "coarse provider failed");
            job->snapshot(space->grid);
            pending.push_back(pool.submit(space->grid, std::move(job)));
        }
        while (!pending.empty()) retire();
    });
    return status ? status : stopped ? 2 : 0;
}
