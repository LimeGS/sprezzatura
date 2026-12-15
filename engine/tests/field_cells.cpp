// Cell stencil rows: the host packing, its checks against the CSR rows and
// the kernel arithmetic, executed on the host. No device is involved.
#include "../../engine/src/solvers/field_cells.hpp"
#include "wf/field.hpp"
#include "wf/grid.hpp"

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <map>
#include <stdexcept>
#include <string>

namespace {
using wf::cells::none;
using Vector = std::vector<double>;

void check(bool value, const char* detail) {
    if (!value) throw std::runtime_error(detail);
}

template<class F> void rejects(F action, const char* expected) {
    try {
        action();
    } catch (const std::invalid_argument& e) {
        check(std::string(e.what()).find(expected) != std::string::npos, e.what());
        return;
    }
    throw std::runtime_error(std::string("accepted: ") + expected);
}

struct Case {
    wf::cells::Shape shape{5, 6, 7};
    std::size_t n = 5 * 6 * 7;
    std::vector<std::size_t> indptr{0}, indices;
    Vector data, row_weights;
    std::vector<std::int64_t> groups;
    wf::cells::Builder builder{shape};
    wf_field_input_v1 input{};

    void csr(const std::map<std::size_t, double>& terms, double weight, std::int64_t group) {
        for (auto [node, value] : terms)
            if (value) {
                indices.push_back(node);
                data.push_back(value);
            }
        indptr.push_back(data.size());
        row_weights.push_back(weight);
        groups.push_back(group);
    }

    // The slot layout of the fibre sampler: a stencil, then a negated stencil.
    void pair(const wf::Stencil& a, const wf::Stencil* b, double weight) {
        std::array<std::size_t, 16> nodes{};
        std::array<double, 16> coefficients{};
        std::map<std::size_t, double> terms;
        for (unsigned k = 0; k < 8; ++k) {
            nodes[k] = a[k].index;
            coefficients[k] = a[k].coefficient;
            nodes[8 + k] = (b ? *b : a)[k].index;
            coefficients[8 + k] = b ? -(*b)[k].coefficient : 0;
            terms[nodes[k]] += coefficients[k];
            terms[nodes[8 + k]] += coefficients[8 + k];
        }
        builder.row(nodes.data(), coefficients.data(), true);
        csr(terms, weight, -1);
    }

    Case() {
        const wf::PhysicalGrid grid{shape, {0, 0, 0}, {1, 1, 1}};
        std::uint64_t state = 7;
        auto next = [&](double span) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            return span * static_cast<double>(state >> 11) / 9007199254740992.0;
        };
        for (unsigned fibre = 0; fibre < 9; ++fibre) {
            wf::XYZ p{next(6), next(5), next(4)};
            if (fibre == 3) p = {2, 3, 1};  // a node: seven zero corners
            auto previous = *grid.constraint_stencil(p);
            for (unsigned step = 0; step < 7; ++step) {
                // Short steps often stay in one cell. Then the stencils share all corners.
                const double reach = fibre % 2 ? 0.3 : 1.0;
                for (unsigned k = 0; k < 3; ++k)
                    p[k] = std::clamp(p[k] + next(2 * reach) - reach, 0.0, double(shape[2 - k] - 1));
                const auto current = *grid.constraint_stencil(p);
                pair(previous, &current, 0.5 + fibre);
                previous = current;
            }
            if (fibre == 4) pair(previous, nullptr, 2);  // one point
            if (fibre == 5) {
                // Rows in general CSR form stay outside the description.
                builder.row(nullptr, nullptr, false);
                csr({{3, 0.25}, {17, 0.75}}, 1.5, 4);
                builder.row(nullptr, nullptr, false);
                csr({{17, 1.0}, {40, -1.0}}, 2.0, 4);
            }
        }
        input.shape_zyx[0] = shape[0];
        input.shape_zyx[1] = shape[1];
        input.shape_zyx[2] = shape[2];
        input.nodes = n;
        input.rows = row_weights.size();
        input.nnz = data.size();
        input.indptr = indptr.data();
        input.indices = indices.data();
        input.data = data.data();
        input.row_weights = row_weights.data();
        input.groups = groups.data();
    }
};

// Normal product of the described rows from their CSR form.
Vector reference(const Case& c, const wf_field_cells_v1& d, const Vector& x) {
    Vector y(c.n);
    for (std::size_t i = 0; i < c.input.rows; ++i) {
        if (d.first[i] == none) continue;
        double value = 0;
        for (auto j = c.indptr[i]; j < c.indptr[i + 1]; ++j) value += c.data[j] * x[c.indices[j]];
        for (auto j = c.indptr[i]; j < c.indptr[i + 1]; ++j)
            y[c.indices[j]] += c.data[j] * c.row_weights[i] * value;
    }
    return y;
}

// The two device kernels, run serially.
template<class Real> Vector kernels(const Case& c, const wf::cells::Packed<Real>& p, const Vector& x) {
    const std::vector<Real> input(x.begin(), x.end());
    std::vector<Real> values(p.rows());
    const wf::cells::View<Real> view{c.shape[1] * c.shape[2], c.shape[2], p.cell_ptr.data(), p.base.data(),
                                     p.as_first.data(), p.as_second.data(), p.weights.data(),
                                     p.first.data(), p.second.data(), p.row_weights.data(), values.data()};
    for (std::size_t r = 0; r < p.rows(); ++r) values[r] = wf::cells::row_value(view, r, input.data());
    Vector y(c.n);
    for (std::size_t i = 0; i < c.n; ++i) {
        const auto x0 = i % c.shape[2], y0 = i / c.shape[2] % c.shape[1], z0 = i / (c.shape[1] * c.shape[2]);
        y[i] = wf::cells::gather(view, i, z0 != 0, y0 != 0, x0 != 0);
    }
    return y;
}

template<class Real> void equivalent(const Case& c, const wf_field_cells_v1& d, double tolerance) {
    const wf::cells::Packed<Real> packed(c.input, d);
    check(packed.remainder.rows == 2 && packed.remainder.nnz == 4 && packed.groups[0] == 4 &&
          packed.remainder.indices[3] == 40 && packed.rows() + 2 == c.input.rows, "CSR remainder");
    for (std::size_t i = 0; i + 1 < packed.cell_ptr.size(); ++i)
        for (auto p = packed.cell_ptr[i]; p < packed.cell_ptr[i + 1]; ++p)
            check(packed.base[p] == i, "points are not ordered by cell");
    Vector x(c.n);
    for (std::size_t i = 0; i < c.n; ++i) x[i] = std::sin(0.37 * double(i)) + 0.01 * double(i % 11);
    const auto expected = reference(c, d, x), actual = kernels(c, packed, x);
    double scale = 0, error = 0;
    for (std::size_t i = 0; i < c.n; ++i) {
        scale = std::max(scale, std::abs(expected[i]));
        error = std::max(error, std::abs(expected[i] - actual[i]));
    }
    check(scale > 1 && error <= tolerance * scale, "cell kernels differ from the CSR rows");
}

// Free residual norm of the binary64 CSR system, evaluated on the host.
double free_residual(const Case& c, const Vector& fixed, const Vector& field) {
    const auto residual = wf::field_residual(c.input, field);
    double square = 0;
    for (std::size_t i = 0; i < c.n; ++i)
        if (std::isnan(fixed[i])) square += residual[i] * residual[i];
    return std::sqrt(square);
}

// Hardware check. Solve one problem through the CSR and the cell row entry
// points of a CUDA library. The reported residual of each budget must equal
// the host residual of the CSR rows at the returned field.
void device(Case& c, const wf_field_cells_v1& d, const char* file, int ordinal) {
    using Csr = decltype(&wf_field_solve_v1);
    using Cells = decltype(&wf_field_solve_cells_v1);
    void* library = dlopen(file, RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error(dlerror());
    Vector target(3 * c.n), weights(c.n, 1), fixed(c.n, NAN), targets(c.input.rows);
    for (std::size_t i = 0; i < c.n; ++i) target[3 * i] = 0.25 + 0.01 * double(i % 5);
    for (std::size_t i = 0; i < targets.size(); ++i) targets[i] = 0.125 * double(i % 7) - 0.25;
    fixed[0] = 3;
    fixed[c.n - 1] = -1.25;
    c.input.spacing_xyz[0] = c.input.spacing_xyz[1] = c.input.spacing_xyz[2] = 1;
    c.input.target_xyz = target.data();
    c.input.weights = weights.data();
    c.input.fixed = fixed.data();
    c.input.targets = targets.data();
    c.input.rtol = 1e-10;
    c.input.maxiter = 5000;
    c.input.device = ordinal;
    for (const bool single : {false, true}) {
        const auto csr = reinterpret_cast<Csr>(dlsym(library, single ? "wf_field_solve_fp32_v1" : "wf_field_solve_v1"));
        const auto cells = reinterpret_cast<Cells>(
            dlsym(library, single ? "wf_field_solve_cells_fp32_v1" : "wf_field_solve_cells_v1"));
        check(csr && cells, "missing CUDA entry point");
        if (single) c.input.rtol = 1e-5;
        Vector expected(c.n), actual(c.n), repeat(c.n);
        wf_field_report_v1 wide{}, compact{}, again{};
        char error[256]{};
        for (const std::size_t budget : {std::size_t{0}, std::size_t{1}, std::size_t{5000}}) {
            c.input.maxiter = budget;
            if (csr(&c.input, expected.data(), c.n, &wide, error)) throw std::runtime_error(error);
            if (cells(&c.input, &d, actual.data(), c.n, &compact, error)) throw std::runtime_error(error);
            if (cells(&c.input, &d, repeat.data(), c.n, &again, error)) throw std::runtime_error(error);
            check(actual == repeat && compact.iterations == again.iterations &&
                  compact.residual_norm == again.residual_norm, "CUDA cell rows are not repeatable");
            check(actual[0] == 3 && actual[c.n - 1] == -1.25 && compact.residual_scale == wide.residual_scale,
                  "CUDA cell rows changed the reduced system");
            const double host = free_residual(c, fixed, actual);
            check(std::abs(compact.residual_norm - host) <= 2e-13 * (1 + host),
                  "CUDA cell rows did not report the host CSR residual");
            check(compact.converged == (compact.residual_norm <= c.input.rtol * compact.residual_scale) &&
                  (compact.converged || compact.iterations == budget), "invalid CUDA cell row report");
        }
        check(wide.converged && compact.converged && compact.iterations, "CUDA cell rows did not converge");
        double difference = 0;
        for (std::size_t i = 0; i < c.n; ++i) difference = std::max(difference, std::abs(actual[i] - expected[i]));
        std::printf("{\"dtype\":\"%s\",\"csr_iterations\":%zu,\"cell_iterations\":%zu,"
                    "\"residual\":%.17g,\"max_difference\":%.17g}\n", single ? "float32" : "float64",
                    wide.iterations, compact.iterations, compact.residual_norm, difference);
        wf_field_report_v1 report{};
        check(cells(&c.input, nullptr, actual.data(), c.n, &report, error) != 0, "accepted a missing description");
    }
    dlclose(library);
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 1 && argc != 3) {
        std::fprintf(stderr, "Usage: field_cells_test [LIBWF_CUDA DEVICE]\n");
        return 2;
    }
    Case c;
    const auto d = c.builder.description();
    check(d.rows == c.input.rows && d.points, "missing description");
    std::size_t described = 0;
    for (std::size_t i = 0; i < d.rows; ++i) described += d.first[i] != none;
    // Nine chains of seven rows share their interior points.
    check(described == 9 * 7 + 1 && d.points == 9 * 8, "chained rows do not share points");
    equivalent<double>(c, d, 1e-13);
    equivalent<float>(c, d, 2e-5);

    // Every difference from the CSR rows is an error.
    auto weights = c.builder.weights;
    auto first = c.builder.first, second = c.builder.second;
    auto base = c.builder.base;
    auto tampered = d;
    tampered.weights = weights.data();
    tampered.first = first.data();
    tampered.second = second.data();
    tampered.base = base.data();
    const auto build = [&] { wf::cells::Packed<double> p(c.input, tampered); };
    build();
    weights[5] = std::nextafter(weights[5], 2.0);
    rejects(build, "differs from CSR row");
    weights = c.builder.weights;
    std::size_t inner = 0;  // a point that stays on the grid when moved
    while (!wf::cells::lower_corner(c.shape, base[inner] + 1)) ++inner;
    ++base[inner];
    rejects(build, "differs from CSR row");
    base = c.builder.base;
    first[0] = second[0];
    rejects(build, "invalid cell row");
    first = c.builder.first;
    tampered.rows = d.rows - 1;
    rejects(build, "invalid cell row description");
    tampered.rows = d.rows;
    {
        // An extra point that no row names.
        auto more = base;
        auto values = weights;
        more.push_back(base[0]);
        values.insert(values.end(), 8, 0.125);
        auto extra = tampered;
        extra.points = more.size();
        extra.base = more.data();
        extra.weights = values.data();
        rejects([&] { wf::cells::Packed<double> p(c.input, extra); }, "unused cell point");
    }
    second[2] = second[0];
    rejects(build, "shared cell point");
    second = c.builder.second;
    first[0] = none;
    rejects(build, "without a first point");
    first = c.builder.first;
    auto groups = c.groups;
    groups[0] = 4;
    c.input.groups = groups.data();
    rejects(build, "invalid cell row");
    c.input.groups = c.groups.data();
    base[0] = static_cast<std::uint32_t>(c.n - 1);
    rejects(build, "cell outside grid");
    base = c.builder.base;
    rejects([] { wf::cells::narrow<float>(1e-60); }, "float32 range");
    build();

    // A grid without cells and rows in another layout give no description.
    wf::cells::Builder flat({1, 6, 7});
    std::array<std::size_t, 16> nodes{};
    std::array<double, 16> coefficients{};
    flat.row(nodes.data(), coefficients.data(), true);
    check(!flat.description().rows, "description on a flat grid");
    // Sixteen slots that span two cells or repeat a node stay in CSR form.
    const wf::PhysicalGrid grid{c.shape, {0, 0, 0}, {1, 1, 1}};
    const auto a = *grid.constraint_stencil({1.5, 1.5, 1.5}), b = *grid.constraint_stencil({3.5, 1.5, 1.5});
    wf::cells::Builder other(c.shape);
    for (unsigned k = 0; k < 8; ++k) {
        nodes[k] = (k < 4 ? a : b)[k].index;
        nodes[8 + k] = b[k].index;
        coefficients[k] = 0.125;
        coefficients[8 + k] = -b[k].coefficient;
    }
    other.row(nodes.data(), coefficients.data(), true);
    nodes[1] = nodes[0];
    other.row(nodes.data(), coefficients.data(), true);
    check(!other.description().rows && other.first.size() == 2, "described a row outside one cell");
    if (argc == 3) device(c, d, argv[1], std::atoi(argv[2]));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
