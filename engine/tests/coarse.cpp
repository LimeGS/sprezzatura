#include "wf/coarse.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
char error[256];
using Box = wf_coarse_box_v1;
using Buffer = std::vector<double>;
using Space = std::unique_ptr<wf_coarse_v1, decltype(&wf_coarse_destroy_v1)>;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void success(int code) { check(!code && !error[0], error); }

void close(double a, double b) {
    check(std::abs(a - b) <= 1e-10 * std::max(1.0, std::abs(b)), "coarse mismatch");
}

Space make(size_t n) {
    const size_t shape[]{1, 1, n};
    size_t coarse[3];
    wf_coarse_v1* raw = nullptr;
    success(wf_coarse_create_v1(shape, 2, &raw, coarse, error));
    Space owner(raw, wf_coarse_destroy_v1);
    check(coarse[0] == 1 && coarse[1] == 1 && coarse[2] == n / 2 + 1, "coarse dimensions");
    return owner;
}

void ramp() {
    auto space = make(7);
    auto* s = space.get();
    const Box box{{0, 0, 0}, {1, 1, 7}};
    const uint8_t free_nodes[]{0, 1, 1, 1, 1, 1, 1};
    const double ones[]{1, 1, 1, 1, 1, 1, 1};
    wf_field_input_v1 field{};
    std::copy_n(box.hi, 3, field.shape_zyx);
    field.nodes = 7;
    field.weights = ones;
    success(wf_coarse_add_v1(s, box.lo, &box, &field, free_nodes, nullptr, error));
    size_t nnz = 0;
    success(wf_coarse_seal_v1(s, &nnz, error));
    check(nnz == 8, "ramp support");
    size_t offsets[5], columns[8];
    double values[8];
    check(wf_coarse_export_v1(s, 4, 7, offsets, columns, values, error), "accepted short storage");
    success(wf_coarse_export_v1(s, 4, 8, offsets, columns, values, error));
    auto replay = make(7);
    success(wf_coarse_import_v1(replay.get(), 4, 8, offsets, columns, values, error));

    size_t count = 0;
    success(wf_coarse_window_v1(s, &box, &count, error));
    check(count == 4, "ramp window");
    double part[4], norms[2], rhs[4]{}, totals[2]{};
    const double residual[]{99, 3, 4, 0, 0, 0, 0}, reference[]{99, 0, 0, 5, 12, 0, 0};
    success(wf_coarse_restrict_v1(s, &box, 7, residual, free_nodes, reference, part, 4, norms, error));
    check(norms[0] == 5 && norms[1] == 13, "restriction returns free-node L2 norms");
    double previous[]{12, 84}, scratch[4]{};
    success(wf_coarse_reduce_v1(s, &box, part, 4, norms, scratch, 4, previous, error));
    check(previous[0] == 13 && previous[1] == 85, "reduction combines norms by hypot");
    success(wf_coarse_restrict_v1(s, &box, 7, residual, free_nodes, nullptr, part, 4, norms, error));
    check(norms[0] == 5 && norms[1] == 0, "null reference has zero norm");
    success(wf_coarse_restrict_v1(s, &box, 7, ones, free_nodes, ones, part, 4, norms, error));
    success(wf_coarse_reduce_v1(s, &box, part, 4, norms, rhs, 4, totals, error));
    for (double norm : totals) close(norm, std::sqrt(6.0));
    const double expected[]{1, 11, 18, 21};
    for (auto* op : {s, replay.get()}) {
        for (size_t direct : {0, 4}) {
            wf_coarse_setup_v1 setup{};
            success(wf_coarse_factor_v1(op, direct, 0.0, &setup, error));
            check(setup.active == 4 && setup.iterative == !direct, "factorization selection");
            double out[4];
            wf_coarse_result_v1 report{};
            success(wf_coarse_solve_v1(op, rhs, 4, 1, out, &report, error));
            check(report.converged, "ramp convergence");
            close(report.step, 1);
            for (size_t i = 0; i < 4; ++i) close(out[i], expected[i]);
            double u[7], v[2];
            const size_t points[]{0, 0, 1, 0, 0, 6};
            success(wf_coarse_prolong_v1(op, &box, nullptr, out, 4, u, 7, error));
            success(wf_coarse_prolong_v1(op, nullptr, points, out, 4, v, 2, error));
            close(v[0], 6);
            check(u[1] == v[0] && u[6] == v[1], "exterior interpolation differs");
        }
    }
    offsets[1] = 9;
    check(wf_coarse_import_v1(make(7).get(), 4, 8, offsets, columns, values, error),
          "accepted corrupt CSR");
}

void exterior() {
    // A consensus group has two equally weighted samples at x=0 and
    // x=6. Only the left sample lies in this crop. After centering,
    // the owned row of the normal operator is [1/2, 0, 0, -1/2].
    auto space = make(7);
    auto* s = space.get();
    const Box box{{0, 0, 0}, {1, 1, 2}};
    const uint8_t free_nodes[]{1, 1, 1};
    const double zero[]{0, 0, 0}, one[]{1, 1};
    const size_t offsets[]{0, 1, 1}, columns[]{0}, rows[]{1}, nodes[]{6};
    const int64_t groups[]{9, 9};
    wf_field_input_v1 field{};
    field.shape_zyx[0] = field.shape_zyx[1] = 1;
    field.shape_zyx[2] = field.nodes = 3;
    field.weights = zero;
    field.rows = 2;
    field.nnz = 1;
    field.indptr = offsets;
    field.indices = columns;
    field.data = field.row_weights = one;
    field.groups = groups;
    wf_coarse_exterior_v1 ext{1, rows, nodes, free_nodes, one};
    success(wf_coarse_add_v1(s, box.lo, &box, &field, free_nodes, &ext, error));
    size_t nnz, starts[5], index[2];
    double values[2];
    success(wf_coarse_seal_v1(s, &nnz, error));
    check(nnz == 2, "exterior support");
    success(wf_coarse_export_v1(s, 4, 2, starts, index, values, error));
    check(starts[1] == 2 && index[0] == 0 && index[1] == 3, "exterior row");
    close(values[0], .5);
    close(values[1], -.5);
}

struct Crops {
    wf_field_input_v1 field{};
    double weights[7]{}, target[21]{}, pins[7]{};
    size_t calls = 0;
    int interruption = 0;

    static int supply(void* context, size_t i, wf_coarse_job_v1* job) {
        auto& source = *static_cast<Crops*>(context);
        if (i != source.calls++) return -1;
        if (i == 2 && source.interruption) return source.interruption;
        auto& field = source.field;
        field.nodes = field.shape_zyx[2] = 7;
        field.shape_zyx[0] = field.shape_zyx[1] = 1;
        std::fill_n(field.spacing_xyz, 3, 1.0);
        std::fill_n(source.pins, 7, NAN);
        source.pins[0] = 0;
        std::fill_n(source.weights, 7, 1.0 + i);
        std::fill_n(source.target, 21, 1.0 + i);
        field.target_xyz = source.target;
        field.weights = source.weights;
        field.fixed = source.pins;
        job->field = job->reference = &field;
        job->core = Box{{0, 0, i}, {1, 1, i + 1}};
        return 0;
    }
};

void queue() {
    for (int stop : {0, 1, -1}) {
        auto space = make(7);
        Crops source;
        source.interruption = stop;
        double rhs[4], norms[2];
        const int status = wf_coarse_pass_v1(space.get(), 7, 3, 1, Crops::supply, &source, rhs, 4, norms, error);
        if (stop) {
            check(source.calls == 3 && status == (stop == 1 ? 2 : 1), "queue stop or error");
            continue;
        }
        success(status);
        // Each worker received the provider's reused arrays as they were at
        // that block. Only the two ends have residual and the first is fixed.
        close(norms[0], 49);
        close(norms[1], 49);
        close(rhs[3], 49);
        size_t nnz = 0;
        success(wf_coarse_seal_v1(space.get(), &nnz, error));
        check(nnz > 0, "missing streamed Galerkin rows");
    }
}

void hierarchy(bool signed_rows) {
    constexpr size_t n = 100;
    auto space = make(2 * n - 1);
    std::vector<size_t> offsets, columns;
    Buffer values;
    for (size_t i = 0; i < n; ++i) {
        offsets.push_back(values.size());
        for (size_t j = i ? i - 1 : 0; j <= std::min(n - 1, i + 1); ++j) {
            columns.push_back(j);
            values.push_back(i == j ? 2 : (signed_rows ? 0.5 : -1.0));
        }
    }
    offsets.push_back(values.size());
    auto* s = space.get();
    success(wf_coarse_import_v1(s, n, values.size(), offsets.data(), columns.data(), values.data(), error));
    Buffer b(n), x(n);
    if (signed_rows) std::fill(b.begin(), b.end(), 3.0);
    b.front() = b.back() = signed_rows ? 2.5 : 1.0;
    for (size_t limit : {n, size_t{0}}) {
        wf_coarse_setup_v1 setup{};
        wf_coarse_result_v1 report{};
        success(wf_coarse_factor_v1(s, limit, 0.0, &setup, error));
        success(wf_coarse_solve_v1(s, b.data(), n, 1, x.data(), &report, error));
        check(report.converged && (limit || report.iterations), "AMG convergence");
        for (auto v : x) check(std::abs(v - 1) < 1e-6, "incorrect coarse solution");
    }
}
}  // namespace

int main() {
    ramp();
    exterior();
    queue();
    hierarchy(false);
    hierarchy(true);  // SPD with no negative edges for pairwise aggregation.
}
