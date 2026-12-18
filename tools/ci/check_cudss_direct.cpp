// Numerical checks independent of the solver's gradient, energy and CSR routines.
#include "direct_slim.hpp"

#include <cmath>
#include <numeric>
#include <set>

namespace slim {
extern "C" void dgesvd_(const char*, const char*, const int*, const int*, double*, const int*,
                        double*, double*, const int*, double*, const int*, double*, const int*, int*);
extern "C" void dgesv_(const int*, const int*, double*, const int*, int*, double*, const int*, int*);

static void dense_system(const Case& mesh, const Values& seed, double (&normal)[8][8],
                         double (&rhs)[8], bool (&present)[8][8], double& total_area);

// The four-vertex reference takes nine full steps without clipping or backtracking.
static void dense_iterations(const Case& mesh, const Result& result) {
    require(mesh.n() == 4 && mesh.nf() == 2 && result.report.iterations == 9 &&
            result.report.accepted == 9 && !result.report.backtracks && !result.report.clipped,
            "unexpected dense reference decisions");
    Values uv = mesh.seed;
    require(std::abs(result.history.front()/energy(mesh, uv) - 1) < 1e-10, "dense initial energy mismatch");
    for (int i = 1; i <= 9; ++i) {
        double normal[8][8]{}, rhs[8]{}, area = 0;
        bool present[8][8]{};
        dense_system(mesh, uv, normal, rhs, present, area);
        const int n = 8, one = 1;
        int pivots[8], info = 0;
        // The normal matrix is symmetric, so LAPACK can use the row-major storage.
        dgesv_(&n, &one, normal[0], &n, pivots, rhs, &n, &info);
        require(!info, "dense linear solve failed");
        uv.assign(rhs, rhs+8);
        require(std::abs(result.history[i]/energy(mesh, uv) - 1) < 1e-10, "dense history mismatch");
    }
    translate(uv);
    for (int i = 0; i < 8; i += 2)
        require(std::hypot(uv[i]-result.uv[i], uv[i+1]-result.uv[i+1]) < 1e-9,
                "dense UV mismatch");
}

Json quality(const Case& mesh, const Result& result) {
    const auto& r = result.report;
    const auto& uv = result.uv;
    const auto& h = result.history;
    const int steps = r.iterations;
    check_trials(r);
    require(steps <= mesh.limit && h.size() == size_t(steps) + 1 &&
            uv.size() == 2*mesh.n(), "invalid SLIM history or support");
    bool zero[2]{};
    for (size_t i = 0; i < uv.size(); ++i) {
        require(uv[i] >= 0 && std::isfinite(uv[i]), "invalid UV");
        if (uv[i] == 0) zero[i%2] = true;
    }
    require(zero[0] && zero[1], "missing UV origin");
    uint64_t accepted = 0;
    bool stopped = false;
    for (int i = 1; i <= steps; ++i) {
        require(!stopped && std::isfinite(h[i-1]) && h[i-1] >= h[i] && h[i] > 0,
                "invalid SLIM history");
        accepted += h[i-1] > h[i];
        stopped = i >= 2 && (h[i-1]-h[i])/h[i-1] < mesh.tolerance;
    }
    require((steps == mesh.limit || stopped) && r.converged == int(stopped),
            "invalid SLIM stopping decision");
    require(r.accepted == accepted && r.clipped <= uint64_t(steps) && r.analyses == 1 &&
            (mesh.name != "two-triangles-one-step" || (!r.clipped && !r.backtracks)) &&
            r.factorizations == uint64_t(steps) && (mesh.name != "flip-bound" || r.clipped) &&
            (mesh.name != "backtrack" || r.backtracks) &&
            ((mesh.name != "cylinder" && mesh.name != "two-triangles-converged") || stopped),
            "unexpected solver counters");
    const double initial = energy(mesh, mesh.seed), final = energy(mesh, uv);
    require(final < initial && close(initial, h.front(), 1e-10) && close(final, h.back(), 1e-10),
            "invalid decoded SLIM objective");
    double minimum = INFINITY;
    std::set<std::pair<int,int>> edges;
    for (size_t f = 0; f < mesh.nf(); ++f) {
        const auto* face = &mesh.faces[3*f];
        for (int i : {0,1,2}) edges.insert(std::minmax(face[i], face[(i+1)%3]));
        const size_t i = 2ULL*face[0], j = 2ULL*face[1], k = 2ULL*face[2];
        const double det = (uv[j]-uv[i])*(uv[k+1]-uv[i+1]) - (uv[k]-uv[i])*(uv[j+1]-uv[i+1]);
        require(det > 0 && std::isfinite(det), "inverted face");
        minimum = std::min(minimum, det/2);
    }
    require(size_t(r.nnz) == 3*mesh.n() + 4*edges.size(), "invalid sparse size");
    if (mesh.name == "two-triangles-converged") dense_iterations(mesh, result);
    return {{"uv_sha256", digest(uv)}, {"initial_energy", initial}, {"final_energy", final},
            {"inverted", 0}, {"min_signed_area", minimum}, {"energies", h}, {"iterations", steps},
            {"converged", stopped}, {"nnz", r.nnz}, {"backtracks", r.backtracks},
            {"accepted", accepted}, {"clipped", r.clipped}};
}

static void dense_system(const Case& mesh, const Values& seed, double (&normal)[8][8],
                         double (&expected_rhs)[8], bool (&present)[8][8], double& total_area) {
    for (int i = 0; i < 8; ++i) {
        normal[i][i] = 1e-4;
        expected_rhs[i] = seed[i]*1e-4;
    }
    for (int f : {0,1}) {
        auto face = &mesh.faces[3*f];
        double a[3], b[3];
        for (int i : {0,1,2}) {
            a[i] = mesh.xyz[3*face[1]+i] - mesh.xyz[3*face[0]+i];
            b[i] = mesh.xyz[3*face[2]+i] - mesh.xyz[3*face[0]+i];
        }
        const double length = std::hypot(a[0], a[1], a[2]);
        const double area = std::hypot(a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]);
        total_area += area;
        const double dot = std::inner_product(a, a+3, b, 0.);
        const double g[3][2]{{-1/length, (dot/length-length)/area},
                             {1/length, -dot/(length*area)}, {0, length/area}};
        // LAPACK stores J, U and V^T in column-major order.
        double jac[4]{}, u[4], vt[4], s[2], work[32];
        for (int i : {0,1,2})
            for (int row : {0,1})
                for (int col : {0,1}) jac[row+2*col] += seed[2*face[i]+row]*g[i][col];
        const int two = 2, lwork = 32;
        int info = 0;
        dgesvd_("A", "A", &two, &two, jac, &two, s, u, &two, vt, &two, work, &lwork, &info);
        require(info == 0 && s[1] > 0, "dense SVD failed");
        double q[2][2]{}, target[2][2]{};
        for (int k : {0,1}) {
            const double inv = 1/s[k];
            const double weight = std::abs(s[k]-1) < 1e-8 ? 1 : 1+inv+inv*inv+inv*inv*inv;
            for (int i : {0,1})
                for (int j : {0,1}) {
                    q[i][j] += u[i+2*k]*weight*u[j+2*k];
                    target[i][j] += u[i+2*k]*weight*vt[k+2*j];
                }
        }
        for (int i = 0; i < 6; ++i) {
            const int row = 2*face[i/2]+i%2;
            for (int d : {0,1}) expected_rhs[row] += area*g[i/2][d]*target[i%2][d];
            for (int j = 0; j < 6; ++j) {
                const int col = 2*face[j/2]+j%2;
                present[row][col] = true;
                for (int d : {0,1}) normal[row][col] += area*g[i/2][d]*g[j/2][d]*q[i%2][j%2];
            }
        }
    }
}

Json dense_check(const Case& mesh, const Result& result) {
    require(mesh.n() == 4 && mesh.nf() == 2 && result.trace.size() == 58 &&
            result.report.nnz == 32 && result.report.iterations == 1 && result.report.accepted == 1 &&
            !result.report.clipped && !result.report.backtracks &&
            result.uv.size() == 8, "unexpected dense probe dimensions or decisions");
    for (double x : result.trace) require(std::isfinite(x), "invalid direct solution");
    double normal[8][8]{}, expected_rhs[8]{}, matrix[8][8]{}, total_area = 0;
    bool present[8][8]{};
    dense_system(mesh, mesh.seed, normal, expected_rhs, present, total_area);
    const auto* values = result.trace.data();
    const auto* rhs = values+32;
    const auto* x = rhs+8;
    const auto* trial = x+8;
    int next = 0;
    double diff = 0, rhs_diff = 0, a2 = 0, x2 = 0, b2 = 0, residual2 = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = i; j < 8; ++j)
            if (present[i][j]) matrix[i][j] = matrix[j][i] = values[next++];
        double residual = -rhs[i];
        for (int j = 0; j < 8; ++j) {
            const double error = std::abs(matrix[i][j]-normal[i][j]);
            require(error <= 1e-11 + 1e-11*std::abs(normal[i][j]), "SLIM matrix assembly mismatch");
            diff = std::max(diff, error);
            a2 += matrix[i][j]*matrix[i][j];
            residual += matrix[i][j]*x[j];
        }
        const double error = std::abs(rhs[i]-expected_rhs[i]);
        require(error <= 1e-11 + 1e-11*std::abs(expected_rhs[i]), "SLIM RHS assembly mismatch");
        rhs_diff = std::max(rhs_diff, error);
        residual2 += residual*residual;
        x2 += x[i]*x[i];
        b2 += rhs[i]*rhs[i];
    }
    const double scale = std::sqrt(a2)*std::sqrt(x2)+std::sqrt(b2);
    const double backward = std::sqrt(residual2)/scale;
    require(next == 32 && scale > 0 && std::isfinite(scale) && backward <= 1e-10, "cuDSS backward error");
    Values uv(trial, trial+8);
    for (int i = 0; i < 8; ++i) require(std::abs(uv[i]-x[i]) <= 1e-12, "unexpected clipped step");
    translate(uv);
    for (int i = 0; i < 8; ++i)
        require(std::abs(uv[i]-result.uv[i]) <= 1e-8, "diagnostic UV mismatch");
    const double final = energy(mesh, uv, {trial+8, 2}), initial = energy(mesh, mesh.seed);
    require(final < initial && close(final, 2*(trial[8]+trial[9])/total_area, 1e-10),
            "invalid decoded UV objective");
    return {{"initial_energy", initial}, {"final_energy", final}, {"inverted", 0},
            {"backward_error", backward}, {"max_matrix_difference", diff}, {"max_rhs_difference", rhs_diff}};
}

Json direct(const Case& mesh, Solve candidate) {
    const auto hashes = mesh.hashes();
    const int trace = mesh.name == "two-triangles-one-step" ? 32 : 0;
    auto run = [&] {
        auto result = solve(candidate, mesh, trace);
        require(hashes == mesh.hashes(), "direct solver modified the inputs");
        counters(mesh, result);
        return result;
    };
    auto first = run();
    Json report{{"case", mesh.name}, {"input_sha256", hashes}, {"vertices", mesh.n()}, {"faces", mesh.nf()},
                {"limit", mesh.limit}, {"tolerance", mesh.tolerance}, {"direct", quality(mesh, first)}};
    if (trace) report["dense_oracle"] = dense_check(mesh, first);
    auto repeat = run();
    if (trace) report["repeat_dense_oracle"] = dense_check(mesh, repeat);
    same_result(first, repeat);
    const auto& r = first.report;
    report["direct"].update(timings(r));
    report["direct"].update({{"repeat_identical", true}, {"repeat_seconds", repeat.report.seconds},
        {"analyses", r.analyses}, {"factorizations", r.factorizations}, {"array_bytes", r.array_bytes},
        {"upload_bytes", r.upload_bytes}, {"download_bytes", r.download_bytes},
        {"sampled_device_delta_bytes", r.sampled_device_delta_bytes}});
    return report;
}
} // namespace slim
