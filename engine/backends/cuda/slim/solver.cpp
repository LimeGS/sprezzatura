#include "solver.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <numeric>
#include <tuple>

namespace wf::slim_probe {
namespace {
static_assert(sizeof(int) == 4 && sizeof(double) == 8);

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

struct Span {
    uintptr_t first, end;
};

template<class T>
Span span(T* address, uint64_t count) {
    auto first = reinterpret_cast<uintptr_t>(address);
    require(first % alignof(T) == 0 && count <= (std::numeric_limits<uintptr_t>::max() - first) / sizeof(T),
            "invalid or unaligned array span");
    return {first, first + count * sizeof(T)};
}

void validate_spans(const wf_slim_input_v1& in, const wf_slim_output_v1& out) {
    const std::array spans{
        span(in.xyz, in.xyz_count), span(in.faces, in.face_index_count), span(in.seed, in.seed_count),
        span(out.uv, out.uv_capacity), span(out.history, out.history_capacity),
        span(out.trace, out.trace_capacity),
    };
    for (size_t i = 0; i < spans.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            require(spans[i].first >= spans[j].end || spans[j].first >= spans[i].end,
                    "overlapping SLIM buffers");
}

void validate_uv(const double* uv, const wf_slim_input_v1& input) {
    for (uint64_t k = 0; k < input.seed_count; ++k)
        require(std::isfinite(uv[k]), "nonfinite UV");
    for (uint64_t k = 0; k < input.face_index_count; k += 3) {
        const double* a = uv + 2 * input.faces[k];
        const double* b = uv + 2 * input.faces[k + 1];
        const double* c = uv + 2 * input.faces[k + 2];
        const double det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        require(det > 0 && std::isfinite(det), "inverted or collapsed UV triangle");
    }
}

void gradients(const wf_slim_input_v1& input, Mesh& mesh) {
    mesh.area.reserve(mesh.nf);
    mesh.grad.reserve(6 * mesh.nf);
    for (int f = 0; f < mesh.nf; ++f) {
        const int* tri = input.faces + 3 * f;
        const auto edge = [&](int corner, int axis) {
            return input.xyz[3ULL * tri[corner] + axis] - input.xyz[3ULL * tri[0] + axis];
        };
        double x = edge(1, 0), y = edge(1, 1), z = edge(1, 2);
        double u = edge(2, 0), v = edge(2, 1), w = edge(2, 2);
        double a = y * w - z * v, b = z * u - x * w, c = x * v - y * u;
        double length = std::sqrt(x * x + y * y + z * z);
        double area = std::sqrt(a * a + b * b + c * c);
        require(area > 0 && std::isfinite(area) && length > 0 && std::isfinite(length),
                "invalid XYZ triangle");
        double height = area / length, projection = (x * u + y * v + z * w) / length;
        mesh.grad.insert(mesh.grad.end(), {-1 / length, (projection - length) / (length * height),
                                          1 / length, -projection / (length * height), 0., 1 / height});
        mesh.area.push_back(area);
        mesh.total_area += area / 2;
    }
    require(std::isfinite(mesh.total_area) && mesh.total_area > 0 &&
            std::all_of(mesh.grad.begin(), mesh.grad.end(), [](double v) { return std::isfinite(v); }),
            "nonfinite SLIM geometry");
}

void topology(const int* faces, Mesh& mesh) {
    // The stable insertion order is the resident solver's (local i, local j,
    // face index), followed by a single proximal entry for every scalar DOF.
    struct Entry { int row, col, ref; };
    std::vector<Entry> entries;
    const int nodes = 2 * mesh.n;
    entries.reserve(21 * mesh.nf + nodes);
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            for (int f = 0; f < mesh.nf; ++f) {
                const int row = 2 * faces[3 * f + i / 2] + i % 2;
                const int col = 2 * faces[3 * f + j / 2] + j % 2;
                if (row <= col) entries.push_back({row, col, 9 * f + 3 * (i / 2) + j / 2});
            }
        }
    }
    for (int i = 0; i < nodes; ++i) entries.push_back({i, i, -1});
    std::stable_sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return std::tie(a.row, a.col) < std::tie(b.row, b.col);
    });
    mesh.csr.resize(nodes + 1);
    mesh.refs.reserve(entries.size());
    for (const auto& e : entries) {
        if (mesh.rows.empty() || mesh.rows.back() != e.row || mesh.cols.back() != e.col) {
            mesh.rows.push_back(e.row);
            mesh.cols.push_back(e.col);
            mesh.offsets.push_back(static_cast<int>(mesh.refs.size()));
            ++mesh.csr[e.row + 1];
        }
        mesh.refs.push_back(e.ref);
    }
    mesh.offsets.push_back(static_cast<int>(mesh.refs.size()));
    std::partial_sum(mesh.csr.begin(), mesh.csr.end(), mesh.csr.begin());
    mesh.rhs_offsets.resize(mesh.n + 1);
    mesh.rhs_refs.resize(3 * mesh.nf);
    for (int i = 0; i < 3 * mesh.nf; ++i) ++mesh.rhs_offsets[faces[i] + 1];
    std::partial_sum(mesh.rhs_offsets.begin(), mesh.rhs_offsets.end(), mesh.rhs_offsets.begin());
    auto next = mesh.rhs_offsets;
    for (int i = 0; i < 3 * mesh.nf; ++i) mesh.rhs_refs[next[faces[i]]++] = i;
}

void solve(const wf_slim_input_v1& in, wf_slim_output_v1& out) {
    const auto start = Clock::now();
    constexpr auto limit = std::numeric_limits<int>::max();
    require(in.max_iterations > 0 && in.tolerance >= 0 && std::isfinite(in.tolerance) &&
            in.timeout_s > 0 && std::isfinite(in.timeout_s), "invalid SLIM controls");
    require(in.xyz && in.faces && in.seed && in.xyz_count && in.face_index_count &&
            in.xyz_count % 3 == 0 && in.face_index_count % 3 == 0, "invalid mesh buffers");
    const auto n = in.xyz_count / 3, nf = in.face_index_count / 3;
    require(n < limit && nf < limit && 21 * nf + 2 * n < limit, "32-bit sparse capacity exceeded");
    require(in.seed_count == 2 * n && out.uv && out.uv_capacity >= in.seed_count && out.history &&
            out.history_capacity > static_cast<uint64_t>(in.max_iterations), "invalid UV or history span");
    require(out.trace ? in.max_iterations == 1 : out.trace_capacity == 0, "invalid diagnostic trace");
    validate_spans(in, out);
    for (uint64_t i = 0; i < in.face_index_count; ++i)
        require(in.faces[i] >= 0 && static_cast<uint64_t>(in.faces[i]) < n, "bad face index");
    for (uint64_t i = 0; i < in.xyz_count; ++i)
        require(std::isfinite(in.xyz[i]), "nonfinite XYZ");
    validate_uv(in.seed, in);
    Mesh mesh{};
    mesh.n = static_cast<int>(n);
    mesh.nf = static_cast<int>(nf);
    gradients(in, mesh);
    topology(in.faces, mesh);
    require(!out.trace || out.trace_capacity >= mesh.rows.size() + 6 * n + nf, "short diagnostic trace");
    out.nnz = static_cast<int>(mesh.rows.size());
    out.host_setup_s = elapsed(start);
    solve_device(in, mesh, out, start);
    for (int component : {0, 1}) {
        double minimum = out.uv[component];
        for (int i = 1; i < mesh.n; ++i) minimum = std::min(minimum, out.uv[2 * i + component]);
        for (int i = 0; i < mesh.n; ++i) out.uv[2 * i + component] -= minimum;
    }
    validate_uv(out.uv, in);
    out.seconds = elapsed(start);
}
}  // namespace
}  // namespace wf::slim_probe

extern "C" int wf_slim_solve_v1(const wf_slim_input_v1* in, wf_slim_output_v1* out,
                                char* error, size_t bytes) {
    if (error && bytes) error[0] = '\0';
    try {
        if (!in || !out || in->struct_size != sizeof(*in) || out->struct_size != sizeof(*out))
            throw std::invalid_argument("invalid SLIM ABI");
        wf_slim_output_v1 result{};
        result.struct_size = sizeof(result);
        result.uv = out->uv;
        result.uv_capacity = out->uv_capacity;
        result.history = out->history;
        result.history_capacity = out->history_capacity;
        result.trace = out->trace;
        result.trace_capacity = out->trace_capacity;
        wf::slim_probe::solve(*in, result);
        *out = result;
        return 0;
    } catch (const std::exception& e) {
        if (error && bytes) std::snprintf(error, bytes, "%s", e.what());
    } catch (...) {
        if (error && bytes) std::snprintf(error, bytes, "unknown direct cuDSS failure");
    }
    return 1;
}
