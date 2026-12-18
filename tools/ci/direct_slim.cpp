#include "direct_slim.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <sstream>

namespace slim {
static_assert(std::endian::native == std::endian::little && sizeof(double) == 8);

string pinned(const fs::path& path, const string& sha) {
    auto raw = oracle::read(path);
    require(oracle::sha(raw) == sha, "frozen input changed: " + path.filename().string());
    return raw;
}

template<class T>
static string hash_bytes(const std::vector<T>& data) {
    return oracle::sha({reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T)});
}

string digest(const Values& data) { return hash_bytes(data); }
Json Case::hashes() const { return Json::array({digest(xyz), hash_bytes(faces), digest(seed)}); }

Case seed_mesh(const string& raw) {
    Case mesh{"frozen-obj", {}, {}, {}};
    std::istringstream lines(raw);
    string line, kind, token;
    while (std::getline(lines, line)) {
        std::istringstream fields(line);
        if (!(fields >> kind)) continue;
        require(kind == "f" || kind == "v" || kind == "vt", "expected a native seed OBJ");
        for (int i = 0; i < (kind == "vt" ? 2 : 3); ++i) {
            require(bool(fields >> token), "missing seed field");
            size_t used = 0;
            if (kind == "f") {
                const int index = std::stoi(token, &used);
                require(index >= 1 && size_t(index) <= mesh.n() &&
                        token == token.substr(0, used) + "/" + token.substr(0, used),
                        "unexpected seed vertex or UV correspondence");
                mesh.faces.push_back(index - 1);
            } else {
                const double x = std::stod(token, &used);
                require(used == token.size() && std::isfinite(x), "invalid seed coordinate");
                (kind == "v" ? mesh.xyz : mesh.seed).push_back(x);
            }
        }
        require(!(fields >> token), "extra seed field");
    }
    std::vector<bool> seen(mesh.n());
    for (auto i : mesh.faces) seen[i] = true;
    require(mesh.nf() && mesh.seed.size() == 2 * mesh.n() &&
            std::find(seen.begin(), seen.end(), false) == seen.end(), "incomplete seed support");
    return mesh;
}

std::array<double, 2> translate(Values& uv) {
    require(uv.size() >= 2 && uv.size() % 2 == 0, "invalid UV shape");
    std::array<double, 2> origin{uv[0], uv[1]};
    for (size_t i = 0; i < uv.size(); ++i) {
        require(std::isfinite(uv[i]), "nonfinite UV");
        origin[i % 2] = std::min(origin[i % 2], uv[i]);
    }
    for (size_t i = 0; i < uv.size(); ++i) uv[i] -= origin[i % 2];
    return origin;
}

static Case sheet(string name, int h, int w, bool warped, bool perforated) {
    Case mesh{std::move(name), {}, {}, {}};
    if (warped) {
        mesh.limit = 12;
        mesh.tolerance = 0;
    }
    // Match the two face blocks and sorted compact vertex order of the NumPy fixture.
    std::vector<int> index(h * w, -1);
    for (int half : {0, 1})
        for (int y = 0; y < h - 1; ++y)
            for (int x = 0; x < w - 1; ++x) {
                if (perforated && std::abs(x - w/2) <= 2 && std::abs(y - h/2) <= 1) continue;
                int i = y*w + x;
                mesh.faces.insert(mesh.faces.end(), {i + half, i + 1 + half*w, i + w});
            }
    for (int i : mesh.faces) index[i] = 0;
    for (int i = 0; i < h*w; ++i) {
        if (index[i] < 0) continue;
        index[i] = int(mesh.n());
        const double x = i % w, y = i / w, radius = w / 3., angle = x / radius;
        const double r = radius + (warped ? 0.48 * std::sin(0.35*x) * std::cos(0.54*y) : 0);
        mesh.xyz.insert(mesh.xyz.end(), {r * std::sin(angle), y, r * std::cos(angle)});
        mesh.seed.insert(mesh.seed.end(), {1.21*x + 0.09*y, 0.83*y + 0.07*std::sin(0.8*x)});
    }
    for (int& i : mesh.faces) i = index[i];
    return mesh;
}

std::vector<Case> fixtures() {
    const Values xyz{0,0,0, 1,0,0, 0.9,1.1,0.2, 0,1.3,0};
    const std::vector<int> faces{0,1,2, 0,2,3};
    const Values seed{0,0, 1.38,0.1, 1.2,0.6, 0.05,1};
    return {
        {"two-triangles-one-step", xyz, faces, seed, 1, 0},
        {"two-triangles-converged", xyz, faces, seed},
        {"flip-bound", xyz, faces, {-0.105,1.529, -1.179,2.044, -1.680,2.142, 0.292,-2.477}, 5, 0},
        {"backtrack", xyz, faces, {1.315,1.972, 2.39,1.842, -1.151,2.699, 2.344,1.422}, 5, 0},
        sheet("cylinder", 17, 18, false, false), sheet("perforated", 19, 23, true, true),
        sheet("rolled-sheet", 97, 97, true, false)
    };
}

Result solve(Solve fn, const Case& mesh, int trace_nnz) {
    require(fn && mesh.limit > 0 && mesh.tolerance >= 0 && std::isfinite(mesh.tolerance) &&
            trace_nnz >= 0 && (!trace_nnz || mesh.limit == 1), "invalid direct SLIM controls");
    const wf_slim_input_v1 input{sizeof(input), mesh.limit, mesh.tolerance, 1800.,
        mesh.xyz.data(), mesh.faces.data(), mesh.seed.data(),
        mesh.xyz.size(), mesh.faces.size(), mesh.seed.size()};
    Result result;
    result.uv.resize(mesh.seed.size(), NAN);
    result.history.resize(size_t(mesh.limit) + 1, NAN);
    if (trace_nnz) result.trace.resize(trace_nnz + 3 * mesh.seed.size() + mesh.nf(), NAN);
    auto& out = result.report;
    out.struct_size = sizeof(out);
    out.uv = result.uv.data();
    out.history = result.history.data();
    out.trace = trace_nnz ? result.trace.data() : nullptr;
    out.uv_capacity = result.uv.size();
    out.history_capacity = result.history.size();
    out.trace_capacity = result.trace.size();
    char error[512]{};
    if (fn(&input, &out, error, sizeof(error))) throw std::runtime_error(error);
    require(out.struct_size == sizeof(out) && out.uv == result.uv.data() &&
            out.history == result.history.data() && out.uv_capacity == result.uv.size() &&
            out.history_capacity == result.history.size() && out.trace_capacity == result.trace.size() &&
            out.trace == (trace_nnz ? result.trace.data() : nullptr) &&
            out.iterations > 0 && out.iterations <= mesh.limit &&
            (out.converged == 0 || out.converged == 1) && out.nnz > 0 &&
            (!trace_nnz || out.nnz == trace_nnz), "invalid direct SLIM result");
    result.history.resize(size_t(out.iterations) + 1);
    out.uv = out.history = out.trace = nullptr;
    return result;
}

void same_result(const Result& a, const Result& b) {
    const auto equal = [](const Values& x, const Values& y) {
        return x.size() == y.size() && !std::memcmp(x.data(), y.data(), x.size() * sizeof(double));
    };
    require(equal(a.uv, b.uv) && equal(a.history, b.history), "nonrepeatable direct SLIM output");
    const auto counts = [](const wf_slim_output_v1& r) {
        return std::tie(r.nnz, r.iterations, r.converged, r.backtracks, r.accepted, r.clipped,
                        r.analyses, r.factorizations, r.array_bytes, r.upload_bytes, r.download_bytes);
    };
    require(counts(a.report) == counts(b.report), "nonrepeatable direct SLIM execution");
}

Json timings(const wf_slim_output_v1& r) {
    return {{"host_setup_s", r.host_setup_s}, {"compile_s", r.compile_s}, {"setup_s", r.setup_s},
            {"assembly_s", r.assembly_s}, {"factor_s", r.factor_s}, {"search_s", r.search_s},
            {"iteration_s", r.iteration_s}, {"seconds", r.seconds}};
}

void check_trials(const wf_slim_output_v1& r) {
    const uint64_t steps = r.iterations;
    require(r.iterations > 0 && r.accepted <= steps && r.backtracks >= 12*(steps-r.accepted) &&
            r.backtracks <= 12*steps-r.accepted, "inconsistent SLIM trial counts");
}

void check_timing(const Json& row) {
    static const auto fields = timings({});
    for (const auto& [key, value] : fields.items())
        require(oracle::number(row.at(key)) >= 0, "invalid timing");
    const double setup = row.at("setup_s"), loop = row.at("iteration_s");
    require(setup > 0 && loop > 0 && setup + loop <= row.at("seconds").get<double>() &&
            row.at("host_setup_s").get<double>() + row.at("compile_s").get<double>() <= setup &&
            row.at("assembly_s").get<double>() + row.at("factor_s").get<double>() +
                row.at("search_s").get<double>() <= loop, "overlapping or inconsistent SLIM timers");
}

void counters(const Case& mesh, const Result& result) {
    const auto& r = result.report;
    const uint64_t n = mesh.n(), f = mesh.nf(), k = r.nnz, steps = r.iterations;
    check_trials(r);
    require(r.nnz > 0 && r.iterations <= mesh.limit && r.analyses == 1 &&
            r.factorizations == steps && r.clipped <= steps, "invalid SLIM counters");
    const auto upload = 4*(27*f + 5*n + 3*k + 3) + 8*(2*n + 7*f);
    const auto arrays = upload + 8*(9*f + k + 6*n + 2*((f + 255)/256));
    const auto trials = r.accepted + r.backtracks;
    const auto diagnostic = result.trace.empty() ? 0 : k + 4*n + (2*n + f)*trials;
    const auto download = 8*(1 + steps + trials + 2*n + diagnostic);
    check_timing(timings(r));
    require(r.upload_bytes == upload && r.download_bytes == download && r.array_bytes == arrays &&
            r.compile_s > 0, "invalid direct timings or transfers");
}
} // namespace slim
