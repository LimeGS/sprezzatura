// Frozen crop and unit triangle checks for the pinned direct ABI. The installed
// Python selector and CuPy pool belong to the separate historical comparison.
#include "direct_slim.hpp"

#include <charconv>
#include <cmath>
#include <cstring>
#include <regex>

namespace slim {
bool close(double a, double b, double rtol) {
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a - b) <= rtol * std::max(std::abs(a), std::abs(b));
}

double energy(const Case& mesh, const Values& uv, std::span<const double> face_terms) {
    require(uv.size() == 2 * mesh.n() && mesh.nf(), "UV support changed");
    require(face_terms.empty() || face_terms.size() == mesh.nf(), "wrong face energy count");
    double total = 0, area = 0;
    for (size_t f = 0; f < mesh.nf(); ++f) {
        const size_t i = mesh.faces[3*f], j = mesh.faces[3*f+1], k = mesh.faces[3*f+2];
        require(i < mesh.n() && j < mesh.n() && k < mesh.n(), "invalid face");
        const auto edge = [&](size_t v) {
            std::array<double, 3> e{};
            for (int axis : {0,1,2}) e[axis] = mesh.xyz[3*v+axis] - mesh.xyz[3*i+axis];
            return e;
        };
        const auto [x,y,z] = edge(j);
        const auto [u,v,w] = edge(k);
        const double weight = std::hypot(y*w-z*v, z*u-x*w, x*v-y*u);
        const double length = std::hypot(x,y,z);
        require(std::isfinite(weight) && weight > 0 && std::isfinite(length) && length > 0,
                "invalid source face");
        const double projection = (x*u+y*v+z*w) / length, height = weight / length;
        const double a = (uv[2*j] - uv[2*i]) / length;
        const double b = (uv[2*j+1] - uv[2*i+1]) / length;
        const double c = (uv[2*k] - uv[2*i] - a*projection) / height;
        const double d = (uv[2*k+1] - uv[2*i+1] - b*projection) / height;
        const double det = a*d - b*c;
        require(std::isfinite(det) && det > 0, "inverted or collapsed UV triangle");
        const double term = weight * (a*a+b*b+c*c+d*d) * (1 + 1/(det*det));
        if (!face_terms.empty())
            require(close(term, face_terms[f], 1e-10), "diagnostic face energy mismatch");
        total += term;
        area += weight;
    }
    const double value = 2*total / area;
    require(std::isfinite(value) && value > 0, "invalid mesh energy");
    return value;
}

Values reference_uv(const string& raw, size_t n) {
    // Decode the pinned bytes directly. Accept NumPy's plain FP64 C and Fortran arrays.
    require(raw.size() >= 12 && raw.starts_with("\x93NUMPY") &&
            raw[6] >= 1 && raw[6] <= 3 && raw[7] == 0, "expected a reference NPY");
    const size_t start = raw[6] == 1 ? 10 : 12;
    size_t length = 0;
    for (size_t i = start; i > 8; --i) length = length * 256 + uint8_t(raw[i-1]);
    require(length && length <= 10000 && start + length <= raw.size() &&
            raw[start + length - 1] == '\n', "invalid NPY header");
    const auto header = raw.substr(start, length);
    const std::regex pattern(
        R"(\{\s*'descr'\s*:\s*'<f8'\s*,\s*'fortran_order'\s*:\s*(False|True)\s*,\s*'shape'\s*:\s*\(\s*([0-9]+)\s*,\s*2\s*\)\s*,?\s*\}\s*)");
    std::smatch match;
    require(std::regex_match(header, match, pattern) && match[2] == std::to_string(n) &&
            raw.size() - start - length == 2*n*sizeof(double), "expected one reference FP64 UV per vertex");
    Values uv(2*n);
    std::memcpy(uv.data(), raw.data() + start + length, uv.size()*sizeof(double));
    if (match[1] == "True") {
        const auto columns = uv;
        for (size_t i = 0; i < 2*n; ++i) uv[i] = columns[(i%2)*n + i/2];
    }
    for (auto x : uv) require(std::isfinite(x), "nonfinite reference UV");
    return uv;
}

static void identity(const Json& receipt) {
    require(receipt.at("backend") == "cpp-cudss-direct-v1" && receipt.at("precision") == "float64",
            "unexpected solver identity");
}

Json planar(const Case& mesh, const Values& uv, const Json& receipt) {
    identity(receipt);
    const auto initial = energy(mesh, mesh.seed), final = energy(mesh, uv);
    require(receipt.at("converged") == true && receipt.at("steps").is_number_integer() &&
            receipt.at("steps") >= 2 && close(initial, receipt.at("energy_first"), 1e-8) &&
            close(final, receipt.at("energy_last"), 1e-8) && final < initial && close(final, 8, 1e-6),
            "GPU receipt or decoded planar objective failed");
    return {{"initial_energy", initial}, {"final_energy", final}, {"inverted", 0}};
}

Json compare_mesh(const Case& mesh, const Values& uv, const Values& expected, double atol,
                  const Json& receipt, const Json& recorded) {
    identity(receipt);
    const auto final = energy(mesh, uv);
    require(receipt.at("charts") == 1 && receipt.at("faces") == mesh.nf() &&
            receipt.at("converged") == recorded.at("converged") &&
            receipt.at("steps") == recorded.at("steps") &&
            close(receipt.at("energy_first"), recorded.at("energy_first"), 1e-8) &&
            close(receipt.at("energy_last"), final, 1e-8) && close(final, recorded.at("energy_last"), 1e-8),
            "CUDA solve or decoded energy differs from recorded crop");
    require(expected.size() == uv.size() && atol >= 0 && std::isfinite(atol), "invalid UV comparison");
    Values errors(uv.size());
    long double squared = 0;
    size_t worst = 0, outside = 0;
    for (size_t i = 0; i < uv.size(); ++i) {
        double error = errors[i] = std::abs(uv[i] - expected[i]);
        require(std::isfinite(error), "nonfinite UV difference");
        if (error > errors[worst]) worst = i;
        outside += error > atol;
        squared += static_cast<long double>(error)*error;
    }
    std::sort(errors.begin(), errors.end());
    return {{"energy", final}, {"inverted", 0}, {"max_abs_uv_um", errors.back()},
            {"worst_vertex_axis", {worst/2, worst%2}}, {"outside", outside},
            {"rms_um", double(std::sqrt(squared/errors.size()))},
            {"p99_um", errors[(99*errors.size()-1)/100]}};
}

static constexpr auto observation_sha = "0c0373326eae4b34705feda1c935395321ca2ea997619179f491cdcc497cfc99";
Json observations(const string& name) {
    auto raw = pinned("tests/fixtures/oracle/slim-cuda-observations.json", observation_sha);
    return Json::parse(raw).at("final").at("native_solve").at(name);
}

static Json receipt(const Case& mesh, const Result& result) {
    const auto& r = result.report;
    return {{"backend", "cpp-cudss-direct-v1"}, {"precision", "float64"}, {"charts", 1},
            {"faces", mesh.nf()}, {"converged", bool(r.converged)}, {"steps", r.iterations},
            {"energy_first", result.history.front()}, {"energy_last", result.history.back()},
            {"setup_seconds", r.setup_s}, {"iteration_seconds", r.iteration_s}};
}

Json replay(const std::map<string, string>& args, Solve candidate) {
    if (!args.contains("--case")) {
        Case mesh{"unit-right-triangle", {0,0,0, 1,0,0, 0,1,0}, {0,1,2}, {0,0, 1.3,0, 0,0.7}};
        auto result = solve(candidate, mesh);
        counters(mesh, result);
        quality(mesh, result);
        auto record = receipt(mesh, result);
        Json uv = Json::array();
        for (size_t i = 0; i < mesh.n(); ++i) uv.push_back({result.uv[2*i], result.uv[2*i+1]});
        return {{"case", mesh.name}, {"status", "PASS"}, {"receipt", record}, {"uv", uv},
                {"metrics", planar(mesh, result.uv, record)}, {"uv_sha256", digest(result.uv)}};
    }
    const auto& text = args.at("--atol-um");
    double atol = 0;
    auto [end, error] = std::from_chars(text.data(), text.data()+text.size(), atol);
    require(error == std::errc{} && end == text.data()+text.size() && atol >= 0 && std::isfinite(atol),
            "expected finite nonnegative UV tolerance");
    const auto& name = args.at("--case");
    const auto crop = observations(name);
    Json recorded;
    for (const auto& row : crop.at("rows"))
        if (row.at("backend") == "historical") {
            recorded = row.at("receipt");
            break;
        }
    auto mesh = seed_mesh(pinned(args.at("--seed"), args.at("--seed-sha256")));
    const auto expected = reference_uv(pinned(args.at("--reference"), args.at("--reference-sha256")), mesh.n());
    require(crop.at("vertices") == mesh.n() && crop.at("faces") == mesh.nf() &&
            close(energy(mesh, mesh.seed), recorded.at("energy_first"), 1e-8) &&
            close(energy(mesh, expected), recorded.at("energy_last"), 1e-8),
            "input mesh, seed or reference does not match recorded case");
    Json report{{"scope", "direct-slim-crop"}, {"case", name}, {"atol_um", atol},
                {"seed_sha256", args.at("--seed-sha256")}, {"reference_sha256", args.at("--reference-sha256")},
                {"observations_sha256", observation_sha}, {"iteration_limit", mesh.limit},
                {"tolerance", mesh.tolerance}, {"status", "NOT_RUN"}};
    if (args.contains("--preflight")) return report;
    const auto origin = translate(mesh.seed);
    const auto inputs = mesh.hashes();
    bool pass = true;
    for (int trial = 0; trial < 2; ++trial) {
        auto result = solve(candidate, mesh);
        require(mesh.hashes() == inputs, "direct solver modified the inputs");
        counters(mesh, result);
        quality(mesh, result);
        for (size_t i = 0; i < result.uv.size(); ++i) result.uv[i] += origin[i%2];
        auto record = receipt(mesh, result);
        auto metrics = compare_mesh(mesh, result.uv, expected, atol, record, recorded);
        pass &= metrics.at("outside") == 0;
        report["trials"].push_back({{"receipt", record}, {"metrics", metrics},
            {"uv_sha256", digest(result.uv)}, {"seconds", result.report.seconds},
            {"sampled_device_delta_bytes", result.report.sampled_device_delta_bytes}});
    }
    const bool identical = report["trials"][0]["uv_sha256"] == report["trials"][1]["uv_sha256"];
    report["repeatable"] = identical;
    report["status"] = pass && identical ? "PASS" : "FAIL";
    return report;
}
} // namespace slim
