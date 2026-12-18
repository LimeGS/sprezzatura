// Time scroll stages and grid-only C SDK solves, with a separate CPU residual check.
#include "paired.hpp"
#include "wf/arrays.hpp"
#include "wf/schwarz.h"
#include <dlfcn.h>
#include <regex>

using namespace bench;
using wf::flow::Array;

struct Temporary {
    Path path;
    Temporary() {
        auto name = (fs::temp_directory_path() / "fields-XXXXXX").string();
        require(mkdtemp(name.data()), "mkdtemp failed");
        path = name;
    }
    ~Temporary() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

struct Grid {
    Array target, weights;
    std::array<double, 3> spacing;

    Grid subsample() const {
        Grid coarse;
        for (size_t i = 0; i < 3; ++i) {
            coarse.spacing[i] = 2 * spacing[i];
            coarse.weights.shape.push_back((weights.shape[i] + 1) / 2);
        }
        coarse.target.shape = coarse.weights.shape;
        coarse.target.shape.push_back(3);
        for (size_t k = 0; k < weights.shape[0]; k += 2)
            for (size_t j = 0; j < weights.shape[1]; j += 2)
                for (size_t i = 0; i < weights.shape[2]; i += 2) {
                    auto n = (k * weights.shape[1] + j) * weights.shape[2] + i;
                    coarse.weights.data.push_back(weights.data[n]);
                    for (int c = 0; c < 3; ++c) coarse.target.data.push_back(target.data[3 * n + c]);
                }
        return coarse;
    }
};

Grid workflow(const Path& exe, const Path& source, int repeats, Json& report) {
    Grid grid;
    Json reference;
    std::map<std::string, Values> samples;
    for (int rep = 0; rep <= repeats; ++rep) {
        Temporary tmp;
        auto prepared = tmp.path / "grid/complete";
        Json times;
        double total = 0;
        for (std::string stage : {"prepare", "solve", "verify"}) {
            auto recipe = stage == "prepare" ? source : prepared / "solve.json";
            auto output = tmp.path / (stage == "prepare" ? "grid" : "run");
            File out(tmp.path / stage);
            auto p = execute({exe, "scroll", stage, "--config", recipe, "--output", output}, ".", out.fd, 2);
            require(!p.code, "failed " + stage);
            times[stage] = p.ns * 1e-9;
            total += p.ns * 1e-9;
        }
        auto receipt = load(tmp.path / "verify");
        require(receipt.at("global_converged") == true && receipt.at("max_anchor_error") == 0, "unverified field");
        times["total"] = total;
        if (rep) {
            report["runs_s"].push_back(times);
            for (auto& [key, value] : times.items()) samples[key].push_back(value);
        }
        auto config = load(prepared / "solve.json");
        auto& obs = config.at("observations");
        Json hashes;
        for (auto& [key, value] : obs.items()) hashes[key] = value.at("sha256");
        require(rep == 0 || reference == hashes, "observation digest changed between repetitions");
        reference = hashes;
        if (rep == repeats) {
            report["observation_sha256"] = hashes;
            report["relative_residual"] = receipt.at("relative");
            report["sweeps"] = receipt.at("sweeps");
            grid.target = wf::flow::load_array(prepared / obs.at("target").at("path").get<Path>());
            grid.weights = wf::flow::load_array(prepared / obs.at("weights").at("path").get<Path>());
            auto expected = grid.weights.shape;
            expected.push_back(3);
            require(expected.size() == 4 && grid.target.shape == expected && !grid.weights.data.empty(),
                    "invalid observation grid");
            auto& spacing = config.at("grid").at("spacing_xyz");
            require(spacing.is_array() && spacing.size() == 3, "invalid spacing");
            grid.spacing = spacing.get<std::array<double, 3>>();
        }
    }
    for (auto& [key, v] : samples) report["median_s"][key] = distribution(v)["median"];
    return grid;
}

struct Solver {
    Path path;
    std::string hash;
    void* handle;
    int device;

    template<class T> T symbol(const char* name) const {
        auto fn = reinterpret_cast<T>(dlsym(handle, name));
        require(fn != nullptr, "missing SDK symbol: " + std::string(name));
        return fn;
    }

    Solver(const Path& build, int ordinal)
        : path(fs::canonical(build / (ordinal < 0 ? "libwf_solver.so" : "libwf_cuda.so"))),
          hash(digest(path)), handle(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)), device(ordinal) {
        if (!handle) throw std::runtime_error(dlerror());
        require(hash == digest(path), "solver library changed");
        double target[]{1, 0, 0, 1, 0, 0}, weights[]{1, 1}, fixed[]{7, NAN};
        wf_field_input_v1 probe{};
        probe.shape_zyx[0] = probe.shape_zyx[1] = 1;
        probe.shape_zyx[2] = probe.nodes = 2;
        std::fill_n(probe.spacing_xyz, 3, 1);
        probe.target_xyz = target;
        probe.weights = weights;
        probe.fixed = fixed;
        probe.rtol = 1e-12;
        probe.maxiter = 1;
        Values field(2, NAN);
        solve(probe, WF_FIELD_JACOBI, field);
        require(field == Values{7, 8}, "native field device probe failed");
    }
    Solver(const Solver&) = delete;
    ~Solver() { dlclose(handle); }

    wf_field_report_v1 solve(wf_field_input_v1 input, int policy, Values& field) const {
        char error[256]{};
        wf_field_report_v1 r{};
        wf_field_preconditioner_v1 details{};
        input.device = device;
        int status;
        if (policy == WF_FIELD_JACOBI)
            status = symbol<decltype(&wf_field_solve_v1)>("wf_field_solve_v1")(
                &input, field.data(), field.size(), &r, error);
        else
            status = symbol<decltype(&wf_field_solve_preconditioned_v1)>("wf_field_solve_preconditioned_v1")(
                &input, policy, field.data(), field.size(), &r, &details, error);
        require(!status, error);
        require(r.converged == 1 && r.iterations <= input.maxiter && std::isfinite(r.residual_scale) &&
                r.residual_scale > 0 && r.residual_norm >= 0 && r.residual_norm <= input.rtol * r.residual_scale,
                "field did not converge");
        if (policy == WF_FIELD_SPECTRAL || (policy == WF_FIELD_AUTO && details.spectral_kind))
            require(details.spectral_kind >= 1 && details.spectral_kind <= 3 &&
                    std::isfinite(details.alpha) && details.alpha > 0, "invalid spectral response");
        if (policy == WF_FIELD_GEOMETRIC || policy == WF_FIELD_AMG)
            require(!details.spectral_kind && (details.projected_groups == 0 || details.projected_groups == 1),
                    "invalid AMG response");
        return r;
    }
};

int preconditioner(const std::string& name) {
    static const std::map<std::string, int> options{{"jacobi", WF_FIELD_JACOBI}, {"amg", WF_FIELD_AMG},
        {"spectral", WF_FIELD_SPECTRAL}, {"geometric", WF_FIELD_GEOMETRIC}, {"auto", WF_FIELD_AUTO}};
    require(options.contains(name), "unknown preconditioner");
    return options.at(name);
}

Values measure(const Grid& grid, const Solver& device, const Solver& cpu, int repeats,
               double rtol, std::string policy, size_t chunk, Json& row) {
    auto n = grid.weights.data.size();
    Values field(n), anchors(n, NAN), times;
    anchors[0] = 0;
    wf_field_input_v1 input{};
    std::copy_n(grid.weights.shape.begin(), 3, input.shape_zyx);
    std::copy_n(grid.spacing.begin(), 3, input.spacing_xyz);
    input.nodes = n;
    input.target_xyz = grid.target.data.data();
    input.weights = grid.weights.data.data();
    input.fixed = anchors.data();
    input.pair_weight = 3;
    input.rtol = rtol;
    input.maxiter = chunk ? 256 : 4000;
    input.device = -1;
    auto kind = preconditioner(policy);
    require(!chunk || kind != WF_FIELD_SPECTRAL, "invalid Schwarz policy");
    require(chunk || device.device < 0 || kind == WF_FIELD_JACOBI || kind == WF_FIELD_GEOMETRIC, "invalid CUDA policy");
    Values scratch(n);
    auto verify = input;
    verify.maxiter = 0;
    verify.initial = field.data();
    double relative = 0;
    wf_schwarz_report_v1 s{};
    wf_field_report_v1 r{};
    for (int rep = 0; rep <= repeats; ++rep) {
        std::fill(field.begin(), field.end(), NAN);
        s = {};
        auto start = Clock::now();
        if (chunk) {
            char error[256]{};
            wf_schwarz_options_v1 opt{chunk, 2, 4, 200000, 4000, std::max(std::numeric_limits<double>::denorm_min(), rtol / 100),
                                       0, WF_SCHWARZ_TRILINEAR, kind, 0, 1};
            size_t history = 0;
            auto receive = [](void* count, size_t size, const double* values) -> int {
                *static_cast<size_t*>(count) = size;
                return !values || !size || size > 257;
            };
            auto solve = cpu.symbol<decltype(&wf_schwarz_solve_history_v1)>("wf_schwarz_solve_history_v1");
            auto code = solve(&input, &opt, field.data(), n, &s, receive, &history, error);
            require(!code, error);
            require(s.reason == WF_SCHWARZ_CONVERGED && history == s.iterations + 1 &&
                    s.iterations <= s.sweeps && s.sweeps <= input.maxiter &&
                    s.local_solves == s.tiles * s.sweeps, "invalid Schwarz result");
        } else r = device.solve(input, kind, field);
        auto duration = elapsed(start);
        require(field.front() == 0 && std::ranges::all_of(field, [](double x) { return std::isfinite(x); }),
                "invalid field or anchor");
        std::fill(scratch.begin(), scratch.end(), NAN);
        auto check = cpu.solve(verify, WF_FIELD_JACOBI, scratch);
        require(scratch == field, "CPU residual check changed the field");
        relative = check.residual_norm / check.residual_scale;
        require(relative <= rtol, "CPU residual exceeds tolerance");
        if (rep) times.push_back(duration * 1e-9);
    }
    row = {{"median_s", distribution(times)["median"]}, {"runs_s", times},
           {"cpu_relative_residual", relative}};
    if (chunk) {
        row["chunk"] = chunk;
        row["local"] = policy;
        row["sweeps"] = s.sweeps;
        row["last_coarse"] = nullptr;
        if (s.coarse_size)
            row["last_coarse"] = {{"kind", "trilinear"}, {"factor", 4}, {"size", s.coarse_size},
                                  {"nnz", s.coarse_nnz}, {"method", s.coarse_iterative ? "amg-pcg" : "direct"},
                                  {"setup_s", s.coarse_seconds}};
        row["last_local"] = {{"local_solves", s.local_solves}, {"local_iterations", s.local_iterations},
                             {"local_seconds", s.local_seconds}, {"nonconverged", s.nonconverged},
                             {"preconditioner", policy}, {"rtol", s.local_rtol}};
    } else {
        row["policy"] = policy;
        row["iterations"] = r.iterations;
        row["shape_zyx"] = grid.weights.shape;
    }
    return field;
}

int main(int argc, char** argv) try {
    std::map<std::string, std::string> args{{"--build", ""}, {"--source", ""}, {"--repeats", "3"},
        {"--rtol", "1e-10"}, {"--device", "cpu"}, {"--chunk", "0"}, {"--policy", "jacobi"}, {"--local", "jacobi"}};
    for (int i = 1; i < argc; i += 2) {
        if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
            std::cout << "fields --build DIR --source RECIPE [--repeats N --rtol T --device DEVICE --chunk N --policy NAME --local NAME]\n";
            return 0;
        }
        require(i + 1 < argc && args.contains(argv[i]), "invalid argument");
        args.at(argv[i]) = argv[i + 1];
    }
    auto number = [&](std::string key) {
        auto value = Json::parse(args.at(key));
        require(value.is_number_integer() && value >= 0 && value < INT_MAX, "invalid " + key);
        return value.get<int>();
    };
    int repeats = number("--repeats"), chunk = number("--chunk");
    double rtol = Json::parse(args["--rtol"]).get<double>();
    require(repeats > 0 && rtol > 0 && rtol < 1, "invalid repetitions or tolerance");
    auto build = fs::canonical(args["--build"]), exe = build / "sprezzatura", source = fs::canonical(args["--source"]);
    auto name = args["--device"];
    require(std::regex_match(name, std::regex("cpu|cuda(:(0|[1-9][0-9]*))?")), "invalid device");
    int ordinal = name == "cpu" ? -1 : name == "cuda" ? 0 : std::stoi(name.substr(5));
    require(!setenv("WF_SOLVER_LIBRARY", (build / "libwf_solver.so").c_str(), 1), "cannot configure solver");
    if (ordinal >= 0) require(!setenv("WF_CUDA_LIBRARY", (build / "libwf_cuda.so").c_str(), 1), "cannot configure CUDA");
    Json report;
    auto grid = workflow(exe, source, repeats, report["workflow"]);
    Solver cpu(build, -1);
    std::unique_ptr<Solver> gpu;
    if (ordinal >= 0) gpu = std::make_unique<Solver>(build, ordinal);
    const Solver& device = gpu ? *gpu : cpu;
    report["executable_sha256"] = digest(exe);
    report["recipe_sha256"] = digest(source);
    report["sdk_solver_sha256"] = device.hash;
    report["host"] = platform();
    report["cpu_threads"] = getenv("WF_FIELD_THREADS") ? getenv("WF_FIELD_THREADS") : "automatic";
    report["cuda_graph"] = getenv("WF_CUDA_PCG_GRAPH") ? getenv("WF_CUDA_PCG_GRAPH") : "0";
    report["sdk_device"] = name;
    report["rtol"] = rtol;
    auto& rows = report["grid_only"];
    measure(grid.subsample(), device, cpu, repeats, rtol, args["--policy"], 0, rows["coarse_subsample"]);
    auto fine = measure(grid, device, cpu, repeats, rtol, args["--policy"], 0, rows["fine"]);
    if (chunk) {
        auto& row = rows["cpu_schwarz"];
        auto field = measure(grid, device, cpu, repeats, rtol, args["--local"], chunk, row);
        double difference = 0;
        for (size_t i = 0; i < fine.size(); ++i) difference = std::max(difference, std::abs(fine[i] - field[i]));
        row["max_difference_from_fine"] = difference;
    }
    require(device.hash == digest(device.path) && cpu.hash == digest(cpu.path), "solver library changed");
    std::cout << report.dump(2) << '\n';
} catch (const std::exception& e) {
    return fail(e);
}
