// Measure zero and tile-seeded corrections against one physical objective.
#include "tiles_e2.hpp"
#include "wf/arrays.hpp"
#include "wf/tile_merge.hpp"

namespace e2 {
using wf::flow::Array;
using wf::flow::load_array;
using wf::flow::save_array;
const std::vector<size_t> dims{5, 5, 48};

std::string prepare(const Path& folder, Shape grid, const Values& data, const Values& seed, double slope) {
    mkdir_new(folder);
    std::ostringstream stream;
    rows(stream, grid, data, seed, slope);
    write_new(folder / "problem.rows", stream.view());
    return digest(folder / "problem.rows");
}

Json command(const Path& folder, Strings args, const std::string& name) {
    auto result = timed(args, folder, name, 60);
    require(result.at("returncode") == 0 && result.at("timeout") == false, "failed " + name + " in " + folder.string());
    return load(folder / (name + ".stdout"));
}

Values solve(const Path& exe, const Path& folder, const std::string& problem, Shape grid, int sweep,
             std::string replay = "") {
    Strings cmd{exe};
    if (sweep) cmd.insert(cmd.end(), {"--block-size", std::to_string(width)});
    bool continuous = replay == "continuous";
    auto mode = sweep <= 1 || continuous ? "solve" : "resume";
    if (replay == "resume-to") mode = "resume-to";
    cmd.insert(cmd.end(), {mode, "problem.rows", continuous ? "continuous" : "state",
                           replay.empty() ? sweep ? "1" : "128" : std::to_string(sweep)});
    auto receipt = command(folder, cmd, replay.empty() ? "solve-" + std::to_string(sweep) : replay);
    validate(receipt, problem, grid, sweep);
    auto& values = receipt.at("field");
    require(values.is_array() && values.size() == size_t(count(grid)) &&
            std::ranges::all_of(values, [](const Json& x) { return x.is_number(); }), "invalid field");
    return values.get<Values>();
}

Values read_seed(const Path& root) {
    auto dir = root / "merged/field/data";
    auto field = load_array(dir / "field.npy"), mask = load_array(dir / "observed.npy");
    require(field.shape == dims && mask.shape == dims && mask.data == Values(nodes, 1) &&
            std::ranges::all_of(field.data, [](double v) { return std::isfinite(v); }), "tile support changed");
    return field.data;
}

std::string seed_digest(const Values& seed) {
    auto volume = Json::array();
    for (int z = 0; z < 5; ++z) {
        auto plane = Json::array();
        for (int y = 0; y < 5; ++y) {
            auto start = seed.begin() + (z * 5 + y) * 48;
            plane.push_back(Values(start, start + 48));
        }
        volume.push_back(plane);
    }
    std::istringstream input(volume.dump());
    return sha256(input);
}

Values initialize(const Path& exe, const Path& root, const Values& data, Clock::time_point& boundary, Strings& inputs) {
    Array prior{{3, 3, 25}, Values(225)}, phase{dims, Values(nodes)};
    for (size_t i = 0; i < prior.data.size(); ++i) prior.data[i] = 2.125 - (i % 25) / 8.;
    for (int i = 0; i < nodes; ++i) phase.data[i] = float((1 + std::cos(2 * std::numbers::pi * (data[i] - .25))) / 2);
    save_array(root / "prior.npy", prior);
    save_array(root / "phase.npy", phase, "<f4");
    auto tiles = Json::array();
    constexpr Shape local{5, 5, 32};
    for (int k : {0, 1}) {
        int start = 16 * k, sign = 1 - 2 * k;
        Values values(count(local));
        for (int i = 0; i < count(local); ++i) values[i] = sign * data[i / 32 * 48 + start + i % 32];
        auto dir = root / ("solve-" + std::to_string(k));
        auto problem = prepare(dir, local, values, Values(count(local)), -sign / 16.);
        inputs.push_back(problem);
        auto field = solve(exe, dir, problem, local, 0);
        save_array(dir / "tile.npy", Array{{5, 5, 32}, field});
        save_array(dir / "mask.npy", Array{{5, 5, 32}, Values(count(local), 1)}, "|b1");
        tiles.push_back({{"lo", {0, 0, start}}, {"field", dir / "tile.npy"}, {"mask", dir / "mask.npy"}});
    }
    Json recipe{{"schema", "sprezzatura-native-v1"}, {"frame", "oracle"}, {"calibration", "one unit per turn"},
                {"sheet_step", 1}, {"grid", {{"shape_zyx", shape}, {"spacing_xyz", {2, 2, 2}}}},
                {"merge", {{"tiles", tiles}, {"overlap", 8}, {"prior", "prior.npy"},
                           {"prior_grid", {{"spacing_xyz", {4, 4, 4}}}}, {"phase_weights", "phase.npy"},
                           {"join", "overlap"}, {"align_signs", true}}}};
    publish(root / "TILES.json", recipe);
    boundary = Clock::now();
    auto result = command(root, {exe.parent_path() / "sprezzatura", "scroll", "merge", "--config", "TILES.json",
                                 "--output", "merged"}, "merge");
    auto& meta = result.at("result");
    require(meta.at("method") == "tile-merge" && meta.at("pairs") == 1 && meta.at("converged").is_null() &&
            meta.at("signs") == Json::array({1, -1}) && meta.at("observed") == nodes && meta.at("stored") == nodes,
            "incorrect tile join");
    return read_seed(root);
}

// The native CLI omits the anchor label. Replay the SDK merge outside the timing boundary.
void check_anchor(const Path& root, const Values& seed) {
    std::vector<wf::flow::Tile> tiles;
    for (size_t k : {0, 1}) {
        auto dir = root / ("solve-" + std::to_string(k));
        tiles.push_back({{0, 0, k * 16}, load_array(dir / "tile.npy"), load_array(dir / "mask.npy")});
    }
    auto phase = load_array(root / "phase.npy");
    wf::flow::MergeOptions options;
    options.phase = &phase;
    options.prior_geometry = wf::flow::Geometry{{}, {4, 4, 4}};
    auto merged = wf::flow::merge_tiles(tiles, {5, 5, 48}, {{}, {2, 2, 2}}, load_array(root / "prior.npy"), 8, options);
    require(merged.anchors == Strings{"coarse", "coarse"} && merged.field.data == seed, "wrong tile anchor");
}

auto ns(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

Json trial(const Path& exe, const Path& folder, const Fixture& f, bool warm) {
    auto start = Clock::now(), boundary = start;
    Strings inputs;
    auto seed = warm ? initialize(exe, folder, f.data, boundary, inputs) : Values(nodes);
    auto ready = warm ? Clock::now() : start;
    double initial = f.residual(seed) / f.scale;
    require(warm ? std::isfinite(initial) && initial > rtol : initial == 1, "invalid starting residual");
    auto work = folder / "global";
    auto problem = prepare(work, shape, f.data, seed, -1. / 16);
    Values field;
    int sweep = 0;
    double relative = initial;
    while (relative > rtol && sweep < budget) {
        field = solve(exe, work, problem, shape, ++sweep);
        for (int i = 0; i < nodes; ++i) field[i] += seed[i];
        relative = f.residual(field) / f.scale;
    }
    require(relative <= rtol, "global tolerance not reached");
    auto verified = Clock::now();
    Values error(nodes);
    for (int i = 0; i < nodes; ++i) error[i] = std::abs(field[i] - f.expected[i]);
    int worst = std::max_element(error.begin(), error.end()) - error.begin();
    require(error[worst] <= turns, "field differs from Neumann solution");
    auto energy = f.energy(field);
    auto output = folder / "field.npy";
    save_array(output, Array{dims, field});
    auto reloaded = load_array(output);
    require(reloaded.shape == dims && reloaded.data == field, "published field changed");
    auto output_sha = digest(output), seed_sha = seed_digest(seed);
    auto end = Clock::now();
    if (warm) check_anchor(folder, seed);
    return {{"run", {{"elapsed_ns", ns(start, verified)}}}, {"check", {{"elapsed_ns", ns(verified, end)}}},
            {"times_ns", {{"tiles", ns(start, boundary)}, {"merge", ns(boundary, ready)},
                          {"schwarz", ns(ready, verified)}, {"verify_publish", ns(verified, end)}, {"total", ns(start, end)}}},
            {"local_sha256", inputs}, {"seed_sha256", seed_sha}, {"correction_sha256", problem},
            {"generations", generations(work / "state", problem, sweep)}, {"output_sha256", output_sha},
            {"initial_relative_residual", initial}, {"relative_residual", relative}, {"energy", energy},
            {"max_error_turns", error[worst]}, {"worst_zyx", {worst / 240, worst / 48 % 5, worst % 48}}, {"sweeps", sweep}};
}

Json identity(const Json& row) {
    Json result;
    for (auto key : {"local_sha256", "seed_sha256", "correction_sha256", "generations", "output_sha256", "sweeps"})
        result[key] = row.at(key);
    return result;
}

void audit(const Path& exe, const Path& folder, std::string role) {
    require(role == "reference" || role == "candidate", "invalid audit role");
    mkdir_new(folder);
    auto row = trial(exe, folder, Fixture{}, role == "candidate");
    Json rss;
    for (auto [label, who] : {std::pair{"adapter", RUSAGE_SELF}, {"largest_child", RUSAGE_CHILDREN}}) {
        struct rusage usage{};
        require(!getrusage(who, &usage), "getrusage failed");
        rss[label] = usage.ru_maxrss * (std::string(system_info().sysname) == "Darwin" ? 1 : 1024);
    }
    auto work = folder / "global";
    auto seed = role == "candidate" ? read_seed(folder) : Values(nodes);
    require(row.at("seed_sha256") == seed_digest(seed) && row.at("correction_sha256") == digest(work / "problem.rows"),
            "restart input drift");
    int sweeps = row.at("sweeps");
    std::string problem = row.at("correction_sha256");
    for (std::string mode : {"continuous", "resume-to"}) {
        auto field = solve(exe, work, problem, shape, sweeps, mode);
        auto chain = generations(work / (mode == "continuous" ? "continuous" : "state"), problem, sweeps);
        require(row.at("generations") == chain, "checkpoint drift after restart");
        for (int i = 0; i < nodes; ++i) field[i] += seed[i];
        require(field == load_array(folder / "field.npy").data, "restart field drift");
    }
    publish(folder / "restart.json", {{"role", role}, {"identity", identity(row)}, {"peak_rss_bytes", rss}});
}

void campaign(const Path& exe, const Path& output, const Strings& args) {
    mkdir_new(output);
    Fixture f;
    auto physical = prepare(output / "objective", shape, f.data, Values(nodes), -1. / 16);
    auto info = host();
    info["timing"] = "prepared observations through independent check and publication, ns";
    info["restart"] = "separate fresh process per arm, single-sweep resumes vs continuous";
    info["memory"] = "peak RSS bytes per fresh adapter and largest child before continuous replay";
    auto harness = fs::canonical(args.front()), merge = exe.parent_path() / "sprezzatura";
    auto git = timed({"git", "-C", fs::current_path(), "rev-parse", "HEAD"}, output, "revision", 20);
    require(git.at("returncode") == 0, "missing source revision");
    Json spec{{"case", "tiles-schwarz-e2"}, {"warmups", 2}, {"pairs", 10}, {"seed", 723},
              {"rtol", rtol}, {"max_error_turns", turns}, {"budget", budget}, {"block_size", width},
              {"platform_revision", read(output / "revision.stdout").substr(0, 40)}, {"command", args},
              {"requested_backend", "cpu"}, {"effective_backend", "cpu"}, {"shape", shape},
              {"modules", {{"sprezzatura", digest(merge)}}}, {"objective_sha256", physical},
              {"binary_sha256", digest(exe)}, {"harness_sha256", digest(harness)},
              {"paired_sha256", digest("benchmarks/paired.hpp")}, {"oracle_sha256", digest("benchmarks/tiles_e2.hpp")},
              {"host", info}, {"bootstrap_replicates", replicates}};
    publish(output / "protocol.json", spec);
    auto records = Json::array();
    std::ostringstream csv;
    csv << "stage,pair,role,sweeps,tiles_ns,merge_ns,schwarz_ns,verify_publish_ns,total_ns,relative_residual,max_error_turns\r\n";
    for (auto& arm : schedule(spec)) {
        auto dir = output / arm.name();
        mkdir_new(dir);
        auto row = arm.record();
        try {
            row.update(trial(exe, dir, f, arm.role == "candidate"));
            require((row.at("correction_sha256") == physical) == (arm.role == "reference"), "wrong seed");
        } catch (const std::exception& e) {
            row["status"] = "FAIL";
            row["error"] = e.what();
            publish(dir / "sample.json", row);
            throw;
        }
        publish(dir / "sample.json", row);
        records.push_back(row);
        csv << arm.stage << ',' << arm.pair << ',' << arm.role << ',' << row["sweeps"];
        for (auto key : {"tiles", "merge", "schwarz", "verify_publish", "total"}) csv << ',' << row["times_ns"][key];
        csv << ',' << row["relative_residual"] << ',' << row["max_error_turns"] << "\r\n";
    }
    Json audits;
    for (std::string role : {"reference", "candidate"}) {
        auto dir = output / ("restart-" + role);
        auto child = execute({harness, exe, dir, "--audit", role}, ".", 1, 2);
        require(!child.code, "restart audit failed");
        auto restart = load(dir / "restart.json");
        require(restart.at("role") == role, "wrong restart role");
        for (auto& row : records)
            if (row.at("role") == role) require(identity(row) == restart.at("identity"), "irreproducible tile experiment");
        audits[role] = restart;
    }
    require(spec.at("binary_sha256") == digest(exe) && spec.at("modules").at("sprezzatura") == digest(merge) &&
            spec.at("harness_sha256") == digest(harness) && digest(output / "objective/problem.rows") == physical, "identity drift");
    publish(output / "samples.json", records);
    auto report = summarize(spec, records);
    report["restart"] = audits;
    report["numerical_status"] = "PASS";
    publish(output / "report.json", report);
    write_new(output / "samples.csv", csv.str());
    std::cout << report << '\n';
}
} // namespace e2

int main(int argc, char** argv) try {
    using namespace e2;
    require(argc == 3 || (argc == 5 && std::string(argv[3]) == "--audit"),
            "tiles_e2 BINARY NEW_FOLDER [--audit reference|candidate]");
    auto exe = fs::canonical(argv[1]), folder = fs::absolute(argv[2]);
    if (argc == 5) audit(exe, folder, argv[4]);
    else campaign(exe, folder, Strings(argv, argv + argc));
} catch (const std::exception& e) {
    return bench::fail(e);
}
