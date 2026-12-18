// Resident and spilled rows under the same Linux address-space ceiling.
#include "paired.hpp"
#include "schwarz.hpp"

using namespace bench;
constexpr int nodes = 65536;
constexpr int limit = 128 << 20;

Json measure(const Path& exe, const Path& root, const Arm& arm) {
    auto folder = root / arm.name(), session = folder / "session";
    mkdir_new(folder);
    Strings cmd{exe, "--block-size", "128"};
    if (arm.role == "candidate") cmd.push_back("--spill-rows");
    cmd.insert(cmd.end(), {"solve", root / "input.rows", session, "1"});
    auto output = folder / "output.json";
    File out(output), err(folder / "errors");
    auto p = execute(cmd, ".", out.fd, err.fd, 0, {}, limit);
    auto start = Clock::now();
    require(p.code == 0, "native process failed, see " + folder.string());
    auto result = load(output);
    auto pointer = read(session / "CURRENT");
    require(hex_digest(pointer) && digest(session / pointer) == pointer, "bad generation");
    row_storage.validate(result);
    require(result.at("converged") == true && result.at("blocks") == 512 &&
            result.at("iterations") == 1, "wrong solve");
    require(result.at("energy") == 0 && result.at("relative_residual") == 0, "wrong residual");
    auto& field = result.at("field");
    require(field.is_array() && field.size() == nodes, "wrong field shape");
    for (int i = 0; i < nodes; ++i) require(field[i] == i % 17, "wrong field");
    auto row = arm.record();
    row["run"]["elapsed_ns"] = p.ns;
    row["check"]["elapsed_ns"] = elapsed(start);
    row["rss_kib"] = p.peak;
    row["generation"] = pointer;
    row["output_sha256"] = digest(output);
    return row;
}

int main(int argc, char** argv) try {
    require(argc == 3, "row_storage BINARY NEW_FOLDER");
    require(std::string(system_info().sysname) == "Linux", "Linux wait4 peak RSS required");
    auto exe = fs::canonical(argv[1]), root = fs::absolute(argv[2]);
    mkdir_new(root);
    std::ostringstream source;
    source << "WFROWS1 16 64 64 0 " << nodes << '\n';
    for (int i = 0; i < nodes; ++i) source << "1 " << i % 17 << " 1 " << i << " 1\n";
    write_new(root / "input.rows", source.view());
    require(digest(root / "input.rows") == row_storage.id, "diagonal fixture drift");
    auto info = host();
    info["timing"] = "fork through native exit plus in-process output checks, ns";
    info["load"] = load_average();
    info["scratch"] = "C library tmpfile, backing depends on host";
    Json spec{{"case", "diagonal-65536"}, {"warmups", 2}, {"pairs", 10}, {"seed", 723},
              {"limit_bytes", limit}, {"binary_sha256", digest(exe)}, {"input_sha256", digest(root / "input.rows")},
              {"harness_sha256", digest("/proc/self/exe")}, {"paired_sha256", digest("benchmarks/paired.hpp")},
              {"host", info}, {"bootstrap_replicates", replicates},
              {"acceptance", "exact entire field and zero residual, identical generations and receipts"}};
    publish(root / "protocol.json", spec);
    auto records = Json::array();
    std::map<std::string, Values> rss;
    for (auto& arm : schedule(spec)) {
        auto row = measure(exe, root, arm);
        publish(root / arm.name() / "sample.json", row);
        if (arm.stage == "sample") rss[arm.role].push_back(row.at("rss_kib"));
        records.push_back(row);
    }
    require(spec.at("binary_sha256") == digest(exe) && digest(root / "input.rows") == row_storage.id,
            "executable or input changed");
    for (auto key : {"output_sha256", "generation"})
        for (auto& row : records) require(row.at(key) == records[0].at(key), std::string(key) + " drift");
    auto report = summarize(spec, records);
    for (auto& [role, values] : rss) report["rss_kib"][role] = distribution(values);
    publish(root / "samples.json", records);
    publish(root / "report.json", report);
    std::cout << report << '\n';
} catch (const std::exception& e) {
    return fail(e);
}
