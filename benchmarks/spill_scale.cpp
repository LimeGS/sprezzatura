// Check paged Schwarz scheduling, publication and restart above the original size limits.
#include "bench.hpp"
#include "schwarz.hpp"

using namespace bench;
constexpr int nodes = 128 * 128 * 64, rows = 2 * nodes + 1;
constexpr int width = 1024, limit = 24 << 20;

void fixture(const Path& path) {
    File file(path);
    std::unique_ptr<FILE, int(*)(FILE*)> stream(fdopen(dup(file.fd), "w"), fclose);
    require(stream != nullptr, "cannot create fixture");
    fprintf(stream.get(), "WFROWS1 128 128 64 1 %d\n0 3\n", rows);
    for (int i = 1; i < nodes; ++i)
        for (int j = 0; j < (i == nodes - 1 ? 5 : 2); ++j)
            fprintf(stream.get(), "1 %d 2 0 -1 %d 1\n", i % 17, i);
    require(!fflush(stream.get()) && !ferror(stream.get()), "fixture write failed");
}

int main(int argc, char** argv) try {
    require(argc == 3, "spill_scale BINARY NEW_FOLDER");
    require(std::string(system_info().sysname) == "Linux", "Linux wait4 RSS units required");
    auto exe = fs::canonical(argv[1]), root = fs::absolute(argv[2]);
    mkdir_new(root);
    auto source = root / "input.rows";
    fixture(source);
    auto problem = digest(source), engine = digest(exe);
    require(problem == spill_scale.id, "spill fixture drift");
    auto measure = [&](int block, std::string action, Strings args) {
        Strings cmd{exe, "--spill-rows", "--block-size", std::to_string(block), action, "input.rows"};
        cmd.insert(cmd.end(), args.begin(), args.end());
        File out(root / (action + ".json")), err(root / (action + ".err"));
        auto p = execute(cmd, root, out.fd, err.fd, 0, {}, limit);
        require(!p.code, action + " failed, see " + (root / (action + ".err")).string());
        return Json{{"elapsed_ns", p.ns}, {"peak_rss_kib", p.peak}};
    };
    Json records;
    records["schedule"] = measure(1, "schedule", {});
    records["stop"] = measure(width, "solve", {"restarted", "0"});
    records["resume"] = measure(width, "resume-to", {"restarted", "1"});
    records["verify"] = measure(width, "verify", {"restarted"});
    fs::rename(root / "solve.json", root / "stop.json");
    fs::rename(root / "solve.err", root / "stop.err");
    records["continuous"] = measure(width, "solve", {"continuous", "1"});
    // Read the large receipts only after the last fork.
    {
        auto schedule = load(root / "schedule.json");
        auto& ends = schedule.at("batch_ends");
        require(schedule.at("blocks") == nodes && ends.is_array() && ends.size() == nodes, "invalid paged schedule");
        for (int i = 0; i < nodes; ++i) require(ends[i] == i + 1, "invalid batch");
    }
    {
        auto paused = load(root / "stop.json");
        spill_scale.validate(paused);
        auto& field = paused.at("field");
        require(paused.at("problem_sha256") == problem && paused.at("iterations") == 0 &&
                paused.at("converged") == false && field.is_array() && field.size() == nodes &&
                field[0] == 3, "wrong initial generation");
        for (int i = 1; i < nodes; ++i) require(field[i] == 0, "wrong initial value");
    }
    auto id = read(root / "restarted/CURRENT");
    require(hex_digest(id) && read(root / "continuous/CURRENT") == id &&
            digest(root / "restarted" / id) == id && digest(root / "continuous" / id) == id,
            "generation differs on restart");
    auto hash = digest(root / "verify.json");
    require(digest(root / "solve.json") == hash && digest(root / "resume-to.json") == hash,
            "receipt differs on restart");
    auto r = load(root / "verify.json");
    // The byte comparison above binds this identity to both solves as well.
    spill_scale.validate(r);
    auto& field = r.at("field");
    require(r.at("problem_sha256") == problem && r.at("iterations") == 1 &&
            r.at("method") == "multiplicative-schwarz" && r.at("blocks") == nodes / width &&
            r.at("nodes") == nodes && r.at("rows") == rows && r.at("converged") == true &&
            r.at("energy") == 0 && r.at("residual_norm") == 0 && field.is_array() &&
            field.size() == nodes && digest(source) == problem && digest(exe) == engine,
            "unexpected solution, objective or solver");
    for (int i = 0; i < nodes; ++i) require(field[i] == 3 + i % 17, "unexpected field");
    Json report{{"status", "PASS"}, {"binary_sha256", engine}, {"objective_sha256", problem},
                {"generation_sha256", id}, {"nodes", nodes}, {"rows", rows}, {"terms", 2 * rows},
                {"address_space_bytes", limit}, {"input_bytes", fs::file_size(source)}, {"commands", records}};
    write_new(root / "report.json", report.dump());
    std::cout << report << '\n';
} catch (const std::exception& e) {
    return fail(e);
}
