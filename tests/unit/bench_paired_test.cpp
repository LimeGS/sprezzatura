#define BENCH_TEST
#include "paired.cpp"

using namespace bench;

template<class F> void rejects(F fn, std::string_view reason) {
    try {
        fn();
    } catch (const std::exception& e) {
        require(std::string_view(e.what()).find(reason) != std::string_view::npos, e.what());
        return;
    }
    throw std::runtime_error("expected rejection: " + std::string(reason));
}

void statistics(Json spec) {
    spec["pairs"] = 10;
    spec["warmups"] = 2;
    auto rows = Json::array();
    int first = 0;
    for (auto& arm : schedule(spec)) {
        auto row = arm.record();
        if (rows.size() % 2 == 0 && arm.role == "reference") ++first;
        row["run"]["elapsed_ns"] = arm.role == "reference" ? 9 : 4;
        row["check"]["elapsed_ns"] = 1;
        rows.push_back(row);
    }
    auto stats = summarize(spec, rows);
    require(first == 6 && stats["status"] == "PASS" && !stats["promoted"].get<bool>() &&
            stats["metrics"]["s"]["ci95"] == Json::array({2, 2}) &&
            stats["metrics"]["reduction_pct"]["median"] == 50, "unexpected gate");
    for (auto& row : rows)
        if (row["role"] == "candidate") row["run"]["elapsed_ns"] = 14;
    auto regression = summarize(spec, rows);
    require(regression["non_regression"] == false && regression["metrics"]["reduction_pct"]["median"] == -50,
            "regression passed");
    rows[0]["status"] = "FAIL";
    require(summarize(spec, rows)["status"] == "FAIL", "warmup failure ignored");
    rows.erase(rows.end() - 1);
    rejects([&] { summarize(spec, rows); }, "incomplete schedule");

    // Frozen order and bootstrap intervals from the previous harness at c48d8c1.
    spec["seed"] = 723;
    rows.clear();
    std::string order;
    for (auto& arm : schedule(spec)) {
        auto row = arm.record();
        if (rows.size() % 2 == 0) order += arm.role.front();
        row["run"]["elapsed_ns"] = arm.role == "reference" ? 9 : arm.pair;
        row["check"]["elapsed_ns"] = 1;
        rows.push_back(row);
    }
    auto metrics = summarize(spec, rows)["metrics"];
    require(order == "rcrccrrccrcr" && metrics["q"]["ci95"] == Json::array({.3, .8}) &&
            metrics["s"]["ci95"] == Json::array({1.25, 3.506249999999909}), "seed drift");
}

void campaign(const Path& root, const Path& harness) {
    auto input = root / "input", lock = root / "lock", folder = root / "run";
    write_new(input, "123");
    Json spec{{"case", "copy"}, {"phase", "P01"}, {"input", input}, {"seed", 123},
              {"pairs", 2}, {"warmups", 0}, {"threads", 1}, {"timeout_s", 3}};
    for (std::string role : {"reference", "candidate", "verifier"}) {
        auto path = root / role;
        std::string script = "#!/bin/sh\nset -eu\n";
        if (role == "verifier") script += R"SH(
hash() { openssl dgst -sha256 -r < "$1" | cut -c1-64; }
status=PASS
cmp -s "$1" "$2" || status=FAIL
echo "{\"status\":\"$status\",\"backend\":\"cpu\",\"implementation_sha256\":\"$(hash "$(cat binary.txt)")\",\"input_sha256\":\"$(hash "$1")\",\"output_sha256\":\"$(hash "$2")\",\"metrics\":{\"size\":$(wc -c < "$2")}}"
)SH";
        else {
            script += "echo \"$0\" > binary.txt\n";
            script += role == "reference" ? "cp \"$1\" \"$2\"\n" : "awk '{printf \"%d\",$1}' \"$1\" > \"$2\"\n";
        }
        write_new(path, script, 0755);
        spec[role] = {{"entry", path}, {"implementation", path}, {"revision", digest(path)},
                      {"dependencies", Json::array()}};
    }
    statistics(spec);
    freeze(spec, lock, harness);
    rejects([&] { freeze(spec, lock, harness); }, "cannot create");
    auto result = run(lock, folder, harness);
    require(result["valid_pairs"] == 2 && result["status"] == "INCONCLUSIVE" &&
            report(folder, harness) == result, "invalid copy campaign: " + result.dump());
    auto csv = read(folder / "samples.csv");
    require(std::count(csv.begin(), csv.end(), '\n') == 5, "wrong sample count");
    rejects([&] { run(lock, folder, harness); }, "already exists");
    rejects([&] { report(folder, lock); }, "harness drift");
    for (auto [path, reason] : {std::pair{"host.json", "host drift"},
                               {"00000-sample-0-reference/result", "output drift"},
                               {"samples.json", "sample drift"}}) {
        auto file = folder / path;
        auto original = read(file);
        fs::remove(file);
        if (std::string(path) == "samples.json") {
            auto data = Json::parse(original);
            auto& time = data["samples"][0]["run"]["elapsed_ns"];
            time = time.get<int64_t>() + 1;
            publish(file, data);
        } else write_new(file, "{}");
        rejects([&] { report(folder, harness); }, reason);
        fs::remove(file);
        write_new(file, original);
    }
    auto wrong = spec;
    wrong["candidate"]["implementation"] = input;
    freeze(wrong, root / "bad", harness);
    result = run(root / "bad", root / "bad-run", harness);
    require(result["status"] == "FAIL" && result["failures"].size() == 2, "wrong implementation accepted");
    wrong["candidate"]["implementation"] = spec["reference"]["implementation"];
    rejects([&] { identity(wrong, harness); }, "identical implementation");
    wrong["candidate"] = spec["reference"];
    rejects([&] { identity(wrong, harness); }, "identical");
    std::ofstream(input) << "00123";
    rejects([&] { run(lock, root / "stale", harness); }, "drift");
    require(!fs::exists(root / "stale"), "created stale campaign");
    freeze(spec, root / "quality", harness);
    result = run(root / "quality", root / "fail", harness);
    require(result["status"] == "FAIL" && result["failures"].size() == 2 && result["valid_pairs"] == 0 &&
            load(root / "fail/samples.json")["samples"].size() == 4, "failed samples lost");
}

int main(int, char** argv) try {
    auto harness = fs::canonical(argv[0]);
    auto path = (harness.parent_path() / "paired-XXXXXX").string();
    require(mkdtemp(path.data()), "mkdtemp failed");
    campaign(path, harness);
    fs::remove_all(path);
} catch (const std::exception& e) {
    return fail(e);
}
