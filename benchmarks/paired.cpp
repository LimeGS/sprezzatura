#include "paired.hpp"
#include <set>

namespace bench {
std::string fingerprint(const Json& value) {
    std::istringstream bytes(value.dump(-1, ' ', true));
    return sha256(bytes);
}

std::string path_text(const Json& value) {
    auto path = value.get<std::string>();
    require(path.find('\0') == std::string::npos && Path(path).is_absolute() && fs::is_regular_file(path),
            "absolute file required: " + path);
    return path;
}

Json identity(const Json& spec, const Path& harness) {
    require(spec.is_object() && spec.size() == 11, "wrong protocol keys");
    for (std::string key : {"pairs", "warmups", "threads", "seed", "timeout_s"}) {
        auto& value = spec.at(key);
        require(value.is_number_integer() && value >= (key == "warmups" || key == "seed" ? 0 : 1)
                && (key == "seed" || value <= INT_MAX), "invalid " + key);
    }
    require(spec.at("pairs").get<int>() % 2 == 0 && spec.at("warmups").get<int>() % 2 == 0,
            "balanced pairs required");
    for (std::string key : {"case", "phase", "input"})
        require(spec.at(key).get<std::string>().find_first_not_of(" \t\n\v\f\r") != std::string::npos,
                "invalid " + key);
    Json result{{"input", digest(path_text(spec.at("input")))}, {"harness", digest(harness)}};
    std::set<std::string> entries, impls;
    for (std::string role : {"reference", "candidate", "verifier"}) {
        const auto& target = spec.at(role);
        require(target.is_object() && target.size() == 4, "invalid " + role);
        auto revision = target.at("revision").get<std::string>();
        require((revision.size() == 40 || revision.size() == 64) &&
                revision.find_first_not_of("0123456789abcdef") == std::string::npos, "invalid " + role + " revision");
        auto entry = path_text(target.at("entry"));
        require(!access(entry.c_str(), X_OK), "not executable: " + entry);
        auto deps = Json::object();
        require(target.at("dependencies").is_array(), "invalid " + role + " dependencies");
        for (auto& p : target.at("dependencies")) {
            auto dep = path_text(p);
            deps[dep] = digest(dep);
        }
        auto impl = digest(path_text(target.at("implementation")));
        auto adapter = digest(entry);
        result[role] = {{"entry", adapter}, {"implementation", impl}, {"dependencies", deps}};
        entries.insert(adapter);
        impls.insert(impl);
    }
    require(entries.size() == 3, "identical adapter or verifier bytes");
    require(impls.size() == 3, "identical implementation bytes");
    return result;
}

Json freeze(const Json& spec, const Path& lock, const Path& harness) {
    Json protocol{{"spec", spec}, {"hashes", identity(spec, harness)}, {"policy", policy}, {"schema", "paired/v2"}};
    auto key = fingerprint(protocol);
    publish(lock, {{"protocol", protocol}, {"sha256", key}});
    return {{"sha256", key}};
}

const Json& check(const Json& lock) {
    const auto& protocol = lock.at("protocol");
    require(lock.at("sha256") == fingerprint(protocol), "lock digest mismatch");
    require(protocol.at("policy") == policy && protocol.at("schema") == "paired/v2", "unsupported protocol");
    return protocol;
}

Json sample(const Json& protocol, const Path& folder, const Arm& arm, const Path& harness) {
    const auto& spec = protocol.at("spec");
    const auto& hashes = protocol.at("hashes");
    mkdir_new(folder);
    Path output = folder / "result";
    Strings env{"PATH=/bin:/usr/bin", "HOME=" + folder.string(), "TMPDIR=" + folder.string(),
                "LC_ALL=C", "PYTHONHASHSEED=0", "SP_SEED=" + spec.at("seed").dump()};
    for (std::string key : {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"})
        env.push_back(key + "=" + spec.at("threads").dump());
    auto row = arm.record();
    row["status"] = "FAIL";
    row["artifacts"] = folder.filename();
    row["load"] = load_average();
    row["utc_ns"] = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    row["backend_requested"] = "cpu";
    try {
        require(identity(spec, harness) == hashes, "input or implementation drift");
        for (std::string name : {"run", "check"}) {
            auto& target = spec.at(name == "run" ? arm.role : "verifier");
            Strings args{target.at("entry"), spec.at("input"), output.string()};
            row[name] = timed(args, folder, name, spec.at("timeout_s"), env);
            require(row[name]["timeout"] == false, name + " timed out");
            require(row[name]["returncode"] == 0, name + " returned nonzero");
            require(!fs::is_symlink(output) && fs::is_regular_file(output), "missing or indirect result");
            if (name == "run") row["output_sha256"] = digest(output);
        }
        const auto receipt = load(folder / "check.stdout");
        row["receipt"] = receipt;
        require(receipt.at("status") == "PASS" && receipt.at("backend") == "cpu" &&
                receipt.at("implementation_sha256") == hashes.at(arm.role).at("implementation") &&
                receipt.at("input_sha256") == hashes.at("input") &&
                receipt.at("output_sha256") == row.at("output_sha256") &&
                row.at("output_sha256") == digest(output) &&
                receipt.at("metrics").is_object() && !receipt.at("metrics").empty(),
                "invalid receipt, backend, hashes or metrics");
        require(identity(spec, harness) == hashes, "input or implementation drift");
        row["status"] = "PASS";
    } catch (const std::exception& e) {
        row["reason"] = e.what();
    }
    return row;
}

Json report(const Path& folder, const Path& harness) {
    const auto lock = load(folder / "lock.json");
    auto& protocol = check(lock);
    require(protocol.at("hashes").at("harness") == digest(harness), "harness drift");
    const auto records = load(folder / "samples.json");
    require(records.at("host_sha256") == digest(folder / "host.json"), "host drift");
    require(records.at("lock_sha256") == lock.at("sha256"), "wrong campaign");
    require(load(folder / "seal.json").at("samples_sha256") == fingerprint(records), "sample drift");
    for (const auto& row : records.at("samples")) {
        if (row.at("status") != "PASS") continue;
        auto output = folder / row.at("artifacts").get<std::string>() / "result";
        require(!fs::is_symlink(output) && fs::is_regular_file(output) &&
                row.at("output_sha256") == digest(output), "output drift");
    }
    auto result = summarize(protocol.at("spec"), records.at("samples"));
    result["lock_sha256"] = lock.at("sha256");
    return result;
}

Json run(const Path& path, const Path& folder, const Path& harness, const char* name = nullptr) {
    auto lock = load(path);
    auto& protocol = check(lock);
    auto& spec = protocol.at("spec");
    require(!name || spec.at("case") == name, "wrong case");
    require(identity(spec, harness) == protocol.at("hashes"), "input or implementation drift");
    mkdir_new(folder);
    publish(folder / "lock.json", lock);
    publish(folder / "host.json", host());
    auto host_sha = digest(folder / "host.json");
    auto rows = Json::array();
    std::ostringstream csv;
    csv << "stage,pair,role,status,adapter_ns,verification_ns,artifacts\r\n";
    for (const auto& arm : schedule(spec)) {
        std::ostringstream prefix;
        prefix << std::setfill('0') << std::setw(5) << rows.size() << '-' << arm.name();
        auto dir = folder / prefix.str();
        auto row = sample(protocol, dir, arm, harness);
        publish(dir / "sample.json", row);
        csv << arm.stage << ',' << arm.pair << ',' << arm.role << ',' << row.at("status").get<std::string>();
        for (auto key : {"run", "check"}) {
            csv << ',';
            if (row.contains(key)) csv << row.at(key).at("elapsed_ns");
        }
        csv << ',' << prefix.str() << "\r\n";
        rows.push_back(std::move(row));
    }
    Json records{{"lock_sha256", lock.at("sha256")}, {"host_sha256", host_sha}, {"samples", rows}};
    publish(folder / "samples.json", records);
    publish(folder / "seal.json", {{"samples_sha256", fingerprint(records)}});
    auto result = report(folder, harness);
    publish(folder / "report.json", result);
    write_new(folder / "samples.csv", csv.str());
    return result;
}
} // namespace bench

#ifndef BENCH_TEST
int main(int argc, char** argv) try {
    using namespace bench;
    std::string mode = argc > 1 ? argv[1] : "";
    const char* usage = "paired freeze SPEC LOCK | run LOCK NEW_FOLDER [--case NAME] | report FOLDER";
    if (mode == "--help" || mode == "-h") {
        std::cout << usage << '\n';
        return 0;
    }
#ifdef __linux__
    Path harness = "/proc/self/exe";
#else
    Path harness = fs::canonical(argv[0]);
#endif
    if (mode == "freeze" && argc == 4) {
        std::cout << freeze(load(argv[2]), argv[3], harness) << '\n';
        return 0;
    }
    Json result;
    if (mode == "report" && argc == 3) result = report(argv[2], harness);
    else if (mode == "run" && (argc == 4 || (argc == 6 && std::string(argv[4]) == "--case")))
        result = run(argv[2], fs::absolute(argv[3]), harness, argc == 6 ? argv[5] : nullptr);
    else throw std::invalid_argument(usage);
    std::cout << result.dump(2) << '\n';
    return result.at("status") == "PASS" ? 0 : result.at("status") == "INCONCLUSIVE" ? 2 : 1;
} catch (const std::exception& e) {
    return bench::fail(e);
}
#endif
