#include "direct_slim.hpp"

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include <set>
#include <sstream>

namespace slim {
namespace {
string output(const char* command) {
    auto* pipe = popen(command, "r");
    require(pipe, "cannot start command");
    string text;
    char line[512];
    while (std::fgets(line, sizeof(line), pipe)) text += line;
    const bool ok = !std::ferror(pipe);
    require(pclose(pipe) == 0 && ok, string("command failed: ") + command);
    return text;
}

string revision() {
    require(output("git status --porcelain").empty(), "use a clean checkout");
    auto head = output("git rev-parse HEAD");
    require(head.size() == 41 && head.back() == '\n', "missing candidate revision");
    head.pop_back();
    return head;
}

Json sources() {
    const Json pins{
        {"slim_cuda.cu", "5049cd17b41c22314fe96cffd3604ba06e7696ff73ae5e2a047a7c59b9ecdd86"},
        {"reduce.cu", "1143e72ec1e22bb08f4b69d8e2ea6981928177ec3ed44eabe88f2b02acb1b484"}};
    for (const auto& [name, sha] : pins.items()) pinned(fs::path("engine/backends/cuda/slim")/name, sha);
    return pins;
}

struct Plugin {
    fs::path path;
    string sha;
    void* handle = nullptr;
    Solve fn = nullptr;

    void verify() const {
        require(path.is_absolute() && !fs::is_symlink(path) && fs::is_regular_file(path),
                "expected absolute path to trusted regular library");
        pinned(path, sha);
    }
    void load() {
        verify();
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(dlerror());
        auto symbol = dlsym(handle, "wf_slim_solve_v1");
        Dl_info info{};
        require(symbol && dladdr(symbol, &info) && fs::equivalent(path, info.dli_fname),
                "missing direct SLIM entry point in pinned plugin");
        fn = reinterpret_cast<Solve>(symbol);
    }
    ~Plugin() { if (handle) dlclose(handle); }
};

Json run(int argc, char** argv) {
    require(argc >= 2, "usage: slim-check profile|direct|planar|crop [options]");
    const string mode = argv[1];
    const bool profile = mode == "profile", crop = mode == "crop";
    require(profile || crop || mode == "direct" || mode == "planar", "unknown SLIM check");
    std::set<string> allowed{"--candidate", "--candidate-sha256"};
    if (profile) allowed.insert({"--baseline", "--baseline-sha256"});
    if (profile || crop) allowed.insert({"--seed", "--seed-sha256"});
    if (crop) allowed.insert({"--case", "--reference", "--reference-sha256", "--atol-um", "--preflight"});
    std::map<string, string> args;
    for (int i = 2; i < argc; ++i) {
        string key = argv[i];
        require(allowed.erase(key), "invalid or repeated option " + key);
        if (key == "--preflight") args[key] = "yes";
        else {
            require(++i < argc && *argv[i], "missing argument for " + key);
            args[key] = argv[i];
        }
    }
    const bool preflight = args.contains("--preflight");
    for (string key : {"--candidate", "--baseline", "--seed"})
        require(args.contains(key) == args.contains(key+"-sha256"), "missing path or digest: " + key);
    require(args.contains("--candidate") != preflight, "supply the candidate and digest only for hardware checks");
    if (crop) require(args.contains("--case") && args.contains("--reference") &&
                      args.contains("--reference-sha256") && args.contains("--seed") &&
                      args.contains("--atol-um"), "missing frozen crop inputs");
    require(!std::getenv("WINDING_SLIM_BACKEND"), "unset WINDING_SLIM_BACKEND before verification");
    const auto head = revision();
    const auto pins = sources();
    Plugin candidate{args["--candidate"], args["--candidate-sha256"]};
    Plugin baseline{args["--baseline"], args["--baseline-sha256"]};
    Json plugins;
    if (!preflight) {
        candidate.verify();
        if (!baseline.path.empty()) {
            require(candidate.sha != baseline.sha, "identical builds cannot establish an improvement");
            baseline.verify();
        }
        candidate.load();
        plugins["candidate"] = candidate.sha;
        if (!baseline.path.empty()) {
            baseline.load();
            plugins["baseline"] = baseline.sha;
        }
    }
    Json report;
    if (crop || mode == "planar") {
        report = replay(args, candidate.fn);
    } else {
        report["scope"] = profile ? "direct SLIM ABI, warm library, FP64" :
                                    "direct SLIM ABI, dense oracle and repeatability";
        std::istringstream hardware(output("nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader"));
        for (string line; std::getline(hardware, line);) report["gpu_inventory"].push_back(line);
        require(!report["gpu_inventory"].empty(), "missing GPU inventory");
        const auto* visible = std::getenv("CUDA_VISIBLE_DEVICES");
        report["visible_devices"] = visible ? Json(visible) : Json{};
        auto cases = fixtures();
        if (args.contains("--seed")) {
            auto mesh = seed_mesh(pinned(args.at("--seed"), args.at("--seed-sha256")));
            translate(mesh.seed);
            cases.push_back(std::move(mesh));
        }
        report["seed_sha256"] = args.contains("--seed") ? Json(args.at("--seed-sha256")) : Json{};
        for (const auto& mesh : cases)
            report["cases"].push_back(profile ? measure(mesh, candidate.fn, baseline.fn) :
                                               direct(mesh, candidate.fn));
        report["status"] = "PASS";
    }
    if (candidate.fn) candidate.verify();
    if (baseline.fn) baseline.verify();
    require(sources() == pins && revision() == head, "candidate changed during comparison");
    report["candidate"] = head;
    report["candidate_files_sha256"] = pins;
    report["plugin_sha256"] = plugins;
    return report;
}
} // namespace
} // namespace slim

int main(int argc, char** argv) try {
    auto report = slim::run(argc, argv);
    std::cout << report.dump() << '\n';
    return report.at("status") == "FAIL" || !std::cout;
} catch (const std::exception& e) {
    std::cout << slim::Json{{"status", "FAIL"}, {"reason", e.what()}}.dump() << '\n';
    return 1;
}
