#include "qualification.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>

using namespace qualification;

int usage(int code) {
    auto& stream = code ? std::cerr : std::cout;
    stream << "Usage: bash tools/qualification/qualification.sh ACTION [--plan] [--output PATH]\n"
              "Actions:";
    for (const auto& action : actions) stream << " " << action;
    stream << "\n       field-sdk | installed-proof KIND DIST BINARY | compare-gpus | check-matrix [DIR]\n";
    return code;
}

int main(int argc, char** argv) try {
    if (argc < 3) return usage(2);
    const auto py = interpreter("PYTHON", "python3");
    if (string(argv[2]) == "compare-gpus" && argc == 4) {
        const auto work = fs::canonical(argv[3]);
        fs::current_path(argv[1]);
        std::cout << compare_gpus(py, work) << '\n';
        return 0;
    }
    string action;
    fs::path out;
    bool dry = false;
    for (int i = 2; i < argc; ++i) {
        const string arg = argv[i];
        if (arg == "--help" || arg == "-h") return usage(0);
        if (arg == "--plan") dry = true;
        else if (arg == "--output" || arg.starts_with("--output=")) {
            if (arg == "--output" && (i + 1 >= argc || argv[i + 1][0] == '-')) return usage(2);
            out = arg == "--output" ? string(argv[++i]) : arg.substr(9);
            if (out.empty()) out = ".";
        }
        else if (action.empty()) action = arg;
        else return usage(2);
    }
    if (action == "field-sdk" && argc == 3) {
        fs::current_path(argv[1]);
        return field_sdk(py);
    }
    if (std::ranges::find(actions, action) == actions.end()) return usage(2);
    if (out.empty()) {
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        out = fs::temp_directory_path() / ("sprezzatura-" + std::to_string(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now).count()));
    }
    out = fs::weakly_canonical(fs::absolute(out));
    if (out != out.root_path() && !out.has_filename()) out = out.parent_path();
    const auto verifier = fs::canonical(argv[0]);
    const auto core = interpreter("CORE_PYTHON", py);
    const auto science = interpreter("SCIENCE_PYTHON", py);
    const char* directory = std::getenv("QUALIFICATION_EVIDENCE");
    const auto evidence = fs::weakly_canonical(directory && *directory ? fs::absolute(directory)
                                                                     : fs::path(argv[1]) / "records");
    fs::current_path(argv[1]);
    const auto head = git_head();
    const auto jobs = plan(action, out, head, py, core, science, evidence);
    const auto result = campaign(action, jobs, out, head, verifier, dry);
    std::cout << result << '\n';
    return !dry && result.at("status") != "PASS";
} catch (const std::exception& error) {
    std::cout << Json{{"status", "FAIL"}, {"reason", error.what()}} << '\n';
    return 1;
}
