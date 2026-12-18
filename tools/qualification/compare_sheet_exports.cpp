#include "sheet_replay.hpp"
#include <iostream>

int main(int argc, char** argv) {
    using namespace replay;
    constexpr auto usage = "compare_sheet_exports --reference PATH [--candidate PATH --reference-sha256 SHA]";
    if (argc == 2 && (string(argv[1]) == "--help" || string(argv[1]) == "-h")) {
        std::cout << usage << '\n';
        return 0;
    }
    std::map<string, string> args;
    for (int i = 1; i + 1 < argc; i += 2) args[argv[i]] = argv[i + 1];
    if (!args.contains("--reference") || args.size() * 2 + 1 != unsigned(argc) ||
        !(argc == 3 || (argc == 7 && args.contains("--candidate") && args.contains("--reference-sha256")))) {
        std::cerr << usage << '\n';
        return 2;
    }
    try {
        const auto& ref = args.at("--reference");
        auto result = argc == 3 ? inspect(ref) : compare(ref, args.at("--candidate"), args.at("--reference-sha256"));
        result["reference_sha256"] = digest(result);
        result["scope"] = "native-sheet-exact-replay";
        result["status"] = argc == 3 ? "NOT_RUN" : "PASS";
        result["physical_review"] = "UNVALIDATED";
        std::cout << result.dump() << '\n';
    } catch (const std::exception& e) {
        std::cout << Json{{"status", "FAIL"}, {"reason", e.what()}}.dump(-1, ' ', false, Json::error_handler_t::replace) << '\n';
        return 1;
    }
}
