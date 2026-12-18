#include "specs.hpp"

#include <algorithm>
#include <iostream>

namespace specs {
using std::string;

int run(int argc, char** argv) {
    string op;
    const Paths operations = {"check", "lint", "contracts", "compare", "trace", "pins", "freeze", "selftest"};
    const Paths options = {"--base", "--evidence", "--source-sha256", "--specification-sha256",
                           "--baseline-sha256", "--environment"};
    std::map<string, string> args;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            std::cout << "From the repository root: specs check|lint|contracts|pins|freeze|selftest\n"
                         "  specs compare --base FULL_COMMIT_ID\n"
                         "  specs trace [--evidence INDEX --environment NAME --source-sha256 SHA "
                         "--specification-sha256 SHA --baseline-sha256 SHA]\n";
            return 0;
        }
        if (op.empty() && operations.contains(arg)) {
            op = arg;
            continue;
        }
        const auto eq = arg.find('=');
        const auto key = arg.substr(0, eq);
        require(options.contains(key) && !args.contains(key), "unknown or repeated argument " + key);
        require(eq != string::npos || (i + 1 < argc && !string(argv[i + 1]).starts_with("--")),
                "missing value for " + key);
        args[key] = eq == string::npos ? argv[++i] : arg.substr(eq + 1);
        require(!args[key].empty(), "empty " + key);
    }
    require(!op.empty(), "missing operation (see --help)");
    require((op == "compare") == args.contains("--base"),
            "compare requires --base, other operations do not accept it");
    if (args.size() > args.count("--base"))
        require(op == "trace" && args.size() == 5, "trace needs evidence and all four independent pins");
    if (op == "selftest") {
        selftest();
        return 0;
    }
    const auto matrix = collect(op == "freeze");
    if (op == "check" || op == "lint")
        for (const auto& warning : matrix.warnings) std::cerr << "warning: " << warning << '\n';
    if (op == "freeze") {
        std::cout << matrix.lock().dump(2) << '\n';
        return 0;
    }
    if (op != "contracts" && op != "lint") {
        require(matrix.paths.contains(baseline), "stage the baseline");
        matrix.compare(decode(regular(".", baseline)));
    }
    if (op == "compare") matrix.compare(previous_lock(args.at("--base")), true);
    if (op == "trace" || op == "pins") {
        auto current = pins(matrix);
        if (op == "pins") {
            nlohmann::ordered_json result;
            for (auto key : {"source_sha256", "specification_sha256", "baseline_sha256"})
                result[key] = current.at(key);
            std::cout << result.dump(2) << '\n';
            return 0;
        }
        Json states = Json::object();
        if (args.contains("--evidence")) {
            fs::path index;
            for (const auto& part : fs::path(args.at("--evidence")))
                if (part != "." && !part.empty()) index /= part;
            const auto directory = index.parent_path();
            Json expected = Json::object();
            for (auto [key, val] : args) {
                if (key == "--evidence") continue;
                string field = key.substr(2);
                std::ranges::replace(field, '-', '_');
                expected[field] = val;
            }
            const auto raw = regular(directory, index.filename().string(), true);
            states = evidence(raw, directory, matrix, current, expected);
            current["environment"] = expected.at("environment");
            current["evidence_index"] = index.generic_string();
        }
        auto report = matrix.trace(states);
        report.update(current);
        std::cout << report.dump(2) << '\n';
    } else {
        std::cout << op << ": " << matrix.documents.size() << " documents, " << matrix.contracts.size()
                  << " contracts, " << matrix.requirements.size() << " requirements, "
                  << matrix.warnings.size() << " advisory findings\n";
    }
    return 0;
}
} // namespace specs

int main(int argc, char** argv) {
    try {
        std::cout.exceptions(std::ios::badbit | std::ios::failbit);
        const auto status = specs::run(argc, argv);
        std::cout.flush();
        return status;
    } catch (const std::exception& e) {
        std::cerr << "specs: " << e.what() << '\n';
        return 1;
    }
}
