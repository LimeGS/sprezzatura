#include "native_routes.hpp"

#include <algorithm>
#include <iostream>

namespace {
using namespace routes;

void inventory(const Json& report) {
    require(report.at("scope") == "route comparison only", "report scope");
    require(report.at("counts") == Json{{"retired", 4}, {"unmapped", 7},
                                        {"alternative", 17}, {"same_path", 32}}, "route counts");
    const auto& rows = report.at("operations");
    std::set<string> checks;
    int starts = 0;
    for (const auto& row : rows) {
        starts += row.at("queue_start").get<bool>();
        checks.insert(row.at("historical_check").get<string>());
    }
    require(rows.size() == 60 && checks.size() == 60, "independent historical checks");
    require(starts == 27, "historical rows with queue starts");
    require(rows.at("wf.scroll_site").at("queue_start") == true &&
            rows.at("wf.scroll_site").at("candidate") == "scroll site", "standalone site publication");
    const auto& verify = rows.at("wf.prepared_verify");
    require(verify.at("queue_start") == false &&
            std::ranges::find(verify.at("continuations"), Json{"prepared build", "verify"}) !=
                verify.at("continuations").end(), "prepared verify continuation");
}

void write(const fs::path& path, const string& data) {
    std::ofstream file(path, std::ios::binary);
    require(bool(file << data), "cannot write " + path.string());
}

void fixtures(const fs::path& root) {
    const auto catalogue = root / "apps/native/catalogue.json";
    const auto checks = root / "records/operation-checks.json";
    const auto history = root / "records/compatibility.csv";
    const auto review = root / "records/native-operations.csv";
    fs::create_directories(catalogue.parent_path());
    fs::create_directories(checks.parent_path());
    write(catalogue, R"({"commands":[{"command":["build"]},{"command":["build","verify"]}],
                         "queue":{"z":{"verify":"build verify"},"a":{"check":"build verify"}}})");
    write(checks, R"({"wf.sheet_atlas_build":"b","wf.sheet_atlas_query":"q",
                      "wf.sheet_atlas_verify":"v","wf.surface_atlas":"s","wf.test":"t"})");
    write(history, "host_path,operation_id\natlas build,wf.sheet_atlas_build\n"
                   "atlas query,wf.sheet_atlas_query\natlas verify,wf.sheet_atlas_verify\n"
                   "surface atlas,wf.surface_atlas\nbuild verify,wf.test\n");
    const string retired = "historical_id,historical_path,native_path_to_review,path_match,review_note\n"
                           "wf.sheet_atlas_build,atlas build,,no,retired\n"
                           "wf.sheet_atlas_query,atlas query,,no,retired\n"
                           "wf.sheet_atlas_verify,atlas verify,,no,retired\n"
                           "wf.surface_atlas,surface atlas,,no,retired\n";
    const string last = "wf.test,build verify,build verify,yes,\"a, \"\"ñ\"\"\r\nb\"";
    write(review, retired + last);
    const auto rows = audit(root).at("operations");
    require(rows.at("wf.surface_atlas").at("candidate").is_null(), "retired candidate");
    const auto& test = rows.at("wf.test");
    require(test.at("review_note") == "a, \"ñ\"\nb", "quoted multiline CSV");
    require(test.at("continuations") == Json::array({{"z", "verify"}, {"a", "check"}}),
            "catalogue continuation order");

    const auto reject = [&](const fs::path& path, const string& from, const string& to, const string& reason) {
        const auto original = read(path);
        auto edited = original;
        edited.replace(edited.find(from), from.size(), to);
        write(path, edited);
        try {
            audit(root);
        } catch (const std::runtime_error& error) {
            require(string(error.what()).starts_with(reason), error.what());
            write(path, original);
            return;
        }
        throw std::runtime_error("expected rejection: " + reason);
    };
    reject(checks, "wf.test", "wf.unknown", "inconsistent historical operation checks");
    reject(catalogue, R"(["build","verify"])", R"(["build"])", "invalid or duplicate command");
    reject(catalogue, R"(["build"])", R"(["atlas","build"])", "retired operation is routable");
    reject(history, "wf.test", "wf.surface_atlas", "duplicate operation");
    reject(review, last, last + "\n" + last, "inconsistent operation");
    reject(review, last, "", "incomplete operation review");
    reject(review, "wf.test,build verify", "wf.test,wrong", "inconsistent operation");
    reject(review, "build verify,yes", "unknown,yes", "inconsistent operation");
    reject(review, "atlas build,,", "atlas build,build,", "retired operation is routable");
    reject(review, "build verify,yes", "build,yes", "incorrect path match");
    reject(review, ",yes,", ",no,", "incorrect path match");
    reject(review, last, "wf.test,build verify,build verify,yes, \t\u00a0", "empty review note");
    reject(review, last, "\"unfinished", "invalid CSV");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        routes::require(argc == 2, "expected temporary directory");
        const routes::fs::path root = argv[1];
        inventory(routes::Json::parse(routes::read(root / "report.json")));
        fixtures(root);
        std::cout << "native inventory: PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
