#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace qualification {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using std::string;
using Args = std::vector<string>;

inline const Args actions{"test-cpu", "test-ct", "test-cuda", "test-multigpu", "test-resume", "verify-lean",
                          "runtime-check", "contract-check", "test-studio", "e2e", "verify", "qualify"};

struct Check {
    string name;
    Args argv;
    string cwd = ".";
    Args dependencies = {};
    string backend = "cpu";
    Args missing = {};
};
using Plan = std::vector<Check>;

string interpreter(const char* variable, const string& fallback);
int field_sdk(const string& python);
Plan plan(const string& action, const fs::path& out, const string& head, const string& python,
          const string& core, const string& science, const fs::path& evidence);
string git_head();
Json compare_gpus(const string& python, const fs::path& work);
Json execute(const Check& job, const fs::path& out, const Json& prior, const string& head);
Json campaign(const string& action, const Plan& jobs, const fs::path& out, const string& head,
              const fs::path& verifier, bool dry);
}  // namespace qualification
