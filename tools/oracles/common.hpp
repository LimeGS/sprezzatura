#pragma once

#include <filesystem>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace oracle {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Args = std::vector<std::string>;
using Values = std::vector<double>;
constexpr double rtol = 1e-12;

void require(bool ok, const std::string& reason);
std::string read(const fs::path& path);
void write(const fs::path& path, const std::string& data);
std::string sha(const std::string& data);
double number(const Json& value);
Values numbers(const Json& values, size_t count);
double l2(const Values& values);
void check_convergence(const Json& report, const Values& residual, double scale);
void check_publication(const fs::path& dir, const std::string& digest);
Json parse_receipt(const std::string& data);
void check_solver(const Json& report, const std::string& method, const std::string& identity,
                  int nodes, size_t rows);

struct Workspace {
    fs::path root;
    Workspace();
    Workspace(const Workspace&) = delete;
    ~Workspace();
    Json invoke(Args args) const;
};

struct Checkpoint {
    std::string payload;
    Values field, residual, direction;
};
Checkpoint decode(const fs::path& root, const std::string& header, size_t count);
Checkpoint generation(const fs::path& root, const std::string& prefix, size_t count,
                      const Json& report, int budget, int minimum = 0);
} // namespace oracle
