#pragma once

#include <filesystem>
#include <iosfwd>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace specs {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Paths = std::set<std::string>;
using Strings = std::vector<std::string>;

inline constexpr auto baseline = "docs/specification.lock.json";
inline constexpr auto declaration =
    "The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be interpreted "
    "as described in BCP 14, RFC 2119 and RFC 8174, when they appear in uppercase.";

void require(bool ok, const std::string& message);
std::string digest(const std::string& data);
Json decode(const std::string& raw);
std::string grammar(const std::string& statement);

struct Matrix {
    explicit Matrix(Paths tracked) : paths(std::move(tracked)) {}
    Paths paths, documents;
    Json requirements = Json::object(), contracts = Json::object();
    Strings warnings;
    void parse(const std::string& path, const std::string& text);
    Json lock() const;
    void compare(const Json& previous, bool allow_additions = false) const;
    Json trace(const Json& states = Json::object()) const;

  private:
    std::map<Strings, std::pair<std::string, std::string>> actions;
    void row(const std::string& cid, const Strings& cells);
    std::string reference(const std::string& cell) const;
};

std::string regular(const fs::path& root, const std::string& name, bool attachment = false);
std::map<std::string, Paths> links(const fs::path& root, const Paths& paths);
std::string snapshot(const fs::path& root, const Paths& paths);
Matrix collect(bool creating_lock);
Json previous_lock(const std::string& base);
Json pins(const Matrix& matrix);
Json evidence(const std::string& raw, const fs::path& directory, const Matrix& matrix,
              const Json& current, const Json& expected);
int run(const Strings& argv, std::ostream& errors);
void selftest();
} // namespace specs
