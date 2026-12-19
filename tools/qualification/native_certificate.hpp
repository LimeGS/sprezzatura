#pragma once

#include <array>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace certificate {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using std::string;
using std::vector;
using Field = vector<double>;
using Shape = std::array<size_t, 3>;

void require(bool condition, const string& message);
string digest(const string& data);
string read(const fs::path& path);
void write(const fs::path& path, const string& data);
Json load(const string& data);

struct Workspace {
    fs::path root;
    Workspace();
    ~Workspace();
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
};

struct Row {
    int weight;
    double target;
    vector<std::pair<size_t, double>> terms;
};

struct Model {
    Shape shape;
    std::map<size_t, int> anchors;
    vector<Row> rows;
    size_t count() const { return shape[0] * shape[1] * shape[2]; }
};

struct Solver {
    string tag;
    vector<string> args;
};

struct Fixture {
    string name;
    Model model;
    string rows;
    size_t block;
    vector<Solver> solvers;
    vector<Field> fields;
    std::array<size_t, 2> failed_owner;
    bool seeded = false;
};

struct State {
    string payload;
    Json report;
    string generation() const { return digest(payload); }
    Json event() const;
};

struct Result {
    int status;
    string out, err;
};

using States = vector<State>;
using References = vector<std::pair<string, States>>;
vector<Fixture> fixtures();
void check_input_rows(const Model& model, const string& rows);
std::pair<double, double> metrics(const Model& model, const Field& field);
States expected_states(const Fixture& test, const string& tag);
Json proof_sources(const string& rows, const References& references);
void check_sources(const fs::path& root, const Json& objective);
void check_journal(const fs::path& folder, std::span<const State> states);
void check_result(const Result& result, const Json& report, const Json& events, int status = 0);
std::pair<string, Field> decode(const fs::path& folder, const string& tag, const Fixture& test);
string model_source(const Model& model, const Field& field);
void check_model(const string& raw, const Model& model, const Field& field);
Result lean_certificate(const Model& model, size_t block, const Field& field);
void check_bundle(const fs::path& path, const Json& receipt, size_t count, size_t block,
                  const Model* model = nullptr, const Field& field = {});
Json prepare_witness(const fs::path& binary, const fs::path& root, const Fixture& test);
} // namespace certificate
