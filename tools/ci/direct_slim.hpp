#pragma once

#include "../../engine/backends/cuda/slim/slim.h"
#include "../oracles/common.hpp"

#include <array>
#include <map>
#include <span>

namespace slim {
using oracle::Json;
using oracle::Values;
using oracle::require;
using std::string;
namespace fs = std::filesystem;
using Solve = decltype(&wf_slim_solve_v1);

struct Case {
    string name;
    Values xyz;
    std::vector<int32_t> faces;
    Values seed;
    int limit = 200;
    double tolerance = 1e-6;
    size_t n() const { return xyz.size() / 3; }
    size_t nf() const { return faces.size() / 3; }
    Json hashes() const;
};

struct Result {
    Values uv, history, trace;
    wf_slim_output_v1 report{};
};

string pinned(const fs::path& path, const string& sha);
string digest(const Values& data);
Case seed_mesh(const string& raw);
std::array<double, 2> translate(Values& uv);
std::vector<Case> fixtures();
Result solve(Solve fn, const Case& mesh, int trace_nnz = 0);
void same_result(const Result& first, const Result& repeat);
void check_trials(const wf_slim_output_v1& report);
void check_timing(const Json& row);
void counters(const Case& mesh, const Result& result);
Json timings(const wf_slim_output_v1& out);
Json quality(const Case& mesh, const Result& result);
Json bounds(const std::vector<Json>& samples);
Json measure(const Case& mesh, Solve candidate, Solve baseline);
Json dense_check(const Case& mesh, const Result& result);
Json direct(const Case& mesh, Solve candidate);

bool close(double a, double b, double rtol);
double energy(const Case& mesh, const Values& uv, std::span<const double> face_terms = {});
Values reference_uv(const string& raw, size_t n);
Json planar(const Case& mesh, const Values& uv, const Json& receipt);
Json compare_mesh(const Case& mesh, const Values& uv, const Values& expected, double atol,
                  const Json& receipt, const Json& recorded);
Json observations(const string& name);
Json replay(const std::map<string, string>& args, Solve candidate);
} // namespace slim
