// Keep the paired benchmark's rational check in process.
#include "exact.hpp"
#include "tile_checks.hpp"

#include <map>

namespace {
using namespace oracle;

Json evaluate(const Json& request) {
    const auto& op = request.at("op");
    if (op == "decode") {
        Problem p;
        p.shape = {1, 1, request.at("size").get<int>()};
        p.anchors = request.at("anchors").get<decltype(p.anchors)>();
        p.initial();
        const auto state = saved(request.at("root").get<std::string>(), request.at("identity"), p,
                                 request.at("iterations"), request.at("budget"));
        return {{"payload", state.payload}, {"field", state.field}};
    }
    if (op == "views") {
        check_views(request.at("values"), request.at("stored"), request.at("observed"), request.at("mask"));
        return nullptr;
    }
    if (op == "seams") {
        check_seams(request.at("report"), number(request.at("worst")), request.at("count"),
                    number(request.at("p95")));
        return nullptr;
    }
    if (op == "tiles") {
        compare_tiles(request.at("before"), request.at("after"));
        return nullptr;
    }
    // Freeze before timing; a comparison must not solve the reference again.
    static thread_local std::map<std::string, Fixture> fixtures;
    const auto name = request.at("name").get<std::string>();
    if (op == "frozen") {
        const auto it = fixtures.insert_or_assign(name, Fixture(name)).first;
        return parse_receipt(it->second.manifest);
    }
    require(op == "compare", "unknown operation");
    const auto& fixture = fixtures.try_emplace(name, name).first->second;
    require(request.at("shape") == Json(fixture.problem.shape), "shape mismatch");
    return fixture.compare(numbers(request.at("field"), fixture.problem.size()), fixture.problem.shape,
                           request.at("units"), request.at("mask"));
}
} // namespace

extern "C" const char* oracle_evaluate(const char* data) {
    static thread_local std::string output;
    try {
        output = evaluate(oracle::parse_receipt(data)).dump();
    } catch (const std::exception& e) {
        output = oracle::Json{{"error", e.what()}}.dump();
    }
    return output.c_str();
}
