#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/mesh.hpp"
#include "wf/uvw_query.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
namespace fs = std::filesystem;

void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected coordinate query result");
}
template<class F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("accepted invalid UVW query");
}

void near(const Json& result, Vec expected) {
    check(result.array().size() == 3);
    for (unsigned i = 0; i < 3; ++i)
        check(std::abs(result.array()[i].number() - expected[i]) < 1e-7);
}

struct Case {
    Path dir;
    Json::List run(std::string name, std::string points, bool inverse = false,
                   std::string extra = "") const {
        auto cfg = dir / "config.json", out = dir / name;
        std::ofstream(cfg) << R"({"field":"field.npy","reference":{"mesh":"sheet.obj","w":3},
            "grid":{"origin_xyz":[10,0,0],"spacing_xyz":[2,1,1]},"band":[1,5],"direction":")"
            << (inverse ? "xyz_to_uvw" : "uvw_to_xyz") << R"(","points":)" << points << extra << "}";
        auto summary = parse_json(query_uvw(cfg, out));
        auto report = read_json(out / "QUERIES.json");
        check(summary.dump() == report.at("summary").dump());
        check(summary.at("total").size_value() == report.at("queries").array().size());
        return report.at("queries").array();
    }
};

void plane(const Path& dir) {
    Case c{dir};
    Array field{{7,7,7}, {}};
    for (unsigned i = 0; i < 343; ++i) field.data.push_back(i / 49);
    save_array(dir / "field.npy", field);
    Mesh mesh{{{12,1,3.1},{20,1,3.1},{20,5,3.1},{12,5,3.1}},
              {{0,1,2},{2,3,0}}, {{0,0},{4,0},{4,4},{0,4}}};
    write_obj(dir / "sheet.obj", mesh);
    auto forward = c.run("forward", "[[3,1,4],[2,2,2],[2,2,0],[7,1,3],[0,4,3]]");
    check(forward[0].at("face").integer() == 0);
    near(forward[0].at("coordinates"), {18,2,4});
    near(forward[0].at("barycentric"), {.25,.5,.25});
    check(forward[1].at("face").integer() == 0);
    near(forward[1].at("coordinates"), {16,3,2});
    check(forward[2].at("cause").str() == "invalid_target");
    check(forward[3].at("cause").str() == "reference_domain");
    check(forward[3].at("face").is_null() && forward[3].at("coordinates").is_null());
    near(forward[4].at("coordinates"), {12,5,3});
    auto back = c.run("inverse", "[[18,2,4],[16,3,2],[0,0,0],[12,5,3],[16,3,6]]", true);
    near(back[0].at("coordinates"), {3,1,4});
    near(back[0].at("barycentric"), {.25,.5,.25});
    near(back[1].at("coordinates"), {2,2,2});
    check(back[2].at("cause").str() == "invalid_field");
    near(back[3].at("coordinates"), {0,4,3});
    check(back[4].at("cause").str() == "invalid_target");

    reject([&]{ c.run("forward", "[[3,1,4]]"); });
    reject([&]{ c.run("bad", "[[1,2]]"); });
    reject([&]{ c.run("bad", "[]"); });
    reject([&]{ c.run("bad", "[[1,2,3]]", false, R"(,"unknown":1)"); });
    reject([&]{ c.run("bad", "[[1,2,3]]", false, R"(,"mask":{"path":"field.npy","sha256":"stale"})"); });
    check(!fs::exists(dir / "bad"));
    save_array(dir / "mask.npy", Array{{7,7,7}, std::vector<double>(343, 0)});
    auto masked = c.run("masked", "[[16,3,2]]", true, R"(,"mask":"mask.npy")");
    check(masked[0].at("cause").str() == "invalid_field");

    // Two different UV islands occupy the same physical triangle.
    mesh.vertices.insert(mesh.vertices.end(), {{12,1,3.1},{20,1,3.1},{20,5,3.1}});
    mesh.uv.insert(mesh.uv.end(), {{10,10},{14,10},{14,14}});
    mesh.faces.push_back({4,5,6});
    fs::remove(dir / "sheet.obj");
    write_obj(dir / "sheet.obj", mesh);
    auto a = c.run("duplicate", "[[3,1,4]]");
    auto b = c.run("branch", "[[18,2,4]]", true);
    for (const auto& rows : {a,b}) {
        check(rows[0].at("cause").str() == "reference_ambiguous");
        check(rows[0].at("barycentric").is_null());
    }
}

void curved(const Path& dir) {
    fs::create_directory(dir);
    Array field{{7,7,7}, {}};
    // For W = X*Z, X^2-Z^2 stays constant along the gradient trajectory.
    for (unsigned i = 0; i < 343; ++i) field.data.push_back((i % 7) * (i / 49));
    save_array(dir / "field.npy", field);
    Mesh mesh{{{2.8,2,3},{3.2,2,3},{3,5,3}}, {{0,1,2}}, {{0,0},{2,0},{1,3}}};
    write_obj(dir / "sheet.obj", mesh);
    auto run = [&](std::string direction, std::string points) {
        auto cfg = dir / "config.json", out = dir / direction;
        std::ofstream(cfg) << R"({"field":"field.npy","reference":{"mesh":"sheet.obj","w":9},
            "grid":{"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]},"direction":")"
            << direction << R"(","points":)" << points << "}";
        check(parse_json(query_uvw(cfg, out)).at("valid").integer() == 1);
        return read_json(out / "QUERIES.json").at("queries").array()[0].at("coordinates");
    };
    near(run("uvw_to_xyz", "[[1.25,1,9.61]]"), {3.1244903863012192,3,3.075701574289798});
    near(run("xyz_to_uvw", "[[3.1244903863012192,3,3.075701574289798]]"), {1.25,1,9.61});
}
} // namespace

int main() {
    char temp[] = "/tmp/wf-query-XXXXXX";
    if (!::mkdtemp(temp)) return 2;
    try { plane(temp); curved(Path(temp) / "curved"); }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        std::filesystem::remove_all(temp);
        return 1;
    }
    std::filesystem::remove_all(temp);
}
