#include "wf/afv.hpp"

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <stdexcept>

struct sqlite3;
namespace {
using namespace wf::flow;
using Index = std::size_t;
constexpr Shape shape{8,8,24};
constexpr Geometry grid{{100,200,300},{9,9,9}};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F> void reject(F run) {
    try { run(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid AFV accepted");
}

struct Fixture {
    Path folder = std::filesystem::temp_directory_path() /
        ("wf-afv-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Path path = folder / "sample ?#%23.afv", frame = folder / "geometry.json";
#ifdef __APPLE__
    void* lib = dlopen("/usr/lib/libsqlite3.dylib", RTLD_NOW | RTLD_LOCAL);
#else
    void* lib = dlopen("libsqlite3.so.0", RTLD_NOW | RTLD_LOCAL);
#endif
    Fixture() {
        check(lib && std::filesystem::create_directory(folder), "cannot create AFV test fixture");
    }
    ~Fixture() {
        dlclose(lib);
        std::error_code ec;
        std::filesystem::remove_all(folder, ec);
    }
    void exec(const std::string& sql) const {
        using Callback = int(*)(void*,int,char**,char**);
        auto open = reinterpret_cast<int(*)(const char*,sqlite3**)>(dlsym(lib, "sqlite3_open"));
        auto run = reinterpret_cast<int(*)(sqlite3*,const char*,Callback,void*,char**)>(
            dlsym(lib, "sqlite3_exec"));
        auto close = reinterpret_cast<int(*)(sqlite3*)>(dlsym(lib, "sqlite3_close"));
        check(open && close && run, "cannot load SQLite test helpers");
        sqlite3* db = nullptr;
        int result = open(path.c_str(), &db);
        if (!result) result = run(db, sql.c_str(), nullptr, nullptr, nullptr);
        check(!close(db) && !result, "cannot write AFV test fixture");
    }
    static std::string blob(std::initializer_list<Vec> points) {
        std::string bytes = "X'";
        constexpr char hex[] = "0123456789ABCDEF";
        for (auto p : points) for (double value : p) {
            auto word = std::bit_cast<std::uint64_t>(value);
            for (int j = 0; j < 8; ++j) {
                bytes += hex[(word >> 4) & 15];
                bytes += hex[word & 15];
                word >>= 8;
            }
        }
        return bytes + "'";
    }
    void make(bool embedded = false) const {
        std::filesystem::remove(path);
        exec(R"(
            PRAGMA application_id=1447249475;
            PRAGMA user_version=1;
            CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE fibers(id INTEGER PRIMARY KEY,point_count INTEGER,annotation TEXT);
            CREATE TABLE blocks(id INTEGER PRIMARY KEY,fiber_id INTEGER,first_segment INTEGER,
                                points BLOB,UNIQUE(fiber_id,first_segment));
            INSERT INTO metadata VALUES
              ('root','{"coordinate_order":"XYZ","coordinate_units":"voxel","coordinate_base_shape_zyx":[8,8,24],"vc_open_data_source_coordinate_level":0,"source":"s3://scan/data set"}'),
              ('complete','true'),('fiber_count','1'),('block_count','2'),('point_count','3');
            INSERT INTO fibers VALUES (7,3,'{}');
            INSERT INTO blocks VALUES (1,7,0,)" + blob({{1,2,3},{3,2,3}}) +
            "),(2,7,1," + blob({{3,2,3},{5,2,3}}) + ");");
        if (embedded) exec(R"(INSERT INTO metadata VALUES ('frame',
            '{"coordinate_order":"XYZ","units":"selected-source voxels","level":0,
              "origin_xyz_um":[100,200,300],"spacing_xyz_um":[9,9,9],
              "source":{"source":"s3://scan/data set","level":0,"shape":[8,8,24],
              "origin_xyz":[100,200,300],"spacing_xyz":[9,9,9]}}');)");
        std::ofstream(frame) <<
            R"({"source":"s3://scan/data set","origin_xyz_um":[100,200,300],"spacing_xyz_um":[9,9,9]})";
    }
    void single_edge(Vec a, Vec b) const {
        exec("DELETE FROM blocks; UPDATE fibers SET point_count=2;"
             "UPDATE metadata SET value='1' WHERE key='block_count';"
             "UPDATE metadata SET value='2' WHERE key='point_count';"
             "INSERT INTO blocks VALUES(1,7,0," + blob({a,b}) + ");");
    }
};

void expect_row(const Constraints& c, Index row, Index start) {
    for (Index k = 0; k < 16; ++k) {
        auto i = row * 16 + k;
        auto expected = k == 0 ? 1 : k == 8 ? -1 : 0;
        check(c.coefficients.data.at(i) == expected, "wrong integral constraint");
        if (expected) check(c.nodes.data.at(i) == start + k/8, "wrong endpoint node");
    }
}

void chain_selection(const Fixture& f) {
    f.make(true);
    auto read = [&](const std::string& family, Index limit=1) {
        return read_fibre_chains(f.path,{},family,limit,42);
    };
    auto chains=read("H");
    check(chains.size()==1 && chains.front().id==7 && chains.front().family.empty() &&
          chains.front().points==std::vector<Vec>{{109,218,327},{127,218,327},{145,218,327}},
          "wrong AFV physical coordinates or duplicate block endpoint");
    check(read("HV").empty(), "unclassified chain in HV sample");
    f.exec(R"(UPDATE fibers SET annotation='{"hv_classification":{"manual_tag":"V"}}')");
    check(read("H").empty() && read("HV").at(0).family=="V", "manual family lost");
    f.exec("ALTER TABLE fibers ADD COLUMN family TEXT; UPDATE fibers SET family='H'");
    check(read("V").empty() && read("H").at(0).family=="H", "column precedence");
    f.exec("UPDATE fibers SET family=''");
    check(read("H").empty() && read("V").empty() && read("all").size()==1, "empty family");
    f.exec("UPDATE blocks SET first_segment=4 WHERE id=2");
    reject([&] { read("V"); });
    reject([&] { read("invalid"); });
    reject([&] { read("all",0); });

    // Golden sorted ranks from default_rng(42).choice(..., replace=False).
    for (Index n : {11,10001}) {
        f.make(true);
        f.exec("DELETE FROM fibers; DELETE FROM blocks; WITH RECURSIVE seq(i) AS "
               "(SELECT 0 UNION ALL SELECT i+1 FROM seq WHERE i+1<"+std::to_string(n)+") "
               "INSERT INTO fibers SELECT i+10,2,'{}' FROM seq;"
               "INSERT INTO blocks SELECT id,id,0,"+Fixture::blob({{1,2,3},{3,2,3}})+" FROM fibers;"
               "UPDATE metadata SET value='"+std::to_string(n)+"' WHERE key IN ('fiber_count','block_count');"
               "UPDATE metadata SET value='"+std::to_string(n*2)+"' WHERE key='point_count';");
        auto sample=read("all",n==11?4:800);
        std::vector<Index> ranks;
        Index sum=0;
        for (const auto& c:sample) { ranks.push_back(c.id-10); sum+=ranks.back(); }
        if (n==11) check(ranks==std::vector<Index>{0,4,6,9}, "sparse chain sample");
        else check(ranks.size()==800 && sum==4035083 && ranks.front()==45 && ranks.back()==9994,
                   "dense chain sample");
    }
}

void basic(const Fixture& f) {
    f.make();
    AfvOptions options{f.frame, "https://scan.s3.amazonaws.com/data%20set/"};
    auto explicit_frame = afv_constraints(f.path, shape, grid, 3, options);
    f.make(true);
    auto c = afv_constraints(f.path, shape, grid, 3);
    check(c.nodes.data == explicit_frame.nodes.data &&
          c.coefficients.data == explicit_frame.coefficients.data, "calibration mismatch");
    check(c.nodes.shape == std::vector<Index>{4,16} &&
          c.nodes.shape == c.coefficients.shape && c.nodes.data.size() == 64, "bad row shape");
    check(c.weights.data == std::vector<double>(4, 3) && c.targets.data == std::vector<double>(4) &&
          c.groups.data == std::vector<double>(4, -1), "bad row settings");
    for (Index i = 0; i < 4; ++i) expect_row(c, i, (3*8+2)*24+1+i);
    options.max_pairs = 4;
    check(afv_constraints(f.path, shape, grid, 3, options).nodes.data == c.nodes.data,
          "compatible duplicate descriptor failed");
    options.max_pairs = 3;
    reject([&]{ afv_constraints(f.path, shape, grid, 3, options); });
    check(!std::filesystem::exists(f.path.string() + "-journal"), "AFV import wrote a journal");
}

void fractional(const Fixture& f) {
    f.make();
    f.single_edge({0.5,2.25,3.5},{2.5,2.25,3.5});
    std::ofstream(f.frame) <<
        R"({"source":"scan","origin_xyz_um":[100,200,300],"spacing_xyz_um":[2,3,1]})";
    auto c = afv_constraints(f.path, shape, {grid.origin,{2,3,1}}, 1.5, {f.frame});
    check(c.nodes.shape == std::vector<Index>{4,16}, "anisotropic sampling changed");
    for (Index r = 0; r < 4; ++r) {
        for (Index end = 0; end < 2; ++end) {
            Vec moment{};
            double mass = 0;
            for (Index k = 0; k < 8; ++k) {
                Index i = r*16 + end*8 + k, id = Index(c.nodes.data.at(i));
                auto weight = (end ? -1 : 1)*c.coefficients.data.at(i);
                check(weight >= 0, "wrong stencil orientation");
                mass += weight;
                moment[0] += (id % 24) * weight;
                moment[1] += (id / 24 % 8) * weight;
                moment[2] += (id / 192) * weight;
            }
            check(mass == 1 && moment == Vec{0.5*(1+r+end),2.25,3.5},
                  "trilinear physical interpolation changed");
        }
    }
}

void clipping(const Fixture& f) {
    f.make();
    f.single_edge({0,2,3},{50,2,3});
    std::ofstream(f.frame) <<
        R"({"source":"scan","origin_xyz_um":[10,200,300],"spacing_xyz_um":[9,9,9]})";
    Array support{{8,8,24}, std::vector<double>(8*8*24,1)};
    auto base = (3*8+2)*24;
    support.data[base + 12] = 0;
    AfvOptions options{f.frame,"scan",&support};
    auto c = afv_constraints(f.path, shape, grid, 2, options);
    check(c.nodes.shape == std::vector<Index>{21,16}, "gap bridged or clipped incorrectly");
    for (Index r = 0; r < 21; ++r) {
        double x = 0;
        for (Index k = 0; k < 16; ++k) {
            auto i = r*16+k, id = Index(c.nodes.data.at(i));
            if (!c.coefficients.data.at(i)) continue;
            check(id == base + r + (r >= 11 ? 2 : 0) + k/8, "pair crosses support hole");
            x += c.coefficients.data[i]*(id%24);
        }
        check(x == -1, "incorrect clipped orientation");
    }
    f.single_edge({50,2.25,3},{0,2.25,3});
    auto reverse = afv_constraints(f.path, shape, grid, 2, options);
    check(reverse.nodes.shape == c.nodes.shape, "fractional or reverse clipping changed");
    support.data[base+12] = 1;
    support.data[base+24+12] = 0;
    check(afv_constraints(f.path, shape, grid, 2, options).nodes.shape == c.nodes.shape,
          "nonzero trilinear corner ignored");
    support.data.assign(support.data.size(), 0);
    check(afv_constraints(f.path, shape, grid, 2, options).nodes.data.empty(), "empty mask ignored");
    support.data[0] = 0.1;
    reject([&]{ afv_constraints(f.path, shape, grid, 2, options); });
    f.single_edge({1,2,3},{1,2,3});
    check(afv_constraints(f.path, shape, grid, 2, {f.frame}).nodes.data.empty(), "zero edge kept");
}

void winding_cuts(const Fixture& f) {
    f.make(true);
    Array p{{2,2,5}, std::vector<double>(20,1)};
    Array phase{{2,2,5}, std::vector<double>(20,0)};
    Array weak{{2,2,5}, std::vector<double>(20,0.1)};
    Array embedding{{2,2,5,2}, std::vector<double>(40,0)};
    // The second prediction wins the minimum-feather comparison.
    AfvTile tiles[]{{p,weak,{3,2,1},nullptr,&weak},{p,phase,{3,2,1},&embedding}};
    AfvOptions options;
    options.winding = tiles;
    Index cuts = 0;
    options.cuts = &cuts;
    auto rows = [&]{ return afv_constraints(f.path, shape, grid, 1, options).weights.data.size(); };
    phase.data[2] = 0.6;
    phase.data[4] = 0.7;
    check(rows() == 2 && cuts == 1, "phase jump ignored");
    phase.data[2] = 0.3;
    phase.data[4] = 0.3;
    check(rows() == 4 && !cuts, "zero embedding triggered a cut");
    embedding.data[0] = 2;
    embedding.data[4] = -8;
    check(rows() == 2 && cuts == 1, "embedding jump ignored");
    tiles[1].embedding = nullptr;
    tiles[1].embedding_at = [&](Index i) {
        return std::vector<double>{embedding.data.at(2*i),embedding.data.at(2*i+1)};
    };
    check(rows() == 2 && cuts == 1, "sampled embedding jump ignored");
    tiles[1].embedding_at = {};
    tiles[1].embedding = &embedding;
    p.data[0] = 0.29;
    check(rows() == 4 && !cuts, "low-probability endpoint triggered a cut");
    options.cut_phase_turns = 0;
    cuts = 17;
    reject(rows);
    check(cuts == 17, "partial audit published on failure");
    options.cut_phase_turns = 1;
    options.cut_min_cosine = -2;
    reject(rows);
    options.cut_min_cosine = 0.25;
    embedding.shape[3] = 3;
    reject(rows);
}

// A horizontal fibre penalizes four successive one-turn rises. Confirm that
// the resident solver consumes its stencils and independently verify the fit.
void solve_with_fibre(const Fixture& f) {
    f.make(true);
    auto c = afv_constraints(f.path, shape, grid, 3);
    Observations o;
    o.weights = o.mask = {{8,8,24},std::vector<double>(8*8*24,1)};
    o.target.shape = {8,8,24,3};
    for (Index i = 0; i < o.weights.data.size(); ++i)
        o.target.data.insert(o.target.data.end(), {1./9,0,0});
    auto s = solve(o, grid, {.rtol=1e-10}, c);
    check(s.converged && verify_field(o,grid,s.field,1e-9,c).converged,
          "solver rejected AFV constraints");
    constexpr auto base = (3*8+2)*24;
    auto rise = s.field.data.at(base+5)-s.field.data.at(base+1);
    check(rise > 0 && rise < 3.9, "fibre did not constrain the field");
}

void bad_inputs(const Fixture& f) {
    f.make();
    auto read = [&]{ afv_constraints(f.path, shape, grid); };
    reject(read); // absent descriptor and no embedded calibration
    reject([&]{ afv_constraints(f.path, shape, grid, 1, {f.frame, "other-source"}); });
    f.make(true);
    std::ofstream(f.frame) <<
        R"({"source":"s3://scan/data set","origin_xyz_um":[1,2,3],"spacing_xyz_um":[9,9,9]})";
    reject([&]{ afv_constraints(f.path, shape, grid, 1, {f.frame}); });
    reject([&]{ afv_constraints(f.path, {1,8,24}, grid); });
    reject([&]{ afv_constraints(f.path, shape, {{},{1,0,1}}); });
    reject([&]{ afv_constraints(f.path, shape, grid, NAN); });
    reject([&]{ afv_constraints(Path(f.path.string() + char(0) + "suffix"), shape, grid); });
    reject([&]{ afv_constraints(f.path, shape, grid, -1); });
    for (const auto* suffix : {"-wal", "-journal"}) {
        Path path = f.path.string() + suffix;
        std::ofstream(path) << "pending";
        reject(read);
        std::filesystem::remove(path);
    }
    for (const auto* sql : {
        "PRAGMA user_version=2",
        "PRAGMA application_id=0",
        "UPDATE metadata SET value='false' WHERE key='complete'",
        "UPDATE metadata SET value='1' WHERE key='block_count'",
        "UPDATE metadata SET value='4' WHERE key='point_count'",
        "UPDATE metadata SET value='2' WHERE key='fiber_count'",
        "UPDATE metadata SET value=replace(value,'8,8,24','8,8,25') WHERE key='root'",
        "UPDATE metadata SET value=replace(value,'XYZ','ZYX') WHERE key='root'",
        "UPDATE metadata SET value='{}' WHERE key='frame'",
        "UPDATE fibers SET annotation='not-json'",
        "UPDATE fibers SET point_count=4",
        "UPDATE blocks SET fiber_id=99 WHERE id=2",
        "UPDATE blocks SET first_segment=2 WHERE id=2",
        "UPDATE blocks SET points=X'00' WHERE id=2",
        "UPDATE blocks SET points=zeroblob(6192) WHERE id=2",
        "ALTER TABLE blocks RENAME TO old; CREATE VIEW blocks AS SELECT * FROM old",
        "DROP TABLE blocks"
    }) {
        f.make(true);
        f.exec(sql);
        reject(read);
    }
    f.make(true);
    f.exec("UPDATE blocks SET points=" + Fixture::blob({{4,2,3},{5,2,3}}) + " WHERE id=2");
    reject(read);
    f.single_edge({0,0,0},{NAN,0,0});
    reject(read);
    std::ofstream(f.path, std::ios::binary) << "invalid database";
    reject(read);
}
} // namespace

int main() {
    Fixture f;
    chain_selection(f);
    basic(f);
    fractional(f);
    clipping(f);
    winding_cuts(f);
    solve_with_fibre(f);
    bad_inputs(f);
    std::cout << "AFV geometry, support, trilinear rows and rejection fixtures passed\n";
}
