#pragma once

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

} // namespace
