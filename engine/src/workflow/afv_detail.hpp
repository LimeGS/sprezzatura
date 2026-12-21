#pragma once

#include "wf/afv.hpp"
#include "product_sum.hpp"

#include "wf/grid.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <openssl/evp.h>
#include <optional>
#include <stdexcept>
#include <string_view>

// The base runtime carries the SQLite 3 shared object, sometimes without
// development headers. Use the stable C ABI for validation and tile export.
#if __has_include(<sqlite3.h>)
#include <sqlite3.h>
#else
extern "C" {
struct sqlite3;
struct sqlite3_stmt;
int sqlite3_open_v2(const char*, sqlite3**, int, const char*);
int sqlite3_close_v2(sqlite3*);
int sqlite3_db_readonly(sqlite3*, const char*);
int sqlite3_limit(sqlite3*, int, int);
int sqlite3_prepare_v2(sqlite3*, const char*, int, sqlite3_stmt**, const char**);
int sqlite3_finalize(sqlite3_stmt*);
int sqlite3_step(sqlite3_stmt*);
int sqlite3_reset(sqlite3_stmt*);
int sqlite3_bind_int64(sqlite3_stmt*,int,long long);
int sqlite3_bind_double(sqlite3_stmt*,int,double);
int sqlite3_bind_blob(sqlite3_stmt*,int,const void*,int,void(*)(void*));
int sqlite3_bind_text(sqlite3_stmt*,int,const char*,int,void(*)(void*));
int sqlite3_column_type(sqlite3_stmt*, int);
long long sqlite3_column_int64(sqlite3_stmt*, int);
const unsigned char* sqlite3_column_text(sqlite3_stmt*, int);
const void* sqlite3_column_blob(sqlite3_stmt*, int);
int sqlite3_column_bytes(sqlite3_stmt*, int);
}
#endif

namespace wf::flow::afv_detail {
using Index = std::size_t;
constexpr Index max_json = 1U << 20;

inline void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
inline double checked(double x) {
    require(std::isfinite(x), "nonfinite AFV coordinate");
    return x;
}

inline std::string encode(std::string_view path, bool keep_percent = false) {
    constexpr char digits[] = "0123456789ABCDEF";
    std::string out;
    for (const char ch : path) {
        const auto c = static_cast<unsigned char>(ch);
        if (('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || ('0' <= c && c <= '9')
            || c == '-' || c == '.' || c == '_' || c == '~' || c == '/' || (keep_percent && c == '%'))
            out += static_cast<char>(c);
        else {
            out += '%';
            out += digits[static_cast<std::size_t>(c >> 4)];
            out += digits[static_cast<std::size_t>(c & 15)];
        }
    }
    return out;
}

inline std::string identity(std::string source) {
    while (!source.empty() && source.back() == '/') source.pop_back();
    require(!source.empty() && source.find('\0') == std::string::npos, "invalid AFV source");
    if (!source.starts_with("s3://")) return source;
    auto slash = source.find('/', 5);
    require(slash != 5 && source.size() > 5, "invalid AFV source bucket");
    return "https://" + source.substr(5, slash - 5) + ".s3.amazonaws.com"
           + (slash == std::string::npos ? "" : encode(source.substr(slash), true));
}

using Digest = std::array<unsigned char, 32>;
inline Digest digest(const Path& path) {
    require(std::filesystem::is_regular_file(path), "AFV input must be a regular file");
    std::ifstream stream(path, std::ios::binary);
    require(stream.good(), "cannot open AFV input");
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1, "AFV digest init failed");
    std::array<char, 65536> bytes;
    do {
        stream.read(bytes.data(), bytes.size());
        const auto read_count = stream.gcount();
        require(!stream.bad() && (stream.good() || stream.eof()) && read_count >= 0 &&
                EVP_DigestUpdate(ctx.get(), bytes.data(), static_cast<std::size_t>(read_count)) == 1,
                "cannot read AFV input");
    } while (!stream.eof());
    Digest hash{};
    unsigned length = 0;
    require(EVP_DigestFinal_ex(ctx.get(), hash.data(), &length) == 1 && length == hash.size(),
            "AFV digest failed");
    return hash;
}

inline void checkpointed(const Path& path) {
    for (const char* suffix : {"-wal", "-journal"}) {
        Path sidecar(path.string() + suffix);
        require(!std::filesystem::exists(sidecar) || std::filesystem::file_size(sidecar) == 0,
                "AFV has an uncheckpointed journal");
    }
}

struct Library {
#ifdef __APPLE__
    void* handle = dlopen("/usr/lib/libsqlite3.dylib", RTLD_NOW | RTLD_LOCAL);
#else
    void* handle = dlopen("libsqlite3.so.0", RTLD_NOW | RTLD_LOCAL);
#endif
    Library() {
        if (!handle) throw std::runtime_error("AFV requires the SQLite 3 shared library");
    }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
    Library(Library&&) = delete;
    Library& operator=(Library&&) = delete;
    ~Library() { dlclose(handle); }

    template<class T> T symbol(const char* name) const {
        auto ptr = dlsym(handle, name);
        if (!ptr) throw std::runtime_error(std::string("AFV requires SQLite function ") + name);
        return reinterpret_cast<T>(ptr);
    }
};

struct SQLite {
    Library lib;
#define WF_AFV_API(name) decltype(&sqlite3_##name) name = lib.symbol<decltype(name)>("sqlite3_" #name)  // NOLINT(bugprone-macro-parentheses)
    WF_AFV_API(open_v2);
    WF_AFV_API(close_v2);
    WF_AFV_API(db_readonly);
    WF_AFV_API(limit);
    WF_AFV_API(prepare_v2);
    WF_AFV_API(finalize);
    WF_AFV_API(step);
    WF_AFV_API(reset);
    WF_AFV_API(bind_int64);
    WF_AFV_API(bind_double);
    WF_AFV_API(bind_text);
    WF_AFV_API(bind_blob);
    WF_AFV_API(column_type);
    WF_AFV_API(column_int64);
    WF_AFV_API(column_text);
    WF_AFV_API(column_blob);
    WF_AFV_API(column_bytes);
#undef WF_AFV_API
};

inline const SQLite& api() {
    static const SQLite sqlite;
    return sqlite;
}

using Database = std::unique_ptr<sqlite3, decltype(&sqlite3_close_v2)>;
inline Database open_database(const Path& file) {
    auto uri = "file:" + encode(file.string()) + "?mode=ro&immutable=1";
    sqlite3* ptr = nullptr;
    constexpr int read_only = 1, use_uri = 64, length_limit = 0, attached_limit = 7;
    auto rc = api().open_v2(uri.c_str(), &ptr, read_only | use_uri, nullptr);
    Database db(ptr, api().close_v2);
    require(!rc && db && api().db_readonly(ptr, "main") == 1, "cannot open AFV read-only");
    api().limit(ptr, length_limit, 2 * max_json);
    api().limit(ptr, attached_limit, 0);
    return db;
}

// SQL is fixed by the reader. Keep the statement alive while using a blob.
class Query {
    std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> owner;
    sqlite3_stmt* stmt() const { return owner.get(); }
public:
    Query(sqlite3* db, const char* sql) : owner(nullptr, api().finalize) {
        sqlite3_stmt* raw = nullptr;
        auto rc = api().prepare_v2(db, sql, -1, &raw, nullptr);
        owner.reset(raw);
        require(!rc && raw, "invalid AFV schema or SQL statement");
    }

    void bind_id(int index, std::int64_t n) {
        require(!api().bind_int64(stmt(),index,n), "cannot bind AFV ID");
    }
    void bind_coordinate(int index, double x) {
        require(!api().bind_double(stmt(),index,checked(x)), "cannot bind AFV coordinate");
    }
    void bind_blob(int index,std::span<const unsigned char> bytes) {
        auto copy=reinterpret_cast<void(*)(void*)>(-1);
        require(bytes.size()<=max_json && !api().bind_blob(stmt(),index,bytes.data(),
                static_cast<int>(bytes.size()),copy),"cannot bind AFV points");
    }
    void bind_text(int index, const std::string& value) {
        auto copy = reinterpret_cast<void(*)(void*)>(-1);
        require(value.size() <= max_json &&
                !api().bind_text(stmt(),index,value.data(),static_cast<int>(value.size()),copy),
                "cannot bind AFV text");
    }
    void execute() {
        require(!next() && !api().reset(stmt()), "cannot execute AFV statement");
    }
    bool next() const {
        auto rc = api().step(stmt());
        require(rc == 100 || rc == 101, "AFV database operation failed");
        return rc == 100;
    }
    std::int64_t integer(int column) const {
        require(api().column_type(stmt(), column) == 1, "expected AFV integer");
        return api().column_int64(stmt(), column);
    }
    bool null(int column) const { return api().column_type(stmt(), column) == 5; }
    std::string text(int column) const {
        require(api().column_type(stmt(), column) == 3, "expected AFV text");
        auto value = api().column_text(stmt(), column);
        int bytes = api().column_bytes(stmt(), column);
        require(value && bytes >= 0 && Index(bytes) <= max_json, "invalid AFV text length");
        return {reinterpret_cast<const char*>(value), Index(bytes)};
    }
    std::span<const unsigned char> points() const {
        require(api().column_type(stmt(), 3) == 4, "expected AFV points blob");
        auto data = static_cast<const unsigned char*>(api().column_blob(stmt(), 3));
        auto n = api().column_bytes(stmt(), 3);
        require(data && n >= 48 && n <= 6168 && n % 24 == 0, "invalid AFV block size");
        return {data, Index(n)};
    }
};

inline Json header(sqlite3* db) {
    require(!Query(db, "PRAGMA query_only=ON").next() &&
            !Query(db, "PRAGMA trusted_schema=OFF").next(), "failed to restrict AFV queries");
    auto pragma = [&](const char* sql, int expected) {
        Query q(db, sql);
        require(q.next() && q.integer(0) == expected && !q.next(), "AFV v1 database required");
    };
    pragma("PRAGMA trusted_schema", 0);
    pragma("PRAGMA query_only", 1);
    pragma("PRAGMA application_id", 1447249475);
    pragma("PRAGMA user_version", 1);
    Query tables(db, "SELECT sql FROM sqlite_master WHERE type='table' "
                     "AND name IN ('metadata','fibers','blocks')");
    int n = 0;
    while (tables.next()) {
        require(tables.text(0).starts_with("CREATE TABLE "), "invalid AFV table");
        ++n;
    }
    require(n == 3, "missing AFV table");
    Query integrity(db, "PRAGMA integrity_check(1)");
    require(integrity.next() && integrity.text(0) == "ok" && !integrity.next(), "corrupt AFV");
    Json::Object metadata;
    Query rows(db, "SELECT key,value FROM metadata");
    while (rows.next()) {
        require(metadata.size() < 64, "too many AFV metadata entries");
        auto key = rows.text(0);
        auto value = parse_json(rows.text(1));
        // Release unknown metadata now instead of retaining arbitrary JSON
        // trees. Keep the keys for inventory and duplicate detection.
        if (key != "root" && key != "frame" && key != "complete" && key != "fiber_count"
            && key != "point_count" && key != "block_count") value = Json{};
        require(metadata.emplace(std::move(key), std::move(value)).second,
                "duplicate AFV metadata key");
    }
    Json h(std::move(metadata));
    require(h.at("complete").boolean(), "incomplete AFV");
    require(h.at("root").at("coordinate_order").str() == "XYZ", "AFV requires XYZ order");
    return h;
}

inline Vec vector3(const Json& value) {
    const auto& a = value.array();
    require(a.size() == 3, "expected AFV XYZ vector");
    return {a[0].number(), a[1].number(), a[2].number()};
}
inline Shape shape3(const Json& value) {
    const auto& a = value.array();
    require(a.size() == 3, "expected AFV ZYX shape");
    Shape result{a[0].size_value(), a[1].size_value(), a[2].size_value()};
    for (auto d : result) require(d > 0, "empty AFV source axis");
    return result;
}

inline Geometry calibration(const Json& h, const AfvOptions& options) {
    std::optional<Geometry> result;
    std::string source;
    const auto& root = h.at("root");
    if (h.has("frame") || root.has("coordinate_units"))
        require(root.at("coordinate_units").str() == "voxel", "AFV requires voxel coordinates");
    if (h.has("frame")) {
        const auto& frame = h.at("frame");
        const auto& original = frame.at("source");
        source = identity(original.at("source").str());
        auto level = original.at("level").size_value();
        result = Geometry{vector3(frame.at("origin_xyz_um")), vector3(frame.at("spacing_xyz_um"))};
        require(frame.at("coordinate_order").str() == "XYZ" &&
                frame.at("units").str() == "selected-source voxels" &&
                frame.at("level").size_value() == level &&
                root.at("vc_open_data_source_coordinate_level").size_value() == level &&
                shape3(root.at("coordinate_base_shape_zyx")) == shape3(original.at("shape")) &&
                result->origin == vector3(original.at("origin_xyz")) &&
                result->spacing == vector3(original.at("spacing_xyz")),
                "conflicting AFV embedded coordinate frame");
    }
    if (!options.geometry_path.empty()) {
        require(std::filesystem::file_size(options.geometry_path) <= 65536, "oversized AFV geometry");
        auto doc = read_json(options.geometry_path);
        require(doc.object().size() == 3, "unexpected AFV geometry keys");
        auto external = identity(doc.at("source").str());
        Geometry g{vector3(doc.at("origin_xyz_um")), vector3(doc.at("spacing_xyz_um"))};
        require(!result || (result->origin == g.origin && result->spacing == g.spacing &&
                            source == external), "conflicting explicit AFV geometry");
        source = external;
        result = g;
    }
    if (!result.has_value()) {
        throw std::invalid_argument("ambiguous AFV geometry, supply --fibres-geometry");
    }
    const auto frame = result.value();
    require(!root.has("source") || identity(root.at("source").str()) == source,
            "conflicting AFV source metadata");
    require(options.source.empty() || source == identity(options.source), "AFV source mismatch");
    for (double s : frame.spacing) require(s > 0, "invalid AFV voxel spacing");
    return frame;
}

// AFV point blocks contain unaligned IEEE-754 little-endian XYZ triples.
inline Vec point(std::span<const unsigned char> bytes) {
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
    Vec p;
    for (Index i = 0; i < 3; ++i) {
        std::uint64_t word = 0;
        for (Index j = 0; j < 8; ++j)
            word |= std::uint64_t(bytes[i*8 + j]) << (8*j);
        p[i] = checked(std::bit_cast<double>(word));
    }
    return p;
}

inline int product_sum_sign(std::initializer_list<std::pair<double,double>> terms) {
    // Common integer grids: eight products of at most 2^50 sum exactly in FP64.
    if (terms.size()>8) return exact_product_sum_sign(terms);
    double sum=0;
    for (auto [x,y]:terms) {
        if (std::abs(x)>0x1p25 || std::abs(y)>0x1p25 || x!=std::trunc(x) || y!=std::trunc(y))
            return exact_product_sum_sign(terms);
        sum+=x*y;
    }
    return (sum>0)-(sum<0);
}

inline Vec to_local(Vec p, const Geometry& src, const PhysicalGrid& grid) {
    for (Index i = 0; i < 3; ++i) {
        // Translate aligned crops in voxel units so an exact face stays on its node.
        if (src.spacing[i]==grid.spacing[i]) {
            if (src.origin[i]==grid.origin[i]) continue;
            const double shift=std::round((grid.origin[i]-src.origin[i])/src.spacing[i]);
            if (std::isfinite(shift) &&
                !product_sum_sign({{src.origin[i],1},{shift,src.spacing[i]},{-grid.origin[i],1}})) {
                const double local=checked(p[i]-shift);
                // Preserve the side of a node when translation rounds onto it.
                const double source_node=local+shift;
                if (local==std::trunc(local) && p[i]!=source_node) {
                    constexpr double inf=std::numeric_limits<double>::infinity();
                    p[i]=std::nextafter(local,p[i]>source_node ? inf : -inf);
                } else p[i]=local;
                continue;
            }
        }
        // Subtract origins first. Keep the subtraction error when the voxel offset cancels the shift.
        const double delta=checked(src.origin[i]-grid.origin[i]);
        const double part=delta-src.origin[i];
        const double error=(src.origin[i]-(delta-part))-(grid.origin[i]+part);
        const double local=checked((std::fma(src.spacing[i],p[i],delta)+error)/grid.spacing[i]);
        const double node=std::nearbyint(local);
        // Preserve the exact side of a node even when the quotient rounds onto it.
        const int side=product_sum_sign({{src.origin[i],1},{src.spacing[i],p[i]},
                                         {-grid.origin[i],1},{-grid.spacing[i],node}});
        if (!side) p[i]=node;
        else if ((side>0 && local>node) || (side<0 && local<node)) p[i]=local;
        else p[i]=std::nextafter(node,std::copysign(std::numeric_limits<double>::infinity(),side));
    }
    return p;
}

// Traverse both inventories in key order so a missing fibre, orphan block
// or repeated segment fails even when the affected edge is outside the ROI.
template<class Edge, class Start>
void read_blocks(sqlite3* db, const Json& h, const Geometry& src,
                 const PhysicalGrid& grid, Edge&& emit, Start&& start_fibre) {
    auto remaining_fibres = h.at("fiber_count").size_value();
    auto remaining_points = h.at("point_count").size_value();
    auto remaining_blocks = h.at("block_count").size_value();
    Query fibres(db, "SELECT id,point_count,annotation FROM fibers ORDER BY id");
    Query blocks(db, "SELECT id,fiber_id,first_segment,points FROM blocks "
                     "ORDER BY fiber_id,first_segment");
    bool more = blocks.next();
    std::optional<std::int64_t> last_id;
    while (fibres.next()) {
        auto id = fibres.integer(0), count = fibres.integer(1);
        require(remaining_fibres && count >= 2 && std::uint64_t(count) <= remaining_points
                && (!last_id || id > *last_id), "invalid AFV fibre inventory");
        last_id = id;
        --remaining_fibres;
        remaining_points -= Index(count);
        parse_json(fibres.text(2));
        start_fibre(id);
        std::optional<Vec> tail;
        Vec previous{};
        Index cursor = 0;
        while (more && blocks.integer(1) == id) {
            blocks.integer(0);
            auto start = blocks.integer(2);
            require(remaining_blocks && start >= 0 && std::uint64_t(start) == cursor,
                    "discontinuous AFV segments");
            --remaining_blocks;
            auto raw = blocks.points();
            for (Index pos = 0; pos < raw.size(); pos += 24) {
                auto p = point(raw.subspan(pos, 24));
                if (pos == 0 && tail) {
                    require(*tail == p, "discontinuous AFV points");
                    continue;
                }
                auto local = to_local(p, src, grid);
                if (tail) {
                    require(++cursor < Index(count), "too many AFV points");
                    emit(previous, local);
                }
                tail = p;
                previous = local;
            }
            more = blocks.next();
        }
        require(cursor == Index(count)-1, "AFV point count mismatch");
    }
    require(!more && !remaining_fibres && !remaining_points && !remaining_blocks,
            "AFV block or fibre inventory mismatch");
}

} // namespace wf::flow::afv_detail
