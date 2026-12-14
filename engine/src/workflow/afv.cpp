#include "wf/afv.hpp"
#include "wf/sampling.hpp"

#include "wf/grid.hpp"
#include "wf/json.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <openssl/evp.h>
#include <optional>
#include <stdexcept>
#include <string_view>

// The base runtime carries the SQLite 3 shared object, sometimes without
// development headers. This is the small stable C ABI used for reading.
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
int sqlite3_column_type(sqlite3_stmt*, int);
long long sqlite3_column_int64(sqlite3_stmt*, int);
const unsigned char* sqlite3_column_text(sqlite3_stmt*, int);
const void* sqlite3_column_blob(sqlite3_stmt*, int);
int sqlite3_column_bytes(sqlite3_stmt*, int);
}
#endif

namespace wf::flow {
namespace {
using Index = std::size_t;
constexpr Index max_json = 1U << 20;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
double checked(double x) {
    require(std::isfinite(x), "nonfinite AFV coordinate");
    return x;
}

std::string encode(std::string_view path, bool keep_percent = false) {
    constexpr char digits[] = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : path) {
        if (('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || ('0' <= c && c <= '9')
            || c == '-' || c == '.' || c == '_' || c == '~' || c == '/' || (keep_percent && c == '%'))
            out += static_cast<char>(c);
        else {
            out += '%';
            out += digits[c >> 4];
            out += digits[c & 15];
        }
    }
    return out;
}

std::string identity(std::string source) {
    while (!source.empty() && source.back() == '/') source.pop_back();
    require(!source.empty() && source.find('\0') == std::string::npos, "invalid AFV source");
    if (!source.starts_with("s3://")) return source;
    auto slash = source.find('/', 5);
    require(slash != 5 && source.size() > 5, "invalid AFV source bucket");
    return "https://" + source.substr(5, slash - 5) + ".s3.amazonaws.com"
           + (slash == std::string::npos ? "" : encode(source.substr(slash), true));
}

using Digest = std::array<unsigned char, 32>;
Digest digest(const Path& path) {
    require(std::filesystem::is_regular_file(path), "AFV input must be a regular file");
    std::ifstream stream(path, std::ios::binary);
    require(stream.good(), "cannot open AFV input");
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1, "AFV digest init failed");
    std::array<char, 65536> bytes;
    do {
        stream.read(bytes.data(), bytes.size());
        require(!stream.bad() && (stream.good() || stream.eof()) &&
                EVP_DigestUpdate(ctx.get(), bytes.data(), stream.gcount()) == 1,
                "cannot read AFV input");
    } while (!stream.eof());
    Digest hash{};
    unsigned length = 0;
    require(EVP_DigestFinal_ex(ctx.get(), hash.data(), &length) == 1 && length == hash.size(),
            "AFV digest failed");
    return hash;
}

void checkpointed(const Path& path) {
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
    ~Library() { dlclose(handle); }

    template<class T> T symbol(const char* name) const {
        auto ptr = dlsym(handle, name);
        if (!ptr) throw std::runtime_error(std::string("AFV requires SQLite function ") + name);
        return reinterpret_cast<T>(ptr);
    }
};

struct SQLite {
    Library lib;
#define WF_AFV_API(name) decltype(&sqlite3_##name) name = lib.symbol<decltype(name)>("sqlite3_" #name)
    WF_AFV_API(open_v2);
    WF_AFV_API(close_v2);
    WF_AFV_API(db_readonly);
    WF_AFV_API(limit);
    WF_AFV_API(prepare_v2);
    WF_AFV_API(finalize);
    WF_AFV_API(step);
    WF_AFV_API(column_type);
    WF_AFV_API(column_int64);
    WF_AFV_API(column_text);
    WF_AFV_API(column_blob);
    WF_AFV_API(column_bytes);
#undef WF_AFV_API
};

const SQLite& api() {
    static const SQLite sqlite;
    return sqlite;
}

using Database = std::unique_ptr<sqlite3, decltype(&sqlite3_close_v2)>;
Database open_database(const Path& file) {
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

    bool next() const {
        auto rc = api().step(stmt());
        require(rc == 100 || rc == 101, "AFV database read failed");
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

Json header(sqlite3* db) {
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

Vec vector3(const Json& value) {
    const auto& a = value.array();
    require(a.size() == 3, "expected AFV XYZ vector");
    return {a[0].number(), a[1].number(), a[2].number()};
}
Shape shape3(const Json& value) {
    const auto& a = value.array();
    require(a.size() == 3, "expected AFV ZYX shape");
    Shape result{a[0].size_value(), a[1].size_value(), a[2].size_value()};
    for (auto d : result) require(d > 0, "empty AFV source axis");
    return result;
}

Geometry calibration(const Json& h, const AfvOptions& options) {
    std::optional<Geometry> result;
    std::string source;
    if (h.has("frame") && h.at("frame").has("source")) {
        const auto& frame = h.at("frame");
        const auto& original = frame.at("source");
        const auto& root = h.at("root");
        source = identity(original.at("source").str());
        auto level = original.at("level").size_value();
        result = Geometry{vector3(frame.at("origin_xyz_um")), vector3(frame.at("spacing_xyz_um"))};
        require(frame.at("coordinate_order").str() == "XYZ" &&
                frame.at("units").str() == "selected-source voxels" &&
                root.at("coordinate_units").str() == "voxel" &&
                frame.at("level").size_value() == level &&
                root.at("vc_open_data_source_coordinate_level").size_value() == level &&
                shape3(root.at("coordinate_base_shape_zyx")) == shape3(original.at("shape")) &&
                result->origin == vector3(original.at("origin_xyz")) &&
                result->spacing == vector3(original.at("spacing_xyz")) &&
                (!root.has("source") || identity(root.at("source").str()) == source),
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
    require(result.has_value(), "ambiguous AFV geometry, supply --fibres-geometry");
    require(options.source.empty() || source == identity(options.source), "AFV source mismatch");
    for (double s : result->spacing) require(s > 0, "invalid AFV voxel spacing");
    return *result;
}

// AFV point blocks contain unaligned IEEE-754 little-endian XYZ triples.
Vec point(std::span<const unsigned char> bytes) {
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

Vec to_local(Vec p, const Geometry& src, const PhysicalGrid& grid) {
    for (Index i = 0; i < 3; ++i) {
        double world = checked(src.origin[i] + src.spacing[i] * p[i]);
        p[i] = checked((world - grid.origin[i]) / grid.spacing[i]);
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

bool clip(Vec& a, Vec& b, Vec upper) {
    double enter = 0, leave = 1;
    Vec delta;
    for (Index k = 0; k < 3; ++k) {
        delta[k] = checked(b[k] - a[k]);
        if (!delta[k]) {
            if (a[k] < 0 || a[k] > upper[k]) return false;
        } else {
            auto near = -a[k] / delta[k], far = (upper[k] - a[k]) / delta[k];
            enter = std::max(enter, std::min(near, far));
            leave = std::min(leave, std::max(near, far));
        }
    }
    if (leave <= enter) return false;
    for (Index k = 0; k < 3; ++k) {
        b[k] = std::clamp(checked(a[k] + leave * delta[k]), 0.0, upper[k]);
        a[k] = std::clamp(checked(a[k] + enter * delta[k]), 0.0, upper[k]);
    }
    return a != b;
}

bool supported(const Array& mask, Vec left, Vec right) {
    Shape lo, hi;
    for (Index k = 0; k < 3; ++k) {
        double mid = 0.5 * (left[k] + right[k]);
        lo[k] = Index(std::floor(mid));
        hi[k] = Index(std::ceil(mid));
    }
    for (Index z = lo[2]; z <= hi[2]; ++z)
        for (Index y = lo[1]; y <= hi[1]; ++y)
            for (Index x = lo[0]; x <= hi[0]; ++x)
                if (!mask.data[(z * mask.shape[1] + y) * mask.shape[2] + x]) return false;
    return true;
}

// A sparse segment can cross a hole even if both endpoints have support.
// Walk exact cell crossings in order, coalescing adjacent supported intervals
// of this edge before computing the physical sampling density.
template<class Fragment>
void fragments(Vec a, Vec b, Vec upper, const Array* mask, Fragment&& emit) {
    if (!clip(a, b, upper)) return;
    if (!mask) { emit(a, b); return; }
    Vec delta, boundary, next;
    for (Index i = 0; i < 3; ++i) {
        delta[i] = b[i] - a[i];
        boundary[i] = delta[i] > 0 ? std::floor(a[i]) + 1 : std::ceil(a[i]) - 1;
        next[i] = delta[i] ? (boundary[i] - a[i]) / delta[i] : 1;
    }
    std::optional<Vec> start;
    Vec left = a;
    double previous = 0;
    for (;;) {
        auto t = std::min(1.0, *std::min_element(next.begin(), next.end()));
        if (t > previous) {
            Vec right;
            for (Index i = 0; i < 3; ++i)
                right[i] = t == 1 ? b[i] : std::clamp(a[i] + t * delta[i], 0.0, upper[i]);
            if (supported(*mask, left, right)) {
                if (!start) start = left;
            } else if (start) {
                emit(*start, left);
                start.reset();
            }
            previous = t;
            left = right;
        }
        if (t == 1) break;
        for (Index i = 0; i < 3; ++i) if (next[i] == t) {
            boundary[i] += delta[i] > 0 ? 1 : -1;
            next[i] = (boundary[i] - a[i]) / delta[i];
        }
    }
    if (start) emit(*start, b);
}

struct TileView {
    const AfvTile& tile;
    PhysicalGrid grid{};

    TileView(const AfvTile& input, Shape shape) : tile(input) {
        const auto& dims = tile.probability.shape;
        require(dims.size() == 3 && dims == tile.phase.shape, "invalid AFV winding tile shape");
        Index n = 1;
        for (Index k = 0; k < 3; ++k) {
            require(dims[k] >= 2 && dims[k] <= shape[k] &&
                    tile.offset_zyx[k] <= shape[k] - dims[k], "AFV winding tile outside grid");
            n *= dims[k];
            grid.shape[k] = dims[k];
            grid.origin[2-k] = double(tile.offset_zyx[k]);
            grid.spacing[2-k] = 1;
        }
        require(tile.probability.data.size() == n && tile.phase.data.size() == n,
                "invalid AFV winding tile data");
        for (auto p : tile.probability.data) require(p >= 0 && p <= 1, "invalid AFV surface probability");
        for (auto p : tile.phase.data) checked(p);
        if (auto f = tile.feather) {
            require(f->shape == dims && f->data.size() == n, "invalid AFV feather shape");
            for (auto v : f->data) require(checked(v) >= 0, "negative AFV feather");
        }
        if (auto e = tile.embedding) {
            require(!tile.embedding_at, "duplicate AFV embedding sources");
            require(e->shape.size() == 4 && std::equal(dims.begin(), dims.end(), e->shape.begin())
                    && e->shape[3] && e->data.size() / n == e->shape[3] && e->data.size() % n == 0,
                    "invalid AFV embedding shape");
            for (double v : e->data) checked(v);
        }
    }
};

double sample(const Array& array, const Stencil& stencil, Index channel = 0, Index width = 1) {
    double result = 0;
    for (auto [id,w] : stencil) result += w * array.data[id*width + channel];
    return checked(result);
}

std::vector<double> sample_embedding(const AfvTile& tile, const Stencil& stencil) {
    std::vector<double> values;
    if (auto e = tile.embedding) {
        values.resize(e->shape.back());
        for (Index k=0; k<values.size(); ++k)
            values[k]=sample(*e,stencil,k,values.size());
    } else {
        for (auto [id,w] : stencil) {
            if (!w) continue;
            const auto vector=tile.embedding_at(id);
            if (values.empty()) values.resize(vector.size());
            require(!values.empty() && vector.size()==values.size(),"invalid sampled embedding");
            for (Index k=0; k<values.size(); ++k) values[k]+=w*checked(vector[k]);
        }
    }
    return values;
}

// Choose a single prediction tile for both endpoints. Differences within a
// tile are insensitive to the component's global sign and level.
bool jump(Vec a, Vec b, const std::vector<TileView>& tiles, const AfvOptions& options) {
    const AfvTile* best = nullptr;
    double score = -1;
    Stencil left{}, right{};
    for (const auto& view : tiles) {
        auto x = view.grid.point_stencil(a), y = view.grid.point_stencil(b);
        if (!x || !y) continue;
        auto f = view.tile.feather;
        double strength = f ? std::min(sample(*f, *x), sample(*f, *y)) : 1;
        if (strength <= score) continue;
        best = &view.tile;
        score = strength;
        left = *x;
        right = *y;
    }
    if (!best || sample(best->probability,left) < 0.3 || sample(best->probability,right) < 0.3)
        return false;
    auto delta = std::abs(checked(sample(best->phase,left) - sample(best->phase,right)));
    if (delta >= options.cut_phase_turns) return true;
    if ((!best->embedding && !best->embedding_at) || delta < 0.25) return false;
    const auto l = sample_embedding(*best,left), r = sample_embedding(*best,right);
    require(l.size()==r.size(),"inconsistent sampled embeddings");
    double aa = 0, bb = 0, ab = 0;
    for (Index k = 0; k < l.size(); ++k) {
        double x = l[k], y = r[k];
        aa += x*x;
        bb += y*y;
        ab += x*y;
    }
    double x = std::sqrt(checked(aa)), y = std::sqrt(checked(bb));
    return x > 1e-6 && y > 1e-6 && checked(ab) / x / y < options.cut_min_cosine;
}

bool same_weights(const Stencil& a, const Stencil& b) {
    for (auto term : a) {
        if (!term.coefficient) continue;
        if (std::none_of(b.begin(), b.end(), [&](Term other) {
            return term.index == other.index && term.coefficient == other.coefficient;
        })) return false;
    }
    return true;
}

class Sampler {
    const PhysicalGrid& grid;
    Index available;
    Constraints result;

    void append(const Stencil& s, double sign) {
        for (const auto& term : s) {
            result.nodes.data.push_back(double(term.index));
            result.coefficients.data.push_back(sign * term.coefficient);
        }
    }
public:
    Sampler(const PhysicalGrid& g, Index limit) : grid(g), available(limit) {}

    void segment(Vec a, Vec b) {
        double square = 0;
        Vec step;
        for (Index k = 0; k < 3; ++k) {
            a[k] = checked(grid.origin[k] + grid.spacing[k] * a[k]);
            b[k] = checked(grid.origin[k] + grid.spacing[k] * b[k]);
            step[k] = checked(b[k] - a[k]);
            square += step[k] * step[k];
        }
        if (!square) return;
        auto length = std::sqrt(checked(square));
        auto spacing = *std::min_element(grid.spacing.begin(), grid.spacing.end());
        auto count = std::max(1.0, std::ceil(length / spacing));
        require(count <= double(available), "AFV pair limit exceeded");
        auto n = Index(count);
        available -= n;
        for (double& s : step) s /= count;
        auto previous = a;
        auto stencil = grid.constraint_stencil(a);
        require(bool(stencil), "AFV point outside grid");
        for (Index i = 1; i <= n; ++i) {
            Vec next = b;
            if (i != n)
                for (Index k = 0; k < 3; ++k) next[k] = a[k] + i * step[k];
            auto current = grid.constraint_stencil(next);
            require(bool(current), "AFV sample outside grid");
            require(previous == next || !same_weights(*stencil, *current),
                    "indistinguishable AFV interpolation weights");
            append(*stencil, 1);
            append(*current, -1);
            previous = next;
            stencil = current;
        }
    }

    Constraints finish(double weight) {
        auto rows = result.nodes.data.size() / 16;
        if (rows) {
            result.nodes.shape = result.coefficients.shape = {rows, 16};
            result.nodes.dtype = "<i8";
            result.weights = {{rows}, std::vector<double>(rows, weight)};
            result.targets = {{rows}, std::vector<double>(rows, 0)};
            result.groups = {{rows}, std::vector<double>(rows, -1), "<i8"};
        }
        return std::move(result);
    }
};


std::optional<std::string> fibre_family(const Query& q) {
    if (!q.null(1)) return q.text(1);
    if (q.null(2)) return {};
    auto note = parse_json(q.text(2));
    if (note.is_object() && note.has("hv_classification")) {
        const auto& hv = note.at("hv_classification");
        if (hv.is_object() && hv.has("manual_tag") && !hv.at("manual_tag").is_null())
            return hv.at("manual_tag").str();
    }
    return {};
}

} // namespace

std::vector<FibreChain> read_fibre_chains(const Path& file, const Path& geometry,
        const std::string& family, Index max_fibres, std::uint64_t seed) {
    require(family=="all" || family=="HV" || family=="H" || family=="V","unknown AFV family");
    require(max_fibres>0,"expected a positive fibre budget");
    require(file.native().find(char(0))==std::string::npos &&
            geometry.native().find(char(0))==std::string::npos,"invalid AFV path");
    auto path=std::filesystem::canonical(file);
    checkpointed(path);
    auto hash=digest(path);
    std::optional<Digest> descriptor;
    if (!geometry.empty()) {
        require(std::filesystem::file_size(geometry)<=65536,"oversized AFV geometry");
        descriptor=digest(geometry);
    }
    auto db=open_database(path);
    auto h=header(db.get());
    AfvOptions options;
    options.geometry_path=geometry;
    const auto source=calibration(h,options);
    bool tagged=Query(db.get(),"SELECT 1 FROM pragma_table_info('fibers') WHERE name='family'").next();
    auto scan=[&](auto visit) {
        Query q(db.get(),tagged?"SELECT id,family,annotation FROM fibers ORDER BY id":
                                "SELECT id,NULL,annotation FROM fibers ORDER BY id");
        Index n=0;
        while (q.next()) {
            auto tag=fibre_family(q);
            if (family=="all" || (family=="HV" ? tag=="H" || tag=="V" : !tag || tag==family))
                visit(n++,q.integer(0),tag.value_or(""));
        }
        return n;
    };
    Index n=scan([](auto,auto,const auto&){});
    require(n<=h.at("fiber_count").size_value(),"invalid AFV fibre count");
    auto picked=sample_ranks(n,max_fibres,seed);
    std::vector<FibreChain> chains;
    scan([&](Index rank, std::int64_t id, const std::string& tag) {
        if (n<=max_fibres || (chains.size()<picked.size() && picked[chains.size()]==rank))
            chains.push_back({id,tag,{}});
    });
    require(chains.size()==std::min(n,max_fibres),"AFV selection changed");
    Index cursor=0;
    FibreChain* active=nullptr;
    const PhysicalGrid world{{1,1,1},{0,0,0},{1,1,1}};
    read_blocks(db.get(),h,source,world,[&](Vec a, Vec b) {
        if (!active) return;
        if (active->points.empty()) active->points.push_back(a);
        active->points.push_back(b);
    },[&](std::int64_t id) {
        active=cursor<chains.size() && chains[cursor].id==id ? &chains[cursor++] : nullptr;
    });
    db.reset();
    require(cursor==chains.size() && hash==digest(path) && (!descriptor || *descriptor==digest(geometry)),
            "AFV input changed during selection");
    checkpointed(path);
    return chains;
}

Constraints afv_constraints(const Path& file, Shape shape, const Geometry& geometry,
                            double weight, const AfvOptions& options) {
    require(std::isfinite(weight) && weight >= 0, "invalid AFV weight");
    require(options.max_pairs && options.max_pairs <= std::vector<double>().max_size() / 16 &&
            options.max_pairs <= 0x1p53, "invalid AFV pair limit");
    Vec upper;
    Index nodes = 1;
    for (Index i = 0; i < 3; ++i) {
        auto d = shape[2-i];
        require(d >= 2 && nodes <= (std::uint64_t(1) << 53) / d, "invalid AFV grid shape");
        upper[i] = double(d-1);
        nodes *= d;
        require(geometry.spacing[i] > 0 &&
                checked(geometry.origin[i] + upper[i] * geometry.spacing[i]) > geometry.origin[i],
                "invalid AFV grid geometry");
    }
    auto mask = options.support;
    if (mask) {
        require(mask->shape == std::vector<Index>(shape.begin(), shape.end()) &&
                mask->data.size() == nodes, "AFV support shape mismatch");
        bool full = true;
        for (double x : mask->data) {
            require(x == 0 || x == 1, "AFV support must be binary");
            full &= x == 1;
        }
        if (full) mask = nullptr;
    }
    require(std::isfinite(options.cut_phase_turns) && options.cut_phase_turns > 0 &&
            options.cut_min_cosine >= -1 && options.cut_min_cosine <= 1, "invalid AFV cut threshold");
    std::vector<TileView> tiles;
    const auto& map_shape=options.winding_grid ? options.winding_shape : shape;
    for (const auto& tile : options.winding) tiles.emplace_back(tile, map_shape);
    auto map_point=[&](Vec point) {
        if (const auto* g=options.winding_grid) {
            for (Index a=0;a<3;++a) {
                require(g->spacing[a]>0 && std::isfinite(g->spacing[a]),"invalid winding map spacing");
                point[a]=checked(((geometry.origin[a]-g->origin[a])+geometry.spacing[a]*point[a])/g->spacing[a]);
            }
        }
        return point;
    };
    Index cuts = 0;
    PhysicalGrid grid{shape, geometry.origin, geometry.spacing};
    require(file.native().find(char(0)) == std::string::npos &&
            options.geometry_path.native().find(char(0)) == std::string::npos, "invalid AFV path");
    auto path = std::filesystem::canonical(file);
    checkpointed(path);
    auto hash = digest(path);
    std::optional<Digest> descriptor;
    if (!options.geometry_path.empty()) {
        require(std::filesystem::file_size(options.geometry_path) <= 65536, "oversized AFV geometry");
        descriptor = digest(options.geometry_path);
    }
    auto db = open_database(path);
    auto h = header(db.get());
    auto source = calibration(h, options);
    Sampler sampler(grid, options.max_pairs);
    read_blocks(db.get(), h, source, grid, [&](Vec a, Vec b) {
        fragments(a, b, upper, mask, [&](Vec left, Vec right) {
            if (!tiles.empty() && jump(map_point(left), map_point(right), tiles, options)) ++cuts;
            else sampler.segment(left, right);
        });
    }, [](auto) {});
    db.reset();
    require(hash == digest(path) && (!descriptor || *descriptor == digest(options.geometry_path)),
            "AFV input changed during import");
    checkpointed(path);
    auto result = sampler.finish(weight);
    if (options.cuts) *options.cuts = cuts;
    return result;
}
} // namespace wf::flow
