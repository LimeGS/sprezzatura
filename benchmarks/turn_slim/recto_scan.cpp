// PHerc1447 E20 input builder for the staged 8.64 um CT and WSM-only field.
// g++ -O3 -std=c++20 -ffp-contract=off recto_scan.cpp -l:libblosc.so.1 -o recto_scan
// ./recto_scan INPUT.obj CT.zarr W.zarr OUTPUT_PREFIX
// No unit conversion of OBJ XYZ or UV. Maintain the original face order.
#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

extern "C" int blosc_decompress_ctx(const void *, void *, size_t, int);
extern "C" int blosc_cbuffer_validate(const void *, size_t, size_t *);

namespace {
namespace fs = std::filesystem;
using namespace std;
using P = array<double, 3>;
using Face = array<int32_t, 3>;
using UV = array<double, 2>;
using Ray = array<double, 31>;
static_assert(endian::native == endian::little && sizeof(P) == 24 && sizeof(UV) == 16 &&
              sizeof(Face) == 12);
void check(bool ok, const string &msg) {
    if (!ok)
        throw runtime_error(msg);
}
// Only accept the two staged Zarr-v2 layouts. Metadata order is part of this
// fixture. W has a 480 CT voxel Y offset and half the CT sampling frequency.
template <class T, int S> struct Grid {
    struct Entry {
        vector<T> a;
        uint64_t last;
    };
    fs::path root;
    size_t capacity;
    uint64_t clock = 0;
    unordered_map<int, Entry> cache;
    static constexpr bool ct = S == 64;
    static constexpr P shape = ct ? P{8343, 8343, 24297} : P{4171, 3931, 12148};
    Grid(fs::path base, size_t limit) : root(std::move(base)), capacity(limit) {
        ifstream f(root / ".zarray");
        check(f.good(), "missing .zarray");
        string meta;
        char c;
        while (f.get(c)) {
            if (!isspace(static_cast<unsigned char>(c)))
                meta += c;
            check(meta.size() < 4096, "oversized .zarray");
        }
        const string expected =
            ct ? R"Z({"dtype":"|u1","zarr_format":2,"shape":[24297,8343,8343],"order":"C","filters":null,"dimension_separator":"/","fill_value":0,"chunks":[64,64,64],"compressor":{"id":"blosc","cname":"zstd","clevel":2,"shuffle":1,"blocksize":0}})Z"
               : R"Z({"dtype":"<f4","zarr_format":2,"shape":[12148,3931,4171],"order":"C","filters":null,"dimension_separator":"/","fill_value":0,"chunks":[64,128,128],"compressor":{"id":"blosc","cname":"zstd","clevel":2,"shuffle":1,"blocksize":0}})Z";
        check(f.eof() && meta == expected, "unsupported staged PHerc1447 Zarr metadata");
    }
    static bool inside(P p) {
        for (int d = 0; d < 3; d++)
            if (!(p[d] >= 0 && p[d] < shape[d] - 1))
                return false;
        return true;
    }
    double value(int x, int y, int z) {
        int id = (z / 64 * 256 + y / S) * 256 + x / S;
        auto it = cache.find(id);
        if (it == cache.end()) {
            if (cache.size() >= capacity)
                cache.erase(min_element(cache.begin(), cache.end(), [](auto &a, auto &b) {
                    return a.second.last < b.second.last;
                }));
            auto path = root / to_string(z / 64) / to_string(y / S) / to_string(x / S);
            if (!ct && !fs::exists(path))
                return NAN; // Missing off-center W support is unknown.
            ifstream f(path, ios::binary | ios::ate);
            constexpr size_t bytes = 64 * S * S * sizeof(T);
            auto n = f.tellg();
            check(n >= 16 && n <= static_cast<streamoff>(bytes + 16),
                  "missing or oversized Blosc chunk");
            vector<char> blob(static_cast<size_t>(n));
            f.seekg(0);
            f.read(blob.data(), n);
            size_t decoded = 0;
            check(f.good() && blosc_cbuffer_validate(blob.data(), blob.size(), &decoded) == 0 &&
                      decoded == bytes,
                  "invalid Blosc chunk");
            vector<T> v(64 * S * S);
            check(blosc_decompress_ctx(blob.data(), v.data(), bytes, 1) == int(bytes),
                  "Blosc decompression failed");
            it = cache.emplace(id, Entry{std::move(v), 0}).first;
        }
        it->second.last = ++clock;
        return it->second.a[((z % 64) * S + y % S) * S + x % S];
    }
    double sample(P p, P *grad = nullptr) {
        if (!inside(p))
            return NAN;
        int i = int(p[0]), j = int(p[1]), k = int(p[2]);
        double sum = 0;
        for (int x = 0; x < 2; x++)
            for (int y = 0; y < 2; y++)
                for (int z = 0; z < 2; z++) {
                    double a = x ? p[0] - i : 1 - (p[0] - i), b = y ? p[1] - j : 1 - (p[1] - j),
                           c = z ? p[2] - k : 1 - (p[2] - k);
                    double v = value(i + x, j + y, k + z);
                    sum += v * (a * b * c);
                    if (grad) {
                        (*grad)[0] += v * ((2 * x - 1) * b * c);
                        (*grad)[1] += v * (a * (2 * y - 1) * c);
                        (*grad)[2] += v * (a * b * (2 * z - 1));
                    }
                }
        return sum;
    }
};
P sub(P a, P b) {
    for (int k = 0; k < 3; k++)
        a[k] -= b[k];
    return a;
}
P cross(P a, P b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot(P a, P b) { return inner_product(a.begin(), a.end(), b.begin(), 0.); }
P grid(P p) { return {p[0] / 2, (p[1] - 480) / 2, p[2] / 2}; }
struct Row {
    P n{};
    double half = NAN, t80 = NAN, w = NAN;
};
void reference(const Ray &x, Row &r) {
    int dist = 100, l = -1, h = -1;
    bool tied = false;
    for (int i = 0; i < 31;) {
        if (x[i] < 80) {
            ++i;
            continue;
        }
        int j = i;
        while (i < 31 && x[i] >= 80)
            ++i;
        if (i - j < 3)
            continue;
        int d = abs(j + i - 31);
        if (d < dist) {
            l = j;
            h = i;
            dist = d;
            tied = false;
        } else if (d == dist)
            tied = true;
    }
    if (tied || dist > 6 || h - l > 14 || l < 3 || h > 29 || max(x[l - 2], x[h + 1]) >= 80)
        return;
    auto crossing = [&](int a, int b, double t) {
        return a + (t - x[a]) * (b - a) / (x[b] - x[a]) - 15;
    };
    auto edge = [&](int i, int s) -> double {
        double low = min(x[i - s], x[i - 2 * s]), high = max({x[i], x[i + s], x[i + 2 * s]});
        if (high - low < 35)
            return NAN;
        double t = (low + high) / 2;
        for (int j = -1; j < 3; j++) {
            int a = i + (j - 1) * s, b = a + s;
            if (x[a] < t && t <= x[b])
                return crossing(a, b, t);
        }
        return NAN;
    };
    double front = edge(l, 1), back = edge(h - 1, -1);
    if (back - front >= 2 && back - front <= 14) {
        r.half = front;
        r.t80 = crossing(l - 1, l, 80);
    }
}

static_assert(sizeof(Row) == 48 && sizeof(float) == 4);
using CTProfile = array<float, 31>;
using WProfile = array<float, 9>;
static_assert(sizeof(CTProfile) == 124 && sizeof(WProfile) == 36);

template <class T> void write_all(const string &file, const vector<T> &data) {
    FILE *f = fopen(file.c_str(), "wbx");
    check(f != nullptr, "cannot create " + file);
    const bool ok = fwrite(data.data(), sizeof(T), data.size(), f) == data.size();
    const bool closed = fclose(f) == 0;
    if (!ok || !closed) {
        fs::remove(file);
        throw runtime_error("write failed " + file);
    }
}
void trim(string_view &v) {
    while (!v.empty() && isspace(static_cast<unsigned char>(v.front())))
        v.remove_prefix(1);
}
template <class T> T number(string_view &v) {
    trim(v);
    T x;
    auto [e, ec] = from_chars(v.data(), v.data() + v.size(), x);
    if (ec != errc() || !isfinite(x))
        throw runtime_error("bad OBJ number");
    v.remove_prefix(static_cast<size_t>(e - v.data()));
    return x;
}
void slash(string_view &v) {
    if (!v.starts_with('/'))
        throw runtime_error("expected OBJ v/vt/vn");
    v.remove_prefix(1);
}
struct Mesh {
    vector<P> p;
    vector<UV> uv;
    vector<Face> tri;
    explicit Mesh(const fs::path &obj) {
        ifstream in(obj);
        check(in.good(), "cannot read OBJ");
        string line;
        size_t normal_count = 0;
        while (getline(in, line)) {
            string_view v = line;
            trim(v);
            if (v.empty() || v.front() == '#')
                continue;
            if (v.starts_with("v ") || v.starts_with("vn ")) {
                const bool normal = v[1] == 'n';
                v.remove_prefix(normal ? 3 : 2);
                P q{number<double>(v), number<double>(v), number<double>(v)};
                if (normal)
                    ++normal_count;
                else {
                    check(Grid<unsigned char, 64>::inside(q) && Grid<float, 128>::inside(grid(q)),
                          "outside PHerc1447 scan");
                    p.push_back(q);
                }
            } else if (v.starts_with("vt ")) {
                v.remove_prefix(3);
                uv.push_back({number<double>(v), number<double>(v)});
            } else if (v.starts_with("f ")) {
                v.remove_prefix(2);
                Face t;
                for (auto &i : t) {
                    int32_t j = number<int32_t>(v);
                    slash(v);
                    int32_t k = number<int32_t>(v);
                    slash(v);
                    int32_t l = number<int32_t>(v);
                    if (j <= 0 || k != j || l != j)
                        throw runtime_error("expected shared positive OBJ vertex and UV indices");
                    i = j - 1;
                }
                tri.push_back(t);
            } else
                throw runtime_error("unsupported OBJ record");
            trim(v);
            if (!v.empty())
                throw runtime_error("expected triangular OBJ with 3D vertices and 2D UV");
        }
        check(in.eof() && !tri.empty() && p.size() == normal_count && p.size() == uv.size(),
              "incomplete OBJ");
        for (const auto &t : tri)
            for (int j : t)
                if (size_t(j) >= p.size())
                    throw runtime_error("OBJ index outside vertex list");
    }
};
} // namespace

int main(int argc, char **argv) try {
    check(argc == 5, "usage: recto_scan INPUT.obj CT.zarr W.zarr OUTPUT_PREFIX");
    const std::string out = argv[4];
    for (const auto *suffix : {".pos", ".tri", ".uv", ".rays", ".ct", ".field"})
        check(!fs::exists(fs::symlink_status(out + suffix)), "output exists");
    Grid<unsigned char, 64> ct(argv[2], 300);
    Grid<float, 128> w(argv[3], 30);
    Mesh mesh(argv[1]);
    const auto &p = mesh.p;
    std::vector<Row> rows(p.size());
    // Accumulate by triangle corner first. Reversing these loops changes the
    // normalization at roundoff precision on the reference meshes.
    for (int j = 0; j < 3; j++)
        for (const auto &t : mesh.tri) {
            auto v = cross(sub(p[t[1]], p[t[0]]), sub(p[t[2]], p[t[0]]));
            for (int a = 0; a < 3; a++)
                rows[t[j]].n[a] += v[a];
        }
    std::map<std::array<int, 6>, std::vector<size_t>> buckets;
    for (size_t i = 0; i < p.size(); i++) {
        auto q = grid(p[i]);
        buckets[{int(q[2]) / 64, int(q[1]) / 128, int(q[0]) / 128, int(p[i][2]) / 64, int(p[i][1]) / 64,
                 int(p[i][0]) / 64}]
            .push_back(i);
    }
    std::vector<CTProfile> density(p.size());
    std::vector<WProfile> field(p.size());
    size_t visible = 0;
    for (auto &b : buckets)
        for (auto i : b.second) {
            Row &r = rows[i];
            Ray x;
            P grad{};
            r.w = w.sample(grid(p[i]), &grad);
            double len = std::sqrt(dot(r.n, r.n));
            if (!(std::isfinite(r.w) && len > 1e-12 && std::isfinite(len)))
                throw std::runtime_error("invalid normal or center field");
            if (dot(r.n, grad) < 0)
                len = -len;
            for (auto &a : r.n)
                a /= len;
            for (int j = -15; j <= 15; j++) {
                P q = p[i];
                for (int d = 0; d < 3; d++)
                    q[d] += j * r.n[d];
                x[j + 15] = ct.sample(q);
                if (!std::isfinite(x[j + 15]))
                    throw std::runtime_error("incomplete CT profile");
                density[i][j + 15] = float(x[j + 15]);
                if (std::abs(j) <= 4)
                    field[i][j + 4] = float(w.sample(grid(q)) - r.w);
            }
            reference(x, r);
            visible += std::isfinite(r.half);
        }
    write_all(out + ".pos", p);
    write_all(out + ".uv", mesh.uv);
    write_all(out + ".tri", mesh.tri);
    write_all(out + ".rays", rows);
    write_all(out + ".field", field);
    write_all(out + ".ct", density);
    std::cout << p.size() << " vertices, " << mesh.tri.size() << " faces, " << visible
              << " visible profiles\n";
} catch (const std::exception &e) {
    std::cerr << "recto_scan: " << e.what() << '\n';
    return 1;
}
