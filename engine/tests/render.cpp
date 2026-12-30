#include "wf/arrays.hpp"
#include "wf/json.hpp"
#include "wf/mesh.hpp"
#include "wf/render.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>
#include <zlib.h>

using namespace wf::flow;
namespace fs = std::filesystem;

namespace {
void check(bool condition) {
    if (!condition) throw std::runtime_error("native render check failed");
}

template <class F>
void reject(F call) {
    try {
        call();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("native render accepted invalid data");
}

std::string bytes(const Path& p) {
    std::ifstream input(p, std::ios::binary);
    check(static_cast<bool>(input));
    return {std::istreambuf_iterator<char>(input), {}};
}

void replace(const Path& p, const std::string& data) {
    std::ofstream output(p, std::ios::binary);
    output << data;
    output.close();
    check(static_cast<bool>(output));
}

// A separate tiny decoder for the texture and XYZ fixtures.
std::vector<float> tile(const Path& p, std::size_t index=0, std::size_t count=1) {
    auto b = bytes(p);
    check(b.size() > 148 && b.substr(0, 4) == std::string("II*\0", 4));
    std::vector<unsigned char> raw(256*256*4);
    uLong n = raw.size();
    std::size_t offset = 148;
    if (count>1) {
        check(index<count && b.size()>=148+8*count);
        offset=0;
        for (unsigned k=0;k<4;++k)
            offset |= std::size_t(static_cast<unsigned char>(b.at(148+4*index+k))) << (8*k);
    }
    check(offset<b.size());
    check(uncompress(raw.data(), &n, reinterpret_cast<const Bytef*>(b.data() + offset),
                     b.size() - offset) == Z_OK && n == raw.size());
    std::vector<float> values;
    for (std::size_t i = 0; i < n; i += 4) {
        auto bits = std::uint32_t(raw[i]) | (std::uint32_t(raw[i+1]) << 8)
                 | (std::uint32_t(raw[i+2]) << 16) | (std::uint32_t(raw[i+3]) << 24);
        values.push_back(std::bit_cast<float>(bits));
    }
    return values;
}

// VOL-080. Unit pitch is below one ULP at this offset. The local map is
// exactly (column, row, 2), so XYZ and the three CT planes need no tolerance.
void translated_uv(const Path& root) {
    Mesh mesh{{{0,0,2},{4,0,2},{4,4,2},{0,4,2}}, {{0,1,2},{0,2,3}}, {}};
    for (const auto& p : mesh.vertices) mesh.uv.push_back({0x1p53+p[0],-0x1p53+p[1]});
    Array owners;
    const auto grid = rasterize_faces(mesh,1,owners);
    Array ct{{5,5,5},{}};
    for (int z=0;z<5;++z) for (int y=0;y<5;++y) for (int x=0;x<5;++x)
        ct.data.push_back(100*z + 10*y + x);
    const auto out = root / "translated";
    export_tifxyz(out,grid,Geometry{},ct,{-1,0,1});
    const auto decoded = read_tifxyz(out);
    check(decoded.mask.shape == std::vector<std::size_t>{5,5});
    check(read_json(out / "meta.json").at("ct_pixels").dump() == "[25,25,25]");
    for (int i=0;i<3;++i) {
        const auto layer = tile(out / "layers" / ("000"+std::to_string(i)+".tif"));
        for (int y=0;y<5;++y) for (int x=0;x<5;++x) {
            const auto p = 5*y+x;
            check(decoded.mask.data.at(p)==1 && owners.data.at(p)==(y>x));
            check(decoded.xyz.data.at(3*p)==x && decoded.xyz.data.at(3*p+1)==y && decoded.xyz.data.at(3*p+2)==2);
            check(layer.at(256*y+x)==100*(i+1)+10*y+x);
        }
    }
}

void deep_stack(const Path& root) {
    // 64,225,280 samples. Cross the former stack limit and three batch boundaries.
    constexpr std::size_t side = 512, n = side*side, layers = 245;
    Grid g;
    g.xyz.shape = g.normals.shape = {side,side,3};
    g.mask.shape = {side,side};
    g.mask.data.assign(n,1);
    g.xyz.data.resize(n*3);
    g.normals.data.resize(n*3);
    for (std::size_t i=0;i<n;++i) {
        g.xyz.data[3*i] = double(i%side)/side;
        g.xyz.data[3*i+1] = double(i/side)/side;
        g.normals.data[3*i+2] = 1;
    }
    for (std::size_t i=65536;i<n;i+=65536) g.mask.data[i]=0;
    Array ct;
    ct.shape={2,2,2};
    ct.data={0,1,2,3,4,5,6,7};
    std::vector<double> offsets(layers);
    for (std::size_t k=0;k<layers;++k) offsets[k]=double(k)/layers;
    const auto out = root / "deep";
    export_tifxyz(out,g,Geometry{{0,0,0},{1,1,1}},ct,offsets);
    const auto meta=read_json(out / "meta.json");
    const auto& counts=meta.at("ct_pixels").array();
    check(counts.size()==layers);
    for (const auto& count:counts) check(count.size_value()==n-3);
    const auto last=tile(out/"layers/0244.tif",3,4);
    const double expected=3.0*(side-1)/side+4.0*(layers-1)/layers;
    check(last.back()==static_cast<float>(expected));
    g=Grid{};
    verify_tifxyz(out);
}

void run(const Path& root) {
    Geometry geometry{{10, 12, 14}, {2, 3, 4}};
    Array ct{{2, 3, 4}, {}};
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 4; ++x)
                ct.data.push_back(100*z + 10*y + x);
    Grid grid;
    grid.xyz = {{2,2,3}, {11,13.5,16, 13,13.5,16, 11,16.5,16, 0,0,0}};
    grid.normals = {{2,2,3}, {0,0,1, 0,0,1, 0,0,1, 0,0,0}};
    grid.mask = {{2,2}, {1,1,1,0}};
    auto out = root / "segment";
    const std::vector<double> offsets{-2,0,2,3};
    export_tifxyz(out, grid, geometry, ct, offsets);
    auto decoded = read_tifxyz(out);
    check(decoded.mask.data == grid.mask.data && std::isnan(decoded.xyz.data[9]));
    for (std::size_t i = 0; i < 9; ++i) {
        check(decoded.xyz.data[i] == grid.xyz.data[i]);
        check(decoded.normals.data[i] == grid.normals.data[i]);
    }
    auto metadata = read_json(out / "meta.json");
    check(metadata.at("voxel_um").number() == 2 && !metadata.at("physical_acceptance").boolean());
    check(metadata.at("ct_pixels").dump() == "[3,3,3,0]");
    check(tile(out / "x.tif")[0] == 0.5f && tile(out / "y.tif")[0] == 0.75f
          && tile(out / "z.tif")[0] == 1.0f);
    check(tile(out / "z.tif")[257] == -1 && tile(out / "z.tif")[258] == -1);
    auto middle = tile(out / "layers/0001.tif");
    check(middle[0] == 55.5f && middle[1] == 56.5f && middle[256] == 65.5f && std::isnan(middle[257]));
    check(tile(out / "layers/0000.tif")[0] == 5.5f && tile(out / "layers/0002.tif")[0] == 105.5f);
    check(std::isnan(tile(out / "layers/0003.tif")[0]));

    save_array(root / "volume.npy", ct);
    export_tifxyz(root / "crop", decoded, geometry, root / "volume.npy", offsets);
    verify_tifxyz(root / "crop");
    check(bytes(out / "VERIFIED.json") == bytes(root / "crop/VERIFIED.json"));

    // A crossing stencil touches both Zarr chunks. The publication must
    // match the resident result, and a missing chunk must not become zeros.
    const auto zarr = root / "ct.zarr";
    check(fs::create_directory(zarr));
    replace(zarr / ".zarray", R"({"zarr_format":2,"shape":[2,3,4],"chunks":[1,3,4],)"
            R"("dtype":"|u1","order":"C","compressor":null,"filters":null,"fill_value":0})");
    std::string raw;
    for (double value : ct.data) raw.push_back(static_cast<char>(value));
    replace(zarr / "0.0.0", raw.substr(0,12));
    replace(zarr / "1.0.0", raw.substr(12));
    export_tifxyz(root / "chunked", grid, geometry, zarr, offsets);
    check(bytes(out / "VERIFIED.json") == bytes(root / "chunked/VERIFIED.json"));
    fs::remove(zarr / "1.0.0");
    reject([&]{ export_tifxyz(root / "missing", grid, geometry, zarr, offsets); });
    check(!fs::exists(root / "missing/VERIFIED.json"));

    // Two tiles on a row, exercising offset tables, a partial tile and an
    // unobserved CT source corner. The geometry mask must not change.
    Grid wide;
    wide.xyz.shape = wide.normals.shape = {2, 257, 3};
    wide.mask.shape = {2,257};
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x <= 256; ++x) {
            wide.xyz.data.insert(wide.xyz.data.end(), {10+x/64., 12+3.*y, 14});
            wide.normals.data.insert(wide.normals.data.end(), {0,0,1});
            wide.mask.data.push_back(1);
        }
    }
    ct.data[0] = std::numeric_limits<double>::quiet_NaN();
    export_tifxyz(root / "wide", wide, geometry, ct, {0});
    auto recovered = read_tifxyz(root / "wide");
    check(recovered.xyz.data == wide.xyz.data && recovered.mask.data == wide.mask.data);
    check(read_json(root / "wide/meta.json").at("ct_pixels").array()[0].size_value() == 386);

    for (const char* name : {"x.tif", "layers/0000-mask.tif", "layers/0002.tif",
                             "normal-z.tif", "meta.json", "VERIFIED.json"}) {
        const auto original = bytes(out / name);
        auto changed = original;
        changed[changed.size()/2] ^= 1;
        replace(out / name, changed);
        reject([&]{ verify_tifxyz(out); });
        replace(out / name, original);
    }
    fs::create_symlink("mask.tif", out / "extra");
    reject([&]{ verify_tifxyz(out); });
    fs::remove(out / "extra");
    reject([&]{ export_tifxyz(out, grid, geometry, ct, offsets); });
    verify_tifxyz(out);
    reject([&]{ export_tifxyz(root / "empty", grid, geometry, ct, {}); });
    reject([&]{ export_tifxyz(root / "uncovered", grid, geometry, ct, {4}); });
    check(!fs::exists(root / "uncovered/VERIFIED.json"));
    grid.normals.data[2] = 2;
    reject([&]{ export_tifxyz(root / "invalid", grid, geometry, ct, offsets); });
    grid.normals.data[2] = 1;
    grid.mask.data[0] = 0.4;
    reject([&]{ export_tifxyz(root / "invalid", grid, geometry, ct, offsets); });
    grid.mask.data[0] = 1;
    ct.shape[0] = std::numeric_limits<std::size_t>::max();
    reject([&]{ export_tifxyz(root / "invalid", grid, geometry, ct, offsets); });
}
void render_clearance(const Path& root) {
    const Geometry geometry{{0,0,0},{1,1,1}};
    Array field{{4,4,4},{}};
    for (int z = 0; z < 4; ++z)
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 4; ++x) field.data.push_back(0.1 * x);
    const auto make = [] {
        Grid g{{{2,2,3},{}},{{2,2,3},{}},{{2,2},{1,1,1,1}}};
        for (int i = 0; i < 4; ++i) {
            g.xyz.data.insert(g.xyz.data.end(), {0.5 + i * 0.5, 1.5, 1.5});
            g.normals.data.insert(g.normals.data.end(), {1, 0, 0});
        }
        return g;
    };
    auto near = make();
    check(clear_render_offsets(near, field, {}, geometry, 1.0, {-2.0, 0.0, 2.0}, 0.5) == 0);
    check(near.mask.data == std::vector<double>{1, 1, 1, 1});
    auto far = make();
    check(clear_render_offsets(far, field, {}, geometry, 1.0, {-6.0, 6.0}, 0.5) == 4);
    check(far.mask.data == std::vector<double>{0, 0, 0, 0});
    auto outside = make();
    outside.xyz.data[0] = 40;
    check(clear_render_offsets(outside, field, {}, geometry, 1.0, {2.0}, 0.5) == 1 &&
          outside.mask.data[0] == 0 && outside.mask.data[1] == 1);
    auto flat = make();
    check(clear_render_offsets(flat, field, {}, geometry, 1.0, {0.0}, 0.5) == 0);
    reject([&] { auto g = make(); clear_render_offsets(g, field, {}, geometry, 1.0, {1.0}, 0.0); });
    reject([&] { auto g = make(); clear_render_offsets(g, field, {}, geometry, 0.0, {1.0}, 0.5); });

    // Streamed clearance parity across Z-slab boundaries, partial mask, and empty mask.
    Array sfield{{8,4,4},{}}, smask{{8,4,4}, std::vector<double>(128, 1.0)};
    for (int z = 0; z < 8; ++z)
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 4; ++x) sfield.data.push_back((z < 4 ? 0.4 : 0.1) * double(x));
    smask.data[std::size_t((5 * 4 + 0) * 4 + 1)] = 0.0;
    const auto fp = root / "clear_field.npy", mp = root / "clear_mask.npy";
    save_array(fp, sfield);
    save_array(mp, smask, "|b1");
    const Grid sgrid{
        {{2,2,3},{1.5,1.5,1.5, 1.5,2.5,5.5, 1.5,0.5,5.5, 40.0,1.5,5.5}},
        {{2,2,3},{1,0,0, 1,0,0, 1,0,0, 1,0,0}},
        {{2,2},{1,1,1,1}}
    };
    auto res_partial = sgrid, res_empty = sgrid;
    const auto c_partial = clear_render_offsets(res_partial, sfield, smask, geometry, 1.0, {-2.0, 2.0}, 0.5);
    const auto c_empty = clear_render_offsets(res_empty, sfield, {}, geometry, 1.0, {-2.0, 2.0}, 0.5);
    check(c_partial == 3 && res_partial.mask.data == std::vector<double>{0, 1, 0, 0});
    check(c_empty == 2 && res_empty.mask.data == std::vector<double>{0, 1, 1, 0});
    for (std::size_t slab : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
        auto st_partial = sgrid, st_empty = sgrid;
        check(clear_render_offsets(st_partial, fp, mp, geometry, 1.0, {-2.0, 2.0}, 0.5, slab) == c_partial);
        check(st_partial.mask.data == res_partial.mask.data);
        check(clear_render_offsets(st_empty, fp, Path{}, geometry, 1.0, {-2.0, 2.0}, 0.5, slab) == c_empty);
        check(st_empty.mask.data == res_empty.mask.data);
    }
    reject([&] { auto g = sgrid; clear_render_offsets(g, fp, mp, geometry, 1.0, {2.0}, 0.5, 0); });
}

void parallel_tiles(const Path& root) {
    // Exercise parallel plane(), decode(), receipt(), and batched CT sampling across
    // > 64 tiles (2 x 16500 -> 65 tiles, partial right edge, 2 tile batches) and > 1 sample batch.
    constexpr std::size_t H = 4, W = 16500, N = H * W;  // 66,000 px (> 65536 sample batch), 65 tiles
    Grid g;
    g.xyz.shape = g.normals.shape = {H, W, 3};
    g.mask.shape = {H, W};
    g.xyz.data.resize(3 * N, 0.0);
    g.normals.data.resize(3 * N, 0.0);
    g.mask.data.assign(N, 1.0);
    std::size_t expected_kept = 0;
    for (std::size_t r = 0; r < H; ++r) {
        for (std::size_t c = 0; c < W; ++c) {
            const std::size_t i = r * W + c;
            if ((c % 503 == 7) && r == 1) {
                g.mask.data[i] = 0.0;
                continue;
            }
            ++expected_kept;
            g.xyz.data[3 * i + 0] = 0.25 + 2.5 * (double(c) / double(W - 1));
            g.xyz.data[3 * i + 1] = 0.25 + 1.5 * (double(r) / double(H - 1));
            g.xyz.data[3 * i + 2] = 0.5;
            g.normals.data[3 * i + 2] = 1.0;
        }
    }
    Array ct{{2, 3, 4}, {}};
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 4; ++x) ct.data.push_back(100 * z + 10 * y + x);
    const Geometry geo{{0, 0, 0}, {1, 1, 1}};
    const auto out_mem = root / "parallel_mem";
    export_tifxyz(out_mem, g, geo, ct, {0.0, 0.25});
    const auto dec_mem = read_tifxyz(out_mem);
    check(dec_mem.mask.data == g.mask.data);
    const auto counts = read_json(out_mem / "meta.json").at("ct_pixels").array();
    check(counts.size() == 2 && counts[0].size_value() == expected_kept && counts[1].size_value() == expected_kept);

    // Zarr disk path with multiple chunks must produce bit-identical VERIFIED.json under parallel sampling.
    const auto zarr = root / "parallel_ct.zarr";
    check(fs::create_directory(zarr));
    replace(zarr / ".zarray", R"({"zarr_format":2,"shape":[2,3,4],"chunks":[1,3,2],)"
            R"("dtype":"|u1","order":"C","compressor":null,"filters":null,"fill_value":0})");
    for (int cz = 0; cz < 2; ++cz) {
        for (int cx = 0; cx < 2; ++cx) {
            std::string raw;
            for (int y = 0; y < 3; ++y)
                for (int lx = 0; lx < 2; ++lx)
                    raw.push_back(static_cast<char>(100 * cz + 10 * y + (cx * 2 + lx)));
            replace(zarr / (std::to_string(cz) + ".0." + std::to_string(cx)), raw);
        }
    }
    const auto out_zarr = root / "parallel_zarr";
    export_tifxyz(out_zarr, g, geo, zarr, {0.0, 0.25});
    verify_tifxyz(out_zarr);
    check(bytes(out_mem / "VERIFIED.json") == bytes(out_zarr / "VERIFIED.json"));

    // Corrupt a tile in the second batch (tile > 64) and verify parallel decode rejects it.
    const Path layer0 = out_zarr / "layers/0000.tif";
    const auto orig = bytes(layer0);
    auto bad = orig;
    bad[bad.size() - 8] ^= 0xFF;
    replace(layer0, bad);
    reject([&] { verify_tifxyz(out_zarr); });
    replace(layer0, orig);
    verify_tifxyz(out_zarr);

    // Fast zlib level 1 must decode identically to default level 6; invalid levels must be rejected.
    const auto out_fast = root / "parallel_fast_c1";
    export_tifxyz(out_fast, g, geo, zarr, {0.0, 0.25}, 1);
    const auto dec_fast = read_tifxyz(out_fast);
    check(dec_fast.mask.data == dec_mem.mask.data);
    for (std::size_t i = 0; i < dec_mem.xyz.data.size(); ++i) {
        if (std::isnan(dec_mem.xyz.data[i])) check(std::isnan(dec_fast.xyz.data[i]));
        else check(dec_fast.xyz.data[i] == dec_mem.xyz.data[i]);
    }
    reject([&] { export_tifxyz(root / "bad_c0", g, geo, zarr, {0.0}, 0); });
    reject([&] { export_tifxyz(root / "bad_c10", g, geo, zarr, {0.0}, 10); });
}

void parallel_determinism(const Path& root) {
    struct EnvGuard {
        std::string key;
        bool had_old = false;
        std::string old_val;
        explicit EnvGuard(const char* k, const char* v) : key(k) {
            if (const char* prev = std::getenv(k)) {
                had_old = true;
                old_val = prev;
            }
            if (v) ::setenv(k, v, 1);
            else ::unsetenv(k);
        }
        ~EnvGuard() {
            if (had_old) ::setenv(key.c_str(), old_val.c_str(), 1);
            else ::unsetenv(key.c_str());
        }
    };
    const Geometry geo{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
    Array ct{{8, 320, 320}, std::vector<double>(8 * 320 * 320, 100.0), "<f8"};
    for (std::size_t z = 0; z < 8; ++z)
        for (std::size_t y = 0; y < 320; ++y)
            for (std::size_t x = 0; x < 320; ++x)
                ct.data[(z * 320 + y) * 320 + x] = static_cast<double>((z * 17 + y * 3 + x) % 251);
    const std::size_t h = 280, w = 280;
    Grid g;
    g.xyz = {{h, w, 3}, std::vector<double>(h * w * 3, 0.0), "<f8"};
    g.normals = {{h, w, 3}, std::vector<double>(h * w * 3, 0.0), "<f8"};
    g.mask = {{h, w}, std::vector<double>(h * w, 1.0), "|b1"};
    for (std::size_t r = 0; r < h; ++r) {
        for (std::size_t c = 0; c < w; ++c) {
            const std::size_t i = r * w + c;
            g.xyz.data[3 * i + 0] = 10.0 + static_cast<double>(c);
            g.xyz.data[3 * i + 1] = 10.0 + static_cast<double>(r);
            g.xyz.data[3 * i + 2] = 3.5 + 0.01 * std::sin(0.05 * static_cast<double>(r + c));
            g.normals.data[3 * i + 2] = 1.0;
        }
    }
    const Path out1 = root / "det_t1";
    const Path out8 = root / "det_t8";
    {
        EnvGuard eg("WF_SURFACE_THREADS", "1");
        export_tifxyz(out1, g, geo, ct, {0.0});
        verify_tifxyz(out1);
    }
    {
        EnvGuard eg("WF_SURFACE_THREADS", "8");
        export_tifxyz(out8, g, geo, ct, {0.0});
        verify_tifxyz(out8);
    }
    check(bytes(out1 / "meta.json") == bytes(out8 / "meta.json"));
    check(bytes(out1 / "VERIFIED.json") == bytes(out8 / "VERIFIED.json"));
}
} // namespace

int main(int argc, char** argv) {
    try {
        auto root = argc >= 2 ? Path(argv[argc-1])
                              : fs::temp_directory_path() / ("wf-render-" + std::to_string(::getpid()));
        check(fs::create_directory(root));
        if (argc==3 && std::string(argv[1])=="--deep") deep_stack(root);
        else {
            translated_uv(root);
            render_clearance(root);
            parallel_tiles(root);
            parallel_determinism(root);
            run(root);
        }
        if (argc != 2) fs::remove_all(root);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
