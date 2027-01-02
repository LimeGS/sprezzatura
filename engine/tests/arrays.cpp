#include "wf/arrays.hpp"
#include "../src/workflow/arrays_detail.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <zlib.h>

namespace {
using namespace wf::flow;
using Dims = std::vector<std::size_t>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Fn> void reject(Fn attempt, const char* message) {
    try { attempt(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

struct Directory {
    Path root;
    Directory() {
        auto pattern = (std::filesystem::temp_directory_path() / "wf-arrays-XXXXXX").string();
        check(::mkdtemp(pattern.data()) != nullptr, "mkdtemp");
        root = pattern;
    }
    ~Directory() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }
};

void write_bytes(const Path& path, const std::string& bytes) {
    std::ofstream stream(path, std::ios::binary);
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    stream.close();
    check(stream.good(), "fixture write failed");
}

std::string little(std::uint64_t value, std::size_t n) {
    std::string bytes;
    for (std::size_t i = 0; i < n; ++i) bytes += static_cast<char>(value >> (8 * i));
    return bytes;
}

std::string header(std::string fields) {
    fields.append(64 - (11 + fields.size()) % 64, ' ');
    fields += '\n';
    return "\x93NUMPY" + little(1, 2) + little(fields.size(), 2) + fields;
}

void test_npy(const Path& root) {
    const Array a{{2,2,3}, {0,1,2,3,4,5,6,7,8,9,10,11}};
    for (const auto& dtype : {"<f8", "<f4", "|i1", "|u1", "<i2", "<u2", "<i4", "<u4", "<i8", "<u8"}) {
        auto path = root / (std::string(dtype) + ".npy");
        save_array(path, a, dtype);
        ArrayReader reader(path);
        check(reader.shape() == a.shape && reader.chunks().empty(), "source shape");
        check(reader.crop({1,0,0},{2,1,1}).data == std::vector<double>{6}, "reader NPY crop");
        const auto b = load_array(path);
        check(b.dtype == dtype && b.data == a.data && b.shape == a.shape, "numeric roundtrip");
        const auto crop = load_crop(path, {0,1,1}, {2,2,3});
        check(crop.data == std::vector<double>{4,5,10,11} && crop.shape == Dims{2,1,2}, "crop");
        reject([&]{ save_array(path, Array{{1},{3}}); }, "replaced existing array");
        reject([&]{ load_crop(path, {0,0,0}, {2,2,4}); }, "read beyond edge");
    }
    const auto temp = root / "temporary";
    reject([&]{ save_array(temp, Array{{1}, {1.2}}, "|u1"); }, "rounded integral output");
    reject([&]{ save_array(temp, Array{{1}, {-1}}, "<u4"); }, "negative unsigned output");
    reject([&]{ save_array(temp, Array{{1}, {2}}, "|b1"); }, "invalid mask written");
    reject([&]{ save_array(temp, Array{{2}, {1}}); }, "short output");
    check(!std::filesystem::exists(temp), "partial output published");
    save_array(temp, Array{{2}, {1,0}}, "|b1");
    check(load_array(temp).data == std::vector<double>{1,0}, "mask");
    save_array(root / "empty", Array{{0,3}, {}});
    check(load_array(root / "empty").shape == Dims{0,3}, "empty matrix");
    save_array(root / "scalar", Array{{}, {-0.0}});
    check(std::signbit(load_array(root / "scalar").data.at(0)), "negative zero");

    const auto f = root / "external";
    const auto matrix = header("{'shape': (2,2), 'descr': '>u2', 'fortran_order': True}");
    const auto body = little(256,2) + little(3*256,2) + little(2*256,2) + little(4*256,2);
    write_bytes(f, matrix + body);
    check(load_array(f).data == std::vector<double>{1,2,3,4}, "column-major big endian");
    write_bytes(f, header("{'shape': (3,), 'descr': '<f2', 'fortran_order': False}")
                 + little(0x3c00,2) + little(1,2) + little(0xfc00,2));
    check(load_array(f).data == std::vector<double>{1,std::ldexp(1.,-24),-INFINITY}, "float16");
    for (const auto& bad : {
            matrix + body + "!", matrix + body.substr(1),
            header("{'descr': '|O', 'shape': (), 'fortran_order': False}"),
            header("{'descr': '<i8', 'shape': (), 'fortran_order': False}") + little((1ULL<<53)+1,8),
            header("{'descr': '<f8', 'descr': '|i1', 'shape': (0,)}"),
            header("{'descr': '<f8', 'shape': (9223372036854775808,4), 'fortran_order': False}")
        }) {
        write_bytes(f, bad);
        reject([&]{ load_array(f); }, "malformed NPY accepted");
    }
}

std::string compress(const std::string& bytes, int window) {
    z_stream s{};
    check(deflateInit2(&s, 1, Z_DEFLATED, window, 8, Z_DEFAULT_STRATEGY) == Z_OK, "deflate init");
    std::string data(compressBound(bytes.size()) + 32, '\0');
    s.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(bytes.data()));
    s.avail_in = static_cast<uInt>(bytes.size());
    s.next_out = reinterpret_cast<Bytef*>(data.data());
    s.avail_out = static_cast<uInt>(data.size());
    const auto rc = deflate(&s, Z_FINISH);
    data.resize(s.total_out);
    deflateEnd(&s);
    check(rc == Z_STREAM_END, "deflate");
    return data;
}

std::string archive(const std::string& bytes, bool compressed, const std::string& name) {
    const auto payload = compressed ? compress(bytes, -MAX_WBITS) : bytes;
    const auto crc = crc32(0, reinterpret_cast<const Bytef*>(bytes.data()), static_cast<uInt>(bytes.size()));
    const auto base = little(20,2) + little(0,2) + little(compressed ? 8 : 0,2) + little(0,4)
                    + little(crc,4);
    const auto local = little(0x04034b50,4) + base + little(0xffffffff,4) + little(0xffffffff,4)
                     + little(name.size(),2) + little(20,2) + name + little(1,2) + little(16,2)
                     + little(bytes.size(),8) + little(payload.size(),8) + payload;
    const auto central = little(0x02014b50,4) + little(20,2) + base + little(payload.size(),4)
                       + little(bytes.size(),4) + little(name.size(),2) + std::string(16,0) + name;
    return local + central + little(0x06054b50,4) + little(0,4) + little(1,2) + little(1,2)
         + little(central.size(),4) + little(local.size(),4) + little(0,2);
}

void test_npz(const Path& root) {
    const auto file = root / "stencils.npz";
    const auto data = header("{'shape': (2,), 'descr': '<i8', 'fortran_order': False}")
                    + little(17,8) + little(0xffffffffffffffffULL,8);
    for (bool compressed : {true,false}) {
        auto zip = archive(data, compressed, "nodes.npy");
        write_bytes(file, zip);
        check(npz_keys(file) == std::vector<std::string>{"nodes"}, "keys");
        check(load_npz(file, "nodes").data == std::vector<double>{17,-1}, "NPZ values");
        reject([&]{ load_npz(file, "other"); }, "unknown key");
        zip[65] ^= 0x40;
        write_bytes(file, zip);
        reject([&]{ load_npz(file, "nodes"); }, "corrupt member");
    }
    write_bytes(file, archive(data, false, "../nodes.npy"));
    reject([&]{ npz_keys(file); }, "nonflat path");
    write_bytes(file, archive(data, true, "nodes.npy") + "trailing");
    reject([&]{ npz_keys(file); }, "trailing bytes");
}

void test_zarr(const Path& root) {
    auto folder = root / "test.zarr";
    std::filesystem::create_directory(folder);
    for (auto window : {MAX_WBITS, MAX_WBITS + 16, 0}) {
        const std::string codec = !window ? "null" : window == MAX_WBITS ?
            R"({"id":"zlib"})" : R"({"id":"gzip"})";
        const std::string meta = R"({"zarr_format":2,"shape":[2,2,3],"chunks":[2,2,2],)"
            R"("dtype":"|u1","order":"C","filters":null,"fill_value":0,"compressor":)" + codec + "}";
        write_bytes(folder / ".zarray", meta);
        const auto first = folder / "0.0.0", last = folder / "0.0.1";
        const auto encode = [&](const std::string& s){ return window ? compress(s, window) : s; };
        write_bytes(first, encode(std::string{"\0\1\3\4\6\7\11\12",8}));
        const auto tail = encode(std::string{"\2\0\5\0\10\0\13\0",8});
        write_bytes(last, tail);
        {
            ArrayReader reader(folder);
            check(reader.shape() == Dims{2,2,3} && reader.chunks() == Dims{2,2,2}, "Zarr layout");
            for (int i = 0; i < 2; ++i)
                check(reader.crop({0,0,2},{1,1,3}).data == std::vector<double>{2}, "cached Zarr crop");
        }
        check(array_shape(folder) == Dims{2,2,3}, "Zarr shape");
        check(load_array(folder).data == std::vector<double>{0,1,2,3,4,5,6,7,8,9,10,11}, "Zarr");
        check(load_crop(folder,{1,0,1},{2,2,3}).data == std::vector<double>{7,8,10,11}, "Zarr crop");
        write_bytes(last, tail + "!");
        reject([&]{ load_array(folder); }, "excess chunk data");
        std::filesystem::remove(last);
        reject([&]{ load_array(folder); }, "missing chunk");
        check(load_crop(folder,{0,0,0},{1,1,1}).data == std::vector<double>{0}, "partial volume");
    }
}

void test_zarr_v3(const Path& root) {
    const auto folder = root / "v3.zarr";
    std::filesystem::create_directories(folder / "c/0/0");
    const auto meta = folder / "zarr.json", chunk = folder / "c/0/0/0";
    const std::string begin = R"({"zarr_format":3,"node_type":"array","shape":[1,1,11],)"
        R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,1,9]}},)"
        R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
        R"("data_type":"uint8","fill_value":0,"codecs":[)";
    const auto valid = begin + R"({"name":"bytes"},{"name":"crc32c"}]})";
    write_bytes(meta, valid);
    // The standard CRC32C check vector with a little-endian trailer.
    const std::string encoded = "123456789\x83\x92\x06\xe3";
    write_bytes(chunk, encoded);
    write_bytes(folder / "c/0/0/1", encoded);
    check(array_shape(folder) == Dims{1,1,11}, "Zarr v3 extent");
    check(load_crop(folder,{0,0,7},{1,1,11}).data == std::vector<double>{56,57,49,50},
          "Zarr v3 CRC32C edge crop");
    std::filesystem::remove(folder / "c/0/0/1");
    std::vector<unsigned char> bytes(4, 255);
    ArrayReader reader(folder);
    reader.bytes({0,0,7},{1,1,11},bytes.data());
    check(bytes == std::vector<unsigned char>{56,57,0,0} && reader.absent_chunk_reads() == 1,
          "sparse Zarr v3 byte crop");
    reject([&]{ load_array(folder); }, "missing Zarr v3 numeric chunk");
    for (const auto& bad : {encoded.substr(0,4), encoded + "!", "x" + encoded.substr(1)}) {
        write_bytes(chunk, bad);
        reject([&]{ load_crop(folder,{0,0,1},{1,1,3}); }, "bad Zarr v3 checksum");
    }
    for (const auto* bad : {R"({"name":"sharding_indexed"})", R"({"name":"zstd"})",
                            R"({"name":"bytes","configuration":{"endian":"other"}})",
                            R"({"name":"bytes"},{"name":"crc32c"},{"name":"gzip"})",
                            R"({"name":"bytes"},{"name":"shuffle"})",
                            R"({"name":"bytes"},{"name":"blosc","configuration":{"typesize":0}})",
                            R"({"name":"bytes"},{"name":"gzip"},{"name":"zstd"})"}) {
        write_bytes(meta, begin + bad + "]}");
        reject([&]{ array_shape(folder); }, "unsupported Zarr v3 codec");
    }
    for (const auto* extra : {R"("storage_transformers":[{}])", R"("dimension_names":["x"])",
                              R"("required_extension":true)"}) {
        write_bytes(meta, valid.substr(0,valid.size()-1) + "," + extra + "}");
        reject([&]{ array_shape(folder); }, "unsupported Zarr v3 metadata");
    }
    write_bytes(meta, valid);
    write_bytes(folder / ".zarray", "{}");
    reject([&]{ array_shape(folder); }, "ambiguous Zarr metadata");
    std::filesystem::remove(folder / ".zarray");
    write_bytes(chunk, encoded);
    std::filesystem::rename(folder / "c", folder / "old");
    std::filesystem::create_directory_symlink("absent", folder / "c");
    reject([&]{ reader.bytes({0,0,7},{1,1,11},bytes.data()); }, "linked chunk prefix");
    std::filesystem::remove(folder / "c");
    write_bytes(folder / "c", "not a directory");
    reject([&]{ reader.bytes({0,0,7},{1,1,11},bytes.data()); }, "file in chunk prefix");
    std::filesystem::remove(folder / "c");
    std::filesystem::create_directory(folder / "c");
    write_bytes(folder / "c/0", "not a directory");
    reject([&]{ reader.bytes({0,0,7},{1,1,11},bytes.data()); }, "file in chunk key");
    std::filesystem::remove(folder / "c/0");
    std::filesystem::create_directory_symlink("../old/0", folder / "c/0");
    reject([&]{ reader.bytes({0,0,7},{1,1,11},bytes.data()); }, "linked intermediate chunk directory");
    std::filesystem::remove(folder / "c/0");
    reader.bytes({0,0,7},{1,1,11},bytes.data());
    check(bytes == std::vector<unsigned char>(4,0) && reader.absent_chunk_reads() == 3,
          "only absent chunk keys qualify for sparse byte fill");
    auto nonzero = valid;
    nonzero.at(nonzero.find('0', nonzero.find("fill_value"))) = '1';
    write_bytes(meta, nonzero);
    ArrayReader strict(folder);
    reject([&]{ strict.bytes({0,0,7},{1,1,11},bytes.data()); }, "nonzero missing v3 chunk");
}

void test_zarr_transpose(const Path& root) {
    const auto folder = root / "transpose.zarr";
    std::filesystem::create_directory(folder);
    const auto meta = folder / "zarr.json";
    const std::string begin = R"({"zarr_format":3,"node_type":"array","shape":[2,2,3],)"
        R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2,3]}},)"
        R"("chunk_key_encoding":{"name":"v2"},"data_type":"uint8","fill_value":0,)"
        R"("codecs":[{"name":"transpose","configuration":{"order":)";
    const std::string end = R"(}},{"name":"bytes"}]})";
    write_bytes(meta, begin + "[1,2,0]" + end);
    write_bytes(folder / "0.0.0", std::string{"\0\6\1\7\2\10\3\11\4\12\5\13",12});
    ArrayReader reader(folder);
    check(reader.crop({1,0,1},{2,2,3}).data == std::vector<double>{7,8,10,11},
          "transposed numeric crop");
    std::vector<unsigned char> bytes(4);
    reader.bytes({1,0,1},{2,2,3},bytes.data());
    check(bytes == std::vector<unsigned char>{7,8,10,11}, "transposed CT crop");
    for (const auto* bad : {"[0,1]", "[0,0,2]", "[1,0,3]", "[1,-1,2]"}) {
        write_bytes(meta, begin + bad + end);
        reject([&]{ array_shape(folder); }, "invalid Zarr v3 transpose order");
    }
}

void test_zarr_filters(const Path& root) {
    const auto folder = root / "filtered.zarr";
    std::filesystem::create_directory(folder);
    const auto meta = folder / ".zarray", chunk = folder / "0.0.0";
    // Frozen numcodecs 0.17.1 Delta + Shuffle + Zlib bytes for the CLI's
    // test_checked_native_snapshot_preserves_filtered_layout (ZYX = 2x3x4).
    const std::string prefix = R"({"zarr_format":2,"shape":[2,3,4],"chunks":[2,3,4],)"
        R"("dtype":">u2","compressor":{"id":"zlib","level":1},"order":)";
    const std::string filters = R"("filters":[{"id":"delta","dtype":">u2","astype":">u2"},)"
        R"({"id":"shuffle","elementsize":2}]})";
    for (bool column_major : {false, true}) {
        write_bytes(meta, prefix + (column_major ? R"("F",)" : R"("C",)") + filters);
        write_bytes(chunk, column_major
            ? std::string{"\x78\x01\x63\x60\xf8\x8f\x15\x32\xf0\xfc\x00\xc2\xb7\x18\x24\x00\x0f\xd6\x16\x0d", 20}
            : std::string{"\x78\x01\x63\x60\xc0\x01\x18\xb1\x03\x00\x01\x44\x00\x18", 14});
        const auto crop = load_crop(folder, {0,1,1}, {2,3,4});
        check(crop.data == std::vector<double>{5,6,7,9,10,11,17,18,19,21,22,23}, "filtered Zarr crop");
    }
    for (const auto* bad : {R"({"id":"shuffle","elementsize":0})", R"({"id":"shuffle","elementsize":5})",
                            R"({"id":"delta","dtype":"<u2"})", R"({"id":"delta","dtype":">u2","astype":"|u1"})",
                            R"({"id":"quantize"})", R"({"id":"shuffle","unknown":1})"}) {
        write_bytes(meta, prefix + R"("C","filters":[)" + bad + "]}");
        reject([&]{ array_shape(folder); }, "unsupported Zarr filter metadata");
    }
    // Each padded chunk starts a new delta stream. The 0xff delta wraps modulo 256.
    const std::string byte_meta = R"({"zarr_format":2,"shape":[1,1,5],"chunks":[1,1,3],"dtype":"|u1","order":"C",)"
        R"("filters":[{"id":"delta","dtype":"|u1"}],"compressor":null)";
    write_bytes(meta, byte_meta + R"(,"fill_value":0})");
    write_bytes(chunk, std::string{"\x01\xff\x09", 3});
    write_bytes(folder / "0.0.1", std::string{"\xff\x02\xff", 3});
    std::vector<unsigned char> bytes(4);
    ArrayReader(folder).bytes({0,0,1}, {1,1,5}, bytes.data());
    check(bytes == std::vector<unsigned char>{0,9,255,1}, "byte crop across delta chunks");

    std::filesystem::remove(folder / "0.0.1");
    for (const auto* fill : {"", R"(,"fill_value":0)", R"(,"fill_value":null)"}) {
        write_bytes(meta, byte_meta + fill + "}");
        ArrayReader reader(folder);
        reject([&]{ reader.crop({0,0,1}, {1,1,5}); }, "missing numeric chunk");
        bytes.assign(4, 255);
        reader.bytes({0,0,1}, {1,1,5}, bytes.data());
        check(bytes == std::vector<unsigned char>{0,9,0,0} && reader.absent_chunk_reads() == 1,
              "missing byte chunk with zero fill");
    }
    write_bytes(meta, byte_meta + R"(,"fill_value":1})");
    reject([&]{ ArrayReader(folder).bytes({0,0,1}, {1,1,5}, bytes.data()); }, "nonzero missing chunk");
}
} // namespace

// The resident limit follows usable memory between two fixed bounds.
void test_resident_limit() {
    using arrays::resident_values;
    const std::size_t floor = arrays::max_values, ceiling = arrays::resident_ceiling, gib = std::size_t{1} << 30;
    check(floor == 67108864 && ceiling == 4294967296, "resident bounds changed");
    check(resident_values(0, nullptr) == floor && resident_values(gib, "") == floor, "small machine below the floor");
    check(resident_values(16 * gib, nullptr) == 536870912, "quarter of 16 GiB");
    check(resident_values(128 * gib - 1, nullptr) == 4294967295, "rounding below the ceiling");
    check(resident_values(1024 * gib, nullptr) == ceiling, "large machine above the ceiling");
    check(resident_values(0, "67108864") == floor && resident_values(0, "4294967296") == ceiling
          && resident_values(1024 * gib, "100000000") == 100000000, "explicit count ignored");
    for (const char* bad : {"67108863", "4294967297", "067108864", "1e9", " 100000000", "100000000 ", "-1", "x"})
        reject([&] { (void)resident_values(16 * gib, bad); }, "invalid explicit count accepted");
    check(arrays::resident_values() >= floor && arrays::resident_values() <= ceiling
          && arrays::resident_values() == arrays::resident_values(), "process limit outside bounds");
    // A shape one value above the limit fails before any allocation.
    const Dims wide{arrays::resident_values() / 2 + 1, 2};
    reject([&] { (void)arrays::product(wide, arrays::resident_values()); }, "oversized shape accepted");
}

void test_zarr_parallel_multichunk(const Path& root) {
    // Exercise parallel multi-chunk zarr_read (>= 65536 values, 8 chunks), unaligned sub-crop,
    // confirmed sparse .absent/ chunk fill, ArrayReader multi-chunk LRU, and Zarr v3 transpose+CRC32C.
    const auto folder = root / "parallel_v2.zarr";
    std::filesystem::create_directory(folder);
    const std::string meta = R"({"zarr_format":2,"shape":[4,128,128],"chunks":[2,64,64],)"
        R"("dtype":"|u1","order":"C","filters":null,"fill_value":42,"compressor":{"id":"zlib"}})";
    write_bytes(folder / ".zarray", meta);
    std::vector<unsigned char> expected(4 * 128 * 128, 0);
    for (std::size_t cz = 0; cz < 2; ++cz) {
        for (std::size_t cy = 0; cy < 2; ++cy) {
            for (std::size_t cx = 0; cx < 2; ++cx) {
                std::string chunk_raw(2 * 64 * 64, '\0');
                for (std::size_t lz = 0; lz < 2; ++lz) {
                    for (std::size_t ly = 0; ly < 64; ++ly) {
                        for (std::size_t lx = 0; lx < 64; ++lx) {
                            const std::size_t z = cz * 2 + lz;
                            const std::size_t y = cy * 64 + ly;
                            const std::size_t x = cx * 64 + lx;
                            const unsigned char val = static_cast<unsigned char>((z * 37 + y * 3 + x) & 255);
                            chunk_raw[(lz * 64 + ly) * 64 + lx] = static_cast<char>(val);
                            expected[(z * 128 + y) * 128 + x] = val;
                        }
                    }
                }
                const std::string key = std::to_string(cz) + "." + std::to_string(cy) + "." + std::to_string(cx);
                write_bytes(folder / key, compress(chunk_raw, MAX_WBITS));
            }
        }
    }
    const auto loaded = load_array(folder);
    check(loaded.shape == Dims{4, 128, 128} && loaded.data.size() == expected.size(),
          "parallel Zarr shape");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        check(loaded.data[i] == static_cast<double>(expected[i]), "parallel zarr_read value mismatch");
    }
    // Unaligned multi-chunk sub-crop via ArrayReader + LRU single-chunk hit check across multiple chunks.
    {
        ArrayReader rdr(folder);
        const auto sub = rdr.crop({1, 30, 30}, {4, 120, 120});
        check(sub.shape == Dims{3, 90, 90}, "unaligned parallel Zarr sub-crop shape");
        for (std::size_t z = 1; z < 4; ++z)
            for (std::size_t y = 30; y < 120; ++y)
                for (std::size_t x = 30; x < 120; ++x)
                    check(sub.data[((z - 1) * 90 + (y - 30)) * 90 + (x - 30)] ==
                              static_cast<double>(expected[(z * 128 + y) * 128 + x]),
                          "unaligned parallel Zarr sub-crop value mismatch");
        // Repeated alternating single-chunk reads verify LRU holds multiple chunks simultaneously.
        for (int rep = 0; rep < 3; ++rep) {
            check(rdr.crop({0, 0, 0}, {1, 1, 1}).data[0] == static_cast<double>(expected[0]), "LRU hit c0");
            check(rdr.crop({2, 64, 64}, {3, 65, 65}).data[0] ==
                      static_cast<double>(expected[(2 * 128 + 64) * 128 + 64]), "LRU hit c7");
        }
    }
    // Confirmed sparse .absent/ chunk with non-zero numeric fill_value under parallel zarr_read + zarr_bytes.
    std::filesystem::remove(folder / "1.1.1");
    reject([&]{ (void)load_array(folder); }, "unconfirmed missing chunk must fail parallel zarr_read");
    std::filesystem::create_directories(folder / ".absent");
    write_bytes(folder / ".absent/1.1.1", "");
    for (std::size_t z = 2; z < 4; ++z)
        for (std::size_t y = 64; y < 128; ++y)
            for (std::size_t x = 64; x < 128; ++x)
                expected[(z * 128 + y) * 128 + x] = 42;
    const auto sparse_loaded = load_array(folder);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        check(sparse_loaded.data[i] == static_cast<double>(expected[i]),
              "parallel zarr_read confirmed .absent fill mismatch");
    }
    std::vector<unsigned char> got(expected.size(), 255);
    ArrayReader reader(folder);
    reader.bytes({0, 0, 0}, {4, 128, 128}, got.data());
    check(got == expected && reader.absent_chunk_reads() == 1,
          "zarr_bytes confirmed .absent fill or absent count mismatch");

    // Multi-chunk Zarr v3 with transpose codec (order [2,1,0]) + zlib/gzip under parallel zarr_read.
    const auto v3 = root / "parallel_v3.zarr";
    std::filesystem::create_directories(v3 / "c/0/0");
    std::filesystem::create_directories(v3 / "c/0/1");
    std::filesystem::create_directories(v3 / "c/1/0");
    std::filesystem::create_directories(v3 / "c/1/1");
    write_bytes(v3 / "zarr.json",
        R"({"zarr_format":3,"node_type":"array","shape":[4,128,128],)"
        R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,64,64]}},)"
        R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
        R"("data_type":"uint8","fill_value":0,"codecs":[)"
        R"({"name":"transpose","configuration":{"order":[2,1,0]}},)"
        R"({"name":"bytes"},{"name":"gzip","configuration":{"level":1}}]})");
    std::vector<unsigned char> v3_exp(4 * 128 * 128, 0);
    for (std::size_t cz = 0; cz < 2; ++cz) {
        for (std::size_t cy = 0; cy < 2; ++cy) {
            for (std::size_t cx = 0; cx < 2; ++cx) {
                std::string raw(2 * 64 * 64, '\0');
                for (std::size_t lz = 0; lz < 2; ++lz)
                    for (std::size_t ly = 0; ly < 64; ++ly)
                        for (std::size_t lx = 0; lx < 64; ++lx) {
                            const unsigned char val = static_cast<unsigned char>((cz * 71 + cy * 19 + cx * 7 + lz + ly + lx) & 255);
                            // order [2,1,0] stores [lx, ly, lz] in C-order
                            raw[(lx * 64 + ly) * 2 + lz] = static_cast<char>(val);
                            v3_exp[((cz * 2 + lz) * 128 + (cy * 64 + ly)) * 128 + (cx * 64 + lx)] = val;
                        }
                const auto p = v3 / "c" / std::to_string(cz) / std::to_string(cy) / std::to_string(cx);
                write_bytes(p, compress(raw, MAX_WBITS + 16));
            }
        }
    }
    const auto v3_got = load_array(v3);
    check(v3_got.shape == Dims{4, 128, 128}, "parallel Zarr v3 shape");
    for (std::size_t i = 0; i < v3_exp.size(); ++i) {
        check(v3_got.data[i] == static_cast<double>(v3_exp[i]), "parallel Zarr v3 transpose value mismatch");
    }
    {
        ArrayReader v3_reader(v3);
        check(v3_reader.is_c_order_u8_3d(), "Zarr v3 uint8 should satisfy is_c_order_u8_3d");
        std::vector<unsigned char> v3_bytes(v3_exp.size(), 0);
        v3_reader.bytes({0, 0, 0}, {4, 128, 128}, v3_bytes.data());
        check(v3_bytes == v3_exp, "parallel zarr_bytes Zarr v3 transpose mismatch");
    }
}

void test_zarr_bytes_cached_parallel(const Path& root) {
    // 1. Predicate checks for is_c_order_u8_3d() across NPY, Fortran-order, non-u8, and rank-2 Zarr.
    {
        const auto npy_path = root / "pred_u8.npy";
        save_array(npy_path, Array{{2, 2, 2}, {0, 1, 2, 3, 4, 5, 6, 7}}, "|u1");
        check(!ArrayReader(npy_path).is_c_order_u8_3d(), "NPY must not satisfy is_c_order_u8_3d");

        const auto f_dir = root / "pred_fortran.zarr";
        std::filesystem::create_directory(f_dir);
        write_bytes(f_dir / ".zarray",
            R"({"zarr_format":2,"shape":[2,2,2],"chunks":[2,2,2],"dtype":"|u1","order":"F","filters":null,"fill_value":0,"compressor":null})");
        write_bytes(f_dir / "0.0.0", std::string(8, '\0'));
        check(!ArrayReader(f_dir).is_c_order_u8_3d(), "Fortran-order Zarr must not satisfy is_c_order_u8_3d");

        const auto u16_dir = root / "pred_u16.zarr";
        std::filesystem::create_directory(u16_dir);
        write_bytes(u16_dir / ".zarray",
            R"({"zarr_format":2,"shape":[2,2,2],"chunks":[2,2,2],"dtype":"<u2","order":"C","filters":null,"fill_value":0,"compressor":null})");
        write_bytes(u16_dir / "0.0.0", std::string(16, '\0'));
        check(!ArrayReader(u16_dir).is_c_order_u8_3d(), "uint16 Zarr must not satisfy is_c_order_u8_3d");

        const auto r2_dir = root / "pred_rank2.zarr";
        std::filesystem::create_directory(r2_dir);
        write_bytes(r2_dir / ".zarray",
            R"({"zarr_format":2,"shape":[4,4],"chunks":[2,2],"dtype":"|u1","order":"C","filters":null,"fill_value":0,"compressor":null})");
        check(!ArrayReader(r2_dir).is_c_order_u8_3d(), "rank-2 Zarr must not satisfy is_c_order_u8_3d");

        const auto bad_fill_dir = root / "pred_bad_fill.zarr";
        std::filesystem::create_directory(bad_fill_dir);
        write_bytes(bad_fill_dir / ".zarray",
            R"({"zarr_format":2,"shape":[2,2,2],"chunks":[2,2,2],"dtype":"|u1","order":"C","filters":null,"fill_value":-1.25,"compressor":null})");
        check(!ArrayReader(bad_fill_dir).is_c_order_u8_3d(),
              "Zarr with non-uint8 fill_value must not satisfy is_c_order_u8_3d");
    }

    // 2. Multi-chunk C-order uint8 Zarr volume (8x128x128, 16 chunks of 2x64x64).
    const auto vol = root / "cached_parallel_u8.zarr";
    std::filesystem::create_directory(vol);
    const std::string meta_zero =
        R"({"zarr_format":2,"shape":[8,128,128],"chunks":[2,64,64],)"
        R"("dtype":"|u1","order":"C","filters":null,"fill_value":0,"compressor":{"id":"zlib"}})";
    write_bytes(vol / ".zarray", meta_zero);
    std::vector<unsigned char> expected(8 * 128 * 128, 0);
    for (std::size_t cz = 0; cz < 4; ++cz) {
        for (std::size_t cy = 0; cy < 2; ++cy) {
            for (std::size_t cx = 0; cx < 2; ++cx) {
                std::string raw(2 * 64 * 64, '\0');
                for (std::size_t lz = 0; lz < 2; ++lz) {
                    for (std::size_t ly = 0; ly < 64; ++ly) {
                        for (std::size_t lx = 0; lx < 64; ++lx) {
                            const std::size_t z = cz * 2 + lz;
                            const std::size_t y = cy * 64 + ly;
                            const std::size_t x = cx * 64 + lx;
                            const unsigned char val =
                                static_cast<unsigned char>((z * 53 + y * 11 + x * 3 + 7) & 255);
                            raw[(lz * 64 + ly) * 64 + lx] = static_cast<char>(val);
                            expected[(z * 128 + y) * 128 + x] = val;
                        }
                    }
                }
                const std::string key = std::to_string(cz) + "." + std::to_string(cy) + "." + std::to_string(cx);
                write_bytes(vol / key, compress(raw, MAX_WBITS));
            }
        }
    }

    // 3. Bit-identical output between crop() and bytes(), plus concurrent overlapping reads.
    {
        ArrayReader reader(vol);
        check(reader.is_c_order_u8_3d(), "C-order rank-3 uint8 Zarr must satisfy is_c_order_u8_3d");
        const auto cropped = reader.crop({1, 20, 15}, {7, 120, 125});
        const std::size_t nz = 6, ny = 100, nx = 110;
        std::vector<unsigned char> got(nz * ny * nx, 0);
        reader.bytes({1, 20, 15}, {7, 120, 125}, got.data());
        check(cropped.data.size() == got.size(), "crop/bytes size mismatch");
        for (std::size_t i = 0; i < got.size(); ++i) {
            check(static_cast<double>(got[i]) == cropped.data[i], "crop/bytes bit-identical mismatch");
        }

        // Concurrent overlapping bytes() reads across 6 threads sharing one ArrayReader.
        ArrayReader shared_reader(vol);
        std::atomic<bool> failed{false};
        std::vector<std::thread> threads;
        for (std::size_t t = 0; t < 6; ++t) {
            threads.emplace_back([&, t]() {
                try {
                    for (std::size_t rep = 0; rep < 4; ++rep) {
                        const std::size_t z0 = (t + rep) % 3;
                        const std::size_t z1 = z0 + 6;
                        const std::size_t y0 = (t * 7) % 32;
                        const std::size_t y1 = y0 + 96;
                        const std::size_t x0 = (rep * 9) % 24;
                        const std::size_t x1 = x0 + 104;
                        std::vector<unsigned char> buf((z1 - z0) * (y1 - y0) * (x1 - x0), 0);
                        shared_reader.bytes({z0, y0, x0}, {z1, y1, x1}, buf.data());
                        for (std::size_t z = z0; z < z1; ++z) {
                            for (std::size_t y = y0; y < y1; ++y) {
                                for (std::size_t x = x0; x < x1; ++x) {
                                    const std::size_t dst =
                                        ((z - z0) * (y1 - y0) + (y - y0)) * (x1 - x0) + (x - x0);
                                    if (buf[dst] != expected[(z * 128 + y) * 128 + x]) {
                                        failed.store(true);
                                        return;
                                    }
                                }
                            }
                        }
                    }
                } catch (...) {
                    failed.store(true);
                }
            });
        }
        for (auto& th : threads) th.join();
        check(!failed.load(), "concurrent overlapping ArrayReader::bytes reads failed");

        // Verify LRU cache hit deterministically: corrupt chunk 0.0.0 on disk (file remains present)
        // and confirm shared_reader still serves the cached decoded bytes without re-reading disk.
        const auto saved_chunk = [p = vol / "0.0.0"]() {
            std::ifstream in(p, std::ios::binary);
            return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        }();
        write_bytes(vol / "0.0.0", "corrupt-not-zlib");
        std::vector<unsigned char> hit_buf(2 * 64 * 64, 0);
        shared_reader.bytes({0, 0, 0}, {2, 64, 64}, hit_buf.data());
        for (std::size_t z = 0; z < 2; ++z)
            for (std::size_t y = 0; y < 64; ++y)
                for (std::size_t x = 0; x < 64; ++x)
                    check(hit_buf[(z * 64 + y) * 64 + x] == expected[(z * 128 + y) * 128 + x],
                          "cached bytes() read did not hit LRU cache");
        write_bytes(vol / "0.0.0", saved_chunk);
    }

    // 4. Parallel absent_chunk_reads() and non-zero fill-value checks.
    std::filesystem::remove(vol / "2.1.0");
    std::filesystem::remove(vol / "3.1.1");
    {
        // Zero fill allows unconfirmed missing chunks under parallel zarr_bytes.
        ArrayReader zero_reader(vol);
        std::vector<unsigned char> out(expected.size(), 255);
        zero_reader.bytes({0, 0, 0}, {8, 128, 128}, out.data());
        check(zero_reader.absent_chunk_reads() == 2, "parallel zero-fill absent_chunk_reads mismatch");
        for (std::size_t z = 0; z < 8; ++z) {
            for (std::size_t y = 0; y < 128; ++y) {
                for (std::size_t x = 0; x < 128; ++x) {
                    const bool missing = (z >= 4 && z < 6 && y >= 64 && x < 64) ||
                                         (z >= 6 && z < 8 && y >= 64 && x >= 64);
                    const unsigned char want = missing ? 0 : expected[(z * 128 + y) * 128 + x];
                    check(out[(z * 128 + y) * 128 + x] == want, "parallel zero-fill byte mismatch");
                }
            }
        }
    }
    // Non-zero fill requires confirmed .absent/ markers.
    write_bytes(vol / ".zarray",
        R"({"zarr_format":2,"shape":[8,128,128],"chunks":[2,64,64],)"
        R"("dtype":"|u1","order":"C","filters":null,"fill_value":77,"compressor":{"id":"zlib"}})");
    {
        ArrayReader nz_reader(vol);
        std::vector<unsigned char> out(expected.size(), 0);
        reject([&] { nz_reader.bytes({0, 0, 0}, {8, 128, 128}, out.data()); },
               "unconfirmed missing chunk with non-zero fill must fail parallel zarr_bytes");
    }
    std::filesystem::create_directories(vol / ".absent");
    write_bytes(vol / ".absent/2.1.0", "");
    write_bytes(vol / ".absent/3.1.1", "");
    {
        ArrayReader nz_reader(vol);
        std::vector<unsigned char> out(expected.size(), 0);
        nz_reader.bytes({0, 0, 0}, {8, 128, 128}, out.data());
        check(nz_reader.absent_chunk_reads() == 2, "parallel confirmed absent_chunk_reads mismatch");
        for (std::size_t z = 0; z < 8; ++z) {
            for (std::size_t y = 0; y < 128; ++y) {
                for (std::size_t x = 0; x < 128; ++x) {
                    const bool missing = (z >= 4 && z < 6 && y >= 64 && x < 64) ||
                                         (z >= 6 && z < 8 && y >= 64 && x >= 64);
                    const unsigned char want = missing ? 77 : expected[(z * 128 + y) * 128 + x];
                    check(out[(z * 128 + y) * 128 + x] == want, "parallel confirmed non-zero fill mismatch");
                }
            }
        }
    }
    // Non-integer non-zero fill must still be rejected under parallel zarr_bytes.
    write_bytes(vol / ".zarray",
        R"({"zarr_format":2,"shape":[8,128,128],"chunks":[2,64,64],)"
        R"("dtype":"|u1","order":"C","filters":null,"fill_value":1.5,"compressor":{"id":"zlib"}})");
    {
        ArrayReader bad_fill(vol);
        std::vector<unsigned char> out(expected.size(), 0);
        reject([&] { bad_fill.bytes({0, 0, 0}, {8, 128, 128}, out.data()); },
               "non-integer sparse fill_value must fail parallel zarr_bytes");
    }
}

void test_zarr_cache_budget() {
    using wf::flow::arrays::zarr_cache_budget;
    constexpr std::size_t MiB = std::size_t{1} << 20;
    constexpr std::size_t GiB = std::size_t{1} << 30;
    const Dims c64{64, 64, 64};

    // 1. Small u8 64x512x512 layer (16 MiB) clamps to 64 MiB floor.
    check(zarr_cache_budget(Dims{64, 512, 512}, c64, 256u << 10, 8 * GiB, false, nullptr) == 64 * MiB,
          "small Z-layer must clamp to 64 MiB floor");
    // 2. f32 64x1024x1024 layer (256 chunks * 1 MiB = 256 MiB) fits one Z-layer.
    check(zarr_cache_budget(Dims{64, 1024, 1024}, c64, 1 * MiB, 8 * GiB, false, nullptr) == 256 * MiB,
          "f32 1024x1024 Z-layer must size to 256 MiB");
    // 3. f64 64x1024x1024 layer (256 chunks * 2 MiB = 512 MiB) hits 512 MiB ceiling.
    check(zarr_cache_budget(Dims{64, 1024, 1024}, c64, 2 * MiB, 8 * GiB, false, nullptr) == 512 * MiB,
          "f64 1024x1024 Z-layer must size to 512 MiB");
    // 4. Huge Z-layer clamps to 512 MiB ceiling.
    check(zarr_cache_budget(Dims{64, 4096, 4096}, c64, 1 * MiB, 64 * GiB, false, nullptr) == 512 * MiB,
          "huge Z-layer must clamp to 512 MiB ceiling");
    // 5. Host/cgroup memory cap (memory_bytes / 8 = 128 MiB for 1 GiB RAM).
    check(zarr_cache_budget(Dims{64, 1024, 1024}, c64, 1 * MiB, 1 * GiB, false, nullptr) == 128 * MiB,
          "cache budget must respect usable_memory / 8 ceiling");
    // 6. Tight RLIMIT_AS preserves 8 MiB ceiling, even with large WF_ZARR_CACHE_MIB.
    check(zarr_cache_budget(Dims{64, 1024, 1024}, c64, 1 * MiB, 8 * GiB, true, nullptr) == 8 * MiB,
          "address_constrained must cap cache at 8 MiB");
    check(zarr_cache_budget(Dims{64, 1024, 1024}, c64, 1 * MiB, 8 * GiB, true, "256") == 8 * MiB,
          "address_constrained must cap WF_ZARR_CACHE_MIB at 8 MiB");
    check(zarr_cache_budget(Dims{64, 1024, 1024}, c64, 1 * MiB, 8 * GiB, true, "4") == 4 * MiB,
          "smaller WF_ZARR_CACHE_MIB under address_constrained must be honored");
    // 7. Explicit WF_ZARR_CACHE_MIB override when unconstrained, and fallback on invalid text.
    check(zarr_cache_budget(Dims{64, 512, 512}, c64, 256u << 10, 8 * GiB, false, "192") == 192 * MiB,
          "WF_ZARR_CACHE_MIB override must be honored");
    check(zarr_cache_budget(Dims{64, 1024, 1024}, c64, 1 * MiB, 8 * GiB, false, "0") == 256 * MiB,
          "zero WF_ZARR_CACHE_MIB must fall back to adaptive budget");
    check(zarr_cache_budget(Dims{64, 1024, 1024}, c64, 1 * MiB, 8 * GiB, false, "invalid") == 256 * MiB,
          "invalid WF_ZARR_CACHE_MIB must fall back to adaptive budget");
    // 8. Rank < 3 defaults to 64 MiB floor.
    check(zarr_cache_budget(Dims{512, 512}, Dims{64, 64}, 16u << 10, 8 * GiB, false, nullptr) == 64 * MiB,
          "2D Zarr must default to 64 MiB floor");
}

void test_zarr_crop_cached_parallel(const Path& root) {
    // Multi-chunk zlib-compressed float32 Zarr v2 volume: 8x128x128 = 131,072 voxels (>= 65,536),
    // 16 chunks of 2x64x64 so full/overlapping crops exercise parallel_chunks in zarr_read.
    const auto vol = root / "cached_parallel_crop_f32.zarr";
    std::filesystem::create_directory(vol);
    write_bytes(vol / ".zarray",
        R"({"zarr_format":2,"shape":[8,128,128],"chunks":[2,64,64],)"
        R"("dtype":"<f4","order":"C","filters":null,"fill_value":0.0,"compressor":{"id":"zlib"}})");
    std::vector<double> expected(8 * 128 * 128, 0.0);
    for (std::size_t cz = 0; cz < 4; ++cz) {
        for (std::size_t cy = 0; cy < 2; ++cy) {
            for (std::size_t cx = 0; cx < 2; ++cx) {
                std::string raw(2 * 64 * 64 * sizeof(float), '\0');
                for (std::size_t lz = 0; lz < 2; ++lz) {
                    for (std::size_t ly = 0; ly < 64; ++ly) {
                        for (std::size_t lx = 0; lx < 64; ++lx) {
                            const std::size_t z = cz * 2 + lz;
                            const std::size_t y = cy * 64 + ly;
                            const std::size_t x = cx * 64 + lx;
                            const float val = static_cast<float>(z * 100 + y) + static_cast<float>(x) * 0.25f;
                            const std::size_t off = ((lz * 64 + ly) * 64 + lx) * sizeof(float);
                            std::memcpy(raw.data() + off, &val, sizeof(float));
                            expected[(z * 128 + y) * 128 + x] = static_cast<double>(val);
                        }
                    }
                }
                const std::string key = std::to_string(cz) + "." + std::to_string(cy) + "." + std::to_string(cx);
                write_bytes(vol / key, compress(raw, MAX_WBITS));
            }
        }
    }

    // 1. Single-shot load_crop (cache == nullptr path) matches expected exactly.
    {
        const auto single = load_crop(vol, {0, 0, 0}, {8, 128, 128});
        check(single.data == expected, "single-shot load_crop parallel mismatch");
    }

    // 2. Deterministic LRU cache-hit check for parallel ArrayReader::crop (>= 65,536 voxels).
    {
        ArrayReader reader(vol);
        const auto warm = reader.crop({0, 0, 0}, {8, 128, 128});
        check(warm.data == expected, "parallel ArrayReader::crop initial read mismatch");

        const auto saved_chunk = [p = vol / "0.0.0"]() {
            std::ifstream in(p, std::ios::binary);
            return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        }();
        write_bytes(vol / "0.0.0", "corrupt-not-zlib");

        // Multi-chunk parallel crop (6*128*128 = 98,304 >= 65,536 voxels) must serve chunk 0.0.0 from cache.
        const auto hit_parallel = reader.crop({0, 0, 0}, {6, 128, 128});
        check(hit_parallel.data.size() == 6 * 128 * 128, "cached parallel crop size mismatch");
        check(std::equal(hit_parallel.data.begin(), hit_parallel.data.end(), expected.begin()),
              "cached parallel ArrayReader::crop did not hit LRU cache");

        // Single-chunk serial crop overlapping 0.0.0 also hits cache.
        const auto hit_serial = reader.crop({0, 0, 0}, {2, 64, 64});
        for (std::size_t z = 0; z < 2; ++z)
            for (std::size_t y = 0; y < 64; ++y)
                for (std::size_t x = 0; x < 64; ++x)
                    check(hit_serial.data[(z * 64 + y) * 64 + x] == expected[(z * 128 + y) * 128 + x],
                          "cached serial ArrayReader::crop did not hit LRU cache");

        write_bytes(vol / "0.0.0", saved_chunk);
    }

    // 3. Concurrent overlapping ArrayReader::crop across 6 threads sharing one reader.
    {
        ArrayReader shared_reader(vol);
        std::atomic<bool> failed{false};
        std::vector<std::thread> threads;
        for (std::size_t t = 0; t < 6; ++t) {
            threads.emplace_back([&, t]() {
                try {
                    for (std::size_t rep = 0; rep < 4; ++rep) {
                        const std::size_t z0 = (t + rep) % 3;
                        const std::size_t z1 = z0 + 6;
                        const std::size_t y0 = (t * 7) % 16;
                        const std::size_t y1 = y0 + 112;
                        const std::size_t x0 = (rep * 5) % 16;
                        const std::size_t x1 = x0 + 112;
                        const auto got = shared_reader.crop({z0, y0, x0}, {z1, y1, x1});
                        for (std::size_t z = z0; z < z1; ++z) {
                            for (std::size_t y = y0; y < y1; ++y) {
                                for (std::size_t x = x0; x < x1; ++x) {
                                    const std::size_t dst =
                                        ((z - z0) * (y1 - y0) + (y - y0)) * (x1 - x0) + (x - x0);
                                    if (got.data[dst] != expected[(z * 128 + y) * 128 + x]) {
                                        failed.store(true);
                                        return;
                                    }
                                }
                            }
                        }
                    }
                } catch (...) {
                    failed.store(true);
                }
            });
        }
        for (auto& th : threads) th.join();
        check(!failed.load(), "concurrent overlapping ArrayReader::crop reads failed");
    }
}

void bench_zarr_u8(const Path& root) {
    const std::size_t nz = 128, ny = 256, nx = 256;
    const std::size_t cz = 64, cy = 64, cx = 64;
    const auto vol = root / "bench_u8.zarr";
    std::filesystem::create_directory(vol);
    write_bytes(vol / ".zarray",
        R"({"zarr_format":2,"shape":[128,256,256],"chunks":[64,64,64],)"
        R"("dtype":"|u1","order":"C","filters":null,"fill_value":0,"compressor":{"id":"zlib"}})");
    std::string raw(cz * cy * cx, '\0');
    for (std::size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<char>((i * 31 + 17) & 255);
    const std::string compressed = compress(raw, MAX_WBITS);
    for (std::size_t iz = 0; iz < nz / cz; ++iz)
        for (std::size_t iy = 0; iy < ny / cy; ++iy)
            for (std::size_t ix = 0; ix < nx / cx; ++ix)
                write_bytes(vol / (std::to_string(iz) + "." + std::to_string(iy) + "." + std::to_string(ix)),
                            compressed);

    const std::size_t voxels = nz * ny * nx;
    using Clock = std::chrono::steady_clock;

    // 1. crop() path (allocates std::vector<double> = 8 bytes/voxel)
    {
        ArrayReader r(vol);
        const auto t0 = Clock::now();
        const auto arr = r.crop({0, 0, 0}, {nz, ny, nx});
        const auto t1 = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double mibs = (double(voxels) / (1024.0 * 1024.0)) / (ms / 1000.0);
        std::cout << "crop:       " << ms << " ms (" << mibs << " MiB/s), output_buf="
                  << (arr.data.size() * sizeof(double) >> 20) << " MiB\n";
    }
    // 2. bytes() cold (parallel decompression + populates LRU cache, 1 byte/voxel)
    ArrayReader r(vol);
    std::vector<unsigned char> buf(voxels);
    {
        const auto t0 = Clock::now();
        r.bytes({0, 0, 0}, {nz, ny, nx}, buf.data());
        const auto t1 = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double mibs = (double(voxels) / (1024.0 * 1024.0)) / (ms / 1000.0);
        std::cout << "bytes_cold: " << ms << " ms (" << mibs << " MiB/s), output_buf="
                  << (buf.size() >> 20) << " MiB\n";
    }
    // 3. bytes() warm (overlapping cached read)
    {
        const auto t0 = Clock::now();
        r.bytes({0, 0, 0}, {nz, ny, nx}, buf.data());
        const auto t1 = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double mibs = (double(voxels) / (1024.0 * 1024.0)) / (ms / 1000.0);
        std::cout << "bytes_warm: " << ms << " ms (" << mibs << " MiB/s), output_buf="
                  << (buf.size() >> 20) << " MiB\n";
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string_view(argv[1]) == "--compare") {
            // The external environment reopens the array with vc_reader or Zarr.
            const auto expected = load_array(argv[3]);
            const auto observed = load_array(argv[2]);
            check(observed.shape == expected.shape && observed.dtype == expected.dtype &&
                  observed.data == expected.data, "Zarr reference mismatch");
            if (expected.dtype == "|u1" && expected.shape.size() == 3 &&
                std::filesystem::exists(Path(argv[2]) / "zarr.json")) {
                const auto& dims = expected.shape;
                std::vector<unsigned char> bytes(expected.data.size());
                ArrayReader(argv[2]).bytes({0,0,0}, {dims[0],dims[1],dims[2]}, bytes.data());
                check(std::equal(bytes.begin(), bytes.end(), expected.data.begin()), "Zarr byte mismatch");
            }
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--bench") {
            Directory test;
            bench_zarr_u8(test.root);
            return 0;
        }
        check(argc == 1, "expected --compare ZARR NPY, --bench, or no arguments");
        test_resident_limit();
        test_zarr_cache_budget();
        Directory test;
        test_npy(test.root);
        test_npz(test.root);
        test_zarr(test.root);
        test_zarr_v3(test.root);
        test_zarr_transpose(test.root);
        test_zarr_filters(test.root);
        test_zarr_parallel_multichunk(test.root);
        test_zarr_bytes_cached_parallel(test.root);
        test_zarr_crop_cached_parallel(test.root);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
