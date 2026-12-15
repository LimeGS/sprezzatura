#include "wf/fetch.hpp"
#include "wf/arrays.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace wf::flow;
namespace fs = std::filesystem;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Fn> void reject(Fn attempt) {
    try { attempt(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("expected fetch rejection");
}

struct Directory {
    Path root;
    Directory() {
        auto pattern = (fs::temp_directory_path() / "wf-fetch-XXXXXX").string();
        check(::mkdtemp(pattern.data()) != nullptr, "mkdtemp");
        root = pattern;
    }
    ~Directory() {
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }
};

void write(const Path& file, const std::string& bytes) {
    std::ofstream s(file, std::ios::binary);
    s << bytes;
    s.close();
    check(s.good(), "fixture write failed");
}

constexpr auto source = "s3://vesuvius-challenge-open-data/fixture.zarr/0";
constexpr auto metadata = R"({"zarr_format":2,"shape":[1,2,4],"chunks":[1,2,2],"dtype":"|u1","order":"C","filters":null,"compressor":null})";
constexpr auto digest = "229a0f05aa94e188616620dcdd0c86c21897d21a13cdad32afec2ccc99df86c9";
constexpr auto slash_digest = "71725e6c80b8d61d219bacf366f6b97bf8b23e4ea236d4d0de9bc69e89866a53";

std::string recipe(const std::string& url, bool slash = false, int budget = 200, int x = 3) {
    const std::string prefix = slash ? "0/0/" : "0.0.";
    return R"({"schema":"sprezzatura-zarr-fetch-v1","source":")" + url
        + R"(","zarray_sha256":")" + (slash ? slash_digest : digest)
        + R"(","lo_zyx":[0,0,1],"hi_zyx":[1,2,)" + std::to_string(x)
        + R"(],"max_bytes":)" + std::to_string(budget) + R"(,"chunks":{")" + prefix
        + R"(0":"88d4266fd4e6338d13b845fcf289579d209c897823b9217da3e161936f031589",")"
        + prefix + R"(1":"03ac674216f3e15c761ee1a5e255f067953623c8b388b4459e13f978d7c846f4"}})";
}

void test(const Path& base) {
    const auto manifest = base / "request.json";
    const auto output = base / "local.zarr";
    std::vector<std::string> requested;
    bool corrupt = true;
    const auto transport = [&](const std::string& url, std::size_t limit) -> std::string {
        const std::string canonical = "https://vesuvius-challenge-open-data.s3.amazonaws.com/fixture.zarr/0/";
        check(url.starts_with(canonical), "unexpected fetch origin");
        const auto key = url.substr(canonical.size());
        requested.push_back(key);
        if (key == ".zarray") return metadata;
        if (key == "0.0.0") return "abcd";
        if (key == "0.0.1") {
            check(limit <= 200 - std::string(metadata).size() - 4, "missing byte accounting");
            return corrupt ? "1235" : "1234";
        }
        throw std::runtime_error("unexpected object key");
    };
    for (const auto& url : {"https://example.org/data", "s3://vesuvius-challenge-open-data/../bad",
                            "s3://vesuvius-challenge-open-data/%2e%2e", "s3://vesuvius-challenge-open-data/abc?x",
                            "https://vesuvius-challenge-open-data.s3.amazonaws.com.example.org/0"}) {
        write(manifest, recipe(url));
        reject([&]{ detail::stage_zarr(manifest, output, transport); });
    }
    check(requested.empty(), "URL rejection occurred too late");
    write(manifest, recipe(source));
    reject([&]{ fetch_zarr(manifest, output); });
    reject([&]{ detail::stage_zarr(manifest, output, transport); });
    check(requested == std::vector<std::string>{".zarray","0.0.0","0.0.1"} && !fs::exists(output),
          "corrupt chunk was published");
    requested.clear();
    reject([&]{ fetch_zarr(manifest, output); });
    corrupt = false;
    detail::stage_zarr(manifest, output, transport);
    check(requested == std::vector<std::string>{"0.0.1"}, "resume must reuse verified chunks");
    check(load_crop(output, {0,0,1}, {1,2,3}).data == std::vector<double>{98,49,100,51},
          "fetched crop or global coordinates changed");
    requested.clear();
    fetch_zarr(manifest, output);
    detail::stage_zarr(manifest, output, transport);
    check(requested.empty(), "complete cache fetched objects");
    write(output / "0.0.1","4321");
    reject([&]{ detail::stage_zarr(manifest, output, transport); });
    check(requested.empty(), "corrupt output triggered repair");
    write(output / "0.0.1","1234");
    write(output / "unexpected","x");
    reject([&]{ fetch_zarr(manifest, output); });
    write(manifest, recipe(source, false, 32));
    reject([&]{ detail::stage_zarr(manifest, base / "over", transport); });
    write(manifest, recipe(source, false, 200, 2));
    reject([&]{ detail::stage_zarr(manifest, base / "unnecessary", transport); });
    check(requested == std::vector<std::string>{".zarray",".zarray"}, "unexpected chunk reads");

    const auto slash = base / "slash";
    write(manifest, recipe(source, true));
    detail::stage_zarr(manifest, slash, [](const std::string& url,std::size_t) -> std::string {
        if (url.ends_with("/.zarray")) return std::string(metadata).substr(0, std::string(metadata).size()-1)
            + R"(,"dimension_separator":"/"})";
        if (url.ends_with("/0/0/0")) return "abcd";
        if (url.ends_with("/0/0/1")) return "1234";
        throw std::runtime_error("unexpected slash key");
    });
    check(load_array(slash).data == std::vector<double>{97,98,49,50,99,100,51,52}, "slash array");
    fs::rename(slash / "0", base / "moved");
    fs::create_directory_symlink(base / "moved", slash / "0");
    reject([&]{ fetch_zarr(manifest, slash); });
}
} // namespace

int main() {
    try { Directory tmp; test(tmp.root); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
