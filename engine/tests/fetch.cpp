#include "wf/fetch.hpp"
#include "wf/arrays.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <thread>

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

    // Batch concurrent transport: deterministic resume, out-of-order completion, VOL-007/009, budget, dup/missing.
    const auto batch_out = base / "batch.zarr";
    write(manifest, recipe(source, true, 220));
    std::vector<std::string> batch_req;
    bool drop_second = true;
    const auto batch_transport = [&](const std::vector<detail::FetchRequest>& reqs, const detail::BatchSink& sink) {
        // Deliver in reverse order when complete to exercise out-of-order completion.
        for (std::size_t i = reqs.size(); i > 0; --i) {
            const auto& r = reqs[i - 1];
            if (drop_second && r.key == "0/0/1") continue;
            batch_req.push_back(r.key);
            if (r.key == ".zarray") {
                sink(r.key, std::string(metadata).substr(0, std::string(metadata).size() - 1)
                                + R"(,"dimension_separator":"/"})");
            } else if (r.key == "0/0/0") {
                sink(r.key, "abcd");
            } else if (r.key == "0/0/1") {
                sink(r.key, "1234");
            } else {
                throw std::runtime_error("unexpected batch key");
            }
        }
    };
    // First attempt drops 0/0/1 -> publishes 0/0/0 in adjacent cache, fails incomplete without publishing batch_out.
    reject([&]{ detail::stage_zarr_batch(manifest, batch_out, batch_transport); });
    check(!fs::exists(batch_out), "incomplete batch was published");
    // Resume must reuse verified 0/0/0 and request only 0/0/1 (VOL-008).
    batch_req.clear();
    drop_second = false;
    detail::stage_zarr_batch(manifest, batch_out, batch_transport);
    check(batch_req == std::vector<std::string>{"0/0/1"}, "batch resume must reuse verified chunks");
    check(load_array(batch_out).data == std::vector<double>{97,98,49,50,99,100,51,52}, "batch slash array");

    // Re-verifying completed output (both intact and corrupted) must make zero network requests (VOL-009).
    batch_req.clear();
    detail::stage_zarr_batch(manifest, batch_out, batch_transport);
    check(batch_req.empty(), "completed batch cache fetched objects");
    write(batch_out / "0/0/1", "4321");
    reject([&]{ detail::stage_zarr_batch(manifest, batch_out, batch_transport); });
    check(batch_req.empty(), "corrupt batch output triggered repair");
    write(batch_out / "0/0/1", "1234");

    // Out-of-order full batch download & corrupt chunk rejection.
    const auto batch_ooo = base / "batch_ooo.zarr";
    detail::stage_zarr_batch(manifest, batch_ooo, batch_transport);
    check(load_array(batch_ooo).data == std::vector<double>{97,98,49,50,99,100,51,52}, "batch out-of-order array");
    reject([&]{
        detail::stage_zarr_batch(manifest, base / "batch_corrupt",
            [](const std::vector<detail::FetchRequest>& reqs, const detail::BatchSink& sink) {
                for (const auto& r : reqs) {
                    if (r.key == ".zarray") {
                        sink(r.key, std::string(metadata).substr(0, std::string(metadata).size() - 1)
                                        + R"(,"dimension_separator":"/"})");
                    } else if (r.key == "0/0/0") {
                        sink(r.key, "abcd");
                    } else if (r.key == "0/0/1") {
                        sink(r.key, "1235");
                    }
                }
            });
    });
    check(!fs::exists(base / "batch_corrupt"), "corrupt batch chunk was published");

    // Oversized inventory rejected before any chunk request (VOL-007).
    batch_req.clear();
    write(manifest, recipe(source, true, 220, 2));
    reject([&]{ detail::stage_zarr_batch(manifest, base / "batch_unnecessary", batch_transport); });
    check(batch_req == std::vector<std::string>{".zarray"}, "batch oversized inventory requested chunks");

    // Batch budget enforcement and duplicate key rejection.
    write(manifest, recipe(source, true, 141));  // fits .zarray (135 B) + 1 chunk (4 B), rejects 2nd chunk (total 143 B)
    reject([&]{ detail::stage_zarr_batch(manifest, base / "batch_over", batch_transport); });
    write(manifest, recipe(source, true, 220));
    reject([&]{
        detail::stage_zarr_batch(manifest, base / "batch_dup",
            [](const std::vector<detail::FetchRequest>& reqs, const detail::BatchSink& sink) {
                for (const auto& r : reqs) {
                    if (r.key == ".zarray") {
                        sink(r.key, std::string(metadata).substr(0, std::string(metadata).size() - 1)
                                        + R"(,"dimension_separator":"/"})");
                    } else {
                        sink("0/0/0", "abcd");
                        sink("0/0/0", "abcd");
                        break;
                    }
                }
            });
    });
    // Test ZarrCache: HuggingFace Zarr v3, S3 Zarr v2 auto-fallback, sparse 404 NaN/0 fill,
    // persistent disk reuse (0 network calls on offline reopen), metadata pin check, LRU eviction.
    {
        const Path cdir = base / "zarr_cache_test";
        // Reject untrusted / malformed URLs before any network call.
        for (const char* bad_url : {
                 "https://example.org/data.zarr",
                 "https://huggingface.co/datasets/LimeGS/repo/blob/main/a.zarr",
                 "https://huggingface.co/datasets/LimeGS/repo/resolve/main/../evil.zarr",
                 "https://huggingface.co/datasets/LimeGS/repo/resolve/main/a.zarr?x=1"}) {
            RemoteZarrOptions ro;
            ro.url = bad_url;
            ro.cache_dir = cdir;
            reject([&] { ZarrCache zc(ro, {}); });
        }

        // Build a synthetic 4x4x4 float32 Zarr v3 store with 2x2x2 chunks and fill_value="NaN".
        const std::string z3_meta =
            R"({"zarr_format":3,"node_type":"array","shape":[4,4,4],)"
            R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2,2]}},)"
            R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
            R"("data_type":"float32","fill_value":"NaN",)"
            R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}]})";
        auto pack_f32_chunk = [](float base_val) {
            std::string out(8 * sizeof(float), '\0');
            for (int i = 0; i < 8; ++i) {
                const float v = base_val + static_cast<float>(i);
                std::memcpy(out.data() + static_cast<std::size_t>(i) * sizeof(float), &v, sizeof(float));
            }
            return out;
        };
        std::map<std::string, std::string> store;
        store["zarr.json"] = z3_meta;
        store["c/0/0/0"] = pack_f32_chunk(10.0f);
        store["c/0/0/1"] = pack_f32_chunk(20.0f);
        store["c/1/0/0"] = pack_f32_chunk(30.0f);
        // Leave c/0/1/0 absent (404 sparse chunk -> fill_value = NaN!).

        std::vector<std::string> net_calls;
        const auto mock_v3 = [&](const std::vector<detail::FetchRequest>& reqs,
                                 const detail::StatusBatchSink& sink) {
            for (const auto& r : reqs) {
                net_calls.push_back(r.key);
                const auto it = store.find(r.key);
                if (it == store.end()) sink(r.key, detail::FetchResponse{404, {}});
                else sink(r.key, detail::FetchResponse{200, it->second});
            }
        };

        RemoteZarrOptions ro;
        ro.url = "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/wsm_fibres/field_wsm_fibres.zarr";
        ro.cache_dir = cdir;
        ro.online = true;
        {
            ZarrCache zc(ro, mock_v3);
            check(zc.shape() == std::vector<std::size_t>({4, 4, 4}) &&
                  zc.chunks() == std::vector<std::size_t>({2, 2, 2}), "ZarrCache v3 shape/chunks mismatch");
            check(net_calls == std::vector<std::string>({"zarr.json"}), "ZarrCache downloaded chunks eagerly");
            net_calls.clear();

            // Read crop touching c/0/0/0 (present) and c/0/1/0 (sparse 404 -> NaN).
            const Array cr = zc.crop({0, 0, 0}, {2, 4, 2});
            check(net_calls.size() == 2, "ZarrCache fetched wrong chunk count");
            check(cr.data[0] == 10.0 && cr.data[1] == 11.0, "ZarrCache decoded present chunk wrong");
            check(std::isnan(cr.data[4]), "ZarrCache sparse 404 chunk did not yield NaN fill_value");
            const auto st = zc.stats();
            check(st.format == "v3" && st.chunks_downloaded == 1 && st.chunks_absent == 1 &&
                  st.bytes_downloaded == 32, "ZarrCache stats mismatch");

            // Second read of same crop must be 100% cache hit (both present chunk AND .absent marker).
            net_calls.clear();
            const Array cr2 = zc.crop({0, 0, 0}, {2, 4, 2});
            check(net_calls.empty() && cr2.data[0] == 10.0 && std::isnan(cr2.data[4]),
                  "ZarrCache re-fetched cached/absent chunks");
            zc.verify_metadata_pin();

            // Background prefetch of c/1/0/0 then foreground read -> 0 extra network calls.
            zc.prefetch_crop({2, 0, 0}, {4, 2, 2});
            zc.wait_prefetch();
            check(net_calls == std::vector<std::string>({"c/1/0/0"}), "ZarrCache prefetch did not fetch c/1/0/0");
            net_calls.clear();
            const Array cr3 = zc.crop({2, 0, 0}, {4, 2, 2});
            check(net_calls.empty() && cr3.data[0] == 30.0, "ZarrCache did not reuse prefetched chunk");
        }

        // Re-open in strictly offline mode (online=false, no transport) -> cached crops still work!
        {
            RemoteZarrOptions off = ro;
            off.online = false;
            ZarrCache zc_off(off);
            const Array cr_off = zc_off.crop({0, 0, 0}, {2, 4, 2});
            check(cr_off.data[0] == 10.0 && std::isnan(cr_off.data[4]), "Offline ZarrCache failed");
            // Uncached chunk c/0/0/1 must fail in offline mode.
            reject([&] { (void)zc_off.crop({0, 0, 2}, {2, 2, 4}); });
        }

        // Bad metadata_sha256 pin must fail immediately.
        {
            RemoteZarrOptions bad_pin = ro;
            bad_pin.metadata_sha256 = std::string(64, '0');
            reject([&] { ZarrCache zc_bad(bad_pin, mock_v3); });
        }

        // LRU eviction with max_cache_bytes = 32 (fits 1 chunk): fetching c/0/0/1 evicts oldest unpinned chunks.
        {
            RemoteZarrOptions lru = ro;
            lru.max_cache_bytes = 32;
            ZarrCache zc_lru(lru, mock_v3);
            const Array cr_lru = zc_lru.crop({0, 0, 2}, {2, 2, 4});
            check(cr_lru.data[0] == 20.0, "LRU ZarrCache failed to fetch c/0/0/1");
            // Both c/0/0/0 and c/1/0/0 should have been evicted to stay within 32 bytes.
            check(fs::exists(zc_lru.local_root() / "c/0/0/1") &&
                  !fs::exists(zc_lru.local_root() / "c/0/0/0") &&
                  !fs::exists(zc_lru.local_root() / "c/1/0/0"),
                  "LRU eviction did not enforce max_cache_bytes while keeping pinned crop");
        }

        // P0-1 / P1-4 / P1-7 / P2-9 regressions:
        // (a) Unexpected key returned by transport must be rejected (no path escape).
        {
            RemoteZarrOptions evil = ro;
            evil.cache_dir = base / "zarr_evil";
            evil.online = true;
            const auto evil_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                     const detail::StatusBatchSink& sink) {
                for (const auto& r : reqs) {
                    if (r.key == "zarr.json") sink(r.key, detail::FetchResponse{200, z3_meta});
                    else sink("../escape", detail::FetchResponse{200, pack_f32_chunk(1.0f)});
                }
            };
            ZarrCache zc_evil(evil, evil_tr);
            reject([&] { (void)zc_evil.crop({0, 0, 0}, {2, 2, 2}); });
            check(!fs::exists(zc_evil.local_root().parent_path() / "escape"), "Transport escaped cache root");
        }
        // (b) online=false with injected transport must remain strictly offline.
        {
            RemoteZarrOptions off2 = ro;
            off2.online = false;
            ZarrCache zc_off2(off2, mock_v3);
            reject([&] { (void)zc_off2.crop({0, 0, 0}, {2, 2, 2}); }); // c/0/0/0 was evicted above
        }
        // (c) Concurrent multi-thread crop() under tight max_cache_bytes LRU eviction (no ENOENT race!).
        {
            RemoteZarrOptions mt = ro;
            mt.cache_dir = base / "zarr_mt_lru";
            mt.max_cache_bytes = 32; // fits 1 chunk, forces constant eviction across 4 threads!
            mt.online = true;
            ZarrCache zc_mt(mt, mock_v3);
            std::atomic<bool> failed{false};
            std::vector<std::thread> threads;
            const std::array<std::pair<Shape, double>, 3> jobs{{
                {{0, 0, 0}, 10.0},
                {{0, 0, 2}, 20.0},
                {{2, 0, 0}, 30.0},
            }};
            for (int t = 0; t < 6; ++t) {
                threads.emplace_back([&, t]() {
                    try {
                        for (int iter = 0; iter < 15; ++iter) {
                            const auto& [lo, expected_v] = jobs[static_cast<std::size_t>((t + iter) % 3)];
                            const Array a = zc_mt.crop(lo, {lo[0] + 2, lo[1] + 2, lo[2] + 2});
                            if (a.data[0] != expected_v) failed = true;
                        }
                    } catch (...) {
                        failed = true;
                    }
                });
            }
            for (auto& th : threads) th.join();
            check(!failed.load(), "Concurrent ZarrCache::crop() raced with LRU eviction");
        }

        // Zarr v2 auto-fallback on S3 (zarr.json returns 404 -> falls back to .zarray).
        {
            const auto mock_v2 = [&](const std::vector<detail::FetchRequest>& reqs,
                                     const detail::StatusBatchSink& sink) {
                for (const auto& r : reqs) {
                    if (r.key == "zarr.json") sink(r.key, detail::FetchResponse{404, {}});
                    else if (r.key == ".zarray") sink(r.key, detail::FetchResponse{200, metadata});
                    else if (r.key == "0.0.0") sink(r.key, detail::FetchResponse{200, "abcd"});
                    else if (r.key == "0.0.1") sink(r.key, detail::FetchResponse{200, "1234"});
                    else sink(r.key, detail::FetchResponse{404, {}});
                }
            };
            RemoteZarrOptions s3;
            s3.url = source;
            s3.cache_dir = cdir;
            s3.online = true;
            ZarrCache zc2(s3, mock_v2);
            check(zc2.stats().format == "v2", "S3 Zarr v2 auto-fallback failed");
            const Array a2 = zc2.crop({0, 0, 1}, {1, 2, 3});
            check(a2.data == std::vector<double>{98, 49, 100, 51}, "S3 Zarr v2 crop mismatch");
        }
    }
}
} // namespace

int main() {
    try { Directory tmp; test(tmp.root); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
