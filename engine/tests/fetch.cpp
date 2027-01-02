#include "wf/fetch.hpp"
#include "wf/arrays.hpp"
#include "wf/calibration.hpp"
#include "wf/multi_turn/track_3d.hpp"
#include "wf/render.hpp"
#include "wf/surface_audit.hpp"
#include "wf/volume_source.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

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
    // Busy-lock rejection for both detail::stage_zarr and detail::stage_zarr_batch.
    {
        auto reject_with = [](auto attempt, const char* expected_msg) {
            try { attempt(); }
            catch (const std::exception& e) {
                check(std::string(e.what()).find(expected_msg) != std::string::npos,
                      "unexpected fetch error message");
                return;
            }
            throw std::runtime_error("expected fetch rejection");
        };
        struct DirLock {
            int fd = -1;
            explicit DirLock(const Path& dir)
                : fd(::open(dir.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC | O_NOFOLLOW)) {
                check(fd >= 0, "open lock dir failed");
                check(::flock(fd, LOCK_EX | LOCK_NB) == 0, "flock lock dir failed");
            }
            ~DirLock() { if (fd >= 0) ::close(fd); }
            DirLock(const DirLock&) = delete;
            DirLock& operator=(const DirLock&) = delete;
        };

        // 1. Existing output directory held with LOCK_EX rejects both entry points (LOCK_SH | LOCK_NB).
        write(manifest, recipe(source, true, 220));
        {
            DirLock held(batch_out);
            reject_with([&]{ detail::stage_zarr(manifest, batch_out, transport); }, "fetch cache is busy");
            reject_with([&]{ detail::stage_zarr_batch(manifest, batch_out, batch_transport); }, "fetch cache is busy");
        }

        // 2. Active staging cache directory held with LOCK_EX rejects both entry points (LOCK_EX | LOCK_NB).
        const Path busy_dir = base / "busy_stage";
        fs::create_directories(busy_dir);
        const Path busy_out = busy_dir / "target.zarr";
        drop_second = true;
        reject([&]{ detail::stage_zarr_batch(manifest, busy_out, batch_transport); });
        drop_second = false;
        Path cache_dir;
        for (const auto& entry : fs::directory_iterator(busy_dir)) {
            if (entry.is_directory() && entry.path().filename().string().starts_with(".wf-fetch-")) {
                cache_dir = entry.path();
                break;
            }
        }
        check(!cache_dir.empty(), "expected staging cache directory");
        {
            DirLock held(cache_dir);
            reject_with([&]{ detail::stage_zarr(manifest, busy_out, transport); }, "fetch cache is busy");
            reject_with([&]{ detail::stage_zarr_batch(manifest, busy_out, batch_transport); }, "fetch cache is busy");
        }
    }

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

        // Isolated async prefetch_chunks test (present c/0/0/1 + sparse-404 c/1/1/0 + empty no-op).
        {
            RemoteZarrOptions pfc = ro;
            pfc.cache_dir = base / "zarr_pf_chunks";
            pfc.online = true;
            net_calls.clear();
            ZarrCache zc_pfc(pfc, mock_v3);
            net_calls.clear();
            zc_pfc.prefetch_chunks({{0, 0, 1}, {1, 1, 0}});
            zc_pfc.wait_prefetch();
            check(net_calls.size() == 2 &&
                      std::find(net_calls.begin(), net_calls.end(), "c/0/0/1") != net_calls.end() &&
                      std::find(net_calls.begin(), net_calls.end(), "c/1/1/0") != net_calls.end(),
                  "ZarrCache prefetch_chunks did not fetch requested present+sparse chunks");
            net_calls.clear();
            zc_pfc.ensure_chunks({{0, 0, 1}, {1, 1, 0}});
            check(net_calls.empty(), "ZarrCache ensure_chunks re-fetched chunks populated by prefetch_chunks");
            const Array cr4 = zc_pfc.crop({0, 0, 2}, {2, 2, 4});
            check(net_calls.empty() && cr4.data[0] == 20.0, "ZarrCache crop did not reuse prefetch_chunks data");
            ArrayReader pfc_reader(zc_pfc.local_root());
            const Array cr4_r = zc_pfc.crop({0, 0, 2}, {2, 2, 4}, pfc_reader);
            check(net_calls.empty() && !zc_pfc.is_uint8() && cr4_r.data == cr4.data,
                  "ZarrCache crop(reader) mismatch or is_uint8() wrong for float32");
            zc_pfc.prefetch_chunks({});
            zc_pfc.wait_prefetch();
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

            // Unified VolumeSource tests: local NPY + remote Zarr v2/v3 bytes(), crop(), load_all(), receipts.
            const Path u8_npy = base / "local_u8.npy";
            Array local_u8{{2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}};
            save_array(u8_npy, local_u8, "|u1");
            const Json local_cfg = parse_json(
                std::string(R"({"v":{"path":"local_u8.npy","sha256":")") + file_hash(u8_npy) + R"("}})");
            const VolumeSource vs_local = VolumeSource::open_required(local_cfg, "v", base);
            check(!vs_local.is_remote() && vs_local.shape() == std::vector<std::size_t>({2, 2, 2}),
                  "VolumeSource local open mismatch");
            std::vector<unsigned char> u8_buf(8, 0);
            vs_local.bytes({0, 0, 0}, {2, 2, 2}, u8_buf.data());
            check(u8_buf == std::vector<unsigned char>({1, 2, 3, 4, 5, 6, 7, 8}), "VolumeSource local bytes mismatch");
            vs_local.verify_pin();
            check(vs_local.remote_receipt_json().is_null(), "Local VolumeSource emitted remote receipt");
            const Json bad_cfg = parse_json(R"({"v":{"path":"local_u8.npy","sha256":"bad"}})");
            reject([&] { (void)VolumeSource::open_required(bad_cfg, "v", base); });

            // Remote uint8 bytes() through VolumeSource + ZarrCache.
            const Json rem_cfg = parse_json(
                std::string(R"({"cache_dir":"zarr_vs","online":true,"ct":{"url":")") + source + R"("}})");
            const VolumeDefaults vd = parse_volume_defaults(rem_cfg, base);
            const detail::StatusBatchTransport tr_v2 = mock_v2;
            const VolumeSource vs_rem = VolumeSource::open_required(rem_cfg, "ct", base, vd, {.pin_local = false}, &tr_v2);
            check(vs_rem.is_remote() && vs_rem.shape() == std::vector<std::size_t>({1, 2, 4}),
                  "VolumeSource remote open mismatch");
            std::vector<unsigned char> rbuf(4, 0);
            vs_rem.bytes({0, 0, 1}, {1, 2, 3}, rbuf.data());
            check(rbuf == std::vector<unsigned char>({98, 49, 100, 51}), "VolumeSource remote bytes mismatch");
            vs_rem.verify_pin();
            check(vs_rem.remote_receipt_json().at("format").str() == "v2", "VolumeSource receipt format mismatch");

            // track_3d::Volume loading from a remote Zarr v3 VolumeSource spec.
            {
                const Json mt_src = parse_json(
                    R"({"url":"https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/wsm_fibres/field_wsm_fibres.zarr","cache_dir":"zarr_mt_vol","online":true})");
                const Json mt_geo = parse_json(R"({"origin_xyz":[0,0,0],"spacing_xyz":[1,1,1]})");
                const detail::StatusBatchTransport tr_v3 = mock_v3;
                const track_3d::Volume tv(mt_src, mt_geo, base, {}, &tr_v3);
                check(tv.values.shape == std::vector<std::size_t>({4, 4, 4}) && tv.values.data[0] == 10.0,
                      "track_3d::Volume remote Zarr v3 load mismatch");
            }

            // Surface-aware sparse ZarrCache::ensure_chunks downloads ONLY requested in-bounds chunks,
            // skips OOB coordinates safely, and offline cache hits never evict cached files.
            {
                RemoteZarrOptions sp_opt;
                sp_opt.url = source;
                sp_opt.cache_dir = base / "zarr_sparse_chunks";
                sp_opt.online = true;
                ZarrCache sp_cache(sp_opt, mock_v2);
                sp_cache.ensure_chunks({{0, 0, 1}, {0, 0, 1}, {99, 0, 0}, {0, 0, 99}});
                const auto st = sp_cache.stats();
                check(st.chunks_downloaded == 1 && st.chunks_hit == 0,
                      "ensure_chunks should fetch only the deduplicated in-bounds sparse chunk list");
                check(!fs::exists(sp_cache.local_root() / "0.0.0"),
                      "ensure_chunks must not fetch unrequested chunks");
                // Fetch 0.0.0 too so cache has 8 bytes total, then reopen offline with max_cache_bytes=4:
                // offline cache hits must NEVER delete cached files.
                sp_cache.ensure_chunks({{0, 0, 0}});
                check(fs::exists(sp_cache.local_root() / "0.0.0") &&
                      fs::exists(sp_cache.local_root() / "0.0.1"),
                      "expected both chunks cached before offline test");
                RemoteZarrOptions sp_off = sp_opt;
                sp_off.online = false;
                sp_off.max_cache_bytes = 4;
                ZarrCache sp_off_cache(sp_off);
                sp_off_cache.ensure_chunks({{0, 0, 1}});
                check(fs::exists(sp_off_cache.local_root() / "0.0.0") &&
                      fs::exists(sp_off_cache.local_root() / "0.0.1"),
                      "offline ZarrCache hit must never evict cached chunks");
                // Deferred eviction: online prefetch_crop (allow_evict=false) sets eviction_pending,
                // and the next online crop() hit evicts excess chunks to honor max_cache_bytes.
                RemoteZarrOptions sp_pf = sp_opt;
                sp_pf.cache_dir = base / "zarr_pf_evict";
                sp_pf.online = true;
                sp_pf.max_cache_bytes = 4;
                ZarrCache sp_pf_cache(sp_pf, mock_v2);
                sp_pf_cache.ensure_chunks({{0, 0, 0}});
                sp_pf_cache.prefetch_crop({0, 0, 2}, {1, 2, 4});
                sp_pf_cache.wait_prefetch();
                check(fs::exists(sp_pf_cache.local_root() / "0.0.0") &&
                      fs::exists(sp_pf_cache.local_root() / "0.0.1"),
                      "prefetch_crop should defer eviction until next allow_evict call");
                (void)sp_pf_cache.crop({0, 0, 2}, {1, 2, 4});
                check(!fs::exists(sp_pf_cache.local_root() / "0.0.0") &&
                      fs::exists(sp_pf_cache.local_root() / "0.0.1"),
                      "deferred LRU eviction should run on first allow_evict hit after prefetch");
            }
        }

        // End-to-end offline mock-transport tests for audit-surface and calibrate-spiral via VolumeSource.
        {
            const Path e2e = base / "e2e_remote";
            fs::create_directories(e2e);
            const Geometry geo{{-30, 20, 7}, {2, 3, 4}};
            Array ct_arr{{4, 4, 8}, {}}, field_arr{{4, 4, 8}, {}}, mask_arr{{4, 4, 8}, {}};
            for (int z = 0; z < 4; ++z)
                for (int y = 0; y < 4; ++y)
                    for (int x = 0; x < 8; ++x) {
                        ct_arr.data.push_back(double(x + 10 * y + 50 * z));
                        field_arr.data.push_back(double(2 * z));
                        mask_arr.data.push_back(1.0);
                    }
            Grid chart;
            chart.xyz.shape = chart.normals.shape = {3, 4, 3};
            chart.mask.shape = {3, 4};
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 4; ++x) {
                    chart.xyz.data.insert(chart.xyz.data.end(), {-28. + 2. * x, 20. + 2. * y, 13.});
                    chart.normals.data.insert(chart.normals.data.end(), {0, 0, 1});
                    chart.mask.data.push_back(1);
                }
            export_tifxyz(e2e / "plane", chart, geo, ct_arr, {0, 3});

            auto pack_f32_arr = [](const Array& a) {
                std::string raw(a.data.size() * 4, '\0');
                for (std::size_t i = 0; i < a.data.size(); ++i) {
                    const float v = static_cast<float>(a.data[i]);
                    std::memcpy(raw.data() + 4 * i, &v, 4);
                }
                return raw;
            };
            auto pack_u8_arr = [](const Array& a) {
                std::string raw(a.data.size(), '\0');
                for (std::size_t i = 0; i < a.data.size(); ++i)
                    raw[i] = static_cast<char>(static_cast<unsigned char>(a.data[i]));
                return raw;
            };
            const std::string meta_f32 =
                R"({"zarr_format":3,"node_type":"array","shape":[4,4,8],"data_type":"float32",)"
                R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4,8]}},)"
                R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"fill_value":"NaN"})";
            const std::string meta_u8_v2 =
                R"({"zarr_format":2,"shape":[4,4,8],"chunks":[4,4,8],"dtype":"|u1",)"
                R"("compressor":null,"filters":null,"fill_value":0,"order":"C"})";
            const std::string field_url = "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/e2e/field.zarr";
            const std::string mask_url = "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/e2e/mask.zarr";
            const std::string ct_url = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/e2e_ct.zarr/0";
            const std::string field_bytes = pack_f32_arr(field_arr);
            const std::string mask_bytes = pack_u8_arr(mask_arr);
            const std::string ct_bytes = pack_u8_arr(ct_arr);
            const std::string mask_meta_v3 =
                R"({"zarr_format":3,"node_type":"array","shape":[4,4,8],"data_type":"uint8",)"
                R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4,8]}},)"
                R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"fill_value":0})";

            const detail::StatusBatchTransport e2e_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                            const detail::StatusBatchSink& sink) {
                for (const auto& r : reqs) {
                    if (r.url.find("/field.zarr/") != std::string::npos) {
                        if (r.key == "zarr.json") sink(r.key, detail::FetchResponse{200, meta_f32});
                        else if (r.key == "c/0/0/0") sink(r.key, detail::FetchResponse{200, field_bytes});
                        else sink(r.key, detail::FetchResponse{404, {}});
                    } else if (r.url.find("/mask.zarr/") != std::string::npos) {
                        if (r.key == "zarr.json") sink(r.key, detail::FetchResponse{200, mask_meta_v3});
                        else if (r.key == "c/0/0/0") sink(r.key, detail::FetchResponse{200, mask_bytes});
                        else sink(r.key, detail::FetchResponse{404, {}});
                    } else if (r.url.find("e2e_ct.zarr") != std::string::npos) {
                        if (r.key == ".zarray") sink(r.key, detail::FetchResponse{200, meta_u8_v2});
                        else if (r.key == "0.0.0") sink(r.key, detail::FetchResponse{200, ct_bytes});
                        else sink(r.key, detail::FetchResponse{404, {}});
                    } else {
                        sink(r.key, detail::FetchResponse{404, {}});
                    }
                }
            };

            const Path audit_cfg = e2e / "audit.json";
            {
                std::ofstream(audit_cfg) << Json(Json::Object{
                    {"schema", Json(std::string("sprezzatura-surface-audit-v1"))},
                    {"cache_dir", Json(std::string("cache"))},
                    {"online", Json(true)},
                    {"tifxyz", Json(std::string("plane"))},
                    {"ct", Json(Json::Object{{"url", Json(ct_url)}})},
                    {"field", Json(Json::Object{{"url", Json(field_url)}})},
                    {"mask", Json(Json::Object{{"url", Json(mask_url)}})},
                    {"grid", parse_json(R"({"origin_xyz":[-30,20,7],"spacing_xyz":[2,3,4],"shape_zyx":[4,4,8]})")},
                    {"sheet_step", parse_json("2")},
                    {"level", parse_json("3")},
                    {"pitch_um", parse_json("2")},
                    {"max_stretch", parse_json("1.01")},
                    {"max_error_sheets", parse_json("0.000001")},
                }).dump();
            }
            const auto audit_rep = parse_json(detail::audit_surface_with_transport(audit_cfg, e2e / "audit_out", e2e_tr));
            check(audit_rep.at("status").str() == "NUMERICAL_CHECKS_PASSED" &&
                  audit_rep.has("remote_sources") &&
                  audit_rep.at("remote_sources").has("ct") &&
                  audit_rep.at("remote_sources").has("field") &&
                  audit_rep.at("remote_sources").has("mask"),
                  "Remote audit-surface did not pass or record remote_sources");

            // Replay audit-surface strictly offline (online: false, no transport) from disk cache!
            const Path audit_off = e2e / "audit_off.json";
            {
                auto j = read_json(audit_cfg).object();
                j["online"] = Json(false);
                std::ofstream(audit_off) << Json(std::move(j)).dump();
            }
            const auto audit_off_rep = parse_json(audit_surface(audit_off, e2e / "audit_off_out"));
            check(audit_off_rep.at("status").str() == "NUMERICAL_CHECKS_PASSED" &&
                  audit_off_rep.at("remote_sources").at("field").at("chunks_downloaded").size_value() == 0,
                  "Offline cached audit-surface replay failed");

            // Remote calibrate-spiral (explicit umbilicus + remote field/mask/ct) + offline cache replay!
            const Path cal_cfg = e2e / "cal.json";
            {
                std::ofstream(cal_cfg) << Json(Json::Object{
                    {"cache_dir", Json(std::string("cache"))},
                    {"online", Json(true)},
                    {"field", Json(Json::Object{{"url", Json(field_url)}})},
                    {"mask", Json(Json::Object{{"url", Json(mask_url)}})},
                    {"ct", Json(Json::Object{{"url", Json(ct_url)}})},
                    {"origin_xyz_um", parse_json("[-30,20,7]")},
                    {"spacing_xyz_um", parse_json("[2,3,4]")},
                    {"geometry_sheet_step", parse_json("2")},
                    {"umbilicus", parse_json("[[-22,24,7],[-22,24,19]]")},
                    {"settings", parse_json(R"({"fibre_r_min_um":2,"ct_planes":2,"ct_window_um":12,"min_pitch_um":4,"max_pitch_um":12})")},
                }).dump();
            }
            const auto cal_rep = parse_json(detail::calibrate_spiral_with_transport(cal_cfg, e2e / "cal_out", e2e_tr));
            check(cal_rep.has("remote_sources") &&
                  cal_rep.at("remote_sources").has("field") &&
                  cal_rep.at("remote_sources").has("mask") &&
                  cal_rep.at("remote_sources").has("ct"),
                  "Remote calibrate-spiral did not record remote_sources");
            const Path cal_off = e2e / "cal_off.json";
            {
                auto j = read_json(cal_cfg).object();
                j["online"] = Json(false);
                std::ofstream(cal_off) << Json(std::move(j)).dump();
            }
            const auto cal_off_rep = parse_json(calibrate_spiral(cal_off, e2e / "cal_off_out"));
            check(cal_off_rep.at("remote_sources").at("field").at("chunks_downloaded").size_value() == 0,
                  "Offline cached calibrate-spiral replay failed");

            // Review regressions (P1-1..P1-3, P2-5..P2-7):
            // 1. Bidirectional overlap rejection BEFORE ZarrCache creates cache_dir inside output!
            {
                const Path out_target = e2e / "never_created_out";
                const Json bad_cache_cfg = parse_json(
                    std::string(R"({"cache_dir":"never_created_out/sub","online":true,"ct":{"url":")") + ct_url + R"("}})");
                const VolumeDefaults vd_bad = parse_volume_defaults(bad_cache_cfg, e2e);
                reject([&] {
                    (void)VolumeSource::open_required(bad_cache_cfg, "ct", e2e, vd_bad,
                                                      {.pin_local = false, .forbidden_output = out_target}, &e2e_tr);
                });
                check(!fs::exists(out_target), "ZarrCache created cache_dir inside forbidden output");
            }
            // 2. audit-surface rejects local {path} object missing sha256.
            {
                const Path bad_audit = e2e / "audit_no_sha.json";
                auto j = read_json(audit_cfg).object();
                save_array(e2e / "local_field.npy", field_arr);
                j["field"] = parse_json(R"({"path":"local_field.npy"})");
                std::ofstream(bad_audit) << Json(std::move(j)).dump();
                reject([&] { (void)detail::audit_surface_with_transport(bad_audit, e2e / "audit_no_sha_out", e2e_tr); });
                check(!fs::exists(e2e / "audit_no_sha_out"), "Rejected audit created output");
            }
            // 3. multi_turn require_volume_pin_spec rejects plain string and unpinned remote {url}.
            {
                reject([&] { track_3d::require_volume_pin_spec(Json(std::string("ct.npy")), "need object"); });
                reject([&] { track_3d::require_volume_pin_spec(parse_json(R"({"path":"ct.npy"})"), "need sha256"); });
                reject([&] { track_3d::require_volume_pin_spec(parse_json(std::string(R"({"url":")") + ct_url + R"("})"), "need pin"); });
                track_3d::require_volume_pin_spec(
                    parse_json(std::string(R"({"url":")") + ct_url + R"(","zarray_sha256":")" + std::string(64, 'a') + R"("})"), "ok");
            }
            // 4. VolumeSource negative options (pin_count > 1, missing cache_dir, disallowed lo/hi, post-open mutation).
            {
                reject([&] {
                    (void)VolumeSource::open_spec(
                        parse_json(std::string(R"({"url":")") + ct_url + R"(","cache_dir":"c","zarr_json_sha256":"a","zarray_sha256":"b"})"),
                        "ct", e2e, {}, {}, &e2e_tr);
                });
                reject([&] {
                    (void)VolumeSource::open_spec(
                        parse_json(std::string(R"({"url":")") + ct_url + R"(","cache_dir":"c","zarray_sha256":""})"),
                        "ct", e2e, {}, {}, &e2e_tr);
                });
                reject([&] {
                    (void)VolumeSource::open_spec(parse_json(std::string(R"({"url":")") + ct_url + R"("})"),
                                                  "ct", e2e, {}, {}, &e2e_tr);
                });
                reject([&] {
                    (void)VolumeSource::open_spec(parse_json(R"({"path":"local_field.npy","lo":[0,0,0]})"),
                                                  "ct", e2e, {}, {.pin_local = false, .allow_crop_keys = false});
                });
                const Path mut_file = e2e / "mut.npy";
                save_array(mut_file, field_arr);
                const VolumeSource vs_mut = VolumeSource::open_local(mut_file, true);
                vs_mut.verify_pin();
                Array altered = field_arr;
                altered.data[0] += 99.0;
                fs::remove(mut_file);
                save_array(mut_file, altered);
                reject([&] { vs_mut.verify_pin(); });
            }
            // 5. Remote bytes() with sparse 404 non-zero fill_value + offline absent_chunk_reads() + concurrent LRU bytes() + non-uint8 rejection.
            {
                const std::string sparse_u8_meta =
                    R"({"zarr_format":3,"node_type":"array","shape":[2,2,4],"data_type":"uint8",)"
                    R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2,2]}},)"
                    R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                    R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"fill_value":77})";
                const std::string sp_url = "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/e2e/sparse_u8.zarr";
                const std::string present_chunk(8, '\x05');
                const detail::StatusBatchTransport sp_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                               const detail::StatusBatchSink& sink) {
                    for (const auto& r : reqs) {
                        if (r.key == "zarr.json") sink(r.key, detail::FetchResponse{200, sparse_u8_meta});
                        else if (r.key == "c/0/0/0") sink(r.key, detail::FetchResponse{200, present_chunk});
                        else sink(r.key, detail::FetchResponse{404, {}}); // c/0/0/1 -> sparse 404 with fill_value=77!
                    }
                };
                const Json sp_cfg = parse_json(
                    std::string(R"({"cache_dir":"sp_cache","online":true,"max_cache_bytes":8,"v":{"url":")") + sp_url + R"("}})");
                const VolumeDefaults sp_def = parse_volume_defaults(sp_cfg, e2e);
                const VolumeSource sp_vs = VolumeSource::open_required(sp_cfg, "v", e2e, sp_def, {.pin_local = false}, &sp_tr);
                check(sp_vs.cache() && sp_vs.cache()->is_uint8(), "ZarrCache::is_uint8() must be true for uint8 Zarr v3");
                std::vector<unsigned char> sp_buf(16, 0);
                sp_vs.bytes({0, 0, 0}, {2, 2, 4}, sp_buf.data());
                check(sp_buf[0] == 5 && sp_buf[2] == 77 && sp_vs.absent_chunk_reads() == 1,
                      "Sparse 404 uint8 non-zero fill_value or absent_chunk_reads mismatch");

                // Concurrent multi-threaded bytes() under tight max_cache_bytes LRU.
                std::atomic<bool> mt_bytes_fail{false};
                std::vector<std::thread> bthreads;
                for (int t = 0; t < 6; ++t) {
                    bthreads.emplace_back([&, t]() {
                        try {
                            std::vector<unsigned char> buf(16, 0);
                            for (int it = 0; it < 12; ++it) {
                                sp_vs.bytes({0, 0, 0}, {2, 2, 4}, buf.data());
                                if (buf[0] != 5 || buf[2] != 77) mt_bytes_fail = true;
                            }
                        } catch (...) { mt_bytes_fail = true; }
                    });
                }
                for (auto& th : bthreads) th.join();
                check(!mt_bytes_fail.load(), "Concurrent VolumeSource::bytes() raced with LRU eviction");

                // Offline replay must still fill 77 and increment absent_chunk_reads().
                const Json sp_off_cfg = parse_json(
                    std::string(R"({"cache_dir":"sp_cache","online":false,"v":{"url":")") + sp_url + R"("}})");
                const VolumeDefaults sp_off_def = parse_volume_defaults(sp_off_cfg, e2e);
                const VolumeSource sp_off = VolumeSource::open_required(sp_off_cfg, "v", e2e, sp_off_def, {.pin_local = false});
                std::fill(sp_buf.begin(), sp_buf.end(), 0);
                sp_off.bytes({0, 0, 0}, {2, 2, 4}, sp_buf.data());
                check(sp_buf[0] == 5 && sp_buf[2] == 77 && sp_off.absent_chunk_reads() == 1,
                      "Offline sparse 404 uint8 bytes() or absent_chunk_reads mismatch");

                // Non-uint8 float32 remote Zarr must reject bytes() upfront before downloading chunks.
                std::size_t f32_chunk_fetches = 0;
                const detail::StatusBatchTransport f32_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                                const detail::StatusBatchSink& sink) {
                    for (const auto& r : reqs) {
                        if (r.key == "zarr.json") sink(r.key, detail::FetchResponse{200, meta_f32});
                        else { ++f32_chunk_fetches; sink(r.key, detail::FetchResponse{404, {}}); }
                    }
                };
                const VolumeSource f32_vs = VolumeSource::open_spec(
                    parse_json(std::string(R"({"url":")") + field_url + R"(","cache_dir":"f32_no_dl","online":true})"),
                    "f32", e2e, {}, {.pin_local = false}, &f32_tr);
                std::vector<unsigned char> dummy(8, 0);
                reject([&] { f32_vs.bytes({0, 0, 0}, {2, 2, 2}, dummy.data()); });
                check(f32_chunk_fetches == 0, "Non-uint8 remote bytes() downloaded chunks before rejecting dtype");
            }
            // 6. Remote Zarr v3 sharding_indexed with HTTP Range index + CRC32C + inner chunk streaming + offline replay.
            {
                const std::string shard_meta =
                    R"({"zarr_format":3,"node_type":"array","shape":[2,2,4],"data_type":"float32",)"
                    R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2,4]}},)"
                    R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                    R"("codecs":[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2,2],)"
                    R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],)"
                    R"("index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}],)"
                    R"("index_location":"end"}}],"fill_value":0.0})";
                // Build shard c/0/0/0 with 2 inner chunks: chunk 0 = 32 bytes (values 42..49), chunk 1 = absent sentinel!
                std::string shard_blob = pack_f32_chunk(42.0f); // offset 0, len 32
                std::string idx(36, '\0');
                auto put_le64 = [&](std::size_t pos, std::uint64_t v) {
                    for (unsigned i = 0; i < 8; ++i) idx[pos + i] = static_cast<char>((v >> (8u * i)) & 0xffu);
                };
                put_le64(0, 0);
                put_le64(8, 32);
                put_le64(16, std::numeric_limits<std::uint64_t>::max());
                put_le64(24, std::numeric_limits<std::uint64_t>::max());
                // Castagnoli CRC32C over first 32 bytes of index.
                std::uint32_t crc = 0xffffffffu;
                for (std::size_t i = 0; i < 32; ++i) {
                    crc ^= static_cast<unsigned char>(idx[i]);
                    for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ ((crc & 1u) ? 0x82f63b78u : 0u);
                }
                crc = ~crc;
                for (unsigned i = 0; i < 4; ++i) idx[32 + i] = static_cast<char>((crc >> (8u * i)) & 0xffu);
                shard_blob += idx;

                const std::string sh_url = "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/e2e/sharded.zarr";
                std::vector<std::string> sh_ranges;
                const detail::StatusBatchTransport sh_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                               const detail::StatusBatchSink& sink) {
                    for (const auto& r : reqs) {
                        if (r.key == "zarr.json") {
                            sink(r.key, detail::FetchResponse{200, shard_meta});
                            continue;
                        }
                        sh_ranges.push_back(r.range);
                        if (!r.range.empty() && r.range[0] == '-') {
                            const std::size_t n = std::stoull(r.range.substr(1));
                            sink(r.key, detail::FetchResponse{206, shard_blob.substr(shard_blob.size() - n, n)});
                        } else {
                            const auto dash = r.range.find('-');
                            const std::size_t a = std::stoull(r.range.substr(0, dash));
                            const std::size_t b = std::stoull(r.range.substr(dash + 1));
                            sink(r.key, detail::FetchResponse{206, shard_blob.substr(a, b - a + 1)});
                        }
                    }
                };
                const VolumeSource sh_vs = VolumeSource::open_spec(
                    parse_json(std::string(R"({"url":")") + sh_url + R"(","cache_dir":"sh_cache","online":true})"),
                    "sharded", e2e, {}, {.pin_local = false}, &sh_tr);
                check(sh_vs.chunks() == std::vector<std::size_t>({2, 2, 2}), "Sharded Zarr inner chunk shape mismatch");
                const Array sh_crop = sh_vs.crop({0, 0, 0}, {2, 2, 4});
                check(sh_crop.data[0] == 42.0 && sh_crop.data[2] == 0.0, "Sharded Zarr crop/absent fill mismatch");
                check(sh_ranges == std::vector<std::string>({"-36", "0-31"}), "Sharded Zarr Range sequence mismatch");
                sh_vs.verify_pin();
                // Offline replay from materialized inner-chunk cache + .remote_zarr.json pin!
                const VolumeSource sh_off = VolumeSource::open_spec(
                    parse_json(std::string(R"({"url":")") + sh_url + R"(","cache_dir":"sh_cache","online":false})"),
                    "sharded", e2e, {}, {.pin_local = false});
                const Array sh_crop2 = sh_off.crop({0, 0, 0}, {2, 2, 4});
                check(sh_crop2.data[0] == 42.0 && sh_crop2.data[2] == 0.0, "Offline sharded Zarr replay failed");
                sh_off.verify_pin();

                // P1-3: Tampering materialized zarr.json must fail verify_pin() and reopen.
                const Path mat_json = sh_vs.path() / "zarr.json";
                const std::string orig_mat = [&] {
                    std::ifstream f(mat_json, std::ios::binary);
                    return std::string(std::istreambuf_iterator<char>(f), {});
                }();
                {
                    std::ofstream f(mat_json, std::ios::binary | std::ios::trunc);
                    f << orig_mat << " ";
                }
                reject([&] { sh_off.verify_pin(); });
                reject([&] {
                    (void)VolumeSource::open_spec(
                        parse_json(std::string(R"({"url":")") + sh_url + R"(","cache_dir":"sh_cache","online":false})"),
                        "sharded", e2e, {}, {.pin_local = false});
                });
                {
                    std::ofstream f(mat_json, std::ios::binary | std::ios::trunc);
                    f << orig_mat;
                }
                sh_off.verify_pin();

                // P0-1: Truncated on-disk .shard_idx must fail cleanly (no heap over-read!).
                const Path idx_file = sh_vs.path() / ".shard_idx/c/0/0/0";
                const std::string orig_idx = [&] {
                    std::ifstream f(idx_file, std::ios::binary);
                    return std::string(std::istreambuf_iterator<char>(f), {});
                }();
                fs::remove(sh_vs.path() / "c/0/0/0");
                {
                    std::ofstream f(idx_file, std::ios::binary | std::ios::trunc);
                    f << orig_idx.substr(0, 5);
                }
                reject([&] { (void)sh_vs.crop({0, 0, 0}, {2, 2, 2}); });
                {
                    std::ofstream f(idx_file, std::ios::binary | std::ios::trunc);
                    f << orig_idx;
                }

                // P2-7: index_location="start" (no crc32c), 2x2x2 multi-axis inner chunks, uint8 bytes() + LRU,
                // whole-shard 404, and invalid offset (< shard_index_bytes) rejection.
                const std::string start_meta =
                    R"({"zarr_format":3,"node_type":"array","shape":[4,4,8],"data_type":"uint8",)"
                    R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4,4]}},)"
                    R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                    R"("codecs":[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2,2],)"
                    R"("codecs":[{"name":"bytes"}],)"
                    R"("index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}],)"
                    R"("index_location":"start"}}],"fill_value":19})";
                // 2x2x2 = 8 inner chunks -> 128-byte start index followed by 8 x 8-byte uint8 chunks (total 192 B).
                std::string start_shard(128, '\0');
                for (std::size_t i = 0; i < 8; ++i) {
                    const std::uint64_t off = 128u + i * 8u;
                    const std::uint64_t len = 8u;
                    for (unsigned b = 0; b < 8; ++b) {
                        start_shard[i * 16 + b] = static_cast<char>((off >> (8u * b)) & 0xffu);
                        start_shard[i * 16 + 8 + b] = static_cast<char>((len >> (8u * b)) & 0xffu);
                    }
                }
                for (std::size_t i = 0; i < 8; ++i) start_shard.append(8, static_cast<char>(10 + i));

                const std::string st_url = "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/e2e/start_u8.zarr";
                std::size_t idx_fetches = 0;
                const detail::StatusBatchTransport st_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                               const detail::StatusBatchSink& sink) {
                    for (const auto& r : reqs) {
                        if (r.key == "zarr.json") {
                            sink(r.key, detail::FetchResponse{200, start_meta});
                            continue;
                        }
                        if (r.url.ends_with("/c/0/0/1")) {
                            sink(r.key, detail::FetchResponse{404, {}}); // whole shard 404 -> fill_value 19!
                            continue;
                        }
                        if (r.range == "0-127") ++idx_fetches;
                        const auto dash = r.range.find('-');
                        const std::size_t a = std::stoull(r.range.substr(0, dash));
                        const std::size_t b = std::stoull(r.range.substr(dash + 1));
                        sink(r.key, detail::FetchResponse{206, start_shard.substr(a, b - a + 1)});
                    }
                };
                const VolumeSource st_vs = VolumeSource::open_spec(
                    parse_json(std::string(R"({"url":")") + st_url + R"(","cache_dir":"st_cache","online":true,"max_cache_bytes":8})"),
                    "start_u8", e2e, {}, {.pin_local = false}, &st_tr);
                std::vector<unsigned char> sb1(8, 0), sb2(8, 0), sb3(8, 0);
                // Inner chunk (lz=1, ly=1, lx=1) -> linear index 7 -> value 17!
                st_vs.bytes({2, 2, 2}, {4, 4, 4}, sb1.data());
                check(sb1[0] == 17, "Multi-axis 2x2x2 sharded inner chunk indexing mismatch");
                // Inner chunk (0,0,0) -> value 10 (evicts chunk 7 under 8B LRU, keeps .shard_idx!).
                st_vs.bytes({0, 0, 0}, {2, 2, 2}, sb2.data());
                check(sb2[0] == 10 && idx_fetches == 1, "LRU evicted .shard_idx or re-fetched index");
                // Whole-shard 404 at c/0/0/1 (x=4..6) -> fill_value 19!
                st_vs.bytes({0, 0, 4}, {2, 2, 6}, sb3.data());
                check(sb3[0] == 19 && st_vs.absent_chunk_reads() == 1, "Whole-shard 404 fill_value mismatch");

                // Negative cases: bad CRC32C, off < shard_index_bytes on start index, HTTP 200 on ranged fetch,
                // non-divisible shard_shape, big-endian index.
                const std::string bad_crc_blob = [&] {
                    std::string s = shard_blob;
                    s.back() ^= 0xff;
                    return s;
                }();
                const detail::StatusBatchTransport bad_crc_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                                    const detail::StatusBatchSink& sink) {
                    for (const auto& r : reqs) {
                        if (r.key == "zarr.json") sink(r.key, detail::FetchResponse{200, shard_meta});
                        else sink(r.key, detail::FetchResponse{206, bad_crc_blob.substr(bad_crc_blob.size() - 36, 36)});
                    }
                };
                const VolumeSource bad_crc_vs = VolumeSource::open_spec(
                    parse_json(std::string(R"({"url":")") + sh_url + R"(","cache_dir":"bad_crc_cache","online":true})"),
                    "bad_crc", e2e, {}, {.pin_local = false}, &bad_crc_tr);
                reject([&] { (void)bad_crc_vs.crop({0, 0, 0}, {2, 2, 2}); });

                // Reject HTTP 200 on ranged shard index fetch.
                const detail::StatusBatchTransport http200_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                                    const detail::StatusBatchSink& sink) {
                    for (const auto& r : reqs) {
                        if (r.key == "zarr.json") sink(r.key, detail::FetchResponse{200, shard_meta});
                        else sink(r.key, detail::FetchResponse{200, shard_blob.substr(shard_blob.size() - 36, 36)});
                    }
                };
                const VolumeSource http200_vs = VolumeSource::open_spec(
                    parse_json(std::string(R"({"url":")") + sh_url + R"(","cache_dir":"http200_cache","online":true})"),
                    "http200", e2e, {}, {.pin_local = false}, &http200_tr);
                reject([&] { (void)http200_vs.crop({0, 0, 0}, {2, 2, 2}); });

                // Reject start-index inner chunk with off < shard_index_bytes (overlapping header).
                std::string bad_off_idx(128, '\0');
                bad_off_idx[8] = 8; // off=0 < 128, nbytes=8!
                const detail::StatusBatchTransport bad_off_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                                    const detail::StatusBatchSink& sink) {
                    for (const auto& r : reqs) {
                        if (r.key == "zarr.json") sink(r.key, detail::FetchResponse{200, start_meta});
                        else sink(r.key, detail::FetchResponse{206, bad_off_idx});
                    }
                };
                const VolumeSource bad_off_vs = VolumeSource::open_spec(
                    parse_json(std::string(R"({"url":")") + st_url + R"(","cache_dir":"bad_off_cache","online":true})"),
                    "bad_off", e2e, {}, {.pin_local = false}, &bad_off_tr);
                reject([&] { (void)bad_off_vs.crop({0, 0, 0}, {2, 2, 2}); });

                // Reject non-divisible shard_shape and big-endian index_codecs.
                const std::string nondiv_meta =
                    R"({"zarr_format":3,"node_type":"array","shape":[3,3,3],"data_type":"float32",)"
                    R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[3,3,3]}},)"
                    R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                    R"("codecs":[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2,2],)"
                    R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],)"
                    R"("index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}}],"fill_value":0.0})";
                const detail::StatusBatchTransport nondiv_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                                   const detail::StatusBatchSink& sink) {
                    for (const auto& r : reqs) sink(r.key, detail::FetchResponse{200, nondiv_meta});
                };
                reject([&] {
                    (void)VolumeSource::open_spec(
                        parse_json(std::string(R"({"url":")") + sh_url + R"(","cache_dir":"nondiv_cache","online":true})"),
                        "nondiv", e2e, {}, {.pin_local = false}, &nondiv_tr);
                });
            }

            // Zarr v3 manifest support in fetch-zarr (stage_zarr_batch with zarr_json_sha256 and c/... keys)
            {
                const std::string v3_meta =
                    R"({"zarr_format":3,"node_type":"array","shape":[1,2,4],"data_type":"uint8",)"
                    R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,2,2]}},)"
                    R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                    R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"fill_value":0})";
                const Path v3_meta_file = base / "v3_meta_hash.json";
                write(v3_meta_file, v3_meta);
                const std::string v3_sha = file_hash(v3_meta_file);
                const Path v3_manifest = base / "v3_fetch.json";
                write(v3_manifest,
                      std::string(R"({"schema":"sprezzatura-zarr-fetch-v1","source":")") + source +
                          R"(","zarr_json_sha256":")" + v3_sha +
                          R"(","lo_zyx":[0,0,1],"hi_zyx":[1,2,3],"max_bytes":2048,"chunks":{)" +
                          R"("c/0/0/0":"88d4266fd4e6338d13b845fcf289579d209c897823b9217da3e161936f031589",)" +
                          R"("c/0/0/1":"03ac674216f3e15c761ee1a5e255f067953623c8b388b4459e13f978d7c846f4"}})");
                const Path v3_out = base / "staged_v3.zarr";
                detail::stage_zarr_batch(
                    v3_manifest, v3_out,
                    [&](const std::vector<detail::FetchRequest>& reqs, const detail::BatchSink& sink) {
                        for (const auto& r : reqs) {
                            if (r.key == "zarr.json") sink(r.key, std::string(v3_meta));
                            else if (r.key == "c/0/0/0") sink(r.key, "abcd");
                            else if (r.key == "c/0/0/1") sink(r.key, "1234");
                            else throw std::runtime_error("unexpected v3 key: " + r.key);
                        }
                    });
                check(load_crop(v3_out, {0, 0, 1}, {1, 2, 3}).data == std::vector<double>{98, 49, 100, 51},
                      "staged Zarr v3 fetch crop mismatch");
                // Offline re-verification of staged Zarr v3 directory succeeds!
                fetch_zarr(v3_manifest, v3_out, false);
            }

            // In-memory LRU index & byte counter regression test:
            // - Startup seeding on a 2,500-chunk pre-populated disk cache
            // - O(1) MRU promotion on cache hit without utimensat
            // - Concurrent eviction under 8 reader threads calling bytes()
            // - max_cache_bytes enforcement, pinned chunk survival, metadata preservation
            // - O(1) eviction scaling (N=100 vs N=2,500) so reverting to O(N log N) scan fails
            {
                using Clock = std::chrono::steady_clock;
                constexpr std::size_t CHUNK_BYTES = 8;
                constexpr std::size_t TOTAL_CHUNKS = 3000;
                constexpr std::size_t LARGE_N = 2500;
                constexpr std::size_t SMALL_N = 100;
                constexpr std::size_t SCALE_ITERS = 20;

                const std::string lru_meta =
                    R"({"zarr_format":3,"node_type":"array","shape":[2,2,6000],"data_type":"uint8",)"
                    R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2,2]}},)"
                    R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                    R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"fill_value":0})";

                auto chunk_byte_val = [](std::size_t cx) -> unsigned char {
                    return static_cast<unsigned char>((cx % 250) + 1);
                };
                auto make_lru_transport = [&](const std::string& meta_str) -> detail::StatusBatchTransport {
                    return [meta_str, chunk_byte_val](const std::vector<detail::FetchRequest>& reqs,
                                                      const detail::StatusBatchSink& sink) {
                        for (const auto& r : reqs) {
                            if (r.key == "zarr.json") {
                                sink(r.key, detail::FetchResponse{200, meta_str});
                            } else if (r.key.starts_with("c/0/0/")) {
                                const std::size_t cx = std::stoull(r.key.substr(6));
                                sink(r.key, detail::FetchResponse{
                                                200, std::string(CHUNK_BYTES, static_cast<char>(chunk_byte_val(cx)))});
                            } else {
                                sink(r.key, detail::FetchResponse{404, {}});
                            }
                        }
                    };
                };
                const auto lru_tr = make_lru_transport(lru_meta);

                auto prepopulate_cache = [&](const Path& cache_dir, const std::string& url, std::size_t n_chunks) {
                    RemoteZarrOptions init_opt;
                    init_opt.url = url;
                    init_opt.cache_dir = cache_dir;
                    init_opt.online = true;
                    init_opt.max_cache_bytes = 0;
                    ZarrCache init_zc(init_opt, lru_tr);
                    const Path chunk_dir = init_zc.local_root() / "c/0/0";
                    fs::create_directories(chunk_dir);
                    const std::time_t base_sec = 1'700'000'000;
                    for (std::size_t i = 0; i < n_chunks; ++i) {
                        const Path p = chunk_dir / std::to_string(i);
                        write(p, std::string(CHUNK_BYTES, static_cast<char>(chunk_byte_val(i))));
                        struct timespec ts[2]{};
                        ts[0].tv_sec = base_sec + static_cast<std::time_t>(i);
                        ts[1].tv_sec = base_sec + static_cast<std::time_t>(i);
                        (void)::utimensat(AT_FDCWD, p.c_str(), ts, AT_SYMLINK_NOFOLLOW);
                    }
                    // Also place an .absent marker to verify internal dirs are never counted or evicted.
                    const Path abs_dir = init_zc.local_root() / ".absent/c/0/0";
                    fs::create_directories(abs_dir);
                    write(abs_dir / std::to_string(TOTAL_CHUNKS - 1), "");
                    return init_zc.local_root();
                };

                auto disk_chunk_bytes = [](const Path& local_root) -> std::size_t {
                    std::size_t total = 0;
                    for (auto it = fs::recursive_directory_iterator(local_root);
                         it != fs::recursive_directory_iterator(); ++it) {
                        const Path rel = it->path().lexically_relative(local_root);
                        if (rel.empty()) continue;
                        const std::string top = rel.begin()->string();
                        if (top == ".staging" || top == ".absent" || top == ".shard_idx" ||
                            top == ".remote_zarr.json" || top == "zarr.json" || top == ".zarray") {
                            if (it->is_directory()) it.disable_recursion_pending();
                            continue;
                        }
                        if (it->is_regular_file()) total += static_cast<std::size_t>(it->file_size());
                    }
                    return total;
                };

                const std::string large_url =
                    "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/test/lru_large.zarr";
                const Path large_dir = base / "zarr_lru_large";
                const Path large_root = prepopulate_cache(large_dir, large_url, LARGE_N);

                RemoteZarrOptions large_opt;
                large_opt.url = large_url;
                large_opt.cache_dir = large_dir;
                large_opt.online = true;
                large_opt.max_cache_bytes = LARGE_N * CHUNK_BYTES;
                ZarrCache zc_large(large_opt, lru_tr);

                // Promote oldest chunk c/0/0/0 to MRU via a cache hit, then fetch c/0/0/2500.
                std::vector<unsigned char> hit_buf(CHUNK_BYTES, 0);
                zc_large.bytes({0, 0, 0}, {2, 2, 2}, hit_buf.data());
                check(hit_buf[0] == chunk_byte_val(0), "LRU pre-populated hit read wrong value");
                zc_large.ensure_crop({0, 0, LARGE_N * 2}, {2, 2, (LARGE_N + 1) * 2});
                check(fs::exists(large_root / "c/0/0/0"), "MRU-promoted chunk c/0/0/0 was erroneously evicted");
                check(!fs::exists(large_root / "c/0/0/1"), "Oldest unpinned chunk c/0/0/1 was not evicted");
                check(fs::exists(large_root / "c/0/0" / std::to_string(LARGE_N)), "Newly downloaded chunk missing");
                check(fs::exists(large_root / "zarr.json") &&
                          fs::exists(large_root / ".absent/c/0/0" / std::to_string(TOTAL_CHUNKS - 1)),
                      "Metadata or .absent marker was modified by LRU eviction");

                // Concurrent 8-thread bytes() readers + writer triggering 40 evictions.
                constexpr int N_READERS = 8;
                constexpr std::size_t HOT_BASE = 20;
                std::atomic<bool> stop_readers{false};
                std::atomic<bool> reader_failed{false};
                std::atomic<std::size_t> reader_ops{0};
                std::vector<std::thread> readers;
                for (int t = 0; t < N_READERS; ++t) {
                    readers.emplace_back([&, t]() {
                        try {
                            const std::size_t cx = HOT_BASE + static_cast<std::size_t>(t);
                            const unsigned char expected = chunk_byte_val(cx);
                            std::vector<unsigned char> buf(CHUNK_BYTES, 0);
                            while (!stop_readers.load(std::memory_order_relaxed)) {
                                zc_large.bytes({0, 0, cx * 2}, {2, 2, (cx + 1) * 2}, buf.data());
                                if (buf[0] != expected) {
                                    reader_failed.store(true);
                                    return;
                                }
                                reader_ops.fetch_add(1, std::memory_order_relaxed);
                            }
                        } catch (...) {
                            reader_failed.store(true);
                        }
                    });
                }
                std::size_t next_cx = LARGE_N + 1;
                for (std::size_t i = 0; i < 40; ++i, ++next_cx) {
                    zc_large.ensure_crop({0, 0, next_cx * 2}, {2, 2, (next_cx + 1) * 2});
                }
                stop_readers.store(true, std::memory_order_relaxed);
                for (auto& th : readers) th.join();
                check(!reader_failed.load() && reader_ops.load() > 0,
                      "Concurrent 8-thread bytes() reader failed during large-cache LRU eviction");
                check(disk_chunk_bytes(large_root) <= large_opt.max_cache_bytes,
                      "On-disk cache exceeded opt.max_cache_bytes after concurrent eviction");
                for (int t = 0; t < N_READERS; ++t) {
                    check(fs::exists(large_root / "c/0/0" / std::to_string(HOT_BASE + static_cast<std::size_t>(t))),
                          "Actively read hot/pinned chunk did not survive concurrent eviction");
                }

                // O(1) eviction scaling check: compare pure deferred eviction latency at N=100 vs N=2,500.
                const std::string small_url =
                    "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/test/lru_small.zarr";
                const Path small_dir = base / "zarr_lru_small";
                (void)prepopulate_cache(small_dir, small_url, SMALL_N);
                RemoteZarrOptions small_opt;
                small_opt.url = small_url;
                small_opt.cache_dir = small_dir;
                small_opt.online = true;
                small_opt.max_cache_bytes = SMALL_N * CHUNK_BYTES;
                ZarrCache zc_small(small_opt, lru_tr);

                auto measure_pure_evict_us = [&](ZarrCache& zc, std::size_t start_cx) -> double {
                    double total_us = 0.0;
                    for (std::size_t i = 0; i < SCALE_ITERS; ++i) {
                        const std::size_t cx = start_cx + i;
                        const Shape lo{0, 0, cx * 2};
                        const Shape hi{2, 2, (cx + 1) * 2};
                        zc.prefetch_crop(lo, hi);
                        zc.wait_prefetch();
                        const auto t0 = Clock::now();
                        zc.ensure_crop(lo, hi);
                        const auto t1 = Clock::now();
                        total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
                    }
                    return total_us / static_cast<double>(SCALE_ITERS);
                };

                const double small_us = measure_pure_evict_us(zc_small, SMALL_N);
                const double large_us = measure_pure_evict_us(zc_large, next_cx);
                check(disk_chunk_bytes(large_root) <= large_opt.max_cache_bytes,
                      "On-disk cache exceeded opt.max_cache_bytes after deferred eviction scaling check");
                check(large_us < 2000.0 && large_us < std::max(small_us * 8.0, 1000.0),
                      "ZarrCache LRU eviction did not scale in O(1) (possible full directory scan under io_mu)");
            }

            // Unlocked disk probes, single-pass in_flight wakeups, and stat-verified shard index cache regression test:
            {
                using Clock = std::chrono::steady_clock;
                constexpr std::size_t N_CHUNKS = 2048;
                constexpr std::size_t CHUNK_BYTES = 8;

                const std::string unl_meta =
                    R"({"zarr_format":3,"node_type":"array","shape":[2,2,4096],"data_type":"uint8",)"
                    R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2,2]}},)"
                    R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                    R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"fill_value":0})";

                auto chunk_val = [](std::size_t cx) -> unsigned char {
                    return static_cast<unsigned char>((cx % 250) + 1);
                };

                // 1. Concurrent PinGuard readers must not stall behind a 2,048-chunk ensure_chunks scan.
                {
                    const std::string url =
                        "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/test/unlock_scan.zarr";
                    const Path cache_dir = base / "zarr_unlock_scan";
                    const detail::StatusBatchTransport tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                                const detail::StatusBatchSink& sink) {
                        for (const auto& r : reqs) {
                            if (r.key == "zarr.json") {
                                sink(r.key, detail::FetchResponse{200, unl_meta});
                            } else {
                                const std::size_t cx = std::stoull(r.key.substr(6));
                                sink(r.key, detail::FetchResponse{
                                                200, std::string(CHUNK_BYTES, static_cast<char>(chunk_val(cx)))});
                            }
                        }
                    };
                    RemoteZarrOptions opt;
                    opt.url = url;
                    opt.cache_dir = cache_dir;
                    opt.online = true;
                    opt.max_cache_bytes = 64u << 20;
                    {
                        ZarrCache init_zc(opt, tr);
                        const Path cdir = init_zc.local_root() / "c/0/0";
                        fs::create_directories(cdir);
                        for (std::size_t i = 0; i < N_CHUNKS; ++i) {
                            write(cdir / std::to_string(i), std::string(CHUNK_BYTES, static_cast<char>(chunk_val(i))));
                        }
                    }
                    ZarrCache zc(opt, tr);
                    std::vector<Shape> all_2048;
                    all_2048.reserve(N_CHUNKS);
                    for (std::size_t i = 0; i < N_CHUNKS; ++i) all_2048.push_back({0, 0, i});

                    constexpr int N_READERS = 8;
                    std::atomic<bool> stop{false};
                    std::atomic<bool> failed{false};
                    std::vector<std::vector<double>> lats(N_READERS);
                    std::vector<std::thread> readers;
                    for (int t = 0; t < N_READERS; ++t) {
                        lats[static_cast<std::size_t>(t)].reserve(4096);
                        readers.emplace_back([&, t]() {
                            try {
                                const std::size_t cx = static_cast<std::size_t>(t);
                                const unsigned char exp = chunk_val(cx);
                                std::vector<unsigned char> buf(CHUNK_BYTES, 0);
                                while (!stop.load(std::memory_order_relaxed)) {
                                    const auto t0 = Clock::now();
                                    zc.bytes({0, 0, cx * 2}, {2, 2, (cx + 1) * 2}, buf.data());
                                    const auto t1 = Clock::now();
                                    if (buf[0] != exp) {
                                        failed.store(true);
                                        return;
                                    }
                                    lats[static_cast<std::size_t>(t)].push_back(
                                        std::chrono::duration<double, std::milli>(t1 - t0).count());
                                }
                            } catch (...) {
                                failed.store(true);
                            }
                        });
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    for (int it = 0; it < 15; ++it) {
                        zc.ensure_chunks(all_2048);
                    }
                    stop.store(true, std::memory_order_relaxed);
                    for (auto& th : readers) th.join();

                    std::vector<double> all_lats;
                    for (const auto& v : lats) all_lats.insert(all_lats.end(), v.begin(), v.end());
                    check(!failed.load() && all_lats.size() >= 100,
                          "Concurrent PinGuard readers failed or starved during 2,048-chunk ensure_chunks scan");
                    std::sort(all_lats.begin(), all_lats.end());
                    const double p95_ms = all_lats[static_cast<std::size_t>(
                        0.95 * static_cast<double>(all_lats.size() - 1))];
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || defined(__SANITIZE_UNDEFINED__)
                    constexpr double max_p95_ms = 50.0;
#else
                    constexpr double max_p95_ms = 25.0;
#endif
                    check(p95_ms < max_p95_ms,
                          "Concurrent PinGuard reader p95 latency exceeded budget during 2,048-chunk ensure_chunks scan");
                }

                // 2. Sequential in_flight wakeups and overlapping AB/BA batches complete with exact dedup and no deadlock.
                {
                    const std::string url =
                        "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/test/unlock_wake.zarr";
                    const Path cache_dir = base / "zarr_unlock_wake";
                    constexpr std::size_t N_INFLIGHT = 16;
                    constexpr std::size_t N_CACHED = 512;

                    std::mutex gate_mu;
                    std::condition_variable gate_cv;
                    std::size_t entered = 0;
                    std::size_t release_up_to = 0;
                    std::map<std::string, std::size_t> fetch_counts;

                    const detail::StatusBatchTransport wake_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                                     const detail::StatusBatchSink& sink) {
                        for (const auto& r : reqs) {
                            if (r.key == "zarr.json") {
                                sink(r.key, detail::FetchResponse{200, unl_meta});
                                continue;
                            }
                            const std::size_t cx = std::stoull(r.key.substr(6));
                            {
                                std::unique_lock<std::mutex> lk(gate_mu);
                                ++fetch_counts[r.key];
                                if (cx < N_INFLIGHT) {
                                    ++entered;
                                    gate_cv.notify_all();
                                    gate_cv.wait(lk, [&] { return release_up_to > cx; });
                                }
                            }
                            sink(r.key, detail::FetchResponse{
                                            200, std::string(CHUNK_BYTES, static_cast<char>(chunk_val(cx)))});
                        }
                    };

                    RemoteZarrOptions opt;
                    opt.url = url;
                    opt.cache_dir = cache_dir;
                    opt.online = true;
                    ZarrCache zc(opt, wake_tr);
                    const Path cdir = zc.local_root() / "c/0/0";
                    fs::create_directories(cdir);
                    for (std::size_t i = N_INFLIGHT; i < N_INFLIGHT + N_CACHED; ++i) {
                        write(cdir / std::to_string(i), std::string(CHUNK_BYTES, static_cast<char>(chunk_val(i))));
                    }

                    // Launch 16 workers holding c/0/0/0..15 in_flight simultaneously.
                    std::vector<std::thread> holders;
                    for (std::size_t i = 0; i < N_INFLIGHT; ++i) {
                        holders.emplace_back([&, i]() { zc.ensure_chunks({Shape{0, 0, i}}); });
                    }
                    {
                        std::unique_lock<std::mutex> lk(gate_mu);
                        gate_cv.wait(lk, [&] { return entered == N_INFLIGHT; });
                    }

                    // Start waiter requesting all 16 in_flight + 512 cached chunks.
                    std::vector<Shape> waiter_coords;
                    waiter_coords.reserve(N_INFLIGHT + N_CACHED);
                    for (std::size_t i = 0; i < N_INFLIGHT + N_CACHED; ++i) waiter_coords.push_back({0, 0, i});
                    std::thread waiter([&]() { zc.ensure_chunks(waiter_coords); });
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));

                    // Release the 16 in_flight chunks sequentially one by one.
                    for (std::size_t i = 1; i <= N_INFLIGHT; ++i) {
                        {
                            std::lock_guard<std::mutex> lk(gate_mu);
                            release_up_to = i;
                        }
                        gate_cv.notify_all();
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    for (auto& th : holders) th.join();
                    waiter.join();

                    for (std::size_t i = 0; i < N_INFLIGHT; ++i) {
                        const std::string k = "c/0/0/" + std::to_string(i);
                        check(fetch_counts[k] == 1, "in_flight chunk was downloaded more than once");
                    }
                    const ZarrCacheStats st = zc.stats();
                    check(st.chunks_downloaded == N_INFLIGHT && st.chunks_hit == N_INFLIGHT + N_CACHED,
                          "in_flight wakeup stats mismatch");

                    // Overlapping AB/BA batches on fresh missing keys must not deadlock and must dedup cleanly.
                    std::vector<Shape> ab, ba;
                    for (std::size_t i = 600; i < 616; ++i) ab.push_back({0, 0, i});
                    for (std::size_t i = 616; i < 632; ++i) ab.push_back({0, 0, i});
                    for (std::size_t i = 616; i < 632; ++i) ba.push_back({0, 0, i});
                    for (std::size_t i = 600; i < 616; ++i) ba.push_back({0, 0, i});
                    std::thread t_ab([&]() { zc.ensure_chunks(ab); });
                    std::thread t_ba([&]() { zc.ensure_chunks(ba); });
                    t_ab.join();
                    t_ba.join();
                    for (std::size_t i = 600; i < 632; ++i) {
                        const std::string k = "c/0/0/" + std::to_string(i);
                        check(fetch_counts[k] == 1, "AB/BA concurrent ensure_chunks duplicated download");
                    }

                    // A waiter observing a freshly published file while the publisher still holds it in_flight
                    // must wait until the publisher commits stats/hashes and clears in_flight.
                    std::mutex pub_mu;
                    std::condition_variable pub_cv;
                    bool second_entered = false;
                    bool release_second = false;
                    const detail::StatusBatchTransport pub_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                                    const detail::StatusBatchSink& sink) {
                        for (const auto& r : reqs) {
                            if (r.key == "zarr.json") {
                                sink(r.key, detail::FetchResponse{200, unl_meta});
                                continue;
                            }
                            const std::size_t cx = std::stoull(r.key.substr(6));
                            if (cx == 701) {
                                std::unique_lock<std::mutex> lk(pub_mu);
                                second_entered = true;
                                pub_cv.notify_all();
                                pub_cv.wait(lk, [&] { return release_second; });
                            }
                            sink(r.key, detail::FetchResponse{
                                            200, std::string(CHUNK_BYTES, static_cast<char>(chunk_val(cx)))});
                        }
                    };
                    RemoteZarrOptions pub_opt;
                    pub_opt.url =
                        "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/test/unlock_pub.zarr";
                    pub_opt.cache_dir = base / "zarr_unlock_pub";
                    pub_opt.online = true;
                    ZarrCache pub_zc(pub_opt, pub_tr);
                    std::thread publisher([&]() { pub_zc.ensure_chunks({Shape{0, 0, 700}, Shape{0, 0, 701}}); });
                    {
                        std::unique_lock<std::mutex> lk(pub_mu);
                        pub_cv.wait(lk, [&] { return second_entered; });
                    }
                    // c/0/0/700 is already published on disk by publisher, yet still in_flight while 701 blocks.
                    std::atomic<bool> waiter_done{false};
                    std::size_t waiter_seen_downloaded = 0;
                    std::thread pub_waiter([&]() {
                        pub_zc.ensure_chunks({Shape{0, 0, 700}});
                        waiter_seen_downloaded = pub_zc.stats().chunks_downloaded;
                        waiter_done.store(true, std::memory_order_release);
                    });
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    const bool premature = waiter_done.load(std::memory_order_acquire);
                    {
                        std::lock_guard<std::mutex> lk(pub_mu);
                        release_second = true;
                    }
                    pub_cv.notify_all();
                    publisher.join();
                    pub_waiter.join();
                    check(!premature, "ensure_chunks returned for in_flight key before publisher committed");
                    check(waiter_seen_downloaded == 2,
                          "ensure_chunks returned before publisher committed downloaded chunk stats");
                }

                // 3. Consecutive sharded batches reuse cached shard indices and reject truncated on-disk .shard_idx.
                {
                    constexpr std::size_t N_SHARDS = 4;
                    constexpr std::size_t INNER_PER_SHARD = 4096; // 16x16x16
                    constexpr std::size_t IDX_BYTES = INNER_PER_SHARD * 16u + 4u; // 65,540 B

                    auto test_crc32c = [](const unsigned char* data, std::size_t n) -> std::uint32_t {
                        std::array<std::uint32_t, 256> table{};
                        for (std::uint32_t i = 0; i < 256; ++i) {
                            std::uint32_t crc = i;
                            for (int j = 0; j < 8; ++j) crc = (crc >> 1) ^ ((crc & 1u) ? 0x82f63b78u : 0u);
                            table[i] = crc;
                        }
                        std::uint32_t crc = 0xffffffffu;
                        for (std::size_t i = 0; i < n; ++i) crc = table[(crc ^ data[i]) & 255u] ^ (crc >> 8);
                        return ~crc;
                    };

                    const std::string sh_meta =
                        R"({"zarr_format":3,"node_type":"array","shape":[32,32,128],"data_type":"uint8",)"
                        R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[32,32,32]}},)"
                        R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
                        R"("codecs":[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2,2],)"
                        R"("codecs":[{"name":"bytes"}],)"
                        R"("index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}],)"
                        R"("index_location":"end"}}],"fill_value":0})";

                    std::string idx_buf(IDX_BYTES, '\0');
                    for (std::size_t i = 0; i < INNER_PER_SHARD; ++i) {
                        const std::uint64_t off = i * 8u;
                        const std::uint64_t len = 8u;
                        for (unsigned b = 0; b < 8; ++b) {
                            idx_buf[i * 16u + b] = static_cast<char>((off >> (8u * b)) & 0xffu);
                            idx_buf[i * 16u + 8u + b] = static_cast<char>((len >> (8u * b)) & 0xffu);
                        }
                    }
                    const std::uint32_t crc = test_crc32c(
                        reinterpret_cast<const unsigned char*>(idx_buf.data()), INNER_PER_SHARD * 16u);
                    for (unsigned b = 0; b < 4; ++b) {
                        idx_buf[INNER_PER_SHARD * 16u + b] = static_cast<char>((crc >> (8u * b)) & 0xffu);
                    }

                    std::atomic<std::size_t> idx_fetches{0};
                    const std::string idx_range = "-" + std::to_string(IDX_BYTES);
                    const detail::StatusBatchTransport sh_tr = [&](const std::vector<detail::FetchRequest>& reqs,
                                                                   const detail::StatusBatchSink& sink) {
                        for (const auto& r : reqs) {
                            if (r.key == "zarr.json") {
                                sink(r.key, detail::FetchResponse{200, sh_meta});
                            } else if (r.range == idx_range) {
                                idx_fetches.fetch_add(1, std::memory_order_relaxed);
                                sink(r.key, detail::FetchResponse{206, idx_buf});
                            } else {
                                const auto last_slash = r.key.rfind('/');
                                const std::size_t cx = std::stoull(r.key.substr(last_slash + 1));
                                sink(r.key, detail::FetchResponse{
                                                206, std::string(8, static_cast<char>((cx % 200) + 1))});
                            }
                        }
                    };

                    RemoteZarrOptions sh_opt;
                    sh_opt.url = "https://huggingface.co/datasets/LimeGS/PHerc.1447-winding-field/resolve/main/test/sh_cache.zarr";
                    sh_opt.cache_dir = base / "zarr_sh_idx_cache";
                    sh_opt.online = true;
                    ZarrCache sh_zc(sh_opt, sh_tr);

                    // Concurrent first-touch on shard 0..3 from two threads deduplicates shard index fetches.
                    std::thread sh_t1([&]() {
                        std::vector<Shape> c;
                        for (std::size_t s = 0; s < N_SHARDS; ++s) c.push_back({0, 0, s * 16});
                        sh_zc.ensure_chunks(c);
                    });
                    std::thread sh_t2([&]() {
                        std::vector<Shape> c;
                        for (std::size_t s = 0; s < N_SHARDS; ++s) c.push_back({0, 0, s * 16 + 1});
                        sh_zc.ensure_chunks(c);
                    });
                    sh_t1.join();
                    sh_t2.join();
                    check(idx_fetches.load() == N_SHARDS, "Concurrent sharded batches fetched duplicate shard indices");

                    // 8 consecutive batches across the same 4 shards reuse cached shard indices without re-fetching.
                    for (std::size_t b = 2; b < 10; ++b) {
                        std::vector<Shape> c;
                        for (std::size_t s = 0; s < N_SHARDS; ++s) c.push_back({0, 0, s * 16 + b});
                        sh_zc.ensure_chunks(c);
                    }
                    check(idx_fetches.load() == N_SHARDS, "Consecutive sharded batches re-fetched cached shard indices");

                    std::vector<unsigned char> vbuf(8, 0);
                    sh_zc.bytes({0, 0, 18}, {2, 2, 20}, vbuf.data());
                    check(vbuf[0] == static_cast<unsigned char>((9 % 200) + 1),
                          "Sharded inner chunk payload mismatch after cached shard index reuse");

                    // Truncating an on-disk .shard_idx must invalidate the in-memory stat-verified cache and fail.
                    const Path idx0 = sh_zc.local_root() / ".shard_idx/c/0/0/0";
                    fs::remove(sh_zc.local_root() / "c/0/0/0");
                    write(idx0, idx_buf.substr(0, 7));
                    reject([&] { sh_zc.ensure_chunks({Shape{0, 0, 0}}); });
                    write(idx0, idx_buf);
                    sh_zc.ensure_chunks({Shape{0, 0, 0}});
                    sh_zc.bytes({0, 0, 0}, {2, 2, 2}, vbuf.data());
                    check(vbuf[0] == 1, "Sharded chunk recovery after restoring .shard_idx failed");
                }
            }
        }
    }

    // RedirectCache validation: HTTPS-only, URL hygiene, same-origin rejection, erase_if_eq, TTL, cap eviction.
    {
        detail::RedirectCache rc(std::chrono::seconds{60});
        const auto t0 = detail::RedirectCache::Clock::now();
        const std::string origin = "https://huggingface.co/datasets/x/resolve/main/c/0/0/0";
        const std::string cdn = "https://us.aws.cdn.hf.co/xet/abc?Policy=1";
        const std::string cdn2 = "https://us.aws.cdn.hf.co/xet/def?Policy=2";
        check(!rc.get(origin, t0).has_value(), "RedirectCache initial miss failed");
        rc.put("", cdn, t0);
        check(!rc.get("", t0).has_value(), "RedirectCache accepted empty origin");
        rc.put(origin, "http://us.aws.cdn.hf.co/obj", t0);
        rc.put(origin, origin, t0);
        rc.put(origin, "https://huggingface.co/datasets/x/resolve/abc123/c/0/0/0", t0);
        rc.put(origin, "https://HUGGINGFACE.CO:443/datasets/x/resolve/abc123/c/0/0/0", t0);
        rc.put(origin, "https://user:pass@us.aws.cdn.hf.co/obj", t0);
        rc.put(origin, "https:///nohost", t0);
        rc.put(origin, std::string("https://us.aws.cdn.hf.co/ok\0evil", 32), t0);
        rc.put(origin, "https://us.aws.cdn.hf.co/has space", t0);
        rc.put(origin, "https://us.aws.cdn.hf.co/" + std::string(8200, 'a'), t0);
        check(!rc.get(origin, t0).has_value(), "RedirectCache accepted invalid or same-origin target");

        rc.put(origin, cdn, t0);
        check(rc.get(origin, t0 + std::chrono::seconds{30}) == cdn,
              "RedirectCache hit mismatch");
        check(!rc.get(origin, t0 + std::chrono::seconds{60}).has_value(),
              "RedirectCache TTL expiration failed");

        rc.put(origin, cdn2, t0);
        rc.erase_if_eq(origin, cdn);
        check(rc.get(origin, t0) == cdn2, "RedirectCache erase_if_eq clobbered newer target");
        rc.erase_if_eq(origin, cdn2);
        check(!rc.get(origin, t0).has_value(), "RedirectCache erase_if_eq failed on match");

        rc.put(origin, cdn, t0);
        rc.erase(origin);
        check(!rc.get(origin, t0).has_value(), "RedirectCache erase failed");

        detail::RedirectCache zero_ttl(std::chrono::seconds{0});
        zero_ttl.put(origin, cdn, t0);
        check(!zero_ttl.get(origin, t0).has_value(), "RedirectCache zero TTL cached entry");

        // Eviction when reaching max_entries (4096) replaces oldest entry instead of stalling.
        detail::RedirectCache cap_rc(std::chrono::seconds{600});
        for (int i = 0; i < 4096; ++i) {
            cap_rc.put("https://huggingface.co/datasets/x/resolve/main/k/" + std::to_string(i),
                       "https://us.aws.cdn.hf.co/obj/" + std::to_string(i),
                       t0 + std::chrono::seconds{i});
        }
        cap_rc.put("https://huggingface.co/datasets/x/resolve/main/k/4096",
                   "https://us.aws.cdn.hf.co/obj/4096",
                   t0 + std::chrono::seconds{4096});
        check(!cap_rc.get("https://huggingface.co/datasets/x/resolve/main/k/0", t0 + std::chrono::seconds{4096}).has_value(),
              "RedirectCache did not evict oldest entry at capacity");
        check(cap_rc.get("https://huggingface.co/datasets/x/resolve/main/k/4096", t0 + std::chrono::seconds{4096}) ==
                  "https://us.aws.cdn.hf.co/obj/4096",
              "RedirectCache failed to insert after evicting oldest entry");

        // ZarrCache::max_cache_bytes() reflects RemoteZarrOptions.
        const std::string mc_meta =
            R"({"zarr_format":3,"node_type":"array","shape":[2,2,2],"data_type":"uint8",)"
            R"("chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2,2]}},)"
            R"("chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},)"
            R"("codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"fill_value":0})";
        RemoteZarrOptions ro_cap;
        ro_cap.url = "https://huggingface.co/datasets/LimeGS/repo/resolve/main/cap.zarr";
        ro_cap.cache_dir = base / "max_cap_cache";
        ro_cap.online = true;
        ro_cap.max_cache_bytes = 123456789u;
        ZarrCache zc_cap(ro_cap, [&](const std::vector<detail::FetchRequest>& reqs,
                                     const detail::StatusBatchSink& sink) {
            for (const auto& r : reqs) sink(r.key, detail::FetchResponse{200, mc_meta});
        });
        check(zc_cap.max_cache_bytes() == 123456789u, "ZarrCache::max_cache_bytes mismatch");
    }
}
} // namespace

int main() {
    try { Directory tmp; test(tmp.root); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
