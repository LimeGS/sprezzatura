#include "wf/checkpoint.h"
#include "wf/session.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
namespace fs = std::filesystem;
using Writer = wf_checkpoint_writer_v1;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Directory {
    std::string path = (fs::temp_directory_path() / "wf-checkpoint-XXXXXX").string();
    Directory() { check(mkdtemp(path.data()) != nullptr, "create scratch directory"); }
    ~Directory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

auto acquire(const fs::path& root, bool resume) {
    Writer* writer = nullptr;
    char error[256]{};
    check(wf_checkpoint_open_v1(root.c_str(), resume, &writer, error) == 0, error);
    return std::unique_ptr<Writer, decltype(&wf_checkpoint_close_v1)>(writer, wf_checkpoint_close_v1);
}

std::string manifest(Writer* writer) {
    void* bytes = nullptr;
    size_t size = 0;
    char error[256]{};
    check(!wf_checkpoint_read_v1(writer, "CHECKPOINT.json", nullptr, nullptr, &bytes, &size, error), error);
    std::unique_ptr<void, decltype(&wf_checkpoint_free_v1)> owner(bytes, wf_checkpoint_free_v1);
    return {static_cast<char*>(bytes), size};
}

template<class F> void child_checks(F test) {
    auto pid = fork();
    check(pid >= 0, "fork");
    if (!pid) _exit(test() ? 0 : 1);
    int status;
    check(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status),
          "inherited handle accepted");
}

template<class F> bool refused(F operation) {
    try { operation(); }
    catch (const std::exception&) { return true; }
    return false;
}

void session_lease() {
    const Directory temp;
    const fs::path root = fs::path(temp.path) / "prepared";
    const auto p = wf::Problem::parse("WFROWS1 1 1 2 1 1 0 2 1 1 2 0 -1 1 1");
    const auto zero = p.initial();
    const auto one = p.advance(zero, 1);
    std::string initial, next;
    {
        wf::Session writer(root.c_str(), true, false);
        check(refused([&] { writer.load(p); }), "load before initial publication");
        check(refused([&] { writer.publish(p, one); }), "first cursor must be zero");
        child_checks([&] { return refused([&] { writer.publish(p, zero); }); });
#if defined(__APPLE__) || defined(__linux__)
        // Two private staging directories can coexist before either publishes.
        wf::Session contender(root.c_str(), true, false);
#endif
        initial = writer.publish(p, zero);
#if defined(__APPLE__) || defined(__linux__)
        check(refused([&] { contender.publish(p, zero); }), "second creator replaced winner");
#endif
        check(!fs::exists(root / ".stage"), "stage left after initial install");
        check(refused([&] { wf::Session reader(root.c_str(), false, true); }), "reader during write");
    }
    {
        wf::Session writer(root.c_str(), false, false);
        check(refused([&] { writer.publish(p, one); }), "publish before load");
        check(writer.load(p).field == zero.field, "load failed");
        child_checks([&] { return refused([&] { writer.publish(p, one); }); });
        auto other = wf::Problem::parse("WFROWS1 1 1 2 1 1 0 2 1 7 2 0 -1 1 1");
        check(refused([&] { writer.publish(other, other.advance(other.initial(), 1)); }), "changed problem");
        other = p;
        other.partition(1);
        check(refused([&] { writer.publish(other, other.advance(other.initial(), 1)); }), "changed solver");
        auto conflict = zero;
        ++conflict.field[1];
        check(refused([&] { writer.publish(p, conflict); }), "same cursor conflict");
        check(writer.publish(p, zero) == initial, "idempotent publication");
        check(!fs::exists(root / ".stage"), "same cursor modified staging");
        // Calls through one shared handle must not race on .stage.
        std::string concurrent;
        std::thread peer([&] { concurrent = writer.publish(p, one); });
        next = writer.publish(p, one);
        peer.join();
        check(concurrent == next && next != initial, "publication race");
        check(refused([&] { writer.publish(p, zero); }), "cursor regression");
        std::ofstream(root / "CURRENT") << initial;
        check(refused([&] { writer.publish(p, one); }), "pointer changed");
        check(refused([&] { writer.load(p); }), "read through stale handle");
        std::ofstream(root / "CURRENT") << next;
        fs::rename(root / next, root / "intact");
        std::ofstream(root / next) << "broken";
        check(refused([&] { writer.publish(p, one); }), "corruption on repeat publication");
        fs::rename(root / "intact", root / next);
        fs::rename(root, root.parent_path() / "moved");
        fs::create_directory(root);
        check(refused([&] { writer.publish(p, one); }), "replaced directory");
        check(fs::is_empty(root), "modified foreign workspace");
    }
    const auto moved = root.parent_path() / "moved";
    wf::Session first(moved.c_str(), false, true);
    wf::Session second(moved.c_str(), false, true);
    check(refused([&] { wf::Session writer(moved.c_str(), false, false); }), "writer during reads");
    check(first.load(p).field == one.field && second.load(p).field == one.field, "reader mismatch");
}

void reject_incompatible_history() {
    const Directory temp;
    auto p = wf::Problem::parse("WFROWS1 1 1 2 1 1 0 2 1 1 2 0 -1 1 1");
    auto reject = [&](const std::string& bytes) {
        // A valid digest alone does not establish the format or field semantics.
        const auto pin = wf::sha256(bytes);
        std::ofstream(fs::path(temp.path) / pin) << bytes;
        wf::Session source(temp.path.c_str(), false, true);
        std::size_t previous = 42;
        check(refused([&] { source.restart(p, pin, previous); }), "invalid historical state");
        check(previous == 42, "reported cursor from failed restart");
    };
    reject("WFPCG1 " + p.digest() + " 1\n3 3 \n0 0 \n0 0 \n");  // Changed anchor.
    reject("WFPCG2 " + p.digest() + " 1\n2 3 \n0 0 \n0 0 \n");  // Unknown format.
    p.partition(1);
    const auto head = "WFSCHWARZ1 1 " + p.digest() + " 1\n2 3 \n";
    reject(head + "0 1 \n0 0 \n");
    reject(head + "0 0 \n0 1 \n");
}

void generation_commit() {
    const Directory temp;
    const fs::path root = fs::path(temp.path) / "field";
    auto writer = acquire(root, false);
    auto* w = writer.get();
    char error[256]{};
    const uint64_t cap = 1;
    check(wf_checkpoint_admit_v1(w, 2, &cap, 0, error) == 2, "budget admission");
    check(wf_checkpoint_admit_v1(w, 1, nullptr, UINT64_MAX, error) == 2, "reserve overflow");
    check(!wf_checkpoint_publish_v1(w, "{}", 2, nullptr, nullptr, 0, error), error);
    check(manifest(w) == "{}", "initial manifest");
    child_checks([&] {
        return wf_checkpoint_check_v1(w, error) == 3
            && wf_checkpoint_publish_v1(w, "[]", 2, nullptr, nullptr, 0, error) == 3
            && wf_checkpoint_write_v1(w, "STATUS.json", "{}", 2, error) == 3;
    });
    check(manifest(w) == "{}" && !fs::exists(root / "STATUS.json"), "child modified workspace");
    const char name[] = "1-2-3.gbade.npz";
    constexpr char next[] = R"({"next":1})";
    const char payload[] = "abc";
    const char digest[] = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    check(!wf_checkpoint_publish_v1(w, next, sizeof(next) - 1, name, payload, 3, error), error);
    check(wf_checkpoint_publish_v1(w, "{}", 2, name, "out", 3, error) != 0, "generation overwrite");
    check(manifest(w) == next, "failed commit advanced cursor");
    check(wf_checkpoint_write_v1(w, "../escape", payload, 3, error) == 1, "invalid name");
    for (const char* target : {"CHECKPOINT.json", ".writer.lock"})
        check(wf_checkpoint_write_v1(w, target, payload, 3, error) == 1, "reserved name");
    check(!wf_checkpoint_write_v1(w, "STATUS.json", "{}", 2, error), error);
    fs::create_symlink("STATUS.json", root / "COARSE_OPERATOR.npz");
    check(wf_checkpoint_write_v1(w, "COARSE_OPERATOR.npz", payload, 3, error) == 1, "followed symlink");
    std::string status;
    std::ifstream(root / "STATUS.json") >> status;
    check(status == "{}", "replaced status");
    fs::remove(root / "COARSE_OPERATOR.npz");
    char correction[65]{};
    for (int i = 0; i < 2; ++i) {
        check(!wf_checkpoint_correction_v1(w, payload, 3, correction, error), error);
        check(!std::strcmp(correction, digest), "correction digest");
    }
    const auto path = root / ("COARSE_CORRECTION." + std::string(digest) + ".npy");
    std::string saved;
    std::ifstream(path) >> saved;
    check(saved == payload, "missing correction payload");
    std::ofstream(path) << "bad";
    check(wf_checkpoint_correction_v1(w, payload, 3, correction, error) == 1, "reused corrupt correction");
    check(!wf_checkpoint_write_v1(w, "1-2-3.gffff.npz", payload, 3, error), error);
    writer.reset();

    writer = acquire(root, true);
    w = writer.get();
    check(wf_checkpoint_publish_v1(w, "{}", 2, nullptr, nullptr, 0, error) != 0, "unchecked resume");
    check(manifest(w) == next, "accepted unreferenced staged generation");
    void* raw = nullptr;
    const size_t expected = 3;
    size_t length = 0;
    check(!wf_checkpoint_read_v1(w, name, digest, &expected, &raw, &length, error), error);
    check(length == 3 && !std::memcmp(raw, payload, 3), "verified read");
    wf_checkpoint_free_v1(raw);
    check(!wf_checkpoint_publish_v1(w, "{}", 2, nullptr, nullptr, 0, error), error);
    check(!wf_checkpoint_retire_v1(w, name, digest, 3, error) && !fs::exists(root / name), "retire generation");
    std::ofstream(root / "CHECKPOINT.json") << next;
    check(wf_checkpoint_publish_v1(w, "{}", 2, nullptr, nullptr, 0, error) != 0, "changed manifest");
    fs::rename(root / ".writer.lock", root / "retired");
    std::ofstream(root / ".writer.lock");
    check(wf_checkpoint_check_v1(w, error) == 3, "replaced lease");
    check(wf_checkpoint_publish_v1(w, "{}", 2, nullptr, nullptr, 0, error) == 3, "lost ownership");
}

void codec() {
    char error[256]{};
    const double x[] = {1.0, std::nextafter(1.0, 2.0), std::sqrt(2.0)};
    const uint8_t required[] = {1, 1, 1};
    int exact = 0;
    double offset = 1, maximum = 1;
    float delta[3]{};
    check(!wf_checkpoint_encode_v1(x, required, 3, delta, &offset, &maximum, &exact, error), error);
    check(exact && !offset && !maximum, "exact anchor loss");
    double output[3]{};
    check(!wf_checkpoint_preview_v1(x, required, 3, output, error), error);
    for (int i = 0; i < 3; ++i) check(output[i] == x[i], "preview changed declared value");

    uint8_t bits = 0;
    check(!wf_checkpoint_pack_v1(required, 3, &bits, 1, error) && bits == 0xe0, "mask encoding");
    wf_checkpoint_chunk_v1 chunk{{1, 1, 3}, 3, x, 8, 0, &bits, 1};
    check(!wf_checkpoint_validate_v1(&chunk, error), error);
    bits |= 1;
    check(wf_checkpoint_validate_v1(&chunk, error) == 1, "accepted nonzero padding");
    bits = 0x40;
    const size_t origin[] = {0, 0, 4}, low[] = {0, 0, 5}, shape[] = {1, 1, 3};
    uint8_t support[] = {0, 0, 0};
    check(!wf_checkpoint_box_v1(&chunk, origin, low, shape, support, 3, 1, error), error);
    check(support[0] && !support[1] && !support[2], "mask overlap");
    const int64_t local[] = {1, 0, 1}, order[] = {1, 2, 0};
    check(!wf_checkpoint_gather_v1(&chunk, local, order, 3, output, 3, error), error);
    check(output[0] == x[1] && output[1] == x[1] && output[2] == x[0], "gather order");
    check(wf_checkpoint_gather_v1(&chunk, local, order, 3, output, 2, error) == 1, "short output");
    chunk.shape[0] = SIZE_MAX;
    check(wf_checkpoint_validate_v1(&chunk, error) == 1, "oversize shape");
    const double overflow[]{1e40, -1e40}, invalid[]{INFINITY};
    check(wf_checkpoint_preview_v1(overflow, nullptr, 2, output, error) == 1, "accepted delta overflow");
    check(wf_checkpoint_preview_v1(invalid, nullptr, 1, output, error) == 1, "accepted infinite value");
}
}  // namespace

int main() {
    session_lease();
    reject_incompatible_history();
    codec();
    generation_commit();
}
