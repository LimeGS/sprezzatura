#include "wf/checkpoint.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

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
    const char name[] = "1-2-3.gbade.npz";
    constexpr char next[] = R"({"next":1})";
    const char payload[] = "abc";
    const char digest[] = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    check(!wf_checkpoint_publish_v1(w, next, sizeof(next) - 1, name, payload, 3, error), error);
    check(wf_checkpoint_publish_v1(w, "{}", 2, name, "out", 3, error) != 0, "generation overwrite");
    check(manifest(w) == next, "failed commit advanced cursor");
    check(wf_checkpoint_write_v1(w, "../escape", payload, 3, error) == 1, "invalid name");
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
}
}  // namespace

int main() {
    codec();
    generation_commit();
}
