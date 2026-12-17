#include "../src/workflow/safe_io.hpp"
#include "wf/pipeline.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace fs = std::filesystem;
namespace sio = wf::flow::safe_io;

static_assert(std::is_same_v<wf::flow::UniqueFd, wf::flow::safe_io::UniqueFd>);

namespace {
int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

template <class Fn>
void expect_throws(Fn&& fn, const std::string& what) {
    try {
        fn();
        ++failures;
        std::cerr << "FAIL (did not throw): " << what << '\n';
    } catch (const std::exception&) {
    }
}
}  // namespace

int main() {
    const fs::path base = fs::canonical(fs::temp_directory_path()) / ("spz-safe-io-" + std::to_string(::getpid()));
    fs::remove_all(base);
    const fs::path root = base / "root";
    const fs::path sub = root / "sub";
    const fs::path outside = base / "outside";
    fs::create_directories(sub);
    fs::create_directories(outside);

    {
        std::ofstream out(outside / "secret.json");
        out << R"({"secret":1})" << '\n';
    }
    sio::write_new_file_confined(sub, "ok.json", R"({"ok":42})" "\n", 0600, true);
    {
        struct stat st{};
        check(::lstat((sub / "ok.json").c_str(), &st) == 0 && (st.st_mode & 0777) == 0600,
              "write_new_file_confined sets exact 0600 permissions");
    }

    expect_throws([&] {
        sio::write_new_file_confined(sub, "ok.json", "overwrite", 0600);
    }, "write_new_file_confined refuses existing file");

    expect_throws([&] {
        sio::write_new_file_confined(sub, "../escape.json", "bad", 0600);
    }, "write_new_file_confined refuses parent traversal");

    const auto doc = sio::read_confined_json(root, sub / "ok.json", true, 4096);
    check(doc.at("ok").integer() == 42, "read_confined_json reads regular file");
    const auto digest = sio::hash_confined_file(root, sub / "ok.json", true, 4096);
    check(digest.size() == 64 && digest == wf::flow::file_hash(sub / "ok.json"),
          "hash_confined_file matches wf::flow::file_hash");

    expect_throws([&] {
        (void)sio::read_confined_json(root, sub / "ok.json", true, 4);
    }, "read_confined_json rejects file above max_bytes");

    expect_throws([&] {
        (void)sio::open_file_confined(root, outside / "secret.json", false);
    }, "open_file_confined refuses path outside root");

    expect_throws([&] {
        (void)sio::open_file_confined(root, sub / ".." / ".." / "outside" / "secret.json", false);
    }, "open_file_confined refuses dot-dot traversal");

    fs::create_symlink(outside / "secret.json", sub / "leaf_link.json");
    expect_throws([&] {
        (void)sio::open_file_confined(root, sub / "leaf_link.json", false);
    }, "open_file_confined refuses leaf symlink");

    fs::create_symlink(outside, root / "dir_link");
    expect_throws([&] {
        (void)sio::open_file_confined(root, root / "dir_link" / "secret.json", false);
    }, "open_file_confined refuses intermediate directory symlink");

    expect_throws([&] {
        sio::walk_confined_tree(root, root, false, {});
    }, "walk_confined_tree rejects symlink anywhere in tree");

    fs::remove(sub / "leaf_link.json");
    fs::remove(root / "dir_link");

    // Hard link count check.
    fs::create_hard_link(sub / "ok.json", sub / "ok_hardlink.json");
    check(bool(sio::open_file_confined(root, sub / "ok.json", false)),
          "open_file_confined permits hardlink when require_single_link=false");
    expect_throws([&] {
        (void)sio::open_file_confined(root, sub / "ok.json", true);
    }, "open_file_confined rejects multi-link file when require_single_link=true");
    expect_throws([&] {
        sio::walk_confined_tree(root, root, true, {});
    }, "walk_confined_tree rejects multi-link file when require_single_link=true");
    fs::remove(sub / "ok_hardlink.json");

    // FIFO special file refusal inside walked directory.
    const fs::path fifo = sub / "named_pipe";
    if (::mkfifo(fifo.c_str(), 0600) == 0) {
        expect_throws([&] {
            (void)sio::open_file_confined(root, fifo, false);
        }, "open_file_confined refuses FIFO special file");
        expect_throws([&] {
            sio::walk_confined_tree(root, root, false, {});
        }, "walk_confined_tree refuses FIFO special file");
        fs::remove(fifo);
    }

    int count = 0;
    sio::walk_confined_tree(root, root, true, [&](const wf::flow::Path&, const struct stat&, int, const char*) {
        ++count;
    });
    check(count == 1, "clean walk_confined_tree visits exactly the single regular file");

    {
        int fds[2]{-1, -1};
        check(::pipe(fds) == 0, "pipe creation for UniqueFd test");
        const int rfd = fds[0];
        const int wfd = fds[1];
        {
            sio::UniqueFd a(rfd);
            check(static_cast<bool>(a) && a.get() == rfd, "UniqueFd owns initial descriptor");
            sio::UniqueFd b(std::move(a));
            check(!a && a.get() == -1 && b.get() == rfd, "UniqueFd move constructor transfers ownership");
            sio::UniqueFd c(wfd);
            c = std::move(b);
            check(!b && c.get() == rfd, "UniqueFd move assignment closes previous descriptor and transfers ownership");
            errno = 0;
            check(::fcntl(wfd, F_GETFD) == -1 && errno == EBADF, "UniqueFd move assignment closed overwritten descriptor");
            const int raw = c.release();
            check(!c && raw == rfd && ::fcntl(raw, F_GETFD) != -1, "UniqueFd release leaves descriptor open");
            sio::UniqueFd d(raw);
        }
        errno = 0;
        check(::fcntl(rfd, F_GETFD) == -1 && errno == EBADF, "UniqueFd destructor closed descriptor");
    }

    fs::remove_all(base);
    if (failures) return 1;
    std::cout << "safe_io: PASS\n";
    return 0;
}
