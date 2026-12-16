// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size);

namespace wf::fuzz {

class TempDir {
    std::filesystem::path path_;

public:
    explicit TempDir(const char* tag) {
        const auto base = std::filesystem::temp_directory_path();
        static std::uint64_t seq = 0;
        for (int attempt = 0; attempt < 32; ++attempt) {
            const auto candidate = base / ("spz-" + std::string(tag) + "-" +
                std::to_string(static_cast<unsigned long>(::getpid())) + "-" +
                std::to_string(++seq));
            std::error_code ec;
            if (std::filesystem::create_directories(candidate, ec)) {
                path_ = candidate;
                return;
            }
        }
        throw std::runtime_error("cannot create fuzz temp directory");
    }

    ~TempDir() {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::filesystem::path& path() const { return path_; }
};

inline void write_bytes(const std::filesystem::path& path, const std::uint8_t* data, std::size_t size) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open fuzz scratch file");
    if (size) out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    out.flush();
}

inline int run_standalone(int argc, char** argv, const std::vector<std::string>& seeds) {
    auto feed = [](std::span<const std::uint8_t> bytes) {
        LLVMFuzzerTestOneInput(bytes.data(), bytes.size());
    };
    for (int i = 1; i < argc; ++i) {
        std::ifstream in(argv[i], std::ios::binary);
        if (!in) continue;
        std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                         std::istreambuf_iterator<char>());
        feed(bytes);
    }
    std::vector<std::vector<std::uint8_t>> pool;
    pool.reserve(seeds.size() + 1);
    for (const auto& s : seeds) {
        pool.emplace_back(s.begin(), s.end());
        feed(pool.back());
    }
    if (pool.empty()) pool.emplace_back(16, 0);

    std::mt19937_64 rng(0x5A3F1C9E2D4B8A71ULL);
    constexpr std::size_t max_len = 65536;
    for (int iter = 0; iter < 400; ++iter) {
        const auto& base = pool[static_cast<std::size_t>(rng() % pool.size())];
        std::vector<std::uint8_t> buf = base;
        if (buf.empty()) buf.assign(8, 0);
        const auto kind = rng() % 5;
        if (kind == 0 && !buf.empty()) {
            const auto pos = static_cast<std::size_t>(rng() % buf.size());
            buf[pos] ^= static_cast<std::uint8_t>(1u << (rng() % 8));
        } else if (kind == 1 && !buf.empty()) {
            const auto pos = static_cast<std::size_t>(rng() % buf.size());
            buf[pos] = static_cast<std::uint8_t>(rng() & 0xffu);
        } else if (kind == 2 && buf.size() < max_len) {
            const auto pos = static_cast<std::size_t>(rng() % (buf.size() + 1));
            const auto count = static_cast<std::size_t>(1 + (rng() % 16));
            buf.insert(buf.begin() + static_cast<std::ptrdiff_t>(pos), count,
                       static_cast<std::uint8_t>(rng() & 0xffu));
        } else if (kind == 3 && buf.size() > 1) {
            const auto pos = static_cast<std::size_t>(rng() % buf.size());
            const auto cut = std::min<std::size_t>(buf.size() - pos, 1 + static_cast<std::size_t>(rng() % 16));
            buf.erase(buf.begin() + static_cast<std::ptrdiff_t>(pos),
                      buf.begin() + static_cast<std::ptrdiff_t>(pos + cut));
        } else {
            const auto n = static_cast<std::size_t>(rng() % 256);
            buf.resize(n);
            for (auto& b : buf) b = static_cast<std::uint8_t>(rng() & 0xffu);
        }
        if (buf.size() > max_len) buf.resize(max_len);
        feed(buf);
    }
    return 0;
}

}  // namespace wf::fuzz
