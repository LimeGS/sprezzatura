#pragma once
/// @file
/// @brief NumPy-compatible PCG64 generator and sampling helpers.

#include <algorithm>
#include <array>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace wf::flow {
/// SeedSequence with four pool words, followed by PCG XSL RR 128/64.
/// Keep the scalar seed and low-word-first draws compatible with NumPy PCG64.
class Pcg64 {
    using U32 = std::uint32_t;
    using U64 = std::uint64_t;
    using Wide = __uint128_t;
    Wide state{}, increment{};
    U32 upper{};
    bool pending = false;

    U64 next() {
        constexpr Wide multiplier = Wide(0x2360ed051fc65da4ULL) << 64 | 0x4385df649fccf645ULL;
        state = state * multiplier + increment;
        return std::rotr(U64(state) ^ U64(state >> 64), int(state >> 122));
    }
    U32 word() {
        if (pending) { pending = false; return upper; }
        U64 pair = next();
        pending = true;
        upper = U32(pair >> 32);
        return U32(pair);
    }
public:
    /// Seed like numpy.random.PCG64(seed).
    explicit Pcg64(U64 seed) {
        U32 key = 0x43b0d7e5U;
        auto hash = [&](U32 x) {
            x ^= key;
            key *= 0x931e8875U;
            x *= key;
            return x ^ (x >> 16);
        };
        std::array<U32,4> pool{hash(U32(seed)),hash(U32(seed >> 32)),hash(0),hash(0)};
        for (std::size_t i=0; i<4; ++i) {
            for (std::size_t j=0; j<4; ++j) if (i != j) {
                U32 x = 0xca01f9ddU * pool[j] - 0x4973f715U * hash(pool[i]);
                pool[j] = x ^ (x >> 16);
            }
        }
        key = 0x8b51f9ddU;
        std::array<U64,4> out{};
        for (std::size_t i=0; i<8; ++i) {
            U32 x = pool[i%4] ^ key;
            key *= 0x58f38dedU;
            x *= key;
            out[i/2] |= U64(x ^ (x >> 16)) << (32*(i%2));
        }
        increment = ((Wide(out[2]) << 64 | out[3]) << 1) | 1;
        state = increment + (Wide(out[0]) << 64 | out[1]);
        next();
    }
    /// Uniform double in [0, 1) with 53 random bits.
    double uniform() { return double(next() >> 11) * 0x1p-53; }
    /// Unbiased multiply-high bounded integer with rejection.
    std::size_t below(std::size_t n) {
        if (!n) throw std::invalid_argument("empty sampling domain");
        if (n == 1) return 0;
        if (n == (U64(1) << 32)) return word();
        if (n < (U64(1) << 32)) {
            U64 p;
            do { p = U64(word()) * n; } while (U32(p) < U32(-U32(n)) % n);
            return p >> 32;
        }
        Wide p;
        do { p = Wide(next()) * n; } while (U64(p) < (-n) % n);
        return std::size_t(p >> 64);
    }
};

/// The historical reader sorts its sample after drawing without replacement.
/// Use Floyd's algorithm for sparse samples and a partial Fisher-Yates shuffle
/// for dense samples. Store only touched indices for a very large inventory.
inline std::vector<std::size_t> sample_ranks(std::size_t n, std::size_t count, std::uint64_t seed) {
    Pcg64 rng(seed);
    std::vector<std::size_t> picked;
    if (count >= n) return picked; ///< Empty denotes the whole inventory.
    if (n > 10000 && count > n/50) {
        std::unordered_map<std::size_t,std::size_t> moved;
        auto at = [&](std::size_t i) { auto it=moved.find(i); return it==moved.end()?i:it->second; };
        for (std::size_t i=n; i>n-count; --i) {
            std::size_t pos=rng.below(i);
            picked.push_back(at(pos));
            moved[pos]=at(i-1);
        }
    } else {
        std::unordered_set<std::size_t> used;
        for (std::size_t i=n-count; i<n; ++i) {
            std::size_t pos=rng.below(i+1);
            if (!used.insert(pos).second) used.insert(i);
        }
        picked.assign(used.begin(),used.end());
    }
    std::sort(picked.begin(),picked.end());
    return picked;
}

} // namespace wf::flow
