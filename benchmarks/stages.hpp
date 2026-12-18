#pragma once

#include "bench.hpp"
#include <bit>
#include <charconv>
#include <numbers>

namespace bench {
using Shape = std::array<int64_t, 3>;

inline Shape triplet(const std::string& text) {
    Shape result{};
    std::istringstream input(text);
    char comma;
    for (int i = 0; i < 3; ++i) {
        if (i) require(input >> comma && comma == ',', "expected Z,Y,X");
        require(input >> result[i] && result[i] >= 0, "expected nonnegative Z,Y,X");
    }
    require(input.eof(), "expected Z,Y,X");
    return result;
}

inline std::pair<Shape, Shape> crop(Shape shape, int64_t size, const Json& where) {
    Shape lo{}, hi{};
    if (!where.is_null()) lo = triplet(where.get<std::string>());
    for (int i = 0; i < 3; ++i) {
        if (where.is_null()) lo[i] = std::max<int64_t>(0, shape[i] / 2 - size / 2);
        require(size > 0 && shape[i] > 0 && lo[i] <= shape[i] - std::min(size, shape[i]), "crop leaves the scan");
        hi[i] = lo[i] + std::min(size, shape[i]);
    }
    return {lo, hi};
}

inline Json stage_seconds(const Path& events, std::string_view field_status = {}) {
    std::istringstream input(read(events));
    std::map<std::string, double> start;
    auto out = Json::object();
    for (std::string line; std::getline(input, line);) {
        auto e = Json::parse(line);
        if (e["event"] != "stage.start" && e["event"] != "stage.end") continue;
        auto stage = e.at("stage").get<std::string>();
        if (e["event"] == "stage.start") start[stage] = e.at("elapsed_s");
        else if (start.contains(stage)) {
            if (stage == "field" && !field_status.empty())
                require(e.at("status") == field_status, "field event disagrees with receipt");
            out[stage] = e.at("elapsed_s").get<double>() - start.at(stage);
        }
    }
    return out;
}

inline double rounded(double value, int digits) {
    char buf[350];
    auto end = std::to_chars(buf, buf + sizeof buf, value, std::chars_format::fixed, digits);
    require(end.ec == std::errc{} && std::isfinite(value), "invalid measurement");
    return std::stod(std::string(buf, end.ptr));
}

inline constexpr const char* shares[]{"min", "p10", "mean", "p90", "max"};
inline Json band(Json occupied = nullptr, std::string source = "--occupied") {
    if (occupied.is_null())
        return {{"source", "measured scrolls"}, {"min", .029}, {"p10", .130},
                {"mean", .243}, {"p90", .330}, {"max", .574}};
    Json result{{"source", source}};
    for (auto key : shares) result[key] = occupied;
    return result;
}

inline Json banded(double value, const Json& fraction) {
    Json result;
    for (auto key : shares) result[key] = rounded(value * fraction.at(key).get<double>(), 1);
    return result;
}

// NumPy PCG64 state after default_rng(20261215). Consume one uint8 array per plane.
struct Noise {
    using Wide = __uint128_t;
    Wide state = (Wide{0x546923a601912e5b} << 64) | 0x32f2a5910195707f;
    uint32_t next_half = 0;
    bool pending = false;
    uint32_t word() {
        if (pending) {
            pending = false;
            return next_half;
        }
        constexpr Wide mul = (Wide{0x2360ed051fc65da4} << 64) | 0x4385df649fccf645;
        constexpr Wide inc = (Wide{0x2773378008777f6b} << 64) | 0xb84cfe0eff3164bd;
        state = state * mul + inc;
        auto value = std::rotr(uint64_t(state >> 64) ^ uint64_t(state), int(state >> 122));
        next_half = value >> 32;
        pending = true;
        return uint32_t(value);
    }
    void add(std::string& plane) {
        unsigned remaining = 0, buffer = 0;
        for (char& pixel : plane) {
            unsigned scaled;
            do {
                if (!remaining) {
                    buffer = word();
                    remaining = 4;
                }
                --remaining;
                scaled = 30 * (buffer & 255);
                buffer >>= 8;
            } while ((scaled & 255) < 256 % 30);
            pixel = char(static_cast<unsigned char>(pixel) + (scaled >> 8));
        }
    }
};

inline void synthetic(const Path& path, int side, bool spiral) {
    require(side > 0 && uint64_t(side) * side <= INT64_MAX / uint64_t(side), "invalid synthetic shape");
    std::string n = std::to_string(side);
    std::string header = "{'descr': '|u1', 'fortran_order': False, 'shape': (" + n + ", " + n + ", " + n + "), }";
    header.append(21 - n.size(), ' ');
    header.append(64 - (11 + header.size()) % 64, ' ');
    header += '\n';
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary);
    file.write("\x93NUMPY\x01\x00", 8);
    file.put(char(header.size() & 255)).put(char(header.size() >> 8)) << header;
    std::string sheet(size_t(side) * side, '\0');
    if (spiral) {
        float center = (side - 1) / 2.f;
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x) {
                float dy = y - center, dx = x - center;
                float angle = std::atan2(dy, dx) / (2 * std::numbers::pi_v<float>);
                float phase = std::fmod(std::hypot(dy, dx) - 40 * angle, 40.f);
                if (phase < 0) phase += 40;
                sheet[size_t(y) * side + x] = phase < 8 ? char(180) : 25;
            }
    }
    Noise noise;
    for (int z = 0; z < side; ++z) {
        if (spiral) {
            auto plane = sheet;
            noise.add(plane);
            file << plane;
        } else {
            std::fill(sheet.begin(), sheet.end(), z % 4 < 2 ? char(255) : 0);
            file << sheet;
        }
    }
    file.close();
}
} // namespace bench
