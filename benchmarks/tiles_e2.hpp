#pragma once

#include "paired.hpp"
#include <numbers>

namespace e2 {
using namespace bench;
using Shape = std::array<int, 3>;
constexpr Shape shape{5, 5, 48};
constexpr int width = 96, budget = 32, nodes = 1200;
constexpr double rtol = 1e-9, turns = 1e-8;
constexpr int count(Shape s) { return s[0] * s[1] * s[2]; }

inline void rows(std::ostream& out, Shape dims, const Values& data, const Values& seed, double slope) {
    auto [z, y, x] = dims;
    int n = count(dims);
    require(data.size() == size_t(n) && seed.size() == data.size(), "incomplete support");
    auto finite = [](double v) { return std::isfinite(v); };
    require(std::ranges::all_of(data, finite) && std::ranges::all_of(seed, finite) && finite(slope), "nonfinite input");
    out << "WFROWS1 " << z << ' ' << y << ' ' << x << " 0 " << 4*n - x*y - x*z - y*z << '\n'
        << std::setprecision(17);
    for (int i = 0; i < n; ++i) {
        out << "1 " << data[i] - seed[i] << " 1 " << i << " 1\n";
        for (auto [step, extent, value] : {std::tuple{1, x, slope}, {x, y, 0.}, {x*y, z, 0.}}) {
            if (i / step % extent == extent - 1) continue;
            auto j = i + step;
            out << "0.25 " << value - (seed[j] - seed[i]) << " 2 " << i << " -1 " << j << " 1\n";
        }
    }
}

inline void validate(const Json& receipt, const std::string& problem, Shape dims, int sweep) {
    auto integer = [&](const char* key, int expected) {
        return receipt.at(key).is_number_integer() && receipt.at(key) == expected;
    };
    require(receipt.at("backend") == "cpu" && receipt.at("precision") == "float64" &&
            receipt.at("problem_sha256") == problem && integer("nodes", count(dims)) &&
            receipt.at("iterations").is_number_integer() && !receipt.contains("coarse_factor"), "wrong solve identity");
    if (sweep)
        require(receipt.at("method") == "multiplicative-schwarz" && integer("block_size", width) &&
                integer("blocks", (count(dims) + width - 1) / width) && integer("iterations", sweep), "wrong global sweep");
    else
        require(receipt.at("method") == "jacobi-pcg" && receipt.at("converged") == true, "tile did not converge");
}

inline void validate_merge(const Json& receipt) {
    auto& meta = receipt.at("result");
    require(receipt.at("status") == "COMPLETE" && receipt.at("last_stage") == "field" &&
            meta.at("method") == "tile-merge" && meta.at("pairs") == 1 && meta.at("converged").is_null() &&
            meta.at("signs") == Json::array({1, -1}) && meta.at("observed") == nodes && meta.at("stored") == nodes &&
            meta.contains("anchors") && meta.at("anchors") == Json::array({"coarse", "coarse"}),
            "incorrect tile join");
}

inline Strings generations(const Path& directory, const std::string& problem, int steps) {
    Strings chain(steps + 1);
    for (auto& entry : fs::directory_iterator(directory)) {
        auto name = entry.path().filename().string();
        if (name == "CURRENT") continue;
        require(digest(entry.path()) == name, "checkpoint digest changed");
        std::ifstream in(entry.path());
        std::string header, tag, identity, extra;
        std::getline(in, header);
        std::istringstream fields(header);
        int block, cursor;
        require(fields >> tag >> block >> identity >> cursor && !(fields >> extra) &&
                tag == "WFSCHWARZ1" && block == width && identity == problem, "wrong checkpoint problem or partition");
        require(cursor >= 0 && cursor <= steps && chain[cursor].empty(), "duplicate or invalid checkpoint cursor");
        chain[cursor] = name;
    }
    for (auto& id : chain) require(!id.empty(), "incomplete checkpoint sequence");
    require(read(directory / "CURRENT") == chain.back(), "wrong committed generation");
    return chain;
}

// Orthonormal DCT-II and its transpose diagonalize the reflected Neumann grid.
inline void transform(Values& v, bool inverse) {
    int step = 1;
    for (int n : {shape[2], shape[1], shape[0]}) {
        Values out(nodes);
        for (int i = 0; i < nodes; ++i) {
            int position = i / step % n;
            for (int j = 0; j < n; ++j) {
                int k = inverse ? j : position, x = inverse ? position : j;
                double weight = std::sqrt((k ? 2. : 1.) / n) * std::cos(std::numbers::pi * (x + .5) * k / n);
                out[i] += weight * v[i + (j - position) * step];
            }
        }
        v.swap(out);
        step *= n;
    }
}

struct Fixture {
    Values data = Values(nodes), trend = Values(nodes), expected = Values(nodes);
    double scale;

    double residual(const Values& field) const {
        double sum = 0;
        for (int i = 0; i < nodes; ++i) {
            double value = field[i] - data[i], center = field[i] - trend[i];
            for (auto [step, n] : {std::pair{1, 48}, {48, 5}, {240, 5}})
                for (int direction : {-1, 1}) {
                    int pos = i / step % n + direction;
                    int j = pos < 0 || pos >= n ? i : i + direction * step;
                    value -= .25 * ((field[j] - trend[j]) - center);
                }
            sum += value * value;
        }
        return std::sqrt(sum);
    }

    Fixture() {
        for (int i = 0; i < nodes; ++i) {
            int z = i / 240, y = i / 48 % 5, x = i % 48;
            trend[i] = 2.125 - x / 16.;
            data[i] = trend[i] + ((3*x + 5*y + 7*z) % 13 - 6) / 256.;
            expected[i] = data[i] - trend[i];
        }
        scale = residual(Values(nodes));
        transform(expected, false);
        for (int i = 0; i < nodes; ++i) {
            double eigen = 0;
            for (auto [step, n] : {std::pair{1, 48}, {48, 5}, {240, 5}}) {
                auto v = std::sin((i / step % n) * std::numbers::pi / (2*n));
                eigen += v * v;
            }
            expected[i] /= 1 + eigen;
        }
        transform(expected, true);
        for (int i = 0; i < nodes; ++i) expected[i] += trend[i];
        require(residual(expected) / scale < 1e-13, "invalid reference");
    }

    double energy(const Values& field) const {
        double sum = 0;
        for (int i = 0; i < nodes; ++i) {
            auto delta = field[i] - data[i];
            sum += delta * delta;
            for (auto [step, n] : {std::pair{1, 48}, {48, 5}, {240, 5}}) {
                if (i / step % n == n - 1) continue;
                double d = (field[i+step] - trend[i+step]) - (field[i] - trend[i]);
                sum += .25 * d * d;
            }
        }
        return sum;
    }
};
} // namespace e2
