#include "profile.hpp"
#include "wf/arrays.hpp"
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace hv;
using wf::flow::Array;
using wf::flow::load_array;
using wf::flow::Path;

void require(bool ok, const char *reason) {
    if (!ok)
        throw std::runtime_error(reason);
}

// Only accept pre-cropped SPZFIBR1 files. Coordinates are local XYZ voxel indices.
std::vector<Trace> read_lines(const Path &file) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    require(std::filesystem::is_regular_file(file) &&
                std::filesystem::file_size(file) <= 64 * 1024 * 1024,
            "expected a fibre crop <=64 MiB");
    std::ifstream f(file, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    char magic[8];
    f.read(magic, 8);
    require(std::string_view(magic, 8) == "SPZFIBR1", "invalid fibre header");
    std::vector<Trace> lines;
    while (f.peek() != EOF) {
        int family = f.get();
        std::uint32_t n;
        f.read(reinterpret_cast<char *>(&n), 4);
        require((family == 0 || family == 1) && n >= 2 && n <= 1000000, "invalid fibre record");
        Trace line{family, {}};
        for (unsigned j = 0; j < n; ++j) {
            float p[3];
            f.read(reinterpret_cast<char *>(p), 12);
            for (auto a : p)
                require(std::isfinite(a), "nonfinite coordinate");
            line.points.push_back({p[0], p[1], p[2]});
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

struct Crop {
    Array ct, rays, qual, mask;
    std::vector<Trace> lines;
    explicit Crop(const Path &dir) {
        const auto shape = wf::flow::array_shape(dir / "ct.npy");
        require(shape.size() == 3, "expected CT ZYX");
        for (auto d : shape)
            require(d >= 2 && d <= 256, "use a 2..256 voxel crop per axis");
        auto rs = wf::flow::array_shape(dir / "rays.npy");
        require(rs.size() == 2 && rs[0] > 0 && rs[0] <= 1000000 && rs[1] == 6, "expected N x 6 rays");
        ct = load_array(dir / "ct.npy");
        rays = load_array(dir / "rays.npy");
        for (double x : ct.data)
            require(std::isfinite(x), "nonfinite CT");
        for (double x : rays.data)
            require(std::isfinite(x), "nonfinite ray");
        const bool dense = std::filesystem::exists(dir / "qual.npy");
        require(dense == std::filesystem::exists(dir / "validity.npy"), "supply both qual and validity");
        if (dense) {
            auto q = shape;
            q.push_back(2);
            require(wf::flow::array_shape(dir / "qual.npy") == q &&
                        wf::flow::array_shape(dir / "validity.npy") == shape,
                    "expected ZYX2 V,H with matching ZYX validity");
            qual = load_array(dir / "qual.npy");
            mask = load_array(dir / "validity.npy");
            for (auto x : mask.data)
                require(x == 0 || x == 1, "nonbinary mask");
            for (auto x : qual.data)
                require(x >= 0 && x <= 1, "invalid probability");
        }
        if (std::filesystem::exists(dir / "fibres.bin"))
            lines = read_lines(dir / "fibres.bin");
        require(dense || !lines.empty(), "missing fibre evidence");
    }
    Sample at(Point p) const {
        int lo[3];
        for (int k = 0; k < 3; ++k) {
            int last = int(ct.shape[2 - k]) - 1;
            if (!(p[k] >= 0 && p[k] <= last))
                return {0, {}, false};
            lo[k] = std::min(int(p[k]), last - 1);
        }
        Sample s{0};
        for (int b = 0; b < 8; ++b) {
            double w = 1;
            std::size_t idx = 0;
            for (int k = 2; k >= 0; --k) {
                int bit = (b >> k) & 1;
                double frac = p[k] - lo[k];
                w *= bit ? frac : 1 - frac;
                idx = idx * ct.shape[2 - k] + lo[k] + bit;
            }
            if (w == 0)
                continue;
            s.ct += w * ct.data[idx];
            if (!mask.data.empty()) {
                if (!mask.data[idx])
                    return {0, {}, false};
                for (int f = 0; f < 2; ++f)
                    s.scores[f] += w * qual.data[2 * idx + f];
            }
        }
        return s;
    }
};

void run(const Crop &crop, double floor, bool swap, bool reverse) {
    constexpr int radius = 22;
    std::cout << "ray,depth_vox,order,continuous,ct_min,ct_drop,dark_count\n";
    for (std::size_t i = 0; i < crop.rays.shape[0]; ++i) {
        auto v = crop.rays.data.data() + 6 * i;
        Point p{v[0], v[1], v[2]}, n{v[3], v[4], v[5]};
        double norm = length(n);
        require(std::abs(norm - 1) < .001, "expected unit XYZ normals");
        for (auto &a : n)
            a *= (reverse ? -1 : 1) / norm;
        auto start = advance(p, n, -radius);
        std::vector<Sample> ray;
        for (int j = -radius; j <= radius; ++j)
            ray.push_back(crop.at(advance(p, n, j)));
        auto ev = project(crop.lines, start, n, ray, crop.qual.data.empty());
        if (swap) {
            for (auto &s : ray)
                std::swap(s.scores[0], s.scores[1]);
            for (auto &w : ev.witnesses)
                w.family = 1 - w.family;
        }
        auto emit = [&](Candidate c) {
            // Interpolate symmetric windows for half-index transitions.
            double trough = 1e300, flank = 0;
            int dark = 0;
            for (int j = -4; j <= 4; ++j) {
                double t = c.depth + j;
                int a = int(std::floor(t)), b = int(std::ceil(t));
                if (a < 0 || b >= int(ray.size()) || !ray[a].valid || !ray[b].valid)
                    return;
                double x = .5 * (ray[a].ct + ray[b].ct);
                if (std::abs(j) <= 1) {
                    trough = std::min(trough, x);
                    dark += x < floor;
                }
                if (std::abs(j) >= 3)
                    flank += x * .25;
            }
            std::cout << i << ',' << c.depth - radius << ',' << c.order << ',' << c.continuous << ','
                      << trough << ',' << flank - trough << ',' << dark << '\n';
        };
        for (auto c : ct_pairs(ray, floor))
            emit(c);
        for (auto c : transitions(ray, 7)) {
            c.continuous = ev.supports(c, 6);
            emit(c);
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 4, "usage: hv_boundaries CROP CT_FLOOR normal|swap|reverse|both");
        std::string mode = argv[3];
        require(mode == "normal" || mode == "swap" || mode == "reverse" || mode == "both",
                "bad control");
        std::size_t used = 0;
        double threshold = std::stod(argv[2], &used);
        require(std::isfinite(threshold) && used == std::string_view(argv[2]).size(),
                "invalid CT floor");
        std::cout.exceptions(std::ios::badbit | std::ios::failbit);
        run(Crop(argv[1]), threshold, mode == "swap" || mode == "both",
            mode == "reverse" || mode == "both");
        std::cout.flush();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
