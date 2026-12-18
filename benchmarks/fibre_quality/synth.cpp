#include "quality.hpp"

#include <bit>
#include <numbers>

namespace fq {
namespace {
// Reproduce default_rng(integer): SeedSequence pool, PCG64 XSL-RR and
// 256-layer normal ziggurat. Generate strip boundaries from their equal area.
class Random {
    using Wide = __uint128_t;
    Wide state{}, increment{};
    uint32_t spare{};
    bool cached = false;
    static constexpr double tail = 3.6541528853610088;
    double x[256]{}, density[256]{};

    uint64_t next() {
        static constexpr Wide multiplier = (Wide{0x2360ed051fc65da4} << 64) | 0x4385df649fccf645;
        state = state * multiplier + increment;
        return std::rotr(uint64_t(state >> 64) ^ uint64_t(state), int(state >> 122));
    }
public:
    explicit Random(uint64_t seed) {
        uint32_t h = 0x43b0d7e5;
        auto mix = [&](uint32_t value) {
            value ^= h;
            h *= 0x931e8875;
            value *= h;
            return value ^ (value >> 16);
        };
        uint32_t pool[] = {mix(uint32_t(seed)), mix(uint32_t(seed >> 32)), mix(0), mix(0)};
        for (size_t i = 0; i < 4; ++i) for (size_t j = 0; j < 4; ++j) if (i != j) {
            uint32_t v = 0xca01f9dd * pool[j] - 0x4973f715 * mix(pool[i]);
            pool[j] = v ^ (v >> 16);
        }
        h = 0x8b51f9dd;
        uint64_t words[4]{};
        for (size_t i = 0; i < 8; ++i) {
            uint32_t v = pool[i%4] ^ h;
            h *= 0x58f38ded;
            v *= h;
            words[i/2] |= uint64_t(v ^ (v >> 16)) << (32*(i%2));
        }
        increment = (((Wide{words[2]} << 64) | words[3]) << 1) | 1;
        next();
        state += (Wide{words[0]} << 64) | words[1];
        next();

        density[0] = 1;
        x[255] = tail;
        density[255] = std::exp(-0.5*tail*tail);
        const double area = tail*density[255] + std::sqrt(std::numbers::pi/2)*std::erfc(tail/std::sqrt(2.0));
        x[0] = area/density[255];
        for (int i = 254; i >= 1; --i) {
            density[i] = density[i+1] + area/x[i+1];
            x[i] = std::sqrt(-2*std::log(density[i]));
        }
    }

    double uniform() { return (next() >> 11)*0x1p-53; }

    size_t cut(uint32_t count) {
        for (;;) {
            uint32_t word = spare;
            if (!cached) {
                const auto bits = next();
                word = uint32_t(bits);
                spare = uint32_t(bits >> 32);
            }
            cached = !cached;
            const uint64_t product = uint64_t(word)*count;
            if (uint32_t(product) >= (uint32_t(0)-count)%count) return 1 + (product >> 32);
        }
    }

    double normal() {
        for (;;) {
            const auto bits = next();
            const int i = bits & 255;
            const uint64_t magnitude = (bits >> 9) & ((uint64_t{1} << 52)-1);
            const double v = magnitude*0x1p-52*x[i];
            if (v < (i == 0 ? tail : i == 1 ? 0 : x[i-1])) return bits & 256 ? -v : v;
            if (i == 0) {
                double dx, dy;
                do {
                    dx = -std::log1p(-uniform())/tail;
                    dy = -std::log1p(-uniform());
                } while (2*dy <= dx*dx);
                return magnitude & 256 ? -(tail+dx) : tail+dx;
            }
            if ((density[i-1]-density[i])*uniform()+density[i] < std::exp(-0.5*v*v))
                return bits & 256 ? -v : v;
        }
    }
};

Curve jitter(Random& rng, Curve c) {
    Points noise(c.xyz.size());
    for (auto& point : noise) for (auto& v : point) v = rng.normal()*(0.3*3.2);
    Vec sum{};
    for (int i = -10; i <= 10; ++i) sum = sum + noise[std::clamp(i, 0, int(noise.size())-1)];
    for (size_t i = 0; i < noise.size(); ++i) {
        if (i) sum = sum + (noise[std::min(i+10,noise.size()-1)] - noise[i > 11 ? i-11 : 0]);
        for (size_t d = 0; d < 3; ++d) c.xyz[i][d] += sum[d]/21;
    }
    return c;
}
} // namespace

double Scene::warp_at(double x, double y) const {
    return warp * std::sin(2*std::numbers::pi*x/170) * std::cos(2*std::numbers::pi*y/230);
}
double Scene::z_of(int k, const std::string& family, Vec p) const {
    return z0() + warp_at(p[0],p[1]) + (k + (family == "H" ? 0.3 : 0.7))*spacing;
}
Label Scene::winding() const {
    return [*this](const Points& xyz) {
        Values out;
        for (const auto p : xyz) out.push_back((p[2]-z0()-warp_at(p[0],p[1]))/spacing);
        return out;
    };
}
Curves Scene::reference() const {
    Curves out;
    for (int k = 0; k < sheets; ++k) for (std::string family : {"H", "V"}) {
        for (int l = 0; l < int((size-12)/lane); ++l) {
            Curve c{family + std::to_string(k) + "-" + std::to_string(l), {}, family, {}, k};
            for (double s = 4; s < size-4; s += 0.5) {
                double across = 6 + l*lane + 0.8*std::sin(s/23+l);
                Vec p{s, across, 0};
                if (family == "V") std::swap(p[0],p[1]);
                p[2] = z_of(k, family, p);
                c.xyz.push_back(p);
            }
            out.push_back(std::move(c));
        }
    }
    return out;
}

Synthetic synth(const Scene& scene, double fraction) {
    Random rng(scene.seed);
    const auto refs = scene.reference();
    Synthetic result;
    auto& t = result.tracers;
    for (const char* name : {"perfect","fragmented","sheet_jumper","lane_switcher","drifter"})
        t.emplace_back(name, Curves{});
    for (auto& c : refs) t[0].second.push_back(jitter(rng,c));
    for (auto& c : refs) {
        std::vector<size_t> cuts{0,c.xyz.size()};
        for (int i = 0; i < 6; ++i) cuts.push_back(rng.cut(uint32_t(c.xyz.size()-2)));
        std::sort(cuts.begin(), cuts.end());
        for (size_t i = 1; i < cuts.size(); ++i) {
            const auto a = cuts[i-1], b = cuts[i];
            if (b-a > 4)
                t[1].second.push_back(jitter(rng, {c.id+"."+std::to_string(a),
                    Points(c.xyz.begin()+a,c.xyz.begin()+b), c.family}));
        }
    }
    std::vector<bool> chosen;
    for (size_t i = 0; i < refs.size(); ++i) chosen.push_back(rng.uniform() < fraction);
    for (size_t k = 0; k < refs.size(); ++k) {
        Curve jump = refs[k], change = refs[k], drift = refs[k];
        if (chosen[k]) {
            ++result.switches;
            const bool can_jump = jump.sheet+1 < scene.sheets;
            result.jumps += can_jump;
            const auto n = jump.xyz.size();
            for (size_t i = 0; i < n; ++i) {
                const double u = double(i) - double(n/2);
                if (can_jump) jump.xyz[i][2] += std::clamp(u/40,0.0,1.0)*scene.spacing;
                Vec& p = change.xyz[i];
                p[change.family == "H" ? 1 : 0] += std::clamp(u/20,0.0,1.0)*scene.lane;
                p[2] = scene.z_of(change.sheet,change.family,p);
                drift.xyz[i][2] += i*(0.8*scene.spacing/(n-1));
            }
        }
        t[2].second.push_back(jitter(rng,std::move(jump)));
        t[3].second.push_back(jitter(rng,std::move(change)));
        t[4].second.push_back(jitter(rng,std::move(drift)));
    }
    return result;
}
} // namespace fq
