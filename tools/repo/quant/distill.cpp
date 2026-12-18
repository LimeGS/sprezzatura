#include "study.hpp"
#include "quant/adapter.hpp"
#include <lapacke.h>
#include <numbers>

namespace quant {
namespace {
template<size_t N>
double quantize(const std::array<double, N>& x, std::array<int, N>& q) {
    double peak = 1e-12;
    for (double v : x) peak = std::max(peak, std::abs(v));
    const auto scale = peak / 127;
    for (size_t i = 0; i < N; ++i) q[i] = int(std::nearbyint(x[i] / scale));
    return scale;
}
using Features = std::array<double, 5>;
using Output = std::array<double, 2>;
struct Statistics {
    double gram[25]{}, rhs[10]{};

    void accumulate(Maps ref, Maps pred, size_t side) {
        const auto n = side*side*side, samples = std::min<size_t>(n, 65536);
        const double stride = samples == 1 ? 0 : double(n-1) / double(samples-1);
        for (size_t j = 0; j < samples; ++j) {
            const size_t i = j+1 == samples ? n-1 : size_t(double(j)*stride);
            const auto x = i%side, y = i/side%side, z = i/side/side;
            const auto d = std::min({x, y, z, side-1-x, side-1-y, side-1-z});
            const double angle = 2*std::numbers::pi*pred[n+i];
            const Features f{1, std::tanh(pred[i]/3.), std::sin(angle), std::cos(angle),
                             std::max(0., 1.-8.*double(d)/double(side))};
            const double margin = ref[i] - std::log(0.25);
            const double weight = std::abs(margin) < .0625 ? 2 : margin >= 0 ? 1 : .1;
            for (int k = 0; k < 5; ++k) {
                for (int l = 0; l < 5; ++l) gram[5*k+l] += weight*f[k]*f[l];
                for (int l = 0; l < 2; ++l) {
                    const auto p = i+l*n;
                    const auto delta = (double(ref[p])-pred[p]) / (l ? .005 : .02);
                    rhs[2*k+l] += weight*f[k]*std::clamp(delta, -1., 1.);
                }
            }
        }
    }

    Json fit(int rank, int steps) {
        const double total = gram[0];
        for (double& v : gram) v /= total;
        for (double& v : rhs) v /= total;
        for (int i = 0; i < 5; ++i) gram[6*i] += .05;
        auto a = std::to_array(gram);
        auto b = std::to_array(rhs);
        lapack_int piv[5];
        require(!LAPACKE_dgesv(LAPACK_ROW_MAJOR, 5, 2, a.data(), 5, piv, b.data(), 2), "adapter solve failed");
        double s[2], left[10], right[4];
        require(!LAPACKE_dgesdd(LAPACK_ROW_MAJOR, 'S', 5, 2, b.data(), 2, s, left, 2, right, 2),
                "adapter SVD failed");
        Features u[2];
        Output v[2];
        for (int k = 0; k < rank; ++k) {
            for (int i = 0; i < 5; ++i) u[k][i] = left[2*i+k]*std::sqrt(s[k]);
            for (int j = 0; j < 2; ++j) v[k][j] = right[2*k+j]*std::sqrt(s[k]);
        }
        Json factors;
        double best = INFINITY;
        for (int step = 0; step <= steps; ++step) {
            Features qa[2];
            Output qb[2], w[5]{};
            Json trial = Json::array();
            for (int k = 0; k < rank; ++k) {
                std::array<int, 5> qu;
                std::array<int, 2> qv;
                const auto su = quantize(u[k], qu), sv = quantize(v[k], qv);
                trial.push_back({{"u", qu}, {"v", qv}, {"scale", su*sv}});
                for (int j = 0; j < 2; ++j) qb[k][j] = qv[j]*sv;
                for (int i = 0; i < 5; ++i) {
                    qa[k][i] = qu[i]*su;
                    for (int j = 0; j < 2; ++j) w[i][j] += qa[k][i]*qb[k][j];
                }
            }
            double cost = 0;
            for (int i = 0; i < 5; ++i) for (int j = 0; j < 2; ++j) {
                double gw = 0;
                for (int l = 0; l < 5; ++l) gw += gram[5*i+l]*w[l][j];
                cost += w[i][j]*(gw-2*rhs[2*i+j]);
                // Straight-through derivative: both updates use the same rounded forward.
                const auto grad = gw-rhs[2*i+j];
                for (int k = 0; k < rank; ++k) {
                    u[k][i] -= .1*grad*qb[k][j];
                    v[k][j] -= .1*grad*qa[k][i];
                }
            }
            require(std::isfinite(cost), "nonfinite adapter loss");
            if (cost < best) { factors = std::move(trial); best = cost; }
        }
        return factors;
    }
};
} // namespace

Json distill(const Path& path, Maps teacher, Maps student, int rank, int steps) {
    const auto profile = wf::flow::read_json(path);
    const size_t side = profile.at("side").size_value();
    require(profile.at("model").str() == "winding" && !profile.at("layers").object().empty() &&
            !profile.has("output_adapter") && side && side <= 512 && rank >= 1 && rank <= 2 &&
            steps >= 0 && steps <= 512, "expected base Winding profile and valid rank and steps");
    const auto input = wf::nn::quant::profile_input(profile);
    const auto size = 5*side*side*side;
    require(!teacher.empty() && teacher.size() == student.size() && teacher.size()%size == 0,
            "expected paired NCZYX maps");
    Statistics stats;
    for (size_t i = 0; i < teacher.size(); i += size) {
        const auto a = teacher.subspan(i, size), b = student.subspan(i, size);
        for (auto maps : {a, b}) for (auto x : maps)
            if (!std::isfinite(x)) throw std::invalid_argument("nonfinite calibration maps");
        stats.accumulate(a, b, side);
    }
    Json result{{"schema", "winding-residual-v1"}, {"side", side}, {"surface_input", input_name(input)},
                {"device", profile.at("device").str()}, {"checkpoint_sha256", profile.at("checkpoint_sha256").str()},
                {"layers_sha256", digest(profile.at("layers").dump())}, {"windows", teacher.size()/size},
                {"steps", steps}, {"factors", stats.fit(rank, steps)}};
    for (auto key : {"accelerate", "fp32_qdq"}) result[key] = profile.has(key) && profile.at(key).boolean();
    auto bound = profile.object();
    bound.emplace("output_adapter", wf::flow::parse_json(result.dump()));
    // The same reader used by the deployed worker must accept the emitted binding.
    (void)wf::nn::quant::OutputAdapter{wf::flow::Json(std::move(bound))};
    return result;
}
} // namespace quant
