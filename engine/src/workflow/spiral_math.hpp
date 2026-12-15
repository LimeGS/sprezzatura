#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

// The reference selects NumPy's x86-64-v4 kernels on capable Linux hosts.
// A single rounded bit can switch the winning sheet. Use the same range
// reduction and polynomial coefficients in scalar binary64 arithmetic.
// Numerical constants from NumPy 2.4.6, numpy/_core/src/umath/svml,
// svml_z0_{atan2,exp}_d_ha.s (Intel Corporation, 1996-2023).
// The BSD-3-Clause notice is included in docs/native-spiral.md.
namespace wf::flow::spiral_math {

#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool use_vector_math() {
    static const bool supported = __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512cd") &&
        __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("fma");
    return supported;
}

// Reduce atan(y/x) about one of 0, 1/2, 1, 3/2, infinity. Keep the
// quotient residual until the final polynomial correction.
__attribute__((target("avx512f,avx512vl,fma")))
inline double reduced_angle(double y, double x) {
    const double a = std::abs(y), b = std::abs(x);
    if (std::min(a,b) < 0x1p-960 || std::max(a,b) > 0x1p960) return std::atan2(y,x);
    constexpr double pi = std::numbers::pi;
    constexpr std::array<double,5> slope{0,0.5,1,1.5,1};
    constexpr std::array<double,5> hi{
        0, 0x1.dac670561bb4fp-2, pi/4, 0x1.f730bd281f69bp-1, pi/2};
    constexpr std::array<double,5> lo{
        0, 0x1.a2b7f222f65e2p-56, 0x1.1a62633145c07p-55, 0x1.007887af0cbbdp-56, 0x1.1a62633145c07p-54};
    const auto index = (a > 7./16*b) + (a > 11./16*b) + (a > 19./16*b) + (a > 39./16*b);
    const auto p = std::fma(-slope[index], b, index == 4 ? 0. : a);
    const auto q = std::fma( slope[index], a, index == 4 ? 0. : b);
    auto inv = _mm_cvtsd_f64(_mm_rcp14_sd(_mm_setzero_pd(), _mm_set_sd(q)));
    for (int i=0; i<2; ++i) inv = std::fma(inv, std::fma(-q, inv, 1.), inv);
    const auto u = p*inv;
    auto correction = std::fma(-q,u,p)*inv + lo[index];
    if (x < 0) correction -= 0x1.1a64000000000p-53;
    const auto z = u*u;
    const auto z2 = z*z;
    constexpr double c[] = {
        0x1.be4fbe6733718p-7, -0x1.04cd71f92185ep-5, 0x1.6ad5558fe19c9p-5, -0x1.a9e755ca13d23p-5,
        0x1.e12f1edf7c393p-5, -0x1.1108d326c68edp-4, 0x1.3b132b731e73ap-4, -0x1.745d119677a4fp-4,
        0x1.c71c719f99f96p-4, -0x1.2492492441a21p-3, 0x1.9999999998f43p-3, -0x1.5555555555552p-2};
    double even = c[0], odd = c[1];
    for (int i=2; i<12; i+=2) {
        even = std::fma(even, z2, c[i]);
        odd = std::fma(odd, z2, c[i+1]);
    }
    const double angle = hi[index] + (u + std::fma(z*std::fma(even,z,odd),u,correction));
    return std::copysign(x < 0 ? pi-angle : angle, y);
}

// Kernel arguments lie in [-32,0] up to roundoff. Reduce x to
// k*log(2)/16 + r and keep the relative rounding error of 2^(j/16).
__attribute__((target("fma")))
inline double reduced_exp(double x) {
    constexpr double scale[] = {
        1., 0x1.0b5586cf9890fp+0, 0x1.172b83c7d517bp+0, 0x1.2387a6e756238p+0,
        0x1.306fe0a31b715p+0, 0x1.3dea64c123422p+0, 0x1.4bfdad5362a27p+0, 0x1.5ab07dd485429p+0,
        0x1.6a09e667f3bcdp+0, 0x1.7a11473eb0187p+0, 0x1.8ace5422aa0dbp+0, 0x1.9c49182a3f090p+0,
        0x1.ae89f995ad3adp+0, 0x1.c199bdd85529cp+0, 0x1.d5818dcfba487p+0, 0x1.ea4afa2a490dap+0};
    constexpr double residual[] = {
        0., 0x1.79aa65d837b6dp-54, -0x1.01b15eaa59348p-55, 0x1.68efde3a8a894p-54,
        0x1.34d754db0abb6p-55, 0x1.59f48a72a4c6dp-55, 0x1.690cebb7aafb0p-56, 0x1.063e1e21c5409p-54,
        -0x1.3b3efbf5e2228p-54, -0x1.b32dcb94da51dp-56, 0x1.db72fc1f0eab4p-55, 0x1.1affc2b91ce27p-56,
        0x1.c1a7792cb3387p-55, 0x1.36eae30af0cb3p-56, 0x1.4a385a63d07a7p-56, -0x1.ff7128fd391f0p-55};
    const int k = static_cast<int>(std::floor(x*std::numbers::log2e*16));
    const auto j = k & 15;
    const auto r = std::fma(-k/16., 0x1.abc9e3b39803fp-56, std::fma(-k/16., std::numbers::ln2, x));
    const auto r2 = r*r;
    const double end = std::fma(0x1.7411836940c04p-10, r, 0x1.1101cbbc265c0p-7);
    const double mid = std::fma(0x1.55557242d68fep-5, r, 0x1.5555553939732p-3);
    const double start = std::fma(0x1.000000000d008p-1, r, 0x1.fffffffffff70p-1);
    const auto p = std::fma(std::fma(std::fma(end,r2,mid),r2,start),r,residual[j]);
    return std::ldexp(std::fma(scale[j],p,scale[j]),(k-j)/16);
}

inline double azimuth(double y, double x) {
    return use_vector_math() ? reduced_angle(y,x) : std::atan2(y,x);
}

inline double gaussian(double x) {
    return use_vector_math() && x >= -33. && x <= 0. ? reduced_exp(x) : std::exp(x);
}
#else
inline double azimuth(double y, double x) { return std::atan2(y,x); }
inline double gaussian(double x) { return std::exp(x); }
#endif

} // namespace wf::flow::spiral_math
