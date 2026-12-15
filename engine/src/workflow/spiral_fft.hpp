#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

// The order of the factors, trigonometric table generation and butterfly
// sums follow SciPy 1.18.1's DUCC real transform. See docs/guides/surfaces/native-spiral.md
// for the license. Only lengths that factor into 2, 3 and 5 occur here.
namespace wf::flow::spiral_fft {
using Size = std::size_t;
using C = std::complex<double>;
using Spectrum = std::vector<C>;

// A line and its two kernel wings can overlap on the padded tail, since
// only the original line is retained. Use SciPy's real next_fast_len.
inline Size padded_length(Size n) {
    if (!n || n > 131072) throw std::invalid_argument("invalid spiral convolution length");
    for (;; ++n) {
        Size q = n;
        for (Size d : {2,3,5}) while (q % d == 0) q /= d;
        if (q == 1) return n;
    }
}

// Compose each angle from two smaller tables. Reducing to the first
// octant before the sin/cos evaluation fixes the rounding at the axes.
inline Spectrum roots(Size n) {
    if (!n || n > 131072) throw std::invalid_argument("invalid spiral FFT length");
    const auto step = static_cast<double>(std::numbers::pi_v<long double> / (4*n));
    const auto unit = [&](Size i) -> C {
        const auto octant = (8*i)/n;
        const auto k = 8*i % n;
        const auto a = (octant%2 ? n-k : k)*step;
        const auto c = std::cos(a), s = std::sin(a);
        switch (octant) {
            case 0: return { c, s};
            case 1: return { s, c};
            case 2: return {-s, c};
            case 3: return {-c, s};
            default: return {-1, 0};
        }
    };
    Size block = 2;
    while (block*block < n/2 + 1) block *= 2;
    Spectrum result(n), base(block);
    for (Size i = 0; i < block; ++i) base[i] = unit(i);
    for (Size i = 0; i <= n/2; i += block) {
        const auto a = unit(i);
        for (Size j = 0; j < block && i+j <= n/2; ++j)
            result[i+j] = base[j]*a;
    }
    for (Size i = n/2+1; i < n; ++i) result[i] = std::conj(result[n-i]);
    return result;
}

class RealPlan {
    friend class PackedPlan;
    struct Stage { Size groups, radix, width; };
    using Bins = std::array<C,5>;
    Spectrum phase;
    std::vector<Stage> stages;

    // One butterfly. The negative sign gives the forward transform.
    static Bins combine(const Bins& a, Size radix, bool forward) {
        const auto rotate = [forward](C z) -> C {
            return forward ? C(z.imag(), -z.real()) : C(-z.imag(), z.real());
        };
        if (radix == 2) return {a[0]+a[1], a[0]-a[1]};
        if (radix == 4) {
            const auto u = a[0]+a[2], v = a[0]-a[2], w = a[1]+a[3], t = rotate(a[1]-a[3]);
            return {u+w,v+t,u-w,v-t};
        }
        const auto u = a[1]+a[radix-1], v = rotate(a[1]-a[radix-1]);
        if (radix == 3) {
            const auto s = a[0]-0.5*u, t = 0.86602540378443864676*v;
            return {a[0]+u,s+t,s-t};
        }
        constexpr double c1 = 0.30901699437494742410, s1 = 0.95105651629515357212;
        constexpr double c2 = -0.80901699437494742410, s2 = 0.58778525229247312917;
        const auto w = a[2]+a[3], t = rotate(a[2]-a[3]);
        const auto a1 = a[0]+c1*u+c2*w, b1 = s1*v+s2*t;
        const auto a2 = a[0]+c2*u+c1*w, b2 = s2*v-s1*t;
        return {a[0]+u+w,a1+b1,a2+b2,a2-b2,a1-b1};
    }

    // Nyquist inputs are real. Only the radix two and four stages can
    // have an even width. Combine the odd terms before multiplying.
    static Bins nyquist(const Bins& a, Size radix, bool forward) {
        if (radix == 2) {
            if (forward) {
                const C z(a[0].real(),-a[1].real());
                return {z,std::conj(z)};
            }
            return {2*a[0].real(),-2*a[0].imag()};
        }
        constexpr auto root = std::numbers::sqrt2;
        if (forward) {
            const auto x = (root/2)*(a[1].real()-a[3].real());
            const auto y = (-root/2)*(a[1].real()+a[3].real());
            const C u(a[0].real()+x,y-a[2].real()), v(a[0].real()-x,y+a[2].real());
            return {u,v,std::conj(v),std::conj(u)};
        }
        const auto u = a[0]+a[1], v = a[0]-a[1];
        return {2*u.real(),root*(v.real()-u.imag()),-2*v.imag(),-root*(v.real()+u.imag())};
    }

    void pass(const Stage& stage, const Spectrum& data, Spectrum& scratch, bool forward) const {
        const auto [groups, radix, width] = stage;
        const Size size = radix*width;
        for (Size g = 0; g < groups; ++g) {
            for (Size k = 0; k <= width/2; ++k) {
                const bool edge = 2*k == width;
                Bins a{};
                for (Size j = 0; j < radix; ++j) {
                    const Size col = (g+j*groups)*width + k;
                    a[j] = forward ? data[col] : data[g*size + j*width + k];
                    if (forward && !edge && k && j)
                        a[j] *= std::conj(phase[groups*j*k]);
                }
                const auto b = edge ? nyquist(a,radix,forward) : combine(a,radix,forward);
                for (Size j = 0; j < radix; ++j) {
                    const auto base = forward ? g*size : (g+j*groups)*width;
                    const auto index = forward ? j*width+k : k;
                    auto z = b[j];
                    if (!forward && !edge && k && j) z *= phase[groups*j*k];
                    scratch[base+index] = z;
                    if (!edge && k)
                        scratch[base+(forward ? size : width)-index] = std::conj(z);
                }
            }
        }
    }
public:
    explicit RealPlan(Size n) : phase(roots(n)) {
        Size groups = 1;
        auto append = [&](Size radix) {
            n /= radix;
            stages.push_back({groups,radix,n});
            groups *= radix;
        };
        Size even = n;
        while (even % 4 == 0) even /= 4;
        if (even % 2 == 0) append(2);
        for (Size radix : {4,3,5}) while (n % radix == 0) append(radix);
        if (n != 1) throw std::invalid_argument("invalid Gaussian FFT length");
    }

    // Strided sub-transforms first in the forward direction. Use the
    // reverse factor order to undo them. The inverse is unscaled.
    void transform(Spectrum& data, Spectrum& scratch, bool forward) const {
        if (data.size() != phase.size() || scratch.size() != data.size() || &data == &scratch)
            throw std::invalid_argument("invalid spiral FFT buffers");
        for (Size i = 0; i < stages.size(); ++i) {
            pass(stages[forward ? stages.size()-1-i : i],data,scratch,forward);
            data.swap(scratch);
        }
    }
};
} // namespace wf::flow::spiral_fft
