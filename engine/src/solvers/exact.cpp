#include "error_text.hpp"
#include "wf/exact.h"

#include "arithmetic.hpp"

#include <openssl/bn.h>

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using wf::arithmetic::require;
using Input = wf_exact_input_v1;

void check(int success) {
    if (!success) throw std::runtime_error("exact integer operation failed");
}

BN_CTX* context() {
    thread_local std::unique_ptr<BN_CTX, decltype(&BN_CTX_free)> ctx(BN_CTX_new(), BN_CTX_free);
    if (!ctx) throw std::bad_alloc();
    return ctx.get();
}

// Keep all integer operations signed. No conversion through decimal strings
// or extended-precision floating point is involved in the acceptance test.
class Integer {
    std::unique_ptr<BIGNUM, decltype(&BN_free)> value{BN_new(), BN_free};

public:
    explicit Integer(BN_ULONG word = 0) {
        if (!value) throw std::bad_alloc();
        check(BN_set_word(value.get(), word));
    }
    Integer(const Integer& other) : value(BN_dup(other.get()), BN_free) {
        if (!value) throw std::bad_alloc();
    }
    Integer& operator=(const Integer& other) {
        if (this != &other) {
            Integer copy(other);
            *this = std::move(copy);
        }
        return *this;
    }
    Integer(Integer&&) noexcept = default;
    Integer& operator=(Integer&&) noexcept = default;
    ~Integer() = default;
    const BIGNUM* get() const { return value.get(); }
    BIGNUM* get() { return value.get(); }
    int bits() const { return BN_num_bits(get()); }
    bool zero() const { return BN_is_zero(get()); }
    bool one() const { return BN_is_one(get()); }
    Integer& operator+=(const Integer& other) {
        check(BN_add(get(), get(), other.get()));
        return *this;
    }
    Integer& operator-=(const Integer& other) {
        check(BN_sub(get(), get(), other.get()));
        return *this;
    }
};

Integer shift(const Integer& a, int bits) {
    Integer result;
    check(BN_lshift(result.get(), a.get(), bits));
    return result;
}

Integer operator*(const Integer& a, const Integer& b) {
    Integer product;
    check(BN_mul(product.get(), a.get(), b.get(), context()));
    return product;
}

Integer operator-(Integer a, const Integer& b) {
    a -= b;
    return a;
}

Integer divide(const Integer& a, const Integer& b) {
    Integer result;
    check(BN_div(result.get(), nullptr, a.get(), b.get(), context()));
    return result;
}

// Every input has an exact integral representation in units 1/D, D=2^p.
// Choose p once per verification. Both the saved and reference fields then
// use precisely the same scaling, including at binary64's subnormal boundary.
struct Scale {
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
    static_assert(std::numeric_limits<BN_ULONG>::digits >= 53);

    int power = 2;  // edge averages divide by four

    static std::pair<BN_ULONG, int> parts(double x) {
        require(std::isfinite(x), "nonfinite exact operand");
        if (x == 0) return {0, 0};
        int exponent = 0;
        const auto mantissa = static_cast<BN_ULONG>(std::ldexp(std::frexp(std::abs(x), &exponent), 53));
        const auto zeros = std::countr_zero(mantissa);
        return {mantissa >> zeros, exponent - 53 + zeros};
    }
    void include(double x) { power = std::max(power, -parts(x).second); }
    Integer operator()(double x) const {
        const auto [word, exponent] = parts(x);
        auto result = shift(Integer(word), power + exponent);
        BN_set_negative(result.get(), x < 0);
        return result;
    }
};

Scale validate(const Input& in) {
    // Subnormal inputs must survive even on hosts configured by a numerical
    // runtime before the library was loaded. Inspect the bits after arithmetic.
    volatile double tiny = std::numeric_limits<double>::denorm_min();
    require(std::bit_cast<uint64_t>(tiny + tiny) == 2 && std::fegetround() == FE_TONEAREST,
            "exact verification requires gradual underflow and round-to-nearest");
    Scale scale;
    size_t count = 1;
    for (size_t n : in.shape_zyx) {
        require(n > 0 && n <= 4096 / count, "invalid exact grid");
        count *= n;
    }
    require(count == in.nodes && in.target_xyz && in.weights && in.saved && in.fixed,
            "invalid exact buffers");
    require(!in.rows || (in.width && in.width <= 8192 / in.rows && in.indices &&
                         in.coefficients && in.row_weights && in.targets && in.groups),
            "invalid exact stencil buffers");
    require(in.rtol > 0, "invalid exact tolerance");
    scale.include(in.rtol);
    for (double pitch : in.spacing_xyz) {
        require(pitch > 0, "invalid exact spacing");
        scale.include(pitch);
    }
    for (size_t i = 0; i < in.nodes; ++i) {
        require(in.weights[i] > 0, "invalid exact weight");
        scale.include(in.weights[i]);
        scale.include(in.saved[i]);
        if (!std::isnan(in.fixed[i])) scale.include(in.fixed[i]);
        for (size_t d = 0; d < 3; ++d) scale.include(in.target_xyz[3 * i + d]);
    }
    for (size_t i = 0; i < in.rows; ++i) {
        require(in.row_weights[i] >= 0 && in.groups[i] >= -1, "invalid exact stencil weight or group");
        scale.include(in.row_weights[i]);
        scale.include(in.targets[i]);
        for (size_t k = i * in.width; k < (i + 1) * in.width; ++k) {
            require(in.indices[k] < count, "invalid exact stencil node");
            scale.include(in.coefficients[k]);
        }
    }
    return scale;
}

// Weighted group means can have non-dyadic denominators. Keep the least
// common multiple during summation so a repeated group never increases it.
struct Fraction {
    Integer n, d{1};

    void add(const Integer& value, const Integer& divisor) {
        if (value.zero()) return;
        if (BN_cmp(d.get(), divisor.get()) == 0) {
            n += value;
        } else if (divisor.one()) {
            n += value * d;
        } else if (d.one()) {
            n = n * divisor;
            n += value;
            d = Integer(divisor);
        } else {
            // The accumulated denominator may be much larger than the next
            // term. Reduce it modulo that term before taking the GCD.
            Integer remainder, common;
            check(BN_mod(remainder.get(), d.get(), divisor.get(), context()));
            check(BN_gcd(common.get(), remainder.get(), divisor.get(), context()));
            const auto factor = divide(divisor, common);
            n = n * factor;
            n += value * divide(d, common);
            d = d * factor;
        }
    }
};

struct Mean {
    Integer mass, moment;
};

void stencil(const Input& in, Scale scale, const std::vector<Integer>& x,
             std::vector<Fraction>& residual) {
    std::map<int64_t, Mean> means;
    std::vector<Integer> misfit(in.rows);
    for (size_t r = 0; r < in.rows; ++r) {
        if (!in.row_weights[r]) continue;
        // D^2 times the misfit, before projecting out the weighted mean.
        misfit[r] = shift(scale(in.targets[r]), scale.power);
        for (size_t k = r * in.width; k < (r + 1) * in.width; ++k) {
            if (in.coefficients[k]) misfit[r] -= scale(in.coefficients[k]) * x[in.indices[k]];
        }
        if (in.groups[r] >= 0) {
            auto& mean = means[in.groups[r]];
            const auto weight = scale(in.row_weights[r]);
            mean.mass += weight;
            mean.moment += weight * misfit[r];
        }
    }
    const Integer one(1);
    for (size_t r = 0; r < in.rows; ++r) {
        if (!in.row_weights[r]) continue;
        const auto* mean = in.groups[r] >= 0 ? &means.at(in.groups[r]) : nullptr;
        const auto& mass = mean ? mean->mass : one;
        if (mean) misfit[r] = misfit[r] * mass - mean->moment;
        const auto reaction = scale(in.row_weights[r]) * misfit[r];
        for (size_t k = r * in.width; k < (r + 1) * in.width; ++k) {
            const auto i = in.indices[k];
            if (in.coefficients[k] && std::isnan(in.fixed[i]))
                residual[i].add(scale(in.coefficients[k]) * reaction, mass);
        }
    }
}

// Return D^8 times the squared norm. At a fixed node, the saved field uses
// the actual stored value and the reference field uses its declaration.
Fraction squared(const Input& in, Scale scale, bool reference) {
    std::vector<Integer> x;
    x.reserve(in.nodes);
    std::vector<Fraction> residual(in.nodes);
    for (size_t i = 0; i < in.nodes; ++i) {
        const double anchored = std::isnan(in.fixed[i]) ? 0 : in.fixed[i];
        x.push_back(scale(reference ? anchored : in.saved[i]));
    }
    size_t stride = 1;
    for (size_t d = 0; d < 3; ++d) {
        const auto extent = in.shape_zyx[2 - d];
        const auto pitch = scale(in.spacing_xyz[d]);
        for (size_t i = 0; i < in.nodes; ++i) {
            if ((i / stride) % extent == extent - 1) continue;
            const auto j = i + stride;
            auto weight = scale(in.weights[i]);
            weight += scale(in.weights[j]);
            auto target = scale(in.target_xyz[3 * i + d]);
            target += scale(in.target_xyz[3 * j + d]);
            const auto delta = target * pitch - shift(x[j] - x[i], scale.power + 1);
            // Two endpoint averages give 4 D^3. Convert to D^4 for stencils.
            const auto flux = shift(weight * delta, scale.power - 2);
            residual[i].n -= flux;
            residual[j].n += flux;
        }
        stride *= extent;
    }
    stencil(in, scale, x, residual);
    Fraction total;
    for (size_t i = 0; i < in.nodes; ++i) {
        const auto& r = residual[i];
        if (std::isnan(in.fixed[i]) && !r.n.zero()) total.add(r.n * r.n, r.d * r.d);
    }
    return total;
}

// Match the exact oracle's binary rescaling. Round the bounded ratio to
// nearest even *before* sqrt, then restore the exponent. A squared residual
// too large or too small for a double can still have a representable norm.
double root(const Integer& n, const Integer& d, int power) {
    if (n.zero()) return 0;
    const int difference = n.bits() - d.bits();
    const int exponent = difference >= 0 ? difference / 2 : (difference - 1) / 2;
    auto top = shift(n, std::max(-2 * exponent, 0));
    auto bottom = shift(d, std::max(2 * exponent, 0));
    // 1/2 <= top/bottom < 4.
    const int bits = BN_cmp(top.get(), bottom.get()) < 0 ? 53
                     : BN_cmp(top.get(), shift(bottom, 1).get()) < 0 ? 52 : 51;
    Integer quotient, remainder;
    const auto scaled = shift(top, bits);
    check(BN_div(quotient.get(), remainder.get(), scaled.get(), bottom.get(), context()));
    const int side = BN_cmp(shift(remainder, 1).get(), bottom.get());
    if (side > 0 || (side == 0 && BN_is_odd(quotient.get()))) check(BN_add_word(quotient.get(), 1));
    const double ratio = std::ldexp(static_cast<double>(BN_get_word(quotient.get())), -bits);
    return std::ldexp(std::sqrt(ratio), exponent - power);
}

wf_exact_report_v1 verify(const Input& in) {
    const auto scale = validate(in);
    const auto saved = squared(in, scale, false);
    const auto reference = squared(in, scale, true);
    const auto tolerance = scale(in.rtol);
    const bool common = BN_cmp(saved.d.get(), reference.d.get()) == 0;
    const auto left = common ? Integer(saved.n) : saved.n * reference.d;
    const auto right = common ? Integer(reference.n) : reference.n * saved.d;
    const auto threshold = right * (tolerance * tolerance);
    const bool converged = BN_cmp(shift(left, 2 * scale.power).get(), threshold.get()) <= 0;
    return {root(saved.n, saved.d, 4 * scale.power),
            root(reference.n, reference.d, 4 * scale.power),
            right.zero() ? std::numeric_limits<double>::quiet_NaN() : root(left, right, 0),
            converged, right.zero()};
}
}  // namespace

extern "C" int wf_exact_verify_v1(const wf_exact_input_v1* input, wf_exact_report_v1* report,
                                  char error[256]) {
    return wf::detail::abi_call(error, "unknown exact verification failure", [&] {
        require(input && report, "invalid exact verification arguments");
        *report = verify(*input);
    });
}
