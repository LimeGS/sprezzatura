#pragma once

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <memory>
#include <openssl/bn.h>
#include <span>
#include <utility>

namespace wf::flow {
// Every finite binary64 factor is an integer mantissa times 2^(exponent-53), exponent >= -1073.
using Products = std::span<const std::pair<double,double>>;
inline void scaled_sum(BN_CTX* ctx, BIGNUM* sum, Products terms) {
    auto* a=BN_CTX_get(ctx);
    auto* b=BN_CTX_get(ctx);
    auto* product=BN_CTX_get(ctx);
    if (!product) throw std::bad_alloc();
    BN_zero(sum);
    for (auto [x,y]:terms) {
        if (!x || !y) continue;
        int ex,ey;
        const auto mx=static_cast<BN_ULONG>(std::ldexp(std::frexp(std::abs(x),&ex),53));
        const auto my=static_cast<BN_ULONG>(std::ldexp(std::frexp(std::abs(y),&ey),53));
        if (!BN_set_word(a,mx) || !BN_set_word(b,my) || !BN_mul(product,a,b,ctx) ||
            !BN_lshift(product,product,ex+ey+2146)) throw std::bad_alloc();
        BN_set_negative(product,(x<0)!=(y<0));
        if (!BN_add(sum,sum,product)) throw std::bad_alloc();
    }
}

inline BN_CTX* product_context() {
    static_assert(std::numeric_limits<BN_ULONG>::digits>=53);
    thread_local std::unique_ptr<BN_CTX,decltype(&BN_CTX_free)> context(BN_CTX_new(),BN_CTX_free);
    auto* ctx=context.get();
    if (!ctx) throw std::bad_alloc();
    return ctx;
}

inline int exact_product_sum_sign(std::initializer_list<std::pair<double,double>> terms) {
    auto* ctx = product_context();
    BN_CTX_start(ctx);
    std::unique_ptr<BN_CTX,decltype(&BN_CTX_end)> frame(ctx,BN_CTX_end);
    auto* sum = BN_CTX_get(ctx);
    if (!sum) throw std::bad_alloc();
    scaled_sum(ctx,sum,terms);
    return BN_is_zero(sum) ? 0 : BN_is_negative(sum) ? -1 : 1;
}

// Compare |projection| to |axis| * (slope * |distance| + slack) before rounding.
inline double projection_share(Products terms, std::span<const Products> axis,
                               std::span<const Products> distance, double slope, double slack) {
    auto* ctx = product_context();
    BN_CTX_start(ctx);
    std::unique_ptr<BN_CTX,decltype(&BN_CTX_end)> frame(ctx,BN_CTX_end);
    auto* sum = BN_CTX_get(ctx);
    auto* square = BN_CTX_get(ctx);
    auto* numerator = BN_CTX_get(ctx);
    auto* norm = BN_CTX_get(ctx);
    auto* x = BN_CTX_get(ctx);
    auto* y = BN_CTX_get(ctx);
    auto* residual = BN_CTX_get(ctx);
    auto* cross = BN_CTX_get(ctx);
    if (!cross) throw std::bad_alloc();
    scaled_sum(ctx,sum,terms);
    if (BN_is_zero(sum)) return 1;
    if (slope == 0 && slack == 0) return -1;
    const auto squared_norm = [&](BIGNUM* result, std::span<const Products> components) {
        BN_zero(result);
        for (auto component : components) {
            scaled_sum(ctx,sum,component);
            if (!BN_sqr(square,sum,ctx) || !BN_add(result,result,square)) throw std::bad_alloc();
        }
    };
    // scaled_sum multiplies each product sum by S = 2^(2146+106). Align N, X and Y at S^6.
    constexpr int bits = 2146 + 106;
    if (!BN_sqr(numerator,sum,ctx) || !BN_lshift(numerator,numerator,4*bits)) throw std::bad_alloc();
    squared_norm(norm,axis);
    squared_norm(x,distance);
    const std::pair<double,double> factors[]{{slope,slope},{slack,slack}};
    scaled_sum(ctx,sum,Products(factors,1));
    scaled_sum(ctx,y,Products(factors+1,1));
    if (!BN_mul(x,x,sum,ctx) || !BN_mul(x,x,norm,ctx) || !BN_lshift(x,x,bits) ||
        !BN_mul(y,y,norm,ctx) || !BN_lshift(y,y,3*bits) || !BN_add(sum,x,y) ||
        !BN_sub(residual,numerator,sum)) throw std::bad_alloc();

    // B = X + Y + sqrt(4XY). Only a positive residual R = N-X-Y needs squaring.
    const bool positive = !BN_is_negative(residual) && !BN_is_zero(residual);
    if (positive) {
        if (!BN_mul(cross,x,y,ctx) || !BN_lshift(cross,cross,2) || !BN_sqr(square,residual,ctx) ||
            !BN_sub(cross,cross,square)) throw std::bad_alloc();
        if (BN_is_negative(cross)) return -1;
        if (BN_is_zero(cross)) return 0;
    }
    // Convert only after admission. Rationalize both differences to preserve tiny shares.
    const int scale = BN_num_bits(sum);
    const auto scaled = [&](const BIGNUM* value, int exponent) {
        const int shift = std::max(0, BN_num_bits(value) - 53);
        if (!BN_rshift(square,value,shift)) throw std::bad_alloc();
        return std::ldexp(double(BN_get_word(square)), shift - exponent);
    };
    const int ex = BN_num_bits(x);
    const int ey = BN_num_bits(y);
    const int half = (ex + ey) / 2;
    const double radical = 2 * std::sqrt(scaled(x,ex) * scaled(y,2*half-ex));
    const double root = std::ldexp(radical,half-scale);
    const double bound = scaled(sum,scale) + root;
    // For R > 0, divide (4XY - R^2) by sqrt(4XY) + R at the radical's own scale.
    const double margin = positive ? scaled(cross,scale+half) / (radical + scaled(residual,half))
                                   : root + scaled(residual,scale); // BN_get_word returns the magnitude.
    return margin / (bound + std::sqrt(bound * scaled(numerator,scale)));
}
} // namespace wf::flow
