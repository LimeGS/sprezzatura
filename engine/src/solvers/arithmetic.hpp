#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace wf::arithmetic {
static_assert(std::endian::native == std::endian::little, "Sprezzatura requires little-endian byte order");
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8,
              "Sprezzatura requires IEEE-754 64-bit binary64");
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4,
              "Sprezzatura requires IEEE-754 32-bit binary32");

inline void require(bool valid, const char* detail) {
    if (!valid) throw std::invalid_argument(detail);
}

inline double checked(double x) {
    if (!std::isfinite(x)) throw std::overflow_error("nonfinite arithmetic");
    if (std::fpclassify(x) == FP_SUBNORMAL) throw std::underflow_error("subnormal arithmetic");
    return x;
}

// Neumaier summation keeps small row contributions when many stencils share a node.
inline void accumulate(double& sum, double& correction, double value) {
    const double next = checked(sum + value);
    const double remainder = std::abs(sum) >= std::abs(value)
        ? (sum - next) + value : (value - next) + sum;
    correction = checked(correction + checked(remainder));
    sum = next;
}

// A zero rounded flux can look identical to an exactly satisfied equation.
// Reject underflow even when both operands are normal.
inline double multiply(double a, double b) {
    const double result = checked(a * b);
    if (result == 0 && a != 0 && b != 0) throw std::underflow_error("product underflow");
    return result;
}

inline double divide(double a, double b) {
    const double result = checked(a / b);
    if (result == 0 && a != 0) throw std::underflow_error("quotient underflow");
    return result;
}

template<class V> double norm(const V& v) {
    double result = 0;
    for (std::size_t i = 0; i < v.size(); ++i) result = std::hypot(result, v[i]);
    return checked(result);
}

template<class V> double dot(const V& a, const V& b) {
    double result = 0;
    for (std::size_t i = 0; i < a.size(); ++i) result = checked(result + multiply(a[i], b[i]));
    return checked(result);
}
}  // namespace wf::arithmetic
