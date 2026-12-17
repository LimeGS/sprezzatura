// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cmath>
#include <cstddef>

namespace f9trace {
inline constexpr std::array<int,5> temperatures_milli{1000,750,500,350,250};

// Apply sigmoid(logit(p)/T) to p = V + H. Preserve V:H conditional odds.
// Form p in the same precision as the saved maps. Evaluate only powers of
// odds <= 1, so an extreme logit cannot overflow. Exact T=1 is a control.
#ifdef __CUDACC__
__host__ __device__
#endif
inline void temper_presence(float& v, float& h, int milli) {
    const double p = v+h;
    if (milli==1000 || p==0) return;
    double q = 1;
    if (p<1) {
        const double ratio = p>.5 ? (1-p)/p : p/(1-p);
        const double odds = std::pow(ratio,1000./milli);
        q = (p>.5 ? 1. : odds)/(1+odds);
    }
    const double scale = q/p;
    v = float(v*scale);
    h = float(h*scale);
}

#ifdef WF_NN_CUDA
void temper_gpu(float* probabilities, std::size_t volume, int milli);
#endif
} // namespace f9trace
