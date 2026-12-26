#include "surface_solver.hpp"
#include "surface_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define WF_HAVE_X86_SIMD 1
#include <immintrin.h>
#else
#define WF_HAVE_X86_SIMD 0
#endif

namespace wf::flow::detail {

struct FactorWorkspace {
    struct ThreadScratch {
        std::vector<std::uint32_t> row_map;
        std::vector<double> a_pack;
        std::vector<double> b_pack;
        std::vector<double> c_tile;
        std::vector<double> b_re;
        std::vector<double> b_im;
        std::vector<std::uint32_t> dst_rows;
        std::vector<std::uint32_t> tcols;
        // Per-thread triangular solve buffers
        std::vector<double> solve_r0;
        std::vector<double> solve_r1;
        std::vector<std::complex<double>> solve_c;
        std::vector<std::array<double, 2>> solve_b;
        std::vector<double> tail_r0;
        std::vector<double> tail_r1;
        std::vector<std::complex<double>> tail_c;
        std::vector<std::array<double, 2>> tail_b;
    };

    std::size_t n = 0;
    std::size_t max_threads = 1;
    std::unique_ptr<ScopedPool> owned_pool;
    ScopedPool* pool = nullptr;
    std::vector<ThreadScratch> scratch;
    std::vector<std::uint32_t> shared_row_map;
    std::vector<std::uint8_t> in_bucket;
    std::vector<std::uint32_t> tail_ordered;
    std::vector<std::uint32_t> tail_vert_id;
    std::vector<std::uint32_t> tail_verts;
    std::size_t max_m = 0;

    void ensure(const SymbolicCholesky& sym, std::size_t requested_threads,
                ScopedPool* ext_pool = nullptr) {
        const std::size_t num_verts = sym.n;
        const std::size_t num_sup = sym.num_sup;
        const auto& buckets = sym.leaf_buckets;
        const std::size_t nt = ext_pool
            ? std::clamp<std::size_t>(requested_threads, 1, ext_pool->size())
            : std::max<std::size_t>(1, requested_threads);
        if (n != num_verts || max_threads != nt) {
            n = num_verts;
            max_threads = nt;
            scratch.resize(nt);
            for (auto& s : scratch) {
                s.row_map.assign(n, std::numeric_limits<std::uint32_t>::max());
            }
            shared_row_map.assign(n, std::numeric_limits<std::uint32_t>::max());
        }
        if (ext_pool) {
            owned_pool.reset();
            pool = (nt > 1) ? ext_pool : nullptr;
        } else if (nt > 1) {
            if (!owned_pool || owned_pool->size() < nt) {
                owned_pool = std::make_unique<ScopedPool>(nt);
            }
            pool = owned_pool.get();
        } else {
            owned_pool.reset();
            pool = nullptr;
        }
        if (in_bucket.size() != num_sup) {
            in_bucket.assign(num_sup, 0);
        } else {
            std::fill(in_bucket.begin(), in_bucket.end(), 0);
        }
        for (const auto& b : buckets) {
            for (std::uint32_t s = b.begin; s < b.end; ++s) in_bucket[s] = 1;
        }
        tail_ordered.clear();
        tail_verts.clear();
        tail_vert_id.assign(num_verts, std::numeric_limits<std::uint32_t>::max());
        max_m = 0;
        for (std::size_t s = 0; s < num_sup; ++s) {
            max_m = std::max(max_m, sym.row_ptr[s + 1] - sym.row_ptr[s]);
            if (!in_bucket[s]) {
                tail_ordered.push_back(static_cast<std::uint32_t>(s));
                for (std::uint32_t c = sym.sup_start[s]; c < sym.sup_start[s + 1]; ++c) {
                    tail_vert_id[c] = static_cast<std::uint32_t>(tail_verts.size());
                    tail_verts.push_back(c);
                }
            }
        }
    }
};

namespace {

constexpr std::uint32_t kAbsent32 = std::numeric_limits<std::uint32_t>::max();
constexpr std::size_t kAbsentSz = std::numeric_limits<std::size_t>::max();
constexpr std::size_t kMaxSupernodeWidth = 48;
constexpr std::size_t kRelaxSubtreeMax = 6;
constexpr std::size_t kMaxEntryBudget = std::size_t{1} << 27;

bool cpu_has_avx2_fma() noexcept {
#if WF_HAVE_X86_SIMD
    static const bool supported = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return supported;
#else
    return false;
#endif
}

// =============================================================================
// High-throughput BLAS-3 Micro-Kernels (Portable scalar + Runtime AVX2+FMA)
// =============================================================================

// Computes C(M x N) = A(M x K) * B(K x N), all column-major, overwriting C.
void dgemm_nn_scalar(std::size_t M, std::size_t N, std::size_t K,
                     const double* __restrict A, std::size_t ldA,
                     const double* __restrict B, std::size_t ldB,
                     double* __restrict C, std::size_t ldC) noexcept {
    for (std::size_t j = 0; j < N; ++j) {
        double* __restrict cj = C + j * ldC;
        std::memset(cj, 0, M * sizeof(double));
        const double* __restrict bj = B + j * ldB;
        for (std::size_t k = 0; k < K; ++k) {
            const double bkj = bj[k];
            if (bkj == 0.0) continue;
            const double* __restrict ak = A + k * ldA;
            for (std::size_t i = 0; i < M; ++i) {
                cj[i] += ak[i] * bkj;
            }
        }
    }
}

#if WF_HAVE_X86_SIMD
__attribute__((target("avx2,fma")))
void dgemm_nn_avx2(std::size_t M, std::size_t N, std::size_t K,
                   const double* __restrict A, std::size_t ldA,
                   const double* __restrict B, std::size_t ldB,
                   double* __restrict C, std::size_t ldC) noexcept {
    std::size_t j = 0;
    for (; j + 4 <= N; j += 4) {
        const double* __restrict b0p = B + (j + 0) * ldB;
        const double* __restrict b1p = B + (j + 1) * ldB;
        const double* __restrict b2p = B + (j + 2) * ldB;
        const double* __restrict b3p = B + (j + 3) * ldB;
        double* __restrict c0p = C + (j + 0) * ldC;
        double* __restrict c1p = C + (j + 1) * ldC;
        double* __restrict c2p = C + (j + 2) * ldC;
        double* __restrict c3p = C + (j + 3) * ldC;

        std::size_t i = 0;
        for (; i + 8 <= M; i += 8) {
            __m256d c00 = _mm256_setzero_pd(), c10 = _mm256_setzero_pd();
            __m256d c01 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
            __m256d c02 = _mm256_setzero_pd(), c12 = _mm256_setzero_pd();
            __m256d c03 = _mm256_setzero_pd(), c13 = _mm256_setzero_pd();
            const double* __restrict ap = A + i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA) {
                const __m256d a0 = _mm256_loadu_pd(ap);
                const __m256d a1 = _mm256_loadu_pd(ap + 4);
                const __m256d b0 = _mm256_set1_pd(b0p[k]);
                c00 = _mm256_fmadd_pd(a0, b0, c00);
                c10 = _mm256_fmadd_pd(a1, b0, c10);
                const __m256d b1 = _mm256_set1_pd(b1p[k]);
                c01 = _mm256_fmadd_pd(a0, b1, c01);
                c11 = _mm256_fmadd_pd(a1, b1, c11);
                const __m256d b2 = _mm256_set1_pd(b2p[k]);
                c02 = _mm256_fmadd_pd(a0, b2, c02);
                c12 = _mm256_fmadd_pd(a1, b2, c12);
                const __m256d b3 = _mm256_set1_pd(b3p[k]);
                c03 = _mm256_fmadd_pd(a0, b3, c03);
                c13 = _mm256_fmadd_pd(a1, b3, c13);
            }
            _mm256_storeu_pd(c0p + i, c00);
            _mm256_storeu_pd(c0p + i + 4, c10);
            _mm256_storeu_pd(c1p + i, c01);
            _mm256_storeu_pd(c1p + i + 4, c11);
            _mm256_storeu_pd(c2p + i, c02);
            _mm256_storeu_pd(c2p + i + 4, c12);
            _mm256_storeu_pd(c3p + i, c03);
            _mm256_storeu_pd(c3p + i + 4, c13);
        }
        for (; i + 4 <= M; i += 4) {
            __m256d c0 = _mm256_setzero_pd();
            __m256d c1 = _mm256_setzero_pd();
            __m256d c2 = _mm256_setzero_pd();
            __m256d c3 = _mm256_setzero_pd();
            const double* __restrict ap = A + i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA) {
                const __m256d a0 = _mm256_loadu_pd(ap);
                c0 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b0p[k]), c0);
                c1 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b1p[k]), c1);
                c2 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b2p[k]), c2);
                c3 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b3p[k]), c3);
            }
            _mm256_storeu_pd(c0p + i, c0);
            _mm256_storeu_pd(c1p + i, c1);
            _mm256_storeu_pd(c2p + i, c2);
            _mm256_storeu_pd(c3p + i, c3);
        }
        for (; i < M; ++i) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            const double* __restrict ap = A + i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA) {
                const double av = *ap;
                s0 += av * b0p[k];
                s1 += av * b1p[k];
                s2 += av * b2p[k];
                s3 += av * b3p[k];
            }
            c0p[i] = s0;
            c1p[i] = s1;
            c2p[i] = s2;
            c3p[i] = s3;
        }
    }
    for (; j + 2 <= N; j += 2) {
        const double* __restrict b0p = B + (j + 0) * ldB;
        const double* __restrict b1p = B + (j + 1) * ldB;
        double* __restrict c0p = C + (j + 0) * ldC;
        double* __restrict c1p = C + (j + 1) * ldC;
        std::size_t i = 0;
        for (; i + 8 <= M; i += 8) {
            __m256d c00 = _mm256_setzero_pd(), c10 = _mm256_setzero_pd();
            __m256d c01 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
            const double* __restrict ap = A + i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA) {
                const __m256d a0 = _mm256_loadu_pd(ap);
                const __m256d a1 = _mm256_loadu_pd(ap + 4);
                const __m256d b0 = _mm256_set1_pd(b0p[k]);
                c00 = _mm256_fmadd_pd(a0, b0, c00);
                c10 = _mm256_fmadd_pd(a1, b0, c10);
                const __m256d b1 = _mm256_set1_pd(b1p[k]);
                c01 = _mm256_fmadd_pd(a0, b1, c01);
                c11 = _mm256_fmadd_pd(a1, b1, c11);
            }
            _mm256_storeu_pd(c0p + i, c00);
            _mm256_storeu_pd(c0p + i + 4, c10);
            _mm256_storeu_pd(c1p + i, c01);
            _mm256_storeu_pd(c1p + i + 4, c11);
        }
        for (; i + 4 <= M; i += 4) {
            __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
            const double* __restrict ap = A + i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA) {
                const __m256d a0 = _mm256_loadu_pd(ap);
                c0 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b0p[k]), c0);
                c1 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b1p[k]), c1);
            }
            _mm256_storeu_pd(c0p + i, c0);
            _mm256_storeu_pd(c1p + i, c1);
        }
        for (; i < M; ++i) {
            double s0 = 0.0, s1 = 0.0;
            const double* __restrict ap = A + i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA) {
                const double av = *ap;
                s0 += av * b0p[k];
                s1 += av * b1p[k];
            }
            c0p[i] = s0;
            c1p[i] = s1;
        }
    }
    for (; j < N; ++j) {
        const double* __restrict b0p = B + j * ldB;
        double* __restrict c0p = C + j * ldC;
        std::size_t i = 0;
        for (; i + 8 <= M; i += 8) {
            __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
            const double* __restrict ap = A + i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA) {
                const __m256d b0 = _mm256_set1_pd(b0p[k]);
                c0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap), b0, c0);
                c1 = _mm256_fmadd_pd(_mm256_loadu_pd(ap + 4), b0, c1);
            }
            _mm256_storeu_pd(c0p + i, c0);
            _mm256_storeu_pd(c0p + i + 4, c1);
        }
        for (; i + 4 <= M; i += 4) {
            __m256d c0 = _mm256_setzero_pd();
            const double* __restrict ap = A + i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA) {
                c0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap), _mm256_set1_pd(b0p[k]), c0);
            }
            _mm256_storeu_pd(c0p + i, c0);
        }
        for (; i < M; ++i) {
            double s0 = 0.0;
            const double* __restrict ap = A + i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA) s0 += (*ap) * b0p[k];
            c0p[i] = s0;
        }
    }
}
#endif

inline void dgemm_nn(std::size_t M, std::size_t N, std::size_t K,
                     const double* __restrict A, std::size_t ldA,
                     const double* __restrict B, std::size_t ldB,
                     double* __restrict C, std::size_t ldC) noexcept {
#if WF_HAVE_X86_SIMD
    if (cpu_has_avx2_fma()) {
        dgemm_nn_avx2(M, N, K, A, ldA, B, ldB, C, ldC);
        return;
    }
#endif
    dgemm_nn_scalar(M, N, K, A, ldA, B, ldB, C, ldC);
}

// Complex C(M x N) = A(M x K) * B(K x N) where A and C are interleaved [re, im] doubles
// (ldA, ldC in complex elements) and B is split B_re(K x N), B_im(K x N) column-major (ldB = K).
void zgemm_nn_scalar(std::size_t M, std::size_t N, std::size_t K,
                     const double* __restrict A, std::size_t ldA_c,
                     const double* __restrict Bre, const double* __restrict Bim, std::size_t ldB,
                     double* __restrict C, std::size_t ldC_c) noexcept {
    const std::size_t ldA2 = 2 * ldA_c;
    const std::size_t ldC2 = 2 * ldC_c;
    for (std::size_t j = 0; j < N; ++j) {
        double* __restrict cj = C + j * ldC2;
        std::memset(cj, 0, 2 * M * sizeof(double));
        const double* __restrict brj = Bre + j * ldB;
        const double* __restrict bij = Bim + j * ldB;
        for (std::size_t k = 0; k < K; ++k) {
            const double sr = brj[k];
            const double si = bij[k];
            if (sr == 0.0 && si == 0.0) continue;
            const double* __restrict ak = A + k * ldA2;
            for (std::size_t i = 0; i < M; ++i) {
                const double ar = ak[2 * i];
                const double ai = ak[2 * i + 1];
                cj[2 * i] += ar * sr - ai * si;
                cj[2 * i + 1] += ar * si + ai * sr;
            }
        }
    }
}

#if WF_HAVE_X86_SIMD
__attribute__((target("avx2,fma")))
void zgemm_nn_avx2(std::size_t M, std::size_t N, std::size_t K,
                   const double* __restrict A, std::size_t ldA_c,
                   const double* __restrict Bre, const double* __restrict Bim, std::size_t ldB,
                   double* __restrict C, std::size_t ldC_c) noexcept {
    const std::size_t ldA2 = 2 * ldA_c;
    const std::size_t ldC2 = 2 * ldC_c;
    const __m256d sign_alt = _mm256_set_pd(1.0, -1.0, 1.0, -1.0); // lanes [0]=-1, [1]=+1, [2]=-1, [3]=+1

    std::size_t j = 0;
    for (; j + 4 <= N; j += 4) {
        const double* __restrict br0 = Bre + (j + 0) * ldB;
        const double* __restrict bi0 = Bim + (j + 0) * ldB;
        const double* __restrict br1 = Bre + (j + 1) * ldB;
        const double* __restrict bi1 = Bim + (j + 1) * ldB;
        const double* __restrict br2 = Bre + (j + 2) * ldB;
        const double* __restrict bi2 = Bim + (j + 2) * ldB;
        const double* __restrict br3 = Bre + (j + 3) * ldB;
        const double* __restrict bi3 = Bim + (j + 3) * ldB;
        double* __restrict c0p = C + (j + 0) * ldC2;
        double* __restrict c1p = C + (j + 1) * ldC2;
        double* __restrict c2p = C + (j + 2) * ldC2;
        double* __restrict c3p = C + (j + 3) * ldC2;

        std::size_t i = 0;
        for (; i + 4 <= M; i += 4) {
            __m256d c00 = _mm256_setzero_pd(), c10 = _mm256_setzero_pd();
            __m256d c01 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
            __m256d c02 = _mm256_setzero_pd(), c12 = _mm256_setzero_pd();
            __m256d c03 = _mm256_setzero_pd(), c13 = _mm256_setzero_pd();
            const double* __restrict ap = A + 2 * i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA2) {
                const __m256d a0 = _mm256_loadu_pd(ap);
                const __m256d a1 = _mm256_loadu_pd(ap + 4);
                const __m256d a0s = _mm256_mul_pd(_mm256_permute_pd(a0, 0x5), sign_alt);
                const __m256d a1s = _mm256_mul_pd(_mm256_permute_pd(a1, 0x5), sign_alt);

                const __m256d r0 = _mm256_set1_pd(br0[k]);
                const __m256d m0 = _mm256_set1_pd(bi0[k]);
                c00 = _mm256_fmadd_pd(a0, r0, c00);
                c10 = _mm256_fmadd_pd(a1, r0, c10);
                c00 = _mm256_fmadd_pd(a0s, m0, c00);
                c10 = _mm256_fmadd_pd(a1s, m0, c10);

                const __m256d r1 = _mm256_set1_pd(br1[k]);
                const __m256d m1 = _mm256_set1_pd(bi1[k]);
                c01 = _mm256_fmadd_pd(a0, r1, c01);
                c11 = _mm256_fmadd_pd(a1, r1, c11);
                c01 = _mm256_fmadd_pd(a0s, m1, c01);
                c11 = _mm256_fmadd_pd(a1s, m1, c11);

                const __m256d r2 = _mm256_set1_pd(br2[k]);
                const __m256d m2 = _mm256_set1_pd(bi2[k]);
                c02 = _mm256_fmadd_pd(a0, r2, c02);
                c12 = _mm256_fmadd_pd(a1, r2, c12);
                c02 = _mm256_fmadd_pd(a0s, m2, c02);
                c12 = _mm256_fmadd_pd(a1s, m2, c12);

                const __m256d r3 = _mm256_set1_pd(br3[k]);
                const __m256d m3 = _mm256_set1_pd(bi3[k]);
                c03 = _mm256_fmadd_pd(a0, r3, c03);
                c13 = _mm256_fmadd_pd(a1, r3, c13);
                c03 = _mm256_fmadd_pd(a0s, m3, c03);
                c13 = _mm256_fmadd_pd(a1s, m3, c13);
            }
            _mm256_storeu_pd(c0p + 2 * i, c00);
            _mm256_storeu_pd(c0p + 2 * i + 4, c10);
            _mm256_storeu_pd(c1p + 2 * i, c01);
            _mm256_storeu_pd(c1p + 2 * i + 4, c11);
            _mm256_storeu_pd(c2p + 2 * i, c02);
            _mm256_storeu_pd(c2p + 2 * i + 4, c12);
            _mm256_storeu_pd(c3p + 2 * i, c03);
            _mm256_storeu_pd(c3p + 2 * i + 4, c13);
        }
        for (; i < M; ++i) {
            double s0r = 0, s0i = 0, s1r = 0, s1i = 0, s2r = 0, s2i = 0, s3r = 0, s3i = 0;
            const double* __restrict ap = A + 2 * i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA2) {
                const double ar = ap[0], ai = ap[1];
                s0r += ar * br0[k] - ai * bi0[k]; s0i += ar * bi0[k] + ai * br0[k];
                s1r += ar * br1[k] - ai * bi1[k]; s1i += ar * bi1[k] + ai * br1[k];
                s2r += ar * br2[k] - ai * bi2[k]; s2i += ar * bi2[k] + ai * br2[k];
                s3r += ar * br3[k] - ai * bi3[k]; s3i += ar * bi3[k] + ai * br3[k];
            }
            c0p[2 * i] = s0r; c0p[2 * i + 1] = s0i;
            c1p[2 * i] = s1r; c1p[2 * i + 1] = s1i;
            c2p[2 * i] = s2r; c2p[2 * i + 1] = s2i;
            c3p[2 * i] = s3r; c3p[2 * i + 1] = s3i;
        }
    }
    for (; j < N; ++j) {
        const double* __restrict br0 = Bre + j * ldB;
        const double* __restrict bi0 = Bim + j * ldB;
        double* __restrict c0p = C + j * ldC2;
        std::size_t i = 0;
        for (; i + 4 <= M; i += 4) {
            __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
            const double* __restrict ap = A + 2 * i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA2) {
                const __m256d a0 = _mm256_loadu_pd(ap);
                const __m256d a1 = _mm256_loadu_pd(ap + 4);
                const __m256d a0s = _mm256_mul_pd(_mm256_permute_pd(a0, 0x5), sign_alt);
                const __m256d a1s = _mm256_mul_pd(_mm256_permute_pd(a1, 0x5), sign_alt);
                const __m256d r0 = _mm256_set1_pd(br0[k]);
                const __m256d m0 = _mm256_set1_pd(bi0[k]);
                c0 = _mm256_fmadd_pd(a0, r0, c0);
                c1 = _mm256_fmadd_pd(a1, r0, c1);
                c0 = _mm256_fmadd_pd(a0s, m0, c0);
                c1 = _mm256_fmadd_pd(a1s, m0, c1);
            }
            _mm256_storeu_pd(c0p + 2 * i, c0);
            _mm256_storeu_pd(c0p + 2 * i + 4, c1);
        }
        for (; i < M; ++i) {
            double s0r = 0, s0i = 0;
            const double* __restrict ap = A + 2 * i;
            for (std::size_t k = 0; k < K; ++k, ap += ldA2) {
                const double ar = ap[0], ai = ap[1];
                s0r += ar * br0[k] - ai * bi0[k];
                s0i += ar * bi0[k] + ai * br0[k];
            }
            c0p[2 * i] = s0r;
            c0p[2 * i + 1] = s0i;
        }
    }
}
#endif

inline void zgemm_nn(std::size_t M, std::size_t N, std::size_t K,
                     const double* __restrict A, std::size_t ldA_c,
                     const double* __restrict Bre, const double* __restrict Bim, std::size_t ldB,
                     double* __restrict C, std::size_t ldC_c) noexcept {
#if WF_HAVE_X86_SIMD
    if (cpu_has_avx2_fma()) {
        zgemm_nn_avx2(M, N, K, A, ldA_c, Bre, Bim, ldB, C, ldC_c);
        return;
    }
#endif
    zgemm_nn_scalar(M, N, K, A, ldA_c, Bre, Bim, ldB, C, ldC_c);
}

// Fast AVX2+FMA helpers for triangular solves (contiguous off-diagonal panels)
#if WF_HAVE_X86_SIMD
__attribute__((target("avx2,fma")))
void axpy_real_avx2(std::size_t n, double a, const double* __restrict x, double* __restrict y) noexcept {
    const __m256d va = _mm256_set1_pd(a);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(y + i, _mm256_fmadd_pd(_mm256_loadu_pd(x + i), va, _mm256_loadu_pd(y + i)));
        _mm256_storeu_pd(y + i + 4, _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 4), va, _mm256_loadu_pd(y + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(y + i, _mm256_fmadd_pd(_mm256_loadu_pd(x + i), va, _mm256_loadu_pd(y + i)));
    }
    for (; i < n; ++i) y[i] += x[i] * a;
}

__attribute__((target("avx2,fma")))
double dot_real_avx2(std::size_t n, const double* __restrict x, const double* __restrict y) noexcept {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4), s1);
    }
    for (; i + 4 <= n; i += 4) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i), s0);
    }
    s0 = _mm256_add_pd(s0, s1);
    alignas(32) double buf[4];
    _mm256_store_pd(buf, s0);
    double sum = (buf[0] + buf[1]) + (buf[2] + buf[3]);
    for (; i < n; ++i) sum += x[i] * y[i];
    return sum;
}

__attribute__((target("avx2,fma")))
void axpy_cmplx_avx2(std::size_t n, double xr, double xi, const double* __restrict cd, double* __restrict td) noexcept {
    const __m256d vxr = _mm256_set1_pd(xr);
    const __m256d vxi = _mm256_set1_pd(xi);
    const __m256d sign_alt = _mm256_set_pd(1.0, -1.0, 1.0, -1.0);
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d a0 = _mm256_loadu_pd(cd + 2 * i);
        const __m256d a1 = _mm256_loadu_pd(cd + 2 * i + 4);
        const __m256d a0s = _mm256_mul_pd(_mm256_permute_pd(a0, 0x5), sign_alt);
        const __m256d a1s = _mm256_mul_pd(_mm256_permute_pd(a1, 0x5), sign_alt);
        __m256d y0 = _mm256_loadu_pd(td + 2 * i);
        __m256d y1 = _mm256_loadu_pd(td + 2 * i + 4);
        y0 = _mm256_fmadd_pd(a0, vxr, y0);
        y1 = _mm256_fmadd_pd(a1, vxr, y1);
        y0 = _mm256_fmadd_pd(a0s, vxi, y0);
        y1 = _mm256_fmadd_pd(a1s, vxi, y1);
        _mm256_storeu_pd(td + 2 * i, y0);
        _mm256_storeu_pd(td + 2 * i + 4, y1);
    }
    for (; i < n; ++i) {
        const double lr = cd[2 * i], li = cd[2 * i + 1];
        td[2 * i] += lr * xr - li * xi;
        td[2 * i + 1] += lr * xi + li * xr;
    }
}

__attribute__((target("avx2,fma")))
void dot_conj_cmplx_avx2(std::size_t n, const double* __restrict cd, const double* __restrict td,
                         double& out_r, double& out_i) noexcept {
    __m256d acc_r = _mm256_setzero_pd();
    __m256d acc_i = _mm256_setzero_pd();
    const __m256d sign_alt = _mm256_set_pd(-1.0, 1.0, -1.0, 1.0); // [0]=+1, [1]=-1 -> lr*yi - li*yr
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const __m256d l = _mm256_loadu_pd(cd + 2 * i);       // [lr0, li0, lr1, li1]
        const __m256d y = _mm256_loadu_pd(td + 2 * i);       // [yr0, yi0, yr1, yi1]
        const __m256d y_sw = _mm256_permute_pd(y, 0x5);      // [yi0, yr0, yi1, yr1]
        acc_r = _mm256_fmadd_pd(l, y, acc_r);                // [lr0*yr0, li0*yi0, lr1*yr1, li1*yi1]
        acc_i = _mm256_fmadd_pd(l, _mm256_mul_pd(y_sw, sign_alt), acc_i);
    }
    alignas(32) double br[4], bi[4];
    _mm256_store_pd(br, acc_r);
    _mm256_store_pd(bi, acc_i);
    double xr = (br[0] + br[1]) + (br[2] + br[3]);
    double xi = (bi[0] + bi[1]) + (bi[2] + bi[3]);
    for (; i < n; ++i) {
        const double lr = cd[2 * i], li = cd[2 * i + 1];
        const double yr = td[2 * i], yi = td[2 * i + 1];
        xr += lr * yr + li * yi;
        xi += lr * yi - li * yr;
    }
    out_r = xr;
    out_i = xi;
}

__attribute__((target("avx2,fma")))
void axpy_blk2_avx2(std::size_t n, double x0, double x1, const Mat2* __restrict col,
                    std::array<double, 2>* __restrict tmp) noexcept {
    // Mat2 layout: [m00, m01, m10, m11] = 1 __m256d
    // Multiply by [x0, x1, x0, x1] -> [m00*x0, m01*x1, m10*x0, m11*x1], hadd gives [row0, row1]!
    const __m256d vx = _mm256_set_pd(x1, x0, x1, x0);
    const auto* lp = reinterpret_cast<const double*>(col);
    auto* tp = reinterpret_cast<double*>(tmp);
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const __m256d p0 = _mm256_mul_pd(_mm256_loadu_pd(lp + 4 * i), vx);
        const __m256d p1 = _mm256_mul_pd(_mm256_loadu_pd(lp + 4 * i + 4), vx);
        // hadd(p0, p1) = [r0_0, r1_0_hi? No: lane0: (p0[0]+p0[1], p1[0]+p1[1]), lane1: (p0[2]+p0[3], p1[2]+p1[3])]
        const __m256d h = _mm256_hadd_pd(p0, p1); // [i0.r0, i1.r0, i0.r1, i1.r1]
        // Permute to [i0.r0, i0.r1, i1.r0, i1.r1] via unpacklo/hi of 128-bit lanes!
        const __m128d lo = _mm256_castpd256_pd128(h);
        const __m128d hi = _mm256_extractf128_pd(h, 1);
        const __m128d v0 = _mm_unpacklo_pd(lo, hi); // [i0.r0, i0.r1]
        const __m128d v1 = _mm_unpackhi_pd(lo, hi); // [i1.r0, i1.r1]
        const __m256d res = _mm256_insertf128_pd(_mm256_castpd128_pd256(v0), v1, 1);
        _mm256_storeu_pd(tp + 2 * i, _mm256_add_pd(_mm256_loadu_pd(tp + 2 * i), res));
    }
    for (; i < n; ++i) {
        const Mat2& lv = col[i];
        tmp[i][0] += lv.m00 * x0 + lv.m01 * x1;
        tmp[i][1] += lv.m10 * x0 + lv.m11 * x1;
    }
}

__attribute__((target("avx2,fma")))
void dot_blk2_t_avx2(std::size_t n, const Mat2* __restrict col,
                     const std::array<double, 2>* __restrict tmp,
                     double& out0, double& out1) noexcept {
    // x0 += m00*y0 + m10*y1; x1 += m01*y0 + m11*y1
    // Mat2 = [m00, m01, m10, m11]; y_vec = [y0, y0, y1, y1]
    // Mat2 * y_vec = [m00*y0, m01*y0, m10*y1, m11*y1] -> sum low128 + high128 = [x0, x1]!
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    const auto* lp = reinterpret_cast<const double*>(col);
    const auto* tp = reinterpret_cast<const double*>(tmp);
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const __m128d y0 = _mm_loadu_pd(tp + 2 * i);
        const __m128d y1 = _mm_loadu_pd(tp + 2 * i + 2);
        const __m256d yv0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_unpacklo_pd(y0, y0)),
                                                 _mm_unpackhi_pd(y0, y0), 1);
        const __m256d yv1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_unpacklo_pd(y1, y1)),
                                                 _mm_unpackhi_pd(y1, y1), 1);
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(lp + 4 * i), yv0, acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(lp + 4 * i + 4), yv1, acc1);
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    const __m128d sum128 = _mm_add_pd(_mm256_castpd256_pd128(acc0), _mm256_extractf128_pd(acc0, 1));
    alignas(16) double buf[2];
    _mm_store_pd(buf, sum128);
    double x0 = buf[0], x1 = buf[1];
    for (; i < n; ++i) {
        const Mat2& lv = col[i];
        const double y0 = tmp[i][0], y1 = tmp[i][1];
        x0 += lv.m00 * y0 + lv.m10 * y1;
        x1 += lv.m01 * y0 + lv.m11 * y1;
    }
    out0 = x0;
    out1 = x1;
}
#endif

// =============================================================================
// Graph & Nested Dissection Ordering (Minimum-width balanced cuts + 2-sided thinning)
// =============================================================================

struct CsrGraph {
    std::size_t n = 0;
    std::vector<std::uint32_t> ptr;
    std::vector<std::uint32_t> idx;
};

CsrGraph build_undirected_csr(std::size_t n, std::span<const std::array<std::size_t, 2>> edges) {
    CsrGraph g;
    g.n = n;
    g.ptr.assign(n + 1, 0);
    if (n == 0) return g;
    std::uint32_t* ptr = g.ptr.data();
    for (const auto& e : edges) {
        if (e[0] >= n || e[1] >= n || e[0] == e[1]) continue;
        ++ptr[e[0] + 1];
        ++ptr[e[1] + 1];
    }
    for (std::size_t i = 0; i < n; ++i) ptr[i + 1] += ptr[i];
    g.idx.resize(ptr[n]);
    std::vector<std::uint32_t> cur(g.ptr);
    std::uint32_t* curp = cur.data();
    std::uint32_t* idxp = g.idx.data();
    for (const auto& e : edges) {
        if (e[0] >= n || e[1] >= n || e[0] == e[1]) continue;
        const auto u = static_cast<std::uint32_t>(e[0]);
        const auto v = static_cast<std::uint32_t>(e[1]);
        idxp[curp[u]++] = v;
        idxp[curp[v]++] = u;
    }
    std::vector<std::uint32_t> dedup;
    dedup.reserve(g.idx.size());
    std::uint32_t write_pos = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t b = ptr[i];
        const std::uint32_t e = ptr[i + 1];
        if (e - b > 1) std::sort(idxp + b, idxp + e);
        ptr[i] = write_pos;
        std::uint32_t prev = kAbsent32;
        for (std::uint32_t k = b; k < e; ++k) {
            if (idxp[k] != prev) {
                prev = idxp[k];
                dedup.push_back(prev);
                ++write_pos;
            }
        }
    }
    ptr[n] = write_pos;
    g.idx.swap(dedup);
    return g;
}

class NestedDissector {
public:
    explicit NestedDissector(const CsrGraph& graph)
        : g_(graph),
          ptr_(graph.ptr.data()),
          idx_(graph.idx.data()),
          in_sub_(graph.n, 0),
          seen_(graph.n, 0),
          seed_seen_(graph.n, 0),
          dist_(graph.n, 0),
          dist_best_(graph.n, 0),
          side_(graph.n, 0),
          in_sub_ptr_(in_sub_.data()),
          seen_ptr_(seen_.data()),
          seed_seen_ptr_(seed_seen_.data()),
          dist_ptr_(dist_.data()),
          dist_best_ptr_(dist_best_.data()),
          side_ptr_(side_.data()) {
        bfs_order_.reserve(graph.n);
        bfs_best_.reserve(graph.n);
        part_a_.reserve(graph.n);
        part_b_.reserve(graph.n);
        sep_.reserve(graph.n / 4 + 64);
        all_comps_.reserve(graph.n);
        rcm_q_.reserve(256);
        rcm_out_.reserve(256);
    }

    void order(std::span<std::uint32_t> nodes, int par_depth = 0) {
        const std::size_t nn = nodes.size();
        if (nn <= 1) return;
        if (nn <= 48) {
            order_small_rcm(nodes);
            return;
        }

        const std::uint32_t sub_tag = ++sub_mark_;
        std::uint32_t* in_sub = in_sub_ptr_;
        std::uint32_t* seen = seen_ptr_;
        std::uint32_t* dist = dist_ptr_;
        std::uint8_t* side = side_ptr_;
        std::uint32_t* np = nodes.data();

        for (std::size_t i = 0; i < nn; ++i) in_sub[np[i]] = sub_tag;

        // Discover connected components within this subgraph.
        all_comps_.clear();
        std::vector<std::size_t> comp_offsets;
        comp_offsets.push_back(0);
        const std::uint32_t comp_seen = ++bfs_mark_;
        for (std::size_t si = 0; si < nn; ++si) {
            const std::uint32_t start = np[si];
            if (seen[start] == comp_seen) continue;
            const std::size_t begin = all_comps_.size();
            seen[start] = comp_seen;
            all_comps_.push_back(start);
            for (std::size_t q = begin; q < all_comps_.size(); ++q) {
                const std::uint32_t u = all_comps_[q];
                const std::uint32_t pe = ptr_[u + 1];
                for (std::uint32_t p = ptr_[u]; p < pe; ++p) {
                    const std::uint32_t v = idx_[p];
                    if (in_sub[v] == sub_tag && seen[v] != comp_seen) {
                        seen[v] = comp_seen;
                        all_comps_.push_back(v);
                    }
                }
            }
            comp_offsets.push_back(all_comps_.size());
        }

        if (comp_offsets.size() > 2) {
            std::memcpy(np, all_comps_.data(), nn * sizeof(std::uint32_t));
            for (std::size_t c = 0; c + 1 < comp_offsets.size(); ++c) {
                const std::size_t off = comp_offsets[c];
                const std::size_t len = comp_offsets[c + 1] - off;
                order(nodes.subspan(off, len));
            }
            return;
        }

        // Single connected component: 3-sweep pseudo-peripheral BFS keeping best distance map.
        std::uint32_t seed = np[0];
        std::uint32_t best_deg = ptr_[seed + 1] - ptr_[seed];
        for (std::size_t i = 1; i < nn; ++i) {
            const std::uint32_t u = np[i];
            const std::uint32_t d = ptr_[u + 1] - ptr_[u];
            if (d < best_deg) {
                best_deg = d;
                seed = u;
            }
        }

        std::uint32_t best_depth = 0;
        std::uint32_t* cur_dist = dist;
        std::uint32_t* best_dist = dist_best_ptr_;
        bool best_in_cur = true;
        for (int sweep = 0; sweep < 3; ++sweep) {
            const std::uint32_t tag = ++bfs_mark_;
            bfs_order_.clear();
            bfs_order_.push_back(seed);
            seen[seed] = tag;
            cur_dist[seed] = 0;
            for (std::size_t q = 0; q < bfs_order_.size(); ++q) {
                const std::uint32_t u = bfs_order_[q];
                const std::uint32_t next_d = cur_dist[u] + 1;
                const std::uint32_t pe = ptr_[u + 1];
                for (std::uint32_t p = ptr_[u]; p < pe; ++p) {
                    const std::uint32_t v = idx_[p];
                    if (in_sub[v] == sub_tag && seen[v] != tag) {
                        seen[v] = tag;
                        cur_dist[v] = next_d;
                        bfs_order_.push_back(v);
                    }
                }
            }
            const std::uint32_t depth = cur_dist[bfs_order_.back()];
            if (sweep == 0 || depth > best_depth) {
                best_depth = depth;
                best_in_cur = true;
                // Pick minimum-degree vertex in the deepest level for better diameter.
                std::uint32_t next_seed = bfs_order_.back();
                std::uint32_t min_d = ptr_[next_seed + 1] - ptr_[next_seed];
                for (std::size_t i = bfs_order_.size(); i-- > 0;) {
                    const std::uint32_t u = bfs_order_[i];
                    if (cur_dist[u] != depth) break;
                    const std::uint32_t ud = ptr_[u + 1] - ptr_[u];
                    if (ud < min_d) {
                        min_d = ud;
                        next_seed = u;
                    }
                }
                if (sweep < 2) {
                    bfs_best_.swap(bfs_order_);
                    std::swap(cur_dist, best_dist);
                    best_in_cur = false;
                }
                seed = next_seed;
            } else {
                best_in_cur = false;
                break;
            }
        }

        const std::vector<std::uint32_t>& use_order = best_in_cur ? bfs_order_ : bfs_best_;
        const std::uint32_t* use_dist = best_in_cur ? cur_dist : best_dist;
        if (best_depth <= 1) {
            order_small_rcm(nodes);
            return;
        }

        // Minimum-width level cut within balanced window [0.35*N, 0.65*N].
        lvl_count_.assign(best_depth + 1, 0);
        for (std::uint32_t u : use_order) ++lvl_count_[use_dist[u]];

        const std::size_t lo_a = (nn * 35) / 100;
        const std::size_t hi_a = (nn * 65) / 100;
        std::uint32_t cut_lvl = use_dist[use_order[nn / 2]];
        if (cut_lvl == 0) cut_lvl = 1;
        if (cut_lvl == best_depth && best_depth >= 2) cut_lvl = best_depth - 1;

        double best_score = std::numeric_limits<double>::infinity();
        std::size_t prefix = lvl_count_[0];
        for (std::uint32_t l = 1; l < best_depth; ++l) {
            const std::size_t rem_b = nn - prefix - lvl_count_[l];
            if (prefix >= lo_a && prefix <= hi_a && rem_b > 0 && prefix > 0) {
                const double imb = std::abs(static_cast<double>(prefix) / static_cast<double>(nn) - 0.5);
                const double score = static_cast<double>(lvl_count_[l]) * (1.0 + 0.25 * imb);
                if (score < best_score) {
                    best_score = score;
                    cut_lvl = l;
                }
            }
            prefix += lvl_count_[l];
        }

        part_a_.clear();
        part_b_.clear();
        sep_.clear();
        for (std::uint32_t u : use_order) {
            const std::uint32_t du = use_dist[u];
            if (du < cut_lvl) {
                side[u] = 1;
                part_a_.push_back(u);
            } else if (du > cut_lvl) {
                side[u] = 2;
                part_b_.push_back(u);
            } else {
                side[u] = 3;
                sep_.push_back(u);
            }
        }
        if (part_a_.empty() || part_b_.empty()) {
            order_small_rcm(nodes);
            return;
        }

        // Exact 2-sided separator thinning:
        // Pass 1: any u in S with NO neighbor in B (side==2) moves safely into A (preserves E(A,B)=empty).
        // Pass 2: any remaining u in S with NO neighbor in A (side==1) moves safely into B (preserves E(A,B)=empty).
        std::size_t write_s = 0;
        for (std::size_t si = 0; si < sep_.size(); ++si) {
            const std::uint32_t u = sep_[si];
            bool touches_b = false;
            const std::uint32_t pe = ptr_[u + 1];
            for (std::uint32_t p = ptr_[u]; p < pe; ++p) {
                const std::uint32_t v = idx_[p];
                if (in_sub[v] == sub_tag && side[v] == 2) {
                    touches_b = true;
                    break;
                }
            }
            if (!touches_b) {
                side[u] = 1;
                part_a_.push_back(u);
            } else {
                sep_[write_s++] = u;
            }
        }
        sep_.resize(write_s);

        write_s = 0;
        for (std::size_t si = 0; si < sep_.size(); ++si) {
            const std::uint32_t u = sep_[si];
            bool touches_a = false;
            const std::uint32_t pe = ptr_[u + 1];
            for (std::uint32_t p = ptr_[u]; p < pe; ++p) {
                const std::uint32_t v = idx_[p];
                if (in_sub[v] == sub_tag && side[v] == 1) {
                    touches_a = true;
                    break;
                }
            }
            if (!touches_a) {
                side[u] = 2;
                part_b_.push_back(u);
            } else {
                sep_[write_s++] = u;
            }
        }
        sep_.resize(write_s);

        if (part_a_.empty() || part_b_.empty()) {
            order_small_rcm(nodes);
            return;
        }

        const std::size_t na = part_a_.size();
        const std::size_t nb = part_b_.size();
        const std::size_t ns = sep_.size();
        std::memcpy(np, part_a_.data(), na * sizeof(std::uint32_t));
        std::memcpy(np + na, part_b_.data(), nb * sizeof(std::uint32_t));
        std::memcpy(np + na + nb, sep_.data(), ns * sizeof(std::uint32_t));

        // Disjoint subgraphs A and B have E(A, B) = empty: recurse in parallel on top 3 levels!
        if (par_depth < 3 && na >= 1024 && nb >= 1024 && surface_max_threads(8) >= 2) {
            const std::uint32_t stride = 0x08000000u * static_cast<std::uint32_t>(par_depth + 1);
            NestedDissector sub_b(g_, in_sub_ptr_, seen_ptr_, seed_seen_ptr_,
                                  dist_ptr_, dist_best_ptr_, side_ptr_,
                                  sub_mark_ + stride,
                                  bfs_mark_ + stride,
                                  seed_mark_ + stride);
            std::thread tb([&]() { sub_b.order(nodes.subspan(na, nb), par_depth + 1); });
            order(nodes.subspan(0, na), par_depth + 1);
            tb.join();
        } else {
            order(nodes.subspan(0, na), par_depth + 1);
            order(nodes.subspan(na, nb), par_depth + 1);
        }
        order_small_rcm(nodes.subspan(na + nb, ns));
    }

private:
    NestedDissector(const CsrGraph& graph,
                    std::uint32_t* in_sub_p, std::uint32_t* seen_p, std::uint32_t* seed_seen_p,
                    std::uint32_t* dist_p, std::uint32_t* dist_best_p, std::uint8_t* side_p,
                    std::uint32_t sm, std::uint32_t bm, std::uint32_t sdm)
        : g_(graph),
          ptr_(graph.ptr.data()),
          idx_(graph.idx.data()),
          in_sub_ptr_(in_sub_p),
          seen_ptr_(seen_p),
          seed_seen_ptr_(seed_seen_p),
          dist_ptr_(dist_p),
          dist_best_ptr_(dist_best_p),
          side_ptr_(side_p),
          sub_mark_(sm),
          bfs_mark_(bm),
          seed_mark_(sdm) {}
    void order_small_rcm(std::span<std::uint32_t> nodes) {
        const std::size_t nn = nodes.size();
        if (nn <= 2) return;
        const std::uint32_t sub_tag = ++sub_mark_;
        std::uint32_t* in_sub = in_sub_ptr_;
        std::uint32_t* seen = seen_ptr_;
        std::uint32_t* seed_seen = seed_seen_ptr_;
        std::uint32_t* np = nodes.data();
        for (std::size_t i = 0; i < nn; ++i) in_sub[np[i]] = sub_tag;

        rcm_out_.clear();
        const std::uint32_t bfs_tag = ++bfs_mark_;
        for (std::size_t si = 0; si < nn; ++si) {
            const std::uint32_t start = np[si];
            if (seen[start] == bfs_tag) continue;
            std::uint32_t seed = start;
            std::uint32_t best_deg = ptr_[seed + 1] - ptr_[seed];
            const std::uint32_t pre_tag = ++seed_mark_;
            rcm_q_.clear();
            rcm_q_.push_back(start);
            seed_seen[start] = pre_tag;
            for (std::size_t h = 0; h < rcm_q_.size(); ++h) {
                const std::uint32_t u = rcm_q_[h];
                const std::uint32_t d = ptr_[u + 1] - ptr_[u];
                if (d < best_deg) {
                    best_deg = d;
                    seed = u;
                }
                const std::uint32_t pe = ptr_[u + 1];
                for (std::uint32_t p = ptr_[u]; p < pe; ++p) {
                    const std::uint32_t v = idx_[p];
                    if (in_sub[v] == sub_tag && seen[v] != bfs_tag && seed_seen[v] != pre_tag) {
                        seed_seen[v] = pre_tag;
                        rcm_q_.push_back(v);
                    }
                }
            }
            const std::size_t comp_begin = rcm_out_.size();
            seen[seed] = bfs_tag;
            rcm_out_.push_back(seed);
            for (std::size_t h = comp_begin; h < rcm_out_.size(); ++h) {
                const std::uint32_t u = rcm_out_[h];
                const std::size_t nbr_begin = rcm_out_.size();
                const std::uint32_t pe = ptr_[u + 1];
                for (std::uint32_t p = ptr_[u]; p < pe; ++p) {
                    const std::uint32_t v = idx_[p];
                    if (in_sub[v] == sub_tag && seen[v] != bfs_tag) {
                        seen[v] = bfs_tag;
                        rcm_out_.push_back(v);
                    }
                }
                if (rcm_out_.size() - nbr_begin > 1) {
                    std::sort(rcm_out_.begin() + static_cast<std::ptrdiff_t>(nbr_begin), rcm_out_.end(),
                              [this](std::uint32_t a, std::uint32_t b) {
                                  return (ptr_[a + 1] - ptr_[a]) < (ptr_[b + 1] - ptr_[b]);
                              });
                }
            }
            std::reverse(rcm_out_.begin() + static_cast<std::ptrdiff_t>(comp_begin), rcm_out_.end());
        }
        std::memcpy(np, rcm_out_.data(), nn * sizeof(std::uint32_t));
    }

    const CsrGraph& g_;
    const std::uint32_t* ptr_;
    const std::uint32_t* idx_;
    std::vector<std::uint32_t> in_sub_;
    std::vector<std::uint32_t> seen_;
    std::vector<std::uint32_t> seed_seen_;
    std::vector<std::uint32_t> dist_;
    std::vector<std::uint32_t> dist_best_;
    std::vector<std::uint8_t> side_;
    std::uint32_t* in_sub_ptr_ = nullptr;
    std::uint32_t* seen_ptr_ = nullptr;
    std::uint32_t* seed_seen_ptr_ = nullptr;
    std::uint32_t* dist_ptr_ = nullptr;
    std::uint32_t* dist_best_ptr_ = nullptr;
    std::uint8_t* side_ptr_ = nullptr;
    std::vector<std::uint32_t> bfs_order_;
    std::vector<std::uint32_t> bfs_best_;
    std::vector<std::uint32_t> lvl_count_;
    std::vector<std::uint32_t> part_a_;
    std::vector<std::uint32_t> part_b_;
    std::vector<std::uint32_t> sep_;
    std::vector<std::uint32_t> all_comps_;
    std::vector<std::uint32_t> rcm_q_;
    std::vector<std::uint32_t> rcm_out_;
    std::uint32_t sub_mark_ = 0;
    std::uint32_t bfs_mark_ = 0;
    std::uint32_t seed_mark_ = 0;
};

std::vector<std::uint32_t> compute_etree(std::size_t n,
                                         std::span<const std::uint32_t> upper_ptr,
                                         std::span<const std::uint32_t> upper_idx) {
    std::vector<std::uint32_t> parent(n, kAbsent32);
    std::vector<std::uint32_t> ancestor(n, kAbsent32);
    const std::uint32_t* up = upper_ptr.data();
    const std::uint32_t* ui = upper_idx.data();
    std::uint32_t* pp = parent.data();
    std::uint32_t* ap = ancestor.data();
    for (std::size_t k = 0; k < n; ++k) {
        const auto ku = static_cast<std::uint32_t>(k);
        const std::uint32_t pe = up[k + 1];
        for (std::uint32_t p = up[k]; p < pe; ++p) {
            std::uint32_t i = ui[p];
            while (i != kAbsent32 && i != ku) {
                const std::uint32_t next = ap[i];
                ap[i] = ku;
                if (next == kAbsent32) pp[i] = ku;
                i = next;
            }
        }
    }
    return parent;
}

std::vector<std::uint32_t> postorder_etree(std::size_t n, std::span<const std::uint32_t> parent) {
    std::vector<std::uint32_t> head(n, kAbsent32);
    std::vector<std::uint32_t> next(n, kAbsent32);
    for (std::size_t j = n; j-- > 0;) {
        const std::uint32_t p = parent[j];
        if (p == kAbsent32) continue;
        next[j] = head[p];
        head[p] = static_cast<std::uint32_t>(j);
    }
    std::vector<std::uint32_t> post;
    post.reserve(n);
    std::vector<std::uint32_t> stack;
    stack.reserve(256);
    for (std::size_t j = 0; j < n; ++j) {
        if (parent[j] != kAbsent32) continue;
        stack.push_back(static_cast<std::uint32_t>(j));
        while (!stack.empty()) {
            const std::uint32_t u = stack.back();
            if (head[u] == kAbsent32) {
                stack.pop_back();
                post.push_back(u);
            } else {
                const std::uint32_t c = head[u];
                head[u] = next[c];
                stack.push_back(c);
            }
        }
    }
    return post;
}

void build_permuted_upper(std::size_t n, const CsrGraph& g,
                          std::span<const std::uint32_t> inv_perm,
                          std::vector<std::uint32_t>& upper_ptr,
                          std::vector<std::uint32_t>& upper_idx) {
    upper_ptr.assign(n + 1, 0);
    const std::uint32_t* ip = inv_perm.data();
    const std::uint32_t* gp = g.ptr.data();
    const std::uint32_t* gi = g.idx.data();
    std::uint32_t* up = upper_ptr.data();
    for (std::size_t old_u = 0; old_u < n; ++old_u) {
        const std::uint32_t u = ip[old_u];
        const std::uint32_t pe = gp[old_u + 1];
        for (std::uint32_t p = gp[old_u]; p < pe; ++p) {
            const std::uint32_t v = ip[gi[p]];
            if (v < u) ++up[u + 1];
        }
    }
    for (std::size_t i = 0; i < n; ++i) up[i + 1] += up[i];
    upper_idx.resize(up[n]);
    std::vector<std::uint32_t> ucur(upper_ptr);
    std::uint32_t* ucp = ucur.data();
    std::uint32_t* ui = upper_idx.data();
    for (std::size_t old_u = 0; old_u < n; ++old_u) {
        const std::uint32_t u = ip[old_u];
        const std::uint32_t pe = gp[old_u + 1];
        for (std::uint32_t p = gp[old_u]; p < pe; ++p) {
            const std::uint32_t v = ip[gi[p]];
            if (v < u) ui[ucp[u]++] = v;
        }
    }
}

void build_permuted_lower(std::size_t n, const CsrGraph& g,
                          std::span<const std::uint32_t> inv_perm,
                          std::vector<std::uint32_t>& lower_ptr,
                          std::vector<std::uint32_t>& lower_idx) {
    lower_ptr.assign(n + 1, 0);
    const std::uint32_t* ip = inv_perm.data();
    const std::uint32_t* gp = g.ptr.data();
    const std::uint32_t* gi = g.idx.data();
    std::uint32_t* lp = lower_ptr.data();
    for (std::size_t old_u = 0; old_u < n; ++old_u) {
        const std::uint32_t u = ip[old_u];
        const std::uint32_t pe = gp[old_u + 1];
        for (std::uint32_t p = gp[old_u]; p < pe; ++p) {
            const std::uint32_t v = ip[gi[p]];
            if (v > u) ++lp[u + 1];
        }
    }
    for (std::size_t i = 0; i < n; ++i) lp[i + 1] += lp[i];
    lower_idx.resize(lp[n]);
    std::vector<std::uint32_t> lcur(lower_ptr);
    std::uint32_t* lcp = lcur.data();
    std::uint32_t* li = lower_idx.data();
    for (std::size_t old_u = 0; old_u < n; ++old_u) {
        const std::uint32_t u = ip[old_u];
        const std::uint32_t pe = gp[old_u + 1];
        for (std::uint32_t p = gp[old_u]; p < pe; ++p) {
            const std::uint32_t v = ip[gi[p]];
            if (v > u) li[lcp[u]++] = v;
        }
    }
}

// Linear-time Gilbert-Ng-Peyton (1994) exact column counts in O(|A| alpha(n)).
std::vector<std::uint32_t> compute_col_counts(std::size_t n,
                                              std::span<const std::uint32_t> parent,
                                              std::span<const std::uint32_t> n_children,
                                              std::span<const std::uint32_t> first,
                                              std::span<const std::uint32_t> lo_ptr,
                                              std::span<const std::uint32_t> lo_idx,
                                              std::size_t& out_total_nnz) {
    std::vector<std::int64_t> delta(n, 0);
    for (std::size_t j = 0; j < n; ++j) {
        delta[j] = (n_children[j] == 0) ? 1 : 0;
    }
    std::vector<std::uint32_t> prev_leaf(n, kAbsent32);
    std::vector<std::uint32_t> max_first(n, kAbsent32);
    std::vector<std::uint32_t> ancestor(n);
    std::iota(ancestor.begin(), ancestor.end(), std::uint32_t{0});

    auto find_root = [&](std::uint32_t u) noexcept -> std::uint32_t {
        std::uint32_t r = u;
        while (ancestor[r] != r) r = ancestor[r];
        while (ancestor[u] != r) {
            const std::uint32_t nxt = ancestor[u];
            ancestor[u] = r;
            u = nxt;
        }
        return r;
    };

    const std::uint32_t* lp = lo_ptr.data();
    const std::uint32_t* li = lo_idx.data();
    const std::uint32_t* pp = parent.data();
    const std::uint32_t* fp = first.data();
    std::int64_t* dp = delta.data();

    for (std::size_t j = 0; j < n; ++j) {
        const auto ju = static_cast<std::uint32_t>(j);
        const std::uint32_t fj = fp[j];
        const std::uint32_t pe = lp[j + 1];
        for (std::uint32_t p = lp[j]; p < pe; ++p) {
            const std::uint32_t i = li[p];
            const std::uint32_t pl = prev_leaf[i];
            if (pl == kAbsent32 || fj > max_first[i]) {
                ++dp[j];
                if (pl != kAbsent32) {
                    const std::uint32_t q = find_root(pl);
                    --dp[q];
                }
                prev_leaf[i] = ju;
                max_first[i] = fj;
            }
        }
        if (pp[j] != kAbsent32) ancestor[j] = pp[j];
    }

    std::vector<std::uint32_t> col_count(n, 0);
    out_total_nnz = 0;
    for (std::size_t j = 0; j < n; ++j) {
        const std::int64_t cj = dp[j];
        if (pp[j] != kAbsent32) dp[pp[j]] += cj - 1;
        const std::uint32_t strictly_below = (cj > 1) ? static_cast<std::uint32_t>(cj - 1) : 0u;
        col_count[j] = strictly_below;
        out_total_nnz += strictly_below;
    }
    return col_count;
}

void build_parallel_buckets(SymbolicCholesky& sym) {
    sym.leaf_buckets.clear();
    sym.tail_level_ptr.clear();
    sym.tail_sups.clear();
    sym.tail_begin = static_cast<std::uint32_t>(sym.num_sup);
    if (sym.num_sup == 0) return;

    const std::size_t hw = surface_max_threads(16);
    if (hw <= 1 || sym.n < 1024 || sym.num_sup < 16) {
        sym.tail_begin = 0;
        return;
    }

    std::vector<std::uint32_t> sup_parent(sym.num_sup, kAbsent32);
    for (std::size_t d = 0; d < sym.num_sup; ++d) {
        const std::uint32_t w = sym.sup_start[d + 1] - sym.sup_start[d];
        const std::size_t rb = sym.row_ptr[d] + w;
        const std::size_t re = sym.row_ptr[d + 1];
        if (rb < re) sup_parent[d] = sym.sup_of[sym.row_idx[rb]];
    }

    std::vector<std::uint32_t> first_desc(sym.num_sup);
    std::vector<std::uint64_t> sub_cost(sym.num_sup, 0);
    std::vector<std::vector<std::uint32_t>> children(sym.num_sup);
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        first_desc[s] = static_cast<std::uint32_t>(s);
        const std::uint64_t w = sym.sup_start[s + 1] - sym.sup_start[s];
        const std::uint64_t m = sym.row_ptr[s + 1] - sym.row_ptr[s];
        sub_cost[s] = m * w * w + w;
        const std::uint32_t p = sup_parent[s];
        if (p != kAbsent32) children[p].push_back(static_cast<std::uint32_t>(s));
    }
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        const std::uint32_t p = sup_parent[s];
        if (p != kAbsent32) {
            first_desc[p] = std::min(first_desc[p], first_desc[s]);
            sub_cost[p] += sub_cost[s];
        }
    }

    std::uint64_t total_cost = 0;
    std::vector<std::uint32_t> frontier;
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        if (sup_parent[s] == kAbsent32) {
            frontier.push_back(static_cast<std::uint32_t>(s));
            total_cost += sub_cost[s];
        }
    }
    const std::size_t target_buckets = hw * 2;
    while (frontier.size() < target_buckets) {
        auto best_it = frontier.end();
        std::uint64_t best_c = 0;
        for (auto it = frontier.begin(); it != frontier.end(); ++it) {
            if (!children[*it].empty() && sub_cost[*it] > best_c) {
                best_c = sub_cost[*it];
                best_it = it;
            }
        }
        if (best_it == frontier.end() || best_c * target_buckets < total_cost / 4) break;
        const std::uint32_t root = *best_it;
        frontier.erase(best_it);
        for (std::uint32_t c : children[root]) frontier.push_back(c);
    }

    if (frontier.size() < 2) {
        sym.tail_begin = 0;
        return;
    }
    std::vector<SymbolicCholesky::BucketRange> candidates;
    candidates.reserve(frontier.size());
    for (std::uint32_t r : frontier) candidates.push_back({first_desc[r], r + 1});
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) { return a.begin < b.begin; });

    bool disjoint = true;
    for (std::size_t i = 0; i + 1 < candidates.size(); ++i) {
        if (candidates[i].end > candidates[i + 1].begin) {
            disjoint = false;
            break;
        }
    }
    bool valid = disjoint;
    if (valid) {
        for (const auto& b : candidates) {
            for (std::uint32_t s = b.begin; s < b.end; ++s) {
                for (std::size_t u = sym.upd_ptr[s]; u < sym.upd_ptr[s + 1]; ++u) {
                    const std::uint32_t src = sym.updates[u].src_sup;
                    if (src < b.begin || src >= b.end) {
                        valid = false;
                        break;
                    }
                }
                if (!valid) break;
            }
            if (!valid) break;
        }
    }

    if (!valid || candidates.size() < 2) {
        sym.leaf_buckets.clear();
        sym.tail_begin = 0;
        return;
    }

    sym.leaf_buckets = std::move(candidates);
    sym.tail_begin = 0;

    // Build exact DAG level schedule for all remaining ancestor/separator supernodes!
    std::vector<std::uint8_t> in_b(sym.num_sup, 0);
    for (const auto& b : sym.leaf_buckets) {
        for (std::uint32_t s = b.begin; s < b.end; ++s) in_b[s] = 1;
    }
    std::vector<std::uint32_t> lvl(sym.num_sup, 0);
    std::uint32_t max_lvl = 0;
    std::size_t n_tail = 0;
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        if (in_b[s]) continue;
        ++n_tail;
        std::uint32_t l = 0;
        for (std::size_t u = sym.upd_ptr[s]; u < sym.upd_ptr[s + 1]; ++u) {
            const std::uint32_t src = sym.updates[u].src_sup;
            if (!in_b[src]) {
                l = std::max(l, lvl[src] + 1);
            }
        }
        lvl[s] = l;
        max_lvl = std::max(max_lvl, l);
    }
    if (n_tail > 0) {
        sym.tail_level_ptr.assign(static_cast<std::size_t>(max_lvl) + 2, 0);
        for (std::size_t s = 0; s < sym.num_sup; ++s) {
            if (!in_b[s]) ++sym.tail_level_ptr[static_cast<std::size_t>(lvl[s]) + 1];
        }
        for (std::size_t l = 0; l <= max_lvl; ++l) {
            sym.tail_level_ptr[l + 1] += sym.tail_level_ptr[l];
        }
        sym.tail_sups.resize(n_tail);
        std::vector<std::size_t> cur = sym.tail_level_ptr;
        for (std::size_t s = 0; s < sym.num_sup; ++s) {
            if (!in_b[s]) sym.tail_sups[cur[lvl[s]]++] = static_cast<std::uint32_t>(s);
        }
    }
}

} // namespace

void SymbolicCholesky::analyze(std::size_t num_vertices,
                               std::span<const std::array<std::size_t, 2>> edges) {
    *this = SymbolicCholesky{};
    n = num_vertices;
    if (n == 0) return;

    const CsrGraph g = build_undirected_csr(n, edges);
    std::vector<std::uint32_t> nd_perm(n);
    std::iota(nd_perm.begin(), nd_perm.end(), std::uint32_t{0});
    NestedDissector dissector(g);
    dissector.order(nd_perm);

    std::vector<std::uint32_t> nd_inv(n);
    for (std::size_t i = 0; i < n; ++i) nd_inv[nd_perm[i]] = static_cast<std::uint32_t>(i);

    std::vector<std::uint32_t> up_ptr;
    std::vector<std::uint32_t> up_idx;
    build_permuted_upper(n, g, nd_inv, up_ptr, up_idx);

    const std::vector<std::uint32_t> etree_pre = compute_etree(n, up_ptr, up_idx);
    const std::vector<std::uint32_t> post = postorder_etree(n, etree_pre);

    std::vector<std::uint32_t> inv_post(n);
    perm.resize(n);
    inv_perm.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        inv_post[post[i]] = static_cast<std::uint32_t>(i);
        perm[i] = nd_perm[post[i]];
        inv_perm[perm[i]] = static_cast<std::uint32_t>(i);
    }

    // Postordering preserves the exact elimination tree topology: O(n) direct remap!
    std::vector<std::uint32_t> parent(n, kAbsent32);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t ep = etree_pre[post[i]];
        if (ep != kAbsent32) parent[i] = inv_post[ep];
    }

    std::vector<std::uint32_t> lo_ptr;
    std::vector<std::uint32_t> lo_idx;
    build_permuted_lower(n, g, inv_perm, lo_ptr, lo_idx);

    // Compute child counts and postorder subtree first-descendant indices.
    std::vector<std::uint32_t> n_children(n, 0);
    std::vector<std::uint32_t> first(n);
    for (std::size_t j = 0; j < n; ++j) first[j] = static_cast<std::uint32_t>(j);
    for (std::size_t j = 0; j < n; ++j) {
        const std::uint32_t p = parent[j];
        if (p != kAbsent32) {
            ++n_children[p];
            first[p] = std::min(first[p], first[j]);
        }
    }

    // Exact linear-time Gilbert-Ng-Peyton column counts!
    std::size_t total_nnz = 0;
    const std::vector<std::uint32_t> col_count =
        compute_col_counts(n, parent, n_children, first, lo_ptr, lo_idx, total_nnz);
    if (total_nnz > kMaxEntryBudget) {
        throw std::invalid_argument("sparse factor fill limit exceeded");
    }

    // Identify maximal small leaf subtrees (size <= kRelaxSubtreeMax) to collapse into dense leaf supernodes.
    // Preserves 100% subtree isolation while eliminating tiny w=1..4 leaf supernodes!
    std::vector<std::uint32_t> leaf_group(n, kAbsent32);
    for (std::size_t r = n; r-- > 0;) {
        if (leaf_group[r] != kAbsent32) continue;
        const std::uint32_t f = first[r];
        const std::size_t sz = r - static_cast<std::size_t>(f) + 1;
        if (sz >= 2 && sz <= kRelaxSubtreeMax) {
            const auto ru = static_cast<std::uint32_t>(r);
            for (std::uint32_t k = f; k <= ru; ++k) leaf_group[k] = ru;
        }
    }

    // Form supernodes along collapsed leaf subtrees and unary postorder chains.
    sup_start.push_back(0);
    sup_of.resize(n);
    for (std::size_t j = 1; j < n; ++j) {
        const std::size_t cur_s = sup_start.back();
        bool merge = false;
        if (leaf_group[j] != kAbsent32 && leaf_group[j] == leaf_group[j - 1]) {
            merge = true;
        } else if (leaf_group[j] == kAbsent32 && leaf_group[j - 1] == kAbsent32) {
            merge = (parent[j - 1] == j) && (n_children[j] == 1) &&
                    ((j - cur_s) < kMaxSupernodeWidth) &&
                    (col_count[j - 1] <= col_count[j] + 8);
        } else if (leaf_group[j] == kAbsent32 && leaf_group[j - 1] != kAbsent32) {
            // Merge unary parent right above a small collapsed leaf subtree if width stays within budget.
            merge = (parent[j - 1] == j) && (n_children[j] == 1) &&
                    ((j - cur_s) < kMaxSupernodeWidth) &&
                    (col_count[j - 1] <= col_count[j] + 8);
        }
        if (!merge) sup_start.push_back(static_cast<std::uint32_t>(j));
    }
    sup_start.push_back(static_cast<std::uint32_t>(n));
    num_sup = sup_start.size() - 1;
    for (std::size_t s = 0; s < num_sup; ++s) {
        for (std::uint32_t c = sup_start[s]; c < sup_start[s + 1]; ++c) {
            sup_of[c] = static_cast<std::uint32_t>(s);
        }
    }

    // Build closed supernodal row sets R[s] and exact left-looking UpdateDesc DAG bottom-up.
    std::vector<std::vector<std::uint32_t>> r_lists(num_sup);
    std::vector<std::vector<UpdateDesc>> upd_lists(num_sup);
    std::vector<std::uint32_t> stamp(n, kAbsent32);
    row_ptr.resize(num_sup + 1, 0);
    panel_off.resize(num_sup + 1, 0);

    const std::uint32_t* lp = lo_ptr.data();
    const std::uint32_t* li = lo_idx.data();
    std::uint32_t* sp = stamp.data();

    for (std::size_t s = 0; s < num_sup; ++s) {
        const auto su = static_cast<std::uint32_t>(s);
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t c1 = sup_start[s + 1];
        const std::uint32_t w = c1 - c0;
        auto& r = r_lists[s];
        r.reserve(w + col_count[c1 - 1] + 8);

        for (std::uint32_t c = c0; c < c1; ++c) {
            sp[c] = su;
            r.push_back(c);
        }
        for (std::uint32_t c = c0; c < c1; ++c) {
            const std::uint32_t pe = lp[c + 1];
            for (std::uint32_t p = lp[c]; p < pe; ++p) {
                const std::uint32_t row = li[p];
                if (row >= c1 && sp[row] != su) {
                    sp[row] = su;
                    r.push_back(row);
                }
            }
        }
        for (const auto& desc : upd_lists[s]) {
            const auto& rd = r_lists[desc.src_sup];
            const std::uint32_t* rdp = rd.data();
            const std::size_t rds = rd.size();
            for (std::size_t p = desc.k_end; p < rds; ++p) {
                const std::uint32_t row = rdp[p];
                if (sp[row] != su) {
                    sp[row] = su;
                    r.push_back(row);
                }
            }
        }
        std::sort(r.begin() + static_cast<std::ptrdiff_t>(w), r.end());

        row_ptr[s + 1] = row_ptr[s] + r.size();
        panel_off[s + 1] = panel_off[s] + r.size() * w;
        if (panel_off[s + 1] > kMaxEntryBudget) {
            throw std::invalid_argument("supernode panel budget exceeded");
        }

        std::size_t p = w;
        const std::size_t rs = r.size();
        const std::uint32_t* rp = r.data();
        while (p < rs) {
            const std::uint32_t target = sup_of[rp[p]];
            const std::uint32_t t_end = sup_start[target + 1];
            std::size_t q = p + 1;
            while (q < rs && rp[q] < t_end) ++q;
            upd_lists[target].push_back({su, static_cast<std::uint32_t>(p), static_cast<std::uint32_t>(q)});
            p = q;
        }
    }

    entry_count = panel_off[num_sup];
    row_idx.resize(row_ptr[num_sup]);
    upd_ptr.resize(num_sup + 1, 0);
    for (std::size_t s = 0; s < num_sup; ++s) {
        if (!r_lists[s].empty()) {
            std::memcpy(row_idx.data() + row_ptr[s], r_lists[s].data(),
                        r_lists[s].size() * sizeof(std::uint32_t));
        }
        upd_ptr[s + 1] = upd_ptr[s] + upd_lists[s].size();
    }
    updates.resize(upd_ptr[num_sup]);
    for (std::size_t s = 0; s < num_sup; ++s) {
        if (!upd_lists[s].empty()) {
            std::memcpy(updates.data() + upd_ptr[s], upd_lists[s].data(),
                        upd_lists[s].size() * sizeof(UpdateDesc));
        }
    }

    build_parallel_buckets(*this);
}

std::size_t SymbolicCholesky::lower_slot(std::uint32_t new_row, std::uint32_t new_col) const noexcept {
    if (new_row < new_col) return kAbsentSz;
    const std::uint32_t s = sup_of.data()[new_col];
    const std::uint32_t* ss = sup_start.data();
    const std::uint32_t c0 = ss[s];
    const std::uint32_t c1 = ss[s + 1];
    const std::uint32_t w = c1 - c0;
    const std::uint32_t local_col = new_col - c0;
    const std::size_t* rp = row_ptr.data();
    const std::size_t rb = rp[s];
    const std::size_t re = rp[s + 1];
    const std::size_t m = re - rb;
    if (new_row < c1) {
        const std::size_t local_row = new_row - c0;
        return panel_off.data()[s] + static_cast<std::size_t>(local_col) * m + local_row;
    }
    const std::uint32_t* base = row_idx.data() + rb;
    const std::uint32_t* beg = base + w;
    const std::uint32_t* end = row_idx.data() + re;
    const std::uint32_t* it = std::lower_bound(beg, end, new_row);
    const std::size_t local_row = static_cast<std::size_t>(it - base);
    return panel_off.data()[s] + static_cast<std::size_t>(local_col) * m + local_row;
}

namespace {

template <class FactorSerial, class FactorParallelOne>
bool run_symbolic_schedule(const SymbolicCholesky& sym, FactorWorkspace& ws,
                           FactorSerial&& factor_one,
                           FactorParallelOne&& factor_one_parallel) {
    const std::size_t nt = ws.max_threads;
    if (sym.leaf_buckets.empty() || nt <= 1 || !ws.pool) {
        for (std::size_t s = 0; s < sym.num_sup; ++s) {
            if (!factor_one(s, 0)) return false;
        }
        return true;
    }

    // Phase 1: Parallel dynamic dispatch over independent leaf buckets.
    const std::size_t n_buckets = sym.leaf_buckets.size();
    const std::size_t active_b = std::min<std::size_t>(n_buckets, nt);
    std::vector<std::uint8_t> ok_flags(active_b, 1);
    std::atomic<std::size_t> next_b{0};

    ws.pool->run(active_b, [&](std::size_t tid, std::size_t) {
        for (;;) {
            const std::size_t bi = next_b.fetch_add(1, std::memory_order_relaxed);
            if (bi >= n_buckets) break;
            const auto& b = sym.leaf_buckets[bi];
            for (std::uint32_t s = b.begin; s < b.end; ++s) {
                if (!factor_one(s, tid)) {
                    ok_flags[tid] = 0;
                    return;
                }
            }
        }
    });
    for (std::uint8_t f : ok_flags) {
        if (!f) return false;
    }

    // Phase 2: Level-by-level parallel schedule over ancestor/separator supernodes!
    if (!sym.tail_level_ptr.empty()) {
        const std::size_t n_levels = sym.tail_level_ptr.size() - 1;
        for (std::size_t lv = 0; lv < n_levels; ++lv) {
            const std::size_t lb = sym.tail_level_ptr[lv];
            const std::size_t le = sym.tail_level_ptr[lv + 1];
            const std::size_t cnt = le - lb;
            if (cnt == 0) continue;
            if (cnt == 1) {
                if (!factor_one_parallel(sym.tail_sups[lb])) return false;
            } else if (cnt < nt && cnt <= 3) {
                // Few large separators in this level: check if intra-supernode parallelism wins
                // or run them in parallel across threads.
                const std::size_t act = std::min(cnt, nt);
                std::vector<std::uint8_t> lv_ok(act, 1);
                ws.pool->run(act, [&](std::size_t tid, std::size_t) {
                    const std::uint32_t s = sym.tail_sups[lb + tid];
                    if (!factor_one(s, tid)) lv_ok[tid] = 0;
                });
                for (std::uint8_t f : lv_ok) {
                    if (!f) return false;
                }
            } else {
                const std::size_t act = std::min(cnt, nt);
                std::vector<std::uint8_t> lv_ok(act, 1);
                std::atomic<std::size_t> next_i{0};
                ws.pool->run(act, [&](std::size_t tid, std::size_t) {
                    for (;;) {
                        const std::size_t k = next_i.fetch_add(1, std::memory_order_relaxed);
                        if (k >= cnt) break;
                        const std::uint32_t s = sym.tail_sups[lb + k];
                        if (!factor_one(s, tid)) {
                            lv_ok[tid] = 0;
                            return;
                        }
                    }
                });
                for (std::uint8_t f : lv_ok) {
                    if (!f) return false;
                }
            }
        }
        return true;
    }

    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        if (ws.in_bucket[s]) continue;
        if (!factor_one_parallel(s)) return false;
    }
    return true;
}

} // namespace

// =============================================================================
// RealCholesky (scalar double L D L^T with BLAS-3 AVX2+FMA)
// =============================================================================

RealCholesky::RealCholesky() = default;
RealCholesky::~RealCholesky() = default;
RealCholesky::RealCholesky(RealCholesky&&) noexcept = default;
RealCholesky& RealCholesky::operator=(RealCholesky&&) noexcept = default;

void RealCholesky::prepare(const SymbolicCholesky& sym, ScopedPool* ext_pool, bool zero_now) {
    sym_ = &sym;
    l_size_ = sym.entry_count;
    if (l_size_ > l_cap_) {
        l_vals_ = std::make_unique_for_overwrite<double[]>(l_size_);
        l_cap_ = l_size_;
    }
    diag_.resize(sym.n);
    inv_diag_.resize(sym.n);
    work0_.resize(sym.n);
    work1_.resize(sym.n);
    std::size_t max_m = 0;
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        max_m = std::max(max_m, sym.row_ptr[s + 1] - sym.row_ptr[s]);
    }
    solve_tmp0_.resize(max_m);
    solve_tmp1_.resize(max_m);
    if (!ws_) ws_ = std::make_unique<FactorWorkspace>();
    const std::size_t max_t = ext_pool ? ext_pool->size() : surface_max_threads(16);
    const std::size_t nt = (sym.leaf_buckets.empty() || max_t <= 1)
                               ? 1
                               : std::min<std::size_t>(sym.leaf_buckets.size(), max_t);
    ws_->ensure(sym, nt, ext_pool);
    if (zero_now) clear_values();
}

void RealCholesky::clear_values() {
    if (l_size_ > 0) {
        double* lp = l_vals_.get();
        if (ws_ && ws_->pool && l_size_ >= 65536) {
            ws_->pool->parallel_chunks(l_size_, 32768, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                std::memset(lp + beg, 0, (end - beg) * sizeof(double));
            });
        } else {
            std::memset(lp, 0, l_size_ * sizeof(double));
        }
    }
    std::fill(diag_.begin(), diag_.end(), 0.0);
    std::fill(inv_diag_.begin(), inv_diag_.end(), 0.0);
}

std::size_t RealCholesky::slot_index(std::size_t old_i, std::size_t old_j) const noexcept {
    const std::uint32_t* ip = sym_->inv_perm.data();
    const std::uint32_t ni = ip[old_i];
    const std::uint32_t nj = ip[old_j];
    const std::uint32_t row = std::max(ni, nj);
    const std::uint32_t col = std::min(ni, nj);
    return sym_->lower_slot(row, col);
}

void RealCholesky::scatter_symmetric(std::size_t old_i, std::size_t old_j, double value) {
    const std::uint32_t* ip = sym_->inv_perm.data();
    const std::uint32_t ni = ip[old_i];
    const std::uint32_t nj = ip[old_j];
    const std::uint32_t row = std::max(ni, nj);
    const std::uint32_t col = std::min(ni, nj);
    l_vals_[sym_->lower_slot(row, col)] += value;
}

void RealCholesky::add_diagonal(std::size_t old_i, double value) {
    const std::uint32_t ni = sym_->inv_perm.data()[old_i];
    l_vals_[sym_->lower_slot(ni, ni)] += value;
}

bool RealCholesky::factor() {
    if (!sym_ || sym_->n == 0) return true;
    const SymbolicCholesky& sym = *sym_;
    if (!ws_) prepare(sym);

    const std::uint32_t* sup_start = sym.sup_start.data();
    const std::size_t* row_ptr = sym.row_ptr.data();
    const std::uint32_t* row_idx = sym.row_idx.data();
    const std::size_t* panel_off = sym.panel_off.data();
    const std::size_t* upd_ptr = sym.upd_ptr.data();
    const SymbolicCholesky::UpdateDesc* updates = sym.updates.data();
    double* l_base = l_vals_.get();
    double* diag_p = diag_.data();
    double* inv_diag_p = inv_diag_.data();

    // Apply a single update desc from src_sup into destination panel pan_s for source rows [ip_beg, ip_end).
    auto apply_real_update_slice = [&](const SymbolicCholesky::UpdateDesc& desc,
                                       std::uint32_t c0, std::size_t m, double* pan_s,
                                       const std::uint32_t* row_map,
                                       std::size_t ip_beg, std::size_t ip_end,
                                       FactorWorkspace::ThreadScratch& sc) {
        const std::uint32_t dc0 = sup_start[desc.src_sup];
        const std::uint32_t dw = sup_start[desc.src_sup + 1] - dc0;
        const std::size_t drb = row_ptr[desc.src_sup];
        const std::size_t dm = row_ptr[desc.src_sup + 1] - drb;
        const std::uint32_t* rows_d = row_idx + drb;
        const double* pan_d = l_base + panel_off[desc.src_sup];
        const double* d_diag = diag_p + dc0;

        const std::size_t k_beg = desc.k_beg;
        const std::size_t k_end = std::min<std::size_t>(desc.k_end, ip_end);
        if (k_beg >= k_end || ip_beg >= ip_end) return;
        const std::size_t nw = k_end - k_beg;
        const std::size_t mh = ip_end - ip_beg;

        // Fast scalar path for tiny 1-col updates
        if (dw == 1 && nw == 1) {
            const double scale = pan_d[k_beg] * d_diag[0];
            if (scale == 0.0) return;
            double* dst_col = pan_s + static_cast<std::size_t>(rows_d[k_beg] - c0) * m;
            for (std::size_t ip = ip_beg; ip < ip_end; ++ip) {
                dst_col[row_map[rows_d[ip]]] -= pan_d[ip] * scale;
            }
            return;
        }

        // Pack B(dw x nw): B[p * dw + kc] = pan_d[kc * dm + (k_beg + p)] * d_diag[kc]
        const std::size_t b_sz = static_cast<std::size_t>(dw) * nw;
        if (sc.b_pack.size() < b_sz) sc.b_pack.resize(b_sz);
        if (sc.tcols.size() < nw) sc.tcols.resize(nw);
        double* B = sc.b_pack.data();
        std::uint32_t* tcols = sc.tcols.data();
        for (std::size_t p = 0; p < nw; ++p) {
            tcols[p] = rows_d[k_beg + p] - c0;
            double* bp = B + p * dw;
            const std::size_t kp = k_beg + p;
            for (std::uint32_t kc = 0; kc < dw; ++kc) {
                bp[kc] = pan_d[static_cast<std::size_t>(kc) * dm + kp] * d_diag[kc];
            }
        }

        constexpr std::size_t kMB = 64;
        const std::size_t tile_mb = std::min(mh, kMB);
        if (sc.c_tile.size() < tile_mb * nw) sc.c_tile.resize(tile_mb * nw);
        if (sc.dst_rows.size() < tile_mb) sc.dst_rows.resize(tile_mb);
        double* C = sc.c_tile.data();
        std::uint32_t* dst_rows = sc.dst_rows.data();

        for (std::size_t off = 0; off < mh; off += kMB) {
            const std::size_t cur_mb = std::min(kMB, mh - off);
            const std::size_t cur_ip = ip_beg + off;
            dgemm_nn(cur_mb, nw, dw, pan_d + cur_ip, dm, B, dw, C, cur_mb);
            for (std::size_t i = 0; i < cur_mb; ++i) dst_rows[i] = row_map[rows_d[cur_ip + i]];
            for (std::size_t p = 0; p < nw; ++p) {
                const std::size_t kp = k_beg + p;
                const std::size_t i0 = (kp > cur_ip) ? (kp - cur_ip) : 0;
                double* dst_col = pan_s + static_cast<std::size_t>(tcols[p]) * m;
                const double* src_col = C + p * cur_mb;
                for (std::size_t i = i0; i < cur_mb; ++i) {
                    dst_col[dst_rows[i]] -= src_col[i];
                }
            }
        }
    };

    // Blocked dense LDL^T panel factorization inside supernode s
    auto factor_panel = [&](std::size_t s, FactorWorkspace::ThreadScratch& sc) -> bool {
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t w = sup_start[s + 1] - c0;
        const std::size_t m = row_ptr[s + 1] - row_ptr[s];
        double* pan_s = l_base + panel_off[s];

        constexpr std::uint32_t kNB = 8;
        for (std::uint32_t jb = 0; jb < w; jb += kNB) {
            const std::uint32_t nb = std::min<std::uint32_t>(kNB, w - jb);
            // Factor columns [jb, jb + nb)
            for (std::uint32_t j = jb; j < jb + nb; ++j) {
                double* col_j = pan_s + static_cast<std::size_t>(j) * m;
                for (std::uint32_t k = jb; k < j; ++k) {
                    const double* col_k = pan_s + static_cast<std::size_t>(k) * m;
                    const double f = col_k[j] * diag_p[c0 + k];
                    if (f == 0.0) continue;
                    for (std::size_t ic = j; ic < m; ++ic) col_j[ic] -= col_k[ic] * f;
                }
                const double piv = col_j[j];
                if (!(piv > 0.0 && std::isfinite(piv))) return false;
                diag_p[c0 + j] = piv;
                const double inv_piv = 1.0 / piv;
                inv_diag_p[c0 + j] = inv_piv;
                col_j[j] = 1.0;
                for (std::size_t ic = j + 1; ic < m; ++ic) col_j[ic] *= inv_piv;
            }
            // Trailing BLAS-3 panel update for columns [jb + nb, w)
            const std::uint32_t j_rem = jb + nb;
            if (j_rem < w) {
                const std::size_t rem_w = w - j_rem;
                const std::size_t rem_m = m - j_rem;
                if (sc.b_pack.size() < static_cast<std::size_t>(nb) * rem_w) {
                    sc.b_pack.resize(static_cast<std::size_t>(nb) * rem_w);
                }
                double* B = sc.b_pack.data();
                for (std::size_t p = 0; p < rem_w; ++p) {
                    double* bp = B + p * nb;
                    for (std::uint32_t k = 0; k < nb; ++k) {
                        const double* col_k = pan_s + static_cast<std::size_t>(jb + k) * m;
                        bp[k] = col_k[j_rem + p] * diag_p[c0 + jb + k];
                    }
                }
                if (sc.c_tile.size() < rem_m * rem_w) sc.c_tile.resize(rem_m * rem_w);
                double* C = sc.c_tile.data();
                dgemm_nn(rem_m, rem_w, nb, pan_s + static_cast<std::size_t>(jb) * m + j_rem, m,
                         B, nb, C, rem_m);
                for (std::size_t p = 0; p < rem_w; ++p) {
                    double* dst_col = pan_s + static_cast<std::size_t>(j_rem + p) * m;
                    const double* src_col = C + p * rem_m;
                    for (std::size_t i = p; i < rem_m; ++i) dst_col[j_rem + i] -= src_col[i];
                }
            }
        }
        return true;
    };

    auto factor_one = [&](std::size_t s, std::size_t tid) -> bool {
        auto& sc = ws_->scratch[tid];
        std::uint32_t* row_map = sc.row_map.data();
        const std::uint32_t c0 = sup_start[s];
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = row_idx + rb;
        double* pan_s = l_base + panel_off[s];

        const std::size_t ub = upd_ptr[s];
        const std::size_t ue = upd_ptr[s + 1];
        if (ub < ue) {
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = static_cast<std::uint32_t>(r);
            for (std::size_t u = ub; u < ue; ++u) {
                const auto& desc = updates[u];
                const std::size_t dm = row_ptr[desc.src_sup + 1] - row_ptr[desc.src_sup];
                apply_real_update_slice(desc, c0, m, pan_s, row_map, desc.k_beg, dm, sc);
            }
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = kAbsent32;
        }
        return factor_panel(s, sc);
    };

    auto factor_one_parallel = [&](std::size_t s) -> bool {
        const std::size_t ub = upd_ptr[s];
        const std::size_t ue = upd_ptr[s + 1];
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::size_t nt = ws_->max_threads;
        if (nt <= 1 || !ws_->pool || m < 64 || (ue - ub) < 4) {
            return factor_one(s, 0);
        }
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t* rows_s = row_idx + rb;
        double* pan_s = l_base + panel_off[s];
        std::uint32_t* smap = ws_->shared_row_map.data();
        for (std::size_t r = 0; r < m; ++r) smap[rows_s[r]] = static_cast<std::uint32_t>(r);

        const std::size_t act = std::min<std::size_t>(nt, std::max<std::size_t>(1, m / 32));
        ws_->pool->run(act, [&](std::size_t tid, std::size_t n_act) {
            const std::size_t r_beg = (m * tid) / n_act;
            const std::size_t r_end = (m * (tid + 1)) / n_act;
            if (r_beg >= r_end) return;
            const std::uint32_t min_row = rows_s[r_beg];
            const std::uint32_t max_row_excl = (r_end < m) ? rows_s[r_end] : kAbsent32;
            auto& sc = ws_->scratch[tid];
            for (std::size_t u = ub; u < ue; ++u) {
                const auto& desc = updates[u];
                const std::size_t drb = row_ptr[desc.src_sup];
                const std::size_t dm = row_ptr[desc.src_sup + 1] - drb;
                const std::uint32_t* rows_d = row_idx + drb;
                const std::uint32_t* lo = std::lower_bound(rows_d + desc.k_beg, rows_d + dm, min_row);
                const std::size_t ip_beg = static_cast<std::size_t>(lo - rows_d);
                if (ip_beg >= dm) continue;
                const std::size_t ip_end =
                    (r_end == m)
                        ? dm
                        : static_cast<std::size_t>(
                              std::lower_bound(lo, rows_d + dm, max_row_excl) - rows_d);
                if (ip_beg < ip_end) {
                    apply_real_update_slice(desc, c0, m, pan_s, smap, ip_beg, ip_end, sc);
                }
            }
        });
        for (std::size_t r = 0; r < m; ++r) smap[rows_s[r]] = kAbsent32;
        return factor_panel(s, ws_->scratch[0]);
    };

    return run_symbolic_schedule(sym, *ws_, factor_one, factor_one_parallel);
}

void RealCholesky::solve_into(std::span<const double> rhs_old, std::span<double> out_old) const {
    if (!sym_ || sym_->n == 0) return;
    const SymbolicCholesky& sym = *sym_;
    const std::size_t n = sym.n;
    const std::uint32_t* perm = sym.perm.data();
    const double* rhs = rhs_old.data();
    double* w0 = work0_.data();
    double* tmp = solve_tmp0_.data();
    for (std::size_t i = 0; i < n; ++i) w0[i] = rhs[perm[i]];

    const std::uint32_t* sup_start = sym.sup_start.data();
    const std::size_t* row_ptr = sym.row_ptr.data();
    const std::uint32_t* row_idx = sym.row_idx.data();
    const std::size_t* panel_off = sym.panel_off.data();
    const double* l_base = l_vals_.get();

    auto fwd_sup = [&](std::size_t s, double* tmp_buf, std::uint32_t local_end,
                       const std::uint32_t* tv_id, double* tail_acc) {
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t w = sup_start[s + 1] - c0;
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = row_idx + rb;
        const double* pan_s = l_base + panel_off[s];

        for (std::uint32_t jc = 0; jc < w; ++jc) {
            const double xj = w0[c0 + jc];
            if (xj == 0.0) continue;
            const double* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            for (std::uint32_t ic = jc + 1; ic < w; ++ic) w0[c0 + ic] -= col_j[ic] * xj;
        }
        const std::size_t off_m = m - w;
        if (off_m > 0) {
            std::memset(tmp_buf, 0, off_m * sizeof(double));
#if WF_HAVE_X86_SIMD
            const bool use_avx = cpu_has_avx2_fma();
#endif
            for (std::uint32_t jc = 0; jc < w; ++jc) {
                const double xj = w0[c0 + jc];
                if (xj == 0.0) continue;
                const double* col_j = pan_s + static_cast<std::size_t>(jc) * m + w;
#if WF_HAVE_X86_SIMD
                if (use_avx) { axpy_real_avx2(off_m, xj, col_j, tmp_buf); continue; }
#endif
                for (std::size_t i = 0; i < off_m; ++i) tmp_buf[i] += col_j[i] * xj;
            }
            const std::uint32_t* orows = rows_s + w;
            if (!tail_acc) {
                for (std::size_t i = 0; i < off_m; ++i) w0[orows[i]] -= tmp_buf[i];
            } else {
                for (std::size_t i = 0; i < off_m; ++i) {
                    const std::uint32_t r = orows[i];
                    if (r < local_end) w0[r] -= tmp_buf[i];
                    else tail_acc[tv_id[r]] += tmp_buf[i];
                }
            }
        }
    };

    auto bwd_sup = [&](std::size_t s, double* tmp_buf) {
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t w = sup_start[s + 1] - c0;
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = row_idx + rb;
        const double* pan_s = l_base + panel_off[s];

        const std::size_t off_m = m - w;
        if (off_m > 0) {
            const std::uint32_t* orows = rows_s + w;
            for (std::size_t i = 0; i < off_m; ++i) tmp_buf[i] = w0[orows[i]];
#if WF_HAVE_X86_SIMD
            const bool use_avx = cpu_has_avx2_fma();
#endif
            for (std::uint32_t jc = 0; jc < w; ++jc) {
                const double* col_j = pan_s + static_cast<std::size_t>(jc) * m + w;
                double acc = 0.0;
#if WF_HAVE_X86_SIMD
                if (use_avx) { acc = dot_real_avx2(off_m, col_j, tmp_buf); }
                else
#endif
                {
                    for (std::size_t i = 0; i < off_m; ++i) acc += col_j[i] * tmp_buf[i];
                }
                w0[c0 + jc] -= acc;
            }
        }
        for (std::uint32_t jc = w; jc-- > 0;) {
            const double* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            double acc = w0[c0 + jc];
            for (std::uint32_t ic = jc + 1; ic < w; ++ic) acc -= col_j[ic] * w0[c0 + ic];
            w0[c0 + jc] = acc;
        }
    };

    const bool use_par = (ws_ && ws_->pool && !sym.leaf_buckets.empty() && n >= 2048);
    if (!use_par) {
        for (std::size_t s = 0; s < sym.num_sup; ++s) fwd_sup(s, tmp, kAbsent32, nullptr, nullptr);
        const double* inv_d = inv_diag_.data();
        for (std::size_t i = 0; i < n; ++i) w0[i] *= inv_d[i];
        for (std::size_t s = sym.num_sup; s-- > 0;) bwd_sup(s, tmp);
    } else {
        const std::size_t nb = sym.leaf_buckets.size();
        const std::size_t act = std::min<std::size_t>(nb, ws_->max_threads);
        const std::size_t n_tv = ws_->tail_verts.size();
        const std::uint32_t* tv_id = ws_->tail_vert_id.data();
        for (std::size_t t = 0; t < act; ++t) {
            if (ws_->scratch[t].solve_r0.size() < ws_->max_m) ws_->scratch[t].solve_r0.resize(ws_->max_m);
            ws_->scratch[t].tail_r0.assign(n_tv, 0.0);
        }
        ws_->pool->run(act, [&](std::size_t tid, std::size_t n_act) {
            double* tbuf = ws_->scratch[tid].solve_r0.data();
            double* tacc = ws_->scratch[tid].tail_r0.data();
            for (std::size_t bi = tid; bi < nb; bi += n_act) {
                const auto& b = sym.leaf_buckets[bi];
                const std::uint32_t vend = sup_start[b.end];
                for (std::uint32_t s = b.begin; s < b.end; ++s) fwd_sup(s, tbuf, vend, tv_id, tacc);
            }
        });
        const std::uint32_t* tverts = ws_->tail_verts.data();
        for (std::size_t t = 0; t < act; ++t) {
            const double* tacc = ws_->scratch[t].tail_r0.data();
            for (std::size_t k = 0; k < n_tv; ++k) w0[tverts[k]] -= tacc[k];
        }
        for (std::uint32_t s : ws_->tail_ordered) fwd_sup(s, tmp, kAbsent32, nullptr, nullptr);

        const double* inv_d = inv_diag_.data();
        for (std::size_t i = 0; i < n; ++i) w0[i] *= inv_d[i];

        for (std::size_t ti = ws_->tail_ordered.size(); ti-- > 0;) bwd_sup(ws_->tail_ordered[ti], tmp);
        ws_->pool->run(act, [&](std::size_t tid, std::size_t n_act) {
            double* tbuf = ws_->scratch[tid].solve_r0.data();
            for (std::size_t bi = tid; bi < nb; bi += n_act) {
                const auto& b = sym.leaf_buckets[bi];
                for (std::uint32_t s = b.end; s-- > b.begin;) bwd_sup(s, tbuf);
            }
        });
    }

    double* out = out_old.data();
    for (std::size_t i = 0; i < n; ++i) out[perm[i]] = w0[i];
}

void RealCholesky::solve2_into(std::span<const double> rhs0_old, std::span<const double> rhs1_old,
                               std::span<double> out0_old, std::span<double> out1_old) const {
    if (!sym_ || sym_->n == 0) return;
    const SymbolicCholesky& sym = *sym_;
    const std::size_t n = sym.n;
    const std::uint32_t* perm = sym.perm.data();
    const double* r0 = rhs0_old.data();
    const double* r1 = rhs1_old.data();
    double* w0 = work0_.data();
    double* w1 = work1_.data();
    double* t0 = solve_tmp0_.data();
    double* t1 = solve_tmp1_.data();
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t old_i = perm[i];
        w0[i] = r0[old_i];
        w1[i] = r1[old_i];
    }

    const std::uint32_t* sup_start = sym.sup_start.data();
    const std::size_t* row_ptr = sym.row_ptr.data();
    const std::uint32_t* row_idx = sym.row_idx.data();
    const std::size_t* panel_off = sym.panel_off.data();
    const double* l_base = l_vals_.get();

    auto fwd2_sup = [&](std::size_t s, double* tb0, double* tb1, std::uint32_t local_end,
                        const std::uint32_t* tv_id, double* ta0, double* ta1) {
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t w = sup_start[s + 1] - c0;
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = row_idx + rb;
        const double* pan_s = l_base + panel_off[s];

        for (std::uint32_t jc = 0; jc < w; ++jc) {
            const double a = w0[c0 + jc], b = w1[c0 + jc];
            const double* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            for (std::uint32_t ic = jc + 1; ic < w; ++ic) {
                const double lv = col_j[ic];
                w0[c0 + ic] -= lv * a;
                w1[c0 + ic] -= lv * b;
            }
        }
        const std::size_t off_m = m - w;
        if (off_m > 0) {
            std::memset(tb0, 0, off_m * sizeof(double));
            std::memset(tb1, 0, off_m * sizeof(double));
#if WF_HAVE_X86_SIMD
            const bool use_avx = cpu_has_avx2_fma();
#endif
            for (std::uint32_t jc = 0; jc < w; ++jc) {
                const double a = w0[c0 + jc], b = w1[c0 + jc];
                const double* col_j = pan_s + static_cast<std::size_t>(jc) * m + w;
#if WF_HAVE_X86_SIMD
                if (use_avx) {
                    axpy_real_avx2(off_m, a, col_j, tb0);
                    axpy_real_avx2(off_m, b, col_j, tb1);
                    continue;
                }
#endif
                for (std::size_t i = 0; i < off_m; ++i) {
                    const double lv = col_j[i];
                    tb0[i] += lv * a;
                    tb1[i] += lv * b;
                }
            }
            const std::uint32_t* orows = rows_s + w;
            if (!ta0) {
                for (std::size_t i = 0; i < off_m; ++i) {
                    const std::uint32_t row = orows[i];
                    w0[row] -= tb0[i];
                    w1[row] -= tb1[i];
                }
            } else {
                for (std::size_t i = 0; i < off_m; ++i) {
                    const std::uint32_t row = orows[i];
                    if (row < local_end) {
                        w0[row] -= tb0[i];
                        w1[row] -= tb1[i];
                    } else {
                        const std::uint32_t tidx = tv_id[row];
                        ta0[tidx] += tb0[i];
                        ta1[tidx] += tb1[i];
                    }
                }
            }
        }
    };

    auto bwd2_sup = [&](std::size_t s, double* tb0, double* tb1) {
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t w = sup_start[s + 1] - c0;
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = row_idx + rb;
        const double* pan_s = l_base + panel_off[s];

        const std::size_t off_m = m - w;
        if (off_m > 0) {
            const std::uint32_t* orows = rows_s + w;
            for (std::size_t i = 0; i < off_m; ++i) {
                const std::uint32_t row = orows[i];
                tb0[i] = w0[row];
                tb1[i] = w1[row];
            }
#if WF_HAVE_X86_SIMD
            const bool use_avx = cpu_has_avx2_fma();
#endif
            for (std::uint32_t jc = 0; jc < w; ++jc) {
                const double* col_j = pan_s + static_cast<std::size_t>(jc) * m + w;
                double a = 0.0, b = 0.0;
#if WF_HAVE_X86_SIMD
                if (use_avx) {
                    a = dot_real_avx2(off_m, col_j, tb0);
                    b = dot_real_avx2(off_m, col_j, tb1);
                } else
#endif
                {
                    for (std::size_t i = 0; i < off_m; ++i) {
                        const double lv = col_j[i];
                        a += lv * tb0[i];
                        b += lv * tb1[i];
                    }
                }
                w0[c0 + jc] -= a;
                w1[c0 + jc] -= b;
            }
        }
        for (std::uint32_t jc = w; jc-- > 0;) {
            const double* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            double a = w0[c0 + jc], b = w1[c0 + jc];
            for (std::uint32_t ic = jc + 1; ic < w; ++ic) {
                const double lv = col_j[ic];
                a -= lv * w0[c0 + ic];
                b -= lv * w1[c0 + ic];
            }
            w0[c0 + jc] = a;
            w1[c0 + jc] = b;
        }
    };

    const bool use_par = (ws_ && ws_->pool && !sym.leaf_buckets.empty() && n >= 2048);
    if (!use_par) {
        for (std::size_t s = 0; s < sym.num_sup; ++s) fwd2_sup(s, t0, t1, kAbsent32, nullptr, nullptr, nullptr);
        const double* inv_d = inv_diag_.data();
        for (std::size_t i = 0; i < n; ++i) {
            const double d = inv_d[i];
            w0[i] *= d;
            w1[i] *= d;
        }
        for (std::size_t s = sym.num_sup; s-- > 0;) bwd2_sup(s, t0, t1);
    } else {
        const std::size_t nb = sym.leaf_buckets.size();
        const std::size_t act = std::min<std::size_t>(nb, ws_->max_threads);
        const std::size_t n_tv = ws_->tail_verts.size();
        const std::uint32_t* tv_id = ws_->tail_vert_id.data();
        for (std::size_t t = 0; t < act; ++t) {
            if (ws_->scratch[t].solve_r0.size() < ws_->max_m) ws_->scratch[t].solve_r0.resize(ws_->max_m);
            if (ws_->scratch[t].solve_r1.size() < ws_->max_m) ws_->scratch[t].solve_r1.resize(ws_->max_m);
            ws_->scratch[t].tail_r0.assign(n_tv, 0.0);
            ws_->scratch[t].tail_r1.assign(n_tv, 0.0);
        }
        ws_->pool->run(act, [&](std::size_t tid, std::size_t n_act) {
            double* tb0 = ws_->scratch[tid].solve_r0.data();
            double* tb1 = ws_->scratch[tid].solve_r1.data();
            double* ta0 = ws_->scratch[tid].tail_r0.data();
            double* ta1 = ws_->scratch[tid].tail_r1.data();
            for (std::size_t bi = tid; bi < nb; bi += n_act) {
                const auto& b = sym.leaf_buckets[bi];
                const std::uint32_t vend = sup_start[b.end];
                for (std::uint32_t s = b.begin; s < b.end; ++s) fwd2_sup(s, tb0, tb1, vend, tv_id, ta0, ta1);
            }
        });
        const std::uint32_t* tverts = ws_->tail_verts.data();
        for (std::size_t t = 0; t < act; ++t) {
            const double* ta0 = ws_->scratch[t].tail_r0.data();
            const double* ta1 = ws_->scratch[t].tail_r1.data();
            for (std::size_t k = 0; k < n_tv; ++k) {
                const std::uint32_t row = tverts[k];
                w0[row] -= ta0[k];
                w1[row] -= ta1[k];
            }
        }
        for (std::uint32_t s : ws_->tail_ordered) fwd2_sup(s, t0, t1, kAbsent32, nullptr, nullptr, nullptr);

        const double* inv_d = inv_diag_.data();
        for (std::size_t i = 0; i < n; ++i) {
            const double d = inv_d[i];
            w0[i] *= d;
            w1[i] *= d;
        }

        for (std::size_t ti = ws_->tail_ordered.size(); ti-- > 0;) bwd2_sup(ws_->tail_ordered[ti], t0, t1);
        ws_->pool->run(act, [&](std::size_t tid, std::size_t n_act) {
            double* tb0 = ws_->scratch[tid].solve_r0.data();
            double* tb1 = ws_->scratch[tid].solve_r1.data();
            for (std::size_t bi = tid; bi < nb; bi += n_act) {
                const auto& b = sym.leaf_buckets[bi];
                for (std::uint32_t s = b.end; s-- > b.begin;) bwd2_sup(s, tb0, tb1);
            }
        });
    }

    double* o0 = out0_old.data();
    double* o1 = out1_old.data();
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t old_i = perm[i];
        o0[old_i] = w0[i];
        o1[old_i] = w1[i];
    }
}

// =============================================================================
// HermitianCholesky (complex L D L* for LSCM with BLAS-3 AVX2+FMA)
// =============================================================================

HermitianCholesky::HermitianCholesky() = default;
HermitianCholesky::~HermitianCholesky() = default;
HermitianCholesky::HermitianCholesky(HermitianCholesky&&) noexcept = default;
HermitianCholesky& HermitianCholesky::operator=(HermitianCholesky&&) noexcept = default;

void HermitianCholesky::prepare(const SymbolicCholesky& sym, ScopedPool* ext_pool, bool zero_now) {
    sym_ = &sym;
    l_size_ = sym.entry_count;
    if (l_size_ > l_cap_) {
        l_raw_ = std::make_unique_for_overwrite<double[]>(2 * l_size_);
        l_cap_ = l_size_;
    }
    diag_.resize(sym.n);
    inv_diag_.resize(sym.n);
    work_.resize(sym.n);
    std::size_t max_m = 0;
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        max_m = std::max(max_m, sym.row_ptr[s + 1] - sym.row_ptr[s]);
    }
    solve_tmp_.resize(max_m);
    if (!ws_) ws_ = std::make_unique<FactorWorkspace>();
    const std::size_t max_t = ext_pool ? ext_pool->size() : surface_max_threads(16);
    const std::size_t nt = (sym.leaf_buckets.empty() || max_t <= 1)
                               ? 1
                               : std::min<std::size_t>(sym.leaf_buckets.size(), max_t);
    ws_->ensure(sym, nt, ext_pool);
    if (zero_now) clear_values();
}

void HermitianCholesky::clear_values() {
    if (l_size_ > 0) {
        double* lp = l_raw_.get();
        const std::size_t n_dbl = 2 * l_size_;
        if (ws_ && ws_->pool && n_dbl >= 65536) {
            ws_->pool->parallel_chunks(n_dbl, 32768, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                std::memset(lp + beg, 0, (end - beg) * sizeof(double));
            });
        } else {
            std::memset(lp, 0, n_dbl * sizeof(double));
        }
    }
    std::fill(diag_.begin(), diag_.end(), 0.0);
    std::fill(inv_diag_.begin(), inv_diag_.end(), 0.0);
}

void HermitianCholesky::scatter_hermitian(std::size_t old_i, std::size_t old_j, std::complex<double> value) {
    const std::uint32_t* ip = sym_->inv_perm.data();
    const std::uint32_t ni = ip[old_i];
    const std::uint32_t nj = ip[old_j];
    if (ni < nj) return;
    l_data()[sym_->lower_slot(ni, nj)] += value;
}

void HermitianCholesky::add_diagonal(std::size_t old_i, double value) {
    const std::uint32_t ni = sym_->inv_perm.data()[old_i];
    l_data()[sym_->lower_slot(ni, ni)] += std::complex<double>{value, 0.0};
}

bool HermitianCholesky::factor() {
    if (!sym_ || sym_->n == 0) return true;
    const SymbolicCholesky& sym = *sym_;
    if (!ws_) prepare(sym);

    const std::uint32_t* sup_start = sym.sup_start.data();
    const std::size_t* row_ptr = sym.row_ptr.data();
    const std::uint32_t* row_idx = sym.row_idx.data();
    const std::size_t* panel_off = sym.panel_off.data();
    const std::size_t* upd_ptr = sym.upd_ptr.data();
    const SymbolicCholesky::UpdateDesc* updates = sym.updates.data();
    std::complex<double>* l_base = l_data();
    double* diag_p = diag_.data();
    double* inv_diag_p = inv_diag_.data();

    auto apply_herm_update_slice = [&](const SymbolicCholesky::UpdateDesc& desc,
                                       std::uint32_t c0, std::size_t m,
                                       std::complex<double>* pan_s,
                                       const std::uint32_t* row_map,
                                       std::size_t ip_beg, std::size_t ip_end,
                                       FactorWorkspace::ThreadScratch& sc) {
        const std::uint32_t dc0 = sup_start[desc.src_sup];
        const std::uint32_t dw = sup_start[desc.src_sup + 1] - dc0;
        const std::size_t drb = row_ptr[desc.src_sup];
        const std::size_t dm = row_ptr[desc.src_sup + 1] - drb;
        const std::uint32_t* rows_d = row_idx + drb;
        const std::complex<double>* pan_d = l_base + panel_off[desc.src_sup];
        const double* d_diag = diag_p + dc0;

        const std::size_t k_beg = desc.k_beg;
        const std::size_t k_end = std::min<std::size_t>(desc.k_end, ip_end);
        if (k_beg >= k_end || ip_beg >= ip_end) return;
        const std::size_t nw = k_end - k_beg;
        const std::size_t mh = ip_end - ip_beg;

        if (dw == 1 && nw == 1) {
            const std::complex<double> cj = pan_d[k_beg];
            const double sr = cj.real() * d_diag[0];
            const double si = -cj.imag() * d_diag[0];
            if (sr == 0.0 && si == 0.0) return;
            std::complex<double>* dst_col = pan_s + static_cast<std::size_t>(rows_d[k_beg] - c0) * m;
            for (std::size_t ip = ip_beg; ip < ip_end; ++ip) {
                const std::complex<double> li = pan_d[ip];
                dst_col[row_map[rows_d[ip]]] -= std::complex<double>{
                    li.real() * sr - li.imag() * si,
                    li.real() * si + li.imag() * sr};
            }
            return;
        }

        const std::size_t b_sz = static_cast<std::size_t>(dw) * nw;
        if (sc.b_re.size() < b_sz) sc.b_re.resize(b_sz);
        if (sc.b_im.size() < b_sz) sc.b_im.resize(b_sz);
        if (sc.tcols.size() < nw) sc.tcols.resize(nw);
        double* Bre = sc.b_re.data();
        double* Bim = sc.b_im.data();
        std::uint32_t* tcols = sc.tcols.data();
        for (std::size_t p = 0; p < nw; ++p) {
            tcols[p] = rows_d[k_beg + p] - c0;
            double* brp = Bre + p * dw;
            double* bip = Bim + p * dw;
            const std::size_t kp = k_beg + p;
            for (std::uint32_t kc = 0; kc < dw; ++kc) {
                const std::complex<double> cj = pan_d[static_cast<std::size_t>(kc) * dm + kp];
                const double dk = d_diag[kc];
                brp[kc] = cj.real() * dk;
                bip[kc] = -cj.imag() * dk;
            }
        }

        constexpr std::size_t kMB = 64;
        const std::size_t tile_mb = std::min(mh, kMB);
        if (sc.c_tile.size() < 2 * tile_mb * nw) sc.c_tile.resize(2 * tile_mb * nw);
        if (sc.dst_rows.size() < tile_mb) sc.dst_rows.resize(tile_mb);
        double* C = sc.c_tile.data();
        std::uint32_t* dst_rows = sc.dst_rows.data();

        for (std::size_t off = 0; off < mh; off += kMB) {
            const std::size_t cur_mb = std::min(kMB, mh - off);
            const std::size_t cur_ip = ip_beg + off;
            const auto* a_dbl = reinterpret_cast<const double*>(pan_d + cur_ip);
            zgemm_nn(cur_mb, nw, dw, a_dbl, dm, Bre, Bim, dw, C, cur_mb);
            for (std::size_t i = 0; i < cur_mb; ++i) dst_rows[i] = row_map[rows_d[cur_ip + i]];
            for (std::size_t p = 0; p < nw; ++p) {
                const std::size_t kp = k_beg + p;
                const std::size_t i0 = (kp > cur_ip) ? (kp - cur_ip) : 0;
                auto* dst_col = reinterpret_cast<double*>(pan_s + static_cast<std::size_t>(tcols[p]) * m);
                const double* src_col = C + 2 * p * cur_mb;
                for (std::size_t i = i0; i < cur_mb; ++i) {
                    const std::size_t r2 = 2 * static_cast<std::size_t>(dst_rows[i]);
                    dst_col[r2] -= src_col[2 * i];
                    dst_col[r2 + 1] -= src_col[2 * i + 1];
                }
            }
        }
    };

    auto factor_panel = [&](std::size_t s, FactorWorkspace::ThreadScratch& sc) -> bool {
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t w = sup_start[s + 1] - c0;
        const std::size_t m = row_ptr[s + 1] - row_ptr[s];
        std::complex<double>* pan_s = l_base + panel_off[s];

        constexpr std::uint32_t kNB = 8;
        for (std::uint32_t jb = 0; jb < w; jb += kNB) {
            const std::uint32_t nb = std::min<std::uint32_t>(kNB, w - jb);
            for (std::uint32_t j = jb; j < jb + nb; ++j) {
                std::complex<double>* col_j = pan_s + static_cast<std::size_t>(j) * m;
                for (std::uint32_t k = jb; k < j; ++k) {
                    const std::complex<double>* col_k = pan_s + static_cast<std::size_t>(k) * m;
                    const std::complex<double> cj = col_k[j];
                    const double dk = diag_p[c0 + k];
                    const double sr = cj.real() * dk;
                    const double si = -cj.imag() * dk;
                    if (sr == 0.0 && si == 0.0) continue;
                    for (std::size_t ic = j; ic < m; ++ic) {
                        const std::complex<double> li = col_k[ic];
                        col_j[ic] -= std::complex<double>{
                            li.real() * sr - li.imag() * si,
                            li.real() * si + li.imag() * sr};
                    }
                }
                const double piv = col_j[j].real();
                if (!(piv > 0.0 && std::isfinite(piv))) return false;
                diag_p[c0 + j] = piv;
                const double inv_piv = 1.0 / piv;
                inv_diag_p[c0 + j] = inv_piv;
                col_j[j] = std::complex<double>{1.0, 0.0};
                for (std::size_t ic = j + 1; ic < m; ++ic) {
                    col_j[ic] = std::complex<double>{col_j[ic].real() * inv_piv,
                                                     col_j[ic].imag() * inv_piv};
                }
            }
            const std::uint32_t j_rem = jb + nb;
            if (j_rem < w) {
                const std::size_t rem_w = w - j_rem;
                const std::size_t rem_m = m - j_rem;
                const std::size_t b_sz = static_cast<std::size_t>(nb) * rem_w;
                if (sc.b_re.size() < b_sz) sc.b_re.resize(b_sz);
                if (sc.b_im.size() < b_sz) sc.b_im.resize(b_sz);
                double* Bre = sc.b_re.data();
                double* Bim = sc.b_im.data();
                for (std::size_t p = 0; p < rem_w; ++p) {
                    double* brp = Bre + p * nb;
                    double* bip = Bim + p * nb;
                    for (std::uint32_t k = 0; k < nb; ++k) {
                        const std::complex<double> cj =
                            pan_s[static_cast<std::size_t>(jb + k) * m + (j_rem + p)];
                        const double dk = diag_p[c0 + jb + k];
                        brp[k] = cj.real() * dk;
                        bip[k] = -cj.imag() * dk;
                    }
                }
                if (sc.c_tile.size() < 2 * rem_m * rem_w) sc.c_tile.resize(2 * rem_m * rem_w);
                double* C = sc.c_tile.data();
                const auto* a_dbl =
                    reinterpret_cast<const double*>(pan_s + static_cast<std::size_t>(jb) * m + j_rem);
                zgemm_nn(rem_m, rem_w, nb, a_dbl, m, Bre, Bim, nb, C, rem_m);
                for (std::size_t p = 0; p < rem_w; ++p) {
                    auto* dst_col = reinterpret_cast<double*>(pan_s + static_cast<std::size_t>(j_rem + p) * m);
                    const double* src_col = C + 2 * p * rem_m;
                    for (std::size_t i = p; i < rem_m; ++i) {
                        dst_col[2 * (j_rem + i)] -= src_col[2 * i];
                        dst_col[2 * (j_rem + i) + 1] -= src_col[2 * i + 1];
                    }
                }
            }
        }
        return true;
    };

    auto factor_one = [&](std::size_t s, std::size_t tid) -> bool {
        auto& sc = ws_->scratch[tid];
        std::uint32_t* row_map = sc.row_map.data();
        const std::uint32_t c0 = sup_start[s];
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = row_idx + rb;
        std::complex<double>* pan_s = l_base + panel_off[s];

        const std::size_t ub = upd_ptr[s];
        const std::size_t ue = upd_ptr[s + 1];
        if (ub < ue) {
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = static_cast<std::uint32_t>(r);
            for (std::size_t u = ub; u < ue; ++u) {
                const auto& desc = updates[u];
                const std::size_t dm = row_ptr[desc.src_sup + 1] - row_ptr[desc.src_sup];
                apply_herm_update_slice(desc, c0, m, pan_s, row_map, desc.k_beg, dm, sc);
            }
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = kAbsent32;
        }
        return factor_panel(s, sc);
    };

    auto factor_one_parallel = [&](std::size_t s) -> bool {
        const std::size_t ub = upd_ptr[s];
        const std::size_t ue = upd_ptr[s + 1];
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::size_t nt = ws_->max_threads;
        if (nt <= 1 || !ws_->pool || m < 48 || (ue - ub) < 2) {
            return factor_one(s, 0);
        }
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t* rows_s = row_idx + rb;
        std::complex<double>* pan_s = l_base + panel_off[s];
        std::uint32_t* smap = ws_->shared_row_map.data();
        for (std::size_t r = 0; r < m; ++r) smap[rows_s[r]] = static_cast<std::uint32_t>(r);

        const std::size_t act = std::min<std::size_t>(nt, std::max<std::size_t>(1, m / 24));
        ws_->pool->run(act, [&](std::size_t tid, std::size_t n_act) {
            const std::size_t r_beg = (m * tid) / n_act;
            const std::size_t r_end = (m * (tid + 1)) / n_act;
            if (r_beg >= r_end) return;
            const std::uint32_t min_row = rows_s[r_beg];
            const std::uint32_t max_row_excl = (r_end < m) ? rows_s[r_end] : kAbsent32;
            auto& sc = ws_->scratch[tid];
            for (std::size_t u = ub; u < ue; ++u) {
                const auto& desc = updates[u];
                const std::size_t drb = row_ptr[desc.src_sup];
                const std::size_t dm = row_ptr[desc.src_sup + 1] - drb;
                const std::uint32_t* rows_d = row_idx + drb;
                const std::uint32_t* lo = std::lower_bound(rows_d + desc.k_beg, rows_d + dm, min_row);
                const std::size_t ip_beg = static_cast<std::size_t>(lo - rows_d);
                if (ip_beg >= dm) continue;
                const std::size_t ip_end =
                    (r_end == m)
                        ? dm
                        : static_cast<std::size_t>(
                              std::lower_bound(lo, rows_d + dm, max_row_excl) - rows_d);
                if (ip_beg < ip_end) {
                    apply_herm_update_slice(desc, c0, m, pan_s, smap, ip_beg, ip_end, sc);
                }
            }
        });
        for (std::size_t r = 0; r < m; ++r) smap[rows_s[r]] = kAbsent32;
        return factor_panel(s, ws_->scratch[0]);
    };

    return run_symbolic_schedule(sym, *ws_, factor_one, factor_one_parallel);
}

void HermitianCholesky::solve_into(std::span<const std::complex<double>> rhs_old,
                                   std::span<std::complex<double>> out_old) const {
    if (!sym_ || sym_->n == 0) return;
    const SymbolicCholesky& sym = *sym_;
    const std::size_t n = sym.n;
    const std::uint32_t* perm = sym.perm.data();
    const std::complex<double>* rhs = rhs_old.data();
    std::complex<double>* w = work_.data();
    std::complex<double>* tmp = solve_tmp_.data();
    for (std::size_t i = 0; i < n; ++i) w[i] = rhs[perm[i]];

    const std::uint32_t* sup_start = sym.sup_start.data();
    const std::size_t* row_ptr = sym.row_ptr.data();
    const std::uint32_t* row_idx = sym.row_idx.data();
    const std::size_t* panel_off = sym.panel_off.data();
    const std::complex<double>* l_base = l_data();

    auto fwd_h = [&](std::size_t s, std::complex<double>* tbuf, std::uint32_t local_end,
                     const std::uint32_t* tv_id, std::complex<double>* tacc) {
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t sw = sup_start[s + 1] - c0;
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = row_idx + rb;
        const std::complex<double>* pan_s = l_base + panel_off[s];

        for (std::uint32_t jc = 0; jc < sw; ++jc) {
            const double xr = w[c0 + jc].real(), xi = w[c0 + jc].imag();
            if (xr == 0.0 && xi == 0.0) continue;
            const std::complex<double>* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            for (std::uint32_t ic = jc + 1; ic < sw; ++ic) {
                const double lr = col_j[ic].real(), li = col_j[ic].imag();
                w[c0 + ic] -= std::complex<double>{lr * xr - li * xi, lr * xi + li * xr};
            }
        }
        const std::size_t off_m = m - sw;
        if (off_m > 0) {
            std::fill_n(tbuf, off_m, std::complex<double>{0.0, 0.0});
            auto* td = reinterpret_cast<double*>(tbuf);
#if WF_HAVE_X86_SIMD
            const bool use_avx = cpu_has_avx2_fma();
#endif
            for (std::uint32_t jc = 0; jc < sw; ++jc) {
                const double xr = w[c0 + jc].real(), xi = w[c0 + jc].imag();
                if (xr == 0.0 && xi == 0.0) continue;
                const auto* cd = reinterpret_cast<const double*>(pan_s + static_cast<std::size_t>(jc) * m + sw);
#if WF_HAVE_X86_SIMD
                if (use_avx) { axpy_cmplx_avx2(off_m, xr, xi, cd, td); continue; }
#endif
                for (std::size_t i = 0; i < off_m; ++i) {
                    const double lr = cd[2 * i], li = cd[2 * i + 1];
                    td[2 * i] += lr * xr - li * xi;
                    td[2 * i + 1] += lr * xi + li * xr;
                }
            }
            const std::uint32_t* orows = rows_s + sw;
            if (!tacc) {
                for (std::size_t i = 0; i < off_m; ++i) w[orows[i]] -= tbuf[i];
            } else {
                for (std::size_t i = 0; i < off_m; ++i) {
                    const std::uint32_t r = orows[i];
                    if (r < local_end) w[r] -= tbuf[i];
                    else tacc[tv_id[r]] += tbuf[i];
                }
            }
        }
    };

    auto bwd_h = [&](std::size_t s, std::complex<double>* tbuf) {
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t sw = sup_start[s + 1] - c0;
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = row_idx + rb;
        const std::complex<double>* pan_s = l_base + panel_off[s];

        const std::size_t off_m = m - sw;
        if (off_m > 0) {
            const std::uint32_t* orows = rows_s + sw;
            for (std::size_t i = 0; i < off_m; ++i) tbuf[i] = w[orows[i]];
            const auto* td = reinterpret_cast<const double*>(tbuf);
#if WF_HAVE_X86_SIMD
            const bool use_avx = cpu_has_avx2_fma();
#endif
            for (std::uint32_t jc = 0; jc < sw; ++jc) {
                const auto* cd = reinterpret_cast<const double*>(pan_s + static_cast<std::size_t>(jc) * m + sw);
                double xr = 0.0, xi = 0.0;
#if WF_HAVE_X86_SIMD
                if (use_avx) { dot_conj_cmplx_avx2(off_m, cd, td, xr, xi); }
                else
#endif
                {
                    for (std::size_t i = 0; i < off_m; ++i) {
                        const double lr = cd[2 * i], li = cd[2 * i + 1];
                        const double yr = td[2 * i], yi = td[2 * i + 1];
                        xr += lr * yr + li * yi;
                        xi += lr * yi - li * yr;
                    }
                }
                w[c0 + jc] -= std::complex<double>{xr, xi};
            }
        }
        for (std::uint32_t jc = sw; jc-- > 0;) {
            const std::complex<double>* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            double xr = w[c0 + jc].real();
            double xi = w[c0 + jc].imag();
            for (std::uint32_t ic = jc + 1; ic < sw; ++ic) {
                const double lr = col_j[ic].real(), li = col_j[ic].imag();
                const double yr = w[c0 + ic].real(), yi = w[c0 + ic].imag();
                xr -= (lr * yr + li * yi);
                xi -= (lr * yi - li * yr);
            }
            w[c0 + jc] = std::complex<double>{xr, xi};
        }
    };

    const bool use_par = (ws_ && ws_->pool && !sym.leaf_buckets.empty() && n >= 2048);
    if (!use_par) {
        for (std::size_t s = 0; s < sym.num_sup; ++s) fwd_h(s, tmp, kAbsent32, nullptr, nullptr);
        const double* inv_d = inv_diag_.data();
        for (std::size_t i = 0; i < n; ++i) {
            const double d = inv_d[i];
            w[i] = std::complex<double>{w[i].real() * d, w[i].imag() * d};
        }
        for (std::size_t s = sym.num_sup; s-- > 0;) bwd_h(s, tmp);
    } else {
        const std::size_t nb = sym.leaf_buckets.size();
        const std::size_t act = std::min<std::size_t>(nb, ws_->max_threads);
        const std::size_t n_tv = ws_->tail_verts.size();
        const std::uint32_t* tv_id = ws_->tail_vert_id.data();
        for (std::size_t t = 0; t < act; ++t) {
            if (ws_->scratch[t].solve_c.size() < ws_->max_m) ws_->scratch[t].solve_c.resize(ws_->max_m);
            ws_->scratch[t].tail_c.assign(n_tv, std::complex<double>{0.0, 0.0});
        }
        ws_->pool->run(act, [&](std::size_t tid, std::size_t n_act) {
            auto* tbuf = ws_->scratch[tid].solve_c.data();
            auto* tacc = ws_->scratch[tid].tail_c.data();
            for (std::size_t bi = tid; bi < nb; bi += n_act) {
                const auto& b = sym.leaf_buckets[bi];
                const std::uint32_t vend = sup_start[b.end];
                for (std::uint32_t s = b.begin; s < b.end; ++s) fwd_h(s, tbuf, vend, tv_id, tacc);
            }
        });
        const std::uint32_t* tverts = ws_->tail_verts.data();
        for (std::size_t t = 0; t < act; ++t) {
            const auto* tacc = ws_->scratch[t].tail_c.data();
            for (std::size_t k = 0; k < n_tv; ++k) w[tverts[k]] -= tacc[k];
        }
        for (std::uint32_t s : ws_->tail_ordered) fwd_h(s, tmp, kAbsent32, nullptr, nullptr);

        const double* inv_d = inv_diag_.data();
        for (std::size_t i = 0; i < n; ++i) {
            const double d = inv_d[i];
            w[i] = std::complex<double>{w[i].real() * d, w[i].imag() * d};
        }

        for (std::size_t ti = ws_->tail_ordered.size(); ti-- > 0;) bwd_h(ws_->tail_ordered[ti], tmp);
        ws_->pool->run(act, [&](std::size_t tid, std::size_t n_act) {
            auto* tbuf = ws_->scratch[tid].solve_c.data();
            for (std::size_t bi = tid; bi < nb; bi += n_act) {
                const auto& b = sym.leaf_buckets[bi];
                for (std::uint32_t s = b.end; s-- > b.begin;) bwd_h(s, tbuf);
            }
        });
    }

    std::complex<double>* out = out_old.data();
    for (std::size_t i = 0; i < n; ++i) out[perm[i]] = w[i];
}

// =============================================================================
// Block2x2Cholesky (real 2x2-block symmetric L D L^T via BLAS-3 AVX2+FMA)
// =============================================================================

Block2x2Cholesky::Block2x2Cholesky() = default;
Block2x2Cholesky::~Block2x2Cholesky() = default;
Block2x2Cholesky::Block2x2Cholesky(Block2x2Cholesky&&) noexcept = default;
Block2x2Cholesky& Block2x2Cholesky::operator=(Block2x2Cholesky&&) noexcept = default;

void Block2x2Cholesky::prepare(const SymbolicCholesky& sym, ScopedPool* ext_pool, bool zero_now) {
    sym_ = &sym;
    l_size_ = sym.entry_count;
    if (l_size_ > l_cap_) {
        l_vals_ = std::make_unique_for_overwrite<Mat2[]>(l_size_);
        l_cap_ = l_size_;
    }
    diag_.resize(sym.n);
    inv_diag_.resize(sym.n);
    work_.resize(sym.n);
    std::size_t max_m = 0;
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        max_m = std::max(max_m, sym.row_ptr[s + 1] - sym.row_ptr[s]);
    }
    solve_tmp_.resize(max_m);
    if (!ws_) ws_ = std::make_unique<FactorWorkspace>();
    const std::size_t max_t = ext_pool ? ext_pool->size() : surface_max_threads(16);
    const std::size_t nt = (sym.leaf_buckets.empty() || max_t <= 1)
                               ? 1
                               : std::min<std::size_t>(sym.leaf_buckets.size(), max_t);
    ws_->ensure(sym, nt, ext_pool);
    if (zero_now) clear_values();
}

void Block2x2Cholesky::clear_values() {
    if (l_size_ > 0) {
        Mat2* lp = l_vals_.get();
        if (ws_ && ws_->pool && l_size_ >= 16384) {
            ws_->pool->parallel_chunks(l_size_, 8192, [&](std::size_t, std::size_t, std::size_t beg, std::size_t end) {
                std::memset(lp + beg, 0, (end - beg) * sizeof(Mat2));
            });
        } else {
            std::memset(lp, 0, l_size_ * sizeof(Mat2));
        }
    }
    std::fill(diag_.begin(), diag_.end(), std::array<double, 3>{});
    std::fill(inv_diag_.begin(), inv_diag_.end(), std::array<double, 3>{});
}

std::size_t Block2x2Cholesky::slot_index(std::size_t old_i, std::size_t old_j) const noexcept {
    const std::uint32_t* ip = sym_->inv_perm.data();
    const std::uint32_t ni = ip[old_i];
    const std::uint32_t nj = ip[old_j];
    const std::uint32_t row = std::max(ni, nj);
    const std::uint32_t col = std::min(ni, nj);
    return sym_->lower_slot(row, col);
}

void Block2x2Cholesky::add_diagonal_shift(double shift) noexcept {
    if (!sym_) return;
    const SymbolicCholesky& sym = *sym_;
    const std::uint32_t* ss = sym.sup_start.data();
    const std::size_t* rp = sym.row_ptr.data();
    const std::size_t* po = sym.panel_off.data();
    Mat2* lb = l_vals_.get();
    for (std::size_t s = 0; s < sym.num_sup; ++s) {
        const std::uint32_t w = ss[s + 1] - ss[s];
        const std::size_t m = rp[s + 1] - rp[s];
        Mat2* pan = lb + po[s];
        for (std::uint32_t jc = 0; jc < w; ++jc) {
            Mat2& d = pan[static_cast<std::size_t>(jc) * m + jc];
            d.m00 += shift;
            d.m11 += shift;
        }
    }
}

bool Block2x2Cholesky::factor() {
    if (!sym_ || sym_->n == 0) return true;
    const SymbolicCholesky& sym = *sym_;
    if (!ws_) prepare(sym);

    const std::uint32_t* sup_start = sym.sup_start.data();
    const std::size_t* row_ptr = sym.row_ptr.data();
    const std::uint32_t* row_idx = sym.row_idx.data();
    const std::size_t* panel_off = sym.panel_off.data();
    const std::size_t* upd_ptr = sym.upd_ptr.data();
    const SymbolicCholesky::UpdateDesc* updates = sym.updates.data();
    Mat2* l_base = l_vals_.get();
    std::array<double, 3>* diag_p = diag_.data();
    std::array<double, 3>* inv_diag_p = inv_diag_.data();

    auto apply_blk2_update_slice = [&](const SymbolicCholesky::UpdateDesc& desc,
                                       std::uint32_t c0, std::size_t m, Mat2* pan_s,
                                       const std::uint32_t* row_map,
                                       std::size_t ip_beg, std::size_t ip_end,
                                       FactorWorkspace::ThreadScratch& sc) {
        const std::uint32_t dc0 = sup_start[desc.src_sup];
        const std::uint32_t dw = sup_start[desc.src_sup + 1] - dc0;
        const std::size_t drb = row_ptr[desc.src_sup];
        const std::size_t dm = row_ptr[desc.src_sup + 1] - drb;
        const std::uint32_t* rows_d = row_idx + drb;
        const Mat2* pan_d = l_base + panel_off[desc.src_sup];

        const std::size_t k_beg = desc.k_beg;
        const std::size_t k_end = std::min<std::size_t>(desc.k_end, ip_end);
        if (k_beg >= k_end || ip_beg >= ip_end) return;
        const std::size_t nw = k_end - k_beg;
        const std::size_t mh = ip_end - ip_beg;

        // Direct path for tiny 1x1 block update
        if (dw == 1 && nw == 1) {
            const auto [d00, d01, d11] = diag_p[dc0];
            const Mat2& lk = pan_d[k_beg];
            const double f00 = d00 * lk.m00 + d01 * lk.m01;
            const double f01 = d00 * lk.m10 + d01 * lk.m11;
            const double f10 = d01 * lk.m00 + d11 * lk.m01;
            const double f11 = d01 * lk.m10 + d11 * lk.m11;
            Mat2* dst_col = pan_s + static_cast<std::size_t>(rows_d[k_beg] - c0) * m;
            for (std::size_t ip = ip_beg; ip < ip_end; ++ip) {
                const Mat2& li = pan_d[ip];
                Mat2& out = dst_col[row_map[rows_d[ip]]];
                out.m00 -= li.m00 * f00 + li.m01 * f10;
                out.m01 -= li.m00 * f01 + li.m01 * f11;
                out.m10 -= li.m10 * f00 + li.m11 * f10;
                out.m11 -= li.m10 * f01 + li.m11 * f11;
            }
            return;
        }

        // Pack B_real of shape (2*dw) x (2*nw), column-major:
        // col 2*p+0 at rows (2*kc+0, 2*kc+1) = (f00, f10)
        // col 2*p+1 at rows (2*kc+0, 2*kc+1) = (f01, f11)
        const std::size_t K2 = 2 * static_cast<std::size_t>(dw);
        const std::size_t N2 = 2 * nw;
        if (sc.b_pack.size() < K2 * N2) sc.b_pack.resize(K2 * N2);
        if (sc.tcols.size() < nw) sc.tcols.resize(nw);
        double* B = sc.b_pack.data();
        std::uint32_t* tcols = sc.tcols.data();
        for (std::size_t p = 0; p < nw; ++p) {
            tcols[p] = rows_d[k_beg + p] - c0;
            const std::size_t kp = k_beg + p;
            double* b0 = B + (2 * p) * K2;
            double* b1 = B + (2 * p + 1) * K2;
            for (std::uint32_t kc = 0; kc < dw; ++kc) {
                const auto [d00, d01, d11] = diag_p[dc0 + kc];
                const Mat2& lk = pan_d[static_cast<std::size_t>(kc) * dm + kp];
                b0[2 * kc] = d00 * lk.m00 + d01 * lk.m01;
                b0[2 * kc + 1] = d01 * lk.m00 + d11 * lk.m01;
                b1[2 * kc] = d00 * lk.m10 + d01 * lk.m11;
                b1[2 * kc + 1] = d01 * lk.m10 + d11 * lk.m11;
            }
        }

        constexpr std::size_t kMB = 32; // 32 Mat2 rows = 64 real rows -> fits in L1 cache!
        const std::size_t tile_mb = std::min(mh, kMB);
        const std::size_t tile_m2 = 2 * tile_mb;
        if (sc.a_pack.size() < tile_m2 * K2) sc.a_pack.resize(tile_m2 * K2);
        if (sc.c_tile.size() < tile_m2 * N2) sc.c_tile.resize(tile_m2 * N2);
        if (sc.dst_rows.size() < tile_mb) sc.dst_rows.resize(tile_mb);
        double* A = sc.a_pack.data();
        double* C = sc.c_tile.data();
        std::uint32_t* dst_rows = sc.dst_rows.data();

        for (std::size_t off = 0; off < mh; off += kMB) {
            const std::size_t cur_mb = std::min(kMB, mh - off);
            const std::size_t M2 = 2 * cur_mb;
            const std::size_t cur_ip = ip_beg + off;
            // Unpack A strip: (2*cur_mb) x (2*dw) column-major
            for (std::uint32_t kc = 0; kc < dw; ++kc) {
                const Mat2* dcol = pan_d + static_cast<std::size_t>(kc) * dm + cur_ip;
                double* a0 = A + (2 * static_cast<std::size_t>(kc)) * M2;
                double* a1 = A + (2 * static_cast<std::size_t>(kc) + 1) * M2;
                for (std::size_t i = 0; i < cur_mb; ++i) {
                    const Mat2& li = dcol[i];
                    a0[2 * i] = li.m00;
                    a0[2 * i + 1] = li.m10;
                    a1[2 * i] = li.m01;
                    a1[2 * i + 1] = li.m11;
                }
            }
            dgemm_nn(M2, N2, K2, A, M2, B, K2, C, M2);
            for (std::size_t i = 0; i < cur_mb; ++i) dst_rows[i] = row_map[rows_d[cur_ip + i]];
            for (std::size_t p = 0; p < nw; ++p) {
                const std::size_t kp = k_beg + p;
                const std::size_t i0 = (kp > cur_ip) ? (kp - cur_ip) : 0;
                Mat2* dst_col = pan_s + static_cast<std::size_t>(tcols[p]) * m;
                const double* c0p = C + (2 * p) * M2;
                const double* c1p = C + (2 * p + 1) * M2;
                for (std::size_t i = i0; i < cur_mb; ++i) {
                    Mat2& out = dst_col[dst_rows[i]];
                    out.m00 -= c0p[2 * i];
                    out.m10 -= c0p[2 * i + 1];
                    out.m01 -= c1p[2 * i];
                    out.m11 -= c1p[2 * i + 1];
                }
            }
        }
    };

    auto factor_panel = [&](std::size_t s, FactorWorkspace::ThreadScratch& sc) -> bool {
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t w = sup_start[s + 1] - c0;
        const std::size_t m = row_ptr[s + 1] - row_ptr[s];
        Mat2* pan_s = l_base + panel_off[s];

        constexpr std::uint32_t kNB = 4; // 4 Mat2 cols = 8 real cols
        for (std::uint32_t jb = 0; jb < w; jb += kNB) {
            const std::uint32_t nb = std::min<std::uint32_t>(kNB, w - jb);
            for (std::uint32_t j = jb; j < jb + nb; ++j) {
                Mat2* col_j = pan_s + static_cast<std::size_t>(j) * m;
                for (std::uint32_t k = jb; k < j; ++k) {
                    const Mat2* col_k = pan_s + static_cast<std::size_t>(k) * m;
                    const auto [d00, d01, d11] = diag_p[c0 + k];
                    const Mat2& lk = col_k[j];
                    const double f00 = d00 * lk.m00 + d01 * lk.m01;
                    const double f01 = d00 * lk.m10 + d01 * lk.m11;
                    const double f10 = d01 * lk.m00 + d11 * lk.m01;
                    const double f11 = d01 * lk.m10 + d11 * lk.m11;
                    for (std::size_t ic = j; ic < m; ++ic) {
                        const Mat2& li = col_k[ic];
                        Mat2& out = col_j[ic];
                        out.m00 -= li.m00 * f00 + li.m01 * f10;
                        out.m01 -= li.m00 * f01 + li.m01 * f11;
                        out.m10 -= li.m10 * f00 + li.m11 * f10;
                        out.m11 -= li.m10 * f01 + li.m11 * f11;
                    }
                }
                const Mat2& piv = col_j[j];
                const double p00 = piv.m00;
                const double p11 = piv.m11;
                const double p01 = 0.5 * (piv.m01 + piv.m10);
                const double det = p00 * p11 - p01 * p01;
                if (!(p00 > 0.0 && det > 0.0 && std::isfinite(det))) return false;
                const double inv00 = p11 / det;
                const double inv01 = -p01 / det;
                const double inv11 = p00 / det;
                if (!(std::isfinite(inv00) && std::isfinite(inv01) && std::isfinite(inv11))) return false;
                diag_p[c0 + j] = {p00, p01, p11};
                inv_diag_p[c0 + j] = {inv00, inv01, inv11};
                col_j[j] = Mat2{1.0, 0.0, 0.0, 1.0};
                for (std::size_t ic = j + 1; ic < m; ++ic) {
                    const Mat2& a = col_j[ic];
                    col_j[ic] = Mat2{
                        a.m00 * inv00 + a.m01 * inv01,
                        a.m00 * inv01 + a.m01 * inv11,
                        a.m10 * inv00 + a.m11 * inv01,
                        a.m10 * inv01 + a.m11 * inv11};
                }
            }
            const std::uint32_t j_rem = jb + nb;
            if (j_rem < w) {
                const std::size_t rem_w = w - j_rem;
                const std::size_t rem_m = m - j_rem;
                const std::size_t K2 = 2 * static_cast<std::size_t>(nb);
                const std::size_t N2 = 2 * rem_w;
                const std::size_t M2 = 2 * rem_m;
                if (sc.a_pack.size() < M2 * K2) sc.a_pack.resize(M2 * K2);
                if (sc.b_pack.size() < K2 * N2) sc.b_pack.resize(K2 * N2);
                if (sc.c_tile.size() < M2 * N2) sc.c_tile.resize(M2 * N2);
                double* A = sc.a_pack.data();
                double* B = sc.b_pack.data();
                double* C = sc.c_tile.data();
                for (std::uint32_t k = 0; k < nb; ++k) {
                    const Mat2* ck = pan_s + static_cast<std::size_t>(jb + k) * m + j_rem;
                    double* a0 = A + (2 * static_cast<std::size_t>(k)) * M2;
                    double* a1 = A + (2 * static_cast<std::size_t>(k) + 1) * M2;
                    for (std::size_t i = 0; i < rem_m; ++i) {
                        const Mat2& li = ck[i];
                        a0[2 * i] = li.m00;
                        a0[2 * i + 1] = li.m10;
                        a1[2 * i] = li.m01;
                        a1[2 * i + 1] = li.m11;
                    }
                }
                for (std::size_t p = 0; p < rem_w; ++p) {
                    double* b0 = B + (2 * p) * K2;
                    double* b1 = B + (2 * p + 1) * K2;
                    for (std::uint32_t k = 0; k < nb; ++k) {
                        const auto [d00, d01, d11] = diag_p[c0 + jb + k];
                        const Mat2& lk = pan_s[static_cast<std::size_t>(jb + k) * m + (j_rem + p)];
                        b0[2 * k] = d00 * lk.m00 + d01 * lk.m01;
                        b0[2 * k + 1] = d01 * lk.m00 + d11 * lk.m01;
                        b1[2 * k] = d00 * lk.m10 + d01 * lk.m11;
                        b1[2 * k + 1] = d01 * lk.m10 + d11 * lk.m11;
                    }
                }
                dgemm_nn(M2, N2, K2, A, M2, B, K2, C, M2);
                for (std::size_t p = 0; p < rem_w; ++p) {
                    Mat2* dst_col = pan_s + static_cast<std::size_t>(j_rem + p) * m;
                    const double* c0p = C + (2 * p) * M2;
                    const double* c1p = C + (2 * p + 1) * M2;
                    for (std::size_t i = p; i < rem_m; ++i) {
                        Mat2& out = dst_col[j_rem + i];
                        out.m00 -= c0p[2 * i];
                        out.m10 -= c0p[2 * i + 1];
                        out.m01 -= c1p[2 * i];
                        out.m11 -= c1p[2 * i + 1];
                    }
                }
            }
        }
        return true;
    };

    auto factor_one = [&](std::size_t s, std::size_t tid) -> bool {
        auto& sc = ws_->scratch[tid];
        std::uint32_t* row_map = sc.row_map.data();
        const std::uint32_t c0 = sup_start[s];
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = row_idx + rb;
        Mat2* pan_s = l_base + panel_off[s];

        const std::size_t ub = upd_ptr[s];
        const std::size_t ue = upd_ptr[s + 1];
        if (ub < ue) {
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = static_cast<std::uint32_t>(r);
            for (std::size_t u = ub; u < ue; ++u) {
                const auto& desc = updates[u];
                const std::size_t dm = row_ptr[desc.src_sup + 1] - row_ptr[desc.src_sup];
                apply_blk2_update_slice(desc, c0, m, pan_s, row_map, desc.k_beg, dm, sc);
            }
            for (std::size_t r = 0; r < m; ++r) row_map[rows_s[r]] = kAbsent32;
        }
        return factor_panel(s, sc);
    };

    auto factor_one_parallel = [&](std::size_t s) -> bool {
        const std::size_t ub = upd_ptr[s];
        const std::size_t ue = upd_ptr[s + 1];
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::size_t nt = ws_->max_threads;
        if (nt <= 1 || !ws_->pool || m < 32 || (ue - ub) < 2) {
            return factor_one(s, 0);
        }
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t* rows_s = row_idx + rb;
        Mat2* pan_s = l_base + panel_off[s];
        std::uint32_t* smap = ws_->shared_row_map.data();
        for (std::size_t r = 0; r < m; ++r) smap[rows_s[r]] = static_cast<std::uint32_t>(r);

        const std::size_t act = std::min<std::size_t>(nt, std::max<std::size_t>(1, m / 16));
        ws_->pool->run(act, [&](std::size_t tid, std::size_t n_act) {
            const std::size_t r_beg = (m * tid) / n_act;
            const std::size_t r_end = (m * (tid + 1)) / n_act;
            if (r_beg >= r_end) return;
            const std::uint32_t min_row = rows_s[r_beg];
            const std::uint32_t max_row_excl = (r_end < m) ? rows_s[r_end] : kAbsent32;
            auto& sc = ws_->scratch[tid];
            for (std::size_t u = ub; u < ue; ++u) {
                const auto& desc = updates[u];
                const std::size_t drb = row_ptr[desc.src_sup];
                const std::size_t dm = row_ptr[desc.src_sup + 1] - drb;
                const std::uint32_t* rows_d = row_idx + drb;
                const std::uint32_t* lo = std::lower_bound(rows_d + desc.k_beg, rows_d + dm, min_row);
                const std::size_t ip_beg = static_cast<std::size_t>(lo - rows_d);
                if (ip_beg >= dm) continue;
                const std::size_t ip_end =
                    (r_end == m)
                        ? dm
                        : static_cast<std::size_t>(
                              std::lower_bound(lo, rows_d + dm, max_row_excl) - rows_d);
                if (ip_beg < ip_end) {
                    apply_blk2_update_slice(desc, c0, m, pan_s, smap, ip_beg, ip_end, sc);
                }
            }
        });
        for (std::size_t r = 0; r < m; ++r) smap[rows_s[r]] = kAbsent32;
        return factor_panel(s, ws_->scratch[0]);
    };

    return run_symbolic_schedule(sym, *ws_, factor_one, factor_one_parallel);
}

void Block2x2Cholesky::solve_into(std::span<const std::array<double, 2>> rhs_old,
                                  std::span<std::array<double, 2>> out_old) const {
    if (!sym_ || sym_->n == 0) return;
    const SymbolicCholesky& sym = *sym_;
    const std::size_t n = sym.n;
    const std::uint32_t* perm = sym.perm.data();
    const std::array<double, 2>* rhs = rhs_old.data();
    std::array<double, 2>* w = work_.data();
    std::array<double, 2>* tmp = solve_tmp_.data();
    for (std::size_t i = 0; i < n; ++i) w[i] = rhs[perm[i]];

    const std::uint32_t* sup_start = sym.sup_start.data();
    const std::size_t* row_ptr = sym.row_ptr.data();
    const std::uint32_t* row_idx = sym.row_idx.data();
    const std::size_t* panel_off = sym.panel_off.data();
    const Mat2* l_base = l_vals_.get();

    auto fwd_b = [&](std::size_t s, std::array<double, 2>* tbuf, std::uint32_t local_end,
                     const std::uint32_t* tv_id, std::array<double, 2>* tacc) {
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t sw = sup_start[s + 1] - c0;
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = row_idx + rb;
        const Mat2* pan_s = l_base + panel_off[s];

        for (std::uint32_t jc = 0; jc < sw; ++jc) {
            const double x0 = w[c0 + jc][0], x1 = w[c0 + jc][1];
            const Mat2* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            for (std::uint32_t ic = jc + 1; ic < sw; ++ic) {
                const Mat2& lv = col_j[ic];
                w[c0 + ic][0] -= lv.m00 * x0 + lv.m01 * x1;
                w[c0 + ic][1] -= lv.m10 * x0 + lv.m11 * x1;
            }
        }
        const std::size_t off_m = m - sw;
        if (off_m > 0) {
            std::memset(tbuf, 0, off_m * sizeof(std::array<double, 2>));
#if WF_HAVE_X86_SIMD
            const bool use_avx = cpu_has_avx2_fma();
#endif
            for (std::uint32_t jc = 0; jc < sw; ++jc) {
                const double x0 = w[c0 + jc][0], x1 = w[c0 + jc][1];
                const Mat2* col_j = pan_s + static_cast<std::size_t>(jc) * m + sw;
#if WF_HAVE_X86_SIMD
                if (use_avx) { axpy_blk2_avx2(off_m, x0, x1, col_j, tbuf); continue; }
#endif
                for (std::size_t i = 0; i < off_m; ++i) {
                    const Mat2& lv = col_j[i];
                    tbuf[i][0] += lv.m00 * x0 + lv.m01 * x1;
                    tbuf[i][1] += lv.m10 * x0 + lv.m11 * x1;
                }
            }
            const std::uint32_t* orows = rows_s + sw;
            if (!tacc) {
                for (std::size_t i = 0; i < off_m; ++i) {
                    auto& dst = w[orows[i]];
                    dst[0] -= tbuf[i][0];
                    dst[1] -= tbuf[i][1];
                }
            } else {
                for (std::size_t i = 0; i < off_m; ++i) {
                    const std::uint32_t r = orows[i];
                    if (r < local_end) {
                        auto& dst = w[r];
                        dst[0] -= tbuf[i][0];
                        dst[1] -= tbuf[i][1];
                    } else {
                        auto& dst = tacc[tv_id[r]];
                        dst[0] += tbuf[i][0];
                        dst[1] += tbuf[i][1];
                    }
                }
            }
        }
    };

    auto bwd_b = [&](std::size_t s, std::array<double, 2>* tbuf) {
        const std::uint32_t c0 = sup_start[s];
        const std::uint32_t sw = sup_start[s + 1] - c0;
        const std::size_t rb = row_ptr[s];
        const std::size_t m = row_ptr[s + 1] - rb;
        const std::uint32_t* rows_s = row_idx + rb;
        const Mat2* pan_s = l_base + panel_off[s];

        const std::size_t off_m = m - sw;
        if (off_m > 0) {
            const std::uint32_t* orows = rows_s + sw;
            for (std::size_t i = 0; i < off_m; ++i) tbuf[i] = w[orows[i]];
#if WF_HAVE_X86_SIMD
            const bool use_avx = cpu_has_avx2_fma();
#endif
            for (std::uint32_t jc = 0; jc < sw; ++jc) {
                const Mat2* col_j = pan_s + static_cast<std::size_t>(jc) * m + sw;
                double x0 = 0.0, x1 = 0.0;
#if WF_HAVE_X86_SIMD
                if (use_avx) { dot_blk2_t_avx2(off_m, col_j, tbuf, x0, x1); }
                else
#endif
                {
                    for (std::size_t i = 0; i < off_m; ++i) {
                        const Mat2& lv = col_j[i];
                        const double y0 = tbuf[i][0], y1 = tbuf[i][1];
                        x0 += lv.m00 * y0 + lv.m10 * y1;
                        x1 += lv.m01 * y0 + lv.m11 * y1;
                    }
                }
                w[c0 + jc][0] -= x0;
                w[c0 + jc][1] -= x1;
            }
        }
        for (std::uint32_t jc = sw; jc-- > 0;) {
            const Mat2* col_j = pan_s + static_cast<std::size_t>(jc) * m;
            double x0 = w[c0 + jc][0], x1 = w[c0 + jc][1];
            for (std::uint32_t ic = jc + 1; ic < sw; ++ic) {
                const Mat2& lv = col_j[ic];
                const double y0 = w[c0 + ic][0], y1 = w[c0 + ic][1];
                x0 -= lv.m00 * y0 + lv.m10 * y1;
                x1 -= lv.m01 * y0 + lv.m11 * y1;
            }
            w[c0 + jc] = {x0, x1};
        }
    };

    const bool use_par = (ws_ && ws_->pool && !sym.leaf_buckets.empty() && n >= 2048);
    if (!use_par) {
        for (std::size_t s = 0; s < sym.num_sup; ++s) fwd_b(s, tmp, kAbsent32, nullptr, nullptr);
        const std::array<double, 3>* inv_d = inv_diag_.data();
        for (std::size_t i = 0; i < n; ++i) {
            const auto [i00, i01, i11] = inv_d[i];
            const double y0 = w[i][0], y1 = w[i][1];
            w[i] = {i00 * y0 + i01 * y1, i01 * y0 + i11 * y1};
        }
        for (std::size_t s = sym.num_sup; s-- > 0;) bwd_b(s, tmp);
    } else {
        const std::size_t nb = sym.leaf_buckets.size();
        const std::size_t act = std::min<std::size_t>(nb, ws_->max_threads);
        const std::size_t n_tv = ws_->tail_verts.size();
        const std::uint32_t* tv_id = ws_->tail_vert_id.data();
        for (std::size_t t = 0; t < act; ++t) {
            if (ws_->scratch[t].solve_b.size() < ws_->max_m) ws_->scratch[t].solve_b.resize(ws_->max_m);
            ws_->scratch[t].tail_b.assign(n_tv, {0.0, 0.0});
        }
        ws_->pool->run(act, [&](std::size_t tid, std::size_t n_act) {
            auto* tbuf = ws_->scratch[tid].solve_b.data();
            auto* tacc = ws_->scratch[tid].tail_b.data();
            for (std::size_t bi = tid; bi < nb; bi += n_act) {
                const auto& b = sym.leaf_buckets[bi];
                const std::uint32_t vend = sup_start[b.end];
                for (std::uint32_t s = b.begin; s < b.end; ++s) fwd_b(s, tbuf, vend, tv_id, tacc);
            }
        });
        const std::uint32_t* tverts = ws_->tail_verts.data();
        for (std::size_t t = 0; t < act; ++t) {
            const auto* tacc = ws_->scratch[t].tail_b.data();
            for (std::size_t k = 0; k < n_tv; ++k) {
                auto& dst = w[tverts[k]];
                dst[0] -= tacc[k][0];
                dst[1] -= tacc[k][1];
            }
        }
        for (std::uint32_t s : ws_->tail_ordered) fwd_b(s, tmp, kAbsent32, nullptr, nullptr);

        const std::array<double, 3>* inv_d = inv_diag_.data();
        for (std::size_t i = 0; i < n; ++i) {
            const auto [i00, i01, i11] = inv_d[i];
            const double y0 = w[i][0], y1 = w[i][1];
            w[i] = {i00 * y0 + i01 * y1, i01 * y0 + i11 * y1};
        }

        for (std::size_t ti = ws_->tail_ordered.size(); ti-- > 0;) bwd_b(ws_->tail_ordered[ti], tmp);
        ws_->pool->run(act, [&](std::size_t tid, std::size_t n_act) {
            auto* tbuf = ws_->scratch[tid].solve_b.data();
            for (std::size_t bi = tid; bi < nb; bi += n_act) {
                const auto& b = sym.leaf_buckets[bi];
                for (std::uint32_t s = b.end; s-- > b.begin;) bwd_b(s, tbuf);
            }
        });
    }

    std::array<double, 2>* out = out_old.data();
    for (std::size_t i = 0; i < n; ++i) out[perm[i]] = w[i];
}

} // namespace wf::flow::detail
