#pragma once

#include <algorithm>
#include <cmath>
#include <utility>

namespace wf::slim_probe {

// Host-side Anderson Acceleration AA(5) solver and safeguard orchestrator
// shared by both CUDA implementations of wf_cuda_fibre_slim_v1 and CPU tests.
inline constexpr int kAaM = 5;

inline bool solve_small_spd(int p, const double* A, const double* b, double* x) {
    if (p <= 0 || p > kAaM) return false;
    double M[kAaM][kAaM + 1]{};
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) M[i][j] = A[i * p + j];
        M[i][p] = b[i];
    }
    for (int col = 0; col < p; ++col) {
        int piv = col;
        double best = std::abs(M[col][col]);
        for (int r = col + 1; r < p; ++r) {
            if (std::abs(M[r][col]) > best) { best = std::abs(M[r][col]); piv = r; }
        }
        if (!(best > 1e-30 && std::isfinite(best))) return false;
        if (piv != col) {
            for (int c = col; c <= p; ++c) std::swap(M[col][c], M[piv][c]);
        }
        const double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < p; ++r) {
            const double fac = M[r][col] * inv;
            for (int c = col; c <= p; ++c) M[r][c] -= fac * M[col][c];
        }
    }
    for (int i = p - 1; i >= 0; --i) {
        double sum = M[i][p];
        for (int c = i + 1; c < p; ++c) sum -= M[i][c] * x[c];
        x[i] = sum / M[i][i];
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

class FibreAnderson {
    bool has_prev_ = false;
    int p_ = 0, head_ = 0, rejects_ = 0;

public:
    static constexpr int kHistory = kAaM;
    static constexpr double kMaxL1 = 20.0;
    static constexpr int kResetRejects = 3;

    bool has_prev() const noexcept { return has_prev_; }
    int history_size() const noexcept { return p_; }
    int head() const noexcept { return head_; }
    int rejects() const noexcept { return rejects_; }
    void reset() noexcept { p_ = head_ = rejects_ = 0; has_prev_ = false; }

    template <class Ops>
    bool step(double& e_next, Ops&& ops) {
        const bool had_prev = has_prev_;
        if (had_prev) {
            ops.record_diff(head_);
            head_ = (head_ + 1) % kAaM;
            if (p_ < kAaM) ++p_;
        }
        // Save G(x_k) BEFORE any AA swap so t_prev is never contaminated with x_AA.
        ops.save_prev();
        has_prev_ = true;
        if (!had_prev || p_ < 1) return false;

        double G[kAaM * kAaM]{}, rhs_aa[kAaM]{}, gamma[kAaM]{}, tr = 0.0;
        bool ok = true;
        for (int i = 0; i < p_ && ok; ++i) {
            const int si = (head_ - p_ + i + kAaM) % kAaM;
            rhs_aa[i] = ops.dot_dg_g(si);
            if (!std::isfinite(rhs_aa[i])) ok = false;
            for (int j = i; j < p_ && ok; ++j) {
                const int sj = (head_ - p_ + j + kAaM) % kAaM;
                const double d = ops.dot_dg_dg(si, sj);
                if (!std::isfinite(d)) { ok = false; break; }
                G[i * p_ + j] = G[j * p_ + i] = d;
            }
            tr += G[i * p_ + i];
        }
        bool aa_accepted = false;
        if (ok && tr > 0.0 && std::isfinite(tr)) {
            const double reg = 1e-10 * (tr / p_) + 1e-14;
            for (int i = 0; i < p_; ++i) G[i * p_ + i] += reg;
            if (solve_small_spd(p_, G, rhs_aa, gamma)) {
                double l1 = 0.0;
                for (int i = 0; i < p_; ++i) l1 += std::abs(gamma[i]);
                if (std::isfinite(l1) && l1 <= kMaxL1) {
                    ops.begin_candidate();
                    for (int i = 0; i < p_; ++i) {
                        ops.axpy_sub_dt((head_ - p_ + i + kAaM) % kAaM, gamma[i]);
                    }
                    if (ops.candidate_flip_step() >= 1.0) {
                        double aa_sv = 0.0;
                        const double e_aa = ops.candidate_energy(aa_sv);
                        if (aa_sv > 0.0 && std::isfinite(e_aa) && e_aa < e_next) {
                            ops.accept_candidate();
                            e_next = e_aa;
                            rejects_ = 0;
                            aa_accepted = true;
                        }
                    }
                }
            }
        }
        if (!aa_accepted && ++rejects_ >= kResetRejects) reset();
        return aa_accepted;
    }
};

}  // namespace wf::slim_probe
