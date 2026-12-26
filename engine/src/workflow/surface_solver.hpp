#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace wf::flow::detail {

struct Mat2 {
    double m00;
    double m01;
    double m10;
    double m11;
};

struct FactorWorkspace;
class ScopedPool;

struct SymbolicCholesky {
    struct UpdateDesc {
        std::uint32_t src_sup = 0;
        std::uint32_t k_beg = 0;
        std::uint32_t k_end = 0;
    };

    struct BucketRange {
        std::uint32_t begin = 0;
        std::uint32_t end = 0;
    };

    std::size_t n = 0;
    std::size_t num_sup = 0;
    std::size_t entry_count = 0;

    std::vector<std::uint32_t> perm;       // perm[new] = old
    std::vector<std::uint32_t> inv_perm;   // inv_perm[old] = new
    std::vector<std::uint32_t> sup_start;  // size num_sup + 1
    std::vector<std::uint32_t> sup_of;     // size n
    std::vector<std::size_t> row_ptr;      // size num_sup + 1 -> indexes into row_idx
    std::vector<std::uint32_t> row_idx;    // row indices per supernode (first width entries are diagonal cols)
    std::vector<std::size_t> panel_off;    // size num_sup + 1 -> complex/real/block entry offsets into L values

    std::vector<std::size_t> upd_ptr;      // size num_sup + 1 -> indexes into updates
    std::vector<UpdateDesc> updates;       // sorted by src_sup for deterministic summation

    // Disjoint parallel subtree intervals followed by level-scheduled ancestor supernodes.
    std::vector<BucketRange> leaf_buckets;
    std::uint32_t tail_begin = 0;
    std::vector<std::size_t> tail_level_ptr;
    std::vector<std::uint32_t> tail_sups;

    void analyze(std::size_t num_vertices, std::span<const std::array<std::size_t, 2>> edges);

    // Compute flat slot offset in L for unordered entry (old_r, old_c) stored in lower triangle (new_row >= new_col).
    // Returns SIZE_MAX if (old_r, old_c) is upper-triangular (new_row < new_col).
    std::size_t lower_slot(std::uint32_t new_row, std::uint32_t new_col) const noexcept;
};

class RealCholesky {
public:
    RealCholesky();
    ~RealCholesky();
    RealCholesky(RealCholesky&&) noexcept;
    RealCholesky& operator=(RealCholesky&&) noexcept;
    RealCholesky(const RealCholesky&) = delete;
    RealCholesky& operator=(const RealCholesky&) = delete;

    void prepare(const SymbolicCholesky& sym, ScopedPool* ext_pool = nullptr, bool zero_now = true);
    void clear_values();
    std::size_t slot_index(std::size_t old_i, std::size_t old_j) const noexcept;
    void add_slot(std::size_t slot, double value) noexcept { l_vals_[slot] += value; }
    void set_slot(std::size_t slot, double value) noexcept { l_vals_[slot] = value; }
    void scatter_symmetric(std::size_t old_i, std::size_t old_j, double value);
    void add_diagonal(std::size_t old_i, double value);
    bool factor();
    void solve_into(std::span<const double> rhs_old, std::span<double> out_old) const;
    void solve2_into(std::span<const double> rhs0_old, std::span<const double> rhs1_old,
                     std::span<double> out0_old, std::span<double> out1_old) const;

private:
    const SymbolicCholesky* sym_ = nullptr;
    std::unique_ptr<double[]> l_vals_;
    std::size_t l_size_ = 0;
    std::size_t l_cap_ = 0;
    std::vector<double> diag_;
    std::vector<double> inv_diag_;
    mutable std::vector<double> work0_;
    mutable std::vector<double> work1_;
    mutable std::vector<double> solve_tmp0_;
    mutable std::vector<double> solve_tmp1_;
    std::unique_ptr<FactorWorkspace> ws_;
};

class HermitianCholesky {
public:
    HermitianCholesky();
    ~HermitianCholesky();
    HermitianCholesky(HermitianCholesky&&) noexcept;
    HermitianCholesky& operator=(HermitianCholesky&&) noexcept;
    HermitianCholesky(const HermitianCholesky&) = delete;
    HermitianCholesky& operator=(const HermitianCholesky&) = delete;

    void prepare(const SymbolicCholesky& sym, ScopedPool* ext_pool = nullptr, bool zero_now = true);
    void clear_values();
    void set_slot(std::size_t slot, std::complex<double> value) noexcept {
        l_data()[slot] = value;
    }
    void scatter_hermitian(std::size_t old_i, std::size_t old_j, std::complex<double> value);
    void add_diagonal(std::size_t old_i, double value);
    bool factor();
    void solve_into(std::span<const std::complex<double>> rhs_old,
                    std::span<std::complex<double>> out_old) const;

private:
    std::complex<double>* l_data() noexcept {
        return reinterpret_cast<std::complex<double>*>(l_raw_.get());
    }
    const std::complex<double>* l_data() const noexcept {
        return reinterpret_cast<const std::complex<double>*>(l_raw_.get());
    }

    const SymbolicCholesky* sym_ = nullptr;
    std::unique_ptr<double[]> l_raw_;
    std::size_t l_size_ = 0;
    std::size_t l_cap_ = 0;
    std::vector<double> diag_;
    std::vector<double> inv_diag_;
    mutable std::vector<std::complex<double>> work_;
    mutable std::vector<std::complex<double>> solve_tmp_;
    std::unique_ptr<FactorWorkspace> ws_;
};

class Block2x2Cholesky {
public:
    Block2x2Cholesky();
    ~Block2x2Cholesky();
    Block2x2Cholesky(Block2x2Cholesky&&) noexcept;
    Block2x2Cholesky& operator=(Block2x2Cholesky&&) noexcept;
    Block2x2Cholesky(const Block2x2Cholesky&) = delete;
    Block2x2Cholesky& operator=(const Block2x2Cholesky&) = delete;

    void prepare(const SymbolicCholesky& sym, ScopedPool* ext_pool = nullptr, bool zero_now = true);
    void clear_values();
    std::size_t slot_index(std::size_t old_i, std::size_t old_j) const noexcept;
    void scatter_symmetric_2x2(std::size_t slot, double b00, double b01, double b11) noexcept {
        Mat2& m = l_vals_[slot];
        m.m00 += b00;
        m.m01 += b01;
        m.m10 += b01;
        m.m11 += b11;
    }
    void set_symmetric_2x2(std::size_t slot, double b00, double b01, double b11) noexcept {
        Mat2& m = l_vals_[slot];
        m.m00 = b00;
        m.m01 = b01;
        m.m10 = b01;
        m.m11 = b11;
    }
    void add_diagonal_shift(double shift) noexcept;
    bool factor();
    void solve_into(std::span<const std::array<double, 2>> rhs_old,
                    std::span<std::array<double, 2>> out_old) const;

private:
    const SymbolicCholesky* sym_ = nullptr;
    std::unique_ptr<Mat2[]> l_vals_;
    std::size_t l_size_ = 0;
    std::size_t l_cap_ = 0;
    std::vector<std::array<double, 3>> diag_;     // [p00, p01, p11] of 2x2 symmetric SPD D_k
    std::vector<std::array<double, 3>> inv_diag_; // [inv00, inv01, inv11] of 2x2 symmetric SPD D_k^{-1}
    mutable std::vector<std::array<double, 2>> work_;
    mutable std::vector<std::array<double, 2>> solve_tmp_;
    std::unique_ptr<FactorWorkspace> ws_;
};

} // namespace wf::flow::detail
