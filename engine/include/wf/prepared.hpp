#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <ostream>
#include <span>
#include <streambuf>
#include <string>
#include <string_view>
#include <vector>

namespace wf {
using Vector = std::vector<double>;

struct Term {
    std::size_t index;
    double coefficient;
};

// One term list defines a linear observation. Its contribution is
// weight * (sum(coefficient * field[index]) - target)^2.
struct Row {
    double weight, target;
    std::vector<Term> terms;
};

struct State {
    std::size_t iterations;
    Vector field, residual, direction;
};

// Spill mode uses a private scratch file per vector. With spill=false,
// storage stays resident. Indexing never exposes pointers into the mutable
// cache. Copies allocate independent backing stores.
class PagedVector {
    struct Cache;
    std::unique_ptr<Cache> cache_;
    std::size_t count_ = 0;
    Vector resident_;
    double read(std::size_t i) const;
    void write(std::size_t i, double x);
    struct Cell {
        PagedVector& owner;
        std::size_t i;
        operator double() const { return owner.read(i); }
        void operator=(double x) const { owner.write(i, x); }
        void operator=(const Cell& other) const { owner.write(i, other); }
    };

public:
    explicit PagedVector(std::size_t n = 0, bool spill = true);
    ~PagedVector();
    PagedVector(const PagedVector& other);
    PagedVector(PagedVector&&) noexcept;
    PagedVector& operator=(PagedVector other) noexcept;
    void swap(PagedVector& other) noexcept;
    std::size_t size() const { return count_; }
    double operator[](std::size_t i) const { return read(i); }
    Cell operator[](std::size_t i) { return {*this, i}; }
    bool operator==(const PagedVector& other) const;
};

struct PagedState {
    std::size_t iterations;
    PagedVector field, residual, direction;
};

struct Report {
    double residual_norm, relative_residual, energy;
    bool converged;
};

class RowFile;
struct RowCursor;
// One immutable explicit-gauge WFROWS1 problem. Row storage is an execution choice.
class Problem {
public:
    static Problem parse(std::string_view text, bool spill = false);
    static Problem load_file(const char* path, bool spill = false);
    // Bound replay storage without raising the original WFROWS1 input limits.
    static Problem load_paged_file(const char* path, bool spill_limits);
    bool paged() const { return file_ != nullptr; }
    const std::string& digest() const { return digest_; }
    void write_canonical(std::ostream& out) const;
    std::string canonical() const;
    std::size_t nodes() const { return diagonal_.size(); }
    std::size_t rows() const;
    void use_amg();
    std::size_t amg_levels() const;
    void partition(std::size_t width, std::size_t workers = 1, std::size_t factor = 0);
    std::size_t coarse_factor() const { return factor_; }
    // Streaming traversal keeps spilled schedules on disk. Explicitly
    // requesting the full list materializes a resident copy for the caller.
    std::size_t batch_count() const;
    std::size_t batch_end(std::size_t i) const;
    const std::vector<std::size_t>& batch_ends() const;
    std::size_t block_size() const { return block_size_; }
    std::size_t blocks() const { return block_size_ ? 1 + (nodes() - 1) / block_size_ : 0; }
    // A field alone is never a solver cursor. Rebuild a fresh recurrence
    // against this problem and enforce the current anchors and operator.
    State seed(const char* path) const;
    PagedState seed_paged(const char* path) const;
    State initial() const;
    PagedState initial_paged() const;
    Report verify(const PagedState& s) const;
    PagedState advance_until(PagedState s, std::size_t budget,
                             const std::function<bool(const PagedState&)>& stop) const;
    Report verify(const State& s) const;
    State advance(State s, std::size_t budget) const;
    // Return true to stop before starting the next complete iteration or sweep.
    State advance_until(State s, std::size_t budget,
                        const std::function<bool(const State&)>& stop) const;

private:
    friend class Session;  // Rebuild a recurrence only after checking a pinned generation.
    Problem() = default;
    State from_field(Vector x) const;
    PagedState from_field(PagedVector x) const;
    struct Hierarchy;
    std::shared_ptr<const Hierarchy> amg_;
    Vector apply_amg(const Vector& residual) const;
    static Problem parse_input(std::streambuf& input, bool spill_limits, bool paged);
    std::array<std::size_t, 3> shape_{};
    std::vector<bool> fixed_;
    PagedVector anchors_, diagonal_;
    std::vector<Row> rows_;
    std::shared_ptr<RowFile> file_;
    const Row& row_at(std::size_t j, RowCursor& buffer) const;
    std::string digest_;
    std::string canonical_digest() const;
    std::size_t block_size_ = 0;
    // Resident problems keep per-block lists. A spilled problem stores
    // its compressed block index with the immutable row file instead.
    std::vector<std::vector<std::uint32_t>> incidence_;
    std::size_t incident_count(std::size_t block) const;
    std::size_t incident_row(std::size_t block, std::size_t k) const;
    std::vector<std::size_t> batch_ends_;
    std::size_t factor_ = 0, coarse_nodes_ = 0;
    struct AxisWeight {
        std::size_t left;
        double fraction;
    };
    std::array<std::vector<AxisWeight>, 3> axes_;
    std::array<std::size_t, 3> coarse_shape_{};
    std::span<const Term> transfer(std::size_t i, std::array<Term, 8>& scratch) const;
    template<class S> Report verify_state(const S& s) const;
    template<class S> S advance_state(S s, std::size_t budget,
                                      const std::function<bool(const S&)>& stop) const;
    template<class V> void correct_coarse(V& field) const;
    template<class V> void sweep(V& field) const;
    template<class V> void correct_block(V& field, std::size_t block) const;
    template<class V, class Previous>
    long double energy_delta(const V& field, const Previous& old, std::size_t block) const;
    double scale_ = 1;
    template<class V> V evaluate(const V& x, bool homogeneous, double* energy = nullptr) const;
    template<class V> V precondition(const V& r) const;
};

inline constexpr std::size_t problem_byte_limit = 24 * 1024 * 1024;
// One 256-cubed grid, up to three edge rows plus one observation per
// node. Additional stencils share the same row, term and byte ceilings.
inline constexpr std::size_t spill_nodes = 256 * 256 * 256;
inline constexpr std::size_t spill_rows = 4 * spill_nodes;
inline constexpr std::size_t spill_terms = 2 * spill_rows;
inline constexpr std::size_t spill_byte_limit = std::size_t{8704} << 20;
inline constexpr std::size_t iteration_limit = 1000000;
inline constexpr double tolerance = 1e-12;
}  // namespace wf
