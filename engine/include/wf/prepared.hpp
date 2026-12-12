#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace wf {
using Vector = std::vector<double>;

struct Term {
    std::size_t index;
    double coefficient;
};

struct Row {
    double weight, target;
    std::vector<Term> terms;
};

struct State {
    std::size_t iterations;
    Vector field, residual, direction;
};

struct Report {
    double residual_norm, relative_residual, energy;
    bool converged;
};

// One immutable, fully materialized, explicit-gauge WFROWS1 problem.
class Problem {
public:
    static Problem parse(std::string_view text);
    std::string canonical() const;
    std::size_t nodes() const { return diagonal_.size(); }
    std::size_t rows() const { return rows_.size(); }
    void partition(std::size_t width);
    std::size_t block_size() const { return block_size_; }
    std::size_t blocks() const { return incidence_.size(); }
    State initial() const;
    Report verify(const State& s) const;
    State advance(State s, std::size_t budget) const;

private:
    Problem() = default;
    std::array<std::size_t, 3> shape_{};
    std::vector<bool> fixed_;
    Vector anchors_, diagonal_;
    std::vector<Row> rows_;
    std::size_t block_size_ = 0;
    std::vector<std::vector<std::size_t>> incidence_;
    void correct_block(Vector& field, std::size_t block) const;
    long double energy_delta(const Vector& field, const Vector& old, std::size_t block) const;
    double scale_ = 1;
    Vector evaluate(const Vector& x, bool homogeneous, double* energy = nullptr) const;
    Vector precondition(const Vector& r) const;
};

inline constexpr std::size_t problem_byte_limit = 24 * 1024 * 1024;
inline constexpr std::size_t iteration_limit = 1000000;
inline constexpr double tolerance = 1e-12;
}  // namespace wf
