#include "wf/prepared.hpp"

#include <algorithm>
#include <cmath>
#include <charconv>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace wf {
namespace {
constexpr std::size_t max_nodes = 65536;
constexpr std::size_t max_rows = 131072;
constexpr std::size_t max_terms = 262144;
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);

void require(bool valid, const char* detail) {
    if (!valid) throw std::invalid_argument(detail);
}

double checked(double x) {
    if (!std::isfinite(x)) throw std::overflow_error("nonfinite arithmetic");
    if (std::fpclassify(x) == FP_SUBNORMAL) throw std::underflow_error("subnormal arithmetic");
    return x;
}

// A zero rounded flux can look identical to an exactly satisfied equation.
// Reject underflow even when both operands are normal.
double multiply(double a, double b) {
    const double result = checked(a * b);
    if (result == 0 && a != 0 && b != 0) throw std::underflow_error("product underflow");
    return result;
}

double divide(double a, double b) {
    const double result = checked(a / b);
    if (result == 0 && a != 0) throw std::underflow_error("quotient underflow");
    return result;
}

double norm(const Vector& v) {
    double result = 0;
    for (double x : v) result = std::hypot(result, x);
    return checked(result);
}

double dot(const Vector& a, const Vector& b) {
    double result = 0;
    for (std::size_t i = 0; i < a.size(); ++i) result = checked(result + multiply(a[i], b[i]));
    return checked(result);
}
}  // namespace

Problem Problem::parse(std::string_view text) {
    require(text.size() <= problem_byte_limit, "oversized problem");
    constexpr std::string_view whitespace = " \t\r\n\f\v";
    auto token = [&]() {
        auto first = text.find_first_not_of(whitespace);
        require(first != std::string_view::npos, "unexpected end of problem");
        text.remove_prefix(first);
        const auto word = text.substr(0, text.find_first_of(whitespace));
        require(word.size() <= 128, "oversized token");
        text.remove_prefix(word.size());
        return word;
    };
    auto parse_value = [&](auto& value) {
        const auto word = token();
        const auto end = word.data() + word.size();
        const auto [ptr, ec] = std::from_chars(word.data(), end, value);
        require(ec == std::errc{} && ptr == end, "invalid or out-of-range number");
    };
    auto count = [&](std::size_t limit) {
        std::size_t n;
        parse_value(n);
        require(n <= limit, "invalid count or index");
        return n;
    };
    auto number = [&]() {
        double x;
        parse_value(x);
        return checked(x);
    };

    Problem p;
    require(token() == "WFROWS1", "expected WFROWS1");
    std::size_t n = 1;
    for (auto& axis : p.shape_) {
        axis = count(max_nodes / n);
        require(axis != 0, "empty domain");
        n *= axis;
    }
    const auto anchor_count = count(n);
    const auto row_count = count(max_rows);
    p.fixed_.resize(n);
    p.anchors_.resize(n);
    p.diagonal_.resize(n);
    for (std::size_t a = 0; a < anchor_count; ++a) {
        const auto i = count(n - 1);
        require(!p.fixed_[i], "duplicate anchor");
        p.fixed_[i] = true;
        p.anchors_[i] = number();
    }

    std::vector<std::size_t> seen(n, row_count);
    std::size_t remaining = max_terms;
    for (std::size_t j = 0; j < row_count; ++j) {
        Row row{number(), number(), {}};
        require(row.weight > 0, "nonpositive weight");
        const auto width = count(std::min(n, remaining));
        require(width > 0, "empty row");
        remaining -= width;
        row.terms.reserve(width);
        for (std::size_t k = 0; k < width; ++k) {
            const auto i = count(n - 1);
            const auto c = number();
            require(c != 0 && seen[i] != j, "zero or duplicate coefficient");
            seen[i] = j;
            row.terms.push_back({i, c});
            p.diagonal_[i] = checked(p.diagonal_[i] + multiply(multiply(row.weight, c), c));
        }
        p.rows_.push_back(std::move(row));
    }
    require(text.find_first_not_of(whitespace) == std::string_view::npos, "trailing input");
    for (std::size_t i = 0; i < n; ++i) {
        require(p.fixed_[i] || p.diagonal_[i] > 0, "unconstrained node");
    }
    p.scale_ = norm(p.evaluate(p.anchors_, false));
    if (p.scale_ == 0) p.scale_ = 1;
    return p;
}

std::string Problem::canonical() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << "WFROWS1";
    for (auto axis : shape_) out << ' ' << axis;
    out << ' ' << std::count(fixed_.begin(), fixed_.end(), true) << ' ' << rows() << '\n';
    for (std::size_t i = 0; i < nodes(); ++i) {
        if (fixed_[i]) out << i << ' ' << anchors_[i] << '\n';
    }
    for (const auto& row : rows_) {
        out << row.weight << ' ' << row.target << ' ' << row.terms.size();
        for (auto [i, c] : row.terms) out << ' ' << i << ' ' << c;
        out << '\n';
    }
    return out.str();
}

// Full field (including anchors) -> free residual, or free direction -> A^T W A p.
Vector Problem::evaluate(const Vector& x, bool homogeneous, double* energy) const {
    Vector result(nodes());
    double total = 0;
    long double block_total = 0;
    for (const auto& row : rows_) {
        double product = 0;
        for (auto [i, c] : row.terms) product = checked(product + multiply(c, x[i]));
        const double delta = checked(homogeneous ? product : row.target - product);
        const double flux = multiply(row.weight, delta);
        if (energy && block_size_) {
            long double error = -static_cast<long double>(row.target);
            for (auto [i, c] : row.terms) error += c * static_cast<long double>(x[i]);
            const auto contribution = row.weight * error * error;
            if (error != 0 && checked(static_cast<double>(contribution)) == 0)
                throw std::underflow_error("energy underflow");
            block_total += contribution;
        } else if (energy) {
            total = checked(total + multiply(flux, delta));
        }
        for (auto [i, c] : row.terms) {
            if (!fixed_[i]) result[i] = checked(result[i] + multiply(c, flux));
        }
    }
    if (energy) *energy = block_size_ ? checked(static_cast<double>(block_total)) : total;
    return result;
}

Vector Problem::precondition(const Vector& r) const {
    Vector z(nodes());
    for (std::size_t i = 0; i < nodes(); ++i) {
        if (!fixed_[i]) z[i] = divide(r[i], diagonal_[i]);
    }
    return z;
}

State Problem::initial() const {
    Vector r = evaluate(anchors_, false);
    return {0, anchors_, r, precondition(r)};
}

Report Problem::verify(const State& s) const {
    require(s.field.size() == nodes() && s.residual.size() == nodes()
            && s.direction.size() == nodes() && s.iterations <= iteration_limit,
            "invalid state dimensions or cursor");
    for (std::size_t i = 0; i < nodes(); ++i) {
        checked(s.field[i]);
        checked(s.residual[i]);
        checked(s.direction[i]);
        if (fixed_[i]) {
            require(s.field[i] == anchors_[i] && s.residual[i] == 0 && s.direction[i] == 0,
                    "invalid anchor");
        }
    }
    double energy = 0;
    const auto residual = norm(evaluate(s.field, false, &energy));
    return {residual, divide(residual, scale_), energy, residual <= multiply(tolerance, scale_)};
}

void Problem::partition(std::size_t width) {
    require(width > 0 && width <= nodes(), "invalid block size");
    std::vector<std::vector<std::size_t>> incidence((nodes() + width - 1) / width);
    for (std::size_t j = 0; j < rows(); ++j) {
        for (const auto& term : rows_[j].terms) {
            if (fixed_[term.index]) continue;
            auto& indices = incidence[term.index / width];
            if (indices.empty() || indices.back() != j) indices.push_back(j);
        }
    }
    block_size_ = width;
    incidence_ = std::move(incidence);
}

long double Problem::energy_delta(const Vector& field, const Vector& old, std::size_t block) const {
    // Form the difference before summing. Subtracting rounded objective
    // totals loses the sign near a nonzero least-squares minimum.
    const auto begin = block * block_size_;
    long double change = 0;
    for (auto j : incidence_[block]) {
        const auto& row = rows_[j];
        long double residual = -static_cast<long double>(row.target);
        long double update = 0;
        for (auto [i, c] : row.terms) {
            const long double value = field[i];
            residual += c * value;
            if (i >= begin && i - begin < old.size())
                update += c * (value - old[i - begin]);
        }
        change += row.weight * update * (2 * residual - update);
    }
    require(std::isfinite(change), "nonfinite energy change");
    return change;
}

void Problem::correct_block(Vector& field, std::size_t block) const {
    if (incidence_[block].empty()) return;
    const auto begin = block * block_size_;
    const auto end = std::min(nodes(), begin + block_size_);
    Problem local;
    local.shape_ = {1, 1, end - begin};
    local.fixed_.assign(fixed_.begin() + begin, fixed_.begin() + end);
    local.anchors_.resize(end - begin);
    local.diagonal_.assign(diagonal_.begin() + begin, diagonal_.begin() + end);
    // Restrict the correction, not the residual. Long rows see the latest
    // field everywhere, including exterior anchors and prior blocks.
    for (auto j : incidence_[block]) {
        const auto& row = rows_[j];
        Row restricted{row.weight, 0, {}};
        double product = 0;
        for (auto [i, c] : row.terms) {
            product = checked(product + multiply(c, field[i]));
            if (begin <= i && i < end && !fixed_[i])
                restricted.terms.push_back({i - begin, c});
        }
        restricted.target = checked(row.target - product);
        local.rows_.push_back(std::move(restricted));
    }
    auto initial = local.initial();
    local.scale_ = norm(initial.residual);
    if (local.scale_ == 0) return;
    const auto step = local.advance(std::move(initial), std::min<std::size_t>(64, end - begin));
    const Vector old(field.begin() + begin, field.begin() + end);
    // Check the actual rounded FP64 update. If it increases the objective,
    // reject it and leave the next block a consistent field.
    for (std::size_t i = begin; i < end; ++i) {
        if (!fixed_[i]) field[i] = checked(field[i] + step.field[i - begin]);
    }
    if (energy_delta(field, old, block) > 0)
        std::copy(old.begin(), old.end(), field.begin() + begin);
}

State Problem::advance(State s, std::size_t budget) const {
    const auto start = verify(s);
    require(budget <= iteration_limit - s.iterations, "iteration limit exceeded");
    if (start.converged) return s;
    if (block_size_) {
        for (std::size_t k = 0; k < budget; ++k) {
            for (std::size_t b = 0; b < blocks(); ++b) correct_block(s.field, b);
            ++s.iterations;
            s.residual = evaluate(s.field, false);
            s.direction = precondition(s.residual);
            if (norm(s.residual) <= multiply(tolerance, scale_)) break;
        }
        return s;
    }
    for (std::size_t k = 0; k < budget; ++k) {
        const Vector ap = evaluate(s.direction, true);
        const double curvature = dot(s.direction, ap);
        const double rz = dot(s.residual, precondition(s.residual));
        require(curvature > 0 && rz > 0, "PCG breakdown");
        const double alpha = divide(rz, curvature);
        for (std::size_t i = 0; i < nodes(); ++i) {
            if (fixed_[i]) continue;
            s.field[i] = checked(s.field[i] + multiply(alpha, s.direction[i]));
            s.residual[i] = checked(s.residual[i] - multiply(alpha, ap[i]));
        }
        ++s.iterations;
        // Check every step, including split points. A pause cannot change decisions.
        Vector actual = evaluate(s.field, false);
        if (norm(actual) <= multiply(tolerance, scale_)) break;
        const bool restart = norm(s.residual) <= multiply(tolerance, scale_);
        if (restart) s.residual = std::move(actual);
        const Vector z = precondition(s.residual);
        const double beta = restart ? 0 : divide(dot(s.residual, z), rz);
        for (std::size_t i = 0; i < nodes(); ++i) {
            s.direction[i] = checked(z[i] + multiply(beta, s.direction[i]));
        }
    }
    return s;
}
}  // namespace wf
