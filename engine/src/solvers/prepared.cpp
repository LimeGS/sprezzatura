#include "wf/prepared.hpp"

#include <algorithm>
#include <cmath>
#include <charconv>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <future>
#include <unistd.h>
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

// Anonymous, process-local backing. No pathname or scratch contents become
// part of a checkpoint. Each reader owns its buffer and uses positional IO.
struct RowCursor {
    Row row;
    std::size_t first = 0;
    std::vector<char> window;
};

class RowFile {
    struct Close {
        void operator()(std::FILE* f) const { std::fclose(f); }
    };
    std::unique_ptr<std::FILE, Close> file_{std::tmpfile()};
    std::vector<std::size_t> offsets_{0};

    void append_bytes(const void* data, std::size_t bytes) {
        if (std::fwrite(data, 1, bytes, file_.get()) != bytes)
            throw std::runtime_error("row scratch write failed");
    }
    void read_bytes(std::size_t offset, void* data, std::size_t bytes) const {
        auto* dest = static_cast<char*>(data);
        while (bytes) {
            const auto n = ::pread(::fileno(file_.get()), dest, bytes, static_cast<off_t>(offset));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw std::runtime_error("row scratch read failed");
            dest += n;
            offset += n;
            bytes -= n;
        }
    }

public:
    RowFile() {
        if (!file_) throw std::runtime_error("row scratch unavailable");
    }
    void append(const Row& row) {
        const double header[] = {row.weight, row.target};
        const auto size = row.terms.size() * sizeof(Term);
        append_bytes(header, sizeof(header));
        append_bytes(row.terms.data(), size);
        offsets_.push_back(offsets_.back() + sizeof(header) + size);
    }
    void seal() {
        if (std::fflush(file_.get()) != 0) throw std::runtime_error("row scratch flush failed");
    }
    std::size_t size() const { return offsets_.size() - 1; }
    void read(std::size_t j, RowCursor& cursor) const {
        const auto start = offsets_[j];
        const auto end = offsets_[j + 1];
        // Each cursor belongs to one traversal. Amortize sequential reads
        // without sharing a mutable cache between concurrent corrections.
        if (start < cursor.first || end > cursor.first + cursor.window.size()) {
            cursor.first = start;
            const auto available = offsets_.back() - start;
            cursor.window.resize(std::min(available, std::max<std::size_t>(16384, end - start)));
            read_bytes(start, cursor.window.data(), cursor.window.size());
        }
        const char* data = cursor.window.data() + (start - cursor.first);
        double header[2];
        std::memcpy(header, data, sizeof(header));
        cursor.row.weight = header[0];
        cursor.row.target = header[1];
        const auto bytes = end - start - sizeof(header);
        cursor.row.terms.resize(bytes / sizeof(Term));
        std::memcpy(cursor.row.terms.data(), data + sizeof(header), bytes);
    }
};

std::size_t Problem::rows() const { return file_ ? file_->size() : rows_.size(); }

const Row& Problem::row_at(std::size_t j, RowCursor& buffer) const {
    if (!file_) return rows_[j];
    file_->read(j, buffer);
    return buffer.row;
}

Problem Problem::parse(std::string_view text, bool spill) {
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
        std::size_t n{};
        parse_value(n);
        require(n <= limit, "invalid count or index");
        return n;
    };
    auto number = [&]() {
        double x{};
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
    if (spill) p.file_ = std::make_shared<RowFile>();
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
        if (spill) p.file_->append(row);
        else p.rows_.push_back(std::move(row));
    }
    require(text.find_first_not_of(whitespace) == std::string_view::npos, "trailing input");
    for (std::size_t i = 0; i < n; ++i) {
        require(p.fixed_[i] || p.diagonal_[i] > 0, "unconstrained node");
    }
    if (spill) p.file_->seal();
    p.digest_ = p.canonical_digest();
    p.scale_ = norm(p.evaluate(p.anchors_, false));
    if (p.scale_ == 0) p.scale_ = 1;
    return p;
}

std::string Problem::canonical() const {
    std::ostringstream out;
    write_canonical(out);
    return out.str();
}

void Problem::write_canonical(std::ostream& out) const {
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << "WFROWS1";
    for (auto axis : shape_) out << ' ' << axis;
    out << ' ' << std::count(fixed_.begin(), fixed_.end(), true) << ' ' << rows() << '\n';
    for (std::size_t i = 0; i < nodes(); ++i) {
        if (fixed_[i]) out << i << ' ' << anchors_[i] << '\n';
    }
    RowCursor buffer;
    for (std::size_t j = 0; j < rows(); ++j) {
        const auto& row = row_at(j, buffer);
        out << row.weight << ' ' << row.target << ' ' << row.terms.size();
        for (auto [i, c] : row.terms) out << ' ' << i << ' ' << c;
        out << '\n';
    }
    if (!out) throw std::runtime_error("canonical encoding failed");
}

// Full field (including anchors) -> free residual, or free direction -> A^T W A p.
Vector Problem::evaluate(const Vector& x, bool homogeneous, double* energy) const {
    Vector result(nodes());
    double total = 0;
    long double block_total = 0;
    RowCursor buffer;
    for (std::size_t j = 0; j < rows(); ++j) {
        const auto& row = row_at(j, buffer);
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
    const auto global = evaluate(s.field, false, &energy);
    // Schwarz reconstructs both vectors at every publication. PCG uses
    // recurrence vectors, which can differ from a fresh matrix evaluation.
    if (block_size_) {
        require(global == s.residual, "checkpoint residual mismatch");
        require(precondition(global) == s.direction, "checkpoint direction mismatch");
    }
    const auto residual = norm(global);
    return {residual, divide(residual, scale_), energy, residual <= multiply(tolerance, scale_)};
}

void Problem::partition(std::size_t width, std::size_t workers, std::size_t factor) {
    require(!factor || (factor >= 2 && factor <= max_nodes), "invalid coarse factor");
    require(workers > 0 && workers <= 32, "workers must be in [1,32]");
    require(width > 0 && width <= nodes(), "invalid block size");
    std::vector<std::vector<std::size_t>> incidence((nodes() + width - 1) / width);
    RowCursor buffer;
    for (std::size_t j = 0; j < rows(); ++j) {
        for (const auto& term : row_at(j, buffer).terms) {
            if (fixed_[term.index]) continue;
            auto& indices = incidence[term.index / width];
            if (indices.empty() || indices.back() != j) indices.push_back(j);
        }
    }
    // A free variable has exactly one writer. Any block that reads it
    // shares a row with that writer, even for nonlocal or centered rows.
    // Close the current batch at the first conflict to preserve serial order.
    std::vector<std::size_t> ends;
    std::vector<std::size_t> last(rows(), 0);
    std::size_t first = 0;
    for (std::size_t b = 0; b < incidence.size(); ++b) {
        const auto& indices = incidence[b];
        if (b - first == workers || std::any_of(indices.begin(), indices.end(),
                [&](std::size_t row) { return last[row] > first; })) {
            ends.push_back(b);
            first = b;
        }
        for (auto row : indices) last[row] = b + 1;
    }
    ends.push_back(incidence.size());
    // Tensor product of the three endpoint-inclusive linear interpolants.
    // Anchors have empty rows in P, but remain in the fine residual.
    std::vector<std::vector<Term>> transfer;
    std::size_t size = 1;
    if (factor) {
        transfer.resize(nodes());
        for (std::size_t i = 0; i < nodes(); ++i)
            if (!fixed_[i]) transfer[i].push_back({0, 1});
        auto stride = nodes();
        for (auto n : shape_) {
            stride /= n;
            const auto count = 1 + (n - 1 + factor - 1) / factor;
            size *= count;
            for (std::size_t i = 0; i < nodes(); ++i) {
                const auto x = (i / stride) % n;
                const auto left = x / factor;
                const auto span = std::min(factor, n - 1 - left * factor);
                const double t = span ? static_cast<double>(x % factor) / span : 0;
                auto& terms = transfer[i];
                const auto length = terms.size();
                for (std::size_t k = 0; k < length; ++k) {
                    const auto index = terms[k].index * count + left;
                    const auto c = terms[k].coefficient;
                    terms[k] = {index + (t == 1), c * (t == 1 ? 1 : 1 - t)};
                    if (t > 0 && t < 1) terms.push_back({index + 1, c * t});
                }
            }
        }
    }
    factor_ = factor;
    coarse_nodes_ = size;
    transfer_ = std::move(transfer);
    batch_ends_ = std::move(ends);
    block_size_ = width;
    incidence_ = std::move(incidence);
}

long double Problem::energy_delta(const Vector& field, const Vector& old, std::size_t block) const {
    // Form the difference before summing. Subtracting rounded objective
    // totals loses the sign near a nonzero least-squares minimum.
    const bool global = block == blocks();
    const auto begin = global ? 0 : block * block_size_;
    long double change = 0;
    RowCursor buffer;
    const auto count = global ? rows() : incidence_[block].size();
    for (std::size_t k = 0; k < count; ++k) {
        const auto& row = row_at(global ? k : incidence_[block][k], buffer);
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
    if (file_) local.file_ = std::make_shared<RowFile>();
    local.shape_ = {1, 1, end - begin};
    local.fixed_.assign(fixed_.begin() + begin, fixed_.begin() + end);
    local.anchors_.resize(end - begin);
    local.diagonal_.assign(diagonal_.begin() + begin, diagonal_.begin() + end);
    // Restrict the correction, not the residual. Long rows see the latest
    // field everywhere, including exterior anchors and prior blocks.
    RowCursor buffer;
    for (auto j : incidence_[block]) {
        const auto& row = row_at(j, buffer);
        Row restricted{row.weight, 0, {}};
        double product = 0;
        for (auto [i, c] : row.terms) {
            product = checked(product + multiply(c, field[i]));
            if (begin <= i && i < end && !fixed_[i])
                restricted.terms.push_back({i - begin, c});
        }
        restricted.target = checked(row.target - product);
        if (file_) local.file_->append(restricted);
        else local.rows_.push_back(std::move(restricted));
    }
    if (local.file_) local.file_->seal();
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
    if (energy_delta(field, old, block) > 0) {
        // Fixed values are shared read-only, including during rollback.
        for (std::size_t i = begin; i < end; ++i)
            if (!fixed_[i]) field[i] = old[i - begin];
    }
}

void Problem::correct_coarse(Vector& field) const {
    // Solve min || W^(1/2) (R P e - (b - R x)) || without forming a
    // dense normal matrix. Merge repeated columns before computing Jacobi.
    Problem coarse;
    if (file_) coarse.file_ = std::make_shared<RowFile>();
    coarse.anchors_.resize(coarse_nodes_);
    coarse.diagonal_.resize(coarse_nodes_);
    std::vector<std::size_t> seen(coarse_nodes_, rows()), position(coarse_nodes_);
    RowCursor buffer;
    for (std::size_t j = 0; j < rows(); ++j) {
        const auto& row = row_at(j, buffer);
        Row projected{row.weight, 0, {}};
        double product = 0;
        for (auto [i, c] : row.terms) {
            product = checked(product + multiply(c, field[i]));
            for (auto [k, w] : transfer_[i]) {
                if (seen[k] != j) {
                    seen[k] = j;
                    position[k] = projected.terms.size();
                    projected.terms.push_back({k, 0});
                }
                auto& value = projected.terms[position[k]].coefficient;
                value = checked(value + multiply(c, w));
            }
        }
        std::erase_if(projected.terms, [](Term t) { return t.coefficient == 0; });
        if (projected.terms.empty()) continue;
        projected.target = checked(row.target - product);
        for (auto [k, c] : projected.terms) {
            auto& d = coarse.diagonal_[k];
            d = checked(d + multiply(multiply(row.weight, c), c));
        }
        if (file_) coarse.file_->append(projected);
        else coarse.rows_.push_back(std::move(projected));
    }
    if (coarse.file_) coarse.file_->seal();
    for (double d : coarse.diagonal_) coarse.fixed_.push_back(d == 0);
    auto initial = coarse.initial();
    coarse.scale_ = norm(initial.residual);
    if (coarse.scale_ == 0) return;
    const auto step = coarse.advance(std::move(initial), std::min<std::size_t>(64, coarse_nodes_));
    Vector candidate = field;
    for (std::size_t i = 0; i < nodes(); ++i) {
        double delta = 0;
        for (auto [k, w] : transfer_[i])
            delta = checked(delta + multiply(w, step.field[k]));
        if (!fixed_[i]) candidate[i] = checked(field[i] + delta);
    }
    if (energy_delta(candidate, field, blocks()) < 0) field.swap(candidate);
}

void Problem::sweep(Vector& field) const {
    if (factor_) correct_coarse(field);
    std::size_t first = 0;
    std::vector<std::future<void>> jobs;
    for (const auto end : batch_ends_) {
        // The calling thread performs the last block. An exception joins
        // outstanding async tasks on unwind and aborts the entire sweep.
        for (auto b = first; b + 1 < end; ++b) {
            if (incidence_[b].empty()) continue;
            jobs.push_back(std::async(std::launch::async, [this, &field, b] {
                correct_block(field, b);
            }));
        }
        correct_block(field, end - 1);
        for (auto& job : jobs) job.get();
        jobs.clear();
        first = end;
    }
}

State Problem::advance(State s, std::size_t budget) const {
    const auto start = verify(s);
    require(budget <= iteration_limit - s.iterations, "iteration limit exceeded");
    if (start.converged) return s;
    if (block_size_) {
        for (std::size_t k = 0; k < budget; ++k) {
            sweep(s.field);
            ++s.iterations;
            s.residual = evaluate(s.field, false);
            s.direction = precondition(s.residual);
            const auto residual_norm = norm(s.residual);
            if (residual_norm > multiply(tolerance, scale_)) continue;
            // Adding the local correction to a prolonged field can lose the
            // last bit even for a diagonal system. Try one Jacobi refinement
            // at convergence, retaining both the energy and residual guards.
            if (factor_ && residual_norm > 0) {
                Vector candidate = s.field;
                for (std::size_t i = 0; i < nodes(); ++i)
                    if (!fixed_[i]) candidate[i] = checked(candidate[i] + s.direction[i]);
                if (energy_delta(candidate, s.field, blocks()) < 0) {
                    auto residual = evaluate(candidate, false);
                    if (norm(residual) < residual_norm) {
                        s.field.swap(candidate);
                        s.residual.swap(residual);
                        s.direction = precondition(s.residual);
                    }
                }
            }
            break;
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
