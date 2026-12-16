#include "wf/prepared.hpp"

#include "arithmetic.hpp"
#include "../decimal.hpp"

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
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace wf {
using namespace arithmetic;
namespace {
constexpr std::size_t max_nodes = 65536;
constexpr std::size_t max_rows = 131072;
constexpr std::size_t max_terms = 262144;
// Canonical binary64 tokens use at most 24 bytes. Allow a separator,
// eight digits per index, five digits per row width and a short header.
static_assert(sizeof(std::size_t) >= 8 && sizeof(off_t) >= 8);
static_assert(spill_nodes <= 100000000 && max_nodes < 100000);
static_assert(128 + spill_nodes * 34 + spill_rows * 56 + spill_terms * 34 <= spill_byte_limit);
// Store scratch offsets in eight-byte slots. Even the worst trilinear
// projection (eight coarse terms per input term) fits a 32-bit index.
static_assert(sizeof(Term) % sizeof(double) == 0);
constexpr std::size_t projection_width = 8 * max_nodes;
static_assert(2 * spill_rows + 8 * spill_terms * (sizeof(Term) / sizeof(double))
              <= std::numeric_limits<std::uint32_t>::max());
static_assert(spill_rows <= std::numeric_limits<std::uint32_t>::max());
static_assert(spill_terms <= std::numeric_limits<std::uint32_t>::max());
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);

struct ScratchClose {
    void operator()(std::FILE* f) const { (void)std::fclose(f); }
};
using ScratchFile = std::unique_ptr<std::FILE, ScratchClose>;
}  // namespace

// Eight 4 KiB pages per vector or sparse index. A distant anchor and a
// sequential scan can coexist even when their page numbers alias modulo eight.
template<class T> class PageCache {
    static constexpr std::size_t width = 4096 / sizeof(T);
    struct Page {
        std::size_t index = std::numeric_limits<std::size_t>::max();
        std::size_t used = 0;
        bool dirty = false;
        std::array<T, width> values;
    };
    std::array<Page, 8> pages;
    std::size_t clock = 0;
    Page* recent = nullptr;
    std::mutex mutex;
    ScratchFile file{std::tmpfile()};

    void transfer(Page& page, bool writing) {
        auto* data = reinterpret_cast<char*>(page.values.data());
        std::size_t left = sizeof(T) * width;
        auto offset = static_cast<off_t>(page.index * left);
        const int fd = ::fileno(file.get());
        while (left) {
            const auto n = writing ? ::pwrite(fd, data, left, offset) : ::pread(fd, data, left, offset);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw std::runtime_error(std::is_same_v<T, double>
                ? "field scratch IO failed" : "index scratch IO failed");
            left -= static_cast<std::size_t>(n);
            offset += static_cast<off_t>(n);
            data += n;
        }
    }

    Page& fetch(std::size_t index) {
        if (recent && recent->index == index) return *recent;
        Page* selected = &pages.front();
        for (auto& p : pages) {
            if (p.index == index) {
                selected = &p;
                break;
            }
            if (p.used < selected->used) selected = &p;
        }
        if (selected->index != index) {
            if (selected->dirty) transfer(*selected, true);
            selected->dirty = false;
            selected->index = index;
            try {
                transfer(*selected, false);
            } catch (...) {
                selected->index = std::numeric_limits<std::size_t>::max();
                throw;
            }
        }
        selected->used = ++clock;
        recent = selected;
        return *selected;
    }

public:
    static constexpr std::size_t capacity = 8 * width;

    explicit PageCache(std::size_t n) {
        // Sparse zero-filled backing. An allocation failure is an IO error
        // on write, never a SIGBUS from touching an overcommitted mapping.
        if (!file || ::ftruncate(::fileno(file.get()),
                                 static_cast<off_t>(((n + width - 1) / width) * width * sizeof(T))) < 0)
            throw std::runtime_error(std::is_same_v<T, double>
                ? "field scratch unavailable" : "index scratch unavailable");
    }

    T read(std::size_t i) {
        std::lock_guard lock(mutex);
        return fetch(i / width).values[i % width];
    }

    void write(std::size_t i, T x) {
        std::lock_guard lock(mutex);
        auto& page = fetch(i / width);
        page.values[i % width] = x;
        page.dirty = true;
    }
};

struct PagedVector::Cache : PageCache<double> {
    using PageCache::PageCache;
};

PagedVector::PagedVector(std::size_t n, bool spill) : count_(n) {
    require(n <= spill_nodes, "oversized field scratch");
    if (spill && n > Cache::capacity) cache_ = std::make_unique<Cache>(n);
    else resident_.resize(n);
}

PagedVector::~PagedVector() = default;
PagedVector::PagedVector(PagedVector&& other) noexcept
    : cache_(std::move(other.cache_)),
      count_(std::exchange(other.count_, 0)),
      resident_(std::move(other.resident_)) {}
PagedVector::PagedVector(const PagedVector& other)
    : PagedVector(other.size(), other.cache_ != nullptr) {
    for (std::size_t i = 0; i < count_; ++i) write(i, other.read(i));
}

PagedVector& PagedVector::operator=(PagedVector other) noexcept {
    swap(other);
    return *this;
}

void PagedVector::swap(PagedVector& other) noexcept {
    std::swap(count_, other.count_);
    cache_.swap(other.cache_);
    resident_.swap(other.resident_);
}

double PagedVector::read(std::size_t i) const {
    require(i < count_, "field index out of bounds");
    return cache_ ? cache_->read(i) : resident_[i];
}

void PagedVector::write(std::size_t i, double x) {
    require(i < count_, "field index out of bounds");
    if (cache_) cache_->write(i, x);
    else resident_[i] = x;
}

bool PagedVector::operator==(const PagedVector& other) const {
    if (count_ != other.count_) return false;
    for (std::size_t i = 0; i < count_; ++i)
        if (read(i) != other.read(i)) return false;
    return true;
}

// Anonymous, process-local backing. No pathname or scratch contents become
// part of a checkpoint. Each reader owns its buffer and uses positional IO.
struct RowCursor {
    Row row;
    std::size_t first = 0;
    std::vector<char> window;
};

// Indices never store addresses into another cache. All accesses are by
// value, including parallel visits to two blocks sharing an index page.
class IndexArray {
    using Cache = PageCache<std::uint32_t>;
    std::size_t count_;
    std::vector<std::uint32_t> resident_;
    std::unique_ptr<Cache> cache_;

public:
    explicit IndexArray(std::size_t n, bool spill = true) : count_(n) {
        require(n <= spill_terms + 1, "oversized index scratch");
        if (spill && n > Cache::capacity) cache_ = std::make_unique<Cache>(n);
        else resident_.resize(n);
    }
    std::uint32_t operator[](std::size_t i) const {
        require(i < count_, "index scratch out of bounds");
        return cache_ ? cache_->read(i) : resident_[i];
    }
    void write(std::size_t i, std::uint32_t value) {
        require(i < count_, "index scratch out of bounds");
        if (cache_) cache_->write(i, value);
        else resident_[i] = value;
    }
};

class RowData {
    ScratchFile file_{std::tmpfile()};
    IndexArray offsets_;
    std::size_t count_ = 0, bytes_ = 0;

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
            offset += static_cast<std::size_t>(n);
            bytes -= static_cast<std::size_t>(n);
        }
    }

public:
    explicit RowData(std::size_t capacity) : offsets_(capacity + 1) {
        if (!file_) throw std::runtime_error("row scratch unavailable");
    }
    void append(const Row& row) {
        const double header[] = {row.weight, row.target};
        const auto size = row.terms.size() * sizeof(Term);
        const auto end = bytes_ + sizeof(header) + size;
        const auto slots = end / sizeof(double);
        require(slots <= std::numeric_limits<std::uint32_t>::max(), "row scratch limit exceeded");
        append_bytes(header, sizeof(header));
        append_bytes(row.terms.data(), size);
        offsets_.write(++count_, static_cast<std::uint32_t>(slots));
        bytes_ = end;
    }
    void seal() {
        if (std::fflush(file_.get()) != 0) throw std::runtime_error("row scratch flush failed");
    }
    std::size_t size() const { return count_; }
    void read(std::size_t j, RowCursor& cursor) const {
        const std::size_t start = offsets_[j] * sizeof(double);
        const std::size_t end = offsets_[j + 1] * sizeof(double);
        require(end <= bytes_ && start < end && end - start >= 2 * sizeof(double) + sizeof(Term)
                && end - start <= 2 * sizeof(double) + projection_width * sizeof(Term)
                && (end - start - 2 * sizeof(double)) % sizeof(Term) == 0,
                "invalid row scratch span");
        // Each cursor belongs to one traversal. Amortize sequential reads
        // without sharing a mutable cache between concurrent corrections.
        if (start < cursor.first || end > cursor.first + cursor.window.size()) {
            cursor.first = start;
            const auto available = bytes_ - start;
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

struct BlockIndex {
    IndexArray offsets, entries, ends;
    std::size_t batches;
    mutable std::once_flag listed;
    mutable std::vector<std::size_t> exported;

    BlockIndex(IndexArray starts, std::size_t count, IndexArray schedule, std::size_t size)
        : offsets(std::move(starts)), entries(count), ends(std::move(schedule)), batches(size) {}
};

class RowFile {
public:
    explicit RowFile(std::size_t capacity) : data(std::make_shared<RowData>(capacity)) {}
    std::shared_ptr<RowData> data;
    std::shared_ptr<const BlockIndex> index;
};

std::size_t Problem::rows() const { return file_ ? file_->data->size() : rows_.size(); }

const Row& Problem::row_at(std::size_t j, RowCursor& buffer) const {
    if (!file_) return rows_[j];
    file_->data->read(j, buffer);
    return buffer.row;
}

Problem Problem::parse(std::string_view text, bool spill) {
    require(text.size() <= (spill ? spill_byte_limit : problem_byte_limit), "oversized problem");
    // The get area is read only. Never create a second copy of an in-memory input.
    struct View : std::streambuf {
        explicit View(std::string_view text) {
            if (text.empty()) return;
            auto* start = const_cast<char*>(text.data());
            setg(start, start, start + text.size());
        }
    } input(text);
    return parse_input(input, spill, spill);
}

Problem Problem::parse_input(std::streambuf& input, bool spill_limits, bool paged) {
    // Limit the token itself, including when it straddles a refill boundary.
    // Formatted string extraction could allocate up to the entire file.
    constexpr auto eof = std::char_traits<char>::eof();
    constexpr std::string_view whitespace = " \t\r\n\f\v";
    std::array<char, 128> bytes;
    auto skip = [&]() {
        auto ch = input.sgetc();
        while (ch != eof && whitespace.find(static_cast<char>(ch)) != std::string_view::npos)
            ch = input.snextc();
        return ch;
    };
    auto token = [&]() {
        auto ch = skip();
        require(ch != eof, "unexpected end of problem");
        std::size_t size = 0;
        do {
            require(size < bytes.size(), "oversized token");
            bytes[size++] = static_cast<char>(ch);
            ch = input.snextc();
        } while (ch != eof && whitespace.find(static_cast<char>(ch)) == std::string_view::npos);
        return std::string_view(bytes.data(), size);
    };
    auto count = [&](std::size_t limit) {
        std::size_t n{};
        const auto word = token();
        const auto end = word.data() + word.size();
        const auto [ptr, ec] = std::from_chars(word.data(), end, n);
        require(ec == std::errc{} && ptr == end, "invalid or out-of-range number");
        require(n <= limit, "invalid count or index");
        return n;
    };
    auto number = [&]() {
        double x{};
        require(parse_decimal(token(), x), "invalid or out-of-range number");
        return checked(x);
    };

    Problem p;
    require(token() == "WFROWS1", "expected WFROWS1");
    std::size_t n = 1;
    for (auto& axis : p.shape_) {
        axis = count((spill_limits ? spill_nodes : max_nodes) / n);
        require(axis != 0, "empty domain");
        n *= axis;
    }
    const auto anchor_count = count(n);
    const auto row_count = count(spill_limits ? spill_rows : max_rows);
    p.fixed_.resize(n);
    p.anchors_ = PagedVector(n, paged);
    p.diagonal_ = PagedVector(n, paged);
    for (std::size_t a = 0; a < anchor_count; ++a) {
        const auto i = count(n - 1);
        require(!p.fixed_[i], "duplicate anchor");
        p.fixed_[i] = true;
        p.anchors_[i] = number();
    }

    std::vector<bool> seen(n);
    if (paged) p.file_ = std::make_shared<RowFile>(row_count);
    std::size_t remaining = spill_limits ? spill_terms : max_terms;
    for (std::size_t j = 0; j < row_count; ++j) {
        Row row{number(), number(), {}};
        require(row.weight > 0, "nonpositive weight");
        const auto width = count(std::min({n, remaining, max_nodes}));
        require(width > 0, "empty row");
        remaining -= width;
        row.terms.reserve(width);
        for (std::size_t k = 0; k < width; ++k) {
            const auto i = count(n - 1);
            const auto c = number();
            require(c != 0 && !seen[i], "zero or duplicate coefficient");
            seen[i] = true;
            row.terms.push_back({i, c});
            p.diagonal_[i] = checked(p.diagonal_[i] + multiply(multiply(row.weight, c), c));
        }
        for (const auto& term : row.terms) seen[term.index] = false;
        if (paged) p.file_->data->append(row);
        else p.rows_.push_back(std::move(row));
    }
    require(skip() == eof, "trailing input");
    for (std::size_t i = 0; i < n; ++i) {
        require(p.fixed_[i] || p.diagonal_[i] > 0, "unconstrained node");
    }
    if (paged) p.file_->data->seal();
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
template<class V> V Problem::evaluate(const V& x, bool homogeneous, double* energy) const {
    V result = [&] {
        if constexpr (std::is_same_v<V, PagedVector>) return V(nodes(), file_ != nullptr);
        else return V(nodes());
    }();
    double total = 0;
    long double block_total = 0, compensation = 0;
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
            // Neumaier summation retains contributions below one ulp even
            // where long double has the same precision as double (arm64).
            const auto next = block_total + contribution;
            compensation += block_total >= contribution
                ? (block_total - next) + contribution
                : (contribution - next) + block_total;
            block_total = next;
        } else if (energy) {
            total = checked(total + multiply(flux, delta));
        }
        for (auto [i, c] : row.terms) {
            if (!fixed_[i]) result[i] = checked(result[i] + multiply(c, flux));
        }
    }
    if (energy) *energy = block_size_ ? checked(static_cast<double>(block_total + compensation)) : total;
    return result;
}

template<class V> V Problem::precondition(const V& r) const {
    if (amg_) {
        if constexpr (std::is_same_v<V, Vector>) return apply_amg(r);
        else throw std::invalid_argument("AMG requires resident state");
    }
    V z(nodes());
    for (std::size_t i = 0; i < nodes(); ++i) {
        if (!fixed_[i]) z[i] = divide(r[i], diagonal_[i]);
    }
    return z;
}

State Problem::initial() const {
    Vector x(nodes());
    for (std::size_t i = 0; i < nodes(); ++i) x[i] = anchors_[i];
    return from_field(std::move(x));
}

State Problem::from_field(Vector x) const {
    Vector r = evaluate(x, false);
    auto z = precondition(r);
    return {0, std::move(x), std::move(r), std::move(z)};
}

PagedState Problem::initial_paged() const {
    return from_field(anchors_);
}

PagedState Problem::from_field(PagedVector x) const {
    auto r = evaluate(x, false);
    auto z = precondition(r);
    return {0, std::move(x), std::move(r), std::move(z)};
}

Report Problem::verify(const State& s) const { return verify_state(s); }
Report Problem::verify(const PagedState& s) const { return verify_state(s); }

template<class S> Report Problem::verify_state(const S& s) const {
    require(!amg_ || std::is_same_v<S, State>, "AMG requires resident state");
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
    require(!amg_, "AMG cannot be combined with Schwarz");
    require(!factor || (factor >= 2 && factor <= max_nodes), "invalid coarse factor");
    require(workers > 0 && workers <= 32, "workers must be in [1,32]");
    require(width > 0 && width <= nodes(), "invalid block size");
    const auto count = (nodes() + width - 1) / width;
    std::vector<std::vector<std::uint32_t>> incidence(file_ ? 0 : count);
    IndexArray offsets(file_ ? count + 1 : 0);
    IndexArray previous(count, file_ != nullptr);
    // Visit a row's distinct writers in ascending order without changing
    // term order in the equation. A row can cross many nonadjacent blocks.
    auto visit = [&](auto consume) {
        RowCursor buffer;
        std::vector<std::uint32_t> touched;
        for (std::size_t j = 0; j < rows(); ++j) {
            touched.clear();
            for (const auto& term : row_at(j, buffer).terms)
                if (!fixed_[term.index]) touched.push_back(static_cast<std::uint32_t>(term.index / width));
            std::sort(touched.begin(), touched.end());
            touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
            std::uint32_t prior = 0;
            for (auto b : touched) {
                consume(b, static_cast<std::uint32_t>(j), prior);
                prior = b + 1;
            }
        }
    };
    visit([&](auto b, auto row, auto prior) {
        if (file_) offsets.write(b + 1, offsets[b + 1] + 1);
        else incidence[b].push_back(row);
        if (prior > previous[b]) previous.write(b, prior);
    });
    // A free variable has exactly one writer. Any block that reads it
    // shares a row with that writer. Only the latest prior writer plus
    // one is needed per block, even when the row count is much larger.
    std::vector<std::size_t> ends;
    if (!file_) ends.reserve((count + workers - 1) / workers);
    IndexArray schedule(file_ ? count : 0);
    std::size_t batches = 0;
    auto finish_batch = [&](std::size_t end) {
        if (file_) schedule.write(batches++, static_cast<std::uint32_t>(end));
        else ends.push_back(end);
    };
    std::size_t first = 0;
    for (std::size_t b = 0; b < count; ++b) {
        if (b - first == workers || previous[b] > first) {
            finish_batch(b);
            first = b;
        }
    }
    finish_batch(count);
    if (file_) {
        // A second sequential pass fills the disk-backed CSR in original
        // row order. Each incidence consumes at most one admitted term.
        std::uint32_t total = 0;
        for (std::size_t b = 0; b < count; ++b) {
            previous.write(b, total);
            total += offsets[b + 1];
            offsets.write(b + 1, total);
        }
        auto index = std::make_shared<BlockIndex>(std::move(offsets), total,
                                                  std::move(schedule), batches);
        visit([&](auto b, auto row, auto) {
            const auto pos = previous[b];
            index->entries.write(pos, row);
            previous.write(b, pos + 1);
        });
        // A Problem copy can select another partition of the same rows.
        auto partitioned = std::make_shared<RowFile>(*file_);
        partitioned->index = std::move(index);
        file_ = std::move(partitioned);
    }
    // Cache only the three axis stencils. Expand one tensor-product row
    // at a time in the same order as the original resident transfer.
    std::array<std::vector<AxisWeight>, 3> axes;
    std::array<std::size_t, 3> coarse_shape{};
    std::size_t size = 1;
    if (factor) {
        for (std::size_t d = 0; d < shape_.size(); ++d) {
            const auto n = shape_[d];
            coarse_shape[d] = 1 + (n - 1 + factor - 1) / factor;
            size *= coarse_shape[d];
            if (file_) continue;
            axes[d].reserve(n);
            for (std::size_t x = 0; x < n; ++x) {
                const auto left = x / factor;
                const auto span = std::min(factor, n - 1 - left * factor);
                const double t = span ? static_cast<double>(x % factor) / static_cast<double>(span) : 0;
                axes[d].push_back({left, t});
            }
        }
    }
    factor_ = factor;
    coarse_nodes_ = size;
    axes_ = std::move(axes);
    coarse_shape_ = coarse_shape;
    batch_ends_ = std::move(ends);
    block_size_ = width;
    incidence_ = std::move(incidence);
}

std::size_t Problem::batch_count() const {
    return file_ && file_->index ? file_->index->batches : batch_ends_.size();
}

std::size_t Problem::batch_end(std::size_t i) const {
    require(i < batch_count(), "batch index out of bounds");
    return file_ && file_->index ? file_->index->ends[i] : batch_ends_[i];
}

const std::vector<std::size_t>& Problem::batch_ends() const {
    if (!file_ || !file_->index) return batch_ends_;
    const auto& index = *file_->index;
    std::call_once(index.listed, [&] {
        std::vector<std::size_t> result;
        result.reserve(index.batches);
        for (std::size_t i = 0; i < index.batches; ++i) result.push_back(index.ends[i]);
        index.exported = std::move(result);
    });
    return index.exported;
}

std::size_t Problem::incident_count(std::size_t block) const {
    if (!file_) return incidence_[block].size();
    const auto& offsets = file_->index->offsets;
    return offsets[block + 1] - offsets[block];
}

std::size_t Problem::incident_row(std::size_t block, std::size_t k) const {
    if (!file_) return incidence_[block][k];
    const auto& index = *file_->index;
    return index.entries[index.offsets[block] + k];
}

template<class V, class Previous>
long double Problem::energy_delta(const V& field, const Previous& old, std::size_t block) const {
    // Form the difference before summing. Subtracting rounded objective
    // totals loses the sign near a nonzero least-squares minimum.
    const bool global = block == blocks();
    const auto begin = global ? 0 : block * block_size_;
    long double change = 0;
    RowCursor buffer;
    const auto count = global ? rows() : incident_count(block);
    for (std::size_t k = 0; k < count; ++k) {
        const auto& row = row_at(global ? k : incident_row(block, k), buffer);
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

template<class V> void Problem::correct_block(V& field, std::size_t block) const {
    const auto count = incident_count(block);
    if (!count) return;
    const auto begin = block * block_size_;
    const auto end = std::min(nodes(), begin + block_size_);
    Problem local;
    if (file_) local.file_ = std::make_shared<RowFile>(count);
    local.shape_ = {1, 1, end - begin};
    local.fixed_.assign(fixed_.begin() + static_cast<std::ptrdiff_t>(begin),
                        fixed_.begin() + static_cast<std::ptrdiff_t>(end));
    local.anchors_ = PagedVector(end - begin, file_ != nullptr);
    local.diagonal_ = PagedVector(end - begin, file_ != nullptr);
    for (auto i = begin; i < end; ++i) local.diagonal_[i - begin] = diagonal_[i];
    // Restrict the correction, not the residual. Long rows see the latest
    // field everywhere, including exterior anchors and prior blocks.
    RowCursor buffer;
    for (std::size_t k = 0; k < count; ++k) {
        const auto& row = row_at(incident_row(block, k), buffer);
        Row restricted{row.weight, 0, {}};
        double product = 0;
        for (auto [i, c] : row.terms) {
            product = checked(product + multiply(c, field[i]));
            if (begin <= i && i < end && !fixed_[i])
                restricted.terms.push_back({i - begin, c});
        }
        restricted.target = checked(row.target - product);
        if (file_) local.file_->data->append(restricted);
        else local.rows_.push_back(std::move(restricted));
    }
    if (local.file_) local.file_->data->seal();
    auto initial = [&] {
        if constexpr (std::is_same_v<V, PagedVector>) return local.initial_paged();
        else return local.initial();
    }();
    local.scale_ = norm(initial.residual);
    if (local.scale_ == 0) return;
    const auto step = local.advance_until(std::move(initial), std::min<std::size_t>(64, end - begin), {});
    V old(end - begin);
    for (auto i = begin; i < end; ++i) old[i - begin] = field[i];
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

std::span<const Term> Problem::transfer(std::size_t i, std::array<Term, 8>& scratch) const {
    // Anchors have empty rows in P, but remain in the fine residual.
    if (fixed_[i]) return {};
    std::size_t length = 1;
    scratch[0] = {0, 1};
    auto stride = nodes();
    for (std::size_t d = 0; d < shape_.size(); ++d) {
        stride /= shape_[d];
        const auto x = (i / stride) % shape_[d];
        AxisWeight point{};
        if (axes_[d].empty()) {
            point.left = x / factor_;
            const auto span = std::min(factor_, shape_[d] - 1 - point.left * factor_);
            point.fraction = span ? static_cast<double>(x % factor_) / static_cast<double>(span) : 0;
        } else point = axes_[d][x];
        const auto [left, t] = point;
        const auto previous = length;
        for (std::size_t k = 0; k < previous; ++k) {
            const auto index = scratch[k].index * coarse_shape_[d] + left;
            const auto c = scratch[k].coefficient;
            scratch[k] = {index + (t == 1), c * (t == 1 ? 1 : 1 - t)};
            if (t > 0 && t < 1) scratch[length++] = {index + 1, c * t};
        }
    }
    return {scratch.data(), length};
}

template<class V> void Problem::correct_coarse(V& field) const {
    // Solve min || W^(1/2) (R P e - (b - R x)) || without forming a
    // dense normal matrix. Merge repeated columns before computing Jacobi.
    Problem coarse;
    std::array<Term, 8> scratch;
    if (file_) coarse.file_ = std::make_shared<RowFile>(rows());
    coarse.anchors_ = PagedVector(coarse_nodes_, file_ != nullptr);
    coarse.diagonal_ = PagedVector(coarse_nodes_, file_ != nullptr);
    std::vector<bool> seen(coarse_nodes_);
    IndexArray position(coarse_nodes_, file_ != nullptr);
    RowCursor buffer;
    for (std::size_t j = 0; j < rows(); ++j) {
        const auto& row = row_at(j, buffer);
        Row projected{row.weight, 0, {}};
        double product = 0;
        for (auto [i, c] : row.terms) {
            product = checked(product + multiply(c, field[i]));
            for (auto [k, w] : transfer(i, scratch)) {
                if (!seen[k]) {
                    seen[k] = true;
                    position.write(k, static_cast<std::uint32_t>(projected.terms.size()));
                    projected.terms.push_back({k, 0});
                }
                auto& value = projected.terms[position[k]].coefficient;
                value = checked(value + multiply(c, w));
            }
        }
        for (const auto& term : projected.terms) seen[term.index] = false;
        std::erase_if(projected.terms, [](Term t) { return t.coefficient == 0; });
        if (projected.terms.empty()) continue;
        projected.target = checked(row.target - product);
        for (auto [k, c] : projected.terms) {
            coarse.diagonal_[k] = checked(coarse.diagonal_[k] + multiply(multiply(row.weight, c), c));
        }
        if (file_) coarse.file_->data->append(projected);
        else coarse.rows_.push_back(std::move(projected));
    }
    if (coarse.file_) coarse.file_->data->seal();
    for (std::size_t i = 0; i < coarse_nodes_; ++i) coarse.fixed_.push_back(coarse.diagonal_[i] == 0);
    auto initial = [&] {
        if constexpr (std::is_same_v<V, PagedVector>) return coarse.initial_paged();
        else return coarse.initial();
    }();
    coarse.scale_ = norm(initial.residual);
    if (coarse.scale_ == 0) return;
    const auto step = coarse.advance_until(std::move(initial), std::min<std::size_t>(64, coarse_nodes_), {});
    V candidate = field;
    for (std::size_t i = 0; i < nodes(); ++i) {
        double delta = 0;
        for (auto [k, w] : transfer(i, scratch))
            delta = checked(delta + multiply(w, step.field[k]));
        if (!fixed_[i]) candidate[i] = checked(field[i] + delta);
    }
    if (energy_delta(candidate, field, blocks()) < 0) field.swap(candidate);
}

template<class V> void Problem::sweep(V& field) const {
    if (factor_) correct_coarse(field);
    std::size_t first = 0;
    std::vector<std::future<void>> jobs;
    for (std::size_t i = 0; i < batch_count(); ++i) {
        const auto end = batch_end(i);
        // The calling thread performs the last block. An exception joins
        // outstanding async tasks on unwind and aborts the entire sweep.
        for (auto b = first; b + 1 < end; ++b) {
            if (!incident_count(b)) continue;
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
    return advance_until(std::move(s), budget, {});
}

State Problem::advance_until(State s, std::size_t budget,
                             const std::function<bool(const State&)>& stop) const {
    return advance_state(std::move(s), budget, stop);
}

PagedState Problem::advance_until(PagedState s, std::size_t budget,
                                  const std::function<bool(const PagedState&)>& stop) const {
    return advance_state(std::move(s), budget, stop);
}

template<class S> S Problem::advance_state(S s, std::size_t budget,
                                           const std::function<bool(const S&)>& stop) const {
    const auto start = verify(s);
    require(budget <= iteration_limit - s.iterations, "iteration limit exceeded");
    if (start.converged) return s;
    if (block_size_) {
        for (std::size_t k = 0; k < budget; ++k) {
            if (stop && stop(s)) break;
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
                auto candidate = s.field;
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
        if (stop && stop(s)) break;
        const auto ap = evaluate(s.direction, true);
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
        auto actual = evaluate(s.field, false);
        if (norm(actual) <= multiply(tolerance, scale_)) break;
        const bool restart = norm(s.residual) <= multiply(tolerance, scale_);
        if (restart) s.residual = std::move(actual);
        const auto z = precondition(s.residual);
        const double beta = restart ? 0 : divide(dot(s.residual, z), rz);
        for (std::size_t i = 0; i < nodes(); ++i) {
            s.direction[i] = checked(z[i] + multiply(beta, s.direction[i]));
        }
    }
    return s;
}
}  // namespace wf
