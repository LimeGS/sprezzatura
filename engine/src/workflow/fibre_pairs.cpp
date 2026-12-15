// SPDX-License-Identifier: Apache-2.0
#include "wf/fibre_pairs.hpp"

#include "afv_detail.hpp"
#include "stencil_fold.hpp"
#include "../solvers/gauge.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <exception>
#include <thread>

namespace wf::flow {
namespace {
using namespace afv_detail;

constexpr std::size_t record_bytes = 32, batch = std::size_t(1) << 16;
enum class Drop : unsigned char { none, weak, lag, outside, unsupported, coincident };

struct Row {
    Drop drop = Drop::none;
    double weight = 0;
    std::array<double,16> nodes{}, coefficients{};
};
} // namespace

Constraints fibre_pair_constraints(const Path& file, Shape shape, const Geometry& geometry,
                                   double weight, const FibrePairOptions& options,
                                   FibrePairCounts* counts) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    require_constraint_arithmetic();
    require(std::isfinite(weight) && weight > 0, "invalid fibre pair weight");
    require(options.min_weight >= 0 && options.min_weight <= 1, "invalid least fibre pair weight");
    require(options.max_pairs && options.max_pairs <= std::vector<double>().max_size() / 16,
            "invalid fibre pair limit");
    std::array<bool,256> wanted{};
    wanted.fill(options.lags.empty());
    for (auto lag : options.lags) {
        require(lag < 256, "invalid fibre pair lag index");
        wanted[lag] = true;
    }
    std::size_t nodes = 1;
    for (std::size_t i = 0; i < 3; ++i) {
        const auto d = shape[2-i];
        require(d >= 2 && nodes <= (std::uint64_t(1) << 53) / d, "invalid fibre pair grid shape");
        nodes *= d;
        require(geometry.spacing[i] > 0 && std::isfinite(geometry.spacing[i]) &&
                std::isfinite(geometry.origin[i]) && options.source_spacing[i] > 0 &&
                std::isfinite(options.source_spacing[i]) && std::isfinite(options.source_origin[i]),
                "invalid fibre pair geometry");
    }
    const auto* mask = options.support;
    if (mask) {
        require(mask->shape == std::vector<std::size_t>(shape.begin(), shape.end()) &&
                mask->data.size() == nodes, "fibre pair support shape mismatch");
        for (double x : mask->data) require(x == 0 || x == 1, "fibre pair support must be binary");
    }
    require(file.native().find(char(0)) == std::string::npos, "invalid fibre pair path");
    const auto path = std::filesystem::canonical(file);
    std::optional<Digest> hash;
    if (!options.caller_confirms) hash = digest(path);
    require(std::filesystem::is_regular_file(path), "fibre pairs must be a regular file");
    const auto size = std::filesystem::file_size(path);
    require(size >= 8 && (size - 8) % record_bytes == 0, "invalid fibre pair file size");
    std::ifstream stream(path, std::ios::binary);
    char magic[8];
    require(bool(stream.read(magic, 8)) && !std::memcmp(magic, "SPZPAIR1", 8),
            "invalid fibre pair magic");
    const PhysicalGrid grid{shape, geometry.origin, geometry.spacing};
    FibrePairCounts seen;
    seen.records = (size - 8) / record_bytes;
    Constraints result;
    std::vector<char> bytes;
    std::vector<Row> rows;
    const auto threads = std::min<std::size_t>(8, std::max(1U, std::thread::hardware_concurrency()));

    auto convert = [&](const char* record) {
        float values[7];
        std::uint32_t tag;
        std::memcpy(values, record, 28);
        std::memcpy(&tag, record + 28, 4);
        for (float v : values) require(std::isfinite(v), "non-finite fibre pair value");
        const double w = values[6];
        require(w >= 0 && w <= 1 && (tag & 0xff) <= 1 && !(tag >> 16), "invalid fibre pair record");
        Row row;
        if (!wanted[(tag >> 8) & 0xff]) { row.drop = Drop::lag; return row; }
        if (w < options.min_weight || !w) { row.drop = Drop::weak; return row; }
        Vec a, b;
        for (std::size_t k = 0; k < 3; ++k) {
            a[k] = checked(options.source_origin[k] + options.source_spacing[k] * double(values[k]));
            b[k] = checked(options.source_origin[k] + options.source_spacing[k] * double(values[3+k]));
        }
        const auto x = grid.constraint_stencil(a), y = grid.constraint_stencil(b);
        if (!x || !y) { row.drop = Drop::outside; return row; }
        if (stencil_detail::same_weights(*x, *y)) { row.drop = Drop::coincident; return row; }
        std::size_t k = 0;
        for (const auto* s : {&*x, &*y})
            for (const auto& term : *s) {
                if (mask && term.coefficient && !mask->data[term.index]) row.drop = Drop::unsupported;
                row.nodes[k] = double(term.index);
                row.coefficients[k] = (s == &*x ? 1 : -1) * term.coefficient;
                ++k;
            }
        row.weight = checked(weight * w);
        return row;
    };

    for (std::uint64_t done = 0; done < seen.records;) {
        const auto count = std::size_t(std::min<std::uint64_t>(batch, seen.records - done));
        bytes.resize(count * record_bytes);
        require(bool(stream.read(bytes.data(), std::streamsize(bytes.size()))),
                "cannot read fibre pairs");
        rows.assign(count, {});
        std::atomic<std::size_t> cursor{0};
        std::vector<std::exception_ptr> failed(threads);
        auto work = [&](std::size_t id) {
            try {
                for (;;) {
                    const auto begin = cursor.fetch_add(1024);
                    if (begin >= count) return;
                    for (auto i = begin; i < std::min(count, begin + 1024); ++i)
                        rows[i] = convert(bytes.data() + i * record_bytes);
                }
            } catch (...) { failed[id] = std::current_exception(); }
        };
        {
            std::vector<std::jthread> pool;
            for (std::size_t id = 1; id < (count < 4096 ? 1 : threads); ++id) pool.emplace_back(work, id);
            work(0);
        }
        for (const auto& error : failed) if (error) std::rethrow_exception(error);
        for (const auto& row : rows) {
            switch (row.drop) {
                case Drop::weak: ++seen.weak; continue;
                case Drop::lag: ++seen.lag; continue;
                case Drop::outside: ++seen.outside; continue;
                case Drop::unsupported: ++seen.unsupported; continue;
                case Drop::coincident: ++seen.coincident; continue;
                case Drop::none: break;
            }
            require(seen.rows < options.max_pairs, "fibre pair limit exceeded");
            ++seen.rows;
            result.nodes.data.insert(result.nodes.data.end(), row.nodes.begin(), row.nodes.end());
            result.coefficients.data.insert(result.coefficients.data.end(),
                                            row.coefficients.begin(), row.coefficients.end());
            result.weights.data.push_back(row.weight);
        }
        done += count;
    }
    stream.close();
    require(std::filesystem::file_size(path) == size && (!hash || *hash == digest(path)),
            "fibre pairs changed during import");
    if (const auto n = std::size_t(seen.rows)) {
        result.nodes.shape = result.coefficients.shape = {n, 16};
        result.nodes.dtype = "<i8";
        result.weights.shape = {n};
        result.targets = {{n}, std::vector<double>(n, 0)};
        result.groups = {{n}, std::vector<double>(n, -1), "<i8"};
    }
    if (counts) *counts = seen;
    return result;
}

} // namespace wf::flow
