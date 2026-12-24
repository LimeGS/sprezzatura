#include "host_budget.hpp"
// SPDX-License-Identifier: Apache-2.0
#include "fibre_pair_pages.hpp"

#include "afv_detail.hpp"
#include "../solvers/stencil_fold.hpp"
#include "winding_cut.hpp"
#include "../solvers/gauge.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <thread>

namespace wf::flow {
namespace {
using namespace afv_detail;

constexpr std::size_t record_bytes = 32, page_rows = 4096;
enum class Drop : unsigned char { none, weak, lag, outside, unsupported, coincident, winding_cut };

struct Row {
    Drop drop = Drop::none;
    double weight = 0;
    std::array<double,16> nodes{}, coefficients{};
};

Constraints read_pairs(const Path& file, Shape shape, const Geometry& geometry, double weight,
                       const FibrePairOptions& options, FibrePairCounts* counts,
                       const std::function<bool(Shape)>& support_at,
                       const std::function<void(Constraints&&)>& emit) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    require_constraint_arithmetic();
    require(std::isfinite(weight) && weight > 0, "invalid fibre pair weight");
    require(options.min_weight >= 0 && options.min_weight <= 1, "invalid least fibre pair weight");
    require(options.max_pairs && options.max_pairs <= std::vector<double>().max_size() / 16,
            "invalid fibre pair limit");
    require(options.lag_scales.size() <= 256, "too many fibre pair lag scales");
    for (double scale : options.lag_scales)
        require(std::isfinite(scale) && scale > 0, "invalid fibre pair lag scale");
    require(std::isfinite(options.cut_phase_turns) && options.cut_phase_turns > 0 &&
            std::isfinite(options.cut_min_cosine) && std::abs(options.cut_min_cosine) <= 1,
            "invalid fibre pair winding cut threshold");
    require(std::isfinite(options.soft_phase_turns) && options.soft_phase_turns >= 0 &&
            (options.soft_phase_turns == 0 || options.soft_phase_turns < options.cut_phase_turns),
            "invalid soft fibre pair phase threshold");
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
    if (options.winding_grid) {
        for (std::size_t i = 0; i < 3; ++i)
            require(options.winding_shape[i] >= 2 &&
                    std::isfinite(options.winding_grid->origin[i]) &&
                    std::isfinite(options.winding_grid->spacing[i]) &&
                    options.winding_grid->spacing[i] > 0,
                    "invalid fibre pair winding grid");
    }
    const Shape w_shape = options.winding_grid ? options.winding_shape : shape;
    const Geometry w_geo = options.winding_grid ? *options.winding_grid : geometry;
    std::vector<winding_cut_detail::TileView> tiles;
    tiles.reserve(options.winding.size());
    bool lazy_embedding = false;
    for (const auto& tile : options.winding) {
        tiles.emplace_back(tile, w_shape);
        lazy_embedding = lazy_embedding || bool(tile.embedding_at);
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
    // A single bounded crop backs the paged support callback and lazy NPZ
    // embedding reader. Keep their accesses ordered on one thread.
    const auto threads = (emit || lazy_embedding)
        ? 1 : std::min<std::size_t>(8, host::inspect().threads);
    const std::size_t batch = emit ? page_rows : std::size_t(1) << 16;
    auto finish = [&] {
        const auto n = result.weights.data.size();
        if (!n) return;
        result.nodes.shape = result.coefficients.shape = {n, 16};
        result.nodes.dtype = "<i8";
        result.weights.shape = {n};
        result.targets = {{n}, std::vector<double>(n, 0)};
        result.groups = {{n}, std::vector<double>(n, -1), "<i8"};
        if (emit) {
            emit(std::move(result));
            result = {};
        }
    };

    auto convert = [&](const char* record) {
        float values[7];
        std::uint32_t tag;
        std::memcpy(values, record, 28);
        std::memcpy(&tag, record + 28, 4);
        for (float v : values) require(std::isfinite(v), "non-finite fibre pair value");
        const double w = values[6];
        require(w >= 0 && w <= 1 && (tag & 0xff) <= 1 && !(tag >> 16), "invalid fibre pair record");
        Row row;
        const unsigned lag_idx = (tag >> 8) & 0xff;
        if (!wanted[lag_idx]) { row.drop = Drop::lag; return row; }
        require(options.lag_scales.empty() || lag_idx < options.lag_scales.size(),
                "missing fibre pair lag scale");
        const double lag_scale = options.lag_scales.empty() ? 1.0 : options.lag_scales[lag_idx];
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
                if (options.require_support) {
                    if (mask && term.coefficient && !mask->data[term.index]) row.drop = Drop::unsupported;
                    if (support_at && term.coefficient) {
                        const auto xy = term.index / shape[2];
                        if (!support_at({xy / shape[1], xy % shape[1], term.index % shape[2]}))
                            row.drop = Drop::unsupported;
                    }
                }
                row.nodes[k] = double(term.index);
                row.coefficients[k] = (s == &*x ? 1 : -1) * term.coefficient;
                ++k;
            }
        if (row.drop != Drop::none) return row;
        double wf = 1.0;
        if (!tiles.empty()) {
            Vec wa, wb;
            for (std::size_t d = 0; d < 3; ++d) {
                wa[d] = checked((a[d] - w_geo.origin[d]) / w_geo.spacing[d]);
                wb[d] = checked((b[d] - w_geo.origin[d]) / w_geo.spacing[d]);
            }
            wf = winding_cut_detail::pair_factor(wa, wb, tiles, options.cut_phase_turns,
                                                 options.cut_min_cosine, options.soft_phase_turns,
                                                 options.path_cuts);
        }
        const double eff_w = checked(w * wf);
        if (wf <= 0.0 || eff_w < options.min_weight || !eff_w) {
            row.drop = Drop::winding_cut;
            return row;
        }
        row.weight = checked(checked(weight * lag_scale) * eff_w);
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
                case Drop::winding_cut: ++seen.winding_cut; continue;
                case Drop::none: break;
            }
            require(seen.rows < options.max_pairs, "fibre pair limit exceeded");
            ++seen.rows;
            result.nodes.data.insert(result.nodes.data.end(), row.nodes.begin(), row.nodes.end());
            result.coefficients.data.insert(result.coefficients.data.end(),
                                            row.coefficients.begin(), row.coefficients.end());
            result.weights.data.push_back(row.weight);
            if (emit && result.weights.data.size() == page_rows) finish();
        }
        done += count;
    }
    stream.close();
    require(std::filesystem::file_size(path) == size && (!hash || *hash == digest(path)),
            "fibre pairs changed during import");
    finish();
    if (counts) *counts = seen;
    return result;
}

} // namespace

FibrePairOptions fibre_pair_options(const Recipe& r) {
    FibrePairOptions options;
    options.source_origin = r.fibre_pair_origin;
    options.source_spacing = r.fibre_pair_spacing;
    options.min_weight = r.fibre_pair_floor;
    options.lags = r.fibre_pair_lags;
    options.lag_scales = r.fibre_pair_lag_scales;
    options.require_support = r.fibre_pair_require_support;
    options.max_pairs = r.max_pairs;
    return options;
}

Constraints fibre_pair_constraints(const Path& file, Shape shape, const Geometry& geometry,
                                   double weight, const FibrePairOptions& options,
                                   FibrePairCounts* counts) {
    return read_pairs(file, shape, geometry, weight, options, counts, {}, {});
}

void fibre_pair_pages(const Recipe& r, const std::function<bool(Shape)>& support_at,
                      const std::function<void(Constraints&&)>& emit) {
    require(support_at && emit, "fibre pair page callbacks required");
    read_pairs(r.fibre_pairs.path, r.shape, r.geometry, r.fibre_weight,
               fibre_pair_options(r), nullptr, support_at, emit);
}

} // namespace wf::flow
