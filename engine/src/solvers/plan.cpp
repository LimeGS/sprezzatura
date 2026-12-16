#include "error_text.hpp"
#include "wf/plan.h"

#include "arithmetic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

namespace {
using wf::arithmetic::require;
using Index = int64_t;
using Triple = std::array<Index, 3>;
constexpr Index limit = std::numeric_limits<Index>::max();

struct Stop {};

template<class F> int checked(char* error, F operation) noexcept {
    return wf::detail::abi_call(error, "unknown block scheduler failure", [&]() -> int {
        try {
            operation();
            return 0;
        } catch (const Stop&) {
            return 2;
        }
    });
}

size_t colour(const Index* key) {
    return static_cast<size_t>(4 * (key[0] & 1) + 2 * (key[1] & 1) + (key[2] & 1));
}
}  // namespace

struct wf_plan_v1 {
    Triple shape{}, grid{};
    Index chunk{}, halo{}, nodes{1}, blocks{}, batches{};
    bool coloured{};
    std::array<Index, 9> offsets{};  // compressed nonempty colour boundaries
    std::vector<Index> cells;       // flat visitor index for each ordered core
    Index* visit{};

    Index cell(const Index* key) const {
        Index flat = 0;
        for (size_t d = 0; d < 3; ++d) {
            require(key[d] >= 0 && key[d] < grid[d], "chunk key outside the grid");
            flat = flat * grid[d] + key[d];
        }
        return flat;
    }

    Index owner(Index node) const {
        require(node >= 0 && node < nodes, "read outside field");
        Triple key{};
        for (size_t d = 3; d-- > 0;) {
            key[d] = (node % shape[d]) / chunk;
            node /= shape[d];
        }
        return cell(key.data());
    }

    Index boundary(Index batch) const { return coloured ? offsets[static_cast<size_t>(batch)] : batch; }

    Index batch_of(Index block) const {
        if (!coloured) return block;
        if (block == blocks) return batches;
        return std::upper_bound(offsets.begin(), offsets.begin() + batches, block)
               - offsets.begin() - 1;
    }

    void validate(Index budget, Index sweep, Index block) const {
        require(sweep > 0 && sweep <= budget && block >= 0 && block <= blocks,
                "checkpoint cursor exceeds run budget");
        require(boundary(batch_of(block)) == block, "checkpoint cursor lies inside a colour batch");
    }
};

extern "C" int wf_plan_create_v1(const Index shape[3], Index chunk, Index halo,
                                 const Index* keys, Index blocks, int partial, int colours,
                                 Index* ordered, Index* visit, size_t cells,
                                 wf_plan_v1** out, char error[256]) {
    if (out) *out = nullptr;
    return checked(error, [&] {
        require(out && shape && keys && ordered && visit && blocks > 0 &&
                blocks <= limit / 3 && chunk > 0 && halo >= 0, "invalid block plan");
        require((colours == 0 || colours == 8) && (!colours || halo <= chunk) &&
                (halo || blocks == 1), "invalid colour or halo settings");
        auto plan = std::make_unique<wf_plan_v1>();
        auto& p = *plan;
        p.blocks = blocks;
        p.chunk = chunk;
        p.halo = halo;
        p.coloured = colours == 8;
        p.visit = visit;
        Index count = 1;
        for (size_t d = 0; d < 3; ++d) {
            require(shape[d] > 0 && p.nodes <= limit / shape[d], "invalid grid shape");
            p.nodes *= shape[d];
            p.shape[d] = shape[d];
            p.grid[d] = 1 + (shape[d] - 1) / chunk;
            count *= p.grid[d];
        }
        require(cells == static_cast<uint64_t>(count) && cells <= p.cells.max_size() &&
                blocks <= count && (partial || blocks == count), "invalid block order size");

        std::fill_n(visit, cells, -1);
        std::array<Index, 8> sizes{}, next{}, stamp{};
        for (Index i = 0; i < blocks; ++i) {
            const auto* key = keys + 3 * i;
            auto& position = visit[p.cell(key)];
            require(position == -1, "duplicate chunk in block order");
            position = i;
            if (colours) ++sizes[colour(key)];
        }
        // Stable counting sort. Colour IDs can have gaps on thin or partial grids.
        if (colours) {
            for (size_t c = 0; c < static_cast<size_t>(colours); ++c) {
                if (!sizes[c]) continue;
                const auto b = static_cast<size_t>(p.batches);
                stamp[c] = next[c] = p.offsets[b];
                ++p.batches;
                p.offsets[b + 1] = stamp[c] + sizes[c];
            }
        } else {
            p.batches = blocks;
        }
        p.cells.resize(static_cast<size_t>(blocks));
        for (Index i = 0; i < blocks; ++i) {
            const auto* key = keys + 3 * i;
            const auto c = colour(key);
            const auto index = static_cast<size_t>(colours ? next[c]++ : i);
            std::copy_n(key, 3, ordered + 3 * index);
            p.cells[index] = p.cell(key);
            visit[static_cast<size_t>(p.cells[index])] = colours ? stamp[c] : i;
        }
        *out = plan.release();
    });
}

extern "C" void wf_plan_destroy_v1(wf_plan_v1* plan) { delete plan; }

extern "C" int wf_plan_bounds_v1(const wf_plan_v1* p, const Index key[3],
                                 Index bounds[12], char error[256]) {
    return checked(error, [&] {
        require(p && key && bounds, "invalid bounds buffers");
        p->cell(key);
        for (size_t d = 0; d < 3; ++d) {
            const Index low = p->chunk * key[d];
            const Index high = low + std::min(p->shape[d] - low, p->chunk);
            bounds[d] = low;
            bounds[d + 3] = high;
            bounds[d + 6] = std::max(Index{0}, low - p->halo);
            bounds[d + 9] = high + std::min(p->shape[d] - high, p->halo);
        }
    });
}

extern "C" int wf_plan_cursor_v1(const wf_plan_v1* p, Index budget, Index sweep,
                                 Index block, char error[256]) {
    return checked(error, [&] {
        require(p, "missing block plan");
        p->validate(budget, sweep, block);
    });
}

extern "C" int wf_plan_coupling_v1(const wf_plan_v1* p, int opaque, size_t rows, size_t width,
                                   const Index* nodes, const double* coefficients,
                                   const double* weights, const Index* groups,
                                   unsigned* mask, char error[256]) {
    return checked(error, [&] {
        require(p && p->coloured && mask, "coupling requires a colour plan");
        *mask = 0;
        if (opaque) {
            for (Index i = 0; i < p->batches; ++i)
                if (p->boundary(i + 1) - p->boundary(i) > 1) *mask |= 1u << i;
            return;
        }
        require(width && rows <= std::numeric_limits<size_t>::max() / width &&
                (!rows || (nodes && coefficients && weights && groups)), "invalid stencil buffers");
        std::array<std::unordered_map<Index, Index>, 8> first_group_core;
        for (size_t r = 0; r < rows; ++r) {
            require(std::isfinite(weights[r]) && weights[r] >= 0 && groups[r] >= -1,
                    "invalid stencil group or weight");
            if (!weights[r]) continue;
            std::array<Index, 8> first_row_core;
            first_row_core.fill(-1);
            for (size_t i = r * width; i < (r + 1) * width; ++i) {
                if (!coefficients[i]) continue;
                const Index cell = p->owner(nodes[i]);
                const Index stamp = p->visit[cell];
                if (stamp < 0) continue;
                const Index batch = p->batch_of(stamp);
                const auto b = static_cast<size_t>(batch);
                if (*mask & (1u << batch)) continue;
                Index& first = groups[r] < 0 ? first_row_core[b] :
                    first_group_core[b].try_emplace(groups[r], cell).first->second;
                if (first < 0) first = cell;
                if (first != cell) *mask |= 1u << batch;
            }
        }
    });
}

extern "C" int wf_plan_hazard_v1(const wf_plan_v1* p, Index first, Index block,
                                 const Index* nodes, size_t count, int* hazard, char error[256]) {
    return checked(error, [&] {
        require(p && hazard && first >= 0 && first <= block && block < p->blocks &&
                (!count || nodes), "invalid pending read");
        *hazard = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto stamp = p->visit[p->owner(nodes[i])];
            if (stamp >= first && stamp < block) {
                *hazard = 1;
                return;
            }
        }
    });
}

extern "C" int wf_plan_run_v1(wf_plan_v1* p, Index budget, Index sweep, Index block,
                              Index workers, unsigned coupled, int has_policy,
                              wf_plan_callback_v1 callback, void* context, char error[256]) {
    return checked(error, [&] {
        require(p && callback && workers > 0 && workers <= limit / 2 &&
                (p->coloured ? coupled < (1u << p->batches) : workers == 1 && !coupled),
                "invalid scheduler arguments");
        p->validate(budget, sweep, block);
        auto emit = [&](int event, Index current = 0, Index stamp = 0, Index first = 0) {
            const int status = callback(context, event, sweep, current, stamp, first);
            if (status == 1) throw Stop{};
            require(status == 0 || (status == 2 && (event == WF_PLAN_BEGIN || event == WF_PLAN_PREPARE)),
                    "block scheduler callback failed");
            return status == 2;
        };
        emit(WF_PLAN_STOP);
        if (has_policy && (!block || block == p->blocks)) emit(WF_PLAN_POLICY);
        if (block == p->blocks) {
            if (sweep == budget) return;
            ++sweep;
            block = 0;
        }
        bool warm = false;
        for (;;) {
            const bool active = emit(WF_PLAN_BEGIN, block);
            for (Index batch = p->batch_of(block); batch < p->batches; ++batch) {
                const Index start = p->boundary(batch), end = p->boundary(batch + 1);
                const bool guarded = p->coloured && active && (coupled & (1u << batch));
                if (p->coloured) {
                    emit(WF_PLAN_STOP);
                    for (Index i = start; i < end; ++i)
                        p->visit[static_cast<size_t>(p->cells[static_cast<size_t>(i)])] = guarded ? i : start;
                }
                // Frozen batches retain owned outputs until every read finishes.
                // Coupled batches commit as jobs retire, always in input order.
                Index first = start;
                auto retire = [&] {
                    emit(WF_PLAN_COLLECT, first);
                    if (guarded) emit(WF_PLAN_COMMIT, first);
                    ++first;
                };
                for (Index i = start; i < end; ++i) {
                    // At halo <= chunk, equal-colour crops cannot reach another
                    // owned core. Only exterior row reads can depend on a pending job.
                    if (emit(WF_PLAN_PREPARE, i, guarded ? i : start, guarded ? first : i)) {
                        require(guarded && first < i, "unexpected pending read");
                        while (first < i) retire();
                        emit(WF_PLAN_REFRESH, i);
                    }
                    emit(WF_PLAN_SUBMIT, i);
                    // Warm up a single job before parallel dispatch.
                    if (!warm || workers == 1 || i + 1 - first >= 2 * workers) retire();
                    warm = true;
                }
                while (first < end) retire();
                if (!guarded) {
                    emit(WF_PLAN_STOP);
                    for (Index i = start; i < end; ++i) emit(WF_PLAN_COMMIT, i);
                }
            }
            if (has_policy) {
                emit(WF_PLAN_STOP);
                emit(WF_PLAN_POLICY);
            }
            if (sweep == budget) return;
            ++sweep;
            block = 0;
        }
    });
}
