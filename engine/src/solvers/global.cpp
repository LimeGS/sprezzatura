#include "error_text.hpp"
#include "wf/global.h"
#include "wf/field.hpp"

#include "arithmetic.hpp"
#include "field_replay.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>

namespace {
using wf::arithmetic::require;
using Point = std::array<size_t, 3>;

template<class F> int checked(char* error, F operation) noexcept {
    return wf::detail::abi_call(error, "global residual calculation failed", operation);
}

struct Crop {
    Point key{}, lo{}, hi{}, begin{}, end{};
    size_t blocks = 1, nodes = 1, volume = 1;

    explicit Crop(const wf_global_v1& state) {
        require(state.chunk && std::isfinite(state.rtol) && state.rtol > 0,
                "invalid global residual settings");
        require(!state.use_offset || std::abs(state.gauge_offset) <= std::numeric_limits<float>::max(),
                "invalid gauge offset");
        size_t remaining = state.completed;
        for (std::size_t d = 3; d-- > 0;) {
            const auto n = state.shape[d];
            require(n >= 2 && n <= static_cast<size_t>(INT64_MAX) / volume, "invalid global shape");
            volume *= n;
            const auto count = 1 + (n - 1) / state.chunk;
            blocks *= count;
            key[d] = remaining % count;
            remaining /= count;
            const auto low = key[d] * state.chunk;
            const auto high = low + std::min(state.chunk, n - low);
            lo[d] = low - (low != 0);
            hi[d] = high + (high != n);
            begin[d] = low - lo[d];
            end[d] = high - lo[d];
            nodes *= hi[d] - lo[d];
        }
        require(state.completed <= blocks, "invalid global verification cursor");
    }
};

void accumulate(wf_global_v1& state, const wf_field_input_v1& p,
                const wf_field_input_v1& reference, const uint8_t* observed,
                size_t count, wf_global_norm_v1& region,
                const wf::detail::FieldReplay* extra=nullptr,
                const wf::detail::FieldReplay* rhs_extra=nullptr) {
    const Crop crop(state);
    require(state.completed < crop.blocks && p.fixed && p.initial && observed &&
            count == crop.nodes && p.nodes == count && reference.nodes == count &&
            count <= wf::Vector().max_size(), "invalid residual crop buffers");
    for (size_t d = 0; d < 3; ++d)
        require(p.shape_zyx[d] == crop.hi[d] - crop.lo[d] &&
                reference.shape_zyx[d] == p.shape_zyx[d] &&
                p.spacing_xyz[d] == reference.spacing_xyz[d], "mismatched residual geometry");
    require(p.weights == reference.weights && p.target_xyz == reference.target_xyz,
            "residual and reference must share observations");
    wf::Vector fixed(count);
    for (size_t i = 0; i < count; ++i) {
        require(std::isfinite(p.initial[i]) && !std::isinf(p.fixed[i]), "invalid residual values");
        if (std::isfinite(p.fixed[i])) fixed[i] = p.fixed[i];
    }
    const auto residual = wf::detail::replay_residual(p,{p.initial,count},extra,false);
    const auto rhs = wf::detail::replay_residual(reference,fixed,rhs_extra ? rhs_extra : extra,true);
    region = {};
    for (size_t z = crop.begin[0]; z < crop.end[0]; ++z)
        for (size_t y = crop.begin[1]; y < crop.end[1]; ++y)
            for (size_t x = crop.begin[2]; x < crop.end[2]; ++x) {
                const auto i = (z * p.shape_zyx[1] + y) * p.shape_zyx[2] + x;
                region.observed_nodes += observed[i] != 0;
                if (std::isnan(p.fixed[i])) {
                    ++region.free_nodes;
                    region.norm = std::hypot(region.norm, residual[i]);
                    region.rhs_norm = std::hypot(region.rhs_norm, rhs[i]);
                } else {
                    double expected = p.fixed[i];
                    state.fixed_error = std::max(state.fixed_error, std::abs(p.initial[i] - expected));
                    if (state.use_offset && !state.completed && !i) {
                        require(expected == 0, "expected a zero gauge");
                        expected = static_cast<float>(-state.gauge_offset) + state.gauge_offset;
                    }
                    state.storage_error = std::max(state.storage_error, std::abs(p.initial[i] - expected));
                }
            }
    auto& total = state.total;
    require(total.free_nodes <= crop.volume - region.free_nodes &&
            total.observed_nodes <= crop.volume - region.observed_nodes, "invalid region counts");
    total.free_nodes += region.free_nodes;
    total.observed_nodes += region.observed_nodes;
    total.norm = std::hypot(total.norm, region.norm);
    total.rhs_norm = std::hypot(total.rhs_norm, region.rhs_norm);
    require(std::isfinite(total.norm) && std::isfinite(total.rhs_norm) &&
            std::isfinite(state.fixed_error) && std::isfinite(state.storage_error),
            "nonfinite global residual");
    ++state.completed;
    state.relative = total.rhs_norm ? total.norm / total.rhs_norm : (total.norm ? -1.0 : 0.0);
    state.converged = state.completed == crop.blocks && state.storage_error == 0 &&
                      total.norm <= state.rtol * total.rhs_norm;
}
}  // namespace

void wf::detail::replay_global(wf_global_v1& state,const wf_field_input_v1& input,
                               const uint8_t* observed,size_t count,wf_global_norm_v1& region,
                               const FieldReplay& extra) {
    auto next=state;
    accumulate(next,input,input,observed,count,region,&extra);
    state=next;
}

void wf::detail::replay_global(wf_global_v1& state,const wf_field_input_v1& current,
                               const wf_field_input_v1& reference,const uint8_t* observed,
                               size_t count,wf_global_norm_v1& region,
                               const FieldReplay& current_extra,const FieldReplay& rhs_extra) {
    auto next=state;
    accumulate(next,current,reference,observed,count,region,&current_extra,&rhs_extra);
    state=next;
}

extern "C" int wf_global_next_v1(const wf_global_v1* state, size_t key[3], size_t lo[3],
                                 size_t hi[3], char error[256]) {
    return checked(error, [&] {
        require(state && key && lo && hi, "invalid global cursor buffers");
        const Crop crop(*state);
        if (state->completed == crop.blocks) return 2;
        std::copy_n(crop.key.begin(), 3, key);
        std::copy_n(crop.lo.begin(), 3, lo);
        std::copy_n(crop.hi.begin(), 3, hi);
        return 0;
    });
}

extern "C" int wf_global_add_v1(wf_global_v1* state, const wf_field_input_v1* current,
                                const wf_field_input_v1* reference, const uint8_t* observed,
                                size_t count, wf_global_norm_v1* region, char error[256]) {
    return checked(error, [&] {
        require(state && current && reference && region, "missing global residual arguments");
        auto next = *state;
        accumulate(next, *current, *reference, observed, count, *region);
        *state = next;
        return 0;
    });
}
