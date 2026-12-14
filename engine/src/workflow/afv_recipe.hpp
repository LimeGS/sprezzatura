// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "wf/json.hpp"
#include "wf/pipeline.hpp"

#include <cmath>
#include <stdexcept>

namespace wf::flow {

inline void parse_afv_lags(const Json& fibres, Recipe& recipe) {
    if (!fibres.has("lags_um")) {
        if (fibres.has("long_weight")) throw std::invalid_argument("long_weight requires lags_um");
        return;
    }
    const auto& lags=fibres.at("lags_um").array();
    if (lags.empty() || lags.size()>64) throw std::invalid_argument("expected 1 to 64 AFV lags");
    for (const auto& entry:lags) {
        const double lag=entry.number();
        if (!std::isfinite(lag) || !(lag/2>0)) throw std::invalid_argument("invalid AFV lag");
        recipe.lags_um.push_back(lag);
    }
    if (fibres.has("long_weight")) recipe.long_weight=fibres.at("long_weight").number();
    if (!std::isfinite(recipe.long_weight) || recipe.long_weight<=0)
        throw std::invalid_argument("invalid AFV long weight");
}

} // namespace wf::flow
