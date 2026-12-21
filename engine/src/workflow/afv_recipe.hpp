// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "wf/json.hpp"
#include "wf/afv.hpp"
#include "wf/pipeline.hpp"

#include <cmath>
#include <stdexcept>

namespace wf::flow {

void afv_recipe_pages(const Recipe&, AfvOptions, const std::function<void(Constraints&&)>&);

inline void check_afv_path(const std::string& key,const Json& spec) {
    if ((key=="afv" || key=="geometry") && !spec.is_string() &&
        !(spec.is_object() && spec.has("path") && spec.at("path").is_string()))
        throw std::invalid_argument("expected "+key+" path or path object");
}

inline void parse_afv_cuts(const Json& f,Recipe& r,bool aligned,bool embedding) {
    r.winding_cuts=f.has("winding_cuts") ? f.at("winding_cuts").boolean() : aligned;
    if (f.has("cut_min_cosine") && !embedding)
        throw std::invalid_argument("cut_min_cosine requires at least one embedding");
    if ((r.winding_cuts && !aligned) ||
        (!r.winding_cuts && (f.has("cut_phase_turns") || f.has("cut_min_cosine"))))
        throw std::invalid_argument("winding cuts require AFV and aligned predictions");
    r.cut_phase_turns=f.has("cut_phase_turns") ? f.at("cut_phase_turns").number() : 0.45;
    r.cut_min_cosine=f.has("cut_min_cosine") ? f.at("cut_min_cosine").number() : 0.25;
    if (!(r.cut_phase_turns>0 && std::isfinite(r.cut_phase_turns) && std::abs(r.cut_min_cosine)<=1))
        throw std::invalid_argument("invalid AFV cut threshold");
}

inline void parse_afv_terms(const Json& fibres, Recipe& recipe) {
    recipe.fibre_weight=afv_weight(fibres.has("profile") ? fibres.at("profile").str() : "recipe-v1");
    if (fibres.has("weight")) recipe.fibre_weight=fibres.at("weight").number();
    if (!std::isfinite(recipe.fibre_weight) || recipe.fibre_weight<=0)
        throw std::invalid_argument("invalid AFV weight");
    if (fibres.has("source")) recipe.afv_source=fibres.at("source").str();
    if (fibres.has("max_pairs")) recipe.max_pairs=fibres.at("max_pairs").size_value();
    if (!recipe.max_pairs || recipe.max_pairs>(std::size_t{1}<<53))
        throw std::invalid_argument("invalid AFV pair limit");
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
