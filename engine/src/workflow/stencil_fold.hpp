#pragma once

#include "wf/grid.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace wf::flow::stencil_detail {
inline bool same_weights(const Stencil& a, const Stencil& b) {
    for (auto term : a) {
        if (!term.coefficient) continue;
        if (std::none_of(b.begin(), b.end(), [&](Term other) {
            return term.index == other.index && term.coefficient == other.coefficient;
        })) return false;
    }
    return true;
}

// Match the resident solver's exact coalescing contract before deciding
// whether any absolute term constrains a uniform shift.
inline double exact_sum(std::span<const double> terms) {
    std::vector<double> parts;
    for (double x:terms) {
        std::size_t keep=0;
        for (double y:parts) {
            if (std::abs(x)<std::abs(y)) std::swap(x,y);
            const double sum=x+y;
            if (!std::isfinite(sum)) throw std::invalid_argument("coefficient overflow");
            if (const auto low=y-(sum-x)) parts[keep++]=low;
            x=sum;
        }
        parts.resize(keep);
        if (x) parts.push_back(x);
    }
    double sum=0;
    for (auto i=parts.rbegin();i!=parts.rend();++i) {
        double y=*i;
        if (std::abs(y)>std::abs(sum)) std::swap(y,sum);
        const auto next=sum+y;
        if (!std::isfinite(next) || y!=next-sum)
            throw std::invalid_argument("inexact repeated coefficient");
        sum=next;
    }
    return sum;
}

// Report each nonzero source column in sorted order. For a repeated
// column retain the first occupied slot even if the exact sum is zero.
template<class Nodes, class Emit>
void fold(const Nodes& nodes, std::span<const double> original,
          std::size_t begin, std::size_t width, Emit emit) {
    using Slot=std::pair<std::size_t,std::vector<double>>;
    std::map<std::size_t,Slot> slots;
    for (auto j=begin;j<begin+width;++j) {
        if (!std::isfinite(original[j])) throw std::invalid_argument("invalid coefficient");
        if (!original[j]) continue;
        auto& [first,values]=slots[static_cast<std::size_t>(nodes[j])];
        if (values.empty()) first=j;
        values.push_back(original[j]);
    }
    for (const auto& [node,slot]:slots) {
        const auto& [first,values]=slot;
        emit(node,first,values.size()==1 ? values.front() : exact_sum(values));
    }
}
} // namespace wf::flow::stencil_detail
