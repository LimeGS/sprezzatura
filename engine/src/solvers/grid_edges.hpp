#pragma once

#include "wf/grid.hpp"

namespace wf::detail {
// Visit descending low nodes within an axis. At every interior node the
// outgoing contribution then precedes the incoming one, as in _FieldOperator.
template<class F> void edges(ShapeZYX shape, std::size_t n, F visit) {
    std::size_t stride = n, end = 0;
    for (std::size_t a = 0; a < 3; ++a) {
        stride /= shape[a];
        const auto count = n - n / shape[a];
        if (count == 0) continue;
        end += count;
        auto edge = end;
        for (auto block = n; block; block -= stride * shape[a]) {
            const auto first = block - stride * shape[a];
            for (auto hi = block; hi > first + stride; --hi)
                visit(--edge, hi - stride - 1, hi - 1, a);
        }
    }
}
}  // namespace wf::detail
