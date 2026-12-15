#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace wf::flow {

// One measured fibre centre. Positions are samples in XYZ order. The
// direction and the normal are unit vectors with an arbitrary sign.
struct RidgeNode {
    float position[3], direction[3], normal[3], strength;
};

// Lengths are samples. An offset limit grows with the advance along the fibre.
struct RidgeOptions {
    double thin = .6;        // a weaker node this near to a stronger node is dropped
    double reach = 2.6;      // largest distance of a link
    double lateral = .35;    // lateral offset per sample of advance
    double off_plane = .1;   // offset along the sheet normal per sample of advance
    double slack = .1;       // measurement noise allowed on both offsets
    double turn_degrees = 25., normal_degrees = 20.;
};

// The ridge graph links measured nodes and integrates no path. Each side of
// a node picks its nearest admissible node. A link needs the pick of both
// nodes, so each node has at most one link on each side and the components
// are open chains. Returns the node indices of each chain of two or more
// nodes. The result depends on the nodes and their order only.
// With `trust`, each chain node gets the least confidence of its links. The
// confidence of a link is the least remaining share of its four limits,
// from 0 at a limit to 1 for a straight, in-plane link.
std::vector<std::vector<std::uint32_t>> ridge_chains(std::span<const RidgeNode> nodes,
                                                     const RidgeOptions& options = {},
                                                     std::vector<std::vector<float>>* trust = nullptr);

} // namespace wf::flow
