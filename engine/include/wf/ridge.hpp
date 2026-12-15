#pragma once
/// @file
/// @brief Ridge graph: link measured fibre centres into open chains.
///
/// Guide: docs/guides/field/native-ridge.md

#include <cstdint>
#include <span>
#include <vector>

namespace wf::flow {

/// One measured fibre centre. Positions are samples in XYZ order. The
/// direction and the normal are unit vectors with an arbitrary sign.
struct RidgeNode {
    float position[3];   ///< Centre in samples, XYZ.
    float direction[3];  ///< Unit fibre direction, arbitrary sign.
    float normal[3];     ///< Unit sheet normal, arbitrary sign.
    float strength;      ///< Ridge strength; stronger nodes win thinning.
};

/// Lengths are samples. An offset limit grows with the advance along the fibre.
struct RidgeOptions {
    double thin = .6;        ///< A weaker node this near to a stronger node is dropped.
    double reach = 2.6;      ///< Largest distance of a link.
    double lateral = .35;    ///< Lateral offset per sample of advance.
    double off_plane = .1;   ///< Offset along the sheet normal per sample of advance.
    double slack = .1;       ///< Measurement noise allowed on both offsets.
    double turn_degrees = 25.;    ///< Largest turn of the fibre direction across a link.
    double normal_degrees = 20.;  ///< Largest turn of the sheet normal across a link.
};

/// The ridge graph links measured nodes and integrates no path. Each side of
/// a node picks its nearest admissible node. A link needs the pick of both
/// nodes, so each node has at most one link on each side and the components
/// are open chains. Returns the node indices of each chain of two or more
/// nodes. The result depends on the nodes and their order only.
/// With `trust`, each chain node gets the least confidence of its links. The
/// confidence of a link is the least remaining share of its four limits,
/// from 0 at a limit to 1 for a straight, in-plane link.
std::vector<std::vector<std::uint32_t>> ridge_chains(std::span<const RidgeNode> nodes,
                                                     const RidgeOptions& options = {},
                                                     std::vector<std::vector<float>>* trust = nullptr);

} // namespace wf::flow
