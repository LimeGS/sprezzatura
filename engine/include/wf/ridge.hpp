#pragma once
/// @file
/// @brief Ridge graph: link measured fibre centres into open chains.
///
/// Guide: docs/guides/field/native-ridge.md

#include "wf/qual.hpp"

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
    /// Link by a greedy matching of all admissible links, cheapest first,
    /// instead of mutual nearest picks. Both nodes must admit the link.
    bool greedy = false;
    /// A weaker, parallel node within this lateral distance and half a sample along
    /// the fibre of a stronger node is dropped. 0 disables it.
    double thin_lateral = 0;
    /// Chain nodes within this distance of a longer chain are removed, which splits
    /// duplicate tracks of one fibre. 0 disables it. Runs before the bridges.
    double dedup = 0;
    // Bridges join two chain ends across a gap after linking. A reach of 0 disables them.
    double bridge_reach = 0;            ///< Largest gap of a bridge.
    double bridge_turn_degrees = 15.;   ///< Largest angle between the two end directions.
    double bridge_lateral = .25;        ///< Lateral offset per sample of gap.
    double bridge_off_plane = .1;       ///< Offset along the normal per sample of gap.
    double bridge_slack = .5;           ///< Offset that every bridge allows.
    double bridge_tail = 6.;            ///< Arc length that gives the direction of an end.
    double bridge_normal_degrees = 20.; ///< Largest angle between the two end normals.
    double bridge_kink_degrees = 90.;   ///< Largest angle between an end direction and the gap.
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

/// Cuts each curve at the sharpest point of every stretch where the chords over
/// `flank` before and after a point turn by more than `degrees`. Lengths are in the
/// unit of the curves. Pieces shorter than `min_length` vanish. Returns the cuts.
std::size_t ridge_kink_cut(std::vector<QualCurve>& curves, double flank, double degrees, double min_length = 0);

/// Neighbour consensus of all fibres, both families. Lengths are in the unit of the curves.
struct RidgeConsensus {
    double spacing = 0;         ///< Distance between neighbouring sheets; 0 disables the cut.
    double radius = 2.5;        ///< Neighbour search radius, in sheet spacings.
    double window = 3.;         ///< Arc length between the two compared positions, in sheet spacings.
    double step = 2./11.;       ///< Sample spacing along a fibre, in sheet spacings.
    double threshold = .5;      ///< Shift that counts as a sheet change, in sheet spacings.
    double sustain = 1.;        ///< Least arc length of a sustained shift, in sheet spacings.
    double cross_degrees = 45.; ///< Least angle of a neighbour that gives the sheet direction.
    int min_common = 3;         ///< Least neighbours seen at both ends of the window.
    int passes = 2;             ///< Cut passes; each pass reads the curves of the pass before.
    double drop = 1.;           ///< Arc length removed on each side of a cut, in sample steps.
    double min_length = 0;      ///< Least length of a kept piece.
};

/// Cuts each curve where its neighbours shift along the sheet normal by more than
/// `threshold` sheets across `window`, sustained over `sustain`. The normal at a
/// sample is the cross product of the fibre direction and the mean direction of the
/// crossing neighbours. The cut lies where the shift over a short span is largest
/// within the window. Returns the number of cuts.
std::size_t ridge_consensus_cut(std::vector<QualCurve>& curves, const RidgeConsensus& options);

namespace detail {
struct RidgeBridge {
    std::uint32_t other;
    float confidence;
};
std::vector<std::vector<std::uint32_t>> ridge_chains(std::span<const RidgeNode>, const RidgeOptions&,
    std::vector<std::vector<float>>*, std::vector<RidgeBridge>*);
// Cuts retain contiguous point ranges. Track their original offsets for the stream.
std::size_t ridge_kink_cut(std::vector<QualCurve>&, double, double, double, std::vector<std::size_t>&);
std::size_t ridge_consensus_cut(std::vector<QualCurve>&, const RidgeConsensus&, std::vector<std::size_t>&);
}

} // namespace wf::flow
