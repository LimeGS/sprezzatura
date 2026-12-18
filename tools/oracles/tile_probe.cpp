// Candidate-side adapter only. The checker runs in a separate executable.
#include "wf/tile_merge.hpp"

#include <cmath>
#include <iostream>
#include <numbers>
#include <nlohmann/json.hpp>

int main() try {
    using namespace wf::flow;
    using Json = nlohmann::json;
    const Shape shape{9, 9, 128};
    auto truth = [](double x) { return 2.125 - x/16; };
    std::vector<Tile> tiles;
    for (size_t start : {0, 48}) {
        Tile tile{{0, 0, start}, {{9, 9, 80}, {}}, {{9, 9, 80}, {}}};
        for (int z = 0; z < 9; ++z)
            for (int y = 0; y < 9; ++y)
                for (size_t x = start; x < start+80; ++x) {
                    const double drift = 0.25 + (z-4)/1024.0 - (y-4)/512.0 + (x-63.5)/16384;
                    tile.field.data.push_back((start ? -1 : 1)*truth(x) + drift);
                    tile.mask.data.push_back(!(z == 1 && y == 1 && x == 59) &&
                                             !(start && !z && !y && x == 48));
                }
        tiles.push_back(std::move(tile));
    }
    Array prior{{5, 5, 65}, {}}, phase{{9, 9, 128}, {}};
    for (int i = 0; i < 5*5*65; ++i) prior.data.push_back(truth(2*(i%65)));
    for (int i = 0; i < 9*9*128; ++i)
        phase.data.push_back(float((1 + std::cos(2*std::numbers::pi*(truth(i%128)-0.25)))/2));
    MergeOptions opts;
    opts.phase = &phase;
    opts.prior_geometry = Geometry{{0, 0, 0}, {4, 4, 4}};
    const auto r = merge_tiles(tiles, shape, {{0, 0, 0}, {2, 2, 2}}, prior, 16, opts);
    Json pairs = Json::array();
    for (const auto& seam : r.seams)
        pairs.push_back({{"first", seam.first}, {"second", seam.second}, {"nodes", seam.nodes},
                         {"p95_abs_dW", seam.p95}, {"over_half_winding", seam.over_half}});
    const Json report{
        {"shape", r.field.shape}, {"mask_shape", r.mask.shape}, {"field", r.field.data},
        {"mask", r.mask.data}, {"stored_nodes", r.stored}, {"observed_nodes", r.observed},
        {"signs", r.signs}, {"anchors", r.anchors}, {"components", r.components},
        {"frustrated", r.frustrated}, {"pairs", r.pairs}, {"coefficients", r.affine},
        {"rms_before", r.worst_rms_before}, {"rms_after", r.worst_rms_after},
        {"seams", pairs}, {"worst_seam_p95_abs_dW", r.worst_p95_abs_dW},
        {"levels", r.levels}, {"phase_offset", r.phase_offset.value()}};
    std::cout << report.dump() << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
