#include "wf/multi_turn.hpp"
#include "wf/multi_turn/turn_cut.hpp"
#include "wf/multi_turn/turn_maps.hpp"
#include "wf/multi_turn/track_3d.hpp"
#include "wf/multi_turn/ct_surfaces.hpp"
#include "wf/multi_turn/ct_raster.hpp"
#include "wf/multi_turn/hybrid.hpp"

namespace wf::flow {

void render_joint_turn_maps(const Path& manifest, const std::string& zero_layer,
                            Array (*read_layer)(const char*), const std::string& mode) {
    turn_maps::render(manifest, zero_layer, read_layer, mode);
}

void run_joint_track_3d(const Path& manifest, bool guard, double ct_floor_minimum,
                        bool recovery, double recovery_limit, bool paired) {
    track_3d::track(manifest, guard, ct_floor_minimum, recovery, recovery_limit, paired);
}

void run_joint_ct_surfaces(const Path& manifest, double ct_floor_minimum) {
    ct_surfaces::run(manifest, ct_floor_minimum);
}

void run_joint_hybrid(const Path& manifest, const Path& base_dir, const Path& material_dir,
                      double limit) {
    hybrid::run(manifest, base_dir, material_dir, limit);
}

} // namespace wf::flow
