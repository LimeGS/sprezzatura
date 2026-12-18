#include "drivers.hpp"
#include "npz.hpp"
#include "wf/arrays.hpp"

namespace quant {
void save_ct(const Path& path,std::string_view bytes,size_t side) {
    require(bytes.size() == side*side*side,"invalid CT cube");
    auto raw = reinterpret_cast<const unsigned char*>(bytes.data());
    wf::flow::save_array(path,{{side,side,side},std::vector<double>(raw,raw+bytes.size())},"|u1");
}

Tile tile(Maps maps,size_t side,double pitch,int power) {
    require(side >= 2 && side <= 512 && positive(pitch) && (power == 1 || power == 2),"invalid tile geometry");
    const size_t n = side*side*side;
    require(maps.size() == 5*n,"expected a single Winding map");
    for (float x : maps) if (!std::isfinite(x)) throw std::invalid_argument("nonfinite winding map");
    Tile t;
    t.phase.assign(maps.begin()+n,maps.begin()+2*n);
    t.probability.resize(n);
    t.feather.resize(n);
    t.gradient.resize(3*n);
    t.normal.resize(3*n);
    const Shape strides{1,side,side*side};
    std::vector<double> normal(3*n);
    for (size_t i=0; i<n; ++i) {
        t.probability[i] = 1.f/(1.f+std::exp(-maps[i]));
        double feather = 1;
        float length = 0;
        for (int k=0; k<3; ++k) {
            const auto stride = strides[k], coord = i/stride%side;
            const auto lo = coord ? i-stride : i, hi = coord+1 < side ? i+stride : i;
            t.gradient[3*i+k] = (double(t.phase[hi])-t.phase[lo])/(((hi-lo)/stride)*pitch);
            feather *= std::clamp((std::min(coord,side-1-coord)+.5)/std::clamp(side/4.,1.,16.),.001,1.);
            const auto x = maps[(2+k)*n+i];
            length += x*x;
        }
        t.feather[i] = float(feather);
        if (power == 2) t.feather[i] *= t.feather[i];
        double squared = 0;
        for (int k=0; k<3; ++k) {
            auto& x = normal[3*i+k];
            x = maps[(2+k)*n+i]/std::max(1e-6f,std::sqrt(length));
            squared += x*x;
        }
        for (int k=0; k<3; ++k) normal[3*i+k] = squared > 1e-16 ? normal[3*i+k]/std::sqrt(squared) : 0;
    }
    // Orient against a radius-four Gaussian with nearest border extension.
    double weights[9], total = 0;
    for (int j=-4; j<=4; ++j) total += weights[j+4] = std::exp(-.5*j*j);
    for (auto& w : weights) w /= total;
    auto smooth = t.gradient;
    std::vector<double> next(3*n);
    for (auto stride : {side*side,side,size_t(1)}) {
        for (size_t i=0; i<n; ++i) {
            const int coord = int(i/stride%side);
            for (int k=0; k<3; ++k) {
                double value = 0;
                for (int j=-4; j<=4; ++j) {
                    auto index = i-coord*stride+std::clamp(coord+j,0,int(side)-1)*stride;
                    value += weights[j+4]*smooth[3*index+k];
                }
                next[3*i+k] = value;
            }
        }
        next.swap(smooth);
    }
    Sum orientation;
    for (size_t i=0; i<n; ++i) {
        double dot = 0;
        for (int k=0; k<3; ++k) dot += smooth[3*i+k]*normal[3*i+k];
        next[i] = dot;
        orientation += std::max(.001f,t.probability[i])*dot;
    }
    for (size_t i=0; i<n; ++i) {
        bool flip = std::abs(next[i]) > 1e-6 ? next[i] < 0 : orientation.value() < 0;
        for (int k=0; k<3; ++k) t.normal[3*i+k] = float(normal[3*i+k]*(flip ? -1 : 1));
    }
    return t;
}

void stage_tile(const Path& root,Json recipe,const Tile& t,int sign) {
    const auto& grid = recipe.at("grid");
    const auto& spacing = grid.at("spacing_xyz");
    const auto shape = shape3(grid.at("shape_zyx"));
    const auto side = shape[0];
    require(side <= 512 && side >= 2 && shape == Shape{side,side,side} &&
            t.phase.size() == side*side*side && (sign == 1 || sign == -1),"invalid tile");
    fresh(root);
    const auto file = root/"tile.npz";
    wf::nn::Npz archive;
    auto add = [&](const std::string& name,const auto& values,bool vector = false) {
        std::vector<size_t> dims{side,side,side};
        if (vector) dims.push_back(3);
        require(values.size() == t.phase.size()*(vector ? 3 : 1),"invalid tile member");
        archive.add(name,sizeof(values[0]) == 4 ? "<f4" : "<f8",dims,values.data(),values.size()*sizeof(values[0]));
    };
    add("surface_prob",t.probability);
    add("phase",t.phase);
    add("grad_phi_xyz",t.gradient,true);
    add("normal_xyz",t.normal,true);
    add("feather",t.feather);
    auto bytes = archive.finish();
    write_bytes(file,{reinterpret_cast<const char*>(bytes.data()),bytes.size()});
    Json entry{{"id","sample"},{"origin_xyz",grid.value("origin_xyz",Json::array({0,0,0}))},
               {"shape_zyx",shape},{"path","tile.npz"},{"sha256",hash_file(file)}};
    save(root/"manifest.json",{{"schema","winding-tiles-v1"},{"frame",recipe.at("frame")},{"spacing_xyz",spacing},
                               {"voxel_um",spacing.at(0)},{"tile_signs",{sign}},{"tiles",Json::array({entry})}});
    recipe["winding_manifest"] = fs::absolute(root/"manifest.json").string();
    save(root/"recipe.json",recipe);
}

Json reconstruct(const Path& binary,const Path& root) {
    for (auto action : {"run"s,"verify"s}) {
        Names cmd{binary.string(),action};
        if (action == "run") cmd.insert(cmd.end(),{"--config",(root/"recipe.json").string()});
        cmd.insert(cmd.end(),{"--output",(root/"run").string()});
        auto log = root/(action+".stderr");
        if (process(cmd,"/dev/null",root/(action+".stdout"),log,Json::object(),root))
            return {{"status",action+"_failed"},{"reason",tail(log)}};
    }
    return {{"status","verified"}};
}
} // namespace quant
