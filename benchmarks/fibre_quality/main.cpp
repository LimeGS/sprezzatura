#include "quality.hpp"

#include <charconv>
#include <iostream>

namespace {
using namespace fq;
constexpr auto usage = R"(fibre-quality demo --out DIR [--seed N]
fibre-quality score --trace NAME=PATH [--trace NAME=PATH ...] --voxel-um UM --out DIR
  [--reference PATH] [--crop X0 Y0 Z0 X1 Y1 Z1] [--radius VOX]
  [--trace-scale S] [--trace-offset X Y Z] [--reference-scale S] [--reference-offset X Y Z]
  [--field NPY_OR_ZARR] [--sheet-step S] [--field-scale S] [--field-offset X Y Z]
  [--spiral-fit TIFXYZ_ROOT_OR_NPZ] [--sheet-spacing VOX] [--workers N]
If both labellings are present, --field takes precedence.
)";

template<class T> T parse(const std::string& s) {
    T v{};
    auto end = s.data()+s.size();
    auto r = std::from_chars(s.data(),end,v);
    require(r.ec == std::errc{} && r.ptr == end && std::isfinite(v),"invalid number: "+s);
    return v;
}

int run(int argc, char** argv) {
    auto help = [](std::string_view arg){ return arg == "--help" || arg == "-h"; };
    if (argc > 1 && help(argv[1])) { std::cout << usage; return 0; }
    require(argc > 1,usage);
    const std::string cmd = argv[1];
    require(cmd == "demo" || cmd == "score",usage);
    Frame trace_frame, ref_frame, field_frame;
    Path output, reference, field, spiral;
    std::vector<std::pair<std::string,Path>> paths;
    Vec lo{}, hi{};
    bool crop = false;
    double voxel_um = 0, spacing = 0, step = 1;
    size_t workers = 1;
    Scene scene;
    RefParams rp;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            require(++i < argc,"missing argument after "+arg);
            return argv[i];
        };
        auto value = [&] { return parse<double>(next()); };
        auto vec = [&] { return Vec{value(),value(),value()}; };
        if (help(arg)) { std::cout << usage; return 0; }
        if (arg == "--out") output = next();
        else if (cmd == "demo") {
            require(arg == "--seed","unknown option: "+arg);
            scene.seed = parse<uint64_t>(next());
        } else if (arg == "--trace") {
            const auto item = next();
            const auto pos = item.find('=');
            require(pos != std::string::npos && pos && pos+1 < item.size(),"use NAME=PATH");
            paths.emplace_back(item.substr(0,pos),item.substr(pos+1));
        } else if (arg == "--reference") reference = next();
        else if (arg == "--voxel-um") voxel_um = value();
        else if (arg == "--trace-scale") trace_frame.scale = value();
        else if (arg == "--trace-offset") trace_frame.offset = vec();
        else if (arg == "--reference-scale") ref_frame.scale = value();
        else if (arg == "--reference-offset") ref_frame.offset = vec();
        else if (arg == "--field-scale") field_frame.scale = value();
        else if (arg == "--field-offset") field_frame.offset = vec();
        else if (arg == "--field") field = next();
        else if (arg == "--spiral-fit") spiral = next();
        else if (arg == "--sheet-step") step = value();
        else if (arg == "--sheet-spacing") spacing = value();
        else if (arg == "--radius") rp.radius = value();
        else if (arg == "--workers") workers = parse<size_t>(next());
        else if (arg == "--crop") { lo = vec(); hi = vec(); crop = true; }
        else throw std::invalid_argument("unknown option: "+arg);
    }
    require(!output.empty(),"--out is required");
    Row result;
    if (cmd == "demo") {
        auto synthetic = synth(scene);
        auto refs = scene.reference();
        result = evaluate(synthetic.tracers,8.64,&refs,scene.winding(),"synthetic truth",scene.spacing);
        result["planted"] = Json(Row{{"sheet_jumper",number(synthetic.jumps)},
                                     {"lane_switcher",number(synthetic.switches)}});
    } else {
        require(!paths.empty() && voxel_um > 0,"expected --trace and positive --voxel-um");
        require(spacing >= 0 && workers && rp.radius >= 0,"invalid spacing, radius or worker count");
        Tracers tracers;
        for (auto& [name,path] : paths) {
            auto curves = load_any(path,trace_frame);
            if (crop) curves = clip(curves,lo,hi);
            tracers.emplace_back(name,std::move(curves));
        }
        std::optional<Curves> refs;
        if (!reference.empty()) {
            refs = load_any(reference,ref_frame);
            if (crop) {
                if (refs->empty()) refs.reset();
                else *refs = clip(*refs,lo,hi);
            }
        }
        Label label;
        std::string source;
        if (!field.empty()) {
            label = field_label(field,step,field_frame);
            source = "field "+field.filename().string();
        } else if (!spiral.empty()) {
            if (spiral.filename().empty()) spiral = spiral.parent_path();
            label = [project = load_fit(spiral)](const Points& xyz) {
                Values time;
                time.reserve(xyz.size());
                for (Vec p : xyz) time.push_back(project(p).time);
                return time;
            };
            source = "spiral "+spiral.filename().string();
        }
        result = evaluate(tracers,voxel_um,refs ? &*refs : nullptr,label,
                          source,spacing,rp,{},workers);
    }
    write(result,output);
    std::cout << summary(result);
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try { return run(argc,argv); }
    catch (const std::exception& e) {
        std::cerr << "fibre-quality: " << e.what() << '\n';
        return 1;
    }
}
