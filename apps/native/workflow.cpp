#include "wf/pipeline.hpp"
#include "event_limits.hpp"
#include "stream_devices.hpp"
#include "wf/calibration.hpp"
#include "wf/correction.hpp"
#include "wf/crossings.hpp"
#include "wf/uvw.hpp"
#include "wf/spiral_quality.hpp"
#include "wf/surface_audit.hpp"
#include "wf/recovery.hpp"
#include "wf/range.hpp"
#include "wf/disk.hpp"
#include "wf/lasagna_export.hpp"
#include "wf/guide.hpp"
#include "wf/topology.hpp"
#include "wf/surface_charts.hpp"
#include "wf/handles.hpp"
#include "wf/chart_checkpoint.hpp"
#include "wf/pyramid.hpp"
#include "wf/arrival.hpp"
#include "wf/uvw_query.hpp"
#include "wf/split_afv.hpp"
#include "wf/evaluation.hpp"
#include "wf/splice.hpp"
#include "wf/arrays.hpp"
#include "wf/fetch.hpp"
#include "wf/render.hpp"
#include "wf/sheets.hpp"
#include "wf/scroll.hpp"
#include "wf/sweeps.hpp"
#include "wf/stream_verify.hpp"
#include "wf/inference.hpp"
#include "wf/infer_tiles.hpp"
#include "wf/fibre_stream.hpp"
#include "wf/winding_stream.hpp"
#include "wf/volume.hpp"
#include "wf/prepare_grid.hpp"
#include "wf/reconstruct.hpp"
#include "worker.hpp"
#include "worker_queue.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <thread>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <limits>
#include <signal.h>
#include <system_error>
#include <unistd.h>
#include <fstream>
#include <map>
#include <iostream>
#include <ostream>
#include <set>
#include <stdexcept>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#ifdef SPREZZATURA_SDK
#include "sprezzatura/sprezzatura.h"
#include <dlfcn.h>
#include <cstdlib>
#include <locale>
#include <mutex>
#include <sstream>

int prepared_sdk(int, char**, std::ostream&, const std::atomic<int>&);
#else
int prepared_main(int, char**);
#endif
namespace wf::flow {
int workflow_mcp(const std::filesystem::path&,const std::string&);
}
namespace {
using namespace wf::flow;
namespace fs=std::filesystem;
std::atomic<int> stopped{0};
static_assert(std::atomic<int>::is_always_lock_free);
#ifndef SPREZZATURA_SDK
bool set_signal_handler(int sig,void (*handler)(int)) {
    struct sigaction action{};
    action.sa_handler=handler;
    sigemptyset(&action.sa_mask);
    return ::sigaction(sig,&action,nullptr)==0;
}

// The first SIGINT or SIGTERM requests a pause at the next checkpoint. A
// second one ends the process at once: staged work is never published, so
// committed checkpoints stay valid.
void signal_stop(int sig) {
    const int saved_errno=errno;
    if (stopped.exchange(sig,std::memory_order_relaxed)) {
        struct sigaction dfl{};
        dfl.sa_handler=SIG_DFL;
        (void)sigemptyset(&dfl.sa_mask);
        (void)::sigaction(sig,&dfl,nullptr);
        (void)::raise(sig);
        errno=saved_errno;
        return;
    }
    static constexpr char note[]=
        "sprezzatura: stopping at the next checkpoint; send the signal again to exit now\n";
    [[maybe_unused]] auto n=::write(2,note,sizeof(note)-1);
    errno=saved_errno;
}
#endif

// Classify a failure for the event log and stderr. The exit code stays 1.
// resource: out of memory, disk or descriptors; free them and resume.
// io: another system or file error. input: a rejected argument or input.
std::string error_class(const std::exception& e) {
    if (dynamic_cast<const std::bad_alloc*>(&e)) return "resource";
    if (dynamic_cast<const std::ios_base::failure*>(&e)) return "io";
    if (const auto* s=dynamic_cast<const std::system_error*>(&e)) {
        const auto& c=s->code();
        if (c.category()==std::generic_category() || c.category()==std::system_category())
            switch (c.value()) {
                case ENOSPC: case EDQUOT: case ENOMEM: case EMFILE: case ENFILE: return "resource";
                default: break;
            }
        return "io";
    }
    if (dynamic_cast<const std::invalid_argument*>(&e)) return "input";
    return "failure";
}

std::string error_text(const std::exception& e) {
    std::string text=e.what();
    if (dynamic_cast<const std::bad_alloc*>(&e)) text="out of memory ("+text+")";
    // A stream reports only "iostream error". Add the last system error.
    if (dynamic_cast<const std::ios_base::failure*>(&e) && errno)
        text+=" (last system error: "+std::string(std::strerror(errno))+")";
    return text;
}

constexpr auto help=R"(Sprezzatura | native scientific workflows
  sprezzatura doctor
  sprezzatura resources inspect --json
  sprezzatura mcp --root DIRECTORY
  sprezzatura worker --root DIRECTORY --assignment JOB.json
  sprezzatura worker --root DIRECTORY --queue SUBDIR [--once]
  sprezzatura sheets --config RECIPE.json --output DIR [--iterations N]
  sprezzatura demo --output NEW_DIR
  sprezzatura reconstruct --ct CT --voxel-um X --output DIR [flags] (see reconstruct --help)
  sprezzatura plan --config RECIPE.json
  sprezzatura run --config RECIPE.json --output NEW_DIR [--until STAGE] [--iterations N]
  sprezzatura run --source CT --voxel-um X --frame NAME --sheet-step X --calibration TEXT
                  --output NEW_DIR [--level X] [--pitch-um X] [--fibres AFV] [--fibres-geometry JSON]
  sprezzatura prepare|field|mesh|flatten|render --config RECIPE.json --output NEW_DIR
  sprezzatura prepared build --config RECIPE.json --output NEW_DIR [--native-iterations N]
  sprezzatura [prepared] resume --output DIR [--until STAGE] [--iterations N]
  sprezzatura [prepared] verify --output DIR [--chunk N]
  sprezzatura status --output DIR
  sprezzatura monitor --output DIR | --log FILE [--once] [--interval SECONDS]
  sprezzatura report --output DIR | --log FILE
  sprezzatura infer|infer-tiles --config RECIPE.json --provider ABS_PATH --checkpoint FILE
                     --model winding-surface|sd2 [--device cpu|cuda:N] --output NEW_DIR
  sprezzatura fibres --config FIBRES.json [--provider ABS_PATH] --checkpoint FILE [--precision-profile FILE]
                     [--device auto|cuda:0[,cuda:1...]] --output NEW_DIR
  sprezzatura winding --config WINDING.json [--provider ABS_PATH] --checkpoint FILE [--precision-profile FILE]
                      [--device auto|cuda:0[,cuda:1...]] --output SCROLL_PLAN_DIR
  sprezzatura scroll plan --config FILE
  sprezzatura scroll prepare --config FILE --output DIR
  sprezzatura scroll run --config VOLUME.json --output DIR [--sweeps N]
  sprezzatura scroll solve --config FILE --output DIR [--sweeps N] [--keep-sweeps K]
  sprezzatura scroll tiles --config FILE --output DIR [--iterations N]
  sprezzatura scroll verify --output MERGED_DIR [--chunk N]
  sprezzatura scroll verify --config SOLVE.json --output SWEEP_DIR
  sprezzatura scroll merge --config RECIPE.json --output NEW_DIR
  sprezzatura prepare-chart --config FILE --output NEW_DIR
  sprezzatura export-lasagna --config FILE --output NEW_DIR
  sprezzatura tifxyz-guide --config FILE --output NEW_DIR
  sprezzatura field-topology --config FILE --output NEW_DIR
  sprezzatura split-charts --config FILE --output NEW_DIR
  sprezzatura cut-handles --input FILE --output NEW_DIR [--collar F]
  sprezzatura recover-chart --config FILE --output NEW_DIR
  sprezzatura recover-tiles --config FILE --output NEW_DIR
  sprezzatura build-pyramid --component DIR --output NEW_DIR
  sprezzatura decimate-obj --input FILE --factor N --output NEW_DIR
  sprezzatura solve-arrival --config FILE --output NEW_DIR
  sprezzatura query-uvw --config FILE --output NEW_DIR
  sprezzatura split-afv --config FILE --output NEW_DIR
  sprezzatura export-afv --config FILE --output NEW_DIR
  sprezzatura split-fibres --config FILE --output NEW_DIR
  sprezzatura split-geometry --config FILE --output NEW_DIR
  sprezzatura splice-turns --config FILE --output NEW_DIR
  sprezzatura extract-range|join-ranges|cut-range --config FILE --output NEW_DIR
  sprezzatura recover-field --config FILE --output NEW_DIR
  sprezzatura spiral-quality|audit-surface --config FILE --output NEW_DIR
  sprezzatura calibrate-spiral|correct-field --config FILE --output NEW_DIR
  sprezzatura export-spiral-crossings|export-uvw --config FILE --output DIR
  sprezzatura export-sheets --config RECIPE.json --output NEW_DIR
  sprezzatura verify-tifxyz --source TIFXYZ_DIR
  sprezzatura fetch-zarr --config MANIFEST.json --output CACHE [--online]
  sprezzatura inspect --source ARRAY
  sprezzatura hash --source FILE_OR_DIR
  sprezzatura wfrows --help

All inputs are local unless explicit fetch is enabled. A run never falls back
to another numerical backend. monitor and report read the local event log only.
Exit 5 from monitor means an active warning and exit 6 a failed or lost run. Prepared session budgets are absolute. Exit 3
from verify means paused. Exit 4 from scroll verify means a merged or refined field failed the global tolerance. Physical review always requires separate evidence.
)";

#ifdef SPREZZATURA_SDK
// The in-process SDK binds receipts to the shared library that holds this code.
std::string binary_hash() {
    static const std::string digest=[] {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<const void*>(&sz_abi_version_v1),&info) || !info.dli_fname)
            throw std::runtime_error("cannot locate the SDK library");
        return file_hash(fs::canonical(info.dli_fname));
    }();
    return digest;
}
#else
std::string binary_hash() {
#ifdef __linux__
    return file_hash(fs::canonical("/proc/self/exe"));
#elif defined(__APPLE__)
    std::uint32_t n=0;
    _NSGetExecutablePath(nullptr,&n);
    std::string path(n,'\0');
    if (_NSGetExecutablePath(path.data(),&n)!=0) throw std::runtime_error("cannot locate binary");
    return file_hash(fs::canonical(path.c_str()));
#else
    throw std::runtime_error("cannot bind executable on this platform");
#endif
}
#endif

using Error=std::invalid_argument;
struct Args {
    std::map<std::string,std::string> values;
    Args(int argc,char** argv,int start) {
        for (int i=start; i<argc; ++i) {
            std::string key=argv[i], value;
            if (key=="--online" || key=="--once" || key=="--spiral" ||
                key=="--stitch" || key=="--spill-rows" || key=="--audit") value="true";
            else {
                if (!key.starts_with("--")) throw Error("expected --key value, got "+key);
                ++i;
                if (i>=argc || std::string_view(argv[i]).starts_with("--"))
                    throw Error("expected --key value, got "+key);
                value=argv[i];
            }
            if (key=="--native-iterations") key="--iterations";
            if (value.empty() || !values.emplace(key,value).second) throw Error("invalid or duplicate "+key);
        }
    }
    bool has(const std::string& k) const { return values.contains(k); }
    std::string take(const std::string& k) {
        auto item=values.extract(k);
        if (!item) throw Error("missing "+k);
        return item.mapped();
    }
    void check() const {
        if (!values.empty()) throw Error("unsupported option: "+values.begin()->first);
    }
};

// The model worker of the fibre and the winding stream when no --provider is given: the
// native worker sprezzatura-nn beside this program, or in the bin directory beside its
// directory. SPREZZATURA_PROVIDER names another worker.
std::string model_worker(Args& args) {
#ifndef SPREZZATURA_SDK
    // CLI only. Never change process-wide variables in an SDK host.
    if (args.has("--precision-profile")) {
        const auto file = args.take("--precision-profile");
        if (file.empty() || !std::filesystem::is_regular_file(file))
            throw Error("expected a precision profile file");
        const auto path = std::filesystem::absolute(file);
        if (::setenv("SPREZZATURA_NN_PRECISION_PROFILE", path.c_str(), 1) != 0)
            throw Error("cannot configure precision profile");
    }
#endif
    if (args.has("--provider")) return args.take("--provider");
    if (const char* named=std::getenv("SPREZZATURA_PROVIDER"); named && *named) return named;
    Path self;
#ifdef SPREZZATURA_SDK
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&sz_abi_version_v1),&info) && info.dli_fname) self=info.dli_fname;
#elif defined(__linux__)
    self="/proc/self/exe";
#elif defined(__APPLE__)
    std::uint32_t n=0;
    (void)_NSGetExecutablePath(nullptr,&n);
    std::string path(n,'\0');
    if (_NSGetExecutablePath(path.data(),&n)==0) self=path.c_str();
#endif
    std::error_code error;
    const Path home=fs::canonical(self,error).parent_path();
    if (!error)
        for (const Path& worker : {home/"sprezzatura-nn", home.parent_path()/"bin"/"sprezzatura-nn"})
            if (fs::is_regular_file(worker,error)) return worker.string();
    throw Error("missing --provider: no sprezzatura-nn beside this program");
}

std::string inspect(const Path& path) {
    const auto shape=array_shape(path);
    std::string result=R"({"shape":[)";
    for (std::size_t i=0; i<shape.size();++i) {
        if (i) result+=',';
        result+=std::to_string(shape[i]);
    }
    return result+"]}";
}

constexpr auto reconstruct_help=R"(sprezzatura reconstruct --ct CT --voxel-um X --output DIR [options]
  Region:   --z-range Z0:Z1 | --crop Z0:Z1,Y0:Y1,X0:X1  --origin X,Y,Z
            --frame NAME  --calibration TEXT  --sheet-step X  --threshold X
  Models:   --wsm FILE [--wsm-sha256 HEX|wsm-v3] [--wsm-window N] [--wsm-overlap N]
            [--wsm-batch N] [--wsm-ratio N] [--wsm-air-max X]
            --fibres-model FILE [--fibres-sha256 HEX|fibre-v2] [--tracer ridge|qual]
            [--fibres-window N] [--fibres-border N] [--fibres-batch N]
            [--fibres-precision fp32|bf16] [--sheet-spacing-um X] [--pair-lags A,B,...]
            --fibres-afv FILE [--fibres-geometry JSON]
            --provider ABS_PATH  --device cpu|auto|cuda:0[,cuda:1...]  --solver-device DEV
  Field:    --field-spacing-um X  --chunk N  --halo N  --preconditioner NAME
            --rtol X  --maxiter N  --local-rtol X  --local-maxiter N  --sweeps N  --spill-rows
  Guards:   --guards off|safe  --robust-delta X  --min-normal-rate X  --unobserved-weight X
            --jump-guard-turns X  --min-target-cosine X  --max-sheet-fraction X
  Surface:  --level X | --levels A,B,...  --slab-cells N  --pitch-um X  --offsets A,B,...
            --flatten lscm|slim|cuda-slim [--cudss LIB]
            --spiral [--turns N] [--umbilicus X,Y,Z;X,Y,Z] [--handedness 1|-1]
            [--phase X] [--columns N] [--stitch] [--stitch-tolerance-um X]
  Audit:    --audit [--max-error-sheets X] [--max-stretch X]
  Control:  --until fibres|winding|field|calibrate|surfaces|audit
)";

std::vector<std::string> split_tokens(const std::string& text,char sep) {
    std::vector<std::string> parts;
    std::size_t start=0;
    for (;;) {
        const auto pos=text.find(sep,start);
        const auto token=text.substr(start,pos==std::string::npos?std::string::npos:pos-start);
        if (token.empty()) throw Error("empty element in list: "+text);
        parts.push_back(token);
        if (pos==std::string::npos) break;
        start=pos+1;
    }
    return parts;
}

std::size_t parse_index(const std::string& text) {
    std::size_t value=0;
    const auto* end=text.data()+text.size();
    const auto [ptr,ec]=std::from_chars(text.data(),end,value);
    if (ec!=std::errc{} || ptr!=end) throw Error("invalid nonnegative integer: "+text);
    return value;
}

std::vector<double> parse_doubles(const std::string& text) {
    std::vector<double> out;
    for (const auto& token:split_tokens(text,',')) out.push_back(parse_json(token).number());
    return out;
}

std::array<std::size_t,2> parse_range(const std::string& text) {
    const auto parts=split_tokens(text,':');
    if (parts.size()!=2) throw Error("expected range LO:HI, got "+text);
    return {parse_index(parts[0]),parse_index(parts[1])};
}

std::array<std::size_t,6> parse_crop(const std::string& text) {
    const auto axes=split_tokens(text,',');
    if (axes.size()!=3) throw Error("expected crop Z0:Z1,Y0:Y1,X0:X1, got "+text);
    const auto z=parse_range(axes[0]), y=parse_range(axes[1]), x=parse_range(axes[2]);
    return {z[0],z[1],y[0],y[1],x[0],x[1]};
}

Vec parse_vec3(const std::string& text) {
    const auto vals=parse_doubles(text);
    if (vals.size()!=3) throw Error("expected X,Y,Z triple, got "+text);
    return {vals[0],vals[1],vals[2]};
}

std::vector<Vec> parse_umbilicus(const std::string& text) {
    std::vector<Vec> pts;
    for (const auto& entry:split_tokens(text,';')) pts.push_back(parse_vec3(entry));
    if (pts.size()<2) throw Error("umbilicus requires at least two X,Y,Z points");
    return pts;
}

Recipe recipe(Args& args) {
    if (args.has("--config")) {
        Path path=fs::canonical(args.take("--config"));
        return read_recipe(read_json(path),path.parent_path());
    }
    auto ct=fs::canonical(args.take("--source"));
    auto shape=array_shape(ct);
    if (shape.size()!=3) throw Error("expected a rank-3 ZYX CT");
    auto voxel=parse_json(args.take("--voxel-um"));
    Json::Object grid;
    grid.emplace("shape_zyx",parse_json(inspect(ct)).at("shape"));
    grid.emplace("spacing_xyz",Json(Json::List{voxel,voxel,voxel}));
    Json::Object data;
    data.emplace("schema",Json(std::string("sprezzatura-native-v1")));
    data.emplace("frame",Json(args.take("--frame")));
    data.emplace("calibration",Json(args.take("--calibration")));
    data.emplace("ct",Json(ct.string()));
    data.emplace("grid",Json(std::move(grid)));
    data.emplace("sheet_step",parse_json(args.take("--sheet-step")));
    if (args.has("--threshold")) data.emplace("threshold",parse_json(args.take("--threshold")));
    if (args.has("--level")) {
        Json::Object surface;
        surface.emplace("level",parse_json(args.take("--level")));
        if (args.has("--pitch-um")) surface.emplace("pitch_um",parse_json(args.take("--pitch-um")));
        if (args.has("--flattening")) surface.emplace("flattening",Json(args.take("--flattening")));
        data.emplace("surface",Json(std::move(surface)));
    }
    if (args.has("--fibres")) {
        Json::Object fibres;
        fibres.emplace("afv",Json(args.take("--fibres")));
        if (args.has("--fibres-geometry")) fibres.emplace("geometry",Json(args.take("--fibres-geometry")));
        data.emplace("fibres",Json(std::move(fibres)));
    }
    Json::Object solver;
    for (std::string k:{"device","preconditioner","dtype","method","mode"})
        if (args.has("--"+k)) solver.emplace(k,Json(args.take("--"+k)));
    for (std::string k:{"rtol","maxiter","workers","chunk","halo","block-size","coarse-factor","reserve-bytes"})
        if (args.has("--"+k)) {
            auto value=parse_json(args.take("--"+k));
            std::replace(k.begin(),k.end(),'-','_');
            solver.emplace(k,std::move(value));
        }
    data.emplace("solver",Json(std::move(solver)));
    return read_recipe(Json(std::move(data)),fs::current_path());
}

std::string demo(const Path& path) {
    if (!fs::create_directory(path)) throw Error("demo directory already exists");
    Array ct{{6,8,32},std::vector<double>(6*8*32)};
    for (std::size_t i=0;i<ct.data.size();++i) ct.data[i]=i%4<2?255:0;
    save_array(path/"ct.npy",ct,"|u1");
    auto request=R"({
  "schema": "sprezzatura-native-v1", "frame": "synthetic/planar",
  "calibration": "Two bright and two dark samples per period", "sheet_step": 1,
  "grid": {"shape_zyx":[6,8,32],"spacing_xyz":[1.5,2.75,3.75]},
  "ct":"ct.npy", "solver":{"mode":"session","maxiter":1000},
  "surface":{"level":2.15,"pitch_um":1.0,"offsets_um":[-1.5,0,1.5]}
})";
    std::ofstream file(path/"recipe.json");
    file.exceptions(std::ios::badbit|std::ios::failbit);
    file << request << '\n';
    file.close();
    RunOptions o;
    o.output=path/"run";
    o.binary_sha256=binary_hash();
    o.stop=[] { return stopped.load()!=0 || events::stop_requested(); };
    auto result=run(read_recipe(parse_json(request),path),o);
    if (parse_json(result).at("status").str()!="COMPLETE") return result;
    return verify(o);
}

int emit_to(std::ostream& out,std::string& reported,const std::string& json,int code) {
    out << json << '\n' << std::flush;
    if (!out) throw std::runtime_error("cannot write result");
    if (events::active()) {
        // Record the published status. A result without one keeps the field empty.
        try {
            const auto value=parse_json(json);
            if (value.is_object() && value.has("status") && value.at("status").is_string())
                reported=value.at("status").str();
        } catch (const std::exception&) {
            reported.clear();
        }
    }
    return stopped.load()?128+stopped.load():code;
}

// Monitoring must not block the science. Report a log that cannot open.
void start_log(const std::string& command,const Path& output) {
    try {
        const auto file=events::log_path(output);
        if (file.empty()) return;
        events::open(file,command,binary_hash(),output,workflow_event_limits());
    } catch (const std::invalid_argument&) {
        throw;
    } catch (const std::exception& e) {
        std::cerr << "sprezzatura: " << e.what() << '\n';
    }
}
int dispatch(int argc,char** argv,std::ostream& out,std::string& reported);
} // namespace

#ifndef SPREZZATURA_SDK
int main(int argc,char** argv) {
    std::string reported;
    try {
        const int code=dispatch(argc,argv,std::cout,reported);
        events::close(code==0?"ok":code>128?"signal":"incomplete",code,reported);
        return code;
    } catch (const std::exception& e) {
        const auto kind=error_class(e), text=error_text(e);
        events::error(text,kind);
        events::close("error",1,reported);
        std::cerr << "sprezzatura: " << kind << " error: " << text << '\n';
        return 1;
    } catch (...) {
        events::error("unknown failure","failure");
        events::close("error",1,reported);
        std::cerr << "sprezzatura: failure error: unknown failure\n";
        return 1;
    }
}
#endif

namespace {
int dispatch(int argc,char** argv,std::ostream& out,std::string& reported) {
    if (argc==1 || (argc==2 && std::string_view(argv[1])=="--help")) {
        out << help;
        return 0;
    }
    std::string command=argv[1];
    if (command=="reconstruct" && argc==3 && std::string_view(argv[2])=="--help") {
        out << reconstruct_help;
        return 0;
    }
    if (command=="wfrows") {
#ifdef SPREZZATURA_SDK
        return prepared_sdk(argc-1,argv+1,out,stopped);
#else
        return prepared_main(argc-1,argv+1);
#endif
    }
    const auto emit=[&out,&reported](const std::string& json,int code=0) { return emit_to(out,reported,json,code); };
    if (command=="resources" && argc==4 && std::string_view(argv[2])=="inspect" &&
        std::string_view(argv[3])=="--json")
        return emit(host::describe(host::inspect(),host::discover()));
    if (command=="mcp") {
#ifdef SPREZZATURA_SDK
        throw Error("mcp is a stdio server, run it with the sprezzatura executable");
#endif
        Args args(argc,argv,2);
        const Path root=args.take("--root");
        args.check();
        return wf::flow::workflow_mcp(root,binary_hash());
    }
#ifndef SPREZZATURA_SDK
    // The SDK leaves the host's signal handlers alone. sz_cancel_v1 requests the pause.
    if (!set_signal_handler(SIGINT,signal_stop) || !set_signal_handler(SIGTERM,signal_stop))
        throw std::runtime_error("cannot configure cancellation");
#endif
    if (command=="worker") {
        Args args(argc,argv,2);
        const auto root=args.take("--root");
        if (args.has("--queue")) {
            const auto queue=args.take("--queue");
            const bool once=args.has("--once");
            if (once) args.take("--once");
            args.check();
            auto [body,code]=workflow_queue(root,queue,once,binary_hash(),[]{return stopped.load()!=0;});
            return emit(body,code);
        }
        const auto job=args.take("--assignment");
        args.check();
        auto [result,code]=workflow_worker(root,job,binary_hash(),[]{return stopped.load()!=0;});
        return emit(result,code);
    }
    bool prepared=command=="prepared";
    bool scroll=command=="scroll";
    if (prepared || scroll) {
        if (argc<3) throw Error("missing subcommand");
        command=argv[2];
        static const std::set<std::string> scroll_commands{"plan","prepare","solve","run","tiles","verify","merge"};
        if (scroll && !scroll_commands.contains(command))
            throw Error("expected scroll plan, prepare, solve, run, tiles, verify or merge");
        if (prepared && command!="build" && command!="verify" && command!="resume" &&
            command!="mesh" && command!="render" && command!="surfaces")
            throw Error("unsupported prepared command");
    }
    Args args(argc,argv,prepared||scroll?3:2);
    using Operation=std::string (*)(const Path&,const Path&);
    static const std::map<std::string,Operation> operations{
        {"calibrate-spiral",calibrate_spiral}, {"correct-field",correct_field},
        {"export-spiral-crossings",export_spiral_crossings}, {"export-uvw",export_uvw},
        {"spiral-quality",spiral_quality}, {"audit-surface",audit_surface},
        {"extract-range",extract_range}, {"join-ranges",join_ranges}, {"cut-range",cut_range},
        {"prepare-chart",prepare_chart},
        {"export-lasagna",export_lasagna},
        {"tifxyz-guide",project_guide},
        {"field-topology",field_topology},
        {"split-charts",split_charts},
        {"recover-chart",import_checkpoint},
        {"recover-tiles",continue_export},
        {"solve-arrival",solve_arrival},
        {"query-uvw",query_uvw},
        {"split-afv",split_afv},
        {"export-afv",export_afv},
        {"split-fibres",split_fibres},
        {"split-geometry",split_geometry},
        {"splice-turns",splice_turns},
    };
    // Config operations are atomic. Keep the default interrupt action for
    // them and for commands that do not support a pause checkpoint.
    static const std::set<std::string> no_checkpoint{
        "build-pyramid","decimate-obj","cut-handles","recover-field","fetch-zarr",
        "hash","inspect","verify-tifxyz","doctor","plan","status"};
#ifndef SPREZZATURA_SDK
    if (!scroll && !prepared && (operations.contains(command) || no_checkpoint.contains(command)) &&
        (!set_signal_handler(SIGINT,SIG_DFL) || !set_signal_handler(SIGTERM,SIG_DFL)))
        throw std::runtime_error("cannot configure cancellation");
#endif
    if (command=="doctor") {
        args.check();
        return emit(R"({"engine":"C++20","python_required":false,"cuda_runtime":"NOT_RUN","binary_sha256":)"
                        +quote_json(binary_hash())+"}");
    }
    if (command=="hash" || command=="inspect" || command=="verify-tifxyz") {
        auto path=fs::canonical(args.take("--source"));
        args.check();
        if (command=="hash") return emit(R"({"sha256":)" +quote_json(artifact_hash(path))+"}");
        if (command=="inspect") return emit(inspect(path));
        verify_tifxyz(path);
        return emit(R"({"status":"PASS","physical_review":"unassessed"})");
    }
    if (command=="monitor" || command=="report") {
        if (args.has("--log")==args.has("--output")) throw Error("expected exactly one of --output and --log");
        Path log;
        if (args.has("--log")) log=fs::absolute(args.take("--log"));
        else {
            const Path requested=fs::absolute(args.take("--output"));
            log=events::log_path(fs::weakly_canonical(requested.parent_path())/requested.filename());
            if (log.empty()) throw Error("the event log is disabled, use --log");
        }
        if (command=="report") {
            args.check();
            return emit(events::report(log));
        }
        const bool once=args.has("--once");
        if (once) args.take("--once");
        double interval=5;
        if (args.has("--interval")) {
            interval=parse_json(args.take("--interval")).number();
            if (!(interval>=0.05 && interval<=3600)) throw Error("expected interval in 0.05..3600 seconds");
        }
        args.check();
        for (;;) {
            const auto view=events::snapshot(log);
            const int code=events::exit_code(view);
            const auto state=parse_json(view).at("state").str();
            const bool open=state=="running" || state=="warning" || state=="unknown";
            if (once) return emit(view,code);
            out << events::describe(view) << '\n' << std::flush;
            if (!out) throw std::runtime_error("cannot write result");
            if (!open) return code;
            const auto deadline=std::chrono::steady_clock::now()+
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(interval));
            while (std::chrono::steady_clock::now()<deadline && !stopped.load())
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            if (stopped.load()) return 128+stopped.load();
        }
    }
    if (scroll && command=="plan") {
        auto config=args.take("--config");
        args.check();
        return emit(scroll_plan(config));
    }
    if (command=="plan") {
        auto r=recipe(args);
        args.check();
        return emit(plan(r));
    }
    RunOptions o;
    const Path requested=fs::absolute(args.take("--output"));
    if (requested.filename()=="." || requested.filename()==".." || !requested.has_filename())
        throw Error("expected a named output directory");
    o.output=fs::canonical(requested.parent_path())/requested.filename();
    // Read-only commands leave no record beside the workflow.
    if (command!="status" && command!="verify")
        start_log(scroll?"scroll "+command:prepared?"prepared "+command:command,o.output);
    if (command=="recover-field") {
        const auto config=args.take("--config");
        args.check();
        return emit(recover_field(config,o.output,binary_hash()));
    }
    if (command=="build-pyramid") {
        const auto dir=args.take("--component");
        args.check();
        return emit(build_pyramid(dir,o.output));
    }
    if (command=="decimate-obj") {
        const auto input=args.take("--input");
        const auto factor=parse_json(args.take("--factor")).size_value();
        args.check();
        return emit(decimate_obj(input,o.output,factor));
    }
    if (command=="cut-handles") {
        const auto input=args.take("--input");
        const double width=args.has("--collar")?parse_json(args.take("--collar")).number():0.25;
        args.check();
        return emit(prepare_handles(input,o.output,width));
    }
    if (auto op=operations.find(command); op!=operations.end()) {
        const auto config=args.take("--config");
        args.check();
        return emit(op->second(config,o.output));
    }
    if (command=="demo") { args.check(); return emit(demo(o.output)); }
    if (command=="status") { args.check(); return emit(wf::flow::status(o.output)); }
    if (command=="fetch-zarr") {
        auto manifest=args.take("--config");
        bool online=args.has("--online");
        if (online) args.take("--online");
        args.check();
        fetch_zarr(manifest,o.output,online);
        return emit(R"({"status":"PASS","source":"pinned-zarr"})");
    }
    o.binary_sha256=binary_hash();
    o.stop=[] { return stopped.load()!=0 || events::stop_requested(); };
    if (command=="reconstruct") {
        ReconstructOptions r;
        r.ct=args.take("--ct");
        r.voxel_um=parse_json(args.take("--voxel-um")).number();
        if (args.has("--z-range")) r.z_range=parse_range(args.take("--z-range"));
        if (args.has("--crop")) r.crop=parse_crop(args.take("--crop"));
        if (args.has("--origin")) r.origin_xyz=parse_vec3(args.take("--origin"));
        if (args.has("--frame")) r.frame=args.take("--frame");
        if (args.has("--calibration")) r.calibration=args.take("--calibration");
        if (args.has("--sheet-step")) r.sheet_step=parse_json(args.take("--sheet-step")).number();
        if (args.has("--threshold")) r.threshold=parse_json(args.take("--threshold")).number();
        if (args.has("--device")) r.device=args.take("--device");
        if (args.has("--solver-device")) r.solver_device=args.take("--solver-device");
        if (args.has("--wsm")) r.wsm=args.take("--wsm");
        if (args.has("--wsm-sha256")) r.wsm_sha256=args.take("--wsm-sha256");
        if (args.has("--wsm-window")) r.wsm_window=parse_index(args.take("--wsm-window"));
        if (args.has("--wsm-overlap")) r.wsm_overlap=parse_index(args.take("--wsm-overlap"));
        if (args.has("--wsm-batch")) r.wsm_batch=parse_index(args.take("--wsm-batch"));
        if (args.has("--wsm-ratio")) r.wsm_ratio=parse_index(args.take("--wsm-ratio"));
        if (args.has("--wsm-air-max")) r.wsm_air_max=parse_json(args.take("--wsm-air-max")).number();
        if (args.has("--fibres-model")) r.fibres_model=args.take("--fibres-model");
        if (args.has("--fibres-sha256")) r.fibres_sha256=args.take("--fibres-sha256");
        if (args.has("--tracer")) r.tracer=args.take("--tracer");
        if (args.has("--fibres-window")) r.fibres_window=parse_index(args.take("--fibres-window"));
        if (args.has("--fibres-border")) r.fibres_border=parse_index(args.take("--fibres-border"));
        if (args.has("--fibres-batch")) r.fibres_batch=parse_index(args.take("--fibres-batch"));
        if (args.has("--fibres-precision")) r.fibres_precision=args.take("--fibres-precision");
        if (args.has("--sheet-spacing-um")) r.sheet_spacing_um=parse_json(args.take("--sheet-spacing-um")).number();
        if (args.has("--pair-lags")) r.pair_lags_um=parse_doubles(args.take("--pair-lags"));
        if (args.has("--fibres-afv")) r.fibres_afv=args.take("--fibres-afv");
        if (args.has("--fibres-geometry")) r.fibres_geometry=args.take("--fibres-geometry");
        if (args.has("--field-spacing-um")) r.field_spacing_um=parse_json(args.take("--field-spacing-um")).number();
        if (args.has("--chunk")) r.chunk=parse_index(args.take("--chunk"));
        if (args.has("--halo")) r.halo=parse_index(args.take("--halo"));
        if (args.has("--preconditioner")) r.preconditioner=args.take("--preconditioner");
        if (args.has("--rtol")) r.rtol=parse_json(args.take("--rtol")).number();
        if (args.has("--maxiter")) r.maxiter=parse_index(args.take("--maxiter"));
        if (args.has("--local-rtol")) r.local_rtol=parse_json(args.take("--local-rtol")).number();
        if (args.has("--local-maxiter")) r.local_maxiter=parse_index(args.take("--local-maxiter"));
        if (args.has("--sweeps")) o.iterations=parse_index(args.take("--sweeps"));
        if (args.has("--spill-rows")) { (void)args.take("--spill-rows"); r.spill_rows=true; }
        if (args.has("--guards")) r.guards=args.take("--guards");
        if (args.has("--robust-delta")) r.robust_delta=parse_json(args.take("--robust-delta")).number();
        if (args.has("--min-normal-rate")) r.min_normal_rate=parse_json(args.take("--min-normal-rate")).number();
        if (args.has("--unobserved-weight")) r.unobserved_weight=parse_json(args.take("--unobserved-weight")).number();
        if (args.has("--jump-guard-turns")) r.jump_guard_turns=parse_json(args.take("--jump-guard-turns")).number();
        if (args.has("--min-target-cosine")) r.min_target_cosine=parse_json(args.take("--min-target-cosine")).number();
        if (args.has("--max-sheet-fraction")) r.max_sheet_fraction=parse_json(args.take("--max-sheet-fraction")).number();
        if (args.has("--level")) r.level=parse_json(args.take("--level")).number();
        if (args.has("--levels")) r.levels=parse_doubles(args.take("--levels"));
        if (args.has("--spiral")) { (void)args.take("--spiral"); r.spiral=true; }
        if (args.has("--turns")) r.turns=parse_index(args.take("--turns"));
        if (args.has("--umbilicus")) r.umbilicus=parse_umbilicus(args.take("--umbilicus"));
        if (args.has("--handedness")) {
            const auto raw=args.take("--handedness");
            if (raw=="+1" || raw=="1") r.handedness=1;
            else if (raw=="-1") r.handedness=-1;
            else throw Error("handedness must be +1 or -1");
        }
        if (args.has("--phase")) r.phase=parse_json(args.take("--phase")).number();
        if (args.has("--columns")) r.columns=parse_index(args.take("--columns"));
        if (args.has("--stitch")) { (void)args.take("--stitch"); r.stitch=true; }
        if (args.has("--stitch-tolerance-um")) r.stitch_tolerance_um=parse_json(args.take("--stitch-tolerance-um")).number();
        if (args.has("--flatten")) r.flattening=args.take("--flatten");
        if (args.has("--cudss")) r.cudss=args.take("--cudss");
        if (args.has("--pitch-um")) r.pitch_um=parse_json(args.take("--pitch-um")).number();
        if (args.has("--offsets")) r.offsets_um=parse_doubles(args.take("--offsets"));
        if (args.has("--slab-cells")) r.slab_cells=parse_index(args.take("--slab-cells"));
        if (args.has("--audit")) { (void)args.take("--audit"); r.audit=true; }
        if (args.has("--max-error-sheets")) r.max_error_sheets=parse_json(args.take("--max-error-sheets")).number();
        if (args.has("--max-stretch")) r.max_stretch=parse_json(args.take("--max-stretch")).number();
        if (args.has("--until")) o.until=args.take("--until");
        if (!r.wsm.empty() || !r.fibres_model.empty()) r.provider=model_worker(args);
        args.check();
        return emit(reconstruct(r,o));
    }
    if (scroll && command=="prepare") {
        auto config=args.take("--config");
        args.check();
        return emit(scroll_prepare(config,o));
    }
    if (scroll && (command=="solve" || command=="run")) {
        auto config=args.take("--config");
        if (args.has("--sweeps")) o.iterations=parse_json(args.take("--sweeps")).size_value();
        if (args.has("--keep-sweeps")) {
            if (command!="solve") throw Error("--keep-sweeps applies to scroll solve");
            o.keep_sweeps=parse_json(args.take("--keep-sweeps")).size_value();
            if (!*o.keep_sweeps) throw Error("--keep-sweeps must keep at least one sweep");
        }
        args.check();
        return emit(command=="solve" ? scroll_solve(config,o) : scroll_run(config,o));
    }
    if (command=="infer" || command=="infer-tiles") {
        const auto provider=args.take("--provider"), config=args.take("--config");
        const auto weights=args.take("--checkpoint"), model=args.take("--model");
        if (model!="sd2" && model!="winding-surface")
            throw Error("expected winding-surface or sd2");
        const auto device=args.has("--device")?args.take("--device"):"cpu";
        args.check();
        auto execute=command=="infer" ? infer : infer_tiles;
        return emit(execute(config,provider,weights,model,device,o));
    }
    if (command=="fibres") {
        const auto provider=model_worker(args), config=args.take("--config");
        const auto weights=args.take("--checkpoint");
        const auto device=args.has("--device")?args.take("--device"):"cpu";
        args.check();
        return emit(fibre_stream(config,provider,weights,device,o));
    }
    if (command=="winding") {
        const auto provider=model_worker(args), config=args.take("--config");
        const auto weights=args.take("--checkpoint");
        const auto device=args.has("--device")?args.take("--device"):"cpu";
        args.check();
        return emit(winding_stream(config,provider,weights,device,o));
    }
    if ((scroll && command=="tiles") || command=="sheets") {
        auto config=args.take("--config");
        if (args.has("--iterations")) o.iterations=parse_json(args.take("--iterations")).size_value();
        args.check();
        return emit(scroll ? scroll_tiles(config,o) : run_sheets(config,o));
    }
    if (command=="verify") {
        if (scroll && args.has("--config")) {
            const auto config=args.take("--config");
            args.check();
            const auto report=verify_sweeps(config,o.output,o.binary_sha256);
            return emit(report,parse_json(report).at("global_converged").boolean()?0:3);
        }
        std::size_t chunk=0;
        if (args.has("--chunk")) {
            chunk=parse_json(args.take("--chunk")).size_value();
            if (!chunk || chunk>65536) throw Error("expected verification chunk in 1..65536");
        }
        args.check();
        if (scroll) {
            auto report=verify_scroll(o.output,chunk?chunk:32,o.binary_sha256);
            return emit(report,parse_json(report).at("global_converged").boolean()?0:4);
        }
        auto result=verify(o,chunk);
        return emit(result,parse_json(result).at("status").str()=="COMPLETE"?0:3);
    }
    if (args.has("--iterations")) o.iterations=parse_json(args.take("--iterations")).size_value();
    if (args.has("--until")) o.until=args.take("--until");
    if (command=="resume") {
        args.check();
        return emit(resume(o));
    }
    static const std::set<std::string> supported{"run","field","prepare","mesh","flatten","render","export-sheets"};
    if (!prepared && !scroll && !supported.contains(command)) throw Error("unknown command: "+command);
    if (prepared && args.has("--engine") && args.take("--engine")!="native")
        throw Error("the C++ executable supports only the native engine");
    auto r=recipe(args);
    args.check();
    if (scroll && r.tiles.empty()) throw Error("scroll merge requires a merge recipe");
    if (prepared && command=="build" && !r.target) throw Error("prepared build requires observations");
    if (command!="run") {
        if (!o.until.empty()) throw Error("use run for explicit stage limits");
        if (command=="merge" || command=="build") o.until="field";
        else if (command=="export-sheets" || command=="surfaces") o.until=r.ct?"render":"flatten";
        else o.until=command;
    }
    return emit(run(r,o));
}
} // namespace

#ifdef SPREZZATURA_SDK
// In-process C ABI of the workflow. One call runs at a time in a process:
// the cancellation flag and the event log are shared.
namespace {
std::mutex sdk_lock;
// Generated by CMake from apps/native/catalogue.json.
constexpr char sdk_catalogue[]=
#include "sz_catalogue.inc"
;

char* sdk_copy(const std::string& text) {
    auto* p=static_cast<char*>(std::malloc(text.size()+1));
    if (p) std::memcpy(p,text.c_str(),text.size()+1);
    return p;
}

} // namespace

extern "C" {
SZ_API uint32_t sz_abi_version_v1(void) { return SZ_ABI_VERSION; }

SZ_API const char* sz_catalogue_v1(void) { return sdk_catalogue; }

SZ_API int sz_identity_v1(char sha256[65]) {
    if (!sha256) return -1;
    try {
        const auto digest=binary_hash();
        if (digest.size()!=64) {
            sha256[0]='\0';
            return -1;
        }
        std::memcpy(sha256,digest.c_str(),65);
        return 0;
    } catch (...) {
        sha256[0]='\0';
        return -1;
    }
}

SZ_API int sz_read_crop_f64_v1(const char* path,const size_t* lo,const size_t* hi,
                                double* destination,size_t count) try {
    if (!path || !*path || !lo || !hi || !destination || !count) return SZ_INVALID;
    size_t size=1;
    wf::flow::Shape start{},stop{};
    for (size_t i=0;i<3;++i) {
        start[i]=lo[i];
        stop[i]=hi[i];
        if (stop[i]<=start[i] || stop[i]-start[i]>count/size) return SZ_INVALID;
        size*=stop[i]-start[i];
    }
    if (size!=count) return SZ_INVALID;
    const auto data=wf::flow::load_crop(path,start,stop);
    if (data.data.size()!=count) return SZ_INVALID;
    std::copy(data.data.begin(),data.data.end(),destination);
    return 0;
} catch (const std::bad_alloc&) {
    return SZ_NO_MEMORY;
} catch (...) {
    return SZ_INVALID;
}

SZ_API int sz_run_v1(const char* const* args,size_t count,char** result,char** error) try {
    if (!result || !error) return SZ_INVALID;
    *result=nullptr;
    *error=nullptr;
    if (result==error || (count && !args)) return SZ_INVALID;
    if (count>static_cast<size_t>(std::numeric_limits<int>::max()-1)) return SZ_INVALID;
    for (size_t i=0;i<count;++i) if (!args[i]) return SZ_INVALID;
    std::unique_lock guard(sdk_lock,std::try_to_lock);
    if (!guard.owns_lock()) {
        *error=sdk_copy("busy: another sz_run_v1 call is active in this process");
        if (!*error) return SZ_NO_MEMORY;
        return SZ_BUSY;
    }
    stopped.store(0);
    int code=1;
    std::string out, failure, reported;
    try {
        std::vector<std::string> owned{"sprezzatura"};
        owned.reserve(count+1);
        for (size_t i=0;i<count;++i) owned.emplace_back(args[i]);
        std::vector<char*> argv;
        argv.reserve(owned.size()+1);
        for (auto& item:owned) argv.push_back(item.data());
        argv.push_back(nullptr);
        std::ostringstream output;
        output.imbue(std::locale::classic());
        try {
            code=dispatch(static_cast<int>(owned.size()),argv.data(),output,reported);
            events::close(code==0?"ok":code>128?"signal":"incomplete",code,reported);
        } catch (const std::exception& e) {
            const auto kind=error_class(e), text=error_text(e);
            events::error(text,kind);
            events::close("error",1,reported);
            failure=kind+" error: "+text;
            code=1;
        } catch (...) {
            events::error("unknown failure","failure");
            events::close("error",1,reported);
            failure="failure error: unknown failure";
            code=1;
        }
        out=std::move(output).str();
    } catch (const std::bad_alloc&) {
        events::close("error",1,reported);
        failure="resource error: out of memory";
        code=1;
    } catch (...) {
        events::close("error",1,reported);
        failure="resource error: cannot capture the result";
        code=1;
    }
    stopped.store(0);
    *result=sdk_copy(out);
    if (!failure.empty()) *error=sdk_copy(failure);
    if (!*result || (!failure.empty() && !*error)) {
        std::free(*result);
        std::free(*error);
        *result=*error=nullptr;
        return SZ_NO_MEMORY;
    }
    return code;
} catch (...) {
    // No allocation failure in argument or diagnostic construction may
    // unwind through the C ABI. Both output slots are still null.
    return SZ_NO_MEMORY;
}

SZ_API void sz_cancel_v1(void) {
    int expected=0;
    stopped.compare_exchange_strong(expected,SIGINT);
}

SZ_API void sz_free_v1(char* text) { std::free(text); }
}
#endif
