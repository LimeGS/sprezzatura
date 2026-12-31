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
#include "wf/benchmark.hpp"
#include "wf/whole_scroll.hpp"
#include "wf/sheet_extract.hpp"
#include "wf/multi_turn.hpp"
#include "worker.hpp"
#include "worker_queue.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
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
#include "wf/predicates.hpp"
#include <dlfcn.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <sys/stat.h>
#include <cstdlib>
#include <condition_variable>
#include <locale>
#include <mutex>
#include <sstream>

int prepared_sdk(int, char**, std::ostream&, const std::atomic<int>&);
#else
int prepared_main(int, char**);
#endif
namespace wf::flow {
int workflow_mcp(const std::filesystem::path&,const std::string&);
Json studio_request(const std::string&,const Json&,const std::string&,std::atomic<int>&);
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

constexpr char sdk_catalogue[]=
#include "sz_catalogue.inc"
;

using Operation=std::string (*)(const Path&,const Path&);
const std::map<std::string,Operation> operations{
    {"consensus",evaluate_consensus},
    {"calibrate-spiral",calibrate_spiral}, {"correct-field",correct_field},
    {"export-spiral-crossings",export_spiral_crossings}, {"export-uvw",export_uvw},
    {"spiral-quality",spiral_quality}, {"audit-surface",audit_surface},
    {"extract-range",extract_range}, {"join-ranges",join_ranges}, {"cut-range",cut_range},
    {"prepare-chart",prepare_chart}, {"export-lasagna",export_lasagna},
    {"tifxyz-guide",project_guide}, {"field-topology",field_topology},
    {"split-charts",split_charts}, {"recover-chart",import_checkpoint},
    {"recover-tiles",continue_export}, {"solve-arrival",solve_arrival},
    {"query-uvw",query_uvw}, {"split-afv",split_afv}, {"export-afv",export_afv},
    {"split-fibres",split_fibres}, {"split-geometry",split_geometry}, {"splice-turns",splice_turns},
    {"extract-sheet",extract_sheet}, {"multi-turn",multi_turn_operation},
};

void print_help(std::ostream& out,const std::string& selected) {
    const auto catalogue=parse_json(sdk_catalogue);
    out<<"Sprezzatura | native scientific workflows | online fetch: "<<(WF_ONLINE_FETCH?"yes":"no")<<'\n';
    bool found=false;
    for (const auto& entry:catalogue.at("commands").array()) {
        std::string name;
        for (const auto& word:entry.at("command").array()) {
            if (!name.empty()) name+=' ';
            name+=word.str();
        }
        if (!selected.empty() && name!=selected && !name.starts_with(selected+" ")) continue;
        found=true;
        const auto& options=entry.at("options").object();
        out<<"  sprezzatura "<<name;
        for (const auto& [key,option]:options) {
            const bool required=option.at("required").boolean();
            out<<(required?" --":" [--")<<key;
            if (option.at("type").str()!="flag") out<<" <"<<option.at("type").str()<<'>';
            if (!required) out<<']';
        }
        if (name=="wfrows") out<<" --help";
        out<<'\n';
        if (selected.empty()) continue;
        out<<entry.at("summary").str()<<" See "<<entry.at("guide").str()<<".\n";
        if (options.contains("config") && options.contains("source"))
            out<<"Choose --config or inline --source --voxel-um --frame --sheet-step --calibration.\n";
        if (name=="scroll verify") out<<"Use --config for a sweep, --chunk only for a merge.\n";
        if (name=="worker") out<<"Choose --assignment or --queue. --once requires --queue.\n";
        if (options.contains("iterations")) out<<"Alias: --native-iterations.\n";
        for (const auto& [key,option]:options) {
            out<<"    --"<<key<<": "<<option.at("description").str();
            if (option.has("enum")) out<<" Choices: "<<option.at("enum").dump();
            if (option.has("default")) out<<" Default: "<<option.at("default").dump();
            out<<'\n';
        }
    }
#ifndef SPREZZATURA_SDK
    if (selected.empty() || selected=="mcp") {
        out<<"  sprezzatura mcp --root DIRECTORY (executable only)\n";
        found=true;
    }
#endif
    if (!found) throw std::invalid_argument("unknown command: "+selected);
    out<<R"(
Only remote commands and explicit online fetch use the network. A run never falls back
to another numerical backend. monitor and report read the local event log only.
Exit 5 from monitor means an active warning and exit 6 a failed or lost run. Prepared session budgets are absolute. Exit 3
from verify means paused. Exit 4 from scroll verify means a merged or refined field failed the global tolerance. Physical review always requires separate evidence.
)";
}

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
    Args() = default;
    Args(int argc,char** argv,int start) {
        for (int i=start; i<argc; ++i) {
            std::string key=argv[i], value;
            if (key=="--online" || key=="--once" || key=="--spiral" ||
                key=="--stitch" || key=="--spill-rows" || key=="--audit" ||
                key=="--sheet-lock" || key=="--keep" || key=="--json" ||
                key=="--heartbeats" || key=="--no-write-npy" ||
                key=="--pixel-lock" || key=="--turn-metric-strict" ||
                key=="--delete-raw-npz" || key=="--resume" ||
                key=="--no-sheet-lock") value="true";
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

Path optional_cuda_solver(Args& args) {
    if (args.has("--cuda-solver")) return args.take("--cuda-solver");
    if (const char* named=std::getenv("SPREZZATURA_CUDA_SOLVER"); named && *named) return named;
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
        for (const Path& solver : {home/"sprezzatura-scroll-cuda",
                                   home.parent_path()/"bin"/"sprezzatura-scroll-cuda",
                                   home/"paris4_wsm_ridge_global_cuda",
                                   home.parent_path()/"bin"/"paris4_wsm_ridge_global_cuda"})
            if (fs::is_regular_file(solver,error) && ::access(solver.c_str(),X_OK)==0) return solver;
    return {};
}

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

std::array<std::int64_t,2> parse_signed_range(const std::string& text) {
    const auto parts=split_tokens(text,':');
    if (parts.size()!=2) throw Error("expected signed integer range LO:HI, got "+text);
    auto parse_one=[&](const std::string& tok) -> std::int64_t {
        std::int64_t value=0;
        const auto* end=tok.data()+tok.size();
        const auto [ptr,ec]=std::from_chars(tok.data(),end,value);
        if (ec!=std::errc{} || ptr!=end) throw Error("invalid signed integer: "+tok);
        return value;
    };
    return {parse_one(parts[0]),parse_one(parts[1])};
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

std::array<std::size_t,3> parse_shape3(const std::string& text) {
    const auto parts=split_tokens(text,',');
    if (parts.size()!=3) throw Error("expected Z,Y,X triple, got "+text);
    return {parse_index(parts[0]),parse_index(parts[1]),parse_index(parts[2])};
}

std::vector<Vec> parse_umbilicus(const std::string& text) {
    std::vector<Vec> pts;
    for (const auto& entry:split_tokens(text,';')) pts.push_back(parse_vec3(entry));
    if (pts.size()<2) throw Error("umbilicus requires at least two X,Y,Z points");
    return pts;
}

Json inline_document(Args& args,const Path& base) {
    const Path ct=args.take("--source");
    Json::List shape;
    for (auto n:array_shape(base/ct)) shape.emplace_back(Json::Number{std::to_string(n)});
    if (shape.size()!=3) throw Error("expected a rank-3 ZYX CT");
    auto voxel=parse_json(args.take("--voxel-um"));
    Json::Object grid;
    grid.emplace("shape_zyx",Json(std::move(shape)));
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
        if (args.has("--extractor")) surface.emplace("extractor",Json(args.take("--extractor")));
        if (args.has("--sheet-lock")) { (void)args.take("--sheet-lock"); surface.emplace("sheet_lock",Json(true)); }
        if (args.has("--slab-cells")) surface.emplace("slab_cells",parse_json(args.take("--slab-cells")));
        if (args.has("--surface-cuda")) surface.emplace("surface_cuda",Json(args.take("--surface-cuda")));
        if (args.has("--surface-precision")) surface.emplace("surface_precision",Json(args.take("--surface-precision")));
        if (args.has("--cudss")) surface.emplace("cudss",Json(args.take("--cudss")));
        if (args.has("--tiff-compression-level"))
            surface.emplace("tiff_compression_level",parse_json(args.take("--tiff-compression-level")));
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
    for (std::string k:{"rtol","maxiter","workers","chunk","halo","block-size","coarse-factor","reserve-bytes",
                        "robust-delta","local-rtol","local-maxiter"})
        if (args.has("--"+k)) {
            auto value=parse_json(args.take("--"+k));
            std::replace(k.begin(),k.end(),'-','_');
            solver.emplace(k,std::move(value));
        }
    if (args.has("--spill-rows")) { (void)args.take("--spill-rows"); solver.emplace("spill_rows",Json(true)); }
    data.emplace("solver",Json(std::move(solver)));
    args.check();
    return Json(std::move(data));
}

Recipe recipe(Args& args) {
    if (args.has("--config")) {
        Path path=fs::canonical(args.take("--config"));
        const auto input=read_json(path);
        return read_recipe(expand_inline(input,path.parent_path()),path.parent_path());
    }
    const auto base=fs::current_path();
    return read_recipe(inline_document(args,base),base);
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
void start_log(const std::string& command,const Path& output,int argc,char** argv) {
    try {
        const auto file=events::log_path(output);
        if (file.empty()) return;
        auto limits=workflow_event_limits();
        limits.argv.reserve(static_cast<std::size_t>(std::max(0,argc)));
        for (int i=1;i<argc;++i) limits.argv.emplace_back(argv[i]);
        events::open(file,command,binary_hash(),output,limits);
    } catch (const std::invalid_argument&) {
        throw;
    } catch (const std::exception& e) {
        std::cerr << events::format_log_line(events::Level::warn,"events",
                     std::string("sprezzatura: ") + e.what()) << '\n';
    }
}
int dispatch(int argc,char** argv,std::ostream& out,std::string& reported);
} // namespace

const wf::flow::Json& wf::flow::project_files() {
    static const Json files=parse_json(sdk_catalogue).at("project_files");
    return files;
}

std::string wf::flow::engine_identity(const std::string& binary) {
    return R"({"engine":"C++20","python_required":false,"cuda_runtime":"NOT_RUN","binary_sha256":)"
        +quote_json(binary)+"}";
}

std::string wf::flow::project_operation(const std::string& operation,const Json& request,
                                        const Path& config,const Path& output,const std::string& binary) {
    const auto expect=[&](std::size_t size) {
        if (request.object().size()!=size) throw std::invalid_argument("unexpected project option");
    };
    if (operation=="doctor") {
        expect(0);
        fs::create_directory(output);
        return engine_identity(binary);
    }
    if (operation=="resources inspect") {
        expect(0);
        fs::create_directory(output);
        return host::describe(host::inspect(),host::discover());
    }
    if (operation=="demo") {
        expect(0);
        return demo(output);
    }
    if (operation=="build-pyramid") {
        expect(1);
        return build_pyramid(config.parent_path()/request.at("component").str(),output);
    }
    if (operation=="decimate-obj") {
        expect(2);
        return decimate_obj(config.parent_path()/request.at("input").str(),output,request.at("factor").size_value());
    }
    if (operation=="cut-handles") {
        expect(request.has("collar") ? 2 : 1);
        return prepare_handles(config.parent_path()/request.at("input").str(),output,
                               request.has("collar") ? request.at("collar").number() : 0.25);
    }
    if (operation=="recover-field") return recover_field(config,output,binary);
    if (operation=="export-uvw") return export_project_uvw(config,output);
    return operations.at(operation)(config,output);
}

wf::flow::Json wf::flow::expand_inline(const Json& request,const Path& base) {
    if (!request.has("schema") || request.at("schema").str()!="sprezzatura-inline-v1") return request;
    Args args;
    for (const auto& [key,value]:request.object()) {
        if (key=="schema") continue;
        static const std::set<std::string> strings{"source","calibration","frame","fibres","fibres-geometry",
            "flattening","extractor","surface-cuda","surface-precision","cudss",
            "device","preconditioner","dtype","method","mode"};
        static const std::set<std::string> flags{"sheet-lock","spill-rows"};
        if (strings.contains(key)) {
            const auto& text=value.str();
            if (text.empty() || text.starts_with("--") || text.find('\0')!=std::string::npos)
                throw std::invalid_argument("invalid inline value: "+key);
            args.values.emplace("--"+key,text);
        } else if (flags.contains(key)) {
            if (value.boolean()) args.values.emplace("--"+key,"true");
        } else {
            if (!value.is_number()) throw std::invalid_argument("expected inline number: "+key);
            args.values.emplace("--"+key,value.dump());
        }
    }
    return inline_document(args,base);
}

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
        std::cerr << events::format_log_line(events::Level::error,"cli",
                     "sprezzatura: " + kind + " error: " + text) << '\n';
        return 1;
    } catch (...) {
        events::error("unknown failure","failure");
        events::close("error",1,reported);
        std::cerr << events::format_log_line(events::Level::error,"cli",
                     "sprezzatura: failure error: unknown failure") << '\n';
        return 1;
    }
}
#endif

namespace {
int dispatch(int argc,char** argv,std::ostream& out,std::string& reported) {
    if (argc==2 && std::string_view(argv[1])=="--version") {
        out<<"sprezzatura "<<parse_json(sdk_catalogue).at("schema").str()<<'\n';
        return 0;
    }
    const std::string_view last=argv[argc-1];
    if (argc==1 || (argc<=4 && (last=="--help" || last=="-h") && std::string_view(argv[1])!="wfrows")) {
        std::string selected;
        for (int i=1;i<argc-1;++i) {
            if (std::string_view(argv[i]).find(' ')!=std::string_view::npos)
                throw std::invalid_argument("expected one command word");
            if (i>1) selected+=' ';
            selected+=argv[i];
        }
        print_help(out,selected);
        return 0;
    }
    std::string command=argv[1];
    if (command=="wfrows") {
#ifdef SPREZZATURA_SDK
        return prepared_sdk(argc-1,argv+1,out,stopped);
#else
        return prepared_main(argc-1,argv+1);
#endif
    }
    const auto emit=[&out,&reported](const std::string& json,int code=0) { return emit_to(out,reported,json,code); };
    if (command=="resources") {
        if (argc<3 || std::string_view(argv[2])!="inspect")
            throw Error("expected resources inspect");
        Args rargs(argc,argv,3);
        if (rargs.has("--json")) (void)rargs.take("--json");
        rargs.check();
        return emit(host::describe(host::inspect(),host::discover()));
    }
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
    if (command=="remote") {
        if (argc<3) throw Error("expected remote list or remote call");
        const std::string_view action=argv[2];
        Args args(argc,argv,3);
        const auto correlation=args.has("--correlation")?args.take("--correlation"):"";
        std::string tool;
        Json arguments(Json::Object{});
        if (action=="call") {
            tool=args.take("--tool");
            if (args.has("--arguments") && args.has("--file")) throw Error("choose --arguments or --file");
            if (args.has("--arguments")) arguments=parse_json(args.take("--arguments"));
            if (args.has("--file")) arguments=read_json(args.take("--file"));
            if (!arguments.is_object()) throw Error("expected an MCP arguments object");
        } else if (action!="list") throw Error("expected remote list or remote call");
        args.check();
        const auto result=studio_request(tool,arguments,correlation,stopped);
        if (const int signal=stopped.load()) return 128+signal;
        const int code=emit(result.dump());
        if (result.has("error") || result.has("isError") ||
            (result.has("status") && (result.at("status").integer()>=300 || !result.has("headers"))))
            throw Error("Studio request failed; inspect the JSON result before retrying");
        return code;
    }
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
        static const std::set<std::string> scroll_commands{
            "plan","prepare","solve","run","tiles","verify","merge","site","whole-solve","whole-extract"};
        if (scroll && !scroll_commands.contains(command))
            throw Error("expected scroll plan, prepare, solve, run, tiles, verify, merge, site, whole-solve or whole-extract");
        if (prepared && command!="build" && command!="verify" && command!="resume" &&
            command!="mesh" && command!="render" && command!="surfaces")
            throw Error("unsupported prepared command");
    }
    Args args(argc,argv,prepared||scroll?3:2);
    const auto operation=scroll ? "scroll "+command : command;
    // Config operations are atomic. Keep the default interrupt action for
    // them and for commands that do not support a pause checkpoint.
    static const std::set<std::string> no_checkpoint{
        "build-pyramid","decimate-obj","cut-handles","recover-field","fetch-zarr",
        "hash","inspect","verify-tifxyz","doctor","plan","status"};
#ifndef SPREZZATURA_SDK
    if ((geometry_operation(operation) || (!scroll && !prepared && (operations.contains(command) || no_checkpoint.contains(command)))) &&
        (!set_signal_handler(SIGINT,SIG_DFL) || !set_signal_handler(SIGTERM,SIG_DFL)))
        throw std::runtime_error("cannot configure cancellation");
#endif
    if (command=="doctor") {
        args.check();
        return emit(engine_identity(binary_hash()));
    }
    if (command=="hash" || command=="inspect" || command=="verify-tifxyz") {
        auto path=fs::canonical(args.take("--source"));
        args.check();
        return emit(inspect_source(command,path));
    }
    if (command=="monitor" || command=="report" || command=="logs") {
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
        if (command=="logs") {
            events::LogFilter filter;
            if (args.has("--level")) filter.min_level=events::parse_level(args.take("--level"));
            if (args.has("--attempt")) {
                const auto raw=args.take("--attempt");
                if (raw=="all") filter.attempt=0;
                else {
                    const auto n=parse_index(raw);
                    if (n==0) throw Error("attempt must be >= 1 or 'all'");
                    filter.attempt=n;
                }
            }
            if (args.has("--stage")) filter.stage=args.take("--stage");
            if (args.has("--component")) filter.component=args.take("--component");
            if (args.has("--json")) { (void)args.take("--json"); filter.json=true; }
            if (args.has("--heartbeats")) { (void)args.take("--heartbeats"); filter.include_heartbeats=true; }
            args.check();
            out << events::format_logs(log,filter) << std::flush;
            if (!out) throw std::runtime_error("cannot write logs");
            return 0;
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
        start_log(scroll?"scroll "+command:prepared?"prepared "+command:command,o.output,argc,argv);
    if (geometry_operation(operation)) {
        const Path config=fs::absolute(args.take("--config"));
        args.check();
        events::Stage watched(operation);
        events::log_info(operation,"starting geometry operation",
                         R"({"config":)" + quote_json(config.string()) + R"(,"output":)" + quote_json(o.output.string()) + "}");
        const auto res=evaluate_geometry(operation,read_json(config),config.parent_path(),o.output);
        events::log_info(operation,"completed geometry operation",res);
        watched.done("ok");
        return emit(res);
    }
    if (command=="recover-field") {
        const auto config=args.take("--config");
        args.check();
        events::Stage watched(command);
        events::log_info(command,"starting field recovery",R"({"config":)" + quote_json(config) + "}");
        const auto res=recover_field(config,o.output,binary_hash());
        events::log_info(command,"completed field recovery",res);
        watched.done("ok");
        return emit(res);
    }
    if (command=="build-pyramid") {
        const auto dir=args.take("--component");
        args.check();
        events::Stage watched(command);
        events::log_info(command,"building image pyramid",R"({"component":)" + quote_json(dir) + "}");
        const auto res=build_pyramid(dir,o.output);
        events::log_info(command,"completed image pyramid",res);
        watched.done("ok");
        return emit(res);
    }
    if (command=="decimate-obj") {
        const auto input=args.take("--input");
        const auto factor=parse_json(args.take("--factor")).size_value();
        args.check();
        events::Stage watched(command);
        events::log_info(command,"decimating mesh",
                         R"({"input":)" + quote_json(input) + R"(,"factor":)" + std::to_string(factor) + "}");
        const auto res=decimate_obj(input,o.output,factor);
        events::log_info(command,"completed mesh decimation",res);
        watched.done("ok");
        return emit(res);
    }
    if (command=="cut-handles") {
        const auto input=args.take("--input");
        const double width=args.has("--collar")?parse_json(args.take("--collar")).number():0.25;
        args.check();
        events::Stage watched(command);
        events::log_info(command,"cutting mesh handles",R"({"input":)" + quote_json(input) + "}");
        const auto res=prepare_handles(input,o.output,width);
        events::log_info(command,"completed handle cuts",res);
        watched.done("ok");
        return emit(res);
    }
    if (auto op=operations.find(command); op!=operations.end()) {
        const auto config=args.take("--config");
        args.check();
        events::Stage watched(command);
        events::log_info(command,"starting operation",
                         R"({"config":)" + quote_json(config) + R"(,"output":)" + quote_json(o.output.string()) + "}");
        const auto res=op->second(config,o.output);
        events::log_info(command,"completed operation",res);
        watched.done("ok");
        return emit(res);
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
        if (args.has("--level-range")) r.level_range=parse_signed_range(args.take("--level-range"));
        if (args.has("--batch-size")) r.batch_size=parse_index(args.take("--batch-size"));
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
        if (args.has("--sheet-lock")) { (void)args.take("--sheet-lock"); r.sheet_lock=true; }
        if (args.has("--surface-side")) r.surface_side=args.take("--surface-side");
        if (args.has("--pixel-lock")) { (void)args.take("--pixel-lock"); r.pixel_lock=true; }
        if (args.has("--recto-edges")) r.recto_edges=args.take("--recto-edges");
        if (args.has("--recto-threshold")) r.recto_threshold=parse_json(args.take("--recto-threshold")).number();
        if (args.has("--turn-metric-limit")) r.turn_metric_limit=parse_json(args.take("--turn-metric-limit")).number();
        if (args.has("--turn-metric-strict")) { (void)args.take("--turn-metric-strict"); r.turn_metric_strict=true; }
        if (args.has("--cudss")) r.cudss=args.take("--cudss");
        if (args.has("--surface-cuda")) r.surface_cuda=args.take("--surface-cuda");
        if (args.has("--surface-precision")) r.surface_precision=args.take("--surface-precision");
        if (args.has("--pitch-um")) r.pitch_um=parse_json(args.take("--pitch-um")).number();
        if (args.has("--offsets")) r.offsets_um=parse_doubles(args.take("--offsets"));
        if (args.has("--tiff-compression-level")) {
            const auto lvl=parse_index(args.take("--tiff-compression-level"));
            if (lvl<1 || lvl>9) throw Error("--tiff-compression-level must be in 1..9");
            r.tiff_compression_level=static_cast<int>(lvl);
        }
        if (args.has("--no-write-npy")) { (void)args.take("--no-write-npy"); r.write_npy=false; }
        if (args.has("--slab-cells")) r.slab_cells=parse_index(args.take("--slab-cells"));
        if (args.has("--audit")) { (void)args.take("--audit"); r.audit=true; }
        if (args.has("--max-error-sheets")) r.max_error_sheets=parse_json(args.take("--max-error-sheets")).number();
        if (args.has("--max-stretch")) r.max_stretch=parse_json(args.take("--max-stretch")).number();
        if (args.has("--until")) o.until=args.take("--until");
        if (!r.wsm.empty() || !r.fibres_model.empty()) r.provider=model_worker(args);
        args.check();
        return emit(reconstruct(r,o));
    }
    if (command=="benchmark") {
        BenchmarkOptions b;
        if (args.has("--mode")) b.mode=args.take("--mode");
        if (args.has("--stages")) b.stages=split_tokens(args.take("--stages"),',');
        if (args.has("--seconds")) b.seconds=parse_json(args.take("--seconds")).number();
        if (args.has("--ct")) b.ct=args.take("--ct");
        if (args.has("--at")) b.at=parse_shape3(args.take("--at"));
        if (args.has("--voxel-um")) b.voxel_um=parse_json(args.take("--voxel-um")).number();
        if (args.has("--field-spacing-um")) b.field_spacing_um=parse_json(args.take("--field-spacing-um")).number();
        if (args.has("--scroll-shape")) b.scroll_shape=parse_shape3(args.take("--scroll-shape"));
        if (args.has("--scroll-turns")) b.scroll_turns=parse_index(args.take("--scroll-turns"));
        if (args.has("--occupied")) b.occupied=parse_json(args.take("--occupied")).number();
        if (args.has("--air")) {
            const double raw=parse_json(args.take("--air")).number();
            if (!std::isfinite(raw) || std::floor(raw)!=raw || raw<-1.0 || raw>255.0)
                throw Error("invalid --air (expected integer in -1..255)");
            b.air=static_cast<int>(raw);
        }
        if (args.has("--device")) b.device=args.take("--device");
        if (args.has("--solver-device")) b.solver_device=args.take("--solver-device");
        if (args.has("--wsm")) b.wsm=args.take("--wsm");
        if (args.has("--wsm-sha256")) b.wsm_sha256=args.take("--wsm-sha256");
        if (args.has("--wsm-window")) b.wsm_window=parse_index(args.take("--wsm-window"));
        if (args.has("--wsm-stride")) b.wsm_stride=parse_index(args.take("--wsm-stride"));
        if (args.has("--wsm-ratio")) b.wsm_ratio=parse_index(args.take("--wsm-ratio"));
        if (args.has("--wsm-batch")) b.wsm_batch=parse_index(args.take("--wsm-batch"));
        if (args.has("--fibres-model")) b.fibres_model=args.take("--fibres-model");
        if (args.has("--fibres-sha256")) b.fibres_sha256=args.take("--fibres-sha256");
        if (args.has("--tracer")) b.tracer=args.take("--tracer");
        if (args.has("--fibres-crop")) b.fibres_crop=parse_index(args.take("--fibres-crop"));
        if (args.has("--fibres-window")) b.fibres_window=parse_index(args.take("--fibres-window"));
        if (args.has("--fibres-border")) b.fibres_border=parse_index(args.take("--fibres-border"));
        if (args.has("--fibres-batch")) b.fibres_batch=parse_index(args.take("--fibres-batch"));
        if (args.has("--fibres-precision")) b.fibres_precision=args.take("--fibres-precision");
        if (args.has("--field-nodes")) b.field_nodes=parse_index(args.take("--field-nodes"));
        if (args.has("--preconditioner")) b.preconditioner=args.take("--preconditioner");
        b.cuda_solver=optional_cuda_solver(args);
        if (args.has("--scroll-iterations")) b.scroll_iterations=parse_index(args.take("--scroll-iterations"));
        if (args.has("--mesh-nodes")) b.mesh_nodes=parse_index(args.take("--mesh-nodes"));
        if (args.has("--sheet-lock")) { (void)args.take("--sheet-lock"); b.sheet_lock=true; }
        if (args.has("--flatten")) b.flattening=args.take("--flatten");
        if (args.has("--cudss")) b.cudss=args.take("--cudss");
        if (args.has("--surface-cuda")) b.surface_cuda=args.take("--surface-cuda");
        if (args.has("--surface-precision")) b.surface_precision=args.take("--surface-precision");
        if (args.has("--pitch-um")) b.pitch_um=parse_json(args.take("--pitch-um")).number();
        if (args.has("--keep")) { (void)args.take("--keep"); b.keep=true; }
        const bool need_wsm = !b.wsm.empty() && std::find(b.stages.begin(), b.stages.end(), "winding") != b.stages.end();
        const bool need_fib = !b.fibres_model.empty() && std::find(b.stages.begin(), b.stages.end(), "fibres") != b.stages.end();
        if (need_wsm || need_fib) b.provider=model_worker(args);
        else if (args.has("--provider")) b.provider=args.take("--provider");
        args.check();
        return emit(benchmark(b,o));
    }
    if (scroll && command=="whole-solve") {
        auto parse_bit=[](const std::string& raw,const char* flag)->bool {
            if (raw=="0") return false;
            if (raw=="1") return true;
            throw Error(std::string("invalid ")+flag+" (expected 0 or 1): "+raw);
        };
        WholeScrollSolveOptions s;
        s.ct=args.take("--ct");
        if (args.has("--plan")) s.plan=args.take("--plan");
        if (args.has("--winding-manifest")) s.winding_manifest=args.take("--winding-manifest");
        if (args.has("--compact-dir")) s.compact_dir=args.take("--compact-dir");
        if (args.has("--pairs")) s.pairs=args.take("--pairs");
        if (args.has("--alpha-fib")) s.alpha_fib=parse_json(args.take("--alpha-fib")).number();
        if (args.has("--min-pair-weight")) s.min_pair_weight=parse_json(args.take("--min-pair-weight")).number();
        if (args.has("--huber-wsm")) s.huber_wsm=parse_json(args.take("--huber-wsm")).number();
        if (args.has("--huber-pairs")) s.huber_pairs=parse_json(args.take("--huber-pairs")).number();
        if (args.has("--max-lag")) s.max_lag=parse_index(args.take("--max-lag"));
        if (args.has("--irls-steps")) s.irls_steps=parse_index(args.take("--irls-steps"));
        if (args.has("--ct-voxel-um")) s.ct_voxel_um=parse_json(args.take("--ct-voxel-um")).number();
        if (args.has("--ct-origin-xyz")) s.ct_origin_xyz=parse_vec3(args.take("--ct-origin-xyz"));
        if (args.has("--frame")) s.frame=args.take("--frame");
        if (args.has("--checkpoint")) s.checkpoint=args.take("--checkpoint");
        if (args.has("--checkpoint-sha256")) s.checkpoint_sha256=args.take("--checkpoint-sha256");
        if (args.has("--devices")) s.devices=args.take("--devices");
        if (args.has("--superband-z")) s.superband_z=parse_index(args.take("--superband-z"));
        if (args.has("--superband-halo")) s.superband_halo=parse_index(args.take("--superband-halo"));
        if (args.has("--overlap-pack")) s.overlap_pack=parse_bit(args.take("--overlap-pack"),"--overlap-pack");
        if (args.has("--delete-raw-npz")) { (void)args.take("--delete-raw-npz"); s.delete_raw_npz=true; }
        if (args.has("--prob-peaks")) s.prob_peaks=parse_bit(args.take("--prob-peaks"),"--prob-peaks");
        if (args.has("--inpaint-passes")) s.inpaint_passes=parse_index(args.take("--inpaint-passes"));
        if (args.has("--schwarz-sweeps")) s.schwarz_sweeps=parse_index(args.take("--schwarz-sweeps"));
        if (args.has("--coarse-ds")) s.coarse_ds=parse_index(args.take("--coarse-ds"));
        if (args.has("--out-dtype")) s.out_dtype=args.take("--out-dtype");
        if (args.has("--rtol")) s.rtol=parse_json(args.take("--rtol")).number();
        if (args.has("--vram-util")) s.vram_util=parse_json(args.take("--vram-util")).number();
        if (args.has("--precision")) s.precision=args.take("--precision");
        if (args.has("--layout")) s.layout=args.take("--layout");
        if (args.has("--algorithms")) s.algorithms=args.take("--algorithms");
        if (args.has("--grad-fp32")) s.grad_fp32=parse_bit(args.take("--grad-fp32"),"--grad-fp32");
        if (args.has("--batch")) s.batch=parse_index(args.take("--batch"));
        if (args.has("--readers")) s.readers=parse_index(args.take("--readers"));
        if (args.has("--writers")) s.writers=parse_index(args.take("--writers"));
        if (args.has("--resume")) { (void)args.take("--resume"); s.resume=true; }
        s.cuda_solver=optional_cuda_solver(args);
        if (s.cuda_solver.empty())
            throw Error("missing --cuda-solver: no sprezzatura-scroll-cuda beside this program");
        if (!s.plan.empty()) s.provider=model_worker(args);
        else if (args.has("--provider")) throw Error("--provider requires --plan");
        args.check();
        events::Stage watched("scroll whole-solve");
        events::log_info("scroll whole-solve","starting whole-scroll solve",
                         R"({"output":)" + quote_json(o.output.string()) + R"(,"devices":)" + quote_json(s.devices) + "}");
        const auto res=whole_scroll_solve(s,o);
        events::log_info("scroll whole-solve","completed whole-scroll solve",res);
        watched.done("ok");
        return emit(res);
    }
    if (scroll && command=="whole-extract") {
        WholeScrollExtractOptions e;
        e.run_dir=args.take("--run");
        e.levels=args.take("--levels");
        if (args.has("--z-band-planes")) e.z_band_planes=parse_index(args.take("--z-band-planes"));
        if (args.has("--z-overlap-planes")) e.z_overlap_planes=parse_index(args.take("--z-overlap-planes"));
        if (args.has("--no-sheet-lock")) { (void)args.take("--no-sheet-lock"); e.sheet_lock=false; }
        if (args.has("--pitch-um")) e.pitch_um=parse_json(args.take("--pitch-um")).number();
        if (args.has("--offsets-um")) {
            for (const auto& tok:split_tokens(args.take("--offsets-um"),','))
                e.offsets_um.push_back(parse_json(tok).number());
        }
        if (args.has("--sheet-step")) e.sheet_step=parse_json(args.take("--sheet-step")).number();
        if (args.has("--audit")) { (void)args.take("--audit"); e.audit=true; }
        if (args.has("--max-error-sheets")) e.max_error_sheets=parse_json(args.take("--max-error-sheets")).number();
        if (args.has("--max-stretch")) e.max_stretch=parse_json(args.take("--max-stretch")).number();
        args.check();
        events::Stage watched("scroll whole-extract");
        events::log_info("scroll whole-extract","starting whole-scroll extract",
                         R"({"run":)" + quote_json(e.run_dir.string()) + R"(,"output":)" + quote_json(o.output.string()) + "}");
        const auto res=whole_scroll_extract(e,o);
        events::log_info("scroll whole-extract","completed whole-scroll extract",res);
        watched.done("ok");
        return emit(res);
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
            o.keep_sweeps=parse_json(args.take("--keep-sweeps")).size_value();
            if (!*o.keep_sweeps) throw Error("--keep-sweeps must keep at least one sweep");
        }
        args.check();
        return emit(command=="solve" ? scroll_solve(config,o) : scroll_run(config,o));
    }
    if (command=="infer" || command=="infer-tiles") {
        const auto provider=args.take("--provider"), config=args.take("--config");
        const auto weights=args.take("--checkpoint"), model=args.take("--model");
        if (model!="sd2" && model!="winding-surface" && !(command=="infer-tiles" && model=="fibre-maps"))
            throw Error("expected winding-surface, sd2 or (for infer-tiles) fibre-maps");
        const auto device=args.has("--device")?args.take("--device"):"cpu";
        args.check();
        auto execute=command=="infer" ? infer : infer_tiles;
        return emit(execute(config,provider,weights,model,device,o));
    }
    if (command=="fibres" || command=="winding") {
        const auto provider=model_worker(args), config=args.take("--config");
        const auto weights=args.take("--checkpoint");
        const auto device=args.has("--device")?args.take("--device"):"cpu";
        Path profile;
        if (args.has("--precision-profile")) {
            profile=args.take("--precision-profile");
            if (profile.empty()) throw Error("expected a precision profile file");
        }
        args.check();
        return emit((command=="fibres" ? fibre_stream : winding_stream)(config,provider,weights,device,o,profile));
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
    if ((scroll || (prepared && command=="build")) && !args.has("--config"))
        throw Error("observations or tiles require --config");
    if (scroll && o.iterations) throw Error("scroll merge has no iteration budget");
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
char* sdk_copy(const std::string& text) {
    auto* p=static_cast<char*>(std::malloc(text.size()+1));
    if (p) std::memcpy(p,text.c_str(),text.size()+1);
    return p;
}

void sdk_set_error(char** slot, const std::string& text) {
    if (slot) *slot = sdk_copy(text);
}

bool sdk_is_remote_url(std::string_view s) {
    return s.starts_with("http://") || s.starts_with("https://") || s.starts_with("s3://");
}

std::string sdk_sha256_bytes(std::string_view bytes) {
    unsigned char digest[32]{};
    unsigned count = 0;
    if (EVP_Digest(bytes.data(), bytes.size(), digest, &count, EVP_sha256(), nullptr) != 1 || count != 32) {
        throw std::runtime_error("SHA-256 failed");
    }
    constexpr auto digits = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (unsigned char b : digest) {
        out += digits[b >> 4];
        out += digits[b & 15];
    }
    return out;
}

std::string sdk_sha256_file(const fs::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) throw std::runtime_error("cannot open Zarr file for hashing");
    struct FdGuard {
        int fd;
        ~FdGuard() { ::close(fd); }
    } fd_guard{fd};
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        throw std::runtime_error("Zarr object is not a regular file");
    }
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
        throw std::runtime_error("SHA-256 init failed");
    }
    char buf[65536];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("cannot read Zarr file for hashing");
        }
        if (n == 0) break;
        if (EVP_DigestUpdate(ctx.get(), buf, static_cast<std::size_t>(n)) != 1) {
            throw std::runtime_error("SHA-256 update failed");
        }
    }
    unsigned char digest[32]{};
    unsigned count = 0;
    if (EVP_DigestFinal_ex(ctx.get(), digest, &count) != 1 || count != 32) {
        throw std::runtime_error("SHA-256 final failed");
    }
    constexpr auto digits = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (unsigned char b : digest) {
        out += digits[b >> 4];
        out += digits[b & 15];
    }
    return out;
}

enum class PinStatus { Missing, Valid, Corrupted };

PinStatus sdk_read_pin(const fs::path& pin_path, std::string& digest_out) {
    const int fd = ::open(pin_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        if (errno == ENOENT || errno == ENOTDIR) return PinStatus::Missing;
        return PinStatus::Corrupted;
    }
    struct FdGuard {
        int fd;
        ~FdGuard() { ::close(fd); }
    } fd_guard{fd};
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != 64) return PinStatus::Corrupted;
    std::string buf(64, '\0');
    std::size_t off = 0;
    while (off < 64) {
        const ssize_t n = ::read(fd, buf.data() + off, 64 - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return PinStatus::Corrupted;
        off += static_cast<std::size_t>(n);
    }
    if (buf.find_first_not_of("0123456789abcdef") != std::string::npos) return PinStatus::Corrupted;
    digest_out = std::move(buf);
    return PinStatus::Valid;
}

void sdk_ensure_pins_dir(const fs::path& pins_dir) {
    if (::mkdir(pins_dir.c_str(), 0700) != 0 && errno != EEXIST) {
        throw std::runtime_error("cannot create Zarr pins directory");
    }
    if (!fs::is_directory(fs::symlink_status(pins_dir))) {
        throw std::runtime_error("Zarr pins path is not a directory");
    }
}

void sdk_write_pin_atomic(const fs::path& pins_dir, const fs::path& pin_path, const std::string& digest) {
    sdk_ensure_pins_dir(pins_dir);
    std::string tmp = (pins_dir / ".pin-tmp-XXXXXX").string();
    const int fd = ::mkstemp(tmp.data());
    if (fd < 0) throw std::runtime_error("cannot create temporary pin file");
    struct Cleanup {
        int fd;
        const std::string& path;
        ~Cleanup() {
            if (fd >= 0) ::close(fd);
            ::unlink(path.c_str());
        }
    } guard{fd, tmp};
    std::size_t off = 0;
    while (off < digest.size()) {
        const ssize_t n = ::write(fd, digest.data() + off, digest.size() - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("cannot write pin file");
        off += static_cast<std::size_t>(n);
    }
    ::close(fd);
    guard.fd = -1;
    if (::rename(tmp.c_str(), pin_path.c_str()) != 0) {
        throw std::runtime_error("cannot publish pin file");
    }
}

void sdk_parse_zarr_encoding(const fs::path& root, std::string& meta_filename,
                             std::string& meta_sha256, std::string& separator,
                             bool& prefix_c, bool& is_v3, bool compute_sha) {
    const fs::path z3 = root / "zarr.json";
    const fs::path z2 = root / ".zarray";
    const fs::path remote_z3 = root / ".remote_zarr.json";
    is_v3 = fs::is_regular_file(fs::symlink_status(z3));
    const fs::path meta_path = is_v3 ? z3 : z2;
    meta_filename = (is_v3 && fs::is_regular_file(fs::symlink_status(remote_z3)))
                        ? ".remote_zarr.json"
                        : (is_v3 ? "zarr.json" : ".zarray");
    std::ifstream in(meta_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open Zarr metadata");
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string raw = ss.str();
    if (raw.empty() || raw.size() > (1u << 20)) {
        throw std::runtime_error("invalid Zarr metadata size");
    }
    if (compute_sha) {
        meta_sha256 = sdk_sha256_bytes(raw);
    }
    const Json meta = parse_json(raw);
    if (is_v3) {
        const auto& enc = meta.at("chunk_key_encoding");
        const std::string enc_name = enc.at("name").str();
        prefix_c = (enc_name == "default");
        separator = (enc.has("configuration") && enc.at("configuration").has("separator"))
                        ? enc.at("configuration").at("separator").str()
                        : (prefix_c ? "/" : ".");
    } else {
        prefix_c = false;
        separator = meta.has("dimension_separator") ? meta.at("dimension_separator").str() : ".";
    }
}

} // namespace

struct sz_zarr_session {
    bool remote = false;
    bool online = false;
    bool is_v3 = false;
    std::unique_ptr<wf::flow::ZarrCache> cache;
    std::unique_ptr<wf::flow::ArrayReader> reader;
    fs::path local_root;
    fs::path pins_dir;
    std::string meta_filename;
    std::string meta_sha256;
    std::string separator = ".";
    bool prefix_c = false;
    std::vector<std::size_t> shape;
    std::vector<std::size_t> chunks;
    mutable std::mutex mu;
    mutable std::condition_variable pin_cv;
    std::set<std::string> pinning_in_flight;
    std::map<std::string, std::string> chunk_pins;

    std::string chunk_key(std::size_t cz, std::size_t cy, std::size_t cx) const {
        std::string key;
        if (prefix_c) {
            key = "c";
            key += separator;
        }
        key += std::to_string(cz);
        key += separator;
        key += std::to_string(cy);
        key += separator;
        key += std::to_string(cx);
        return key;
    }
};

namespace {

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

SZ_API int sz_classify_predicates_v1(int mode,size_t count,const double* rows,int8_t* codes) {
    if (!count || count>65536) return SZ_INVALID;
    const auto status=wf_cpu_filter(mode,static_cast<int>(count),rows,codes);
    return status==-3 ? SZ_FP_ENVIRONMENT : status;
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

SZ_API int sz_zarr_open_v1(const char* source, const char* cache_dir,
                           const char* format, int online,
                           const char* metadata_sha256,
                           sz_zarr_session_t** out_session, char** out_error) try {
    if (out_error) *out_error = nullptr;
    if (!out_session) return SZ_INVALID;
    *out_session = nullptr;
    if (!source || !*source) {
        sdk_set_error(out_error, "source must be non-empty");
        return SZ_INVALID;
    }
    const std::string src(source);
    auto sess = std::make_unique<sz_zarr_session>();
    sess->remote = sdk_is_remote_url(src);
    sess->online = (online != 0);

    if (sess->remote) {
        if (!cache_dir || !*cache_dir) {
            sdk_set_error(out_error, "remote Zarr session requires cache_dir");
            return SZ_INVALID;
        }
        wf::flow::RemoteZarrOptions opt;
        opt.url = src;
        opt.cache_dir = fs::path(cache_dir);
        opt.format = (format && *format) ? std::string(format) : std::string("auto");
        opt.online = sess->online;
        opt.allow_sparse_404 = true;
        if (metadata_sha256 && *metadata_sha256) {
            opt.metadata_sha256 = metadata_sha256;
        }
        try {
            sess->cache = std::make_unique<wf::flow::ZarrCache>(opt);
        } catch (const std::exception& e) {
            const std::string msg = e.what();
            sdk_set_error(out_error, msg);
            if (msg.find("optional libcurl build") != std::string::npos) return SZ_UNSUPPORTED;
            if (msg.find("SHA-256 mismatch") != std::string::npos ||
                msg.find("metadata mismatch") != std::string::npos) {
                return SZ_TAMPERED;
            }
            if (!sess->online && msg.find("unavailable") != std::string::npos) {
                return SZ_NOT_FOUND;
            }
            return SZ_INVALID;
        }
        sess->local_root = sess->cache->local_root();
        sess->pins_dir = sess->local_root / ".pins";
        std::string unused_sha;
        sdk_parse_zarr_encoding(sess->local_root, sess->meta_filename, unused_sha,
                                sess->separator, sess->prefix_c, sess->is_v3, false);
        const auto st = sess->cache->stats();
        sess->meta_sha256 = st.metadata_sha256;
        const fs::path meta_pin = sess->pins_dir / sdk_sha256_bytes(sess->meta_filename);
        std::string existing_pin;
        const PinStatus pin_status = sdk_read_pin(meta_pin, existing_pin);
        if (pin_status == PinStatus::Corrupted) {
            sdk_set_error(out_error, "cached CT object changed");
            return SZ_TAMPERED;
        }
        if (pin_status == PinStatus::Valid) {
            if (existing_pin != sess->meta_sha256) {
                sdk_set_error(out_error, "cached CT object changed");
                return SZ_TAMPERED;
            }
        } else if (sess->online) {
            sdk_write_pin_atomic(sess->pins_dir, meta_pin, sess->meta_sha256);
        }
        sess->reader = std::make_unique<wf::flow::ArrayReader>(sess->local_root);
        sess->shape = sess->cache->shape();
        sess->chunks = sess->cache->chunks();
    } else {
        sess->local_root = fs::path(src);
        if (!fs::is_directory(sess->local_root)) {
            sdk_set_error(out_error, "missing local Zarr directory");
            return SZ_NOT_FOUND;
        }
        sess->reader = std::make_unique<wf::flow::ArrayReader>(sess->local_root);
        sdk_parse_zarr_encoding(sess->local_root, sess->meta_filename, sess->meta_sha256,
                                sess->separator, sess->prefix_c, sess->is_v3, true);
        if (metadata_sha256 && *metadata_sha256 && sess->meta_sha256 != metadata_sha256) {
            sdk_set_error(out_error, "source metadata changed");
            return SZ_TAMPERED;
        }
        sess->shape = sess->reader->shape();
        sess->chunks = sess->reader->chunks();
    }

    if (sess->shape.size() != 3 || sess->chunks.size() != 3) {
        sdk_set_error(out_error, "expected rank-3 ZYX Zarr array");
        return SZ_INVALID;
    }
    *out_session = sess.release();
    return 0;
} catch (const std::bad_alloc&) {
    return SZ_NO_MEMORY;
} catch (const std::exception& e) {
    sdk_set_error(out_error, e.what());
    return SZ_INVALID;
} catch (...) {
    sdk_set_error(out_error, "unknown error opening Zarr session");
    return SZ_INVALID;
}

SZ_API int sz_zarr_info_v1(const sz_zarr_session_t* session,
                           char** out_json, char** out_error) try {
    if (out_error) *out_error = nullptr;
    if (!out_json) return SZ_INVALID;
    *out_json = nullptr;
    if (!session) {
        sdk_set_error(out_error, "null Zarr session");
        return SZ_INVALID;
    }
    Json::Object obj;
    obj["local_root"] = Json(session->local_root.string());
    obj["format"] = Json(std::string(session->is_v3 ? "v3" : "v2"));
    obj["metadata_sha256"] = Json(session->meta_sha256);
    obj["metadata_filename"] = Json(session->meta_filename);
    obj["separator"] = Json(session->separator);
    obj["remote"] = Json(session->remote);
    auto to_json_list = [](const std::vector<std::size_t>& v) {
        Json::List list;
        list.reserve(v.size());
        for (std::size_t x : v) list.emplace_back(Json::Number{std::to_string(x)});
        return Json(std::move(list));
    };
    obj["shape"] = to_json_list(session->shape);
    obj["chunks"] = to_json_list(session->chunks);
    if (session->cache) {
        const auto st = session->cache->stats();
        obj["chunks_hit"] = Json(Json::Number{std::to_string(st.chunks_hit)});
        obj["chunks_downloaded"] = Json(Json::Number{std::to_string(st.chunks_downloaded)});
        obj["chunks_absent"] = Json(Json::Number{std::to_string(st.chunks_absent)});
        obj["bytes_downloaded"] = Json(Json::Number{std::to_string(st.bytes_downloaded)});
    } else {
        obj["chunks_hit"] = Json(Json::Number{"0"});
        obj["chunks_downloaded"] = Json(Json::Number{"0"});
        obj["chunks_absent"] = Json(Json::Number{"0"});
        obj["bytes_downloaded"] = Json(Json::Number{"0"});
    }
    Json::Object pins;
    {
        std::lock_guard<std::mutex> lk(session->mu);
        for (const auto& [k, v] : session->chunk_pins) {
            pins[k] = Json(v);
        }
    }
    obj["chunks_sha256"] = Json(std::move(pins));
    const std::string dumped = Json(std::move(obj)).dump();
    *out_json = sdk_copy(dumped);
    if (!*out_json) return SZ_NO_MEMORY;
    return 0;
} catch (const std::bad_alloc&) {
    return SZ_NO_MEMORY;
} catch (const std::exception& e) {
    sdk_set_error(out_error, e.what());
    return SZ_INVALID;
} catch (...) {
    sdk_set_error(out_error, "unknown error querying Zarr session");
    return SZ_INVALID;
}

SZ_API int sz_zarr_crop_f64_v1(sz_zarr_session_t* session,
                               const size_t* lo, const size_t* hi,
                               double* destination, size_t count,
                               char** out_error) try {
    if (out_error) *out_error = nullptr;
    if (!session || !lo || !hi || !destination || !count) {
        sdk_set_error(out_error, "invalid crop arguments");
        return SZ_INVALID;
    }
    size_t size = 1;
    wf::flow::Shape start{}, stop{};
    for (size_t i = 0; i < 3; ++i) {
        start[i] = lo[i];
        stop[i] = hi[i];
        if (stop[i] <= start[i] || stop[i] > session->shape[i] || stop[i] - start[i] > count / size) {
            sdk_set_error(out_error, "Invalid crop");
            return SZ_INVALID;
        }
        size *= stop[i] - start[i];
    }
    if (size != count) {
        sdk_set_error(out_error, "Invalid crop");
        return SZ_INVALID;
    }

    const std::size_t cz0 = start[0] / session->chunks[0], cz1 = 1 + (stop[0] - 1) / session->chunks[0];
    const std::size_t cy0 = start[1] / session->chunks[1], cy1 = 1 + (stop[1] - 1) / session->chunks[1];
    const std::size_t cx0 = start[2] / session->chunks[2], cx1 = 1 + (stop[2] - 1) / session->chunks[2];

    std::vector<std::string> keys;
    keys.reserve((cz1 - cz0) * (cy1 - cy0) * (cx1 - cx0));
    for (std::size_t cz = cz0; cz < cz1; ++cz)
        for (std::size_t cy = cy0; cy < cy1; ++cy)
            for (std::size_t cx = cx0; cx < cx1; ++cx)
                keys.push_back(session->chunk_key(cz, cy, cx));

    // Synchronize chunk pin discovery/registration across concurrent callers so each
    // chunk is hashed at most once per session and chunk_pins is never raced.
    std::vector<std::string> unpinned;
    {
        std::unique_lock<std::mutex> lk(session->mu);
        for (;;) {
            unpinned.clear();
            bool wait_other = false;
            for (const auto& key : keys) {
                if (session->chunk_pins.contains(key)) continue;
                if (session->pinning_in_flight.contains(key)) {
                    wait_other = true;
                    break;
                }
                unpinned.push_back(key);
            }
            if (wait_other) {
                session->pin_cv.wait(lk);
                continue;
            }
            for (const auto& key : unpinned) {
                session->pinning_in_flight.insert(key);
            }
            break;
        }
    }
    struct PinFlightGuard {
        sz_zarr_session* sess;
        const std::vector<std::string>& mine;
        bool active = true;
        ~PinFlightGuard() {
            if (!active || mine.empty()) return;
            {
                std::lock_guard<std::mutex> lk(sess->mu);
                for (const auto& k : mine) sess->pinning_in_flight.erase(k);
            }
            sess->pin_cv.notify_all();
        }
    } pin_flight{session, unpinned, !unpinned.empty()};

    std::vector<std::pair<std::string, std::string>> new_pins;
    new_pins.reserve(unpinned.size());

    if (session->remote) {
        std::vector<std::string> newly_fetched;
        for (const auto& key : unpinned) {
            const fs::path chunk_path = session->local_root / fs::path(key);
            const fs::path absent_path = session->local_root / ".absent" / fs::path(key);
            if (fs::exists(fs::symlink_status(chunk_path))) {
                const fs::path pin_path = session->pins_dir / sdk_sha256_bytes(key);
                std::string expected_pin;
                const PinStatus ps = sdk_read_pin(pin_path, expected_pin);
                if (ps == PinStatus::Corrupted) {
                    sdk_set_error(out_error, "cached CT object changed");
                    return SZ_TAMPERED;
                }
                const std::string actual = sdk_sha256_file(chunk_path);
                if (ps == PinStatus::Valid && actual != expected_pin) {
                    sdk_set_error(out_error, "cached CT object changed");
                    return SZ_TAMPERED;
                }
                if (ps == PinStatus::Missing && session->online) {
                    sdk_write_pin_atomic(session->pins_dir, pin_path, actual);
                }
                new_pins.emplace_back(key, actual);
            } else if (fs::is_regular_file(fs::symlink_status(absent_path))) {
                // Confirmed sparse-absent chunk: ArrayReader decodes as declared fill_value.
                continue;
            } else {
                newly_fetched.push_back(key);
            }
        }
        if (!newly_fetched.empty()) {
            if (!session->online) {
                sdk_set_error(out_error, "missing cached CT chunk");
                return SZ_NOT_FOUND;
            }
            try {
                session->cache->ensure_crop(start, stop);
            } catch (const std::exception& e) {
                const std::string msg = e.what();
                sdk_set_error(out_error, msg);
                if (msg.find("404") != std::string::npos ||
                    msg.find("missing cached Zarr chunk") != std::string::npos) {
                    return SZ_NOT_FOUND;
                }
                return SZ_INVALID;
            }
            for (const auto& key : newly_fetched) {
                const fs::path chunk_path = session->local_root / fs::path(key);
                const fs::path absent_path = session->local_root / ".absent" / fs::path(key);
                if (!fs::is_regular_file(fs::symlink_status(chunk_path))) {
                    if (fs::is_regular_file(fs::symlink_status(absent_path))) {
                        // Sparse HTTP 404 chunk confirmed by ZarrCache.
                        continue;
                    }
                    sdk_set_error(out_error, "missing cached CT chunk");
                    return SZ_NOT_FOUND;
                }
                std::string digest;
                if (!session->cache->downloaded_sha256(key, digest)) {
                    digest = sdk_sha256_file(chunk_path);
                }
                const fs::path pin_path = session->pins_dir / sdk_sha256_bytes(key);
                std::string existing_pin;
                const PinStatus ps = sdk_read_pin(pin_path, existing_pin);
                if (ps == PinStatus::Corrupted) {
                    sdk_set_error(out_error, "cached CT object changed");
                    return SZ_TAMPERED;
                }
                if (ps == PinStatus::Valid) {
                    if (existing_pin != digest) {
                        sdk_set_error(out_error, "remote CT object changed");
                        return SZ_TAMPERED;
                    }
                } else {
                    sdk_write_pin_atomic(session->pins_dir, pin_path, digest);
                }
                new_pins.emplace_back(key, std::move(digest));
            }
        }
        if (!unpinned.empty()) {
            std::lock_guard<std::mutex> lk(session->mu);
            for (auto& [k, d] : new_pins) session->chunk_pins.emplace(std::move(k), std::move(d));
            for (const auto& k : unpinned) session->pinning_in_flight.erase(k);
            pin_flight.active = false;
            session->pin_cv.notify_all();
        }
        const auto data = session->reader->crop(start, stop);
        if (data.data.size() != count) {
            sdk_set_error(out_error, "Cannot decode native CT crop");
            return SZ_INVALID;
        }
        std::copy(data.data.begin(), data.data.end(), destination);
        return 0;
    }

    // Local session backed by persistent ArrayReader.
    for (const auto& key : unpinned) {
        const fs::path chunk_path = session->local_root / fs::path(key);
        const fs::path absent_path = session->local_root / ".absent" / fs::path(key);
        if (!fs::is_regular_file(fs::symlink_status(chunk_path))) {
            if (fs::is_regular_file(fs::symlink_status(absent_path))) {
                continue;
            }
            sdk_set_error(out_error, "missing local CT chunk");
            return SZ_NOT_FOUND;
        }
        new_pins.emplace_back(key, sdk_sha256_file(chunk_path));
    }
    if (!unpinned.empty()) {
        std::lock_guard<std::mutex> lk(session->mu);
        for (auto& [k, d] : new_pins) session->chunk_pins.emplace(std::move(k), std::move(d));
        for (const auto& k : unpinned) session->pinning_in_flight.erase(k);
        pin_flight.active = false;
        session->pin_cv.notify_all();
    }
    const auto data = session->reader->crop(start, stop);
    if (data.data.size() != count) {
        sdk_set_error(out_error, "Cannot decode native CT crop");
        return SZ_INVALID;
    }
    std::copy(data.data.begin(), data.data.end(), destination);
    return 0;
} catch (const std::bad_alloc&) {
    return SZ_NO_MEMORY;
} catch (const std::exception& e) {
    sdk_set_error(out_error, e.what());
    return SZ_INVALID;
} catch (...) {
    sdk_set_error(out_error, "Cannot decode native CT crop");
    return SZ_INVALID;
}

SZ_API int sz_zarr_verify_v1(const sz_zarr_session_t* session, char** out_error) try {
    if (out_error) *out_error = nullptr;
    if (!session) {
        sdk_set_error(out_error, "null Zarr session");
        return SZ_INVALID;
    }
    if (session->cache) {
        try {
            session->cache->verify_metadata_pin();
        } catch (const std::exception&) {
            sdk_set_error(out_error, "source metadata changed");
            return SZ_TAMPERED;
        }
    } else {
        const fs::path meta_path = session->local_root / session->meta_filename;
        if (!fs::is_regular_file(fs::symlink_status(meta_path)) ||
            sdk_sha256_file(meta_path) != session->meta_sha256) {
            sdk_set_error(out_error, "source metadata changed");
            return SZ_TAMPERED;
        }
    }
    std::vector<std::pair<std::string, std::string>> pins_snapshot;
    {
        std::lock_guard<std::mutex> lk(session->mu);
        pins_snapshot.reserve(session->chunk_pins.size());
        for (const auto& [k, v] : session->chunk_pins) pins_snapshot.emplace_back(k, v);
    }
    for (const auto& [key, expected] : pins_snapshot) {
        const fs::path chunk_path = session->local_root / fs::path(key);
        if (!fs::is_regular_file(fs::symlink_status(chunk_path)) ||
            sdk_sha256_file(chunk_path) != expected) {
            sdk_set_error(out_error, "source chunk changed");
            return SZ_TAMPERED;
        }
    }
    return 0;
} catch (const std::bad_alloc&) {
    return SZ_NO_MEMORY;
} catch (const std::exception&) {
    sdk_set_error(out_error, "source chunk changed");
    return SZ_TAMPERED;
} catch (...) {
    sdk_set_error(out_error, "source chunk changed");
    return SZ_TAMPERED;
}

SZ_API void sz_zarr_close_v1(sz_zarr_session_t* session) {
    delete session;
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
