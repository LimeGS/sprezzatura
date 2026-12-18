#include "drivers.hpp"
#include <openssl/evp.h>
#include <bit>
#include <charconv>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <spawn.h>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

namespace quant {
using namespace std::string_literals;
Mapping::Mapping(const Path& path) {
    int fd = open(path.c_str(), O_RDONLY|O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot read "+path.string());
    struct stat s{};
    if (fstat(fd,&s) != 0 || !S_ISREG(s.st_mode) || s.st_size < 0) {
        close(fd);
        throw std::runtime_error("invalid input "+path.string());
    }
    bytes = size_t(s.st_size);
    data = bytes ? mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0) : nullptr;
    close(fd);
    if (data == MAP_FAILED) throw std::runtime_error("cannot map "+path.string());
}
Mapping::~Mapping() { if (bytes) munmap(const_cast<void*>(data),bytes); }
Maps Mapping::maps() const {
    require(bytes%sizeof(float) == 0,"invalid native map length");
    return {static_cast<const float*>(data),bytes/sizeof(float)};
}
std::string digest(std::string_view data) {
    unsigned char raw[32];
    unsigned size = 0;
    require(EVP_Digest(data.data(),data.size(),raw,&size,EVP_sha256(),nullptr) == 1 && size == 32,"SHA256 failed");
    std::string out;
    for (auto x : raw) {
        constexpr auto hex = "0123456789abcdef";
        out += hex[x>>4];
        out += hex[x&15];
    }
    return out;
}
Temp::Temp(const Path& parent) {
    auto pattern = (parent/"quant-XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot create private temporary directory");
    path = pattern;
}
Temp::~Temp() {
    std::error_code error;
    std::filesystem::remove_all(path,error);
}

int process(const Names& command,const Path& input,const Path& output,const Path& log,const Json& env,
            const Path& cwd,bool clean) {
    Names vars;
    for (auto p = environ; *p; ++p) {
        std::string entry(*p);
        if (clean && entry.starts_with("SPREZZATURA_NN_")) continue;
        if (!env.contains(entry.substr(0,entry.find('=')))) vars.push_back(entry);
    }
    for (const auto& [key,value] : env.items()) vars.push_back(key+"="+value.get<std::string>());
    auto pointers = [](const Names& names) {
        std::vector<char*> out;
        for (auto& item : names) out.push_back(const_cast<char*>(item.c_str()));
        out.push_back(nullptr);
        return out;
    };
    auto args = pointers(command), settings = pointers(vars);
    posix_spawn_file_actions_t files;
    if (posix_spawn_file_actions_init(&files)) throw std::runtime_error("cannot prepare native process");
    pid_t pid;
    const int flags = O_WRONLY|O_CREAT|O_TRUNC|O_NOFOLLOW;
    const bool failed = posix_spawn_file_actions_addopen(&files,0,input.c_str(),O_RDONLY,0) ||
                        posix_spawn_file_actions_addopen(&files,1,output.c_str(),flags,0600) ||
                        posix_spawn_file_actions_addopen(&files,2,log.c_str(),flags,0600) ||
                        (!cwd.empty() && posix_spawn_file_actions_addchdir_np(&files,cwd.c_str())) ||
                        posix_spawn(&pid,args[0],&files,nullptr,args.data(),settings.data());
    posix_spawn_file_actions_destroy(&files);
    if (failed) throw std::runtime_error("cannot start "+command.front());
    int status;
    while (waitpid(pid,&status,0) < 0) if (errno != EINTR) throw std::runtime_error("waitpid failed");
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
std::string run(const Names& command,const Path& input,const Path& output,const Json& env) {
    const auto log = output.string()+".log";
    int rc = process(command,input,output,log,env,{},false);
    std::string text(Mapping(log).view());
    if (rc)
        throw std::runtime_error("native process failed: "+text.substr(text.size() > 4000 ? text.size()-4000 : 0));
    return text;
}

namespace {
constexpr auto surface = "SPREZZATURA_NN_SURFACE_INPUT";
int integer(const std::string& text) {
    int value = 0;
    const auto end = text.data()+text.size();
    auto result = std::from_chars(text.data(),end,value);
    require(result.ec == std::errc{} && result.ptr == end,"invalid integer: "+text);
    return value;
}
} // namespace
void check_surface(const std::string& log,const std::string& scale) {
    Names markers;
    std::istringstream lines(log);
    for (std::string line; std::getline(lines,line);)
        if (line.starts_with("surface_input")) markers.push_back(line);
    require((markers.empty() && scale == "scaled") || markers == Names{"surface_input "+scale},
            "native benchmark surface input mismatch");
}
namespace {
Json forward(const Cube& c,const Path& binary,const Path& checkpoint,const Json& env,const Path& input,
             const Path& output,size_t warmup,size_t count) {
    const auto log = run({binary.string(),c.device,c.model,checkpoint.string(),std::to_string(c.side),"bf16"},
                         input,output,env);
    const auto maps = Mapping(output);
    require(maps.maps().size() == count*c.elements(),"invalid native map length");
    std::istringstream lines(log);
    std::string backend;
    std::vector<double> times;
    for (std::string line; std::getline(lines,line);) {
        if (line.starts_with("forward_ms ")) {
            double t;
            const auto end = line.data()+line.size();
            const auto result = std::from_chars(line.data()+11,end,t);
            require(result.ec == std::errc{} && result.ptr == end && positive(t),"invalid native forward timings");
            times.push_back(t);
        }
        if (backend.empty() && line.starts_with(c.model+" bf16 ")) backend = line;
    }
    require(times.size() == count,"invalid native forward timings");
    require(backend.find(" bf16 channel-first") != std::string::npos,"expected native BF16 channel-first");
    if (c.model == "winding") check_surface(log,env.at(surface));
    auto split = times.begin()+warmup;
    return {{"backend",backend},{"warmup_ms",std::vector<double>(times.begin(),split)},
            {"forward_ms",std::vector<double>(split,times.end())},{"maps_sha256",digest(maps.view())}};
}

Json compare(const Cube& c,Maps a,Maps b,bool warmup) {
    size_t different = 0;
    bool finite = true;
    double peak = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        different += std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]);
        finite &= std::isfinite(a[i]) && std::isfinite(b[i]);
        peak = std::max(peak,std::abs(double(a[i])-b[i]));
    }
    Json row{{"warmup",warmup},{"finite",finite},{"different_values",different},
             {"max_abs",finite ? Json(peak) : Json(nullptr)},{"passed",finite && !different}};
    if (finite && !warmup) {
        try { row["geometry"] = geometry(c,a,b); }
        catch (const std::invalid_argument& e) { row["geometry"] = {{"passed",false},{"error",e.what()}}; }
        if (row.at("geometry").at("passed") == false) row["passed"] = false;
    }
    return row;
}
} // namespace

Json bench(const Names& args) {
    Names paths;
    std::map<std::string,std::string> options{{"device","cpu"},{"surface-input","scaled"},
                                              {"border","8"},{"ridge-worker",""}};
    for (size_t i = 0; i < args.size(); ++i) {
        if (!args[i].starts_with("--")) { paths.push_back(args[i]); continue; }
        const auto key = args[i].substr(2);
        require(++i < args.size() && options.contains(key),"invalid benchmark option "+key);
        options[key] = args[i];
    }
    require(paths.size() >= 5,"bench BINARY MODEL CHECKPOINT SIDE CUBES...");
    Cube c{paths[1],integer(paths[3]),integer(options.at("border")),options["ridge-worker"],options["device"]};
    const size_t n = c.elements();
    require(c.worker.empty() || (c.model == "qual" && c.border >= 8),"ridge counts require Qual and border >= 8");
    Json report{{"model",c.model},{"side",c.side},{"border",c.border},{"device",c.device},
                {"binary_sha256",digest(Mapping(paths[0]).view())},{"checkpoint_sha256",digest(Mapping(paths[2]).view())}};
    Json env = Json::object();
    const auto& scale = options.at("surface-input");
    require(scale == "scaled" || (scale == "raw" && c.model == "winding"),"invalid surface input");
    if (c.model == "winding") report["surface_input"] = env[surface] = scale;
    Temp dir(std::filesystem::temp_directory_path());
    const auto input = dir.path/"ct";
    std::ofstream stream(input,std::ios::binary);
    stream.exceptions(std::ios::badbit|std::ios::failbit);
    auto& windows = report["windows"];
    for (size_t i = 4; i < paths.size(); ++i) {
        Mapping cube(paths[i]);
        require(cube.view().size() == c.volume(),"wrong CT length for "+paths[i]);
        stream.write(cube.view().data(),std::streamsize(c.volume()));
        windows.push_back({{"name",Path(paths[i]).filename().string()},{"sha256",digest(cube.view())}});
    }
    stream.close();
    std::unique_ptr<Mapping> ref;
    for (auto mode : {"bf16","weights","both"}) {
        auto output = dir.path/mode;
        auto log = run({paths[0],c.device,c.model,paths[2],std::to_string(c.side),mode},input,output,env);
        std::cerr << log;
        if (c.model == "winding") check_surface(log,scale);
        auto maps = std::make_unique<Mapping>(output);
        require(maps->maps().size()%n == 0 && maps->maps().size()/n == windows.size(),"wrong map size");
        for (size_t j = 0; j < windows.size(); ++j) {
            auto values = maps->maps().subspan(j*n,n);
            for (float x : values) if (!std::isfinite(x)) throw std::invalid_argument("nonfinite maps");
            if (ref) windows[j][mode] = metrics(c,ref->maps().subspan(j*n,n),values);
            if (!c.worker.empty()) windows[j]["ridge_counts"][mode] = ridge_counts(c,values);
        }
        if (!ref) ref = std::move(maps);
    }
    return report;
}

Json network_settings() {
    Json env = Json::object();
    for (auto p = environ; *p; ++p) {
        std::string entry(*p);
        if (entry.starts_with("SPREZZATURA_NN_")) env[entry.substr(0,entry.find('='))] = entry.substr(entry.find('=')+1);
    }
    return env;
}
Json bf16(const Names& args) {
    std::map<std::string,std::string> options{{"device","cpu"},{"surface-input","scaled"},{"border","8"},
                                              {"rounds","2"},{"warmup","1"},{"worker",""}};
    Names cubes;
    Json env = network_settings(), overrides = Json::object();
    for (size_t i = 0; i < args.size(); ++i) {
        if (!args[i].starts_with("--")) { cubes.push_back(args[i]); continue; }
        const auto key = args[i].substr(2);
        require(++i < args.size(),"missing value for "+key);
        const auto& value = args[i];
        if (key == "candidate-setting") {
            const auto eq = value.find('=');
            auto name = value.substr(0,eq);
            require(name.starts_with("SPREZZATURA_NN_") && name.size() > 15 && eq != std::string::npos &&
                    name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789") == name.npos,
                    "invalid candidate setting");
            require(name != surface,"set the same surface input for both builds with --surface-input");
            overrides[name] = value.substr(eq+1);
        } else {
            require(options.contains(key) || key == "model" || key == "baseline" || key == "candidate" ||
                    key == "side" || key == "checkpoint" || key == "output","unknown option "+key);
            options[key] = value;
        }
    }
    for (auto key : {"model","baseline","candidate","checkpoint","side","output"})
        require(options.contains(key),"missing --"s+key);
    Cube c{options["model"],integer(options.at("side")),integer(options.at("border")),options["worker"],options["device"]};
    const int rounds = integer(options.at("rounds")), warmup = integer(options.at("warmup"));
    require(!cubes.empty() && rounds > 0 && warmup > 0,"positive rounds and warmup and at least one cube required");
    const auto elements = c.elements();
    const auto count = warmup+cubes.size();
    require(count <= SIZE_MAX/elements/sizeof(float),"maps too large");
    require(c.side >= 32 && c.side%(c.model == "qual" ? 64 : 16) == 0,"invalid side");
    const Path output(options["output"]), parent = std::filesystem::absolute(output).parent_path();
    require(!std::filesystem::exists(output),"choose a new output file");
    const auto& scale = options["surface-input"];
    require(scale == "scaled" || scale == "raw","invalid surface input");
    if (c.model == "qual") {
        require(scale == "scaled","raw surface input requires Winding");
        require(c.border >= 8 && c.border%2 == 0,"Qual needs even border >= 8");
        if (c.worker.empty()) c.worker = Path(options["candidate"]).parent_path()/"sprezzatura-nn";
    } else env[surface] = scale;
    struct utsname system{};
    require(uname(&system) == 0,"cannot identify platform");
    Json report{{"model",c.model},{"side",c.side},{"border",c.border},{"device",c.device},
                {"platform",std::string(system.sysname)+"-"+system.release+"-"+system.machine},
                {"checkpoint_sha256",digest(Mapping(options["checkpoint"]).view())},
                {"worker_sha256",c.worker.empty() ? Json(nullptr) : Json(digest(Mapping(c.worker).view()))},
                {"passed",true}};
    if (c.model == "winding") report["surface_input"] = scale;
    Names arms{"baseline","candidate"};
    for (auto& name : arms) {
        if (name == "candidate") env.update(overrides);
        require(env.value("SPREZZATURA_NN_PROFILE",""s) != "1","disable instrumentation to measure forward times");
        report[name] = {{"binary_sha256",digest(Mapping(options[name]).view())},{"settings",env}};
    }
    std::filesystem::create_directories(parent);
    Temp dir(parent);
    const auto input = dir.path/"input";
    std::ofstream stream(input,std::ios::binary);
    stream.exceptions(std::ios::badbit|std::ios::failbit);
    for (size_t i = 0; i < cubes.size(); ++i) {
        const auto cube = Mapping(cubes[i]);
        require(cube.view().size() == c.volume(),"wrong CT length for "+cubes[i]);
        report["cubes_sha256"].push_back(digest(cube.view()));
        for (int j = i ? 0 : warmup; j >= 0; --j) stream.write(cube.view().data(),std::streamsize(c.volume()));
    }
    stream.close();
    auto verify_inputs = [&] {
        require(report.at("checkpoint_sha256") == digest(Mapping(options.at("checkpoint")).view()),
                "checkpoint changed during BF16 comparison");
        for (const auto& arm : arms)
            require(report.at(arm).at("binary_sha256") == digest(Mapping(options.at(arm)).view()),
                    arm+" binary changed during BF16 comparison");
        if (!c.worker.empty()) require(report.at("worker_sha256") == digest(Mapping(c.worker).view()),
                                       "worker changed during BF16 comparison");
    };
    verify_inputs();
    for (int round = 0; round < rounds; ++round) {
        Json row{{"order",arms}};
        for (auto& name : arms) {
            row[name] = forward(c,options[name],options["checkpoint"],
                                report.at(name).at("settings"),input,dir.path/name,warmup,count);
            verify_inputs();
        }
        Mapping a(dir.path/"baseline"), b(dir.path/"candidate");
        for (size_t i = 0; i < count; ++i) {
            auto item = compare(c,a.maps().subspan(i*elements,elements),b.maps().subspan(i*elements,elements),
                                i < size_t(warmup));
            if (item.at("passed") == false) report["passed"] = false;
            row["windows"].push_back(std::move(item));
        }
        report["rounds"].push_back(std::move(row));
        std::reverse(arms.begin(),arms.end());
    }
    for (auto& name : arms) {
        std::vector<double> times;
        std::set<std::string> hashes;
        for (const auto& row : report.at("rounds")) {
            for (double t : row.at(name).at("forward_ms")) times.push_back(t);
            hashes.insert(row.at(name).at("maps_sha256").get<std::string>());
        }
        if (hashes.size() != 1) report["passed"] = false;
        report[name].update({{"samples",times.size()},{"median_ms",quantile(times,.5)},
                             {"p95_ms",quantile(times,.95)},{"repeatable",hashes.size() == 1}});
    }
    const double speedup = report.at("baseline").at("median_ms").get<double>() /
                           report.at("candidate").at("median_ms").get<double>();
    require(positive(speedup),"invalid speedup");
    report["speedup"] = speedup;
    const auto staged = dir.path/"report.json";
    std::ofstream dst(staged);
    dst.exceptions(std::ios::badbit|std::ios::failbit);
    dst << report.dump(2) << '\n';
    dst.close();
    verify_inputs();
    std::filesystem::create_hard_link(staged,output);
    return report;
}
} // namespace quant
