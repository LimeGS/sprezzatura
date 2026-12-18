#pragma once
#include "study.hpp"
#include <charconv>
#include <fstream>
#include <set>

namespace quant {
namespace fs = std::filesystem;
using namespace std::string_literals;
using Shape = std::array<size_t,3>;
using Fetch = std::function<std::string(const std::string&)>;
struct Args {
    Names positional, limits;
    std::map<std::string,std::string> values;

    Args(const Names& args,const std::set<std::string>& options,const std::set<std::string>& flags = {}) {
        for (size_t i = 0; i < args.size(); ++i) {
            if (!args[i].starts_with("--")) { positional.push_back(args[i]); continue; }
            const auto eq = args[i].find('=');
            const auto key = args[i].substr(2,eq-2);
            if (flags.contains(key)) {
                require(eq == std::string::npos,"unexpected value for --"+key);
                values[key] = "true";
                continue;
            }
            require(options.contains(key),"unknown option --"+key);
            require(eq != std::string::npos || (i+1 < args.size() && !args[i+1].starts_with("--")),
                    "missing argument for --"+key);
            const auto value = eq == std::string::npos ? args[++i] : args[i].substr(eq+1);
            if (key == "limit") limits.push_back(value);
            else values[key] = value;
        }
    }
    bool has(const std::string& key) const { return values.contains(key); }
    const std::string& at(const std::string& key) const {
        require(has(key),"missing --"+key);
        return values.at(key);
    }
    std::string get(const std::string& key,std::string fallback = {}) const {
        return has(key) ? at(key) : fallback;
    }
    template<typename T> T number(const std::string& key,T fallback) const {
        if (!has(key)) return fallback;
        const auto& text = at(key);
        T value{};
        const auto end = text.data()+text.size();
        const auto r = std::from_chars(text.data(),end,value);
        require(r.ec == std::errc{} && r.ptr == end && std::isfinite(value),"invalid --"+key);
        return value;
    }
};
inline std::string hash_file(const Path& path) { return digest(Mapping(path).view()); }
// A private mapping can still reflect later writes to the underlying CT file.
inline std::string read_cube(const Path& path,size_t bytes) {
    require(fs::is_regular_file(path),"invalid CT file "+path.string());
    std::ifstream input(path,std::ios::binary);
    std::string data(bytes,0);
    require(input.read(data.data(),std::streamsize(bytes)) && input.peek() == EOF && !input.bad(),
            "wrong CT length for "+path.string());
    return data;
}
inline Json read(const Path& path) { return Json::parse(Mapping(path).view()); }
inline std::string fingerprint(const Json& value) { return digest(value.dump()); }
inline void fresh(const Path& path) {
    require(fs::create_directories(path),"choose a fresh directory: "+path.string());
}
inline void write_bytes(const Path& path,std::string_view data,bool replace = false) {
    Temp tmp(path.parent_path());
    const auto file = tmp.path/"pending";
    std::ofstream stream(file,std::ios::binary);
    stream.exceptions(std::ios::badbit|std::ios::failbit);
    stream.write(data.data(),std::streamsize(data.size()));
    stream.close();
    if (replace) fs::rename(file,path);
    else fs::create_hard_link(file,path);
}
inline void save(const Path& path,const Json& doc,bool replace = false) {
    write_bytes(path,doc.dump()+"\n",replace);
}
inline size_t natural(const Json& value) {
    require(value.is_number_integer() && value >= 0,"expected nonnegative integer");
    return value.get<size_t>();
}
inline Shape shape3(const Json& value) {
    require(value.is_array() && value.size() == 3,"expected three coordinates");
    return {natural(value.at(0)),natural(value.at(1)),natural(value.at(2))};
}
Json cohort(int side,bool pilot);
Json manifest(const Path& path);
Path build_cohort(const Path&,int side,Json rows,int jobs,const Fetch&);
void dataset(const Names&);
inline constexpr auto scale_key = "SPREZZATURA_NN_SURFACE_INPUT";
inline constexpr auto checkpoint_key = "SPREZZATURA_NN_CHECKPOINT_SHA256";
inline constexpr auto profile_key = "SPREZZATURA_NN_PRECISION_PROFILE";
inline std::string schema_for(const std::string& scale) {
    require(scale == "scaled" || scale == "raw","invalid surface input");
    return scale == "scaled" ? "sprezzatura-precision-v1" : "sprezzatura-precision-v2";
}
inline std::string tail(const Path& path,size_t length = 500) {
    Mapping data(path);
    return std::string(data.view().substr(data.view().size() > length ? data.view().size()-length : 0));
}
using Files = std::map<std::string,Path>;
inline Json hashes(const Files& files) {
    auto result = Json::object();
    for (const auto& [key,path] : files) result[key] = hash_file(path);
    return result;
}
int process(const Names&,const Path& input,const Path& output,const Path& log,const Json& env,
            const Path& cwd = {},bool clean = true);
void check_surface(const std::string&,const std::string&);
Json replay(const Names&,const Path& executable);
Json score_maps(const Path& binary,const Json& plan,std::string_view ct,Maps reference,Maps candidate,const Path& output);
struct Tile {
    std::vector<float> probability,phase,normal,feather;
    std::vector<double> gradient;
};
Tile tile(Maps,size_t side,double pitch,int power);
void stage_tile(const Path&,Json recipe,const Tile&,int sign);
void save_ct(const Path&,std::string_view,size_t side);
Json reconstruct(const Path& binary,const Path& root);
Json network_settings();
Json spacing(Maps,Maps,size_t side,double pitch);
void surface_study(const Names&,const Path&);
void pipeline(const Names&,const Path&);
} // namespace quant
