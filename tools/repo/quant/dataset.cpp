#include "drivers.hpp"
#include <blosc.h>
#include <curl/curl.h>
#include <future>
#include <iostream>
#include <thread>

namespace quant {
namespace {
constexpr auto source = "https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/"
                        "volumes_zarr_standardized/54keV_7.91um_Scroll1A.zarr/0/";
constexpr auto volume = "PHercParis4-Scroll1A-7.91um";
constexpr auto schema = "sprezzatura-ct-v1";
const std::set<std::string> splits{"calibration","search","validation"};

// Match str.strip() on UTF-8 manifest fields without changing their contents.
bool nonblank(std::string_view text) {
    constexpr std::string_view spaces[]{"\u0085","\u00a0","\u1680","\u2000","\u2001","\u2002","\u2003",
        "\u2004","\u2005","\u2006","\u2007","\u2008","\u2009","\u200a","\u2028","\u2029","\u202f","\u205f","\u3000"};
    while (!text.empty()) {
        const auto i = text.find_first_not_of(" \t\n\r\f\v\x1c\x1d\x1e\x1f");
        if (i == text.npos) return false;
        text.remove_prefix(i);
        auto it = std::find_if(std::begin(spaces),std::end(spaces),[&](auto s){return text.starts_with(s);});
        if (it == std::end(spaces)) return true;
        text.remove_prefix(it->size());
    }
    return false;
}

void check_geometry(size_t side,const Json& rows) {
    require(side >= 32 && side <= 512 && side%16 == 0,"expected a multiple of 16 from 32 to 512");
    require(rows.is_array() && !rows.empty(),"empty or invalid dataset");
    std::set<std::string> present;
    std::map<std::string,std::vector<Shape>> seen;
    for (const auto& row : rows) {
        auto split = row.at("split").get<std::string>();
        require(splits.contains(split),"invalid split");
        present.insert(split);
        for (auto field : {"source","volume","label"}) {
            if (field == "label"s && !row.contains(field)) continue;
            require(nonblank(row.at(field).get_ref<const std::string&>()),"invalid "s+field);
        }
        auto origin = shape3(row.at("origin_zyx"));
        auto& previous = seen[row.at("volume")];
        for (const auto& point : previous) {
            bool overlap = true;
            for (int i = 0; i < 3; ++i)
                overlap &= std::max(origin[i],point[i])-std::min(origin[i],point[i]) < side;
            require(!overlap,"overlap between dataset windows");
        }
        previous.push_back(origin);
    }
    require(present == splits,"all three splits must be represented");
}

size_t append(char* ptr,size_t size,size_t n,void* data) {
    auto& result = *static_cast<std::string*>(data);
    if (size != 1 || n > (3u << 20)-result.size()) return 0;
    try { result.append(ptr,n); } catch (...) { return 0; }
    return n;
}
std::string fetch(const std::string& key) {
    std::unique_ptr<CURL,decltype(&curl_easy_cleanup)> handle(curl_easy_init(),curl_easy_cleanup);
    require(bool(handle),"cannot initialize HTTPS");
    auto* h = handle.get();
    std::string data;
    const auto url = source+key;
    require(!curl_easy_setopt(h,CURLOPT_URL,url.c_str()) &&
            !curl_easy_setopt(h,CURLOPT_FAILONERROR,1L) &&
            !curl_easy_setopt(h,CURLOPT_TIMEOUT,40L) &&
            !curl_easy_setopt(h,CURLOPT_NOSIGNAL,1L) &&
            !curl_easy_setopt(h,CURLOPT_FOLLOWLOCATION,1L) &&
            !curl_easy_setopt(h,CURLOPT_REDIR_PROTOCOLS_STR,"https") &&
            !curl_easy_setopt(h,CURLOPT_WRITEFUNCTION,append) &&
            !curl_easy_setopt(h,CURLOPT_WRITEDATA,&data),"cannot configure HTTPS");
    for (int attempt = 0;; ++attempt) {
        data.clear();
        auto rc = curl_easy_perform(h);
        if (rc == CURLE_OK) return data;
        if (attempt == 3) throw std::runtime_error("fetch "+key+": "+curl_easy_strerror(rc));
        std::this_thread::sleep_for(std::chrono::seconds(1 << attempt));
    }
}
std::string cube(Shape origin,size_t side,const Fetch& get) {
    constexpr size_t width = 128, bytes = width*width*width;
    std::string result(side*side*side,0), chunk(bytes,0);
    Shape end;
    for (int i = 0; i < 3; ++i) end[i] = origin[i]+side;
    for (auto z = origin[0]/width; z <= (end[0]-1)/width; ++z)
        for (auto y = origin[1]/width; y <= (end[1]-1)/width; ++y)
            for (auto x = origin[2]/width; x <= (end[2]-1)/width; ++x) {
                auto raw = get(std::to_string(z)+"/"+std::to_string(y)+"/"+std::to_string(x));
                size_t length = 0;
                require(raw.size() >= 16 && blosc_cbuffer_validate(raw.data(),raw.size(),&length) == 0 &&
                        length == bytes && blosc_decompress_ctx(raw.data(),chunk.data(),bytes,1) == int(bytes),
                        "invalid Blosc chunk");
                Shape start{z*width,y*width,x*width}, lo,hi;
                for (int i = 0; i < 3; ++i) {
                    lo[i] = std::max(origin[i],start[i]);
                    hi[i] = start[i]+std::min(width,end[i]-start[i]);
                }
                for (size_t k = lo[0]; k < hi[0]; ++k) for (size_t j = lo[1]; j < hi[1]; ++j) {
                    size_t src = ((k-start[0])*width+j-start[1])*width+lo[2]-start[2];
                    size_t dst = ((k-origin[0])*side+j-origin[1])*side+lo[2]-origin[2];
                    std::copy_n(chunk.data()+src,hi[2]-lo[2],result.data()+dst);
                }
            }
    return result;
}
} // namespace

Json cohort(int side,bool pilot) {
    Json rows = Json::array();
    const int offset = (side <= 128 ? 64 : 128)-side/2;
    auto add = [&](int z,int y,int x,const std::string& split) {
        rows.push_back({{"source",source},{"volume",volume},{"split",split},
                        {"origin_zyx",{128*z+offset,128*y+offset,128*x+offset}}});
    };
    if (pilot) {
        add(58,30,40,"calibration");
        add(44,25,26,"search");
        add(72,35,35,"validation");
    } else for (int z : {34,48,62,76}) for (int y = 23; y < 39; y += 2) for (int x = 23; x < 39; x += 2)
        add(z,y,x,z <= 48 ? "calibration" : z == 62 ? "search" : "validation");
    check_geometry(side,rows);
    return rows;
}
Json manifest(const Path& path) {
    const auto file = fs::canonical(path);
    auto doc = read(file);
    require(doc.at("schema") == schema,"unexpected CT manifest schema");
    const auto side = natural(doc.at("side"));
    auto& rows = doc.at("windows");
    check_geometry(side,rows);
    std::set<std::string> hashes;
    for (auto& row : rows) {
        const auto raw = fs::canonical(file.parent_path()/row.at("path").get<std::string>());
        require(fs::is_regular_file(raw) && fs::file_size(raw) == side*side*side,"unexpected CT size");
        const auto hash = hash_file(raw);
        require(row.at("sha256") == hash && hashes.insert(hash).second,"bad or duplicate digest");
        row["path"] = raw.string();
    }
    return doc;
}
Path build_cohort(const Path& path,int side,Json rows,int jobs,const Fetch& get) {
    check_geometry(side,rows);
    require(jobs >= 1 && jobs <= 8,"jobs must be in [1,8]");
    const auto meta = Json::parse(get(".zarray"));
    require(meta.at("chunks") == Json::array({128,128,128}) && meta.at("dtype") == "|u1" &&
            meta.at("compressor").at("id") == "blosc" && meta.at("filters").empty() &&
            meta.at("order") == "C" && meta.at("dimension_separator") == "/","unsupported upstream array");
    auto shape = shape3(meta.at("shape"));
    for (const auto& row : rows) {
        require(row.at("source") == source && row.at("volume") == volume,"this builder only downloads Scroll1A");
        const auto origin = shape3(row.at("origin_zyx"));
        for (int k = 0; k < 3; ++k)
            require(origin[k] <= shape[k] && size_t(side) <= shape[k]-origin[k],"outside scan");
    }
    fresh(path);
    std::vector<std::future<void>> workers;
    for (int j = 0; j < jobs; ++j) workers.push_back(std::async(std::launch::async,[&,j] {
        for (size_t i = j; i < rows.size(); i += jobs) {
            auto& row = rows.at(i);
            auto bytes = cube(shape3(row.at("origin_zyx")),side,get);
            auto name = std::to_string(i);
            if (name.size() < 4) name.insert(0,4-name.size(),'0');
            name += ".raw";
            write_bytes(path/name,bytes);
            row["path"] = name;
            row["sha256"] = digest(bytes);
        }
    }));
    for (auto& worker : workers) worker.get();
    const auto pending = path/".pending.json", result = path/"manifest.json";
    save(pending,{{"schema",schema},{"side",side},{"windows",rows}});
    manifest(pending);
    fs::rename(pending,result);
    return result;
}
void dataset(const Names& args) {
    Args a(args,{"side","jobs","regions"},{"pilot","verify"});
    require(a.positional.size() == 1 && a.has("pilot")+a.has("verify")+a.has("regions") <= 1,
            "dataset PATH [--pilot|--verify|--regions FILE]");
    int side = a.number("side",128), jobs = a.number("jobs",4);
    require(std::set{32,64,96,128,192}.contains(side) && jobs >= 1 && jobs <= 8,"invalid side or jobs");
    if (a.has("verify")) {
        auto doc = manifest(a.positional.front());
        std::cout << "Verified " << doc.at("windows").size() << " cubes of side " << doc.at("side") << '\n';
        return;
    }
    auto rows = a.has("regions") ? read(a.at("regions")) : cohort(side,a.has("pilot"));
    require(curl_global_init(CURL_GLOBAL_DEFAULT) == CURLE_OK,"cannot initialize curl");
    auto result = build_cohort(a.positional.front(),side,std::move(rows),jobs,fetch);
    curl_global_cleanup();
    std::cout << result.string() << '\n';
}
} // namespace quant
