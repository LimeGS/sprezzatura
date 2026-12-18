#include "quality.hpp"
#include "wf/arrays.hpp"

#include <bit>
#include <charconv>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <sqlite3.h>

namespace fq {
std::optional<std::vector<std::string>> npz_text(const Path&, const std::string&, size_t);
namespace {
using wf::flow::read_json;
std::string text(const Json& value) { return value.is_string() ? value.str() : value.dump(); }
Vec point(const Json& xyz) {
    auto& a = xyz.array();
    require(a.size() == 3, "expected XYZ coordinates");
    return {a[0].number(),a[1].number(),a[2].number()};
}
std::string tag(const Json& doc, const char* key) {
    if (doc.has("hv_classification")) {
        const auto& hv = doc.at("hv_classification");
        if (hv.is_object() && hv.has(key) && hv.at(key).is_string() && !hv.at(key).str().empty())
            return hv.at(key).str();
    }
    return "unknown";
}

Curves eval_directory(const Path& path) {
    std::set<Path> files;
    for (auto& item : std::filesystem::directory_iterator(path))
        if (item.path().extension() == ".json") files.insert(item.path());
    Curves out;
    for (auto& f : files) {
        auto doc = read_json(f);
        std::map<double,size_t> counts;
        if (doc.has("control_points") && !doc.at("control_points").is_null()) {
            for (auto& cp : doc.at("control_points").array()) {
                if (!cp.has("segment_to_next")) continue;
                auto& seg = cp.at("segment_to_next");
                if (!seg.is_object() || !seg.has("trace_to_base_scale")) continue;
                auto& value = seg.at("trace_to_base_scale");
                if (!value.is_null() && value.number()) ++counts[value.number()];
            }
        }
        std::pair<size_t,double> mode{0,1};
        for (auto [scale,count] : counts) mode = std::max(mode,std::pair{count,scale});
        auto& samples = doc.at("line_points").array();
        if (samples.size() < 20) continue;
        Curve curve{f.stem(),{},tag(doc,"automatic_tag")};
        for (auto& sample : samples) {
            auto p = point(sample);
            for (double& v : p) v = (v + (mode.second-1)/2 - 1.5)/4;
            curve.xyz.push_back(p);
        }
        out.push_back(std::move(curve));
    }
    return out;
}

Curves trees(const Json& doc) {
    Curves out;
    for (auto& tree : doc.at("trees").array()) {
        auto id = text(tree.at("attributes").at("id"));
        Points nodes;
        std::map<std::string,size_t> ids;
        for (auto& node : tree.at("nodes").array()) {
            require(ids.emplace(node.at("id").dump(),nodes.size()).second, "duplicate tree node");
            nodes.push_back(point(node.at("xyz")));
        }
        std::vector<std::vector<size_t>> adj(nodes.size());
        for (auto& edge : tree.at("edges").array()) {
            auto a = ids.at(edge.at("source").dump()), b = ids.at(edge.at("target").dump());
            adj[a].push_back(b);
            adj[b].push_back(a);
        }
        std::vector<size_t> ends;
        for (size_t k = 0; k < nodes.size(); ++k) if (adj[k].size() != 2) ends.push_back(k);
        if (ends.empty() && !nodes.empty()) ends.push_back(0);
        size_t n = 0;
        std::set<std::pair<size_t,size_t>> seen;
        for (size_t start : ends) for (size_t next : adj[start]) {
            if (seen.contains(std::minmax(start,next))) continue;
            Curve c{id+"/"+std::to_string(n++),{nodes[start]},"unknown",id};
            size_t prev = start;
            while (seen.insert(std::minmax(prev,next)).second) {
                c.xyz.push_back(nodes[next]);
                auto& links = adj[next];
                if (links.size() != 2 || next == start) break;
                size_t step = links[0] == prev ? links[1] : links[0];
                prev = next;
                next = step;
            }
            out.push_back(std::move(c));
        }
    }
    return out;
}

Curves json_curves(const Path& path) {
    auto doc = read_json(path);
    if (doc.is_object() && doc.has("trees")) return trees(doc);
    Curves out;
    for (auto& item : (doc.is_object() ? doc.at("curves") : doc).array()) {
        auto& points = item.at("points_xyz").array();
        if (points.size() < 2) continue;
        Curve c{text(item.at("id")),{},item.has("family") ? text(item.at("family")) : "unknown"};
        for (auto& p : points) c.xyz.push_back(point(p));
        out.push_back(std::move(c));
    }
    return out;
}

Curves binary(const Path& path) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream file(path,std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    char magic[8];
    file.read(magic,8);
    require(std::string_view(magic,8) == "SPZFIBR1","invalid SPZFIBR1 header");
    auto left = std::filesystem::file_size(path)-8;
    Curves out;
    while (left) {
        require(left >= 5,"truncated fibre header");
        int family = file.get();
        uint32_t n;
        file.read(reinterpret_cast<char*>(&n),4);
        left -= 5;
        require(family == 0 || family == 1,"invalid SPZFIBR1 family");
        require(n >= 2,"SPZFIBR1 curve requires at least two points");
        require(n <= left/12,"truncated SPZFIBR1 points");
        Curve c{std::to_string(out.size()),{},family ? "H" : "V"};
        for (size_t i = 0; i < n; ++i) {
            float p[3];
            file.read(reinterpret_cast<char*>(p),12);
            c.xyz.push_back({p[0],p[1],p[2]});
        }
        out.push_back(std::move(c));
        left -= 12ULL*n;
    }
    return out;
}

Curves afv(const Path& path) {
    sqlite3* raw = nullptr;
    auto uri = std::string("file:");
    for (char c : std::filesystem::absolute(path).string()) {
        if (c == '%') uri += "%25";
        else if (c == '?') uri += "%3f";
        else if (c == '#') uri += "%23";
        else uri += c;
    }
    uri += "?mode=ro&immutable=1";
    int status = sqlite3_open_v2(uri.c_str(),&raw,SQLITE_OPEN_URI|SQLITE_OPEN_READONLY,nullptr);
    std::unique_ptr<sqlite3,decltype(&sqlite3_close)> db(raw,sqlite3_close);
    require(status == SQLITE_OK,"cannot open AFV");
    auto query = [&](const char* sql) {
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(raw,sql,-1,&stmt,nullptr) != SQLITE_OK)
            throw std::runtime_error(sqlite3_errmsg(raw));
        return std::unique_ptr<sqlite3_stmt,decltype(&sqlite3_finalize)>(stmt,sqlite3_finalize);
    };
    auto next = [&](const auto& stmt) {
        int rc = sqlite3_step(stmt.get());
        if (rc != SQLITE_ROW && rc != SQLITE_DONE) throw std::runtime_error(sqlite3_errmsg(raw));
        return rc == SQLITE_ROW;
    };
    auto cols = query("SELECT name FROM pragma_table_info('fibers') WHERE name='family'");
    auto rows = query(next(cols) ? "SELECT id,family,annotation FROM fibers ORDER BY id"
                                 : "SELECT id,'unknown',annotation FROM fibers ORDER BY id");
    auto blocks = query("SELECT points FROM blocks WHERE fiber_id=? ORDER BY first_segment");
    auto column = [&](int i) {
        const auto* ptr = sqlite3_column_text(rows.get(),i);
        return ptr ? std::string(reinterpret_cast<const char*>(ptr)) : std::string{};
    };
    Curves out;
    while (next(rows)) {
        Curve c{column(0),{},column(1)};
        require(sqlite3_reset(blocks.get()) == SQLITE_OK &&
                sqlite3_bind_value(blocks.get(),1,sqlite3_column_value(rows.get(),0)) == SQLITE_OK,
                "cannot bind AFV fibre");
        bool first = true;
        while (next(blocks)) {
            const auto* data = static_cast<const unsigned char*>(sqlite3_column_blob(blocks.get(),0));
            const int bytes = sqlite3_column_bytes(blocks.get(),0);
            require(data && bytes%24 == 0,"invalid AFV block");
            for (int pos = first ? 0 : 24; pos < bytes; pos += 24) {
                Vec p;
                std::memcpy(p.data(),data+pos,24);
                c.xyz.push_back(p);
            }
            first = false;
        }
        if (first) continue;
        if (c.family.empty()) c.family = "unknown";
        if (c.family == "unknown" && !column(2).empty()) {
            auto family = tag(wf::flow::parse_json(column(2)),"manual_tag");
            if (family == "H" || family == "V") c.family = family;
        }
        out.push_back(std::move(c));
    }
    return out;
}

// NumPy stringifies scalars in their stored precision. JSON number formatting
// would drop ".0" and use exponential notation for some integer identifiers.
std::string scalar_text(double v, const std::string& dtype) {
    require(std::isfinite(v),"non-finite NPZ metadata");
    if (dtype[1] == 'b') return v ? "True" : "False";
    char buf[64];
    auto end = buf+sizeof buf;
    if (dtype[1] != 'f') return {buf,std::to_chars(buf,end,v,std::chars_format::fixed,0).ptr};
    const double mag = std::abs(v);
    const bool exponent = mag >= 1e16 || (mag > 0 && mag < 1e-4);
    const auto format = exponent ? std::chars_format::scientific : std::chars_format::general;
    auto result = dtype[2] == '8' ? std::to_chars(buf,end,v,format)
                                  : std::to_chars(buf,end,static_cast<float>(v),format);
    if (dtype[2] == '2' && mag) {
        // C++20 has no binary16 to_chars. Select the shortest decimal that
        // rounds back to the same half, including the subnormal range.
        auto half = [](double x) {
            const double step = std::ldexp(1.0,std::max(-14,std::ilogb(std::abs(x)))-10);
            return std::nearbyint(x/step)*step;
        };
        for (int digits = 1; digits <= 5; ++digits) {
            result = std::to_chars(buf,end,v,format,digits-int(exponent));
            double candidate = 0;
            std::from_chars(buf,result.ptr,candidate);
            if (half(candidate) == v) break;
            // At a power of two the interval above the value is wider.
            if (std::abs(candidate) < mag) {
                candidate += std::copysign(std::pow(10.,std::floor(std::log10(mag))+1-digits),v);
                if (half(candidate) == v) {
                    result = std::to_chars(buf,end,candidate,format,digits-int(exponent));
                    break;
                }
            }
        }
    }
    std::string value(buf,result.ptr);
    if (exponent) return value;
    // General format can use an exponent before NumPy's 1e16 threshold.
    if (auto e = value.find('e'); e != std::string::npos) {
        const size_t decimal = std::stoi(value.substr(e+1))+1+(v < 0);
        value.resize(e);
        std::erase(value,'.');
        if (value.size() > decimal) value.insert(decimal,1,'.');
        else value.resize(decimal,'0');
    }
    if (value.find('.') == std::string::npos) value += ".0";
    return value;
}

Curves npz(const Path& path) {
    auto points = wf::flow::load_npz(path,"points_xyz");
    auto offsets = wf::flow::load_npz(path,"offsets");
    require(points.shape.size() == 2 && points.shape[1] == 3 && offsets.shape.size() == 1 &&
            !offsets.data.empty() && offsets.data.front() == 0 && offsets.data.back() == points.shape[0],
            "expected M x 3 points_xyz and K+1 offsets");
    const size_t count = offsets.data.size()-1;
    auto keys = wf::flow::npz_keys(path);
    auto metadata = [&](const std::string& key) {
        std::vector<std::string> values;
        if (std::find(keys.begin(),keys.end(),key) == keys.end()) return values;
        if (auto strings = npz_text(path,key,count)) return std::move(*strings);
        auto data = wf::flow::load_npz(path,key);
        require(data.shape == std::vector<size_t>{count},"invalid NPZ "+key);
        for (double v : data.data) values.push_back(scalar_text(v,data.dtype));
        return values;
    };
    auto ids = metadata("chain_ids"), families = metadata("family");
    Curves out;
    size_t a = 0;
    for (size_t i = 0; i < count; ++i) {
        double end = offsets.data[i+1];
        require(end >= a && end <= points.shape[0] && end == std::floor(end),"invalid NPZ offsets");
        const auto b = static_cast<size_t>(end);
        if (b-a >= 2) {
            Curve c{ids.empty() ? std::to_string(i) : ids[i],{},families.empty() ? "unknown" : families[i]};
            for (size_t j = a; j < b; ++j) {
                const auto* p = points.data.data()+3*j;
                c.xyz.push_back({p[0],p[1],p[2]});
            }
            out.push_back(std::move(c));
        }
        a = b;
    }
    return out;
}
} // namespace

Curves load_any(const Path& path, Frame frame) {
    Curves out;
    if (std::filesystem::is_directory(path)) out = eval_directory(path);
    else if (path.extension() == ".bin") out = binary(path);
    else if (path.extension() == ".afv") out = afv(path);
    else if (path.extension() == ".npz") out = npz(path);
    else out = json_curves(path);
    for (auto& c : out) for (auto& p : c.xyz) {
        p = frame(p);
        for (double v : p) require(std::isfinite(v),"non-finite coordinate");
    }
    return out;
}

Label field_label(const Path& path, double sheet_step, Frame frame) {
    auto reader = std::make_shared<wf::flow::ArrayReader>(path);
    require(reader->shape().size() == 3 && sheet_step > 0,"expected ZYX field and positive sheet step");
    return [reader,frame,sheet_step](const Points& xyz) {
        const auto& shape = reader->shape();
        wf::flow::Shape lo{shape[0],shape[1],shape[2]}, hi{};
        Points positions;
        for (Vec point : xyz) {
            auto p = frame(point);
            for (size_t d = 0; d < 3; ++d) {
                const auto v = p[2-d];
                require(std::isfinite(v),"invalid field coordinate");
                lo[d] = std::min(lo[d],size_t(std::clamp(std::floor(v)-1,0.,double(shape[d]))));
                hi[d] = std::max(hi[d],size_t(std::clamp(std::ceil(v)+2,0.,double(shape[d]))));
            }
            positions.push_back(p);
        }
        Values out(xyz.size(),NAN);
        for (size_t d = 0; d < 3; ++d) if (hi[d] <= lo[d]) return out;
        auto block = reader->crop(lo,hi);
        for (size_t i = 0; i < positions.size(); ++i) {
            wf::flow::Shape base{};
            Vec f{};
            bool inside = true;
            for (size_t d = 0; d < 3; ++d) {
                const double x = positions[i][2-d]-lo[d];
                if (x < 0 || x > block.shape[d]-1) { inside = false; break; }
                base[d] = size_t(x);
                f[d] = x-base[d];
            }
            if (!inside) continue;
            double value = 0;
            for (int k = 0; k < 8; ++k) {
                size_t index = 0;
                double weight = 1;
                for (size_t d = 0; d < 3; ++d) {
                    const size_t up = (k >> (2-d)) & 1;
                    index = index*block.shape[d] + std::min(base[d]+up,block.shape[d]-1);
                    weight *= up ? f[d] : 1-f[d];
                }
                value += weight*block.data[index];
            }
            out[i] = value/sheet_step;
        }
        return out;
    };
}
} // namespace fq
