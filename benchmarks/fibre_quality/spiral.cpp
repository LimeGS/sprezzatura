// Adapted from jo-tud/spiralfiteval, tools/spiralfiteval/src/spiralfiteval/fit.py
// at 747e1a94ed3fe219f7015632aa3b2f645da31618. Copyright (c) 2026 jo-tud.
// MIT license: see LICENSE.spiralfiteval.
#include "quality.hpp"
#include "wf/arrays.hpp"

#include <charconv>
#include <cstring>
#include <memory>
#include <tiffio.h>

namespace fq {
namespace {
using Pixel = std::array<float,3>;
constexpr Pixel hole{NAN,NAN,NAN};
constexpr size_t max_pixels = 64u << 20;
Vec wide(Pixel p) { return {p[0],p[1],p[2]}; }
Pixel narrow(Vec p) { return {float(p[0]),float(p[1]),float(p[2])}; }
bool valid(Pixel p) { return std::isfinite(p[0]); }

struct Grid {
    size_t h, w;
    std::vector<Pixel> data;
    Grid(size_t rows, size_t cols) : h(rows), w(cols) {
        require(h >= 2 && w >= 2 && h <= max_pixels/w,"invalid or oversized spiral grid");
        data.resize(h*w);
    }
    Pixel& at(size_t r, size_t c) { return data[r*w+c]; }
    void mask(bool npz) {
        for (auto& p : data)
            if (!(p[2] > 0) || p[0] == -1 || (npz && p[1] == -1) ||
                !std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) p = hole;
    }
};

Grid npz_grid(const Path& file, const std::string& key) {
    auto a = wf::flow::load_npz(file,key);
    require(a.shape.size() == 3 && a.shape[0] == 3,"expected spiral grid (3,H,W): "+key);
    Grid g(a.shape[1],a.shape[2]);
    for (size_t d = 0; d < 3; ++d)
        for (size_t i = 0; i < g.data.size(); ++i) g.data[i][d] = float(a.data[d*g.data.size()+i]);
    g.mask(true);
    return g;
}

// These are VC3D coordinate planes, without the CT layers or receipt of a
// Sprezzatura render product. Preserve the stored sample order and units.
Grid tif_grid(const Path& dir) {
    bool reverse = false, bottom_first = false;
    if (std::filesystem::exists(dir/"meta.json")) {
        const auto meta = wf::flow::read_json(dir/"meta.json");
        require(meta.is_object(),"invalid spiral metadata");
        if (meta.has("grid_orientation") && !meta.at("grid_orientation").is_null()) {
            const auto& go = meta.at("grid_orientation");
            require(go.is_object(),"invalid grid_orientation");
            reverse = true;
            constexpr auto top = "z_direction_is_top_to_bottom";
            bottom_first = go.has(top) && go.at(top).is_bool() && !go.at(top).boolean();
        }
    }
    std::optional<Grid> grid;
    for (size_t axis = 0; axis < 3; ++axis) {
        auto path = dir/(std::string(1,"xyz"[axis])+".tif");
        std::unique_ptr<TIFF,decltype(&TIFFClose)> tif(TIFFOpen(path.c_str(),"r"),TIFFClose);
        require(bool(tif),"cannot open spiral plane: "+path.string());
        auto* t = tif.get();
        uint32_t w = 0, h = 0;
        uint16_t samples = 0, bits = 0, format = 0;
        TIFFGetField(t,TIFFTAG_IMAGEWIDTH,&w);
        TIFFGetField(t,TIFFTAG_IMAGELENGTH,&h);
        TIFFGetFieldDefaulted(t,TIFFTAG_SAMPLESPERPIXEL,&samples);
        TIFFGetFieldDefaulted(t,TIFFTAG_BITSPERSAMPLE,&bits);
        TIFFGetFieldDefaulted(t,TIFFTAG_SAMPLEFORMAT,&format);
        require(samples == 1 && TIFFLastDirectory(t) &&
                ((format == SAMPLEFORMAT_IEEEFP && (bits == 32 || bits == 64)) ||
                 ((format == SAMPLEFORMAT_INT || format == SAMPLEFORMAT_UINT) &&
                  (bits == 8 || bits == 16 || bits == 32))),"expected a scalar TIFF coordinate plane");
        if (!grid) grid.emplace(h,w);
        require(h == grid->h && w == grid->w,"spiral plane dimensions differ");
        const bool tiled = TIFFIsTiled(t);
        uint32_t tw = w, th = 1;
        if (tiled) {
            TIFFGetField(t,TIFFTAG_TILEWIDTH,&tw);
            TIFFGetField(t,TIFFTAG_TILELENGTH,&th);
        }
        require(tw && th && th <= max_pixels/tw,"invalid spiral tile size");
        std::vector<unsigned char> buffer(size_t(tw)*th*(bits/8));
        auto sample = [&](size_t i) {
            auto get = [&]<class T>(T v) {
                std::memcpy(&v,buffer.data()+i*sizeof(T),sizeof(T));
                return float(v);
            };
            if (format == SAMPLEFORMAT_IEEEFP) return bits == 32 ? get(float{}) : get(double{});
            const bool sign = format == SAMPLEFORMAT_INT;
            if (bits == 8) return sign ? get(int8_t{}) : get(uint8_t{});
            if (bits == 16) return sign ? get(int16_t{}) : get(uint16_t{});
            return sign ? get(int32_t{}) : get(uint32_t{});
        };
        require((tiled ? TIFFTileSize64(t) : TIFFScanlineSize64(t)) == buffer.size(),"invalid TIFF layout");
        for (uint32_t y = 0; y < h; y += th) for (uint32_t x = 0; x < w; x += tw) {
            require(tiled ? TIFFReadTile(t,buffer.data(),x,y,0,0) == tmsize_t(buffer.size())
                          : TIFFReadScanline(t,buffer.data(),y) == 1,"cannot decode spiral plane");
            for (size_t j = 0; j < std::min(th,h-y); ++j)
                for (size_t i = 0; i < std::min(tw,w-x); ++i)
                    grid->at(bottom_first ? h-1-y-j : y+j,reverse ? w-1-x-i : x+i)[axis] = sample(j*tw+i);
        }
    }
    grid->mask(false);
    return std::move(*grid);
}

using Grids = std::map<int,Grid>;
Grids read_grids(const Path& path) {
    const bool archive = path.extension() == ".npz";
    std::vector<std::string> names;
    if (archive) names = wf::flow::npz_keys(path);
    else {
        for (const auto& entry : std::filesystem::directory_iterator(path))
            if (entry.is_directory()) names.push_back(entry.path().filename().string());
        std::sort(names.begin(),names.end());
    }
    Grids grids;
    for (const auto& key : names) {
        if (key.size() < 2 || key.front() != 'w' || key.find_first_not_of("0123456789",1) != key.npos)
            continue; // The benchmark uses load_fit's unspliced default.
        int winding = 0;
        auto parsed = std::from_chars(key.data()+1,key.data()+key.size(),winding);
        require(parsed.ec == std::errc{},"spiral winding number out of range");
        require(!grids.contains(winding),"duplicate spiral winding "+std::to_string(winding));
        grids.emplace(winding,archive ? npz_grid(path,key) : tif_grid(path/key));
    }
    require(!grids.empty(),"no winding grids");
    return grids;
}

// Grid distances are computed before promotion to binary64 in the reference.
float distance(Pixel a, Pixel b) {
    const float x = a[0]-b[0], y = a[1]-b[1], z = a[2]-b[2];
    return std::sqrt(x*x+y*y+z*z);
}

bool reversed_columns(Grids& grids) {
    Values forward, reverse;
    for (auto it = grids.begin(); it != grids.end(); ++it) {
        auto next = std::next(it);
        if (next == grids.end() || next->first-1 != it->first) continue;
        Grid& a = it->second;
        Grid& b = next->second;
        const auto h = std::min(a.h,b.h), n = std::min<size_t>(50,h);
        for (size_t i = 0; i < n; ++i) {
            const size_t r = i+1 == n ? h-1 : size_t(i*(double(h-1)/(n-1)));
            if (valid(a.at(r,a.w-1)) && valid(b.at(r,0)))
                forward.push_back(distance(a.at(r,a.w-1),b.at(r,0)));
            if (valid(a.at(r,0)) && valid(b.at(r,b.w-1)))
                reverse.push_back(distance(a.at(r,0),b.at(r,b.w-1)));
        }
    }
    return !reverse.empty() && !(median(forward) <= median(reverse));
}

Grid refine(Grid& src, size_t factor) {
    require(factor <= (max_pixels-1)/std::max(src.h-1,src.w-1),"oversized spiral refinement");
    Grid dst((src.h-1)*factor+1,(src.w-1)*factor+1);
    for (size_t r = 0; r < dst.h; ++r) for (size_t c = 0; c < dst.w; ++c) {
        const size_t y = std::min(r/factor,src.h-2), x = std::min(c/factor,src.w-2);
        const double v = double(r)/factor-y, u = double(c)/factor-x;
        const Pixel a = src.at(y,x), b = src.at(y+1,x), d = src.at(y,x+1), e = src.at(y+1,x+1);
        // A hole invalidates the whole source quad, even at zero interpolation weight.
        dst.at(r,c) = valid(a) && valid(b) && valid(d) && valid(e)
            ? narrow(wide(a)*(1-v)*(1-u) + wide(b)*v*(1-u) + wide(d)*(1-v)*u + wide(e)*v*u)
            : hole;
    }
    return dst;
}

struct Vertex {
    Pixel xyz, normal;
    double time;
};

void add_grid(Grid& g, int winding, bool reverse, Values& steps, std::vector<Vertex>& vertices) {
    size_t factor = 1;
    const size_t columns = g.w;
    {
        Values lengths;
        for (size_t r = 0; r < g.h; ++r) for (size_t c = 1; c < g.w; ++c) {
            auto a = g.at(r,c-1), b = g.at(r,c);
            if (valid(a) && valid(b)) lengths.push_back(distance(a,b));
        }
        const float step = float(median(lengths));
        if (std::isfinite(step)) {
            require(step <= 5.*max_pixels,"oversized spiral step");
            if (step > 5) factor = size_t(std::ceil(double(step)/5));
            steps.push_back(double(step)/factor);
        }
    }
    if (factor > 1) g = refine(g,factor);
    for (size_t r = 0; r < g.h; ++r) for (size_t c = 0; c < g.w; ++c) {
        const Pixel p = g.at(r,c);
        if (!valid(p)) continue;
        auto tangent = [&](Pixel a, Pixel b) {
            if (!valid(a)) a = p;
            if (!valid(b)) b = p;
            return wide(b)-wide(a);
        };
        const Vec u = tangent(c ? g.at(r,c-1) : hole,c+1 < g.w ? g.at(r,c+1) : hole);
        const Vec v = tangent(r ? g.at(r-1,c) : hole,r+1 < g.h ? g.at(r+1,c) : hole);
        Vec n{u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]};
        const double length = norm(n);
        if (!(length > 0)) continue;
        for (auto& x : n) x /= length;
        double t = double(c)/(factor*columns);
        if (reverse) t = 1.-1./columns-t;
        vertices.push_back({p,narrow(n),winding+t});
    }
}

// Equal distances are common on a regular grid. Match cKDTree's strict
// heap comparisons (left child first) for both cells and neighbours.
template<class T> struct Heap {
    std::vector<T> data;
    void push(T item) {
        size_t i = data.size();
        data.push_back(item);
        while (i && item.priority < data[(i-1)/2].priority) {
            data[i] = data[(i-1)/2];
            i = (i-1)/2;
        }
        data[i] = item;
    }
    T pop() {
        const T first = data.front(), last = data.back();
        data.pop_back();
        if (data.empty()) return first;
        size_t i = 0;
        while (2*i+1 < data.size()) {
            size_t j = 2*i+1;
            if (j+1 < data.size() && data[j+1].priority < data[j].priority) ++j;
            if (!(data[j].priority < last.priority)) break;
            data[i] = data[j];
            i = j;
        }
        data[i] = last;
        return first;
    }
};

struct Fit {
    struct Node {
        size_t begin, end, right = 0;
        int axis = -1;
        double split = 0;
    };
    std::vector<Vertex> vertices;
    std::vector<Node> nodes;
    Vec lower{}, upper{};
    double step = 0;

    void build(size_t begin, size_t end) {
        const size_t id = nodes.size();
        nodes.push_back({begin,end});
        if (id && end-begin <= 16) return;
        Vec lo = wide(vertices[begin].xyz), hi = lo;
        for (size_t i = begin+1; i < end; ++i) for (size_t d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d],double(vertices[i].xyz[d]));
            hi[d] = std::max(hi[d],double(vertices[i].xyz[d]));
        }
        if (!id) { lower = lo; upper = hi; }
        auto extent = hi-lo;
        int axis = int(std::max_element(extent.begin(),extent.end())-extent.begin());
        if (end-begin <= 16 || !extent[axis]) return;
        auto first = vertices.begin()+begin, last = vertices.begin()+end, mid = first+(end-begin)/2;
        std::nth_element(first,mid,last,[axis](const Vertex& a,const Vertex& b) {
            return a.xyz[axis] < b.xyz[axis];
        });
        double split = mid->xyz[axis];
        auto left = [&](const Vertex& v) { return v.xyz[axis] < split; };
        auto cut = std::partition(first,mid,left);
        if (cut == first) {
            split = std::nextafter(lo[axis],INFINITY);
            cut = std::partition(first,last,left);
        }
        nodes[id].axis = axis;
        nodes[id].split = split;
        const size_t pivot = cut-vertices.begin();
        build(begin,pivot);
        nodes[id].right = nodes.size();
        build(pivot,end);
    }

    Projection project(Vec p) const {
        constexpr double tolerance = 10;
        constexpr size_t k = 16;
        const double radius = std::hypot(step,tolerance)+1e-6;
        double limit = radius*radius;
        struct Cell { double priority; size_t id; Vec side; };
        struct Hit { double priority; size_t id; };
        Heap<Cell> pending;
        Heap<Hit> nearest;
        nearest.data.reserve(k);
        Cell cell{};
        for (size_t d = 0; d < 3; ++d) {
            const double delta = p[d]-std::clamp(p[d],lower[d],upper[d]);
            cell.side[d] = delta*delta;
            cell.priority += cell.side[d];
        }
        while (cell.priority <= limit) {
            const Node& node = nodes[cell.id];
            if (node.axis >= 0) {
                const int axis = node.axis;
                const double delta = p[axis]-node.split;
                Cell far = cell;
                cell.id = delta < 0 ? cell.id+1 : node.right;
                far.id = delta < 0 ? node.right : far.id+1;
                far.priority += delta*delta-far.side[axis];
                far.side[axis] = delta*delta;
                if (far.priority < cell.priority) std::swap(far,cell);
                if (far.priority <= limit) pending.push(far);
                continue;
            }
            for (size_t i = node.begin; i < node.end; ++i) {
                const Vec v = p-wide(vertices[i].xyz);
                const double d2 = dot(v,v);
                if (d2 >= limit) continue;
                if (nearest.data.size() == k) nearest.pop();
                nearest.push({-d2,i});
                if (nearest.data.size() == k) limit = -nearest.data.front().priority;
            }
            if (pending.data.empty()) break;
            cell = pending.pop();
        }
        // Pop farthest first. On equal normal distance, argmin takes the
        // first vertex in the reference's ascending distance order.
        Projection best{NAN,NAN};
        double bound = tolerance;
        while (!nearest.data.empty()) {
            const auto& vertex = vertices[nearest.pop().id];
            const Vec v = p-wide(vertex.xyz);
            const double dn = std::abs(dot(v,wide(vertex.normal)));
            const double dt = std::sqrt(std::max(dot(v,v)-dn*dn,0.));
            if (dt <= step && dn <= bound) {
                best = {vertex.time,dn};
                bound = dn;
            }
        }
        return best;
    }
};
} // namespace

Projector load_fit(const Path& path) {
    auto grids = read_grids(path);
    const bool reverse = reversed_columns(grids);
    auto fit = std::make_shared<Fit>();
    Values steps;
    while (!grids.empty()) {
        auto it = grids.begin();
        add_grid(it->second,it->first,reverse,steps,fit->vertices);
        grids.erase(it);
    }
    require(!fit->vertices.empty() && !steps.empty(),"no usable spiral fit vertices");
    fit->step = median(steps);
    fit->build(0,fit->vertices.size());
    return [fit](Vec p) { return fit->project(p); };
}
} // namespace fq
