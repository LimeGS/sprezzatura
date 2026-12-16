#include "wf/disk.hpp"
#include "wf/mesh.hpp"
#include "chart_detail.hpp"
#include "system_error.hpp"
#include "slabs_detail.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <locale>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include <unistd.h>

namespace wf::flow {
namespace {
using Index = std::size_t;
using Face = std::array<Index, 3>;
using Edge = std::array<Index, 2>;
using UV = std::array<double, 2>;
constexpr Index absent = std::numeric_limits<Index>::max();
constexpr Index vertex_limit = 1'000'000, face_limit = 2'000'000;
constexpr Index pixel_limit = 16'000'000;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

template <Index N>
bool finite(const std::array<double, N>& v) {
    return std::all_of(v.begin(), v.end(), [](double d) { return std::isfinite(d); });
}

template <Index N>
std::array<double, N> diff(std::array<double, N> a, const std::array<double, N>& b) {
    for (Index i = 0; i < N; ++i) a[i] -= b[i];
    return a;
}

Vec cross(const Vec& a, const Vec& b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}

double dot(const Vec& a, const Vec& b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

double norm(const Vec& a) { return std::hypot(a[0], a[1], a[2]); }
double norm(const UV& a) { return std::hypot(a[0], a[1]); }
double det(const UV& a, const UV& b) { return a[0]*b[1] - a[1]*b[0]; }

Vec unit(Vec a) {
    const double length = norm(a);
    require(length > 0 && std::isfinite(length), "invalid surface normal");
    for (double& v : a) v /= length;
    return a;
}

Vec normal(const Mesh& mesh, const Face& f) {
    const auto& v = mesh.vertices;
    return cross(diff(v[f[1]], v[f[0]]), diff(v[f[2]], v[f[0]]));
}

Edge edge(Index a, Index b) { return {std::min(a,b), std::max(a,b)}; }

class Components {
public:
    explicit Components(Index n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }

    Index root(Index i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }

    void join(Index a, Index b) {
        const auto lohi = edge(root(a), root(b));
        parent[lohi[1]] = lohi[0];
    }

private:
    std::vector<Index> parent;
};

struct Topology {
    std::vector<Edge> edges;
    std::vector<Index> component;
    std::vector<bool> boundary;
};

// The half-edge opposite a corner connects its two neighbouring fans. Both
// corners of each interior edge must join their opposite face's matching
// corners. Edge counts alone miss a bow tie touching at a single vertex.
Topology topology(const Mesh& mesh) {
    const Index n = mesh.vertices.size(), m = mesh.faces.size();
    require(n >= 3 && n <= vertex_limit && m > 0 && m <= face_limit, "mesh size out of range");
    for (const auto& p : mesh.vertices) require(finite(p), "nonfinite mesh vertex");
    Components components(n), fans(3*m);
    std::map<Edge, Index> records;
    for (Index i = 0; i < m; ++i) {
        const auto& f = mesh.faces[i];
        for (Index index : f) require(index < n, "out-of-range vertex index");
        const double area2 = norm(normal(mesh, f));
        require(area2 > 0 && std::isfinite(area2), "degenerate mesh triangle");
        for (Index j = 0; j < 3; ++j) {
            const Index a = f[j], b = f[(j+1)%3];
            components.join(a, b);
            auto [it, inserted] = records.emplace(edge(a,b), 3*i+j);
            if (!inserted) {
                const Index k = it->second;
                require(k != absent, "nonmanifold mesh edge");
                require(mesh.faces[k/3][k%3] == b, "inconsistent triangle winding");
                require(mesh.faces[k/3][(k+2)%3] != f[(j+2)%3], "duplicate triangle");
                fans.join(k, 3*i+(j+1)%3);
                fans.join(3*(k/3)+(k+1)%3, 3*i+j);
                it->second = absent;
            }
        }
    }
    Topology result;
    result.boundary.resize(n);
    result.edges.reserve(records.size());
    for (const auto& [e, incidence] : records) {
        result.edges.push_back(e);
        if (incidence != absent) result.boundary[e[0]] = result.boundary[e[1]] = true;
    }
    std::vector<Index> fan(n, absent);
    for (Index i = 0; i < 3*m; ++i) {
        const auto index = mesh.faces[i/3][i%3], representative = fans.root(i);
        require(fan[index] == absent || fan[index] == representative, "nonmanifold vertex fan");
        fan[index] = representative;
    }
    result.component.resize(n);
    for (Index i = 0; i < n; ++i) {
        require(fan[i] != absent, "unreferenced vertex");
        result.component[i] = components.root(i);
    }
    return result;
}

struct Intersection {
    Edge key;
    Vec xyz;
};

class Extractor {
public:
    Extractor(const Array& field, const Geometry& geometry, double value,
              slabs::Builder& builder, Index offset)
        : data(field.data), g(geometry), level(value), base_id(offset),
          mesh(builder.mesh), points(builder.points) {}

    void cell(const std::array<Index, 8>& ids, Index x, Index y, Index z) {
        // Freudenthal decomposition. Opposite cell faces have the same
        // diagonal in neighbouring cells, including across Z slices.
        constexpr unsigned tetra[6][4] = {
            {0,1,3,7}, {0,1,5,7}, {0,2,3,7}, {0,2,6,7}, {0,4,5,7}, {0,4,6,7}
        };
        std::array<Vec, 8> pos{};
        for (unsigned k = 0; k < 8; ++k) {
            const Shape point{x+(k&1), y+((k>>1)&1), z+((k>>2)&1)};
            for (Index i = 0; i < 3; ++i)
                pos[k][i] = g.origin[i] + g.spacing[i]*static_cast<double>(point[i]);
        }
        for (auto& tet : tetra) {
            unsigned low[4], high[4], nl = 0, nh = 0;
            for (unsigned k : tet) {
                if (data[ids[k]] <= level) low[nl++] = k;
                else high[nh++] = k;
            }
            if (!nl || !nh) continue;
            auto cut = [&](unsigned l, unsigned h) {
                const unsigned a = low[l], b = high[h];
                const auto first = base_id + ids[a];
                if (data[ids[a]] == level) return Intersection{{first,first},pos[a]};
                // Always interpolate from the low endpoint. This also fixes
                // the order of rounding on each shared edge.
                const long double base = data[ids[a]];
                const double t = (static_cast<long double>(level)-base) / (data[ids[b]]-base);
                require(t > 0 && t < 1, "unresolved level crossing");
                Vec p{};
                for (Index k = 0; k < 3; ++k) p[k] = std::lerp(pos[a][k], pos[b][k], t);
                require(p != pos[a] && p != pos[b], "level crossing rounded to a lattice endpoint");
                return Intersection{edge(first,base_id+ids[b]),p};
            };
            const Vec uphill = diff(pos[high[0]],pos[low[0]]);
            if (nl == 1) add(cut(0,0),cut(0,1),cut(0,2),uphill);
            else if (nh == 1) add(cut(0,0),cut(1,0),cut(2,0),uphill);
            else {
                const auto a = cut(0,0), b = cut(0,1), c = cut(1,1), d = cut(1,0);
                if (norm(diff(a.xyz,c.xyz)) <= norm(diff(b.xyz,d.xyz))) {
                    add(a,b,c,uphill);
                    add(a,c,d,uphill);
                } else {
                    add(a,b,d,uphill);
                    add(b,c,d,uphill);
                }
            }
        }
    }

private:
    Index vertex(const Intersection& p) {
        auto [it, inserted] = points.emplace(p.key,mesh.vertices.size());
        if (inserted) {
            require(mesh.vertices.size() < vertex_limit, "mesh exceeds vertex limit");
            mesh.vertices.push_back(p.xyz);
        }
        return it->second;
    }
    void add(const Intersection& a, const Intersection& b, const Intersection& c, const Vec& up) {
        if (a.key == b.key || b.key == c.key || c.key == a.key) return;
        const auto area = cross(diff(b.xyz,a.xyz), diff(c.xyz,a.xyz));
        const double sign = dot(area,up);
        require(std::isfinite(sign) && sign != 0, "unresolved level triangle");
        Face f{vertex(a),vertex(b),vertex(c)};
        if (sign < 0) std::swap(f[1],f[2]);
        require(mesh.faces.size() < face_limit, "mesh exceeds face limit");
        mesh.faces.push_back(f);
    }
    const std::vector<double>& data;
    const Geometry& g;
    double level;
    Index base_id;
    Mesh& mesh;
    std::map<Edge, Index>& points;
};
} // namespace

void slabs::Builder::append(const Array& field, const Array& mask, const Geometry& geometry,
                            double level, Index first_z) {
    const auto& s = field.shape;
    require(s.size() == 3 && std::isfinite(level), "expected a ZYX field and a finite level");
    require(finite(geometry.origin) && finite(geometry.spacing), "nonfinite field geometry");
    Index nodes = 1;
    for (Index i = 0; i < 3; ++i) {
        require(geometry.spacing[i] > 0, "field spacing must be positive");
        require(s[i] >= 2 && s[i] <= field.data.size()/nodes, "invalid ZYX dimensions");
        nodes *= s[i];
    }
    const bool full = mask.shape.empty() && mask.data.empty();
    require(nodes == field.data.size() && (full || (mask.shape == s && mask.data.size() == nodes)),
            "field or support length mismatch");
    for (Index i = 0; i < nodes; ++i) {
        if (!full) require(mask.data[i] == 0 || mask.data[i] == 1, "invalid support bit");
        if (full || mask.data[i]) require(std::isfinite(field.data[i]), "nonfinite supported field");
    }
    const Index plane = s[1]*s[2];
    require(first_z <= (absent - nodes)/plane, "slab address overflow");
    Extractor out(field, geometry, level, *this, first_z*plane);
    for (Index z = 0; z+1 < s[0]; ++z)
        for (Index y = 0; y+1 < s[1]; ++y)
            for (Index x = 0; x+1 < s[2]; ++x) {
                const Index lo = z*plane+y*s[2]+x, hi = lo+plane, w = s[2];
                const std::array<Index, 8> ids{lo,lo+1,lo+w,lo+w+1,hi,hi+1,hi+w,hi+w+1};
                bool low = false, high = false, valid = true;
                for (Index id : ids) {
                    if (!full && !mask.data[id]) { valid = false; break; }
                    if (field.data[id] <= level) low = true;
                    else high = true;
                }
                if (valid && low && high) out.cell(ids,x,y,first_z+z);
            }
    // Earlier planes are sealed. Retain exact edge and endpoint IDs on
    // the upper plane for the next batch, including endpoints at the level.
    const Index boundary = (first_z+s[0]-1)*plane;
    points.erase(points.begin(),points.lower_bound({boundary,0}));
}

Mesh slabs::Builder::finish() {
    require(!mesh.faces.empty(), "level has no supported crossings");
    points.clear();
    topology(mesh);
    return std::move(mesh);
}

Mesh extract_mesh(const Array& field, const Array& mask, const Geometry& geometry, double level) {
    slabs::Builder builder;
    builder.append(field,mask,geometry,level,0);
    return builder.finish();
}

Array guard_surface_cells(const Array& field, const Array& mask, const Geometry& geometry,
                          double max_cell_span, const Array& target,
                          std::optional<double> min_target_cosine, std::size_t* excised) {
    require(field.shape.size() == 3 && field.shape[0] > 0 && field.shape[1] > 0 && field.shape[2] > 0 &&
            field.data.size() / field.shape[0] / field.shape[1] == field.shape[2] &&
            field.data.size() == field.shape[0] * field.shape[1] * field.shape[2],
            "surface cell guard requires a ZYX field");
    const Index nz = field.shape[0], ny = field.shape[1], nx = field.shape[2];
    const bool empty_mask = mask.shape.empty() && mask.data.empty();
    require(empty_mask || (mask.shape == field.shape && mask.data.size() == field.data.size()),
            "surface cell guard mask must match the field");
    require(std::isfinite(max_cell_span) && max_cell_span >= 0 &&
            (max_cell_span > 0 || min_target_cosine.has_value()),
            "surface cell guard requires a positive span or min_target_cosine");
    if (min_target_cosine) {
        require(std::isfinite(*min_target_cosine) && *min_target_cosine >= -1.0 && *min_target_cosine <= 1.0,
                "min_target_cosine must lie in [-1, 1]");
        require(target.shape == std::vector<Index>{nz, ny, nx, 3} &&
                target.data.size() == 3 * field.data.size(),
                "surface cell guard target must have shape [Z,Y,X,3]");
        require(finite(geometry.spacing) && geometry.spacing[0] > 0 &&
                geometry.spacing[1] > 0 && geometry.spacing[2] > 0,
                "surface cell guard requires positive finite spacing");
    }
    Array out{field.shape, empty_mask ? std::vector<double>(field.data.size(), 1.0) : mask.data};
    for (Index k = 0; k < out.data.size(); ++k) {
        if (!empty_mask) require(out.data[k] == 0 || out.data[k] == 1, "invalid support bit");
        if (out.data[k] != 0) require(std::isfinite(field.data[k]), "nonfinite supported field");
    }
    std::vector<char> cut(field.data.size(), 0);
    const auto at = [&](Index z, Index y, Index x) { return (z * ny + y) * nx + x; };
    for (Index z = 0; z + 1 < nz; ++z)
        for (Index y = 0; y + 1 < ny; ++y)
            for (Index x = 0; x + 1 < nx; ++x) {
                double lo = std::numeric_limits<double>::infinity(), hi = -lo;
                std::array<Index, 8> corners{};
                std::array<double, 8> v{};
                bool supported = true;
                for (Index c = 0; c < 8 && supported; ++c) {
                    const Index k = at(z + (c & 1), y + ((c >> 1) & 1), x + ((c >> 2) & 1));
                    corners[c] = k;
                    v[c] = field.data[k];
                    supported = out.data[k] != 0;
                    lo = std::min(lo, v[c]);
                    hi = std::max(hi, v[c]);
                }
                if (!supported) continue;
                bool bad = max_cell_span > 0 && (hi - lo > max_cell_span);
                if (!bad && min_target_cosine) {
                    double tx = 0, ty = 0, tz = 0;
                    for (Index c = 0; c < 8; ++c) {
                        const double a = target.data[3 * corners[c]];
                        const double b = target.data[3 * corners[c] + 1];
                        const double d = target.data[3 * corners[c] + 2];
                        require(std::isfinite(a) && std::isfinite(b) && std::isfinite(d),
                                "nonfinite target in surface cell guard");
                        tx += a;
                        ty += b;
                        tz += d;
                    }
                    tx *= 0.125;
                    ty *= 0.125;
                    tz *= 0.125;
                    const double tn = std::hypot(tx, ty, tz);
                    if (tn > 0) {
                        const double gx = ((v[4] - v[0]) + (v[5] - v[1]) + (v[6] - v[2]) + (v[7] - v[3])) /
                                          (4.0 * geometry.spacing[0]);
                        const double gy = ((v[2] - v[0]) + (v[3] - v[1]) + (v[6] - v[4]) + (v[7] - v[5])) /
                                          (4.0 * geometry.spacing[1]);
                        const double gz = ((v[1] - v[0]) + (v[3] - v[2]) + (v[5] - v[4]) + (v[7] - v[6])) /
                                          (4.0 * geometry.spacing[2]);
                        const double gn = std::hypot(gx, gy, gz);
                        if (!(std::isfinite(gn) && gn > 0) ||
                            (gx * tx + gy * ty + gz * tz) < (*min_target_cosine) * gn * tn)
                            bad = true;
                    }
                }
                if (!bad) continue;
                for (Index k : corners) cut[k] = 1;
            }
    Index count = 0;
    for (Index k = 0; k < cut.size(); ++k)
        if (cut[k] && out.data[k] != 0) {
            out.data[k] = 0;
            ++count;
        }
    if (excised) *excised = count;
    return out;
}

Array guard_jumps(const Array& field, const Array& mask, double max_cell_span, std::size_t* excised) {
    require(std::isfinite(max_cell_span) && max_cell_span > 0, "jump guard span must be finite and positive");
    return guard_surface_cells(field, mask, Geometry{}, max_cell_span, {}, std::nullopt, excised);
}

namespace {
Index obj_index(std::string_view token, Index count) {
    long long k = 0;
    const auto end = token.data()+token.size();
    const auto parsed = std::from_chars(token.data(),end,k);
    const auto n = static_cast<long long>(count);
    require(parsed.ec == std::errc{} && parsed.ptr == end && k != 0 && k <= n && k >= -n,
            "invalid or out-of-bounds OBJ index");
    return static_cast<Index>(k > 0 ? k-1 : n+k);
}

double coordinate(std::istringstream& in) {
    double d = 0;
    require((in >> d) && std::isfinite(d), "expected finite OBJ number");
    return d;
}

void no_extra(std::istringstream& in) {
    std::string extra;
    require(!(in >> extra), "invalid OBJ record or non-triangular face");
}

struct File {
    std::string name;
    std::FILE* handle = nullptr;
    explicit File(const Path& path) : name(path.string()+".XXXXXX") {
        const int fd = mkstemp(name.data());
        wf::sys::require_io(fd >= 0, "cannot stage OBJ");
        handle = fdopen(fd,"w");
        if (!handle) {
            close(fd);
            unlink(name.c_str());
            throw std::runtime_error("cannot open OBJ stream");
        }
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() {
        if (handle) std::fclose(handle);
        unlink(name.c_str());
    }
    void publish(const Path& path) {
        wf::sys::require_io(!std::ferror(handle) && std::fflush(handle) == 0 && fsync(fileno(handle)) == 0,
                "failed to flush OBJ");
        const int code = std::fclose(handle);
        handle = nullptr;
        require(!code && link(name.c_str(),path.c_str()) == 0, "OBJ output already exists or not writable");
    }
};
} // namespace

Mesh read_obj(const Path& path) {
    require(std::filesystem::is_regular_file(path) && std::filesystem::file_size(path) <= 512*1024*1024,
            "expected a regular OBJ up to 512 MiB");
    std::ifstream stream(path);
    require(stream.good(),"cannot read OBJ");
    Mesh mesh;
    std::vector<UV> texture;
    std::vector<Index> assigned;
    Index normals = 0;
    bool textured = false, plain = false;
    char buffer[8192];
    while (stream.getline(buffer, sizeof(buffer))) {
        const auto bytes = stream.gcount()-(stream.eof() ? 0 : 1);
        std::string line(buffer,static_cast<Index>(bytes));
        require(line.find('\0') == std::string::npos, "NUL in OBJ");
        std::istringstream in(line.substr(0,line.find('#')));
        in.imbue(std::locale::classic());
        std::string key;
        if (!(in >> key)) continue;
        if (key == "v") {
            require(mesh.vertices.size() < vertex_limit, "OBJ exceeds vertex limit");
            mesh.vertices.push_back({coordinate(in),coordinate(in),coordinate(in)});
            assigned.push_back(absent);
        } else if (key == "vt") {
            require(texture.size() < vertex_limit, "OBJ exceeds UV limit");
            texture.push_back({coordinate(in),coordinate(in)});
        } else if (key == "vn") {
            require(++normals <= 3*face_limit, "OBJ exceeds normal limit");
            unit({coordinate(in),coordinate(in),coordinate(in)});
        } else if (key == "f") {
            require(mesh.faces.size() < face_limit, "OBJ exceeds triangle limit");
            Face f{};
            for (Index& index : f) {
                std::string item;
                require(bool(in >> item), "truncated OBJ face");
                const std::string_view text(item);
                const auto first = text.find('/');
                index = obj_index(text.substr(0,first),mesh.vertices.size());
                if (first == text.npos) { plain = true; continue; }
                const auto second = text.find('/',first+1);
                if (second != text.npos) obj_index(text.substr(second+1),normals);
                if (second == first+1) { plain = true; continue; }
                const auto uv = obj_index(text.substr(first+1,second-first-1),texture.size());
                require(assigned[index] == absent || texture[assigned[index]] == texture[uv],
                        "OBJ UV seams need duplicated vertices");
                assigned[index] = uv;
                textured = true;
            }
            require(!(plain && textured), "inconsistent OBJ texture indexing");
            mesh.faces.push_back(f);
        } else if (key == "g" || key == "o" || key == "s" || key == "usemtl" || key == "mtllib") {
            continue; // Never resolve external material paths.
        } else {
            throw std::invalid_argument("unsupported OBJ record");
        }
        no_extra(in);
    }
    require(stream.eof() && !stream.bad(), "OBJ read failed or line too long");
    topology(mesh);
    if (textured) {
        mesh.uv.reserve(assigned.size());
        for (Index i : assigned) mesh.uv.push_back(texture.at(i));
    }
    return mesh;
}

void write_obj(const Path& path, const Mesh& mesh) {
    topology(mesh);
    const bool textured = !mesh.uv.empty();
    require(!textured || mesh.uv.size() == mesh.vertices.size(), "wrong number of texture coordinates");
    File output(path);
    std::ostringstream line;
    line.imbue(std::locale::classic());
    line.precision(std::numeric_limits<double>::max_digits10);
    auto flush = [&] {
        const auto bytes = line.view();
        wf::sys::require_io(std::fwrite(bytes.data(),1,bytes.size(),output.handle) == bytes.size(),
                "could not write OBJ");
        line.str("");
    };
    for (const auto& p : mesh.vertices) {
        line << "v " << p[0] << ' ' << p[1] << ' ' << p[2] << '\n';
        flush();
    }
    for (const auto& uv : mesh.uv) {
        require(finite(uv), "invalid UV coordinates");
        line << "vt " << uv[0] << ' ' << uv[1] << '\n';
        flush();
    }
    for (const auto& f : mesh.faces) {
        line << 'f';
        for (Index i : f) {
            line << ' ' << i+1;
            if (textured) line << '/' << i+1;
        }
        line << '\n';
        flush();
    }
    output.publish(path);
}

namespace {
// Each triangle contributes |sum_j c_j (u_j + i v_j)|^2, with c_j
// the complex edge opposite j divided by the square root of twice its
// physical area. A similarity transform of the triangle has zero energy.
struct Equation {
    Face f;
    std::array<UV, 3> c;
    explicit Equation(const Mesh& mesh, Face face) : f(face) {
        const auto& p = mesh.vertices;
        const Vec e = diff(p[f[1]],p[f[0]]), d = diff(p[f[2]],p[f[0]]);
        const double length = norm(e), area2 = norm(cross(e,d));
        const double scale = 1/std::sqrt(area2);
        const double x = dot(e,d)/length, y = area2/length;
        c = {UV{(x-length)*scale, y*scale}, UV{-x*scale,-y*scale}, UV{length*scale,0}};
        for (const UV& z : c) require(finite(z), "ill-conditioned LSCM triangle");
    }
    void apply(const std::vector<UV>& input, std::vector<UV>& output) const {
        double a = 0, b = 0;
        for (Index j = 0; j < 3; ++j) {
            const auto [x,y] = c[j];
            const auto [u,v] = input[f[j]];
            a += x*u - y*v;
            b += y*u + x*v;
        }
        for (Index j = 0; j < 3; ++j) {
            const auto [x,y] = c[j];
            output[f[j]][0] += x*a + y*b;
            output[f[j]][1] += x*b - y*a;
        }
    }
};

double inner(const std::vector<UV>& a, const std::vector<UV>& b) {
    long double sum = 0;
    for (Index i = 0; i < a.size(); ++i)
        sum += a[i][0]*b[i][0]+a[i][1]*b[i][1];
    return static_cast<double>(sum);
}

// Each connected component has an independent similarity ambiguity. Choose
// two deterministic boundary pins by double sweep, then solve the free
// normal equations using Jacobi PCG without assembling a dense matrix.
std::vector<UV> parameterize(const Mesh& mesh, const Topology& topo) {
    const Index n = mesh.vertices.size();
    const auto& v = mesh.vertices;
    std::vector<Index> pin(n,absent);
    for (Index i = 0; i < n; ++i)
        if (topo.boundary[i]) pin[topo.component[i]] = i;
    auto furthest = [&](const std::vector<Index>& start) {
        std::vector<Index> other(n,absent);
        std::vector<double> longest(n);
        for (Index i = 0; i < n; ++i) {
            if (!topo.boundary[i]) continue;
            const auto c = topo.component[i];
            const double length = norm(diff(v[start[c]],v[i]));
            if (length > longest[c]) {
                other[c] = i;
                longest[c] = length;
            }
        }
        return other;
    };
    for (Index i = 0; i < n; ++i)
        require(pin[topo.component[i]] != absent, "closed surface requires an explicit cut before flattening");
    pin = furthest(pin);
    for (Index i = 0; i < n; ++i)
        require(pin[topo.component[i]] != absent, "no distinct boundary pins");
    const auto end = furthest(pin);
    std::vector<UV> uv(n);
    std::vector<bool> fixed(n);
    for (Index i = 0; i < n; ++i) {
        if (topo.component[i] != i) continue;
        require(end[i] != absent, "no second pin");
        fixed[pin[i]] = fixed[end[i]] = true;
        uv[end[i]][0] = norm(diff(v[pin[i]],v[end[i]]));
    }
    std::vector<Equation> terms;
    terms.reserve(mesh.faces.size());
    std::vector<double> diagonal(n);
    for (const Face& face : mesh.faces) {
        const Equation& term = terms.emplace_back(mesh,face);
        for (Index j = 0; j < 3; ++j) {
            const auto [x,y] = term.c[j];
            diagonal[face[j]] += x*x+y*y;
        }
    }
    for (double d : diagonal) require(std::isfinite(d) && d > 0, "singular UV diagonal");
    std::vector<UV> r(n), direction(n), product(n), z(n);
    auto apply = [&](const std::vector<UV>& x) {
        std::fill(product.begin(),product.end(),UV{});
        for (const auto& t : terms) t.apply(x,product);
        for (Index i = 0; i < n; ++i) if (fixed[i]) product[i] = {};
    };
    auto residual = [&] {
        apply(uv);
        for (Index i = 0; i < n; ++i) r[i] = {-product[i][0],-product[i][1]};
        return inner(r,r);
    };
    const double initial = residual();
    require(std::isfinite(initial) && initial > 0, "invalid LSCM initial residual");
    const double target = 1e-24*initial;
    double previous = 0;
    for (Index iteration = 0; iteration < std::min<Index>(16'384,4*n+32); ++iteration) {
        for (Index i = 0; i < n; ++i)
            z[i] = {r[i][0]/diagonal[i],r[i][1]/diagonal[i]};
        const double rz = inner(r,z);
        require(std::isfinite(rz) && rz > 0, "invalid LSCM residual");
        const double beta = previous == 0 ? 0 : rz/previous;
        for (Index i = 0; i < n; ++i)
            for (Index a = 0; a < 2; ++a) direction[i][a] = z[i][a] + beta*direction[i][a];
        apply(direction);
        const double curvature = inner(direction,product);
        require(std::isfinite(curvature) && curvature > 0, "singular LSCM system");
        const double alpha = rz/curvature;
        for (Index i = 0; i < n; ++i)
            for (Index a = 0; a < 2; ++a) {
                uv[i][a] += alpha*direction[i][a];
                r[i][a] -= alpha*product[i][a];
            }
        previous = rz;
        if (inner(r,r) <= target) {
            if (residual() <= target) return uv;
            previous = 0;
        }
    }
    throw std::runtime_error("LSCM solver did not converge");
}

struct Bounds {
    bool metric_pass = false;
    UV lo{INFINITY,INFINITY}, hi{-INFINITY,-INFINITY};
    void include(const UV& p) {
        for (Index i = 0; i < 2; ++i) {
            lo[i] = std::min(lo[i],p[i]);
            hi[i] = std::max(hi[i],p[i]);
        }
    }
    bool touches(const Bounds& b) const {
        return lo[0] <= b.hi[0] && lo[1] <= b.hi[1] && hi[0] >= b.lo[0] && hi[1] >= b.lo[1];
    }
    UV span() const { return diff(hi,lo); }
};

void pack_charts(const Mesh& mesh, const Topology& topo, std::vector<UV>& uv) {
    // Restore physical units per chart with the axis-independent unique
    // edge-length ratio. Rotate the most axis-aligned edge to +U.
    struct Chart {
        double spatial = 0, planar = 0, score = -1, offset = 0;
        UV direction{};
        Bounds bounds;
    };
    std::map<Index, Chart> charts;
    for (auto [a,b] : topo.edges) {
        auto& chart = charts[topo.component[a]];
        const Vec d = diff(mesh.vertices[b],mesh.vertices[a]);
        const UV e = diff(uv[b],uv[a]);
        const double world = norm(d), length = norm(e);
        require(length > 0 && std::isfinite(length), "singular UV edge");
        chart.spatial += world;
        chart.planar += length;
        for (Index j = 0; j < 3; ++j) {
            const double score = std::abs(d[j])/world - j*1e-6;
            if (score > chart.score) {
                chart.score = score;
                const double sign = d[j] < 0 ? -1 : 1;
                chart.direction = {sign*e[0]/length,sign*e[1]/length};
            }
        }
    }
    for (Index i = 0; i < uv.size(); ++i) {
        auto& chart = charts.at(topo.component[i]);
        const auto [x,y] = uv[i];
        const auto [a,b] = chart.direction;
        const double scale = chart.spatial/chart.planar;
        uv[i] = {(a*x+b*y)*scale,(a*y-b*x)*scale};
        require(finite(uv[i]), "invalid UV transform");
        chart.bounds.include(uv[i]);
    }
    double next = 0;
    for (auto& entry : charts) {
        auto& chart = entry.second;
        chart.offset = next;
        const UV span = chart.bounds.span();
        next += span[0]+0.01*std::max(span[0],span[1]);
    }
    for (Index i = 0; i < uv.size(); ++i) {
        const auto& chart = charts.at(topo.component[i]);
        uv[i] = diff(uv[i],chart.bounds.lo);
        uv[i][0] += chart.offset;
    }
}

std::optional<double> try_distortion(const Mesh& mesh, const Face& f, const std::vector<UV>& uv,
                                     double tolerance, const char** reason = nullptr) {
    const UV a = diff(uv[f[1]],uv[f[0]]), b = diff(uv[f[2]],uv[f[0]]);
    const double area = det(a,b);
    if (!(std::isfinite(area) && area > tolerance)) {
        if (reason) *reason = "collapsed or inverted UV triangle";
        return std::nullopt;
    }
    const Vec e = diff(mesh.vertices[f[1]],mesh.vertices[f[0]]);
    const Vec d = diff(mesh.vertices[f[2]],mesh.vertices[f[0]]);
    Vec u{}, v{};
    for (Index i = 0; i < 3; ++i) {
        u[i] = (e[i]*b[1]-d[i]*a[1])/area;
        v[i] = (d[i]*a[0]-e[i]*b[0])/area;
    }
    // Singular values of the 3x2 UV-to-world Jacobian from J^T J.
    const double uu = dot(u,u), uv_dot = dot(u,v), vv = dot(v,v);
    const double largest = std::sqrt(0.5*(uu+vv+std::hypot(uu-vv,2*uv_dot)));
    const double smallest = norm(cross(u,v))/largest;
    if (!(std::isfinite(largest) && std::isfinite(smallest) && smallest > 0)) {
        if (reason) *reason = "ill-conditioned UV Jacobian";
        return std::nullopt;
    }
    return std::max(std::abs(largest-1),std::abs(smallest-1));
}

double distortion(const Mesh& mesh, const Face& f, const std::vector<UV>& uv, double tolerance) {
    const char* reason = "invalid UV Jacobian";
    const auto value = try_distortion(mesh, f, uv, tolerance, &reason);
    require(value.has_value(), reason);
    return *value;
}

int side(const UV& a, const UV& b, const UV& p) {
    const long double x = a[0], y = a[1];
    const long double turn = (b[0]-x)*(p[1]-y)-(b[1]-y)*(p[0]-x);
    return (turn > 0) - (turn < 0);
}

bool includes(const Face& f, Index i) { return f[0] == i || f[1] == i || f[2] == i; }

// Inputs are consistently oriented CCW. Shared edges put adjacent faces
// in opposite open half-planes. All other contacts are forbidden unless
// the faces share the corresponding endpoint in the original mesh.
bool conflict(const Face& a, const Face& b, const std::vector<UV>& uv) {
    unsigned shared = 0;
    for (Index i : a) shared += includes(b,i);
    if (shared >= 2) return shared == 3;
    auto contains = [&](const Face& f, Index i) {
        if (includes(f,i)) return false;
        for (Index j = 0; j < 3; ++j)
            if (side(uv[f[j]],uv[f[(j+1)%3]],uv[i]) < 0) return false;
        return true;
    };
    for (Index i : a) if (contains(b,i)) return true;
    for (Index i : b) if (contains(a,i)) return true;
    for (Index i = 0; i < 3; ++i) {
        const UV& p = uv[a[i]], q = uv[a[(i+1)%3]];
        for (Index j = 0; j < 3; ++j) {
            const UV& s = uv[b[j]], t = uv[b[(j+1)%3]];
            if (side(p,q,s)*side(p,q,t) < 0 && side(s,t,p)*side(s,t,q) < 0) return true;
        }
    }
    return false;
}

// Rectangular hierarchy prevents quadratic work for long, narrow charts.
// Exhausting the candidate budget never certifies an unchecked chart.
class OverlapCheck {
    struct Node {
        Bounds box;
        Index begin, end, left = absent, right = absent;
    };
    const std::vector<Face>& faces;
    const std::vector<UV>& uv;
    std::vector<Node> nodes;
    std::vector<Index> order;
    std::vector<Bounds> boxes;
    Index pairs = 0;
    Index build(Index begin, Index end) {
        const Index location = nodes.size();
        nodes.push_back({{},begin,end});
        auto& box = nodes[location].box;
        for (Index i = begin; i < end; ++i) {
            box.include(boxes[order[i]].lo);
            box.include(boxes[order[i]].hi);
        }
        if (end-begin > 8) {
            const Index axis = box.span()[1] > box.span()[0];
            const Index mid = (begin+end)/2;
            auto middle = [&](Index f) { return std::midpoint(boxes[f].lo[axis],boxes[f].hi[axis]); };
            std::nth_element(order.begin()+begin,order.begin()+mid,order.begin()+end,
                             [&](Index a,Index b){ return middle(a) < middle(b); });
            const Index left = build(begin,mid), right = build(mid,end);
            nodes[location].left = left;
            nodes[location].right = right;
        }
        return location;
    }
    void visit(Index i, Index node) {
        const auto& n = nodes[node];
        if (!n.box.touches(boxes[i])) return;
        if (n.left != absent) {
            visit(i,n.left);
            visit(i,n.right);
            return;
        }
        for (Index k = n.begin; k < n.end; ++k) {
            const Index j = order[k];
            if (j <= i || !boxes[i].touches(boxes[j])) continue;
            const auto budget = std::max<Index>(2'000'000,32*faces.size());
            require(++pairs <= budget, "UV overlap check budget exceeded");
            require(!conflict(faces[i],faces[j],uv), "overlapping or touching nonlocal UV triangles");
        }
    }
public:
    OverlapCheck(const std::vector<Face>& f, const std::vector<UV>& t)
        : faces(f), uv(t), order(f.size()), boxes(f.size()) {
        for (Index i = 0; i < f.size(); ++i) {
            order[i] = i;
            for (Index j : f[i]) boxes[i].include(t[j]);
        }
        build(0,f.size());
        for (Index i = 0; i < f.size(); ++i) visit(i,0);
    }
};

Bounds validate_uv(const Mesh& mesh, const std::vector<UV>& uv, bool strict = true) {
    require(mesh.vertices.size() == uv.size(), "missing per-vertex UVs");
    Bounds box;
    for (const UV& p : uv) {
        require(finite(p), "nonfinite UV");
        box.include(p);
    }
    const UV span = box.span();
    require(finite(span) && span[0] > 0 && span[1] > 0, "invalid chart extent");
    const double eps = 1e-10*std::max({1.0,span[0],span[1]});
    std::vector<double> errors;
    errors.reserve(mesh.faces.size());
    for (const auto& f : mesh.faces) errors.push_back(distortion(mesh,f,uv,eps*eps));
    std::sort(errors.begin(),errors.end());
    const double position = 0.95*(errors.size()-1);
    const Index lo = static_cast<Index>(position);
    const double p95 = std::lerp(errors[lo],errors[std::min(lo+1,errors.size()-1)],position-lo);
    box.metric_pass = p95 <= 0.02+1e-10;
    require(!strict || box.metric_pass, "UV 95th percentile metric distortion exceeds two percent");
    OverlapCheck check(mesh.faces,uv);
    return box;
}

Grid raster(const Mesh& mesh, const Bounds& box, Index w, Index h, double pitch, Array* rows=nullptr) {
    require(w >= 2 && h >= 2 && w <= pixel_limit/h, "invalid or excessive raster shape");
    require(std::isfinite(pitch) && pitch > 0, "invalid raster pitch");
    std::vector<Vec> normals(mesh.vertices.size());
    for (const Face& f : mesh.faces) {
        const auto raw = normal(mesh,f);
        for (Index i : f)
            for (Index j = 0; j < 3; ++j) normals[i][j] += raw[j];
    }
    for (auto& n : normals) n = unit(n);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Grid grid{
        {{h,w,3},std::vector<double>(3*h*w,nan)},
        {{h,w,3},std::vector<double>(3*h*w,nan)},
        {{h,w},std::vector<double>(h*w),"|b1"}
    };
    if (rows) *rows={{h,w},std::vector<double>(h*w,-1),"<i8"};
    Index covered = 0;
    for (const Face& f : mesh.faces) {
        Bounds bounds;
        for (Index i : f) bounds.include(mesh.uv[i]);
        const auto start = [&](Index axis) {
            return static_cast<Index>(std::max(0.0,std::ceil((bounds.lo[axis]-box.lo[axis])/pitch-1e-9)));
        };
        const auto stop = [&](Index axis, Index dim) {
            return std::min(dim-1,static_cast<Index>(std::floor((bounds.hi[axis]-box.lo[axis])/pitch+1e-9)));
        };
        const Index last_y = stop(1,h), last_x = stop(0,w);
        const auto& base = mesh.uv[f[0]];
        // Subtract the chart origin before adding the sample displacement.
        // Otherwise a large UV translation can round adjacent samples to the
        // same point even when all three triangle vertices are distinct.
        const UV local_base = diff(base,box.lo);
        const auto a = diff(mesh.uv[f[1]],base), b = diff(mesh.uv[f[2]],base);
        const double area = det(a,b);
        for (Index row = start(1); row <= last_y; ++row) {
            for (Index col = start(0); col <= last_x; ++col) {
                const auto q = diff(UV{pitch*col,pitch*row},local_base);
                const double u = det(q,b)/area, v = det(a,q)/area;
                Vec bary{1-u-v,u,v};
                require(finite(bary), "invalid barycentric weights");
                if (*std::min_element(bary.begin(),bary.end()) < -1e-9) continue;
                // Edge tolerance admits small negative weights. Extrapolation
                // can move the TIFXYZ origin beyond the CT and invalidate a
                // whole row. Interpolate in the triangle's convex hull.
                for (auto& weight : bary) weight = std::max(0., weight);
                const double ab = bary[0]+bary[1];
                const double along = ab > 0 ? bary[1]/ab : 0.;
                const double toward = bary[2]/(ab+bary[2]);
                Vec position{}, direction{};
                const auto& xyz = mesh.vertices;
                for (Index k = 0; k < 3; ++k) {
                    const double edge = std::lerp(xyz[f[0]][k],xyz[f[1]][k],along);
                    position[k] = std::lerp(edge,xyz[f[2]][k],toward);
                    for (Index j = 0; j < 3; ++j)
                        direction[k] += bary[j]*normals[f[j]][k];
                }
                require(finite(position), "unrepresentable interpolated position");
                direction = unit(direction);
                const Index p = row*w+col;
                for (Index k = 0; k < 3; ++k) {
                    const Index i = 3*p+k;
                    if (grid.mask.data[p]) {
                        require(std::abs(grid.xyz.data[i]-position[k]) <= 1e-8 &&
                                std::abs(grid.normals.data[i]-direction[k]) <= 1e-8,
                                "shared pixel disagrees in XYZ or normal");
                    } else {
                        grid.xyz.data[i] = position[k];
                        grid.normals.data[i] = direction[k];
                    }
                }
                if (!grid.mask.data[p]) {
                    if (rows) rows->data[p]=double(&f-mesh.faces.data());
                    ++covered;
                }
                grid.mask.data[p] = 1;
            }
        }
    }
    require(covered > 0, "raster has no covered pixels");
    return grid;
}

void solve_lscm(Mesh& mesh, bool strict) {
    const auto topo = topology(mesh);
    auto uv = parameterize(mesh,topo);
    pack_charts(mesh,topo,uv);
    validate_uv(mesh,uv,strict);
    mesh.uv = std::move(uv);
}
} // namespace

void seed_lscm(Mesh& mesh) { solve_lscm(mesh,false); }
void flatten(Mesh& mesh) { solve_lscm(mesh,true); }

std::vector<double> lscm_face_stretch(const Mesh& disk) {
    const auto topo = topology(disk);
    require(std::all_of(topo.component.begin(), topo.component.end(),
                        [&](Index c) { return c == topo.component[0]; }),
            "expected one connected component");
    auto uv = parameterize(disk, topo);
    pack_charts(disk, topo, uv);
    Bounds box;
    for (const UV& p : uv) {
        require(finite(p), "nonfinite UV");
        box.include(p);
    }
    const UV span = box.span();
    require(finite(span) && span[0] > 0 && span[1] > 0, "invalid chart extent");
    const double eps = 1e-10 * std::max({1.0, span[0], span[1]});
    std::vector<double> stretch;
    stretch.reserve(disk.faces.size());
    for (const auto& f : disk.faces) {
        const auto d = try_distortion(disk, f, uv, eps * eps);
        stretch.push_back(d ? *d : std::numeric_limits<double>::infinity());
    }
    return stretch;
}
// Keep a spanning tree of the face adjacency graph. Its complement is
// a cut graph. Prune interior leaves so ordinary disks need no seams.
Disk cut_component(const Mesh& source) {
    const Index n=source.vertices.size(), m=source.faces.size();
    const auto topo=topology(source);
    require(std::all_of(topo.component.begin(),topo.component.end(),
                        [](Index id){ return id==0; }),"expected one connected component");
    const auto next=[](Index k){ return k/3*3+(k+1)%3; };
    const auto vertex=[&](Index k){ return source.faces[k/3][k%3]; };
    std::vector<Index> across(m*3,absent);
    {
        std::vector<Index> first(topo.edges.size(),absent);
        for (Index i=0;i<3*m;++i) {
            const auto e=edge(vertex(i),vertex(next(i)));
            auto& j=first[std::lower_bound(topo.edges.begin(),topo.edges.end(),e)-topo.edges.begin()];
            if (j==absent) j=i;
            else { across[i]=j; across[j]=i; }
        }
    }
    Components corners(m*3);
    const auto glue=[&](Index i){
        const auto j=across[i];
        corners.join(i,next(j));
        corners.join(next(i),j);
    };
    const bool closed=std::none_of(topo.boundary.begin(),topo.boundary.end(),[](bool b){return b;});
    const bool disk=!closed && n+m==topo.edges.size()+1;
    if (!disk) {
        std::vector<bool> seen(m), seam(3*m,true);
        std::vector<Index> queue{0};
        seen[0]=true;
        for (Index k=0;k<queue.size();++k) {
            for (Index j=0;j<3;++j) {
                const Index i=3*queue[k]+j, other=across[i];
                if (other==absent || seen[other/3]) continue;
                glue(i);
                seam[i]=seam[other]=false;
                seen[other/3]=true;
                queue.push_back(other/3);
            }
        }
        require(queue.size()==m,"disconnected triangle fans");
        // XOR of incident edge IDs identifies the last one at a leaf.
        std::vector<Index> degree(n), incident(n);
        Index remaining=0;
        for (Index i=0;i<3*m;++i) if (seam[i] && across[i]!=absent && i<across[i]) {
            ++remaining;
            for (Index v:{vertex(i),vertex(next(i))}) { ++degree[v]; incident[v]^=i; }
        }
        queue.clear();
        for (Index v=0;v<n;++v) if (degree[v]==1 && !topo.boundary[v]) queue.push_back(v);
        // Leave at least two consecutive edges on a sphere. One alone
        // would have coincident endpoints on both sides of the seam.
        for (Index k=0;k<queue.size() && (!closed || remaining>2);++k) {
            const Index v=queue[k];
            if (degree[v]!=1) continue;
            const Index i=incident[v];
            glue(i);
            --remaining;
            for (Index w:{vertex(i),vertex(next(i))}) {
                incident[w]^=i;
                if (--degree[w]==1 && !topo.boundary[w]) queue.push_back(w);
            }
        }
    }
    Disk result;
    auto& mesh=result.mesh;
    mesh.vertices=source.vertices;
    mesh.faces=source.faces;
    result.parent.resize(n);
    std::iota(result.parent.begin(),result.parent.end(),0);
    if (!disk) {
        std::vector<Index> copy(3*m,absent);
        std::vector<bool> used(n);
        for (Index i=0;i<3*m;++i) {
            const auto v=vertex(i);
            auto& idx=copy[corners.root(i)];
            if (idx==absent) {
                idx=v;
                if (used[v]) {
                    require(mesh.vertices.size()<vertex_limit,"cut exceeds mesh capacity");
                    idx=mesh.vertices.size();
                    mesh.vertices.push_back(source.vertices[v]);
                    result.parent.push_back(v);
                }
                used[v]=true;
            }
            mesh.faces[i/3][i%3]=idx;
        }
    }
    const auto after=topology(mesh);
    require(mesh.vertices.size()+m==after.edges.size()+1,"cut did not yield a disk");
    std::vector<Index> successor(mesh.vertices.size(),absent);
    for (Index i=0;i<3*m;++i) {
        if (across[i]!=absent && (disk || (corners.root(i)==corners.root(next(across[i])) &&
            corners.root(next(i))==corners.root(across[i])))) continue;
        auto& target=successor[mesh.faces[i/3][i%3]];
        require(target==absent,"ambiguous disk boundary");
        target=mesh.faces[i/3][next(i)%3];
    }
    const auto count=static_cast<Index>(std::count(after.boundary.begin(),after.boundary.end(),true));
    require(count>=3,"missing disk boundary");
    const auto first=static_cast<Index>(std::find(after.boundary.begin(),after.boundary.end(),true)-after.boundary.begin());
    Index v=first;
    do {
        require(v<successor.size() && result.boundary.size()<count,"invalid disk loop");
        result.boundary.push_back(v);
        v=successor[v];
    } while (v!=first);
    require(result.boundary.size()==count,"multiple boundary loops after cut");
    return result;
}

detail::ChartCheck detail::check_chart_details(const Mesh& mesh, bool enforce_distortion) {
    const auto edges = topology(mesh).edges.size();
    return {edges,validate_uv(mesh,mesh.uv,enforce_distortion).metric_pass};
}

bool check_chart(const Mesh& mesh, bool enforce_distortion) {
    return detail::check_chart_details(mesh,enforce_distortion).metric_pass;
}

Grid rasterize(const Mesh& mesh, std::size_t width, std::size_t height) {
    require(width > 1 && height > 1, "raster needs at least two rows and columns");
    topology(mesh);
    const auto box = validate_uv(mesh,mesh.uv);
    const UV span = box.span();
    return raster(mesh,box,width,height,std::max(span[0]/(width-1),span[1]/(height-1)));
}

static Grid pitched(const Mesh& mesh, double pitch, Array* rows) {
    require(std::isfinite(pitch) && pitch > 0, "invalid raster pitch");
    topology(mesh);
    const auto box = validate_uv(mesh,mesh.uv);
    const auto dim = [&](double extent) {
        const double cells = std::ceil(extent/pitch);
        require(cells >= 1 && cells < pixel_limit, "raster exceeds pixel limit");
        return static_cast<Index>(cells)+1;
    };
    return raster(mesh,box,dim(box.span()[0]),dim(box.span()[1]),pitch,rows);
}

Grid rasterize(const Mesh& mesh, double pitch) {
    return pitched(mesh,pitch,nullptr);
}

Grid rasterize_faces(const Mesh& mesh, double pitch, Array& face_rows) {
    return pitched(mesh,pitch,&face_rows);
}

} // namespace wf::flow
