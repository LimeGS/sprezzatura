#include "wf/slim_cpu.hpp"
#include "wf/mesh.hpp"
#include "chart_detail.hpp"
#include "slim_report.hpp"
#include "../../backends/cuda/slim/solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <numeric>

namespace wf::flow {
namespace {
using UV = std::array<double,2>;
using Chart = std::vector<UV>;
using Face = std::array<std::size_t,3>;
using Jacobian = std::array<double,4>;
constexpr double proximal = 1e-4;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

double cross(const UV& a, const UV& b) { return a[0]*b[1]-a[1]*b[0]; }
UV delta(const UV& a, const UV& b) { return {a[0]-b[0],a[1]-b[1]}; }

struct Symmetric {
    double xx{}, xy{}, yy{};
    UV multiply(double x, double y) const {
        return {xx*x+xy*y,xy*x+yy*y};
    }
    Symmetric inverse() const {
        const double det = xx*yy-xy*xy;
        require(det > 0 && std::isfinite(det), "singular SLIM block diagonal");
        return {yy/det,-xy/det,xx/det};
    }
    void add_scaled(const Symmetric& other, double scale) {
        xx += scale*other.xx;
        xy += scale*other.xy;
        yy += scale*other.yy;
    }
};

// Match the resident symmetric-Dirichlet weights near the identity.
double weight(double sigma) {
    if (std::abs(sigma-1) < 1e-8) return 1;
    const double r = 1/sigma;
    return std::clamp(1+r+r*r+r*r*r,1e-16,1e16);
}

struct Triangle {
    Face face;
    double area2;
    std::array<UV,3> gradient;
    Symmetric q;

    Triangle(const Mesh& mesh, Face f) : face(f) {
        Vec a{}, b{};
        for (int k = 0; k < 3; ++k) {
            a[k] = mesh.vertices[f[1]][k]-mesh.vertices[f[0]][k];
            b[k] = mesh.vertices[f[2]][k]-mesh.vertices[f[0]][k];
        }
        const double length = std::hypot(a[0],a[1],a[2]);
        area2 = std::hypot(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]);
        const double projection = std::inner_product(a.begin(),a.end(),b.begin(),0.)/length;
        gradient = {UV{-1/length,(projection-length)/area2},
                    UV{1/length,-projection/area2},UV{0,length/area2}};
        for (const auto& g : gradient)
            require(std::isfinite(g[0]) && std::isfinite(g[1]), "invalid SLIM geometry");
    }

    Jacobian jacobian(const Chart& x) const {
        // Express as edge differences to avoid loss under UV translation.
        const auto u = delta(x[face[1]],x[face[0]]), v = delta(x[face[2]],x[face[0]]);
        const auto [gx,gy] = gradient[1];
        return {gx*u[0],gy*u[0]+gradient[2][1]*v[0],
                gx*u[1],gy*u[1]+gradient[2][1]*v[1]};
    }

    void scatter(const Jacobian& j, Chart& result) const {
        const UV a = q.multiply(j[0],j[2]), b = q.multiply(j[1],j[3]);
        for (int k = 0; k < 3; ++k) {
            const auto [x,y] = gradient[k];
            for (int l = 0; l < 2; ++l)
                result[face[k]][l] += area2*(a[l]*x+b[l]*y);
        }
    }

    // Local step from the eigenvectors of J J^T and the closest rotation.
    // Solve for the displacement from the current chart. The proximal
    // term then appears only in the matrix, never on the right hand side.
    void local(const Chart& uv, Chart& rhs, std::vector<Symmetric>& diag) {
        const auto [a,b,c,d] = jacobian(uv);
        const double p = a*a+b*b, s = c*c+d*d, r = a*c+b*d;
        const double gap = std::hypot(p-s,2*r);
        const double major = std::sqrt((p+s+gap)/2), minor = (a*d-b*c)/major;
        require(std::isfinite(major) && std::isfinite(minor) && minor > 0, "singular SLIM seed");
        const double w1 = weight(major), w2 = weight(minor);
        const double mid = (w1+w2)/2, half = (w1-w2)/2;
        const double xx = gap > 0 ? (p-s)/gap : 1, xy = gap > 0 ? 2*r/gap : 0;
        q = {mid+half*xx,half*xy,mid-half*xx};
        const double n = std::hypot(a+d,c-b);
        const double co = (a+d)/n, si = (c-b)/n;
        scatter({co-a,-si-b,si-c,co-d},rhs);
        for (int k = 0; k < 3; ++k) {
            const auto [x,y] = gradient[k];
            diag[face[k]].add_scaled(q,area2*(x*x+y*y));
        }
    }
};

struct GeometryTerms {
    std::vector<Triangle> faces;
    double area = 0;

    explicit GeometryTerms(const Mesh& m) {
        faces.reserve(m.faces.size());
        for (Face f : m.faces) area += faces.emplace_back(m,f).area2/2;
        require(area > 0 && std::isfinite(area), "SLIM area outside representable range");
    }

    double energy(const Chart& current) const {
        long double sum = 0;
        for (const auto& face : faces) {
            const auto [a,b,c,d] = face.jacobian(current);
            const double det = a*d-b*c;
            if (!(det > 0 && std::isfinite(det))) return INFINITY;
            sum += face.area2*(a*a+b*b+c*c+d*d)*(1+1/(det*det));
        }
        return static_cast<double>(sum);
    }
};

double inner(const Chart& a, const Chart& b) {
    long double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        sum += a[i][0]*b[i][0]+a[i][1]*b[i][1];
    return static_cast<double>(sum);
}

// Find the first positive root of the signed double area on a linear step.
double limit(double a, double b, double c) {
    require(c > 0 && std::isfinite(c) && std::isfinite(a) && std::isfinite(b), "invalid SLIM step");
    const double scale = std::max({std::abs(a),std::abs(b),c});
    a /= scale;
    b /= scale;
    c /= scale;
    const double disc = b*b-4*a*c;
    if (disc < 0) return 1;
    const double q = -0.5*(b+std::copysign(std::sqrt(disc),b));
    double result = 1;
    if (a != 0 && q/a > 0) result = std::min(result,0.8*(q/a));
    if (q > 0) result = std::min(result,0.8*(c/q));
    return result;
}

class CPU {
    GeometryTerms& terms;
    std::size_t n;
    Chart& current;
    Chart rhs, step, candidate, product, residual, direction, z;
    std::vector<Symmetric> diag;

    std::size_t pin_a=n, pin_b=n;
    void apply(const Chart& x) {
        const double shift=pin_a==n ? proximal : 0;
        for (std::size_t i = 0; i < n; ++i) product[i] = {shift*x[i][0],shift*x[i][1]};
        for (const auto& tri : terms.faces) tri.scatter(tri.jacobian(x),product);
        if (pin_a<n) product[pin_a]=product[pin_b]=UV{};
    }

public:
    CPU(GeometryTerms& t, Chart& uv)
      : terms(t), n(uv.size()), current(uv), rhs(n), step(n), candidate(n), product(n),
        residual(n), direction(n), z(n), diag(n) {}

    double initial_energy() const { return terms.energy(current); }
    void assemble() {
        std::fill(rhs.begin(),rhs.end(),UV{});
        std::fill(diag.begin(),diag.end(),Symmetric{proximal,0,proximal});
        for (auto& tri : terms.faces) tri.local(current,rhs,diag);
        for (auto& block : diag) block = block.inverse();
    }
    void analyze() const {} // Matrix-free CPU backend has no symbolic factorization.
    void solve() {
        std::fill(step.begin(),step.end(),UV{});
        std::fill(direction.begin(),direction.end(),UV{});
        residual = rhs;
        const double initial = inner(rhs,rhs);
        require(std::isfinite(initial), "nonfinite SLIM RHS");
        if (initial == 0) return;
        const double target = initial*1e-22;
        double previous = 0;
        for (std::size_t k = 0; k < std::min<std::size_t>(8192,4*n+32); ++k) {
            for (std::size_t i = 0; i < n; ++i)
                z[i] = diag[i].multiply(residual[i][0],residual[i][1]);
            const double rz = inner(residual,z);
            require(rz > 0 && std::isfinite(rz), "invalid SLIM residual");
            const double beta = previous == 0 ? 0 : rz/previous;
            for (std::size_t i = 0; i < n; ++i)
                for (int j = 0; j < 2; ++j)
                    direction[i][j] = z[i][j]+beta*direction[i][j];
            apply(direction);
            const double curvature = inner(direction,product);
            require(curvature > 0 && std::isfinite(curvature), "invalid SLIM system curvature");
            const double alpha = rz/curvature;
            for (std::size_t i = 0; i < n; ++i)
                for (int j = 0; j < 2; ++j) {
                    step[i][j] += alpha*direction[i][j];
                    residual[i][j] -= alpha*product[i][j];
                }
            previous = rz;
            if (inner(residual,residual) <= target) {
                apply(step);
                for (std::size_t i = 0; i < n; ++i) residual[i] = delta(rhs[i],product[i]);
                if (inner(residual,residual) <= target) return;
                previous = 0;
            }
        }
        throw std::runtime_error("SLIM global solve iteration limit exceeded");
    }
    void arap_step(std::size_t a,std::size_t b) {
        pin_a=a;
        pin_b=b;
        std::fill(rhs.begin(),rhs.end(),UV{});
        std::fill(diag.begin(),diag.end(),Symmetric{});
        for (auto& tri : terms.faces) {
            const auto [u,v,w,t]=tri.jacobian(current);
            const double length=std::hypot(u+t,w-v);
            require(length>0 && std::isfinite(length),"singular ARAP rotation");
            const double c=(u+t)/length, s=(w-v)/length;
            tri.q={1,0,1};
            tri.scatter({c-u,-s-v,s-w,c-t},rhs);
            for (int k=0;k<3;++k) {
                const auto [x,y]=tri.gradient[k];
                diag[tri.face[k]].add_scaled(tri.q,tri.area2*(x*x+y*y));
            }
        }
        rhs[a]=rhs[b]=UV{};
        for (auto& block : diag) block=block.inverse();
        solve();
        for (std::size_t i=0;i<n;++i) if (i!=a && i!=b)
            for (int axis=0;axis<2;++axis) current[i][axis]+=step[i][axis];
    }
    double bound() const {
        double result = 1;
        for (const auto& tri : terms.faces) {
            const auto [i,j,k] = tri.face;
            const UV u = delta(current[j],current[i]), v = delta(current[k],current[i]);
            const UV du = delta(step[j],step[i]), dv = delta(step[k],step[i]);
            result = std::min(result,limit(cross(du,dv),cross(du,v)+cross(u,dv),cross(u,v)));
        }
        return result;
    }
    double trial(double t) {
        for (std::size_t i = 0; i < n; ++i)
            for (int j = 0; j < 2; ++j) candidate[i][j] = current[i][j] + t*step[i][j];
        return terms.energy(candidate);
    }
    void accept() { current.swap(candidate); }
    void finish() {
        UV low = current[0];
        for (const auto& p : current)
            for (int j = 0; j < 2; ++j) low[j] = std::min(p[j],low[j]);
        for (auto& p : current) p = delta(p,low);
    }
};

void device(const Path& path, Mesh& mesh, std::size_t edges, wf_slim_input_v1 in, wf_slim_output_v1& out) {
    std::error_code ec;
    require(path.is_absolute() &&
                std::filesystem::is_regular_file(std::filesystem::symlink_status(path, ec)) && !ec,
            "expected absolute path to a trusted cuDSS library");
    const auto resolved = std::filesystem::canonical(path, ec);
    require(!ec, "cannot resolve trusted cuDSS library");
    struct Closer { void operator()(void* h) const { dlclose(h); } };
    std::unique_ptr<void,Closer> handle(dlopen(resolved.c_str(),RTLD_NOW | RTLD_LOCAL));
    if (!handle) {
        const char* message = dlerror();
        throw std::runtime_error(message ? message : "cannot load cuDSS SLIM library");
    }
    const auto solve = reinterpret_cast<decltype(&wf_slim_solve_v1)>(dlsym(handle.get(),"wf_slim_solve_v1"));
    require(solve != nullptr, "cuDSS SLIM ABI missing");
    std::vector<double> xyz, seed, result(2*mesh.uv.size(),std::numeric_limits<double>::quiet_NaN());
    std::vector<int32_t> faces;
    xyz.reserve(3*mesh.vertices.size());
    seed.reserve(result.size());
    faces.reserve(3*mesh.faces.size());
    for (const auto& v : mesh.vertices) xyz.insert(xyz.end(),v.begin(),v.end());
    for (const auto& t : mesh.uv) seed.insert(seed.end(),t.begin(),t.end());
    for (const auto& f : mesh.faces) for (auto i : f) faces.push_back(static_cast<int32_t>(i));
    in.xyz = xyz.data();
    in.xyz_count = xyz.size();
    in.faces = faces.data();
    in.face_index_count = faces.size();
    in.seed = seed.data();
    in.seed_count = seed.size();
    out.uv = result.data();
    out.uv_capacity = result.size();
    char error[1024]{};
    double* history = out.history;
    if (solve(&in,&out,error,sizeof(error))) {
        error[sizeof(error)-1] = 0;
        throw std::runtime_error(std::string("cuDSS SLIM failed: ")+error);
    }
    require(out.struct_size == sizeof(out) && out.uv == result.data() && out.history == history &&
            out.history_capacity == std::size_t(in.max_iterations)+1,
            "incomplete cuDSS SLIM report");
    slim::check_report(out,mesh.vertices.size(),mesh.faces.size(),edges,in.max_iterations);
    for (std::size_t i = 0; i < mesh.uv.size(); ++i) mesh.uv[i] = {result[2*i],result[2*i+1]};
}

SlimReport refine(Mesh& mesh, std::size_t iterations, double rtol, const Path* library) {
    require(iterations > 0 && iterations <= 10'000 && rtol >= 0 && rtol < 1 &&
            std::isfinite(rtol), "invalid SLIM iteration budget or relative tolerance");
    const auto chart = detail::check_chart_details(mesh,false);
    GeometryTerms terms(mesh);
    Mesh output = mesh;
    SlimReport report;
    report.history.resize(iterations+1);
    wf_slim_input_v1 in{};
    in.struct_size = sizeof(in);
    in.max_iterations = static_cast<int>(iterations);
    in.tolerance = rtol;
    in.timeout_s = 3600;
    wf_slim_output_v1 out{};
    out.struct_size = sizeof(out);
    out.history = report.history.data();
    out.history_capacity = report.history.size();
    if (library) {
        device(*library,output,chart.edges,in,out);
    } else {
        wf::slim_probe::Mesh problem{};
        problem.total_area = terms.area;
        CPU backend(terms,output.uv);
        wf::slim_probe::iterate(in,problem,out,wf::slim_probe::Clock::now(),backend);
    }
    require(out.iterations > 0 && out.iterations <= in.max_iterations &&
            (out.converged == 0 || out.converged == 1) && out.clipped <= std::size_t(out.iterations) &&
            out.backtracks <= 12*std::size_t(out.iterations), "invalid SLIM iteration report");
    report.iterations = static_cast<std::size_t>(out.iterations);
    report.history.resize(report.iterations+1);
    report.initial_energy = report.history.front();
    report.final_energy = report.history.back();
    report.accepted = out.accepted;
    report.clipped = out.clipped;
    report.backtracks = out.backtracks;
    report.converged = out.converged != 0;
    std::size_t decreases = 0;
    bool early = false;
    for (std::size_t i = 1; i <= report.iterations; ++i) {
        const double a = report.history[i-1], b = report.history[i];
        require(!early && a >= b && b > 0 && std::isfinite(a), "invalid SLIM energy history");
        decreases += a > b;
        early = i >= 2 && (a-b)/a < rtol;
    }
    require(decreases == report.accepted && early == report.converged &&
            (early || report.iterations == iterations), "inconsistent SLIM stopping history");
    auto verify = [&](const Chart& uv, double recorded) {
        const double actual = terms.energy(uv)/terms.area;
        require(std::isfinite(actual) && std::abs(actual-recorded) <= 1e-10*recorded,
                "inconsistent SLIM UV energy");
    };
    verify(mesh.uv,report.initial_energy);
    verify(output.uv,report.final_energy);
    report.metric_pass = check_chart(output,false);
    mesh.uv.swap(output.uv);
    return report;
}
} // namespace

void slim::check_report(const wf_slim_output_v1& out, std::size_t n, std::size_t nf,
                        std::size_t edges, int max_iterations) {
    require(out.iterations > 0 && out.iterations <= max_iterations && out.analyses == 1 &&
            out.trace == nullptr && out.trace_capacity == 0, "invalid resident cuDSS SLIM solve");
    const auto steps = static_cast<std::uint64_t>(out.iterations);
    // Accepted steps reject at most 11 trials. Every other step exhausts all 12.
    require(out.factorizations == steps && out.accepted <= steps &&
            out.backtracks >= 12*(steps-out.accepted) && out.backtracks <= 12*steps-out.accepted,
            "inconsistent cuDSS SLIM trial counts");

    // Upper CSR has three scalar entries per diagonal 2x2 block and four per
    // distinct mesh edge. Derive this from the validated seed, not the plugin.
    const std::uint64_t nnz = 3*n + 4*edges;
    require(out.nnz > 0 && static_cast<std::uint64_t>(out.nnz) == nnz, "invalid cuDSS SLIM sparsity");
    // Match the resident buffers in step.cpp. Read one initial objective, a
    // bound per step, one objective per trial and the final UVs. No trace.
    const auto upload = 4*(27*nf + 5*n + 3*nnz + 3) + 8*(2*n + 7*nf);
    const auto arrays = upload + 8*(9*nf + nnz + 6*n + 2*((nf+255)/256));
    const auto download = 8*(1 + steps + out.accepted + out.backtracks + 2*n);
    require(out.upload_bytes == upload && out.array_bytes == arrays && out.download_bytes == download,
            "inconsistent cuDSS SLIM buffers or transfers");
    for (double t : {out.host_setup_s,out.compile_s,out.setup_s,out.assembly_s,out.factor_s,
                     out.search_s,out.iteration_s,out.seconds})
        require(std::isfinite(t) && t >= 0, "invalid cuDSS SLIM timing");
    require(out.host_setup_s <= out.setup_s && out.compile_s > 0 && out.compile_s <= out.setup_s &&
            out.setup_s <= out.seconds && out.iteration_s > 0 && out.iteration_s <= out.seconds &&
            out.assembly_s <= out.iteration_s && out.factor_s <= out.iteration_s &&
            out.search_s <= out.iteration_s, "inconsistent cuDSS SLIM timing");

    // Translation leaves the energy unchanged, so verify both minima directly.
    require(out.uv && out.uv_capacity == 2*n && n > 0, "invalid cuDSS SLIM output size");
    for (std::size_t axis : {0,1}) {
        double low = out.uv[axis];
        for (std::size_t i = axis; i < 2*n; i += 2) {
            require(std::isfinite(out.uv[i]), "nonfinite cuDSS SLIM coordinate");
            low = std::min(low,out.uv[i]);
        }
        require(low == 0, "untranslated cuDSS SLIM output");
    }
}

// Solve the element ARAP global step with both pinned displacements
// eliminated. Each local matrix is the closest proper 2D rotation.
std::array<std::size_t,2> refine_arap(Mesh& mesh,std::span<const std::size_t> boundary) {
    check_chart(mesh,false);
    require(boundary.size()>=3,"ARAP requires a disk boundary");
    for (auto i:boundary) require(i<mesh.uv.size(),"invalid ARAP boundary");
    const auto& uv=mesh.uv;
    const auto left=*std::min_element(boundary.begin(),boundary.end(),[&](auto i,auto j) {
        return uv[i]==uv[j] ? i<j : uv[i]<uv[j];
    });
    const auto distance=[&](auto i) {
        const auto d=delta(uv[i],uv[left]);
        return d[0]*d[0]+d[1]*d[1];
    };
    const auto far=*std::max_element(boundary.begin(),boundary.end(),[&](auto i,auto j) {
        return distance(i)==distance(j) ? i>j : distance(i)<distance(j);
    });
    require(far!=left && std::isfinite(distance(far)),"invalid ARAP pins");
    GeometryTerms terms(mesh);
    Chart current=uv;
    CPU backend(terms,current);
    for (int k=0;k<20;++k) backend.arap_step(left,far);
    require(current[left]==uv[left] && current[far]==uv[far],"ARAP pins changed");
    mesh.uv.swap(current);
    try { check_chart(mesh,false); }
    catch (...) { mesh.uv.swap(current); throw; }
    return {left,far};
}

SlimReport refine_slim(Mesh& mesh, std::size_t iterations, double rtol) {
    return refine(mesh,iterations,rtol,nullptr);
}

SlimReport refine_cudss(Mesh& mesh, std::size_t iterations, double rtol, const Path& absolute_library) {
    return refine(mesh,iterations,rtol,&absolute_library);
}
} // namespace wf::flow
