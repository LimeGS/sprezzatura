// SPDX-License-Identifier: Apache-2.0
#include "qual_pages.hpp"
#include "qual_storage.hpp"
#include "wf/grid.hpp"
#include "arrays_detail.hpp"

#include <iterator>
#include <mutex>
#include <algorithm>
#include <cmath>
#include <dlfcn.h>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>

// The kernel's dense Source descriptor has internal linkage. Keep its single
// definition here, independent of the optional standalone wf_qual plugin.
#include "../../../components/cli/src/winding_field/native/qual_spline.cpp"
#include "qual_sheet.hpp"

namespace wf::flow {

bool qual_grid_supported(Shape shape, int downsample) noexcept {
    if (downsample != 2 && downsample != 4) return false;
    std::size_t remaining = 256u * 256 * 256;
    for (const auto n : shape) {
        if (n < std::size_t(2*downsample) || n > remaining) return false;
        remaining /= n;
    }
    return true;
}

bool disk::qual_supported(Shape shape, int factor) noexcept {
    if (factor!=2 && factor!=4) return false;
    // The pinned kernels address each axis through a signed coordinate,
    // and the tracer indexes three coverage channels using signed offsets.
    std::size_t budget=std::numeric_limits<int>::max()/3;
    for (auto n:shape) {
        if (n>16'777'216 || n/std::size_t(factor)<2 || n/std::size_t(factor)>budget) return false;
        budget/=n/std::size_t(factor);
    }
    return true;
}

namespace {

using Dims = std::array<int,3>;
constexpr int max_path = 2 * half_limit + 1;
constexpr std::size_t max_pairs = 1u << 20;

int volume(const Dims& shape) {
    return shape[0] * shape[1] * shape[2];
}

// Resident maps, acquisition tiles and pooled lattices fit signed offsets.
int index(const Dims& shape, int z, int y, int x) {
    return (z*shape[1]+y)*shape[2]+x;
}

template<class Visit>
void blocks(const Dims& shape, int edge, Visit visit) {
    for (int z = 0; z < shape[0]; z += edge)
        for (int y = 0; y < shape[1]; y += edge)
            for (int x = 0; x < shape[2]; x += edge) {
                const Dims lo{z,y,x};
                Dims size;
                for (int i = 0; i < 3; ++i) size[i] = std::min(edge, shape[i]-lo[i]);
                visit(lo, size);
            }
}

template<class T>
void copy_box(const T* src, const Dims& from, const Dims& begin,
              T* dst, const Dims& to, const Dims& start, const Dims& size) {
    for (int z = 0; z < size[0]; ++z)
        for (int y = 0; y < size[1]; ++y)
            std::copy_n(src + index(from, begin[0]+z, begin[1]+y, begin[2]), size[2],
                        dst + index(to, start[0]+z, start[1]+y, start[2]));
}

void check(int status, const char* stage) {
    if (status == exhausted) throw std::bad_alloc();
    if (status != ok)
        throw std::runtime_error("Qual " + std::string(stage) + " failed with status " +
                                 std::to_string(status));
}

// Use the same symmetric divide-and-conquer routine as the reference. Basis
// choices for repeated eigenvalues can change the quantized direction.
class Axes {
    using Solve = void (*)(const char*, const char*, const int*, double*, const int*,
                           double*, double*, const int*, int*, const int*, int*,
                           std::size_t, std::size_t);
    void* library = nullptr;
    Solve solve = nullptr;

public:
    Axes() {
#ifdef __APPLE__
        library = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",
                         RTLD_LOCAL | RTLD_NOW);
#else
        library = dlopen("liblapack.so.3", RTLD_LOCAL | RTLD_NOW);
#endif
        if (library) solve = reinterpret_cast<Solve>(dlsym(library, "dsyevd_"));
        if (solve) {
            int n[2]{1, 0}, lwork[2]{-1, -1}, liwork[2]{-1, -1};
            int iwork[2]{0, 0x5A5A5A5A}, info[2]{0x12345678, 0x5A5A5A5A};
            double a[1]{1.0}, w[1]{0.0}, work[2]{0.0, 0.0};
            solve("V", "L", n, a, n, w, work, lwork, iwork, liwork, info, 1, 1);
            if (info[0] != 0 || info[1] != 0x5A5A5A5A || iwork[0] < 1 || iwork[1] != 0x5A5A5A5A ||
                !(work[0] >= 1.0))
                solve = nullptr;
        }
        if (!solve) {
            if (library) dlclose(library);
            throw std::runtime_error("Qual axes require LP64 LAPACK dsyevd_ (liblapack.so.3 or Accelerate)");
        }
    }
    ~Axes() { dlclose(library); }
    Axes(const Axes&) = delete;
    Axes& operator=(const Axes&) = delete;

    void direction(const float* tensor, U8& nx, U8& ny) const {
        // A is symmetric. The first three outputs form the smallest
        // eigenvector in Fortran column-major storage, ordered Z,Y,X.
        double a[9], eigenvalues[3], work[64];
        int iwork[32], info = 0;
        constexpr int n = 3, lwork = 64, liwork = 32;
        std::copy_n(tensor, 9, a);
        solve("V", "L", &n, a, &n, eigenvalues, work, &lwork, iwork, &liwork, &info, 1, 1);
        if (info) throw std::runtime_error("Qual tensor eigendecomposition failed");
        const float sign = float(a[0]) < 0 ? -1.f : 1.f;
        const auto encode = [sign](double x) {
            return static_cast<U8>(std::clamp(std::nearbyint(float(x)*sign*127.f+128.f), 1.f, 255.f));
        };
        nx = encode(a[2]);
        ny = encode(a[1]);
    }
};

// Each acquisition tile owns both probability channels and the observation
// mask. The separate support mask, when present, controls tracing only.
class Acquisition {
    static constexpr int edge = 32;
    struct Tile {
        Dims start{-1,-1,-1}, size{};
        std::vector<float> values;
        std::vector<U8> observed;
    };
    const Path& path;
    bool last;
    bool scaled=false;
    ArrayReader observed;
    std::optional<ArrayReader> support;
    // Neighbouring tiles never alias the same slot at a trilinear corner.
    std::array<Tile,8> cache;

    Tile& tile(Dims start) {
        auto& t=cache[4*(start[0]/edge%2)+2*(start[1]/edge%2)+start[2]/edge%2];
        if (t.start==start) return t;
        Shape lo,hi;
        for (int d=0;d<3;++d) {
            t.size[d]=std::min(edge,shape[d]-start[d]);
            lo[d]=start[d];
            hi[d]=lo[d]+t.size[d];
        }
        auto mask=observed.crop(lo,hi);
        const int n=volume(t.size);
        t.observed.resize(n);
        for (int i=0;i<n;++i) {
            const auto x=mask.data[i];
            if (x!=0 && x!=1) throw std::invalid_argument("nonbinary observed mask");
            t.observed[i]=x!=0;
        }
        if (support) {
            mask=support->crop(lo,hi);
            if (!mask.dtype.ends_with("b1")) throw std::invalid_argument("expected boolean Qual support");
        }
        arrays::Dims lower(lo.begin(),lo.end()),upper(hi.begin(),hi.end());
        lower.insert(last?lower.end():lower.begin(),0);
        upper.insert(last?upper.end():upper.begin(),2);
        const auto probabilities=load_crop(path,lower,upper);
        t.values.resize(2*n);
        for (int i=0;i<n;++i) for (int c=0;c<2;++c) {
            const double x=probabilities.data[last ? 2*i+c : i+n*c];
            if (!(x>=0 && x<=1)) throw std::invalid_argument("invalid Qual probability");
            t.values[i+n*c]=mask.data[i]?float(x):0.f;
            if (scaled) t.values[i+n*c]*=255.f;
        }
        t.start=start;
        return t;
    }

    // The pinned sampler passes no context. Bind each callback only for
    // one synchronous invocation. Preserve read failures across its C ABI.
    struct Request {
        Acquisition& source;
        int channel;
        std::exception_ptr error;
    };
    inline static thread_local Request* current=nullptr;
    static const void* load(int z,int y,int x) noexcept {
        try {
            auto& t=current->source.tile({z,y,x});
            return t.values.data()+current->channel*volume(t.size);
        } catch (...) {
            current->error=std::current_exception();
            return nullptr;
        }
    }
public:
    Dims shape;
    Acquisition(const Path& channels,bool trailing,const Path& mask,
                const Path& valid,Shape dims)
        :path(channels),last(trailing),observed(mask) {
        arrays::Dims axes(dims.begin(),dims.end());
        if (observed.shape()!=axes) throw std::invalid_argument("observation shape mismatch");
        if (!valid.empty()) {
            support.emplace(valid);
            if (support->shape()!=axes) throw std::invalid_argument("Qual support shape mismatch");
        }
        axes.insert(last ? axes.end() : axes.begin(),2);
        if (array_shape(channels)!=axes) throw std::invalid_argument("Qual map shape mismatch");
        for (int d=0;d<3;++d) shape[d]=static_cast<int>(dims[d]);
    }

    template<class Store> void pool(int factor,Store store) {
        blocks(shape,edge,[&](Dims start,Dims size){
            auto& t=tile(start);  // Check the incomplete upper fringe too.
            Dims dest,extent,complete;
            for (int d=0;d<3;++d) {
                dest[d]=start[d]/factor;
                extent[d]=size[d]/factor;
                complete[d]=extent[d]*factor;
                if (!complete[d]) return;
            }
            std::vector<float> raw(2*volume(complete));
            std::vector<U8> output(2*volume(extent));
            for (int c=0;c<2;++c)
                copy_box(t.values.data()+c*volume(size),size,{},
                         raw.data()+c*volume(complete),complete,{},complete);
            check(wf_qual_pool(complete.data(),raw.data(),factor,output.data()),"pooling");
            store(dest,extent,output.data());
        });
        // Family validation samples float32 values scaled by 255. Transform
        // only on subsequent loads so pooling always sees probabilities.
        for (auto& t:cache) t.start={-1,-1,-1};
        scaled=true;
    }

    void sample(int channel,const double* points,int n,float* out) {
        Request request{*this,channel,{}};
        auto* previous=current;
        current=&request;
        const ::Source source{nullptr,load,edge};
        const auto status=wf_qual_sample(shape.data(),&source,4,points,n,out);
        current=previous;
        if (request.error) std::rethrow_exception(request.error);
        check(status,"acquisition sampling");
    }

    bool covers(const Stencil& stencil) {
        for (const auto& term:stencil) if (term.coefficient) {
            const auto i=term.index;
            const Dims p{int(i/shape[2]/shape[1]),int(i/shape[2]%shape[1]),int(i%shape[2])};
            const Dims start{p[0]/edge*edge,p[1]/edge*edge,p[2]/edge*edge};
            const auto& t=tile(start);
            if (!t.observed[index(t.size,p[0]-start[0],p[1]-start[1],p[2]-start[2])]) return false;
        }
        return true;
    }
};

// Give each sampler its own backing channel. The imported ABI keeps a
// pointer only until the next callback for that channel. Coverage views
// are distinct, so retain each returned coverage page separately.
struct Lattice {
    using Bytes=disk::qual::Pages<U8>;
    const Path& dir;
    Dims shape;
    Bytes v,h,nx,ny,presence;
    disk::qual::Pages<U16> central;
    disk::qual::Pages<U8,3> covered;
    std::array<std::vector<U8>,3> views;
    std::exception_ptr error;
    inline static thread_local Lattice* active=nullptr;

    Lattice(const Path& folder,Dims dims)
        :dir(folder),shape(dims),v(dir,dims),h(dir,dims),nx(dir,dims),ny(dir,dims),
         presence(dir,dims),central(dir,dims),covered(dir,dims) {}

    struct Bind {
        Lattice* previous=active;
        explicit Bind(Lattice& grid) { active=&grid; }
        ~Bind() { active=previous; }
    };
    template<int k> static const void* load(int z,int y,int x) noexcept {
        auto& g=*active;
        const Dims lo{z,y,x};
        try {
            if constexpr (k==0) return g.central.tile(lo);
            else if constexpr (k==1) return g.presence.tile(lo);
            else if constexpr (k==2) return g.nx.tile(lo);
            else if constexpr (k==3) return g.ny.tile(lo);
            else if constexpr (k==7) return g.v.tile(lo);
            else if constexpr (k==8) return g.h.tile(lo);
            else {
                const auto cells=volume(disk::qual::extent(g.shape,lo));
                const auto* data=g.covered.tile(lo)+(k-4)*cells;
                g.views[k-4].assign(data,data+cells);
                return g.views[k-4].data();
            }
        } catch (...) {
            g.error=std::current_exception();
            return nullptr;
        }
    }
    template<int k> static constexpr ::Source source() {
        return {nullptr,load<k>,disk::qual::edge};
    }
    void verify() const {
        if (error) std::rethrow_exception(error);
    }
    void acquire(Acquisition& input,int factor) {
        input.pool(factor,[&](Dims pos,Dims n,const U8* output){
            Dims lo{},offset{};
            for (int d=0;d<3;++d) {
                lo[d]=pos[d]/disk::qual::edge*disk::qual::edge;
                offset[d]=pos[d]-lo[d];
            }
            // Acquisition edge 32 divided by 2 or 4 divides the page edge.
            const auto size=disk::qual::extent(shape,lo);
            copy_box(output,n,{},v.tile(lo,true),size,offset,n);
            copy_box(output+volume(n),n,{},h.tile(lo,true),size,offset,n);
        });
    }
    void sample(int channel,const double* points,int n,float* out) {
        const auto src=channel ? source<8>() : source<7>();
        auto status=wf_qual_sample(shape.data(),&src,1,points,n,out);
        verify();
        check(status,"pooled sampling");
    }
};

struct Fields {
    std::optional<Lattice> pages;
    std::optional<sheet::Normals> normals;
    Acquisition* disk_input=nullptr;
    Dims native{}, shape{};
    int factor, cells;
    std::size_t workers = 1; // resident lattices only
    std::vector<float> full;
    std::vector<U8> pooled, nx, ny;
    std::array<const U8*,2> acquired{}; // borrowed uint8 acquisition maps of a streamed block

    Fields(Acquisition& source, int downsample,const Path& dir)
        : disk_input(&source), native(source.shape), factor(downsample) {
        for (int i=0;i<3;++i) shape[i]=native[i]/factor;
        cells=volume(shape);
        pages.emplace(dir,shape);
        pages->acquire(source,factor);
        tensor_blocks(disk::qual::edge);
    }

    // Streamed blocks arrive on the tracing lattice. The optional uint8
    // acquisition maps (scaled to 255, as valid() scales `full`) stay with
    // the caller. Without them valid() checks the family on this lattice only.
    Fields(const U8* vertical, const U8* horizontal, Shape lattice, int downsample, std::size_t lanes,
           const U8* source_vertical = nullptr, const U8* source_horizontal = nullptr)
        : factor(downsample), workers(lanes), acquired{source_vertical, source_horizontal} {
        if (bool(source_vertical) != bool(source_horizontal))
            throw std::invalid_argument("supply both acquisition maps or none");
        Shape source;
        for (int i = 0; i < 3; ++i) source[i] = lattice[i]*std::size_t(factor);
        if (!vertical || !horizontal || !disk::qual_supported(source, factor))
            throw std::invalid_argument("invalid or oversized Qual tracing lattice");
        for (int i = 0; i < 3; ++i) {
            shape[i] = int(lattice[i]);
            native[i] = shape[i]*factor;
        }
        cells = volume(shape);
        pooled.resize(2*std::size_t(cells));
        std::copy_n(vertical, cells, pooled.begin());
        std::copy_n(horizontal, cells, pooled.begin()+cells);
        nx.assign(cells, 128);
        ny.assign(cells, 128);
        tensor_blocks();
    }

    Fields(const Array& input, int downsample, std::size_t lanes = 1)
        : factor(downsample), workers(lanes) {
        if (input.shape.size() != 4 || input.shape[0] != 2 ||
            !qual_grid_supported({input.shape[1],input.shape[2],input.shape[3]}, factor))
            throw std::invalid_argument("invalid or oversized Qual probability grid or pooling factor");
        Dims cropped;
        for (int i = 0; i < 3; ++i) {
            const auto n = input.shape[1+i];
            native[i] = int(n);
            shape[i] = native[i]/factor;
            cropped[i] = shape[i]*factor;
        }
        if (input.data.size() != 2*std::size_t(volume(native)))
            throw std::invalid_argument("Qual probability data size mismatch");
        full.resize(input.data.size());
        sheet::ranges(workers, full.size(), [&](std::size_t first, std::size_t last, std::size_t) {
            for (std::size_t i = first; i < last; ++i) {
                const double x = input.data[i];
                if (!(x >= 0 && x <= 1))
                    throw std::invalid_argument("Qual probabilities must be in [0,1]");
                full[i] = float(x);
            }
        });
        cells = volume(shape);
        pooled.resize(2*cells);
        if (*std::max_element(cropped.begin(), cropped.end()) > 256) {
            pool_blocks();
        } else if (cropped == native) {
            check(wf_qual_pool(native.data(), full.data(), factor, pooled.data()), "pooling");
        } else {
            // Only complete pooling cells contribute. Keep the upper fringe
            // in the original array for validation on the acquisition grid.
            std::vector<float> block;
            block.reserve(2*volume(cropped));
            for (int channel = 0; channel < 2; ++channel)
                for (int z = 0; z < cropped[0]; ++z)
                    for (int y = 0; y < cropped[1]; ++y) {
                        const auto row = full.begin() + channel*volume(native)
                                       + (z*native[1]+y)*native[2];
                        block.insert(block.end(), row, row+cropped[2]);
                    }
            check(wf_qual_pool(cropped.data(), block.data(), factor, pooled.data()), "pooling");
        }
        sheet::ranges(workers, full.size(), [&](std::size_t first, std::size_t last, std::size_t) {
            for (std::size_t i = first; i < last; ++i) full[i] *= 255.f;
        });
        nx.assign(cells, 128);
        ny.assign(cells, 128);
        if (*std::max_element(shape.begin(), shape.end()) > 128) {
            tensor_blocks();
            return;
        }
        // The two families write disjoint cells.
        sheet::each(workers, 2, [&](std::size_t family, std::size_t) {
            std::vector<int> ids;
            for (int i = 0; i < cells; ++i) {
                const int v = pooled[i], h = pooled[i+cells];
                if (v+h >= 40 && (h > v) == bool(family)) ids.push_back(i);
            }
            if (ids.empty()) return;
            const Axes axes;
            std::vector<float> tensors(9*ids.size());
            check(wf_qual_tensors(shape.data(), pooled.data()+family*cells, ids.data(),
                                  int(ids.size()), tensors.data()), "structure tensor");
            for (std::size_t k = 0; k < ids.size(); ++k)
                axes.direction(tensors.data()+9*k, nx[ids[k]], ny[ids[k]]);
        });
    }

    // Resident lattices only. The disk path keeps no pooled copy to smooth.
    void lock(const SheetLock& options) {
        if (pages) throw std::invalid_argument("the sheet lock requires a resident Qual grid");
        normals = sheet::normals(pooled.data(), pooled.data()+cells, nx.data(), ny.data(), shape,
                                 options, [](U8 x, U8 y) {
                                     const D t = decode(x, y);
                                     return std::array<double,3>{t.x, t.y, t.z};
                                 }, workers);
    }

    void pool_blocks() {
        // Partition in pooled coordinates so every source cell is complete.
        // The native high fringe is still available to validation below.
        blocks(shape, 128/factor, [&](const Dims& lo, const Dims& size) {
            Dims start, extent;
            for (int i = 0; i < 3; ++i) {
                start[i] = lo[i]*factor;
                extent[i] = size[i]*factor;
            }
            std::vector<float> raw(2*volume(extent));
            std::vector<U8> output(2*volume(size));
            for (int c = 0; c < 2; ++c)
                copy_box(full.data()+c*volume(native), native, start,
                         raw.data()+c*volume(extent), extent, {}, extent);
            check(wf_qual_pool(extent.data(), raw.data(), factor, output.data()), "pooling");
            for (int c = 0; c < 2; ++c)
                copy_box(output.data()+c*volume(size), size, {},
                         pooled.data()+c*cells, shape, lo, size);
        });
    }

    void tensor_blocks(int edge=96) {
        // The reference uses 16 pooled halo cells. The exact support is
        // 4 (preblur) + 1 (derivative) + 6 (tensor blur). Only actual grid
        // faces can contribute reflected values to an owned tensor.
        constexpr int halo = 16;
        static_assert(halo >= int(pre_blur.size()-1) + 1 + int(tensor_blur.size()-1));
        std::optional<Axes> axes;
        std::once_flag loaded;
        const auto family_block = [&](const Dims& lo, const Dims& size, int family, U8* axis_x,
                                      U8* axis_y, const U8* vertical, const U8* horizontal) {
            Dims start, extent;
            for (int i = 0; i < 3; ++i) {
                start[i] = std::max(0,lo[i]-halo);
                extent[i] = std::min(shape[i],lo[i]+size[i]+halo)-start[i];
            }
            std::vector<int> ids, global;
            for (int z = lo[0]; z < lo[0]+size[0]; ++z)
                for (int y = lo[1]; y < lo[1]+size[1]; ++y)
                    for (int x = lo[2]; x < lo[2]+size[2]; ++x) {
                        const int i=pages ? index(size,z-lo[0],y-lo[1],x-lo[2]) : index(shape,z,y,x);
                        const int v=vertical[i], h=horizontal[i];
                        if (v+h < 40 || (h > v) != family) continue;
                        ids.push_back(index(extent,z-start[0],y-start[1],x-start[2]));
                        global.push_back(i);
                    }
            if (ids.empty()) return;
            std::call_once(loaded, [&] { axes.emplace(); });
            std::vector<U8> block(volume(extent));
            if (pages) {
                (family ? pages->h : pages->v).visit(start,extent,[&](const U8* data,
                        Dims n,Dims from,Dims to,Dims span){
                    copy_box(data,n,from,block.data(),extent,to,span);
                });
            } else copy_box(pooled.data()+family*cells, shape, start, block.data(), extent, {}, extent);
            std::vector<float> tensors(9*ids.size());
            check(wf_qual_tensors(extent.data(), block.data(), ids.data(), int(ids.size()),
                                  tensors.data()), "structure tensor");
            for (std::size_t k = 0; k < ids.size(); ++k)
                axes->direction(tensors.data()+9*k, axis_x[global[k]], axis_y[global[k]]);
        };
        if (pages || workers <= 1) {
            blocks(shape, edge, [&](const Dims& lo, const Dims& size) {
                U8* axis_x=pages ? pages->nx.tile(lo,true) : nx.data();
                U8* axis_y=pages ? pages->ny.tile(lo,true) : ny.data();
                if (pages) {
                    std::fill_n(axis_x,volume(size),128);
                    std::fill_n(axis_y,volume(size),128);
                }
                const auto* vertical=pages ? pages->v.tile(lo) : pooled.data();
                const auto* horizontal=pages ? pages->h.tile(lo) : pooled.data()+cells;
                for (int family = 0; family < 2; ++family)
                    family_block(lo, size, family, axis_x, axis_y, vertical, horizontal);
            });
            return;
        }
        // Resident blocks and families write disjoint cells.
        std::vector<std::array<Dims,2>> list;
        blocks(shape, edge, [&](const Dims& lo, const Dims& size) { list.push_back({lo, size}); });
        sheet::each(workers, 2*list.size(), [&](std::size_t k, std::size_t) {
            family_block(list[k/2][0], list[k/2][1], int(k%2), nx.data(), ny.data(), pooled.data(),
                         pooled.data()+cells);
        });
    }

    // Sample each raw or fitted segment at intervals <= .25 tracing voxels
    // including both endpoints, on the pooled and original lattices.
    bool valid(const float* p, int family) {
        const F a = point(p), delta = point(p+3)-a;
        const int n = std::max(1, int(std::ceil(delta.length()/.25f)));
        std::vector<double> points(3*(n+1));
        for (int i = 0; i <= n; ++i) {
            const F q = a + delta * float(double(i)/n);
            points[3*i] = q.x;
            points[3*i+1] = q.y;
            points[3*i+2] = q.z;
        }
        std::vector<float> v(n+1), h(n+1);
        for (int level = 0; level <= 1; ++level) {
            if (level && full.empty() && !disk_input && !acquired[0]) break;
            const Dims& dims = level ? native : shape;
            if (level)
                for (auto& x : points) x = float(x)*factor + (factor-1)*.5f;
            for (int f = 0; f < 2; ++f) {
                if (!level && pages) {
                    pages->sample(f,points.data(),n+1,f ? h.data() : v.data());
                    continue;
                }
                if (level && disk_input) {
                    disk_input->sample(f,points.data(),n+1,f ? h.data() : v.data());
                    continue;
                }
                const bool bytes = !level || acquired[0];
                const void* data = !level ? static_cast<const void*>(pooled.data()+f*cells)
                                 : acquired[0] ? static_cast<const void*>(acquired[f])
                                 : static_cast<const void*>(full.data()+f*volume(native));
                const ::Source source{data, nullptr, 0};
                check(wf_qual_sample(dims.data(), &source, bytes ? 1 : 4, points.data(), n+1,
                                     f ? h.data() : v.data()), "family validation");
            }
            for (int i = 0; i <= n; ++i)
                if ((family ? h[i] : v[i]) + 1e-4f < (family ? v[i] : h[i])) return false;
        }
        return true;
    }
};

struct Pairs {
    Geometry map_grid;
    PhysicalGrid grid;
    Vec upper;
    double weight, step;
    QualResult result;
    Acquisition* disk_input=nullptr;
    const disk::QualSink* emit=nullptr;

    // Curves only. No field grid receives rows.
    explicit Pairs(const Geometry& source)
        : map_grid(source), grid{Shape{2,2,2}, source.origin, source.spacing}, upper{}, weight(0),
          step(1) {}

    Pairs(const Geometry& source, Shape shape, const Geometry& field, double w,
          const std::vector<std::size_t>& dims, Acquisition* source_tiles=nullptr,
          const disk::QualSink* sink=nullptr)
        : map_grid(source), grid{shape, field.origin, field.spacing}, weight(w),
          step(*std::min_element(field.spacing.begin(), field.spacing.end())),
          disk_input(source_tiles), emit(sink) {
        if (!std::isfinite(w) || w < 0)
            throw std::invalid_argument("Qual weight must be finite and nonnegative");
        if (dims.size() != 4)
            throw std::invalid_argument("Qual requires [2,Z,Y,X] probabilities");
        std::size_t nodes = 1;
        for (int i = 0; i < 3; ++i) {
            const auto n = shape[2-i];
            if (n < 2 || n > (emit ? (std::size_t{1}<<53) : arrays::resident_values()/3) / nodes)
                throw std::invalid_argument("invalid or oversized Qual field grid");
            nodes *= n;
            const auto endpoint = [i](const Geometry& geo, std::size_t extent) {
                const double lo = geo.origin[i], h = geo.spacing[i];
                const double hi = lo + (double(extent)-1)*h;
                if (!(h > 0) || !std::isfinite(lo) || !std::isfinite(hi) ||
                    lo+h == lo || hi-h == hi)
                    throw std::invalid_argument("invalid or unresolved Qual physical grid");
                return hi;
            };
            endpoint(source, dims[3-i]);
            upper[i] = endpoint(field, n);
            const double offset = field.origin[i] - source.origin[i];
            const double first = offset / source.spacing[i];
            const double last = (offset + (n-1)*field.spacing[i]) / source.spacing[i];
            if (!(first >= -1e-8 && last <= double(dims[3-i])-1+1e-8))
                throw std::invalid_argument("Qual field outside prediction coverage");
        }
    }

    Vec physical(const float* p, int factor) const {
        Vec q;
        for (int i = 0; i < 3; ++i) {
            const double native = double(p[i])*factor + (factor-1)*.5;
            q[i] = map_grid.origin[i] + map_grid.spacing[i]*native;
        }
        return q;
    }

    void append(const Stencil& s, double sign) {
        for (const auto& term : s) {
            result.nodes.data.push_back(double(term.index));
            result.coefficients.data.push_back(sign*term.coefficient);
        }
    }

    void segment(Vec a, Vec b) {
        // Clip before sampling. The endpoints returned by the tracer are
        // usually interior but keep the actual physical grid authoritative.
        Vec delta;
        double enter = 0, leave = 1;
        for (int i = 0; i < 3; ++i) {
            delta[i] = b[i]-a[i];
            if (!delta[i]) {
                if (a[i] < grid.origin[i] || a[i] > upper[i]) return;
            } else {
                const double x = (grid.origin[i]-a[i])/delta[i];
                const double y = (upper[i]-a[i])/delta[i];
                enter = std::max(enter, std::min(x,y));
                leave = std::min(leave, std::max(x,y));
            }
        }
        if (enter >= leave) return;
        for (int i = 0; i < 3; ++i) {
            b[i] = std::clamp(a[i]+leave*delta[i], grid.origin[i], upper[i]);
            a[i] = std::clamp(a[i]+enter*delta[i], grid.origin[i], upper[i]);
            delta[i] = b[i]-a[i];
        }
        if (a == b) return;
        const double count = std::ceil(std::hypot(delta[0],delta[1],delta[2])/step);
        const auto limit=emit ? std::size_t(std::numeric_limits<int>::max()-1)
                              : max_pairs-result.weights.data.size();
        if (!std::isfinite(count) || count < 1 || count > limit)
            throw std::length_error("Qual exceeds local constraint row limit");
        for (double& x : delta) x /= count;
        auto left = grid.constraint_stencil(a);
        for (int j = 1; j <= int(count); ++j) {
            Vec p = b;
            if (j < count)
                for (int i = 0; i < 3; ++i) p[i] = a[i]+j*delta[i];
            auto right = grid.constraint_stencil(p);
            if (!left || !right) throw std::runtime_error("Qual endpoint outside grid");
            bool distinct = false;
            for (int k = 0; k < 8; ++k) {
                const auto u = (*left)[k], v = (*right)[k];
                if ((u.coefficient || v.coefficient) &&
                    (u.index != v.index || u.coefficient != v.coefficient)) distinct = true;
            }
            if (!distinct) throw std::runtime_error("Qual constraint below physical grid resolution");
            if (!disk_input || (disk_input->covers(*left) && disk_input->covers(*right))) {
                append(*left, 1.);
                append(*right, -1.);
                result.weights.data.push_back(weight);
                if (emit && result.weights.data.size()==4096) flush();
            }
            left = right;
        }
    }

    void flush() {
        if (result.weights.data.empty()) return;
        (*emit)(finish());
        result={};
    }

    QualResult finish() {
        const auto rows = result.weights.data.size();
        result.nodes.shape = result.coefficients.shape = {rows,16};
        result.nodes.dtype = "<i8";
        result.weights.shape = {rows};
        return std::move(result);
    }
};

// Adapted from the pinned Qual spline kernel's ridges() (Apache-2.0).
// Evaluate both passes in global coordinates. Moving interpolation points
// into halo-local coordinates can change rounded centrality and tie order.
template<class Cent,class Add>
void ridge_cells(::Geometry& g,int pass,Dims lo,Dims size,Cent centre,Add add) {
    constexpr float c[] = {1, .70710678f, 0, -.70710678f, -1, -.70710678f, 0, .70710678f};
    constexpr float s[] = {0, .70710678f, 1, .70710678f, 0, -.70710678f, -1, -.70710678f};
    constexpr double radii[] = {1, 1.8, 2.7, 3.6}, weights[] = {.5, .28, .14, .06};
    const I n = g.shape;

    for (int z = lo[0]; z < lo[0]+size[0]; ++z)
        for (int y = lo[1]; y < lo[1]+size[1]; ++y)
            for (int x = lo[2]; x < lo[2]+size[2]; ++x) {
                const I ij{x, y, z};
                if (pass && (x==0 || y==0 || z==0 || x==n.x-1 || y==n.y-1 || z==n.z-1)) continue;
                U16& own=centre(z,y,x);
                const int value = g.presence(ij);
                if (value < 64 || (pass && (value < 79 || ((x + y + z) & 1)))) continue;
                const D p = ij.as<double>(), t = g.axis(ij);
                const auto [e, f] = plane_basis(t);
                if (!pass) {
                    const double along = .5 * value + .25 * g.probability(p + t)
                                         + .25 * g.probability(p - t);
                    double sum = 0;
                    for (int k = 0; k < 8; ++k) {
                        const D direction = e * c[k] + f * s[k];
                        for (int j = 0; j < 4; ++j) {
                            D q = p + direction * radii[j];
                            q = {std::clamp(q.x, 0., n.x - 1.001),
                                 std::clamp(q.y, 0., n.y - 1.001),
                                 std::clamp(q.z, 0., n.z - 1.001)};
                            const double alignment = std::abs(t.dot(g.axis(nearest(q))));
                            if (alignment > .85)
                                sum += weights[j] / 8 * g.probability(q) * ((alignment - .85) / .15);
                        }
                    }
                    own = U16(std::clamp((along + sum) * 100 + .5, 0., 65535.));
                } else {
                    const float level = own * .01f;
                    int maxima = 0;
                    for (int k = 0; k < 4; ++k) {
                        const D v = e * c[k] + f * s[k];
                        if (level >= g.strength(p + v * 1.15) && level >= g.strength(p - v * 1.15)
                            && level >= .5 * (g.strength(p + v * 2) + g.strength(p - v * 2)) + 2)
                            ++maxima;
                    }
                    const int priority=maxima==4 ? 2 : (maxima==3 && level>=185 ? 1 : 0);
                    if (priority) add(int(flat(ij,n)),priority,own);
                }
            }
}

void ridge_page(::Geometry& g,int pass,Dims lo,Dims size,U16* cent,disk::qual::Seeds& seeds) {
    ridge_cells(g,pass,lo,size,
                [&](int z,int y,int x) -> U16& { return cent[index(size,z-lo[0],y-lo[1],x-lo[2])]; },
                [&](int cell,int priority,U16 level) { seeds.add(cell,priority,level); });
}

// Only the three-voxel neighbourhood around the nearest lattice point
// can change. Each touched page receives the points in their original order.
void mark_pages(Lattice& grid,const ::Source* src,const float* p,const float* t,int count) {
    constexpr int edge=disk::qual::edge;
    for (int i=0;i<count;++i) {
        const I center=nearest(point(p+3*i).as<double>());
        const Dims c{center.z,center.y,center.x};
        Dims first,last;
        for (int d=0;d<3;++d) {
            first[d]=std::max(0,c[d]-3)/edge*edge;
            last[d]=std::min(grid.shape[d]-1,c[d]+3);
        }
        for (int z=first[0];z<=last[0];z+=edge)
            for (int y=first[1];y<=last[1];y+=edge)
                for (int x=first[2];x<=last[2];x+=edge) {
                    const Dims lo{z,y,x};
                    const Dims n=disk::qual::extent(grid.shape,lo);
                    const auto rc=wf_qual_mark(grid.shape.data(),src,lo.data(),n.data(),
                                               grid.covered.tile(lo,true),p+3*i,t+3*i,1);
                    grid.verify();
                    check(rc,"coverage");
                }
    }
}

// With a sheet lock, a curve request or two tracing lanes, each family holds
// its validated pieces here. The caller joins the families in order.
struct Collected {
    std::vector<QualCurve> curves;
    sheet::Cuts cuts;
    std::size_t seeds = 0;
};

class Tracer {
    Fields& fields;
    Pairs& pairs;
    int family;
    Collected* collect;
    const SheetLock* lock;
    std::size_t lanes;
    std::vector<float> fitted;

    // A lane traces seeds against the coverage of the last commit and notes
    // the coverage tiles that the kernel read.
    struct Watch {
        static constexpr int chunk = 8;
        inline static thread_local Watch* current = nullptr;
        const U8* count = nullptr;
        Dims shape{}, tiles{};
        std::array<U8,chunk*chunk*chunk> tile{};
        std::vector<int>* seen = nullptr;

        static const void* load(int z, int y, int x) {
            Watch& w = *current;
            const Dims n{std::min(chunk, w.shape[0]-z), std::min(chunk, w.shape[1]-y),
                         std::min(chunk, w.shape[2]-x)};
            for (int k = 0; k < n[0]; ++k)
                for (int j = 0; j < n[1]; ++j)
                    std::copy_n(w.count+index(w.shape, z+k, y+j, x), n[2],
                                w.tile.data()+(k*n[1]+j)*n[2]);
            w.seen->push_back(index(w.tiles, z/chunk, y/chunk, x/chunk));
            return w.tile.data();
        }
    };
    struct Lane {
        std::vector<float> points, tangents, fitted;
        std::vector<I64> offsets;
        Watch watch;
    };
    // The outcome of one seed: the stretches that mark coverage, in order,
    // and their validated pieces.
    struct Attempt {
        std::vector<float> points, tangents;
        std::vector<int> stretch, tiles;
        std::vector<QualCurve> curves;
        sheet::Cuts cuts;
    };

    void piece(const float* p, int n, const ::Source* presence) {
        piece(p, n, presence, fitted, collect ? &collect->curves : nullptr);
    }

    void piece(const float* p, int n, const ::Source* presence, std::vector<float>& fitted,
               std::vector<QualCurve>* curves) {
        int samples = 0;
        const auto status=wf_qual_fit(fields.shape.data(),presence,p,n,fitted.data(),4*max_path,&samples);
        if (fields.pages) fields.pages->verify();
        check(status,"spline fit");
        bool valid = samples >= 2;
        for (int i = 1; valid && i < samples; ++i)
            valid = fields.valid(fitted.data()+3*(i-1), family);
        // A fitted spline can cross into the opposite family. Preserve its
        // validated raw support instead of connecting across the gap.
        if (valid) {
            p = fitted.data();
            n = samples;
        }
        if (curves) {
            QualCurve curve{family, {}};
            curve.points.reserve(n);
            for (int i = 0; i < n; ++i) curve.points.push_back(pairs.physical(p+3*i, fields.factor));
            curves->push_back(std::move(curve));
            return;
        }
        ++pairs.result.curves;
        Vec a = pairs.physical(p, fields.factor);
        for (int i = 1; i < n; ++i) {
            const Vec b = pairs.physical(p+3*i, fields.factor);
            pairs.segment(a,b);
            a = b;
        }
    }

    void curve(const float* p, int n, const ::Source* presence) {
        curve(p, n, presence, fitted, collect ? &collect->curves : nullptr);
    }

    void curve(const float* p, int n, const ::Source* presence, std::vector<float>& fitted,
               std::vector<QualCurve>* curves) {
        int first = 0;
        for (int i = 1; i <= n; ++i) {
            if (i < n && fields.valid(p+3*(i-1), family)) continue;
            if (i-first >= 2) piece(p+3*first, i-first, presence, fitted, curves);
            first = i;
        }
    }

    // With seed_normal, a seed without a sheet normal starts no trace. Its
    // path would lose the stretch around the seed anyway.
    bool seeded(const Dims& seed) const {
        double n[3];
        return !lock || !lock->seed_normal || fields.normals->at(seed[2], seed[1], seed[0], n);
    }

    Attempt attempt(const ::Source* src, int cell, int priority, Lane& lane, bool watch) {
        const auto& shape = fields.shape;
        Attempt out;
        ::Source view[7];
        std::copy_n(src, 7, view);
        if (watch) {
            view[4] = {nullptr, &Watch::load, Watch::chunk};
            lane.watch.seen = &out.tiles;
            Watch::current = &lane.watch;
        }
        const Dims seed{cell/shape[2]/shape[1], cell/shape[2]%shape[1], cell%shape[2]};
        if (!seeded(seed)) {
            ++out.cuts.skipped;
            return out;
        }
        int count = 0;
        const auto status = wf_qual_trace(shape.data(), view, seed.data(), priority, lane.points.data(),
                                          lane.tangents.data(), lane.offsets.data(), &count);
        Watch::current = nullptr;
        check(status, "trace");
        for (int j = 0; j < count; ++j) {
            const float* p = lane.points.data()+3*lane.offsets[j];
            const float* t = lane.tangents.data()+3*lane.offsets[j];
            const int size = int(lane.offsets[j+1]-lane.offsets[j]);
            const auto keep = [&](int a, int b) {
                out.points.insert(out.points.end(), p+3*a, p+3*b);
                out.tangents.insert(out.tangents.end(), t+3*a, t+3*b);
                out.stretch.push_back(b-a);
                curve(p+3*a, b-a, src+1, lane.fitted, &out.curves);
            };
            if (!lock) keep(0, size);
            else
                for (const auto& [a, b] : sheet::accept(*fields.normals, p, t, size, *lock, out.cuts))
                    keep(a, b);
        }
        return out;
    }

    // Trace a window of seeds on the lanes, then commit in seed order. A seed
    // that read a tile marked earlier in its window is traced again, so the
    // result equals the one-lane result.
    void windowed(const ::Source* src, U8* coverage, const std::vector<int>& order,
                  const std::vector<U8>& seeds) {
        constexpr std::size_t window = 256;
        constexpr int chunk = Watch::chunk;
        const auto& shape = fields.shape;
        const Dims zero{};
        Dims tiles;
        for (int d = 0; d < 3; ++d) tiles[d] = (shape[d]+chunk-1)/chunk;
        std::vector<Lane> lane(lanes);
        for (auto& l : lane) {
            l.points.resize(6*max_path);
            l.tangents.resize(6*max_path);
            l.offsets.resize(max_path);
            l.fitted.resize(12*max_path);
            l.watch.count = coverage;
            l.watch.shape = shape;
            l.watch.tiles = tiles;
        }
        std::vector<std::uint32_t> marked(volume(tiles), 0);
        std::vector<Attempt> batch(window);
        std::uint32_t stamp = 0;
        for (std::size_t first = 0; first < order.size(); first += window) {
            const std::size_t n = std::min(window, order.size()-first);
            ++stamp;
            sheet::each(lanes, n, [&](std::size_t k, std::size_t l) {
                const int cell = order[first+k];
                batch[k] = attempt(src, cell, seeds[cell], lane[l], true);
            });
            for (std::size_t k = 0; k < n; ++k) {
                Attempt& a = batch[k];
                if (std::any_of(a.tiles.begin(), a.tiles.end(),
                                [&](int tile) { return marked[tile] == stamp; })) {
                    const int cell = order[first+k];
                    a = attempt(src, cell, seeds[cell], lane[0], false);
                }
                std::size_t at = 0;
                for (const int size : a.stretch) {
                    const float* p = a.points.data()+3*at;
                    check(wf_qual_mark(shape.data(), src, zero.data(), shape.data(), coverage, p,
                                       a.tangents.data()+3*at, size), "coverage");
                    // The kernel marks cells up to three away from each point.
                    for (int i = 0; i < size; ++i) {
                        const I c = nearest(point(p+3*i).as<double>());
                        const int centre[3] = {c.z, c.y, c.x};
                        int lo[3], hi[3];
                        for (int d = 0; d < 3; ++d) {
                            lo[d] = std::clamp(centre[d]-3, 0, shape[d]-1)/chunk;
                            hi[d] = std::clamp(centre[d]+3, 0, shape[d]-1)/chunk;
                        }
                        for (int z = lo[0]; z <= hi[0]; ++z)
                            for (int y = lo[1]; y <= hi[1]; ++y)
                                for (int x = lo[2]; x <= hi[2]; ++x) marked[index(tiles, z, y, x)] = stamp;
                    }
                    at += size;
                }
                collect->curves.insert(collect->curves.end(), std::make_move_iterator(a.curves.begin()),
                                       std::make_move_iterator(a.curves.end()));
                collect->cuts.no_normal += a.cuts.no_normal;
                collect->cuts.off_plane += a.cuts.off_plane;
                collect->cuts.drift += a.cuts.drift;
                collect->cuts.skipped += a.cuts.skipped;
            }
        }
    }

public:
    Tracer(Fields& f, Pairs& out, int channel, Collected* into = nullptr,
           const SheetLock* rules = nullptr, std::size_t workers = 1)
        : fields(f), pairs(out), family(channel), collect(into), lock(into ? rules : nullptr),
          lanes(into && !f.pages ? std::max<std::size_t>(1, workers) : 1) {}

    template<class Visit>
    void trace(const ::Source* src,U8* coverage,Visit visit) {
        const auto& shape=fields.shape;
        const Dims zero{};
        std::vector<float> points(6*max_path), tangents(6*max_path);
        std::vector<I64> offsets(max_path);
        fitted.resize(12*max_path);
        visit([&](int i,int priority) {
            const Dims seed{i/shape[2]/shape[1], i/shape[2]%shape[1], i%shape[2]};
            if (!seeded(seed)) {
                ++collect->cuts.skipped;
                return;
            }
            int count = 0;
            const auto status=wf_qual_trace(shape.data(),src,seed.data(),priority,points.data(),
                                             tangents.data(),offsets.data(),&count);
            if (fields.pages) fields.pages->verify();
            check(status,"trace");
            for (int j = 0; j < count; ++j) {
                const float* p = points.data()+3*offsets[j];
                const float* t = tangents.data()+3*offsets[j];
                const int size = int(offsets[j+1]-offsets[j]);
                if (lock) {
                    // Only the accepted stretches mark coverage. A later seed
                    // can still trace the fibre that a rejected stretch hid.
                    for (const auto& [a, b] : sheet::accept(*fields.normals, p, t, size,
                                                           *lock, collect->cuts)) {
                        check(wf_qual_mark(shape.data(),src,zero.data(),shape.data(),
                                           coverage,p+3*a,t+3*a,b-a),"coverage");
                        curve(p+3*a, b-a, src+1);
                    }
                    continue;
                }
                // Raw traces determine later coverage, independent of fitting.
                if (fields.pages) mark_pages(*fields.pages,src,p,t,size);
                else check(wf_qual_mark(shape.data(),src,zero.data(),shape.data(),
                                        coverage,p,t,size),"coverage");
                curve(p, size, src+1);
            }
        });
    }

    void paged(Lattice& g) {
        Lattice::Bind binding(g);
        constexpr int edge=disk::qual::edge;
        if (family) {
            g.central.reset();
            g.covered.reset();
        }
        blocks(g.shape,edge,[&](Dims lo,Dims size) {
            auto* own=(family ? g.h : g.v).tile(lo);
            auto* other=(family ? g.v : g.h).tile(lo);
            auto* presence=g.presence.tile(lo,true);
            for (int i=0;i<volume(size);++i)
                presence[i]=own[i]>=other[i] ? U8(std::min(255,own[i]+other[i])) : 0;
        });
        const ::Source src[]={g.source<0>(),g.source<1>(),g.source<2>(),g.source<3>(),
                              g.source<4>(),g.source<5>(),g.source<6>()};
        disk::qual::Seeds seeds(g.dir);
        try {
            for (int pass=0;pass<2;++pass)
                blocks(g.shape,edge,[&](Dims lo,Dims n){
                    ::Geometry view(dimensions(g.shape.data()),src);
                    ridge_page(view,pass,lo,n,g.central.tile(lo,!pass),seeds);
                });
        } catch (::Status status) {
            g.verify();
            check(status,"pooled ridges");
        }
        if (!seeds.size()) return;
        pairs.result.seeds+=seeds.size();
        trace(src,nullptr,[&](auto consume){seeds.each(consume);});
    }

    void run() {
        if (fields.pages) return paged(*fields.pages);
        const auto n = fields.cells;
        const auto& shape = fields.shape;
        const auto& pooled = fields.pooled;
        std::vector<U8> presence(n), seeds(n), coverage(3*n);
        std::vector<U16> cent(n);
        for (int i = 0; i < n; ++i) {
            const int own = pooled[family*n+i], other = pooled[(1-family)*n+i];
            if (own >= other) presence[i] = U8(std::min(255, own+other));
        }
        const ::Source src[] = {
            {cent.data(), nullptr, 0}, {presence.data(), nullptr, 0},
            {fields.nx.data(), nullptr, 0}, {fields.ny.data(), nullptr, 0},
            {coverage.data(), nullptr, 0}, {coverage.data()+n, nullptr, 0},
            {coverage.data()+2*n, nullptr, 0}
        };
        if (lanes == 1) {
            check(wf_qual_ridges(shape.data(), src, cent.data(), seeds.data()), "ridges");
        } else {
            // The same passes as the kernel, on slabs. The second pass reads
            // the complete centrality of the first.
            try {
                for (int pass = 0; pass < 2; ++pass)
                    sheet::ranges(lanes, std::size_t(shape[0]),
                                  [&](std::size_t first, std::size_t last, std::size_t) {
                        ::Geometry view(dimensions(shape.data()), src);
                        ridge_cells(view, pass, Dims{int(first), 0, 0},
                                    Dims{int(last-first), shape[1], shape[2]},
                                    [&](int z, int y, int x) -> U16& { return cent[index(shape, z, y, x)]; },
                                    [&](int cell, int priority, U16) { seeds[cell] = U8(priority); });
                    });
            } catch (::Status status) {
                check(status, "ridges");
            }
        }
        std::vector<int> order;
        for (int i = 0; i < n; ++i)
            if (seeds[i]) order.push_back(i);
        if (order.empty()) return;
        // One global region for a local array. Flat indices break ties in ZYX.
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (seeds[a] != seeds[b]) return seeds[a] > seeds[b];
            if (cent[a] != cent[b]) return cent[a] > cent[b];
            return a < b;
        });
        (collect ? collect->seeds : pairs.result.seeds) += order.size();
        if (lanes > 1) return windowed(src, coverage.data(), order, seeds);
        trace(src,coverage.data(),[&](auto consume){
            for (int i:order) consume(i,seeds[i]);
        });
    }
};

} // namespace

QualResult qual_constraints(const Array& probability, const Geometry& geometry, double weight,
                            int downsample) {
    if (probability.shape.size() != 4)
        throw std::invalid_argument("Qual requires [2,Z,Y,X] probabilities");
    const Shape shape{probability.shape[1], probability.shape[2], probability.shape[3]};
    return qual_constraints(probability, geometry, shape, geometry, weight, downsample);
}

QualResult qual_constraints(const Array& probability, const Geometry& map_grid, Shape field_shape,
                            const Geometry& field_grid, double weight, int downsample) {
    Pairs out(map_grid, field_shape, field_grid, weight, probability.shape);
    Fields fields(probability, downsample);
    Tracer(fields, out, 0).run();
    Tracer(fields, out, 1).run();
    return out.finish();
}

namespace {

struct Traced {
    QualCurves curves;
    Pairs pairs;
};

void check_lock(const SheetLock& o) {
    const auto positive = [](double x) { return std::isfinite(x) && x > 0; };
    if (!positive(o.slab_sigma) || !positive(o.signed_sigma) || !positive(o.agree_degrees) ||
        !positive(o.off_plane_degrees) || !positive(o.drift_limit) || o.drift_window < 1 ||
        o.drop < 0 || o.min_points < 2 || !positive(o.radius) || !positive(o.layer) ||
        !positive(o.shift) || !positive(o.sample) || !positive(o.windows[0]) ||
        !positive(o.windows[1]) || o.min_neighbours < 1 || !(o.agreement > 0 && o.agreement <= 1) ||
        !(o.drop_length >= 0) || !(o.min_length >= 0) || !(o.slab_ratio >= 1) ||
        !(o.cross_min >= 0 && o.cross_min <= 1) || !(o.family_weight >= 0) ||
        o.normal_step < 1 || o.normal_step > 8)
        throw std::invalid_argument("invalid sheet lock options");
}

void trace_fields(Fields& fields, Traced& out, const Geometry& map_grid, const SheetLock& lock,
                  std::size_t workers);

Traced trace_curves(const Array& probability, const Geometry& map_grid, Shape field_shape,
                    const Geometry& field_grid, double weight, int downsample,
                    const SheetLock& lock, std::size_t workers) {
    if (lock.enabled) check_lock(lock);
    if (!workers || workers > 64) throw std::invalid_argument("Qual workers must be 1 to 64");
    Traced out{{}, Pairs(map_grid, field_shape, field_grid, weight, probability.shape)};
    Fields fields(probability, downsample, workers);
    trace_fields(fields, out, map_grid, lock, workers);
    return out;
}

void trace_fields(Fields& fields, Traced& out, const Geometry& map_grid, const SheetLock& lock,
                  std::size_t workers) {
    if (lock.enabled) {
        fields.lock(lock);
        out.curves.normal_coverage = fields.normals->both
            ? double(fields.normals->valid)/double(fields.normals->both) : 0.;
    }
    // The families share only read-only lattices. Join them in family order.
    Collected part[2];
    sheet::each(workers, 2, [&](std::size_t family, std::size_t) {
        Tracer(fields, out.pairs, int(family), &part[family], lock.enabled ? &lock : nullptr,
               workers/2).run();
    });
    for (auto& p : part) {
        out.curves.curves.insert(out.curves.curves.end(), std::make_move_iterator(p.curves.begin()),
                                 std::make_move_iterator(p.curves.end()));
        out.curves.seeds += p.seeds;
        out.curves.no_normal += p.cuts.no_normal;
        out.curves.off_plane += p.cuts.off_plane;
        out.curves.drift += p.cuts.drift;
        out.curves.skipped_seeds += p.cuts.skipped;
    }
    out.pairs.result.seeds = out.curves.seeds;
    if (lock.enabled && lock.consensus) {
        const int factor = fields.factor;
        const auto& normals = *fields.normals;
        const auto normal = [&](const Vec& q, Vec& n) {
            double cell[3];
            for (int d = 0; d < 3; ++d)
                cell[d] = ((q[d]-map_grid.origin[d])/map_grid.spacing[d]-(factor-1)*.5)/factor;
            if (!normals.at(cell[0], cell[1], cell[2], n.data())) return false;
            // A normal is a covector: divide by the spacing, then renormalize.
            for (int d = 0; d < 3; ++d) n[d] /= map_grid.spacing[d];
            const double length = std::hypot(n[0], n[1], n[2]);
            for (double& x : n) x /= length;
            return true;
        };
        out.curves.curves = sheet::neighbour_cut(std::move(out.curves.curves), normal, lock,
                                                 &out.curves.consensus, workers);
    }
}

} // namespace

QualCurves qual_lattice_curves(const std::uint8_t* vertical, const std::uint8_t* horizontal,
                               Shape lattice, const Geometry& source, int downsample,
                               const SheetLock& lock, std::size_t workers,
                               const std::uint8_t* source_vertical,
                               const std::uint8_t* source_horizontal) {
    if (lock.enabled) check_lock(lock);
    if (!workers || workers > 64) throw std::invalid_argument("Qual workers must be 1 to 64");
    for (int i = 0; i < 3; ++i)
        if (!(source.spacing[i] > 0) || !std::isfinite(source.origin[i]))
            throw std::invalid_argument("invalid Qual lattice geometry");
    Traced out{{}, Pairs(source)};
    Fields fields(vertical, horizontal, lattice, downsample, workers, source_vertical, source_horizontal);
    trace_fields(fields, out, source, lock, workers);
    return std::move(out.curves);
}

QualCurves qual_curves(const Array& probability, const Geometry& geometry, int downsample,
                       const SheetLock& lock, std::size_t workers) {
    if (probability.shape.size() != 4)
        throw std::invalid_argument("Qual requires [2,Z,Y,X] probabilities");
    const Shape shape{probability.shape[1], probability.shape[2], probability.shape[3]};
    return trace_curves(probability, geometry, shape, geometry, 0., downsample, lock, workers).curves;
}

QualResult qual_constraints(const Array& probability, const Geometry& map_grid, Shape field_shape,
                            const Geometry& field_grid, double weight, int downsample,
                            const SheetLock& lock, std::size_t workers) {
    if (!lock.enabled && workers == 1)
        return qual_constraints(probability, map_grid, field_shape, field_grid, weight, downsample);
    auto traced = trace_curves(probability, map_grid, field_shape, field_grid, weight, downsample, lock,
                               workers);
    auto& pairs = traced.pairs;
    for (const auto& curve : traced.curves.curves) {
        ++pairs.result.curves;
        for (std::size_t i = 1; i < curve.points.size(); ++i)
            pairs.segment(curve.points[i-1], curve.points[i]);
    }
    return pairs.finish();
}

std::vector<QualCurve> sheet_neighbour_cut(std::vector<QualCurve> curves,
    const std::function<bool(const Vec&, Vec&)>& normal, const SheetLock& lock, std::size_t* cuts) {
    check_lock(lock);
    return sheet::neighbour_cut(std::move(curves), normal, lock, cuts);
}

void disk::trace_qual(const Path& channels,bool last,const Path& observed,const Path& support,
                      Shape shape,const Geometry& geometry,double weight,int factor,const QualSink& emit,const Path& dir) {
    if (!qual_supported(shape,factor)) throw std::invalid_argument("invalid disk Qual extent");
    Acquisition input(channels,last,observed,support,shape);
    Pairs rows(geometry,shape,geometry,weight,{2,shape[0],shape[1],shape[2]},&input,&emit);
    Fields fields(input,factor,dir);
    Tracer(fields,rows,0).run();
    Tracer(fields,rows,1).run();
    rows.flush();
}

} // namespace wf::flow
