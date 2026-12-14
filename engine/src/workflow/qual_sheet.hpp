// SPDX-License-Identifier: Apache-2.0
// Sheet lock for traced fibres: a sheet normal from the two probability
// channels alone, path rules that cut a raw trace before it marks coverage,
// and the neighbour consensus pass. See docs/native-qual-workflow.md.
#pragma once

#include "wf/qual.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace wf::flow::sheet {

using Dims3 = std::array<int,3>; // ZYX

inline int reflect(int i, int n) {
    // Half-sample reflection: d c b a | a b c d | d c b a.
    while (i < 0 || i >= n) i = i < 0 ? -i-1 : 2*n-1-i;
    return i;
}

// Run task(lane) on up to `workers` lanes. The caller's thread is lane 0.
// The first exception of the lowest lane is rethrown after every lane ends.
template<class Task>
void lanes(std::size_t workers, Task&& task) {
    if (workers <= 1) return task(std::size_t{0});
    std::vector<std::exception_ptr> error(workers);
    std::vector<std::thread> threads;
    const auto run = [&](std::size_t lane) {
        try {
            task(lane);
        } catch (...) {
            error[lane] = std::current_exception();
        }
    };
    try {
        for (std::size_t lane = 1; lane < workers; ++lane) threads.emplace_back(run, lane);
    } catch (...) {
        error.back() = std::current_exception();
    }
    run(0);
    for (auto& thread : threads) thread.join();
    for (const auto& e : error)
        if (e) std::rethrow_exception(e);
}

// task(begin, end, lane) over contiguous parts of [0, count).
template<class Task>
void ranges(std::size_t workers, std::size_t count, Task&& task) {
    const std::size_t n = std::max<std::size_t>(1, std::min(workers, count));
    lanes(n, [&](std::size_t lane) { task(count*lane/n, count*(lane+1)/n, lane); });
}

// task(index, lane) for every index in [0, count), taken in turn by the lanes.
template<class Task>
void each(std::size_t workers, std::size_t count, Task&& task) {
    std::atomic<std::size_t> next{0};
    lanes(std::max<std::size_t>(1, std::min(workers, count)), [&](std::size_t lane) {
        for (std::size_t i; (i = next.fetch_add(1)) < count;) task(i, lane);
    });
}

// Separable Gaussian with reflected borders, truncated at four sigma. Every
// output value adds its taps in ascending order, for any worker count.
inline void blur(std::vector<float>& a, const Dims3& n, double sigma, std::vector<float>& tmp,
                 std::size_t workers = 1) {
    const int r = std::max(1, int(4*sigma+.5));
    std::vector<double> kernel(2*r+1);
    double sum = 0;
    for (int j = -r; j <= r; ++j) sum += kernel[j+r] = std::exp(-.5*j*j/(sigma*sigma));
    for (double& k : kernel) k /= sum;
    const std::size_t row = std::size_t(n[2]), plane = std::size_t(n[1])*n[2];
    tmp.resize(a.size());
    for (int axis = 0; axis < 3; ++axis) {
        const int length = n[axis];
        std::vector<int> source(length+2*r);
        for (int i = 0; i < length+2*r; ++i) source[i] = reflect(i-r, length);
        const float* in = a.data();
        float* out = tmp.data();
        ranges(workers, std::size_t(n[0]), [&](std::size_t first, std::size_t last, std::size_t) {
            std::vector<double> value(row);
            std::vector<float> padded(axis == 2 ? row+2*r : 0);
            for (std::size_t z = first; z < last; ++z)
                for (int y = 0; y < n[1]; ++y) {
                    const std::size_t at = z*plane+std::size_t(y)*row;
                    std::fill(value.begin(), value.end(), 0.);
                    if (axis == 2)
                        for (std::size_t i = 0; i < padded.size(); ++i) padded[i] = in[at+source[i]];
                    for (int j = 0; j <= 2*r; ++j) {
                        const float* line = axis == 2 ? padded.data()+j
                                          : axis == 1 ? in+z*plane+std::size_t(source[y+j])*row
                                                      : in+std::size_t(source[z+j])*plane+std::size_t(y)*row;
                        const double k = kernel[j];
                        for (std::size_t x = 0; x < row; ++x) value[x] += k*line[x];
                    }
                    for (std::size_t x = 0; x < row; ++x) out[at+x] = float(value[x]);
                }
        });
        a.swap(tmp);
    }
}

// Eigenvalues in ascending order with unit eigenvectors, by cyclic Jacobi.
struct Eigen3 {
    double value[3];
    double vector[3][3];
};

inline Eigen3 eigen(const double m[6]) { // xx xy xz yy yz zz
    double a[3][3] = {{m[0],m[1],m[2]},{m[1],m[3],m[4]},{m[2],m[4],m[5]}};
    double v[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    for (int sweep = 0; sweep < 32; ++sweep) {
        const double off = std::abs(a[0][1])+std::abs(a[0][2])+std::abs(a[1][2]);
        const double scale = std::abs(a[0][0])+std::abs(a[1][1])+std::abs(a[2][2]);
        if (off <= 1e-15*scale || off == 0) break;
        for (int p = 0; p < 2; ++p)
            for (int q = p+1; q < 3; ++q) {
                if (a[p][q] == 0) continue;
                const double theta = (a[q][q]-a[p][p])/(2*a[p][q]);
                const double t = (theta >= 0 ? 1. : -1.)/(std::abs(theta)+std::sqrt(theta*theta+1));
                const double c = 1/std::sqrt(t*t+1), s = t*c;
                for (int k = 0; k < 3; ++k) {
                    const double x = a[k][p], y = a[k][q];
                    a[k][p] = c*x-s*y;
                    a[k][q] = s*x+c*y;
                }
                for (int k = 0; k < 3; ++k) {
                    const double x = a[p][k], y = a[q][k];
                    a[p][k] = c*x-s*y;
                    a[q][k] = s*x+c*y;
                }
                for (int k = 0; k < 3; ++k) {
                    const double x = v[k][p], y = v[k][q];
                    v[k][p] = c*x-s*y;
                    v[k][q] = s*x+c*y;
                }
            }
    }
    int order[3] = {0,1,2};
    std::sort(order, order+3, [&](int i, int j) { return a[i][i] < a[j][j]; });
    Eigen3 out;
    for (int k = 0; k < 3; ++k) {
        out.value[k] = a[order[k]][order[k]];
        for (int d = 0; d < 3; ++d) out.vector[k][d] = v[d][order[k]];
    }
    return out;
}

struct Normals {
    Dims3 shape{};  // tracing lattice
    Dims3 coarse{}; // normal lattice: one cell per `step` tracing cells on each axis
    int step = 1;
    std::vector<float> n; // XYZ per normal cell. Zero where the estimates disagree.
    std::size_t both = 0, valid = 0;

    // Tracing lattice coordinates.
    bool at(double x, double y, double z, double out[3]) const {
        const int i = int(std::floor(x+.5)), j = int(std::floor(y+.5)), k = int(std::floor(z+.5));
        if (i < 0 || j < 0 || k < 0 || i >= shape[2] || j >= shape[1] || k >= shape[0]) return false;
        const float* p = n.data() + 3*((std::size_t(k/step)*coarse[1]+j/step)*coarse[2]+i/step);
        out[0] = p[0];
        out[1] = p[1];
        out[2] = p[2];
        return p[0] != 0 || p[1] != 0 || p[2] != 0;
    }
};

// Mean of value(z, y, x, id, v) over the tracing cells of each normal cell.
// value returns false for a cell that adds nothing.
template<class Value>
void pool(const Dims3& shape, const Dims3& coarse, int step, std::size_t workers, int channels,
          std::vector<float>* out, Value value) {
    const std::size_t cells = std::size_t(coarse[0])*coarse[1]*coarse[2];
    for (int c = 0; c < channels; ++c) out[c].assign(cells, 0.f);
    ranges(workers, std::size_t(coarse[0]), [&](std::size_t first, std::size_t last, std::size_t) {
        float v[6] = {};
        for (std::size_t cz = first; cz < last; ++cz) {
            const int z0 = int(cz)*step, z1 = std::min(shape[0], z0+step);
            for (int z = z0; z < z1; ++z)
                for (int y = 0; y < shape[1]; ++y) {
                    const std::size_t row = (cz*coarse[1]+y/step)*coarse[2];
                    std::size_t id = (std::size_t(z)*shape[1]+y)*shape[2];
                    for (int x = 0; x < shape[2]; ++x, ++id) {
                        if (!value(z, y, x, id, v)) continue;
                        for (int c = 0; c < channels; ++c) out[c][row+x/step] += v[c];
                    }
                }
            if (step == 1) continue;
            for (int cy = 0; cy < coarse[1]; ++cy)
                for (int cx = 0; cx < coarse[2]; ++cx) {
                    const float n = float((z1-z0)*std::min(step, shape[1]-cy*step)
                                          *std::min(step, shape[2]-cx*step));
                    for (int c = 0; c < channels; ++c) out[c][(cz*coarse[1]+cy)*coarse[2]+cx] /= n;
                }
        }
    });
}

// v and h are the pooled byte channels. nx and ny hold the encoded tangent of
// the stronger family in each cell with v+h >= 40. decode returns its XYZ axis.
template<class Decode>
Normals normals(const std::uint8_t* v, const std::uint8_t* h, const std::uint8_t* nx,
                const std::uint8_t* ny, const Dims3& shape, const SheetLock& o, Decode decode,
                std::size_t workers = 1) {
    const std::size_t cells = std::size_t(shape[0])*shape[1]*shape[2];
    const int step = o.normal_step;
    Normals out;
    out.shape = shape;
    out.step = step;
    for (int d = 0; d < 3; ++d) out.coarse[d] = (shape[d]+step-1)/step;
    const Dims3 coarse = out.coarse;
    const std::size_t nodes = std::size_t(coarse[0])*coarse[1]*coarse[2];
    out.n.assign(3*nodes, 0.f);
    // The mean over a normal cell already spreads by (step^2-1)/12.
    const double sigma = step == 1 ? o.slab_sigma
        : std::sqrt(std::max(o.slab_sigma*o.slab_sigma-(step*step-1)/12., .25))/step;
    std::vector<float> tmp, weight[2];
    for (int f = 0; f < 2; ++f) {
        const auto* own = f ? h : v;
        pool(shape, coarse, step, workers, 1, &weight[f], [&](int, int, int, std::size_t i, float* w) {
            w[0] = own[i]/255.f;
            return true;
        });
        blur(weight[f], coarse, sigma, tmp, workers);
    }
    std::vector<std::size_t> ids;
    for (std::size_t i = 0; i < nodes; ++i)
        if (weight[0][i] > o.family_weight && weight[1][i] > o.family_weight) ids.push_back(i);
    out.both = ids.size();
    if (ids.empty()) return out;
    weight[0] = {};
    weight[1] = {};

    std::vector<float> part[6];
    const auto principal = [&](std::vector<float>& axes, std::vector<float>* ratio) {
        for (auto& p : part) blur(p, coarse, sigma, tmp, workers);
        axes.resize(3*ids.size());
        if (ratio) ratio->resize(ids.size());
        ranges(workers, ids.size(), [&](std::size_t first, std::size_t last, std::size_t) {
            for (std::size_t k = first; k < last; ++k) {
                double m[6];
                for (int c = 0; c < 6; ++c) m[c] = part[c][ids[k]];
                const auto e = eigen(m);
                for (int d = 0; d < 3; ++d) axes[3*k+d] = float(e.vector[2][d]);
                if (ratio) (*ratio)[k] = float(e.value[2]/std::max(e.value[1], 1e-12));
            }
        });
    };
    // A: dominant direction of each family, spread into the neighbouring layers.
    std::vector<float> direction[2];
    for (int f = 0; f < 2; ++f) {
        const auto* own = f ? h : v;
        pool(shape, coarse, step, workers, 6, part, [&](int, int, int, std::size_t i, float* m) {
            if (v[i]+h[i] < 40 || (h[i] > v[i]) != bool(f)) return false;
            const auto t = decode(nx[i], ny[i]);
            const float w = own[i]/255.f;
            m[0] = float(w*t[0]*t[0]);
            m[1] = float(w*t[0]*t[1]);
            m[2] = float(w*t[0]*t[2]);
            m[3] = float(w*t[1]*t[1]);
            m[4] = float(w*t[1]*t[2]);
            m[5] = float(w*t[2]*t[2]);
            return true;
        });
        principal(direction[f], nullptr);
    }
    // B: slab tensor of the signed field. Along the normal both families add
    // to its gradient. Each in-sheet axis receives one family only.
    std::vector<float> signed_field(cells);
    for (std::size_t i = 0; i < cells; ++i) signed_field[i] = (int(v[i])-int(h[i]))/255.f;
    blur(signed_field, shape, o.signed_sigma, tmp, workers);
    {
        const std::size_t stride[3] = {std::size_t(shape[1])*shape[2], std::size_t(shape[2]), 1};
        pool(shape, coarse, step, workers, 6, part, [&](int z, int y, int x, std::size_t id, float* m) {
            const int c[3] = {z,y,x};
            double g[3]; // ZYX
            for (int a = 0; a < 3; ++a) {
                const auto lo = c[a] > 0 ? id-stride[a] : id;
                const auto hi = c[a] < shape[a]-1 ? id+stride[a] : id;
                g[a] = hi == lo ? 0. : (signed_field[hi]-signed_field[lo])/double((hi-lo)/stride[a]);
            }
            const double gx = g[2], gy = g[1], gz = g[0];
            m[0] = float(gx*gx);
            m[1] = float(gx*gy);
            m[2] = float(gx*gz);
            m[3] = float(gy*gy);
            m[4] = float(gy*gz);
            m[5] = float(gz*gz);
            return true;
        });
    }
    signed_field = {};
    std::vector<float> slab, ratio;
    principal(slab, &ratio);
    const double agree = std::cos(o.agree_degrees*3.14159265358979323846/180);
    std::vector<std::size_t> valid(std::max<std::size_t>(1, workers), 0);
    ranges(workers, ids.size(), [&](std::size_t first, std::size_t last, std::size_t lane) {
        for (std::size_t k = first; k < last; ++k) {
            const float* a = direction[0].data()+3*k;
            const float* b = direction[1].data()+3*k;
            double cross[3] = {double(a[1])*b[2]-double(a[2])*b[1], double(a[2])*b[0]-double(a[0])*b[2],
                               double(a[0])*b[1]-double(a[1])*b[0]};
            const double length = std::sqrt(cross[0]*cross[0]+cross[1]*cross[1]+cross[2]*cross[2]);
            if (length < o.cross_min || ratio[k] < o.slab_ratio) continue;
            const float* s = slab.data()+3*k;
            double dot = 0;
            for (int d = 0; d < 3; ++d) dot += (cross[d] /= length)*s[d];
            if (std::abs(dot) < agree) continue;
            double merged[3], norm = 0;
            for (int d = 0; d < 3; ++d) {
                merged[d] = cross[d]*(dot < 0 ? -1 : 1)+s[d];
                norm += merged[d]*merged[d];
            }
            norm = std::sqrt(norm);
            // One orientation convention: the largest component is positive.
            int major = 0;
            for (int d = 1; d < 3; ++d)
                if (std::abs(merged[d]) > std::abs(merged[major])) major = d;
            const double sign = merged[major] < 0 ? -1/norm : 1/norm;
            for (int d = 0; d < 3; ++d) out.n[3*ids[k]+d] = float(merged[d]*sign);
            ++valid[lane];
        }
    });
    for (const auto count : valid) out.valid += count;
    return out;
}

struct Cuts {
    std::size_t no_normal = 0, off_plane = 0, drift = 0, skipped = 0;
};

// Accepted index ranges [first, last) of a raw path on the tracing lattice.
// A path that triggers no rule is returned whole.
inline std::vector<std::pair<int,int>> accept(const Normals& field, const float* p, const float* t,
                                             int count, const SheetLock& o, Cuts& cuts) {
    std::vector<char> bad(count, 0);
    std::vector<std::array<double,3>> n(count);
    std::vector<char> has(count, 0);
    const double off_plane = std::sin(o.off_plane_degrees*3.14159265358979323846/180);
    const double* previous = nullptr;
    for (int i = 0; i < count; ++i) {
        has[i] = field.at(p[3*i], p[3*i+1], p[3*i+2], n[i].data());
        if (!has[i]) {
            bad[i] = 1;
            continue;
        }
        if (previous && previous[0]*n[i][0]+previous[1]*n[i][1]+previous[2]*n[i][2] < 0)
            for (double& x : n[i]) x = -x;
        previous = n[i].data();
        if (std::abs(t[3*i]*n[i][0]+t[3*i+1]*n[i][1]+t[3*i+2]*n[i][2]) > off_plane) bad[i] = 2;
    }
    // Net displacement along the normal inside a window of steps.
    std::vector<double> prefix(count, 0.);
    int run = 0;
    for (int i = 0; i+1 <= count; ++i) {
        const bool step = i+1 < count && has[i] && has[i+1];
        if (step) {
            double d = 0;
            for (int k = 0; k < 3; ++k) d += (double(p[3*(i+1)+k])-p[3*i+k])*n[i][k];
            prefix[i+1] = prefix[i]+d;
            continue;
        }
        // Points run..i form one stretch with a normal at every point.
        for (int a = run; a < i; ++a) {
            const int b = std::min(a+o.drift_window, i);
            if (std::abs(prefix[b]-prefix[a]) > o.drift_limit)
                for (int k = a; k <= b; ++k)
                    if (!bad[k]) bad[k] = 3;
        }
        run = i+1;
        if (i+1 < count) prefix[i+1] = 0;
    }
    bool any = false;
    for (int i = 0; i < count; ++i) {
        if (!bad[i]) continue;
        any = true;
        if (i == 0 || bad[i-1] != bad[i])
            ++(bad[i] == 1 ? cuts.no_normal : bad[i] == 2 ? cuts.off_plane : cuts.drift);
    }
    std::vector<std::pair<int,int>> ranges;
    if (!any) {
        ranges.emplace_back(0, count);
        return ranges;
    }
    std::vector<char> removed(count, 0);
    for (int i = 0; i < count; ++i)
        if (bad[i])
            for (int k = std::max(0, i-o.drop); k <= std::min(count-1, i+o.drop); ++k) removed[k] = 1;
    for (int i = 0; i < count;) {
        if (removed[i]) {
            ++i;
            continue;
        }
        int end = i;
        while (end < count && !removed[end]) ++end;
        if (end-i >= std::max(2, o.min_points)) ranges.emplace_back(i, end);
        i = end;
    }
    return ranges;
}

struct Sampled {
    std::vector<Vec> points;
    std::vector<double> at, arc;
};

inline Sampled resample(const std::vector<Vec>& line, double spacing) {
    Sampled s;
    s.arc.resize(line.size(), 0.);
    for (std::size_t i = 1; i < line.size(); ++i)
        s.arc[i] = s.arc[i-1]+std::hypot(line[i][0]-line[i-1][0], line[i][1]-line[i-1][1],
                                         line[i][2]-line[i-1][2]);
    const double length = s.arc.back();
    if (length < spacing) {
        s.points = {line.front(), line.back()};
        s.at = {0., length};
        return s;
    }
    std::size_t segment = 1;
    for (int k = 0; k*spacing <= length+1e-9; ++k) {
        const double a = std::min(k*spacing, length);
        while (segment+1 < line.size() && s.arc[segment] < a) ++segment;
        const double span = s.arc[segment]-s.arc[segment-1];
        const double u = span > 0 ? (a-s.arc[segment-1])/span : 0.;
        Vec q;
        for (int d = 0; d < 3; ++d) q[d] = line[segment-1][d]+u*(line[segment][d]-line[segment-1][d]);
        s.points.push_back(q);
        s.at.push_back(a);
    }
    return s;
}

template<class Normal>
std::vector<QualCurve> neighbour_cut(std::vector<QualCurve> curves, const Normal& normal,
                                    const SheetLock& o, std::size_t* cut_count,
                                    std::size_t workers = 1) {
    constexpr double none = std::numeric_limits<double>::quiet_NaN();
    std::vector<QualCurve> out;
    std::size_t cuts = 0;
    std::vector<std::size_t> lane_cuts(std::max<std::size_t>(1, workers), 0);
    const auto key = [&](const Vec& q) {
        std::int64_t k = 0;
        for (int d = 0; d < 3; ++d)
            k = k*2097152+(std::int64_t(std::floor(q[d]/o.radius)) & 2097151);
        return k;
    };
    for (int family = 0; family < 2; ++family) {
        std::vector<std::size_t> members;
        for (std::size_t i = 0; i < curves.size(); ++i)
            if (curves[i].family == family && curves[i].points.size() >= 2) members.push_back(i);
        std::vector<Sampled> sampled(members.size());
        std::vector<Vec> cloud;
        std::vector<int> owner;
        std::unordered_map<std::int64_t,std::vector<int>> cell;
        for (std::size_t m = 0; m < members.size(); ++m) {
            sampled[m] = resample(curves[members[m]].points, o.sample);
            for (const auto& q : sampled[m].points) {
                cell[key(q)].push_back(int(cloud.size()));
                cloud.push_back(q);
                owner.push_back(int(m));
            }
        }
        const int short_window = std::max(2, int(std::lround(o.windows[0]/o.sample)));
        // Each curve reads the shared samples and writes its own pieces.
        std::vector<std::vector<QualCurve>> pieces(members.size());
        each(workers, members.size(), [&](std::size_t m, std::size_t lane) {
            auto& mine = pieces[m];
            auto& curve = curves[members[m]];
            const auto& s = sampled[m];
            const int count = int(s.points.size());
            if (count <= short_window) {
                mine.push_back(std::move(curve));
                return;
            }
            // Normals along the fibre. Carry them through stretches without one.
            std::vector<Vec> n(count);
            std::vector<char> has(count, 0);
            int first = -1;
            for (int k = 0; k < count; ++k) {
                has[k] = normal(s.points[k], n[k]);
                if (has[k] && first >= 0 &&
                    n[k][0]*n[first][0]+n[k][1]*n[first][1]+n[k][2]*n[first][2] < 0)
                    for (double& x : n[k]) x = -x;
                if (has[k]) first = k;
            }
            if (first >= 0) {
                int left = -1;
                for (int k = 0; k < count; ++k) {
                    if (has[k]) {
                        left = k;
                        continue;
                    }
                    int right = k+1;
                    while (right < count && !has[right]) ++right;
                    for (int d = 0; d < 3; ++d) {
                        if (left < 0) n[k][d] = n[right][d];
                        else if (right >= count) n[k][d] = n[left][d];
                        else n[k][d] = n[left][d]+(n[right][d]-n[left][d])*double(k-left)/(right-left);
                    }
                    const double norm = std::hypot(n[k][0], n[k][1], n[k][2]);
                    if (norm > 1e-9) for (double& x : n[k]) x /= norm;
                }
            }
            // Signed offset of the nearest sample of each neighbour, along the normal.
            std::unordered_map<int,std::vector<double>> offsets;
            std::unordered_map<int,std::pair<double,double>> nearest;
            for (int k = 0; first >= 0 && k < count; ++k) {
                nearest.clear();
                const auto& q = s.points[k];
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dz = -1; dz <= 1; ++dz) {
                            const Vec shifted{q[0]+dx*o.radius, q[1]+dy*o.radius, q[2]+dz*o.radius};
                            const auto found = cell.find(key(shifted));
                            if (found == cell.end()) continue;
                            for (int j : found->second) {
                                if (owner[j] == int(m)) continue;
                                const Vec delta{cloud[j][0]-q[0], cloud[j][1]-q[1], cloud[j][2]-q[2]};
                                const double distance = std::hypot(delta[0], delta[1], delta[2]);
                                if (distance > o.radius) continue;
                                const double along = delta[0]*n[k][0]+delta[1]*n[k][1]+delta[2]*n[k][2];
                                if (std::abs(along) > o.layer) continue;
                                const auto it = nearest.find(owner[j]);
                                if (it == nearest.end() || distance < it->second.first)
                                    nearest[owner[j]] = {distance, along};
                            }
                        }
                for (const auto& [j, value] : nearest) {
                    auto& row = offsets[j];
                    if (row.empty()) row.assign(count, none);
                    row[k] = value.second;
                }
            }
            if (int(offsets.size()) < o.min_neighbours) {
                mine.push_back(std::move(curve));
                return;
            }
            const auto& line = curve.points;
            std::vector<char> keep(line.size(), 1);
            bool cut = false;
            for (const double window_length : o.windows) {
                const int window = std::max(2, int(std::lround(window_length/o.sample)));
                if (count <= window) continue;
                std::vector<char> event(count-window, 0);
                for (int k = 0; k+window < count; ++k) {
                    int known = 0, up = 0, down = 0;
                    for (const auto& [j, row] : offsets) {
                        const double change = row[k+window]-row[k];
                        if (!std::isfinite(change)) continue;
                        ++known;
                        up += change > o.shift;
                        down += change < -o.shift;
                    }
                    event[k] = known >= o.min_neighbours &&
                               std::max(up, down) >= o.agreement*std::max(known, 1);
                }
                for (int k = 0; k+window < count;) {
                    if (!event[k]) {
                        ++k;
                        continue;
                    }
                    int last = k;
                    while (last+1+window < count && event[last+1]) ++last;
                    const double centre = (s.at[k]+s.at[last+window])/2;
                    const double half = (s.at[last]-s.at[k])/2+o.drop_length;
                    std::size_t closest = 0;
                    for (std::size_t i = 1; i < line.size(); ++i)
                        if (std::abs(s.arc[i]-centre) < std::abs(s.arc[closest]-centre)) closest = i;
                    if (keep[closest]) { // the shorter window may have cut here already
                        for (std::size_t i = 0; i < line.size(); ++i)
                            if (std::abs(s.arc[i]-centre) <= half) keep[i] = 0;
                        ++lane_cuts[lane];
                        cut = true;
                    }
                    k = last+1;
                }
            }
            if (!cut) {
                mine.push_back(std::move(curve));
                return;
            }
            for (std::size_t i = 0; i < line.size();) {
                if (!keep[i]) {
                    ++i;
                    continue;
                }
                std::size_t end = i;
                while (end < line.size() && keep[end]) ++end;
                if (end-i >= 2 && s.arc[end-1]-s.arc[i] >= o.min_length)
                    mine.push_back({family, {line.begin()+i, line.begin()+end}});
                i = end;
            }
        });
        for (auto& list : pieces)
            out.insert(out.end(), std::make_move_iterator(list.begin()),
                       std::make_move_iterator(list.end()));
    }
    for (const auto count : lane_cuts) cuts += count;
    if (cut_count) *cut_count = cuts;
    return out;
}

} // namespace wf::flow::sheet
