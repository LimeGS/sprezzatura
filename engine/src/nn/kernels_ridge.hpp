#pragma once
// Kernels of the ridge node measurement (stage one of the ridge-graph tracer).
#include "kernels.hpp"

namespace wf::nn::op {

// One axis of a separable filter over stacked volumes [k, d, h, w]. Samples
// outside the volume are zero, or the nearest sample with `nearest`.
template<class T> struct Filter {
    const T* source;
    T* out;
    Size d, h, w;
    int axis;  // 0 = Z, 1 = Y, 2 = X
    long radius;
    const T* kernel;
    bool nearest;
    WF_NN_FN void operator()(Size i) const {
        const Size v = d*h*w, base = i/v*v, r = i%v;
        const long at[3]{long(r/(h*w)), long(r/w%h), long(r%w)};
        const long size = axis == 0 ? long(d) : axis == 1 ? long(h) : long(w);
        const long step = axis == 0 ? long(h*w) : axis == 1 ? long(w) : 1;
        const long line = long(r) - at[axis]*step;
        T sum = 0;
        for (long k = -radius; k <= radius; ++k) {
            long p = at[axis]+k;
            if (p < 0 || p >= size) {
                if (!nearest) continue;
                p = p < 0 ? 0 : size-1;
            }
            sum += kernel[k+radius]*source[base + Size(line + p*step)];
        }
        out[i] = sum;
    }
};

// out = a - b
struct Difference {
    const float *a, *b;
    float* out;
    WF_NN_FN void operator()(Size i) const { out[i] = a[i]-b[i]; }
};

// The six products of the central differences of one volume, zero on the
// faces: xx, xy, xz, yy, yz, zz as [6, d, h, w].
struct GradientProducts {
    const float* s;
    float* out;
    Size d, h, w;
    WF_NN_FN void operator()(Size i) const {
        const Size v = d*h*w, z = i/(h*w), y = i/w%h, x = i%w;
        const float g[3]{x > 0 && x+1 < w ? .5f*(s[i+1]-s[i-1]) : 0.f, y > 0 && y+1 < h ? .5f*(s[i+w]-s[i-w]) : 0.f,
                         z > 0 && z+1 < d ? .5f*(s[i+h*w]-s[i-h*w]) : 0.f};
        Size k = 0;
        for (int a = 0; a < 3; ++a)
            for (int b = a; b < 3; ++b) out[k++*v+i] = g[a]*g[b];
    }
};

struct Candidate {
    const float* s;
    Size width, border;
    float least;
    std::uint8_t* out;
    WF_NN_FN void operator()(Size i) const {
        const Size z = i/(width*width), y = i/width%width, x = i%width, end = width-border;
        out[i] = s[i] > least && z >= border && z < end && y >= border && y < end && x >= border && x < end;
    }
};

// Trilinear sample of [w, w, w] at an XYZ point, clamped to the volume.
WF_NN_FN float sample(const float* volume, Size width, float x, float y, float z) {
    const float top = float(width-1);
    const float p[3]{x < 0 ? 0 : x > top ? top : x, y < 0 ? 0 : y > top ? top : y, z < 0 ? 0 : z > top ? top : z};
    long base[3];
    float f[3];
    for (int a = 0; a < 3; ++a) {
        base[a] = long(floorf(p[a]));
        if (base[a] > long(width)-2) base[a] = long(width)-2;
        f[a] = p[a]-float(base[a]);
    }
    float out = 0;
    for (int dz = 0; dz < 2; ++dz)
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
                const float weight = ((dx ? f[0] : 1-f[0])*(dy ? f[1] : 1-f[1]))*(dz ? f[2] : 1-f[2]);
                out = out + weight*volume[(Size(base[2]+dz)*width + Size(base[1]+dy))*width + Size(base[0]+dx)];
            }
    return out;
}

WF_NN_FN void cross3(const double* a, const double* b, double* out) {
    out[0] = a[1]*b[2]-a[2]*b[1];
    out[1] = a[2]*b[0]-a[0]*b[2];
    out[2] = a[0]*b[1]-a[1]*b[0];
}

// Eigenvalues (ascending) of a symmetric matrix {xx, xy, xz, yy, yz, zz} by
// the trigonometric roots of the characteristic polynomial.
WF_NN_FN void eigenvalues3(const double* s, double* values) {
    const double a[3][3]{{s[0], s[1], s[2]}, {s[1], s[3], s[4]}, {s[2], s[4], s[5]}};
    const double q = (a[0][0]+a[1][1]+a[2][2])/3;
    double b[3][3], squares = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            b[i][j] = a[i][j] - (i == j ? q : 0);
            squares += b[i][j]*b[i][j];
        }
    const double p = sqrt(squares/6), safe = p < 1e-300 ? 1e-300 : p;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) b[i][j] /= safe;
    const double det = b[0][0]*(b[1][1]*b[2][2]-b[1][2]*b[2][1]) - b[0][1]*(b[1][0]*b[2][2]-b[1][2]*b[2][0]) +
                       b[0][2]*(b[1][0]*b[2][1]-b[1][1]*b[2][0]);
    double r = det/2;
    r = r < -1 ? -1 : r > 1 ? 1 : r;
    const double phi = acos(r)/3;
    const double high = q + 2*p*cos(phi), low = q + 2*p*cos(phi + 2*3.14159265358979323846/3);
    values[0] = low;
    values[1] = 3*q-high-low;
    values[2] = high;
}

// A unit eigenvector of `value`: the largest cross product of two rows of A - value*I.
WF_NN_FN void eigenvector3(const double* s, double value, double* out) {
    const double m[3][3]{{s[0]-value, s[1], s[2]}, {s[1], s[3]-value, s[4]}, {s[2], s[4], s[5]-value}};
    double best[3]{0, 0, 0}, size = -1;
    const int pairs[3][2]{{0, 1}, {0, 2}, {1, 2}};
    for (const auto& pair : pairs) {
        double c[3];
        cross3(m[pair[0]], m[pair[1]], c);
        const double norm = sqrt(c[0]*c[0]+c[1]*c[1]+c[2]*c[2]);
        if (norm > size) {
            size = norm;
            for (int k = 0; k < 3; ++k) best[k] = c[k];
        }
    }
    double scale = 0, longest = -1;
    int row = 0;
    for (int i = 0; i < 3; ++i) {
        double length = 0;
        for (int j = 0; j < 3; ++j) {
            const double value_abs = fabs(m[i][j]);
            if (value_abs > scale) scale = value_abs;
            length += m[i][j]*m[i][j];
        }
        length = sqrt(length);
        if (length > longest) {
            longest = length;
            row = i;
        }
    }
    if (scale < 1e-300) scale = 1e-300;
    if (size <= 1e-10*scale*scale) {
        // A double eigenvalue leaves one row direction: any vector across it will do.
        int least = 0;
        for (int j = 1; j < 3; ++j)
            if (fabs(m[row][j]) < fabs(m[row][least])) least = j;
        const double axis[3]{least == 0 ? 1. : 0., least == 1 ? 1. : 0., least == 2 ? 1. : 0.};
        cross3(m[row], axis, best);
    }
    const double length = sqrt(best[0]*best[0]+best[1]*best[1]+best[2]*best[2]);
    if (length > 0) {
        for (int k = 0; k < 3; ++k) out[k] = best[k]/length;
    } else {
        out[0] = 1;
        out[1] = out[2] = 0;
    }
}

// A zero flank shifts a Gaussian-smoothed peak towards the supported side.
// Recover the vertex from positive samples on the dominant normal axis.
// Keep the blurred estimate unless the raw profile has a local maximum
// and the log-quadratic fit has a vertex in that maximum's voxel.
WF_NN_FN void refine_cut_peak(const float* raw, Size width, Size border, Size voxel, const float* n, float* pos) {
    int axis = 0;
    for (int k = 1; k < 3; ++k)
        if (fabsf(n[k]) > fabsf(n[axis])) axis = k;
    const Size stride[3]{1, width, width*width};
    const Size step = stride[axis];
    const float* p = raw + voxel;
    int shift = 0;
    if (p[step] > *p) shift = 1;
    if (*(p-step) > p[shift*long(step)]) shift = -1;
    const long peak = long((voxel/step)%width) + shift;
    if (peak < long(border) || peak >= long(width-border)) return;
    p += shift*long(step);
    if (!(*p > 0 && *p >= p[step] && *p >= *(p-step))) return;
    const float left = *(p-step), right = p[step];
    if (left > 0 && right > 0) {
        // A neighbouring cut can also contribute through transverse blur.
        bool gap = false;
        for (int k = 0; k < 3; ++k) {
            if (k == axis) continue;
            for (int side = -1; side <= 1; side += 2) {
                const float* q = p + side*long(stride[k]);
                if (*q > 0 && (*(q-step) == 0 || q[step] == 0)) gap = true;
            }
        }
        if (!gap) return;
    }
    const int start = left == 0 ? 0 : right == 0 ? -2 : -1;
    const float* samples = p + start*long(step);
    if (!(samples[0] > 0 && samples[step] > 0 && samples[2*step] > 0)) return;
    const float a = logf(samples[0]), b = logf(samples[step]), c = logf(samples[2*step]);
    const float curvature = a - 2*b + c;
    if (!(curvature < -1e-6f)) return;
    const float offset = float(start+1) + .5f*(a-c)/curvature;
    if (fabsf(offset) <= .5f)
        pos[axis] = float(peak) + offset;
}

// Measures one candidate voxel of one family. Writes thirteen values: the centre
// XYZ, the fibre direction, the sheet normal, the strength, the width along the
// normal, flags (1 contact, 2 other family stronger, 8 weak normal) and the slab
// eigenvalue ratio. `keep` is 0 for a voxel that is no ridge centre.
struct MeasureRidge {
    const float* original;
    Size border;
    const float *own, *other;      // blurred probability of this and of the other family
    const float *tangent, *slab;   // blurred gradient products [6, v]
    const std::uint32_t* at;       // candidate voxel index
    Size width;
    float slab_ratio, contact, bump;
    float* out;
    std::uint8_t* keep;
    float* margins;
    WF_NN_FN void operator()(Size i) const {
        const Size v = width*width*width, voxel = at[i];
        keep[i] = 0;
        if (margins) margins[i] = 2.f;  // Outside the range of probability differences.
        double a[6]{}, values[3]{}, vector[3]{};
        for (int k = 0; k < 6; ++k) a[k] = tangent[Size(k)*v+voxel];
        eigenvalues3(a, values);
        eigenvector3(a, values[0], vector);
        const float t[3]{float(vector[0]), float(vector[1]), float(vector[2])};
        for (int k = 0; k < 6; ++k) a[k] = slab[Size(k)*v+voxel];
        eigenvalues3(a, values);
        const double second_eig = values[1] < 1e-12 ? 1e-12 : values[1];
        const bool weak = !(values[2] >= double(slab_ratio)*second_eig);
        const float slab_score = float(values[2]/second_eig);
        eigenvector3(a, values[2], vector);
        float n[3]{float(vector[0]), float(vector[1]), float(vector[2])};
        const float along = n[0]*t[0]+n[1]*t[1]+n[2]*t[2];
        for (int k = 0; k < 3; ++k) n[k] = n[k]-along*t[k];
        const float length = sqrtf(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
        if (!(length > .8f)) return;
        for (int k = 0; k < 3; ++k) n[k] /= length;
        const Size vx = voxel % width, vy = (voxel / width) % width, vz = voxel / (width * width);
        float pos[3]{float(vx), float(vy), float(vz)};
        const float b[3]{n[1]*t[2]-n[2]*t[1], n[2]*t[0]-n[0]*t[2], n[0]*t[1]-n[1]*t[0]};
        float s0 = own[voxel], offset[2]{};
        // When measuring risk, include narrow losses as well as narrow wins.
        // The original inequalities still decide whether a node is retained.
        bool peak = true;
        float rival = 0;
        const float* axes[2]{b, n};
        for (int k = 0; k < 2; ++k) {
            const float* axis = axes[k];
            const float lo = sample(own, width, pos[0]-axis[0], pos[1]-axis[1], pos[2]-axis[2]);
            const float hi = sample(own, width, pos[0]+axis[0], pos[1]+axis[1], pos[2]+axis[2]);
            if (!(s0 >= lo && s0 > hi)) {
                if (!margins) return;
                peak = false;
            }
            if (lo > rival) rival = lo;
            if (hi > rival) rival = hi;
            float curve = lo-2*s0+hi;
            if (curve > -1e-6f) curve = -1e-6f;
            offset[k] = .5f*(lo-hi)/curve;
        }
        for (int sb = -1; sb <= 1; sb += 2)
            for (int sn = -1; sn <= 1; sn += 2) {
                const float value = sample(own, width, pos[0]+float(sb)*b[0]+float(sn)*n[0],
                                           pos[1]+float(sb)*b[1]+float(sn)*n[1], pos[2]+float(sb)*b[2]+float(sn)*n[2]);
                if (!(s0 >= value)) {
                    if (!margins) return;
                    peak = false;
                }
                if (value > rival) rival = value;
            }
        if (margins) margins[i] = s0 - rival;
        if (!peak) return;
        if (!(fabsf(offset[0]) <= .6f && fabsf(offset[1]) <= .6f)) return;
        for (int k = 0; k < 3; ++k) pos[k] = pos[k]+offset[0]*b[k]+offset[1]*n[k];
        refine_cut_peak(original, width, border, voxel, n, pos);
        s0 = sample(own, width, pos[0], pos[1], pos[2]);
        const float step = .5f;
        const int count = int(ceilf(contact/step));
        bool touching = false;
        float extent = 0;
        for (int side = -1; side <= 1; side += 2) {
            float low = s0, half = float(count)*step;
            bool found = false;
            for (int k = 1; k <= count; ++k) {
                const float reach = float(side)*float(k)*step;
                const float value = sample(own, width, pos[0]+reach*n[0], pos[1]+reach*n[1], pos[2]+reach*n[2]);
                if (value > low+bump*s0) touching = true;
                if (value < low) low = value;
                if (!found && value < .5f*s0) {
                    half = float(k)*step;
                    found = true;
                }
            }
            extent += half;
        }
        const bool stronger = sample(other, width, pos[0], pos[1], pos[2]) > s0;
        float* record = out + 13*i;
        for (int k = 0; k < 3; ++k) {
            record[k] = pos[k];
            record[3+k] = t[k];
            record[6+k] = n[k];
        }
        record[9] = s0;
        record[10] = extent;
        record[11] = float((touching ? 1 : 0) + (stronger ? 2 : 0) + (weak ? 8 : 0));
        record[12] = slab_score;
        keep[i] = 1;
    }
};

// out[i] = the record of the kept candidate index[i].
struct GatherRecords {
    const float* records;
    const std::uint32_t* index;
    Size width;
    float* out;
    WF_NN_FN void operator()(Size i) const {
        for (Size k = 0; k < width; ++k) out[i*width+k] = records[Size(index[i])*width+k];
    }
};

} // namespace wf::nn::op
