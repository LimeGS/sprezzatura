#pragma once
// Kernels of the surface model: float32 projections,
// phase alignment, pooled phasor statistics and the normal of the
// orientation tensor.
#include "kernels.hpp"

namespace wf::nn::op {

// Raw uint8 values and their squares sum exactly in double for a CT cube.
struct NonzeroMoments {
    Span x;
    Size voxels, chunks, length;
    double* partial;
    WF_NN_FN void operator()(Size i) const {
        const Size start = i/chunks*voxels, first = i%chunks*length;
        double count = 0, sum = 0, squares = 0;
        for (Size j = first; j < voxels && j < first+length; ++j) {
            const double v = x.get(start+j);
            count += v != 0;
            sum += v;
            squares += v*v;
        }
        partial[3*i] = count;
        partial[3*i+1] = sum;
        partial[3*i+2] = squares;
    }
};

struct NonzeroStats {
    const double* partial;
    Size chunks;
    double* stats;
    WF_NN_FN void operator()(Size n) const {
        double count = 0, sum = 0, squares = 0;
        for (Size i = n*chunks; i < (n+1)*chunks; ++i) {
            count += partial[3*i];
            sum += partial[3*i+1];
            squares += partial[3*i+2];
        }
        const double mean = count ? sum/count : 0;
        // Center the integer sums before division to retain small deviations near 255.
        const double center = floor(mean+0.5);
        const double centered = squares-center*(2*sum-center*count);
        const double variance = count ? centered/count-(mean-center)*(mean-center) : 0;
        stats[2*n] = mean;
        stats[2*n+1] = 1/sqrt(variance > 1e-12 ? variance : 1e-12);
    }
};

struct NonzeroZscore {
    Span x;
    Size voxels;
    const double* stats;
    WF_NN_FN void operator()(Size i) const {
        const double v = x.get(i);
        const Size k = 2*(i/voxels);
        if (v != 0) x.set(i, float((v-stats[k])*stats[k+1]));
    }
};

// y[n, o, v] = bias[o] + sum over c of weight[o, c] * x[n, c, v]; item is a channel-first index of y.
struct Project {
    Span x;
    Map map;
    const float *weight, *bias;
    Size out;
    float* y;
    WF_NN_FN void operator()(Size i) const {
        const Size vi = i%map.v, o = i/map.v%out, n = i/(map.v*out);
        float sum = bias ? bias[o] : 0;
        for (Size c = 0; c < map.c; ++c) sum += weight[o*map.c+c]*x.get(map.at(n, c, vi));
        y[i] = sum;
    }
};

// Subtracts values[n] or values[n*c + channel], in storage order.
struct Shift {
    Span x;
    Map map;
    const float* values;
    bool by_channel;
    WF_NN_FN void operator()(Size i) const {
        const Size n = i/(map.c*map.v), rest = i%(map.c*map.v), ci = map.last ? rest%map.c : rest/map.v;
        x.set(i, x.get(i) - values[by_channel ? n*map.c+ci : n]);
    }
};

// Mean over the box of each output cell, with the bins of adaptive average
// pooling: item is a channel-first index of the output.
struct AreaPool {
    Span x;
    Map map;
    Size d, h, w, od, oh, ow;
    float* out;
    WF_NN_FN void operator()(Size i) const {
        const Size cells = od*oh*ow, cell = i%cells, ci = i/cells%map.c, n = i/(cells*map.c);
        const Size z = cell/(oh*ow), y = cell/ow%oh, xx = cell%ow;
        const Size z0 = z*d/od, z1 = ((z+1)*d+od-1)/od, y0 = y*h/oh, y1 = ((y+1)*h+oh-1)/oh;
        const Size x0 = xx*w/ow, x1 = ((xx+1)*w+ow-1)/ow;
        double sum = 0;
        for (Size a = z0; a < z1; ++a)
            for (Size b = y0; b < y1; ++b)
                for (Size c = x0; c < x1; ++c) sum += double(x.get(map.at(n, ci, (a*h+b)*w+c)));
        out[i] = float(sum/double((z1-z0)*(y1-y0)*(x1-x0)));
    }
};

WF_NN_FN float sigmoid(float x) { return 1/(1+expf(-x)); }

// The ridge weight of the phase alignment: max(p - 1/2, 0)^2.
WF_NN_FN float ridge_weight(float p) {
    const float over = p > .5f ? p-.5f : 0.f;
    return over*over;
}

constexpr float TURN = 6.283185307179586f;

// Weighted circular sums of one chunk of one sample: item = sample*chunks + chunk.
struct PhaseSums {
    Span phase, band;
    Map phase_map, band_map;
    Size chunks, length;
    double* partial;  // [items, 3]: sine, cosine, weight
    WF_NN_FN void operator()(Size i) const {
        const Size n = i/chunks, chunk = i%chunks, v = phase_map.v;
        const Size end = (chunk+1)*length < v ? (chunk+1)*length : v;
        double sine = 0, cosine = 0, weight = 0;
        for (Size vi = chunk*length; vi < end; ++vi) {
            const float w = ridge_weight(sigmoid(band.get(band_map.at(n, 0, vi))));
            if (w == 0) continue;
            const float angle = TURN*phase.get(phase_map.at(n, 0, vi));
            sine += double(w*sinf(angle));
            cosine += double(w*cosf(angle));
            weight += double(w);
        }
        partial[3*i] = sine;
        partial[3*i+1] = cosine;
        partial[3*i+2] = weight;
    }
};

// Cosine and sine of the base phase in turns: item = sample*voxels + voxel.
struct Carrier {
    Span base;
    Map map;
    float *cosine, *sine;
    WF_NN_FN void operator()(Size i) const {
        const float angle = TURN*base.get(map.at(i/map.v, 0, i%map.v));
        cosine[i] = cosf(angle);
        sine[i] = sinf(angle);
    }
};

// Pooled phasor statistics of one cell and one quantity:
// item = (sample*quantities + quantity)*cells + cell. Quantities: the real
// part, the imaginary part and the mean of the four cues (ridge weight, band
// probability, standardised CT, one), the foreground share, then the real
// and the imaginary part of every feature channel.
struct PhasorPool {
    Span features, ct, raw, band;
    Map features_map, ct_map, raw_map, band_map;
    const float *cosine, *sine;  // [n, v]
    Size side, grid;
    float* out;
    WF_NN_FN float cue(Size k, Size n, Size vi) const {
        if (k == 3) return 1;
        if (k == 2) return ct.get(ct_map.at(n, 0, vi));
        const float p = sigmoid(band.get(band_map.at(n, 0, vi)));
        return k == 1 ? p : ridge_weight(p);
    }
    WF_NN_FN void operator()(Size i) const {
        const Size cells = grid*grid*grid, quantities = 13 + 2*features_map.c, step = side/grid;
        const Size cell = i%cells, q = i/cells%quantities, n = i/(cells*quantities);
        const Size z0 = cell/(grid*grid)*step, y0 = cell/grid%grid*step, x0 = cell%grid*step;
        double sum = 0;
        for (Size a = z0; a < z0+step; ++a)
            for (Size b = y0; b < y0+step; ++b)
                for (Size c = x0; c < x0+step; ++c) {
                    const Size vi = (a*side+b)*side+c, at = n*side*side*side+vi;
                    float value = 0.0f;
                    if (q < 4) value = cue(q, n, vi)*cosine[at];
                    else if (q < 8) value = cue(q-4, n, vi)*sine[at];
                    else if (q < 12) value = cue(q-8, n, vi);
                    else if (q == 12) value = raw.get(raw_map.at(n, 0, vi)) > 0 ? 1.f : 0.f;
                    else if (q < 13+features_map.c) value = features.get(features_map.at(n, q-13, vi))*cosine[at];
                    else value = features.get(features_map.at(n, q-13-features_map.c, vi))*sine[at];
                    sum += double(value);
                }
        out[i] = float(sum/double(step*step*step));
    }
};

// Unit eigenvector of the largest eigenvalue of the traceless symmetric
// tensor (q_zz, q_yy, q_zy, q_zx, q_yx), written as a normal in X, Y, Z order.
// Item = sample*voxels + voxel. The closed form follows the published model.
struct OrientationNormal {
    Span q;
    Map map;
    float* out;  // [n, 3, v]
    WF_NN_FN void operator()(Size i) const {
        const Size n = i/map.v, vi = i%map.v;
        const float zz = q.get(map.at(n, 0, vi)), yy = q.get(map.at(n, 1, vi)), zy = q.get(map.at(n, 2, vi));
        const float zx = q.get(map.at(n, 3, vi)), yx = q.get(map.at(n, 4, vi)), xx = -(zz+yy);
        const float p2 = zz*zz + yy*yy + xx*xx + 2*(zy*zy + zx*zx + yx*yx);
        const float sixth = p2*(1.f/6);
        const float p = sqrtf(sixth > 1e-14f ? sixth : 1e-14f), inv = 1/p;
        const float b00 = zz*inv, b11 = yy*inv, b22 = xx*inv, b01 = zy*inv, b02 = zx*inv, b12 = yx*inv;
        const float det = b00*(b11*b22 - b12*b12) - b01*(b01*b22 - b12*b02) + b02*(b01*b12 - b11*b02);
        float r = .5f*det;
        r = r < -1 ? -1 : r > 1 ? 1 : r;
        const float top = p2 < 1e-12f ? 0.f : 2*p*cosf(acosf(r)*(1.f/3));
        const float r0[3]{zz-top, zy, zx}, r1[3]{zy, yy-top, yx}, r2[3]{zx, yx, xx-top};
        const float c0[3]{r0[1]*r1[2]-r0[2]*r1[1], r0[2]*r1[0]-r0[0]*r1[2], r0[0]*r1[1]-r0[1]*r1[0]};
        const float c1[3]{r0[1]*r2[2]-r0[2]*r2[1], r0[2]*r2[0]-r0[0]*r2[2], r0[0]*r2[1]-r0[1]*r2[0]};
        const float c2[3]{r1[1]*r2[2]-r1[2]*r2[1], r1[2]*r2[0]-r1[0]*r2[2], r1[0]*r2[1]-r1[1]*r2[0]};
        const float n0 = c0[0]*c0[0]+c0[1]*c0[1]+c0[2]*c0[2], n1 = c1[0]*c1[0]+c1[1]*c1[1]+c1[2]*c1[2];
        const float n2 = c2[0]*c2[0]+c2[1]*c2[1]+c2[2]*c2[2];
        const float* best = n0 >= n1 ? c0 : c1;
        float length = n0 > n1 ? n0 : n1;
        if (n2 > length) {
            best = c2;
            length = n2;
        }
        float zyx[3]{1, 0, 0};
        if (length > 1e-18f) {
            const float scale = 1/sqrtf(length);
            for (int k = 0; k < 3; ++k) zyx[k] = best[k]*scale;
        }
        out[(n*3)*map.v+vi] = zyx[2];
        out[(n*3+1)*map.v+vi] = zyx[1];
        out[(n*3+2)*map.v+vi] = zyx[0];
    }
};

} // namespace wf::nn::op
