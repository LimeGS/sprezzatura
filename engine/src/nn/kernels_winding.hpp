#pragma once
// Kernels that reduce the winding-surface maps of one window to field nodes.
#include "kernels_ridge.hpp"
#include "kernels_tokens.hpp"

namespace wf::nn::op {

// One window of a batch: `n` in the padded maps and its own size.
struct Window {
    Size n, d, h, w, ph, pw;  // padded height and width; the window starts at the origin
    WF_NN_FN Size padded(Size i) const { return (i/(h*w)*ph + i/w%h)*pw + i%w; }
};

WF_NN_FN float surface(const Span& band, const Map& map, const Window& win, Size i, const std::uint8_t* ct,
                       int invalid) {
    float p = 1/(1+expf(-band.get(map.at(win.n, 0, win.padded(i)))));
    p = p < 0 ? 0 : p > 1 ? 1 : p;
    return ct && int(ct[i]) == invalid ? 0 : p;
}

// The model normal as a float64 unit vector, zero where it has no length.
WF_NN_FN void unit_normal(const Span& normal, const Map& map, const Window& win, Size i, double* out) {
    float raw[3], squares = 0;
    for (Size c = 0; c < 3; ++c) {
        raw[c] = normal.get(map.at(win.n, c, win.padded(i)));
        squares += raw[c]*raw[c];
    }
    float length = sqrtf(squares);
    if (length < 1e-6f) length = 1e-6f;
    double norm = 0;
    for (int c = 0; c < 3; ++c) {
        out[c] = double(raw[c]/length);
        norm += out[c]*out[c];
    }
    norm = sqrt(norm);
    for (int c = 0; c < 3; ++c) out[c] = norm > 1e-8 ? out[c]/(norm < 1e-12 ? 1e-12 : norm) : 0;
}

// Gradient of the phase as [3, d, h, w] in X, Y, Z order: central differences,
// one-sided on the faces.
struct PhaseGradient {
    Span phase;
    Map map;
    Window win;
    double hx, hy, hz;
    double* out;
    WF_NN_FN double value(Size z, Size y, Size x) const {
        return double(phase.get(map.at(win.n, 0, (z*win.ph+y)*win.pw+x)));
    }
    WF_NN_FN void operator()(Size i) const {
        const Size v = win.d*win.h*win.w, z = i/(win.h*win.w), y = i/win.w%win.h, x = i%win.w;
        const Size x0 = x ? x-1 : 0, x1 = x+1 < win.w ? x+1 : x, y0 = y ? y-1 : 0, y1 = y+1 < win.h ? y+1 : y;
        const Size z0 = z ? z-1 : 0, z1 = z+1 < win.d ? z+1 : z;
        out[i] = (value(z, y, x1)-value(z, y, x0))/(double(x1-x0)*hx);
        out[v+i] = (value(z, y1, x)-value(z, y0, x))/(double(y1-y0)*hy);
        out[2*v+i] = (value(z1, y, x)-value(z0, y, x))/(double(z1-z0)*hz);
    }
};

// Sum over one chunk of the surface probability times the agreement of the
// normal with the smoothed gradient. Its sign orients the doubtful normals.
struct Agreement {
    Span band, normal;
    Map band_map, normal_map;
    Window win;
    const std::uint8_t* ct;
    int invalid;
    const double* smooth;  // [3, v]
    Size length;
    double* partial;
    WF_NN_FN void operator()(Size chunk) const {
        const Size v = win.d*win.h*win.w, end = (chunk+1)*length < v ? (chunk+1)*length : v;
        double sum = 0;
        for (Size i = chunk*length; i < end; ++i) {
            double unit[3];
            unit_normal(normal, normal_map, win, i, unit);
            const double dot = unit[0]*smooth[i] + unit[1]*smooth[v+i] + unit[2]*smooth[2*v+i];
            const double p = double(surface(band, band_map, win, i, ct, invalid));
            sum += (p < 1e-3 ? 1e-3 : p)*dot;
        }
        partial[chunk] = sum;
    }
};

// The arrays of one field node: every `ratio`-th voxel of the window.
struct FieldNode {
    Span band, normal, phase, embedding;
    Map band_map, normal_map, phase_map, embedding_map;
    Window win;
    const std::uint8_t* ct;
    int invalid;
    const double *gradient, *smooth;  // [3, v]
    double fallback;
    Size ratio, nh, nw;               // node grid height and width
    Size ed, eh, ew, pd;              // embedding grid and padded depth
    float *probability, *aligned, *node_phase;
    double* node_gradient;
    std::uint16_t* node_embedding;
    const double* fallback_sign_ptr = nullptr;  // optional device sign pointer (zero D2H)
    const float* smooth_f32 = nullptr;          // optional FP32 smoothed gradient buffer
    unsigned int* nonfinite_flag = nullptr;     // optional device atomic flag

    // The embedding of one grid cell, normalised over its channels.
    WF_NN_FN float cell(Size c, Size z, Size y, Size x, float* scale, bool* known) const {
        const Size at = (z*eh+y)*ew+x;
        if (!*known) {
            float squares = 0;
            for (Size k = 0; k < embedding_map.c; ++k) {
                const float value = embedding.get(embedding_map.at(win.n, k, at));
                squares += value*value;
            }
            const float length = sqrtf(squares);
            *scale = 1/(length < 1e-6f ? 1e-6f : length);
            *known = true;
        }
        return embedding.get(embedding_map.at(win.n, c, at))**scale;
    }
    WF_NN_FN void operator()(Size node) const {
        const Size v = win.d*win.h*win.w;
        const Size z = node/(nh*nw)*ratio, y = node/nw%nh*ratio, x = node%nw*ratio, i = (z*win.h+y)*win.w+x;
        const float prob = surface(band, band_map, win, i, ct, invalid);
        const float ph = phase.get(phase_map.at(win.n, 0, win.padded(i)));
        probability[node] = prob;
        node_phase[node] = ph;
        double unit[3];
        unit_normal(normal, normal_map, win, i, unit);
        const double sx = smooth_f32 ? double(smooth_f32[i]) : smooth[i];
        const double sy = smooth_f32 ? double(smooth_f32[v+i]) : smooth[v+i];
        const double sz = smooth_f32 ? double(smooth_f32[2*v+i]) : smooth[2*v+i];
        const double dot = unit[0]*sx + unit[1]*sy + unit[2]*sz;
        const double fb = fallback_sign_ptr ? *fallback_sign_ptr : fallback;
        const double sign = fabs(dot) > 1e-6 ? (dot >= 0 ? 1. : -1.) : fb;
        double again[3], norm = 0;
        bool bad = !std::isfinite(prob) || !std::isfinite(ph);
        for (int c = 0; c < 3; ++c) {
            again[c] = double(float(unit[c]*sign));
            norm += again[c]*again[c];
            const double gv = gradient[Size(c)*v+i];
            node_gradient[3*node+Size(c)] = gv;
            if (!std::isfinite(gv)) bad = true;
        }
        norm = sqrt(norm);
        for (int c = 0; c < 3; ++c) {
            const float av = norm > 1e-8 ? float(again[c]/(norm < 1e-12 ? 1e-12 : norm)) : 0.f;
            aligned[3*node+Size(c)] = av;
            if (!std::isfinite(av)) bad = true;
        }
        // Embedding: resized to the padded window when its head runs at a lower resolution.
        const Size channels = embedding_map.c;
        const bool direct = ed == pd && eh == win.ph && ew == win.pw;
        Size z0 = z, z1 = z, y0 = y, y1 = y, x0 = x, x1 = x;
        float fz = 0, fy = 0, fx = 0;
        if (!direct) {
            linear_tap(z, ed, pd, &z0, &z1, &fz);
            linear_tap(y, eh, win.ph, &y0, &y1, &fy);
            linear_tap(x, ew, win.pw, &x0, &x1, &fx);
        }
        float scales[8];
        bool known[8]{false, false, false, false, false, false, false, false};
        if (direct) {
            for (Size c = 0; c < channels; ++c) {
                const std::uint16_t h = to_half(cell(c, z, y, x, scales, known));
                node_embedding[node*channels+c] = h;
                if ((h & 0x7c00) == 0x7c00) bad = true;
            }
        } else {
            const auto value = [&](Size c) {
                const float low = (cell(c, z0, y0, x0, scales, known)*(1-fx) + cell(c, z0, y0, x1, scales+1, known+1)*fx)*(1-fy) +
                                  (cell(c, z0, y1, x0, scales+2, known+2)*(1-fx) + cell(c, z0, y1, x1, scales+3, known+3)*fx)*fy;
                const float high = (cell(c, z1, y0, x0, scales+4, known+4)*(1-fx) + cell(c, z1, y0, x1, scales+5, known+5)*fx)*(1-fy) +
                                   (cell(c, z1, y1, x0, scales+6, known+6)*(1-fx) + cell(c, z1, y1, x1, scales+7, known+7)*fx)*fy;
                return low*(1-fz) + high*fz;
            };
            float squares = 0;
            for (Size c = 0; c < channels; ++c) {
                const float e = value(c);
                squares += e*e;
            }
            const float length = sqrtf(squares);
            const float scale = 1/(length < 1e-6f ? 1e-6f : length);
            for (Size c = 0; c < channels; ++c) {
                const std::uint16_t h = to_half(value(c)*scale);
                node_embedding[node*channels+c] = h;
                if ((h & 0x7c00) == 0x7c00) bad = true;
            }
        }
        if (bad && nonfinite_flag) *nonfinite_flag = 1u;
    }
};

} // namespace wf::nn::op
