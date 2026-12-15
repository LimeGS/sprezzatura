// CPU reference backend: plain float32 arithmetic on host memory. It defines
// the expected result of every operation; it is not tuned for speed.
#include "engine.hpp"

#include <cstdlib>
#include <new>
#include <thread>

namespace wf::nn {
namespace {

std::size_t workers() {
    static const std::size_t count = [] {
        std::size_t n = std::min<std::size_t>(std::max(1u, std::thread::hardware_concurrency()), 32);
        if (const char* text = std::getenv("SPREZZATURA_NN_THREADS")) {
            char* end = nullptr;
            const auto asked = std::strtoul(text, &end, 10);
            if (end != text && !*end && asked >= 1 && asked <= 256) n = asked;
        }
        return n;
    }();
    return count;
}

// Calls body(first, end) on disjoint ranges that cover [0, count).
template<class F> void ranges(std::size_t count, std::size_t grain, const F& body) {
    const std::size_t parts = std::min(workers(), std::max<std::size_t>(1, count/std::max<std::size_t>(grain, 1)));
    if (parts <= 1) {
        body(std::size_t(0), count);
        return;
    }
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(parts);
    for (std::size_t t = 0; t < parts; ++t)
        pool.emplace_back([&, t] {
            try { body(count*t/parts, count*(t+1)/parts); } catch (...) { errors[t] = std::current_exception(); }
        });
    for (auto& thread : pool) thread.join();
    for (auto& error : errors)
        if (error) std::rethrow_exception(error);
}

struct Weights {
    Array weight;
    std::vector<float> bias;
};

struct CpuExec {
    static constexpr bool native_convolution = false;

    std::shared_ptr<void> allocate(std::size_t bytes) {
        void* p = ::operator new(std::max<std::size_t>(bytes, 1), std::align_val_t(64));
        return {p, [](void* q) { ::operator delete(q, std::align_val_t(64)); }};
    }
    template<class F> void run(std::size_t count, const F& kernel) const {
        ranges(count, 2048, [&](std::size_t first, std::size_t end) {
            for (std::size_t i = first; i < end; ++i) kernel(i);
        });
    }
    void write(void* device, const void* host, std::size_t bytes) { std::memcpy(device, host, bytes); }
    void read(void* host, const void* device, std::size_t bytes) { std::memcpy(host, device, bytes); }
    void wait() {}
    std::string describe() const { return "cpu reference"; }

    std::shared_ptr<void> convolution(const Layer&, const Array& weight, const Array* bias, bool, bool) {
        auto state = std::make_shared<Weights>();
        state->weight = weight;
        if (bias) state->bias = bias->data;
        return state;
    }
    void convolve(const Layer& layer, const float* x, Shape xs, float* y, Shape ys) const {
        const auto& state = *static_cast<const Weights*>(layer.state.get());
        const float* weight = state.weight.data.data();
        const long kd = layer.kernel[0], kh = layer.kernel[1], kw = layer.kernel[2];
        const long sd = layer.stride[0], sh = layer.stride[1], sw = layer.stride[2];
        const long pd = layer.pad[0], ph = layer.pad[1], pw = layer.pad[2];
        const long dd = layer.dilation[0], dh = layer.dilation[1], dw = layer.dilation[2];
        const long D = long(xs.d), H = long(xs.h), W = long(xs.w), OD = long(ys.d), OH = long(ys.h), OW = long(ys.w);
        const std::size_t taps = std::size_t(kd*kh*kw);
        ranges(ys.n*ys.c, 1, [&](std::size_t first, std::size_t end) {
            for (std::size_t item = first; item < end; ++item) {
                const std::size_t n = item/ys.c, oc = item%ys.c;
                float* out = y + item*ys.voxels();
                std::fill(out, out+ys.voxels(), state.bias.empty() ? 0.f : state.bias[oc]);
                for (std::size_t ic = 0; ic < xs.c; ++ic) {
                    const float* in = x + (n*xs.c+ic)*xs.voxels();
                    const float* w = weight + (layer.transposed ? ic*ys.c+oc : oc*xs.c+ic)*taps;
                    for (long a = 0; a < kd; ++a)
                        for (long b = 0; b < kh; ++b)
                            for (long c = 0; c < kw; ++c) {
                                const float tap = w[(a*kh+b)*kw+c];
                                if (layer.transposed) {
                                    for (long z = 0; z < D; ++z)
                                        for (long yy = 0; yy < H; ++yy) {
                                            const float* row = in + (z*H+yy)*W;
                                            float* target = out + ((z*sd+a)*OH + yy*sh+b)*OW + c;
                                            for (long xx = 0; xx < W; ++xx) target[xx*sw] += tap*row[xx];
                                        }
                                    continue;
                                }
                                // Output columns whose input column lies inside the row.
                                const long shift = c*dw-pw;
                                const long lo = shift >= 0 ? 0 : (-shift+sw-1)/sw;
                                const long hi = W-1-shift < 0 ? -1 : std::min(OW-1, (W-1-shift)/sw);
                                for (long z = 0; z < OD; ++z) {
                                    const long iz = z*sd-pd+a*dd;
                                    if (iz < 0 || iz >= D) continue;
                                    for (long yy = 0; yy < OH; ++yy) {
                                        const long iy = yy*sh-ph+b*dh;
                                        if (iy < 0 || iy >= H) continue;
                                        const float* row = in + (iz*H+iy)*W + shift;
                                        float* target = out + (z*OH+yy)*OW;
                                        for (long xx = lo; xx <= hi; ++xx) target[xx] += tap*row[xx*sw];
                                    }
                                }
                            }
                }
            }
        });
    }
    // The CPU backend has no fused attention.
    bool attend(const void*, const void*, const void*, void*, std::size_t, std::size_t, std::size_t, std::size_t,
                float) const {
        return false;
    }
    // For each of `batch` matrices: c[m, n] = alpha * a[m, k] * b, with b as [n, k] (transposed) or [k, n].
    // The matrices of one operand lie `stride` elements apart. `narrow` operands and results are float16.
    void product(const void* a_data, std::size_t a_stride, const void* b_data, std::size_t b_stride, void* c_data,
                 std::size_t c_stride, std::size_t batch, std::size_t m, std::size_t n, std::size_t k,
                 bool transposed, float alpha, bool narrow, bool narrow_result) const {
        const op::Real a{const_cast<void*>(a_data), narrow}, b{const_cast<void*>(b_data), narrow}, c{c_data, narrow_result};
        ranges(batch*m, 1, [&](std::size_t first, std::size_t end) {
            std::vector<float> left(k), row(n);
            for (std::size_t item = first; item < end; ++item) {
                const std::size_t i = item%m, at = item/m, right = at*b_stride;
                for (std::size_t t = 0; t < k; ++t) left[t] = a.get(at*a_stride + i*k + t);
                if (transposed) {
                    for (std::size_t j = 0; j < n; ++j) {
                        float sum = 0;
                        for (std::size_t t = 0; t < k; ++t) sum += left[t]*b.get(right+j*k+t);
                        row[j] = alpha*sum;
                    }
                } else {
                    std::fill(row.begin(), row.end(), 0.f);
                    for (std::size_t t = 0; t < k; ++t) {
                        const float scale = alpha*left[t];
                        for (std::size_t j = 0; j < n; ++j) row[j] += scale*b.get(right+t*n+j);
                    }
                }
                for (std::size_t j = 0; j < n; ++j) c.set(at*c_stride + i*n + j, row[j]);
            }
        });
    }
};

} // namespace

std::unique_ptr<Backend> make_cpu_backend(const std::string& precision, const std::string& layout) {
    need(precision == "fp32" || precision == "bf16", "precision is fp32 or bf16");
    need(layout == "first" || layout == "last", "layout is first or last");
    return std::make_unique<Engine<CpuExec>>(precision == "bf16", layout == "last");
}

std::unique_ptr<Backend> profiled(std::unique_ptr<Backend> inner);

static std::unique_ptr<Backend> plain_backend(const std::string& device, const std::string& precision,
                                              const std::string& layout) {
    if (device == "cpu") return make_cpu_backend(precision, layout);
    need(device.rfind("cuda:", 0) == 0 && device.size() > 5 && device.size() <= 8 &&
         device.find_first_not_of("0123456789", 5) == std::string::npos, "device is cpu or cuda:N");
#ifdef WF_NN_CUDA
    return make_cuda_backend(std::stoi(device.substr(5)), precision, layout);
#else
    need(false, "this build has no CUDA backend");
    return nullptr;
#endif
}

std::unique_ptr<Backend> make_backend(const std::string& device, const std::string& precision,
                                      const std::string& layout) {
    auto backend = plain_backend(device, precision, layout);
    const char* profile = std::getenv("SPREZZATURA_NN_PROFILE");
    return profile && std::string(profile) == "1" ? profiled(std::move(backend)) : std::move(backend);
}

} // namespace wf::nn
