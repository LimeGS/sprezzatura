#pragma once
// The manifest describes a topologically ordered, bias-free convolutional
// graph. Only the last pointwise projection has a bias. Batch size is one.
#include "fiber9_packed.hpp"
#include <numeric>

namespace wf::nn::fiber9 {
using flow::Json;
using Clock = std::chrono::steady_clock;
using Timings = std::map<std::string,double>;

inline double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

class Blob {
    std::string_view remaining;
public:
    explicit Blob(std::string_view data) : remaining(data) {}
    bool done() const { return remaining.empty(); }
    template<class T> std::vector<T> read(Size n) {
        require(n <= remaining.size()/sizeof(T), "truncated weights");
        std::vector<T> out(n);
        if (n) std::memcpy(out.data(),remaining.data(),n*sizeof(T));
        remaining.remove_prefix(n*sizeof(T));
        return out;
    }
    std::vector<float> floats(Size n, bool rounded = false) {
        auto v = read<float>(n);
        for (float x : v)
            if (!std::isfinite(x) || (rounded && bf16(x) != x))
                throw std::runtime_error("invalid float or unrounded BF16 weight");
        return v;
    }
};

struct Node {
    std::string id, kind, precision;
    Size src = 0, skip = 0, groups = 0;
    Shape out;
    Product product;
    Buffer weight, bias;
    Size packed_bytes = 0;
    Act act = Act::none;
    float eps = 0;

    // Verify redundant metadata against the executable program. Only scale
    // factors from the pinned blob are used at inference, never recomputed.
    bool check_profile(const Json& profile) const {
        const std::string fallback = kind == "head" ? "fp32" : "bf16";
        if (!profile.has(id)) {
            require(precision == fallback, "missing profile override for " + id);
            return false;
        }
        const auto& policy = profile.at(id);
        const auto selected = [&](const char* key) {
            return policy.has(key) ? policy.at(key).str() : fallback;
        };
        const bool packed = kind == "conv" && precision != "bf16";
        for (const auto& [key,value] : policy.object()) {
            const bool basic = kind == "conv" ? key == "weights" || key == "activations" : key == "precision";
            const bool extra = key == "weight_clip" || key == "activation_clip" ||
                key == "smoothquant_alpha" || key == "smoothquant_pow2" || key == "input_max";
            require(basic || (packed && extra), "unsupported precision field " + key);
        }
        if (kind != "conv") {
            require(selected("precision") == precision, "inconsistent operation precision");
            return false;
        }
        require(selected("weights") == precision && selected("activations") == precision,
                "precision profile does not match convolution");
        if (!packed) return false;
        const auto fraction = [&](const char* key) {
            const double f = policy.has(key) ? policy.at(key).number() : 1.;
            require(f >= std::numeric_limits<float>::min() && f <= 1, "invalid clip fraction");
            return float(f);
        };
        fraction("weight_clip");
        require(fraction("activation_clip") == product.clip, "clip does not match precision profile");
        const bool smooth = policy.has("smoothquant_alpha") && !policy.at("smoothquant_alpha").is_null();
        require(!policy.has("smoothquant_pow2") || !policy.at("smoothquant_pow2").boolean() || smooth,
                "power-of-two smoothing needs alpha");
        if (smooth) {
            const auto alpha = policy.at("smoothquant_alpha").number();
            const auto& maxima = policy.at("input_max").array();
            require(alpha >= 0 && alpha <= 1 && maxima.size() == out.c, "invalid SmoothQuant calibration");
            for (const auto& entry : maxima) {
                const double f = entry.number();
                require(f >= 0 && f <= std::numeric_limits<float>::max(), "invalid calibration maximum");
            }
        }
        return smooth;
    }

    void convolution(const Json& spec, Backend& b, Blob& blob, bool cuda, Layer& stem, bool smooth) {
        const Size in = spec.at("in").size_value(), m = spec.at("out").size_value();
        const Size k = spec.at("kernel").size_value(), s = spec.at("stride").size_value();
        const Size p = spec.at("padding").size_value();
        require(in == out.c && m && m%8 == 0 && m <= 512 && (k == 1 || k == 3) && (s == 1 || s == 2)
                && p == k/2 && out.d%s == 0, "invalid convolution " + id);
        const Size d = out.d/s, cols = in*k*k*k;
        out = {1,m,d,d,d};
        require(!spec.has("bias") || !spec.at("bias").boolean(), "unexpected convolution bias");
        auto& l = product.layer;
        l.in = in;
        l.out = m;
        l.precision_name = id;
        l.stride.fill(int(s));
        l.pad.fill(int(p));
        l.kernel.fill(int(k));
        if (precision == "bf16") {
            require(product.clip == 1, "BF16 cannot clip");
            const Array w{{m,in,k,k,k},blob.floats(m*cols,true)};
            l = b.convolution(w,nullptr,l.stride,l.pad,false);
            if (!stem.state) stem = l;
        } else {
            const bool four = precision == "nvfp4";
            product.four = four;
            require((four || precision == "fp8") && m%8 == 0 && cols%(four ? 32 : 16) == 0
                    && (!four || (k == 1 && s == 1)), "unsupported packed convolution " + id);
            Encoding bytes;
            bytes.codes = blob.read<Byte>(m*cols/(four ? 2 : 1));
            bytes.factor = blob.floats(m);
            bytes.smooth = blob.floats(in);
            if (four) bytes.sf = blob.read<Byte>(padded(m,128)*padded(cols/16,4));
            if (!smooth) {
                for (float scale : bytes.smooth) require(scale == 1, "unexpected smoothing factors");
                bytes.smooth.clear();
            }
            packed_bytes = bytes.codes.size()+bytes.sf.size()+(m+bytes.smooth.size())*sizeof(float);
            product.bind(b,cuda,stem,bytes);
        }
        l.precision_name = id;
    }

    // A live skip may also feed a later branch. Only mutate an operand once
    // all other consumers are finished. Cast on device, never via the host.
    Tensor run(Backend& b, Tensor x, const Tensor& other, bool shared) const {
        const bool half = precision == "bf16";
        if (kind == "conv") {
            if (!x.half) x = b.cast_copy(x,true);
            return product.run(b,x);
        }
        if (kind == "head") {
            if (half && !x.half) x = b.cast_copy(x,true);
            x = b.project(x,weight,bias);
        } else {
            if ((!half && x.half) || (shared && kind != "resize"))
                x = b.cast_copy(x,half && x.half);
            if (kind == "resize") x = b.resize(x,{out.d,out.h,out.w});
            else if (kind == "norm") b.group_norm(x,groups,weight,bias,eps,act);
            else b.add(x,other,{},Act::none);
        }
        return half == x.half ? x : b.cast_copy(x,half);
    }
};

// Authenticate the meaning of the configuration as well as the byte stream.
// Validate the v1 encoder/decoder topology before allocating device weights.
// Precision overrides do not change the set of operations or their identifiers.
inline void check_program(const Json::List& ops, const Json::List& widths, const Json::List& depths, Size expansion) {
    Size pos = 0;
    std::string last = "input";
    const auto next = [&](const std::string& name, const char* kind) -> const Json& {
        require(pos < ops.size(), "incomplete graph");
        const auto& spec = ops[pos++];
        require(spec.at("id").str() == name && spec.at("op").str() == kind && spec.at("src").str() == last,
                "graph differs from configuration at " + name);
        last = name;
        return spec;
    };
    const auto pair = [&](const std::string& name, Size width, Size k = 3, Size stride = 1, bool silu = true) {
        const auto& conv = next(name,"conv");
        require(conv.at("out").size_value() == width && conv.at("kernel").size_value() == k &&
                conv.at("stride").size_value() == stride, "inconsistent convolution " + name);
        const auto& norm = next(name+"_n","norm");
        require(norm.at("groups").size_value() == std::gcd(width/8,Size(16)) && norm.at("eps").number() == 1e-5 &&
                norm.at("act").str() == (silu ? "silu" : "none"), "inconsistent normalization " + name);
    };
    const auto residual = [&](const std::string& name, Size width) {
        const auto skip = last;
        pair(name+"_spatial",width);
        pair(name+"_expand",width*expansion,1);
        pair(name+"_reduce",width,1,1,false);
        require(next(name+"_sum","add").at("skip").str() == skip, "inconsistent residual");
    };
    std::vector<std::string> skips;
    pair("stem",widths.front().size_value());
    for (Size i = 0; i < widths.size(); ++i) {
        const auto width = widths[i].size_value();
        const auto level = std::to_string(i);
        if (i) pair("down"+level,width,3,2);
        for (Size j = 0; j < depths[i].size_value(); ++j)
            residual("enc"+level+"_"+std::to_string(j),width);
        skips.push_back(last);
    }
    for (Size level = widths.size()-1; level; --level) {
        const Size i = level-1, width = widths[i].size_value();
        const auto index = std::to_string(i);
        pair("proj"+index,width,1,1,false);
        next("up"+index,"resize");
        require(next("skip"+index,"add").at("skip").str() == skips[i], "inconsistent decoder skip");
        if (depths[i].size_value()) residual("dec"+index,width);
    }
    pair("refine",widths.front().size_value());
    next("head","head");
    require(pos == ops.size(), "unexpected graph suffix");
}

class Graph {
    Backend& backend;
    Layer stem;
    std::vector<Node> nodes;
    std::vector<Size> references;
public:
    Shape input;
    Size quantized = 0, packed_bytes = 0;

    Graph(Backend& b, const Json& manifest, std::string_view data, bool cuda, bool trace = false) : backend(b) {
        const Size side = manifest.at("side").size_value();
        const auto& config = manifest.at("config");
        const auto& widths = config.at("widths").array();
        const auto& depths = config.at("depths").array();
        require(!widths.empty() && widths.size() <= 4 && widths.size() == depths.size(), "invalid hierarchy");
        const Size expansion = config.at("expansion").size_value();
        require(expansion && expansion <= 4, "invalid expansion");
        require(side >= 8 && side <= (trace ? 384u : 192u) && side%(Size(1) << (widths.size()-1)) == 0, "invalid side");
        for (Size i = 0; i < widths.size(); ++i) {
            const Size width = widths[i].size_value();
            require(width && width%8 == 0 && width <= 512/expansion && depths[i].size_value() <= 8, "invalid level");
            // cuDNN takes signed 32-bit element strides even on 64-bit hosts.
            const Size d = side >> i;
            const Size channels = width * (depths[i].size_value() ? expansion : 1);
            // Only the trace worker can opt into the wide BF16 pointwise
            // expansion. cuBLAS takes dimensions (64,V,32) or (32,V,64)
            // and the normalization kernels index with size_t. Every spatial
            // convolution and every cuDNN fallback retains the int32 guard.
            const bool wide = trace && side==384 && i==0 && width==32 && expansion==2 &&
                              manifest.at("profile").object().empty();
            const Size bound = Size(std::numeric_limits<int>::max());
            require(width*d*d*d <= bound && (channels*d*d*d <= bound || wide),
                    "tensor stride exceeds cuDNN limit");
        }
        input = {1,1,side,side,side};
        const auto& ops = manifest.at("ops").array();
        require(!ops.empty() && ops.size() <= 2048, "invalid operation count");
        check_program(ops,widths,depths,expansion);
        const auto& profile = manifest.at("profile");
        require(profile.is_object(), "invalid profile");
        Blob blob(data);
        std::map<std::string,Size> indices{{"input",0}};
        references.resize(ops.size()+1);
        nodes.reserve(ops.size());
        const auto source = [&](const Json& key) {
            auto it = indices.find(key.str());
            require(it != indices.end(), "unknown or forward reference");
            ++references[it->second];
            return it->second;
        };
        const auto shape = [&](Size index) { return index ? nodes.at(index-1).out : input; };
        for (const auto& spec : ops) {
            Node node;
            node.id = spec.at("id").str();
            require(!node.id.empty() && node.id.size() <= 128 && !indices.contains(node.id) &&
                    node.id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
                        == std::string::npos, "invalid or duplicate operation id");
            node.src = source(spec.at("src"));
            node.out = shape(node.src);
            node.kind = spec.at("op").str();
            node.precision = spec.at("precision").str();
            if (spec.has("activation_clip")) node.product.clip = float(spec.at("activation_clip").number());
            const bool smooth = node.check_profile(profile);
            const bool half = node.precision == "bf16";
            if (trace && side>192 && node.kind=="conv") require(half, "wide trace requires BF16 convolutions");
            const Size channels = node.out.c;
            require((node.kind == "head") == (nodes.size()+1 == ops.size()), "expected one final head");
            if (node.kind == "conv") {
                node.convolution(spec,b,blob,cuda,stem,smooth);
                if (!half) ++quantized;
                packed_bytes += node.packed_bytes;
            } else {
                require(half || node.precision == "fp32", "unsupported operation precision");
                if (node.kind == "norm") {
                    node.groups = spec.at("groups").size_value();
                    node.eps = float(spec.at("eps").number());
                    const auto& act = spec.at("act").str();
                    require(spec.at("channels").size_value() == channels && node.groups && channels%node.groups == 0
                            && node.eps > 0 && std::isfinite(node.eps)
                            && (act == "silu" || act == "none"), "invalid normalization");
                    node.act = act == "silu" ? Act::silu : Act::none;
                    node.weight = b.floats(blob.floats(channels));
                    node.bias = b.floats(blob.floats(channels));
                } else if (node.kind == "add") {
                    node.skip = source(spec.at("skip"));
                    require(node.out == shape(node.skip), "residual shape mismatch");
                } else if (node.kind == "resize") {
                    const Size d = 2*node.out.d;
                    require(d <= side, "invalid resize");
                    node.out = {1,channels,d,d,d};
                } else if (node.kind == "head") {
                    require(spec.at("in").size_value() == channels && spec.at("out").size_value() == 16 &&
                            node.out.d == side, "invalid output projection");
                    node.out.c = 16;
                    node.weight = b.floats(blob.floats(16*channels,half));
                    node.bias = b.floats(blob.floats(16,half));
                } else throw std::runtime_error("unknown Fiber9Q operation");
            }
            indices.emplace(node.id,nodes.size()+1);
            nodes.push_back(std::move(node));
        }
        require(blob.done(), "unexpected trailing weight bytes");
        for (const auto& [name,policy] : profile.object())
            require(name != "input" && indices.contains(name), "unknown operation in precision profile");
        for (Size i = 0; i < nodes.size(); ++i) require(references[i] > 0, "unused graph branch");
        for (const auto& name : config.at("protect").array()) {
            const auto it = indices.find(name.str());
            require(it != indices.end() && it->second, "unknown protected layer");
            const auto& layer = nodes[it->second-1];
            require(layer.kind == "conv" && layer.precision == "bf16", "invalid protected layer");
        }
    }

#ifdef WF_NN_CUDA
    std::array<Size,2> storage() const {
        auto usage = gpu::pool_usage(stem);
        for (auto& bytes : usage) bytes += packed_bytes;
        return usage;
    }
#endif

    Tensor forward(Tensor x, Timings* timings) const {
        std::vector<Tensor> values(nodes.size()+1);
        auto uses = references;
        values[0] = std::move(x);
        for (Size i = 0; i < nodes.size(); ++i) {
            const auto& node = nodes[i];
            const auto start = timings ? Clock::now() : Clock::time_point{};
            auto& y = values[i+1];
            y = node.run(backend,values[node.src],values[node.skip],uses[node.src] > 1);
            require(y.shape == node.out, "unexpected result shape");
            if (!--uses[node.src]) values[node.src] = {};
            if (node.kind == "add" && !--uses[node.skip]) values[node.skip] = {};
            if (timings) {
                backend.wait();
                (*timings)[node.id] = milliseconds(start);
            }
        }
        return std::move(values.back());
    }
};
} // namespace wf::nn::fiber9
