#pragma once

#include "inference_process.hpp"
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <list>
#include <numeric>

namespace inference {
using namespace std::string_literals;
using Members = std::vector<std::pair<std::string, Bytes>>;

// The checkpoints and the native surface tiles both use stored ZIP32 members.
inline Bytes zip(const Members& members, bool checkpoint) {
    Bytes out, directory;
    for (const auto& [name, data] : members) {
        const auto crc = crc32_z(0, reinterpret_cast<const Bytef*>(data.data()), data.size());
        const auto size = pack(uint32_t(data.size()));
        const auto fields = pack(uint16_t(20)) + Bytes(6, '\0') + pack(uint16_t(33)) +
            pack(uint32_t(crc)) + size + size + pack(uint16_t(name.size())) + Bytes(2, '\0');
        directory += "PK\x01\x02" + pack(uint16_t(checkpoint ? 0x314 : 20)) + fields + Bytes(6, '\0') +
                     pack(uint32_t(checkpoint ? 0600 << 16 : 0)) + pack(uint32_t(out.size())) + name;
        out += "PK\x03\x04" + fields + name + data;
    }
    const auto count = pack(uint16_t(members.size()));
    return out + directory + "PK\x05\x06" + Bytes(4, '\0') + count + count +
           pack(uint32_t(directory.size())) + pack(uint32_t(out.size())) + Bytes(2, '\0');
}

inline Bytes text(const std::string& value) { return 'X' + pack(uint32_t(value.size())) + value; }
inline Bytes real(double value) {
    auto data = pack(value);
    std::reverse(data.begin(), data.end());
    return 'G' + data;
}

struct Weights {
    using Shape = std::vector<int>;
    using Values = std::vector<float>;
    struct Tensor { std::string name; Shape shape; Values values; };
    std::list<Tensor> tensors;

    Values& add(const std::string& name, Shape shape, float initial = 0) {
        const int size = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<>());
        return tensors.emplace_back(Tensor{name, shape, Values(size, initial)}).values;
    }
    Values& conv(const std::string& name, int inputs = 8, int outputs = 8, int size = 1) {
        return add(name + ".weight", {outputs, inputs, size, size, size});
    }
    void norm(const std::string& name, int channels = 8) {
        add(name + ".weight", {channels}, 1);
        add(name + ".bias", {channels});
    }
    Values& block(const std::string& name, int inputs = 8) {
        conv(name + ".first", inputs);
        norm(name + ".norm_first");
        auto& second = conv(name + ".second");
        norm(name + ".norm_second");
        return inputs == 8 ? second : conv(name + ".skip", inputs);
    }
    Values& values(const std::string& key) {
        for (auto& t : tensors) if (t.name == key) return t.values;
        throw std::runtime_error("missing fixture tensor " + key);
    }

    // Protocol 2 tensor records, written as data. No pickle interpreter is involved.
    void save(const Path& path, const std::string& group, const Bytes& cfg = {}, const Weights* ema = nullptr) const {
        Members members;
        Bytes data = "\x80\x02}(";
        if (!cfg.empty()) data += text("cfg") + "}(" + cfg + "u";
        auto integer = [](int value) { return 'J' + pack(int32_t(value)); };
        auto tuple = [&](const Shape& shape) {
            Bytes result = "(";
            for (int n : shape) result += integer(n);
            return result + 't';
        };
        auto append = [&](const std::string& key, const Weights& model) {
            data += text(key) + "}(";
            for (const auto& [name, shape, values] : model.tensors) {
                const auto id = std::to_string(members.size());
                Shape strides(shape.size(), 1);
                for (auto i = shape.size() - 1; i > 0; --i) strides[i-1] = shape[i] * strides[i];
                data += text(name) + "ctorch._utils\n_rebuild_tensor_v2\n((" + text("storage") +
                        "ctorch\nFloatStorage\n" + text(id) + text("cpu") + integer(int(values.size())) +
                        "tQ" + integer(0) + tuple(shape) + tuple(strides) + "\x89" "ccollections\nOrderedDict\n)RtR";
                members.emplace_back("tiny/data/" + id,
                    Bytes(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float)));
            }
            data += 'u';
        };
        append(group, *this);
        if (ema) append("ema_model", *ema);
        members.emplace_back("tiny/data.pkl", data + "u.");
        members.emplace_back("tiny/version", "3\n");
        require(!fs::exists(path), "fixture already exists: " + path.string());
        write_file(path, zip(members, true));
    }
};

inline void fibre_checkpoint(const Path& path, bool both = false, const std::string& group = "fibre_unet") {
    Weights w;
    auto unit = [&](const std::string& name, int inputs = 1) -> auto& {
        w.norm(name + ".norm", 1);
        return w.conv(name + ".conv", inputs, 1);
    };
    unit("encoder.stem.convs.0")[0] = 1;
    for (int stage : {0, 1}) for (int layer : {1, 2})
        unit("encoder.stages." + std::to_string(stage) + ".blocks.0.conv" + std::to_string(layer));
    w.conv("decoder.transpconvs.0", 1, 1, 2);
    unit("decoder.stages.0.convs.0", 2)[1] = 1;
    auto& head = w.conv("decoder.seg_layers.0", 1, 4);
    auto& bias = w.add("decoder.seg_layers.0.bias", {4});
    head[1] = 2;
    bias[0] = 5;
    if (both) {
        head[2] = -1;
        bias[2] = 4;
    }
    w.save(path, group);
}

inline void retired_atlas(Weights& w) {
    const std::string dec = "atlas.decoder.";
    for (auto name : {"tokens", "skip0", "skip1", "skip2", "normal"}) {
        w.conv(dec + name + ".0");
        w.norm(dec + name + ".1");
    }
    for (auto name : {"up1", "up2"}) w.conv(dec + name, 8, 8, 2);
    w.conv(dec + "up0", 8, 16, 2);
    w.block(dec + "bottom");
    w.block(dec + "block2", 16);
    w.conv(dec + "block1.first", 16);
    w.norm(dec + "block1.norm_first");
    w.conv(dec + "block1.second", 8, 16);
    w.norm(dec + "block1.norm_second", 16);
    w.block(dec + "block0", 17)[16] = 1;
    w.add(dec + "block0.skip.bias", {8})[0] = 4;
    w.block(dec + "refine");
    w.conv(dec + "band", 8, 1);
    w.add(dec + "band.bias", {1})[0] = 4;
    w.conv(dec + "normal.3", 8, 3);
    w.add(dec + "normal.3.bias", {3})[0] = 1;
    w.conv("token_ctx.0");
    w.norm("token_ctx.1");
    w.block("embed_head.0", 16);
    w.conv("embed_head.1");
    w.block("phase_head.0", 16)[0] = 1;
    w.block("phase_head.1");
    w.conv("phase_head.2", 8, 1)[0] = 1;
}

enum class Model { surface, ramp, retired };

inline void winding_checkpoint(const Path& path, Model model = Model::surface, const std::string& fault = {},
                               const Bytes& turns = text("0.25"), const Bytes& norm = {}) {
    Weights w;
    const std::string base = model == Model::retired ? "atlas.backbone." : "backbone.";
    const auto enc = base + "down_projection.";
    auto unit = [&](const std::string& name, int inputs = 8) {
        w.conv(name + ".conv", inputs);
        w.norm(name + ".norm");
    };
    unit(enc + "stem.convs.0", 1);
    for (int i = 0; i < 4; ++i) {
        auto stage = enc + "stages." + std::to_string(i) + ".blocks.0.";
        unit(stage + "conv1");
        unit(stage + "conv2");
        if (i) unit(stage + "skip.0");
    }
    w.conv(enc + "final_proj");
    w.add(base + "cls_token", {1, 1, 8});
    w.add(base + "reg_token", {1, 1, 8});
    w.norm(base + "norm");
    const auto attn = base + "blocks.0.";
    for (auto name : {"norm1", "norm2", "attn.q_norm", "attn.k_norm"}) w.norm(attn + name);
    w.add(attn + "attn.qkv.weight", {24, 8});
    w.add(attn + "attn.proj.weight", {8, 8});
    w.add(attn + "mlp.fc1.weight", {16, 8});
    w.add(attn + "mlp.fc2.weight", {8, 8});
    w.add(attn + "rope_embed.radii", {1, 4});
    w.add(attn + "rope_embed.angles", {1, 4, 2});
    if (model == Model::retired) {
        retired_atlas(w);
        w.save(path, "model");
        return;
    }

    // Q = diag(-1,-1,2) in ZYX. The pooled phasor adds a quarter turn.
    for (std::string name : {"tokens_proj", "proj_24", "proj_48", "proj_96", "skip1_proj", "skip2_proj", "skip0_proj"}) {
        w.conv("decoder." + name + ".0", name == "skip0_proj" ? 9 : 8);
        w.norm("decoder." + name + ".1");
    }
    for (std::string name : {"bottom1", "bottom2", "block_48", "block_96", "block_192"})
        w.block("decoder." + name, name.starts_with("block") ? 16 : 8);
    for (auto name : {"band", "phi_24", "delta_phi_48", "delta_phi_96"}) w.conv("heads."s + name, 8, 1);
    w.conv("heads.Q.0");
    w.norm("heads.Q.1");
    w.conv("heads.Q.3", 8, 5);
    w.add("heads.Q.3.bias", {5}) = {-1, -1, 0, 0, 0};
    w.block("heads.phasor.e0", 23);
    w.block("heads.phasor.e1");
    w.block("heads.phasor.u0", 16);
    for (auto name : {"ev_proj", "out_proj"}) w.conv("heads.phasor."s + name, 8, 1);
    w.add("heads.phasor.ev_proj.bias", {1});
    w.add("heads.phasor.out_proj.bias", {1})[0] = 10;
    auto cfg = text("pooled_phasor_grid") + text("4");
    if (!norm.empty()) cfg += text("ct_norm") + norm;
    if (!turns.empty()) cfg += text("pooled_phasor_max_turns") + turns;
    if (model == Model::ramp) {
        // Route contrast through the half-resolution skip. Keep level -1.65 clear of the ridge.
        for (auto name : {"stem.convs.0", "stages.1.blocks.0.skip.0"}) {
            w.values(enc + name + ".conv.weight")[0] = 0.0003f;
            w.values(enc + name + ".norm.bias")[0] = 1;
        }
        w.values("decoder.skip1_proj.0.weight")[0] = 1;
        w.values("decoder.skip1_proj.1.bias")[0] = 4;
        w.values("decoder.block_96.skip.weight")[8] = 1;
        w.values("heads.delta_phi_96.weight")[0] = 6;
    }
    Weights ema = w;
    ema.add("heads.band.bias", {1})[0] = model == Model::ramp ? 4 : 0;
    if (fault == "shape") w.add("heads.band.bias", {1, 1});
    else w.add("heads.band.bias", {1})[0] = 2;
    if (fault == "extra") ema.add("heads.phi_24.bias", {1});
    else if (!fault.empty() && fault != "shape")
        require(ema.tensors.remove_if([&](const auto& t) { return t.name == fault; }) == 1, fault);
    w.save(path, "model", cfg, &ema);
}

inline void synthetic_ct() {
    Bytes data = "\x93NUMPY\x01\x00"s + pack(uint16_t(118)) +
                 "{'descr': '|u1', 'fortran_order': False, 'shape': (32,32,32), }";
    data.resize(127, ' ');
    data += '\n';
    for (int z = 0; z < 32; ++z) for (int y = 0; y < 32; ++y) for (int x = 0; x < 32; ++x)
        data += char(x == 23 && std::abs(y - 16) <= 4 ? 240 : 10 + 3*x + z);
    write_file("ct.npy", data);
}
} // namespace inference
