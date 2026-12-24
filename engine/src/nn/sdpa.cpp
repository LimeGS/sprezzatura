// Fused scaled dot product attention of cuDNN through the cudnn-frontend headers
// of NVIDIA. Built when WF_NN_CUDNN_FRONTEND names their include directory.
#include <cudnn_frontend.h>

#include <cuda_runtime.h>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>

namespace wf::nn {
namespace {

namespace fe = cudnn_frontend;

struct Fused {
    std::shared_ptr<fe::graph::Graph> graph;
    std::shared_ptr<void> workspace;
};

} // namespace

// softmax(scale * Q K^T) V for float16 or bfloat16 operands [batch, heads, tokens, width] in that order of
// memory. Returns false and a reason if cuDNN refuses the graph on this device.
bool fused_attention(cudnnHandle_t handle, const void* q, const void* k, const void* v, void* out,
                     std::size_t batch, std::size_t heads, std::size_t tokens, std::size_t width, float scale,
                     bool bf16, std::string& reason) {
    static std::mutex plans_mutex;
    static std::map<std::tuple<cudnnHandle_t, std::size_t, std::size_t, std::size_t, std::size_t, float, bool>, Fused> plans;
    std::lock_guard lock(plans_mutex);
    const auto key = std::make_tuple(handle, batch, heads, tokens, width, scale, bf16);
    auto found = plans.find(key);
    if (found == plans.end()) {
        const int64_t b = int64_t(batch), h = int64_t(heads), s = int64_t(tokens), d = int64_t(width);
        Fused fused;
        fused.graph = std::make_shared<fe::graph::Graph>();
        fused.graph->set_io_data_type(bf16 ? fe::DataType_t::BFLOAT16 : fe::DataType_t::HALF)
            .set_intermediate_data_type(fe::DataType_t::FLOAT)
            .set_compute_data_type(fe::DataType_t::FLOAT);
        const auto operand = [&](const char* name, int64_t uid) {
            return fused.graph->tensor(fe::graph::Tensor_attributes().set_name(name).set_uid(uid).set_dim({b, h, s, d})
                                           .set_stride({h*s*d, s*d, d, 1}));
        };
        auto Q = operand("Q", 1), K = operand("K", 2), V = operand("V", 3);
        auto options = fe::graph::SDPA_attributes().set_name("attention").set_generate_stats(false).set_attn_scale(scale);
        auto [O, stats] = fused.graph->sdpa(Q, K, V, options);
        (void)stats;
        O->set_output(true).set_dim({b, h, s, d}).set_stride({h*s*d, s*d, d, 1}).set_uid(4);
        auto status = fused.graph->build(handle, {fe::HeurMode_t::A});
        if (status.is_bad()) {
            reason = status.get_message();
            return false;
        }
        int64_t bytes = 0;
        status = fused.graph->get_workspace_size(bytes);
        if (status.is_bad()) {
            reason = status.get_message();
            return false;
        }
        if (bytes > 0) {
            void* raw = nullptr;
            if (cudaMalloc(&raw, std::size_t(bytes)) != cudaSuccess) {
                reason = "no device memory for the attention workspace";
                return false;
            }
            fused.workspace = {raw, [](void* p) { if (p) (void)cudaFree(p); }};
        }
        found = plans.emplace(key, std::move(fused)).first;
    }
    std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> pack{
        {1, const_cast<void*>(q)}, {2, const_cast<void*>(k)}, {3, const_cast<void*>(v)}, {4, out}};
    auto status = found->second.graph->execute(handle, pack, found->second.workspace.get());
    if (status.is_bad()) {
        reason = status.get_message();
        return false;
    }
    return true;
}

} // namespace wf::nn
