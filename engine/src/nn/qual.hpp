#pragma once
/// @file
/// @brief Qual AFV v2 presence network (residual encoder U-Net, segmentation head only).
#include "tensor.hpp"

namespace wf::nn {

/// The architecture is read from the weights: features, blocks and strides of
/// each stage. Normalisation and activation are those of the published plans:
/// instance normalisation (eps 1e-5, affine) and leaky ReLU (0.01).
class QualNet {
public:
    /// `weights` are the tensors under "network_weights/" of checkpoint_final.pth, without that prefix.
    QualNet(Backend& backend, const std::map<std::string, Array>& weights);
    /// Normalised CT [n, 1, d, h, w] to four class logits at the input resolution.
    Tensor forward(const Tensor& ct) const;
    std::size_t stages() const { return encoder.size(); }
    /// Each side of the input must be a multiple of these.
    std::array<std::size_t, 3> multiple() const { return total; }

private:
    struct Unit {  // convolution, optional normalisation
        Layer conv;
        Buffer weight, bias;
        bool norm = false;
    };
    struct Block {
        Unit first, second, skip;
        std::array<int, 3> pool{1, 1, 1};
        bool project = false;
    };
    struct Up {
        Layer up;
        Unit conv;
    };
    Backend& b;
    Unit stem;
    std::vector<std::vector<Block>> encoder;
    std::vector<Up> decoder;
    Layer head;
    std::array<std::size_t, 3> total{1, 1, 1};
    Tensor run(const Unit& unit, const Tensor& x, Act act) const;
};

} // namespace wf::nn
