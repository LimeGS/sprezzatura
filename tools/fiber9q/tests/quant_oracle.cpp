// Host-only contract probe for test_quant_native.py. Each fixture contains
// one input window and the exported fields for a pointwise convolution.
#include "fiber9_packed.hpp"
#include <iostream>

namespace {
using namespace wf::nn;

template<class T> void read(T& value) {
    std::cin.read(reinterpret_cast<char*>(&value), sizeof(T));
}

template<class T> std::vector<T> read_array(std::size_t n) {
    std::vector<T> v(n);
    std::cin.read(reinterpret_cast<char*>(v.data()), std::streamsize(n*sizeof(T)));
    return v;
}

void write_array(const std::vector<float>& v) {
    std::cout.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size()*sizeof(float)));
}

void compare_operands() {
    std::uint32_t m, k, voxels, four;
    float clip;
    read(m);
    read(k);
    read(voxels);
    read(four);
    read(clip);
    quant::require(four <= 1 && m && m <= 512 && !(m%8) && k && k <= 512 &&
                   !(k%(four ? 32 : 16)) && voxels && voxels <= 64 && clip > 0 && clip <= 1,
                   "invalid test dimensions or scale");
    auto x = read_array<float>(k*voxels);
    fiber9::Encoding weight;
    weight.codes = read_array<std::uint8_t>(m*k/(four ? 2 : 1));
    weight.factor = read_array<float>(m);
    weight.smooth = read_array<float>(k);
    if (four) {
        const auto n = fiber9::padded(m,128)*fiber9::padded(k/16,4);
        weight.sf = read_array<std::uint8_t>(n);
    }
    weight.validate(m,k,four);
    for (auto& value : x) value = fiber9::bf16(value);
    quant::rescale(x,weight.smooth,voxels,true);
    const float global = fiber9::pack_cpu(x,voxels,four,clip);
    for (auto& value : weight.factor) value *= global;
    write_array(x);
    write_array(weight.decode(m,k,four));
    write_array(weight.factor);
}
} // namespace

int main() {
    try {
        std::cin.exceptions(std::ios::failbit | std::ios::badbit);
        while (std::cin.peek() != std::char_traits<char>::eof()) compare_operands();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
