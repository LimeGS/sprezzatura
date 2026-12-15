#pragma once
namespace wf::nn {
template<class Exec> Tensor Engine<Exec>::tokens(const Tensor&, const Buffer&, Size) { need(false, "todo"); return {}; }
template<class Exec> Tensor Engine<Exec>::grid(const Tensor&, Size, std::array<Size, 3>) { need(false, "todo"); return {}; }
template<class Exec> Tensor Engine<Exec>::gated(const Tensor&) { need(false, "todo"); return {}; }
template<class Exec> Tensor Engine<Exec>::attention(const Tensor&, const Buffer&, const Buffer&, float, const Rotary&) { need(false, "todo"); return {}; }
template<class Exec> Tensor Engine<Exec>::resize(const Tensor&, std::array<Size, 3>) { need(false, "todo"); return {}; }
}
