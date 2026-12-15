#pragma once

#include "spiral_fft.hpp"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

// The operation order follows the real-to-complex convention and the
// factorization of DUCC FFT (BSD-3-Clause, see docs/guides/surfaces/native-spiral.md).
namespace wf::flow::spiral_fft {

// Long, even real transforms pair successive samples into a half-length
// complex transform. Only 2, 3 and 5 divide the padded lengths.
class PackedPlan {
    using Block = std::array<C,8>;
    Size half, packet;
    Spectrum real_roots, complex_roots;
    std::vector<Size> first, second;

    static std::vector<Size> radices(Size n) {
        std::vector<Size> result;
        for (Size factor : {8,4,2,3,5}) while (n%factor == 0) {
            result.push_back(factor);
            if (factor == 2) std::swap(result.front(),result.back());
            n /= factor;
        }
        if (n != 1) throw std::invalid_argument("unsupported complex FFT length");
        return result;
    }

    static Size packet_size(Size n) {
        if (!n) throw std::invalid_argument("empty complex transform");
        if (n <= 10000) return n;
        // Balance two smaller transforms to reduce the stride.
        Size a=1, b=1;
        for (Size f : {5,3,2}) while (n%f == 0) {
            (a<=b ? a : b) *= f;
            n /= f;
        }
        return a;
    }

    static C quarter(C x) { return {-x.imag(),x.real()}; }

    static void butterfly(Block& a,Size radix,bool forward) {
        if (radix!=8) {
            RealPlan::Bins input{};
            std::copy_n(a.begin(),radix,input.begin());
            const auto result=RealPlan::combine(input,radix,forward);
            std::copy_n(result.begin(),radix,a.begin());
            return;
        }
        const auto even=RealPlan::combine({a[0],a[2],a[4],a[6]},4,forward);
        auto odd=RealPlan::combine({a[1],a[3],a[5],a[7]},4,forward);
        // The eighth roots act on the odd half before the final sum.
        const double sign=forward ? -1. : 1.;
        odd[1]=(odd[1]+sign*quarter(odd[1]))*(std::numbers::sqrt2/2);
        odd[2]=sign*quarter(odd[2]);
        odd[3]=(sign*quarter(odd[3])-odd[3])*(std::numbers::sqrt2/2);
        for (Size k=0;k<4;++k) {
            a[k]=even[k]+odd[k];
            a[k+4]=even[k]-odd[k];
        }
    }

    C rotate(C value, Size i, bool forward) const {
        return value*(forward ? std::conj(complex_roots[i]) : complex_roots[i]);
    }

    // Each pass transposes the new frequency digit to its final stride.
    C* apply(C* src,C* dst,Size n,const std::vector<Size>& schedule,bool forward) const {
        Size groups=1;
        for (Size radix : schedule) {
            const Size stride=n/(radix*groups);
            for (Size g=0; g<groups; ++g) for (Size i=0; i<stride; ++i) {
                Block a;
                for (Size k=0; k<radix; ++k) a[k]=src[(g*radix+k)*stride+i];
                butterfly(a,radix,forward);
                for (Size k=0; k<radix; ++k) {
                    const Size turn=(half/n)*groups*k*i;
                    dst[(k*groups+g)*stride+i]=turn ? rotate(a[k],turn,forward) : a[k];
                }
            }
            std::swap(src,dst);
            groups*=radix;
        }
        return src;
    }

    void transform_pairs(C* data,C* work,bool forward) const {
        if (packet==half) {
            auto out=apply(data,work,half,first,forward);
            if (out!=data) std::copy_n(out,half,data);
            return;
        }
        // The upper halves of both full-length buffers are free.
        const Size other=half/packet;
        C* line=data+half;
        C* tmp=work+half;
        for (Size i=0;i<other;++i) {
            for (Size j=0;j<packet;++j) line[j]=data[i+other*j];
            const auto out=apply(line,tmp,packet,first,forward);
            for (Size k=0;k<packet;++k) work[k*other+i]=rotate(out[k],k*i,forward);
        }
        for (Size k=0;k<packet;++k) {
            const auto out=apply(work+k*other,tmp,other,second,forward);
            for (Size i=0;i<other;++i) data[k+packet*i]=out[i];
        }
    }

public:
    explicit PackedPlan(Size n)
        : half(n/2), packet(packet_size(half)), real_roots(roots(n)),
          complex_roots(roots(half)), first(radices(packet)), second(radices(half/packet)) {
        if (n%2) throw std::invalid_argument("expected an even transform length");
    }

    // Only bins [0,half] are read or written as the frequency spectrum.
    void transform(Spectrum& data,Spectrum& scratch,bool forward) const {
        if (data.size()!=2*half || scratch.size()!=data.size() || &data==&scratch)
            throw std::invalid_argument("invalid packed spiral FFT buffers");
        if (forward) {
            for (Size j=0;j<half;++j) data[j]={data[2*j].real(),data[2*j+1].real()};
            transform_pairs(data.data(),scratch.data(),true);
            const C dc=data[0];
            data[0]=dc.real()+dc.imag();
            data[half]=dc.real()-dc.imag();
        } else {
            data[0]={data[0].real()+data[half].real(),data[0].real()-data[half].real()};
        }
        for (Size i=1;i<=half/2;++i) {
            const Size j=half-i;
            const C a=data[i], b=std::conj(data[j]);
            const C even=a+b;
            const C odd=forward ? -quarter(a-b)*std::conj(real_roots[i])
                                : quarter((a-b)*real_roots[i]);
            const double factor=forward ? 0.5 : 1.;
            data[i]=(even+odd)*factor;
            data[j]=std::conj(even-odd)*factor;
        }
        if (!forward) {
            transform_pairs(data.data(),scratch.data(),false);
            for (Size j=half;j-->0;) {
                data[2*j+1]=data[j].imag();
                data[2*j]=data[j].real();
            }
        }
    }
};

} // namespace wf::flow::spiral_fft
